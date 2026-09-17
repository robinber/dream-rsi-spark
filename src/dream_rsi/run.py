"""The outer loop and its inspectable, atomic experiment archive."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

from .core import Config, INITIAL_POLICY, Node, World, improve, online
from .gpu import seed_source
from .policy import Policy

PAPER_COMMIT = '4149ea9181ab1db80f85717ffda2c9f0f130e85b'


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def source_manifest():
    directory = Path(__file__).parent
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob('*'))
            if p.is_file() and p.suffix in ('.py', '.cu', '.cuh', '.in')}


def execute(output, cycles, config, runtime, agent, *, fixed_baseline=True,
            progress=lambda message: print(message, file=sys.stderr, flush=True)):
    """Run T actual online cycles and T offline phases, preserving every incumbent.

    A separate fixed-policy control shares the first world, then uses its own
    history and fresh generations with the same task, model and round budgets.
    Its first world is counted as logical work but is physically generated once.
    """
    output = Path(output)
    if type(cycles) is not int or cycles < 1:
        raise ValueError('cycles must be a positive integer')
    if (output / 'run.json').exists():
        raise ValueError('output already contains a run; use a new directory')
    output.mkdir(parents=True, exist_ok=True)
    policy = Policy('initial', INITIAL_POLICY)
    initial = policy
    manifest = {'schema_version': 1, 'status': 'running',
                'started_utc': datetime.now(timezone.utc).isoformat(),
                'paper_commit': PAPER_COMMIT, 'method': 'section 3, equation (1)',
                'config': asdict(config), 'cycles': cycles, 'fixed_baseline': fixed_baseline,
                'history_ids': [],
                'agent': agent.provenance, 'source_sha256': source_manifest(),
                'runtime': {'image': runtime.image, 'host': runtime.host,
                            'evaluator': runtime.options},
                'score': 'reciprocal geometric mean of median synchronized host launch milliseconds',
                'baseline_first_world': 'shared with adaptive; charged logically to both, executed once',
                'timing_schedule': 'all batch generations finish before any batch GPU evaluation'}
    save(output / 'run.json', manifest)
    history, baseline = [], []
    phases = []
    evaluations = {'calls': 0, 'valid': 0, 'invalid': 0, 'infrastructure_errors': 0}

    def evaluate(source):
        evaluations['calls'] += 1
        try:
            result = runtime.evaluate(source)
        except BaseException:
            evaluations['infrastructure_errors'] += 1
            raise
        evaluations['valid' if result['valid'] else 'invalid'] += 1
        return result

    def account():
        manifest['agent_calls'] = agent.call_counts
        manifest['gpu_evaluations'] = dict(evaluations)
        manifest['logical_attempts'] = {
            'adaptive': sum(len(w.nodes) - 1 for w in history),
            'fixed': sum(len(w.nodes) - 1 for w in baseline)}
    try:
        progress('Measuring the initial CUDA workspace…')
        source = seed_source()
        measured = evaluate(source)
        root = Node.create('root', None, 0, source, 'Initial single-block reference kernel.', measured)
        save(output / 'root.json', root.record())
        if not measured['valid']:
            raise RuntimeError('initial workspace failed correctness; no online run started')
        for index in range(1, cycles + 1):
            progress(f'Cycle {index}/{cycles}: online exploration with {policy.name}…')
            world = online(f'world-{index}', root, policy, tuple(history), config,
                           runtime, agent.discover, evaluate,
                           checkpoint=lambda world: save(output / 'worlds' / f'{world.id}.json', world.record()))
            history.append(world)
            manifest['history_ids'] = [w.id for w in history]
            save(output / 'run.json', manifest)
            progress(f'Cycle {index}/{cycles}: replaying {config.versions} policy versions on {len(history)} worlds…')
            winner, records = improve(policy, tuple(history), config, runtime, agent.develop,
                                      checkpoint=lambda records: save(output / 'phases' / f'phase-{index}.json',
                                                                      {'candidates': records, 'selected': None}))
            phase = {'cycle': index, 'history_ids': [w.id for w in history],
                     'incumbent': policy.sha256, 'selected': winner.sha256, 'candidates': records}
            save(output / 'phases' / f'phase-{index}.json', phase)
            phases.append(phase)
            policy = winner
            (output / 'selected_policy.py').write_text(policy.source)
            if fixed_baseline:
                if index == 1:
                    baseline.append(world)
                    save(output / 'baseline' / f'{world.id}.json',
                         {'shared_from': f'worlds/{world.id}.json', 'world': world.record()})
                else:
                    progress(f'Cycle {index}/{cycles}: fixed-policy control…')
                    control = online(f'control-{index}', root, initial, tuple(baseline), config,
                                     runtime, agent.discover, evaluate,
                                     checkpoint=lambda world: save(output / 'baseline' / f'{world.id}.json', world.record()))
                    baseline.append(control)
            save(output / 'progress.json', {'completed_cycles': index, 'next_policy': policy.sha256,
                                           'history_ids': [w.id for w in history]})
        comparisons = []
        for index, world in enumerate(history):
            entry = {'cycle': index + 1, 'adaptive_best': max(n.score for n in world.nodes),
                     'adaptive_attempts': len(world.nodes) - 1, 'adaptive_rounds': len(world.batches),
                     'online_policy_sha256': world.policy_sha256}
            if fixed_baseline:
                entry.update(fixed_best=max(n.score for n in baseline[index].nodes),
                             fixed_attempts=len(baseline[index].nodes) - 1,
                             fixed_rounds=len(baseline[index].batches),
                             shared_world=index == 0)
            comparisons.append(entry)
        manifest.update(status='complete', finished_utc=datetime.now(timezone.utc).isoformat(),
                        comparisons=comparisons, selected_policy_sha256=policy.sha256,
                        physical_attempts=sum(len(w.nodes) - 1 for w in history) +
                        sum(len(w.nodes) - 1 for w in baseline[1:]),
                        root_evaluations=1,
                        limitations=['A bounded execution is not a reproduction of the published benchmark results.',
                                     'Replay winner selection does not guarantee improvement on future worlds.',
                                     'The CUDA seed is deliberately simple; it is not an optimized library baseline.',
                                     'External GPU activity and thermal state can affect timing.'])
        account()
        save(output / 'run.json', manifest)
        return manifest
    except BaseException as error:
        manifest.update(status='failed', error=f'{type(error).__name__}: {error}',
                        completed_online_worlds=len(history), completed_phases=len(phases))
        account()
        save(output / 'run.json', manifest)
        raise


def load_history(directory):
    """Read completed worlds only; retain partial checkpoints for inspection."""
    directory = Path(directory)
    manifest = json.loads((directory.parent / 'run.json').read_text())
    ids = manifest['history_ids']
    if not isinstance(ids, list) or any(type(id) is not str for id in ids) or len(set(ids)) != len(ids):
        raise ValueError('invalid completed history manifest')
    # Select from existing archive paths, never interpret an ID as a path.
    paths = {p.stem: p for p in directory.glob('world-*.json')}
    if any(id not in paths for id in ids):
        raise ValueError('a completed historical world is missing')
    worlds = tuple(World.restore(json.loads(paths[id].read_text())) for id in ids)
    for index, world in enumerate(worlds):
        if world.id != ids[index] or world.history_ids != tuple(w.id for w in worlds[:index]):
            raise ValueError('archive history is incomplete or out of order')
    return worlds
