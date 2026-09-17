"""Section 3: immutable trees, online batches, replay, sequential policy revision."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from typing import Callable

from .policy import Policy, PolicyError, PolicySession


def encoded(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def clone(value):
    return json.loads(encoded(value))


@dataclass(frozen=True)
class Config:
    workers: int = 2
    online_rounds: int = 4
    replay_rounds: int = 4
    versions: int = 3  # Includes incumbent.
    beta1: float = 0.01
    beta2: float = 0.01
    policy_timeout: float = 30

    def __post_init__(self):
        for name in ('workers', 'versions'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('online_rounds', 'replay_rounds'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
        for name in ('beta1', 'beta2', 'policy_timeout'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0 or (name == 'policy_timeout' and value == 0):
                raise ValueError(f'invalid {name}')


@dataclass(frozen=True)
class Node:
    id: str
    parent: str | None
    ordinal: int
    workspace_json: str
    result_json: str
    generation_json: str = '{}'

    @classmethod
    def create(cls, id, parent, ordinal, source, proposal, result, generation=None):
        score = result.get('score')
        if type(score) not in (int, float) or not math.isfinite(score):
            raise ValueError('node score must be finite')
        if type(result.get('valid')) is not bool:
            raise ValueError('node validity must be boolean')
        if not isinstance(source, str) or not isinstance(proposal, str):
            raise ValueError('workspace files must be strings')
        return cls(id, parent, ordinal,
                   encoded({'candidate.cuh': source, 'proposal.md': proposal}),
                   encoded(result), encoded(generation or {}))

    @property
    def score(self):
        return json.loads(self.result_json)['score']

    @property
    def source(self):
        return json.loads(self.workspace_json)['candidate.cuh']

    def record(self):
        return {'id': self.id, 'parent': self.parent, 'ordinal': self.ordinal,
                'workspace': json.loads(self.workspace_json), 'result': json.loads(self.result_json),
                'generation': json.loads(self.generation_json),
                'workspace_sha256': hashlib.sha256(self.workspace_json.encode()).hexdigest()}


@dataclass(frozen=True)
class World:
    id: str
    nodes: tuple[Node, ...]
    batches: tuple[tuple[str, ...], ...] = ()
    policy_sha256: str = ''
    history_ids: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.nodes or self.nodes[0].parent is not None:
            raise ValueError('world requires an initial root')
        seen = set()
        continued = set()
        for ordinal, node in enumerate(self.nodes):
            if node.ordinal != ordinal or node.id in seen:
                raise ValueError('invalid creation order or duplicate node')
            if ordinal:
                if node.parent not in seen:
                    raise ValueError('node parent must precede child')
                if node.parent != self.root.id and node.parent in continued:
                    raise ValueError('non-root nodes have at most one child')
                continued.add(node.parent)
            seen.add(node.id)

    @property
    def root(self):
        return self.nodes[0]

    def record(self):
        return {'id': self.id, 'nodes': [node.record() for node in self.nodes],
                'batches': [list(batch) for batch in self.batches],
                'policy_sha256': self.policy_sha256, 'history_ids': list(self.history_ids)}

    @classmethod
    def restore(cls, data):
        nodes = tuple(Node.create(n['id'], n['parent'], n['ordinal'],
                                 n['workspace']['candidate.cuh'], n['workspace']['proposal.md'],
                                 n['result'], n.get('generation')) for n in data['nodes'])
        world = cls(data['id'], nodes, tuple(tuple(b) for b in data['batches']),
                    data['policy_sha256'], tuple(data['history_ids']))
        if world.record() != data:
            raise ValueError('world does not match its canonical content and hashes')
        return world


def legal_parents(nodes):
    nonleaves = {n.parent for n in nodes if n.parent is not None}
    return [n.id for n in nodes if n.parent is None or n.id not in nonleaves]


def validate_action(action, nodes, workers):
    if not isinstance(action, list) or any(type(item) is not str for item in action):
        raise PolicyError('select must return a list of parent IDs')
    if len(action) > workers or len(set(action)) != len(action):
        raise PolicyError('batch must contain distinct parents and have size <= W')
    if not set(action).issubset(legal_parents(nodes)):
        raise PolicyError('only root and observed leaves are legal parents')
    return tuple(action)


def observation(nodes, history, batches, config, limit):
    # Build fresh JSON values: callers cannot mutate the frozen archive.
    return {'nodes': [n.record() for n in nodes], 'root': nodes[0].id,
            'legal_parents': legal_parents(nodes),
            'history': [world.record() for world in history],
            'batches': [list(batch) for batch in batches],
            'round': len(batches), 'rounds_remaining': limit - len(batches),
            'config': asdict(config)}


def lineage(nodes, parent):
    by_id = {n.id: n for n in nodes}
    chain = []
    while parent is not None:
        node = by_id[parent]
        chain.append(node.record())
        parent = node.parent
    return list(reversed(chain))


def online(world_id, root, policy, history, config, runtime, discover, evaluate,
           checkpoint: Callable[[World], None] = lambda world: None):
    """One immutable world; each round sees only the preceding completed barrier."""
    world = World(world_id, (replace(root, id='root', parent=None, ordinal=0),),
                  policy_sha256=policy.sha256, history_ids=tuple(w.id for w in history))
    checkpoint(world)
    with PolicySession(runtime, policy, timeout=config.policy_timeout) as session:
        for _ in range(config.online_rounds):
            obs = observation(world.nodes, history, world.batches, config, config.online_rounds)
            action = validate_action(session.select(obs), world.nodes, config.workers)
            if not action:
                break
            # Every request is materialized before any concurrent attempt starts.
            requests = [{'observation': clone(obs), 'parent_id': parent,
                         'lineage': lineage(world.nodes, parent)} for parent in action]

            def generate(request):
                generated = clone(discover(request))
                source = generated.get('source', '')
                proposal = generated.get('proposal', '')
                if not isinstance(source, str) or not isinstance(proposal, str):
                    raise ValueError('discovery adapter returned an invalid schema')
                return generated

            def measure(generated):
                source, proposal = generated['source'], generated['proposal']
                if generated.get('error'):
                    result = {'valid': False, 'score': 0, 'metrics': {},
                              'diagnostics': generated['error']}
                else:
                    result = evaluate(source)
                return source, proposal, result, generated.get('metadata', {})

            with ThreadPoolExecutor(max_workers=config.workers) as executor:
                # map returns in submission order, independent of completion order.
                generations = list(executor.map(generate, requests))
                # Local inference and timing never overlap. This barrier is part
                # of the fixed execution interface, identical for every policy.
                results = list(executor.map(measure, generations))
            children = tuple(Node.create(f'n{len(world.nodes) + i}', action[i],
                                        len(world.nodes) + i, *result)
                             for i, result in enumerate(results))
            world = replace(world, nodes=world.nodes + children,
                            batches=world.batches + (action,))
            checkpoint(world)
    return world


def objective(nodes, rounds, config):
    count = len(nodes) - 1
    return max(node.score for node in nodes) - config.beta1 * count + config.beta2 * count / max(1, rounds)


def replay(world, policy, prior_history, config, runtime):
    """Reveal recorded children only; neither discovery nor evaluator is reachable."""
    if tuple(w.id for w in prior_history) != world.history_ids:
        raise ValueError('replay must receive the original H_(i-1)')
    revealed = (world.root,)
    batches = ()
    trace = []
    children = {}
    for node in world.nodes[1:]:
        children.setdefault(node.parent, []).append(node)
    with PolicySession(runtime, policy, timeout=config.policy_timeout) as session:
        while len(batches) < config.replay_rounds and len(revealed) < len(world.nodes):
            obs = observation(revealed, prior_history, batches, config, config.replay_rounds)
            action = validate_action(session.select(obs), revealed, config.workers)
            if not action:
                break
            seen = {node.id for node in revealed}
            additions = []
            for parent in action:
                successor = next((n for n in children.get(parent, ()) if n.id not in seen), None)
                if successor is not None:
                    additions.append(successor)
                    seen.add(successor.id)
            revealed += tuple(additions)
            batches += (action,)
            trace.append({'round': len(batches), 'action': list(action),
                          'revealed': [n.record() for n in additions],
                          'N': len(revealed) - 1, 'best_score': max(n.score for n in revealed)})
    return {'world_id': world.id, 'history_ids': list(world.history_ids),
            'policy_sha256': policy.sha256, 'score': objective(revealed, len(batches), config),
            'N': len(revealed) - 1, 'k': len(batches), 'trace': trace,
            'revealed_ids': [n.id for n in revealed]}


def evaluate_policy(policy, history, config, runtime):
    results = []
    for index, world in enumerate(history):
        results.append(replay(world, policy, history[:index], config, runtime))
    if not results:
        raise ValueError('policy evaluation requires a nonempty frozen history')
    return {'valid': True, 'score': sum(r['score'] for r in results) / len(results),
            'worlds': results}


def improve(incumbent, history, config, runtime, develop, checkpoint=lambda records: None):
    frozen = tuple(history)
    first = evaluate_policy(incumbent, frozen, config, runtime)  # Broken incumbent fails run.
    records = [{'name': incumbent.name, 'source': incumbent.source, 'sha256': incumbent.sha256,
                'evaluation': first, 'origin': 'incumbent'}]
    checkpoint(clone(records))
    winner = incumbent
    best = first['score']
    previous = incumbent
    for version in range(1, config.versions):
        request = {'config': asdict(config), 'history': [w.record() for w in frozen],
                   'current_policy': {'name': previous.name, 'source': previous.source},
                   'feedback': clone(records), 'version': version}
        generation = clone(develop(request))
        returned_source = generation.get('source', '')
        candidate = Policy(f'revision-{len(history)}-{version}',
                           returned_source if isinstance(returned_source, str) else '')
        try:
            if not isinstance(returned_source, str):
                raise PolicyError('development source must be a string')
            if generation.get('error'):
                raise PolicyError(generation['error'])
            evaluated = evaluate_policy(candidate, frozen, config, runtime)
        except PolicyError as error:
            evaluated = {'valid': False, 'score': None, 'error': str(error), 'worlds': []}
        record = {'name': candidate.name, 'source': candidate.source, 'sha256': candidate.sha256,
                  'evaluation': evaluated, 'origin': 'development',
                  'proposal': generation.get('proposal', ''), 'metadata': generation.get('metadata', {}),
                  'returned_source': returned_source}
        records.append(record)
        checkpoint(clone(records))
        if evaluated['valid'] and evaluated['score'] > best:
            winner, best = candidate, evaluated['score']
        previous = candidate
    return winner, records


INITIAL_POLICY = '''def select(observation):
    width = observation["config"]["workers"]
    root = observation["root"]
    leaves = [node for node in observation["legal_parents"] if node != root]
    if len(leaves) < width:
        return [root] + leaves[:width - 1]
    return leaves[:width]
'''
