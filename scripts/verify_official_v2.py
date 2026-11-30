#!/usr/bin/env python3
"""Differential test: our October score against the unmodified official package.

The official evaluator runs in its own process and only receives frozen traces and
recorded batches of cells; no generated policy source is imported there.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dream_rsi.binpack.panel import fixed_policies, fixed_stop
from dream_rsi.binpack.replay import OFFICIAL_COMMIT, Rules, branches, october
from dream_rsi.binpack.task import FixtureRuntime
from dream_rsi.core import Node, World

METHOD = '''import json, os
from dream_rsi.policy.api import LLMDesignedMethod, SimResult, finalize_result

RECORDED = json.loads(os.environ["BINPACK_RECORDED"])


class OptimalPolicy(LLMDesignedMethod):
    NAME = "recorded_batches"

    def solve(self, question, budget=None):
        question.reset()
        for batch in RECORDED[question.store.path.parent.name][str(float(self.config.get("beta", 0.5)))]:
            legal = set(question.legal_actions())
            assert all(cell in legal for cell in batch), (batch, sorted(legal))
            question.probe_batch(batch)
        return finalize_result(question, SimResult())
'''


def cell_id(branch, attempt):
    return f"b{branch}_a{attempt}"


def raw_trace(world):
    def cell(result):
        ok = result["valid"]
        return {"evaluated": True, "combined_score": result["score"], "n_valid": int(ok), "n_total": 1,
                "sol_times_ms": [None], "valids": [ok], "max_gaps": [None],
                "error": None if ok else result["diagnostics"] or "invalid"}

    nodes = []
    for branch, chain in enumerate(branches(world)):
        for attempt, node in enumerate(chain):
            nodes.append({"id": cell_id(branch, attempt), "branch": branch, "attempt": attempt,
                          "parent_id": cell_id(branch, attempt - 1) if attempt else None, "intent": "", "tags": [],
                          "path": f"/{branch}/{attempt}", "status": "done",
                          "raw": cell(node.record()["result"])})
    return {"version": 1, "workspace": "", "exported_at": "", "n_problems": 1,
            "baseline": cell(world.root.record()["result"]), "nodes": nodes}


def official(checkout, worlds, score, rules):
    """Run the unmodified official beta sweep on the recorded cells."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        recorded = {}
        for world in worlds:
            trace = root / "pool" / world.id / "raw_scores.json"
            trace.parent.mkdir(parents=True)
            trace.write_text(json.dumps(raw_trace(world)))
        for trajectory in score["trajectories"]:
            recorded.setdefault(trajectory["world"], {})[str(float(trajectory["beta"]))] = [
                [cell_id(*cell) for cell in batch] for batch in trajectory["cells"]]
        (root / "method.py").write_text(METHOD)
        environment = {"PATH": os.defpath, "BINPACK_RECORDED": json.dumps(recorded),
                       "DRSI_REPLAY_MAX_WORKERS": str(rules.workers)}
        subprocess.run([sys.executable, str(checkout / "dream_rsi/learning/heuristic_search/eval.py"),
                        str(root / "method.py"), "--trace-pool", str(root / "pool"), "--result-dir",
                        str(root / "out"), "--beta-sweep"], env=environment, check=True, capture_output=True, text=True)
        return json.loads((root / "out" / "beta_sweep.json").read_text())


def compare(checkout, worlds, score, rules):
    sweep = official(checkout, worlds, score, rules)
    if score["pareto"] != sweep["pareto"]:
        raise AssertionError(f"pareto differs:\nours     {score['pareto']}\nofficial {sweep['pareto']}")
    for ours, theirs in zip(score["grid"], sweep["grid"]):
        left = {row["name"]: row for row in ours["per_trace"]}
        for row in theirs["per_trace"]:
            for key in ("best", "total_budget", "decision_rounds", "effective_sequential_rounds", "batch_sizes",
                        "run_best", "n_evaluated"):
                if left[row["name"]][key] != row[key]:
                    raise AssertionError(f"{row['name']} {key}: ours {left[row['name']][key]} official {row[key]}")
    return sweep["pareto"]


def random_world(rng, name):
    lengths = [rng.randint(1, 4) for _ in range(rng.randint(1, 4))]
    cells = [(branch, attempt) for branch, length in enumerate(lengths) for attempt in range(length)]
    cells.sort(key=lambda cell: (cell[1], cell[0]))
    score = rng.choice([lambda: 0.0, lambda: rng.choice([0.0, rng.uniform(95, 103)]), lambda: rng.uniform(99, 103)])

    def result(value):
        return {"valid": value > 0, "score": value, "metrics": {}, "diagnostics": "" if value else "invalid"}

    nodes, last = [Node.create("root", None, 0, "", "", result(100.0))], {}
    for branch, _ in cells:
        identifier = f"n{len(nodes)}"
        nodes.append(Node.create(identifier, last.get(branch, "root"), len(nodes), "", "", result(score())))
        last[branch] = identifier
    return World(name, tuple(nodes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True, help=f"google-research/dream-rsi at {OFFICIAL_COMMIT}")
    parser.add_argument("--cases", type=int, default=25)
    parser.add_argument("--block", type=Path, help="also recheck the sealed predictions of a block output")
    args = parser.parse_args()
    runtime, rng, compared, sentinels = FixtureRuntime(), random.Random(20261130), 0, 0
    policies = [*fixed_policies().values(), fixed_stop(2, 1), fixed_stop(4, 2)]
    for case in range(args.cases):
        rules = Rules(workers=rng.choice([1, 2, 3]), max_discoveries=rng.choice([2, 4, 6]))
        worlds = [random_world(rng, f"iter{index:03d}") for index in range(rng.choice([1, 2, 3]))]
        policy = policies[case % len(policies)]
        score = october(worlds, policy, runtime, rules)
        pareto = compare(args.checkout, worlds, score, rules)
        sentinels += not pareto["n_traces_scored"]
        compared += 1
    result = {"official_commit": OFFICIAL_COMMIT, "random_cases_identical": compared, "sentinel_cases": sentinels}
    if args.block:
        sealed = json.loads((args.block / "sealed.json").read_text())
        protocol = json.loads((args.block / "protocol.json").read_text())
        world = World.restore(json.loads((args.block / "archives" / "ranking.json").read_text())["world"])
        rules = Rules(workers=protocol["workers"], max_discoveries=protocol["max_discoveries"])
        result["block_policies_identical"] = []
        for name, prediction in sealed["predictions"].items():
            if "october_detail" in prediction:
                compare(args.checkout, [world], prediction["october_detail"], rules)
                result["block_policies_identical"].append(name)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
