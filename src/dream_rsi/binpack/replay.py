"""Replay one frozen archive under the September and October rules.

Both rules drive the same ``select(observation)`` program with the same cap on
requested discoveries. September exposes the root and every revealed leaf, so a
request may have no recorded continuation. October exposes only recorded
continuations, as ``TraceEnv.legal_actions`` does in replay mode.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, replace
import hashlib
import math
import os
from pathlib import Path

from ..core import Config, Node, World, objective, validate_action
from ..policy import PolicyError, PolicySession

OFFICIAL_COMMIT = "8ec35bd2538220517ce1bfca4282db21b8c518db"
OFFICIAL_EVAL_SHA256 = "a7dd979919350dada6fae417545ae717815075815b28b351b02d5da2f60eebf4"
OFFICIAL_PENALTY = 0.05
_OFFICIAL_NAMES = ("DEFAULT_PARALLELISM_PENALTY", "_MIN_EVAL_FOR_AUC", "_parallelism_penalty_weight",
                   "_trace_auc", "_pareto_summary")


def load_official():
    """Execute only the pure scoring definitions of the pinned official eval.py."""
    path = Path(__file__).with_name("official") / "eval.py"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != OFFICIAL_EVAL_SHA256:
        raise RuntimeError("vendored official eval.py does not match its pinned SHA-256")
    overrides = [name for name in os.environ if name.startswith("DRSI_")]
    if overrides:
        raise RuntimeError(f"official scoring must not inherit environment overrides: {overrides}")
    body = []
    for node in ast.parse(raw).body:
        name = node.name if isinstance(node, ast.FunctionDef) else (
            node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None)
        if name in _OFFICIAL_NAMES:
            body.append(node)
    if len(body) != len(_OFFICIAL_NAMES):
        raise RuntimeError("official scoring definitions are incomplete")
    namespace = {"os": os}
    future = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(body=future + body, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


_OFFICIAL = load_official()
pareto_summary = _OFFICIAL["_pareto_summary"]


@dataclass(frozen=True)
class Rules:
    workers: int = 2
    max_discoveries: int = 4
    beta1: float = 0.01
    beta2: float = 0.01
    betas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    deployed_beta: float = 0.5
    policy_timeout: float = 30

    @property
    def core(self):
        return Config(workers=self.workers, online_rounds=self.max_discoveries,
                      replay_rounds=self.max_discoveries, beta1=self.beta1, beta2=self.beta2,
                      policy_timeout=self.policy_timeout)


def branches(world):
    """Root-to-leaf chains in creation order: grid cell (branch, attempt)."""
    following = {node.parent: node for node in world.nodes[1:] if node.parent != world.root.id}
    chains = []
    for node in world.nodes[1:]:
        if node.parent == world.root.id:
            chain = [node]
            while chain[-1].id in following:
                chain.append(following[chain[-1].id])
            chains.append(chain)
    return chains


def observe(nodes, batches, spent, rules, beta, legal):
    by_parent = {node.parent for node in nodes if node.parent is not None}
    position = {}
    opened = 0
    records = []
    for node in nodes:
        if node.parent is None:
            branch, attempt = None, None
        elif node.parent == nodes[0].id:
            branch, attempt = opened, 0
            opened += 1
        else:
            branch, attempt = position[node.parent][0], position[node.parent][1] + 1
        position[node.id] = (branch, attempt)
        result = node.record()["result"]
        records.append({"id": node.id, "parent": node.parent, "ordinal": node.ordinal,
                        "branch": branch, "attempt": attempt, "is_leaf": node.id not in by_parent,
                        "result": {key: result[key] for key in ("score", "valid", "diagnostics")}})
    return {"nodes": records, "root": nodes[0].id, "legal_parents": legal, "history": [],
            "batches": [list(batch) for batch in batches], "round": len(batches),
            "discoveries_made": spent, "discoveries_remaining": rules.max_discoveries - spent,
            "config": {"workers": rules.workers, "max_discoveries": rules.max_discoveries,
                       "beta": beta, "beta1": rules.beta1, "beta2": rules.beta2}}


def frontier(nodes):
    inner = {node.parent for node in nodes if node.parent is not None}
    return [node.id for node in nodes if node.parent is None or node.id not in inner]


def rollout(world, policy, runtime, rules, *, masked, beta):
    """Reveal recorded continuations only; IDs follow reveal order as they do online."""
    children = {}
    for node in world.nodes[1:]:
        children.setdefault(node.parent, []).append(node)
    original = {"root": world.root.id}
    revealed = (replace(world.root, id="root", parent=None, ordinal=0),)
    used, batches, requests, cells, steps = set(), [], [], [], []
    masked_requests, spent, stop = 0, 0, None
    chain_index = {node.id: (b, a) for b, chain in enumerate(branches(world)) for a, node in enumerate(chain)}

    def continuation(parent, taken=()):
        return next((node for node in children.get(original[parent], ())
                     if node.id not in used and node.id not in taken), None)

    with PolicySession(runtime, policy, timeout=rules.policy_timeout) as session:
        while True:
            if spent >= rules.max_discoveries:
                stop = "max_discoveries"
                break
            complete = len(used) == len(world.nodes) - 1
            visible = frontier(revealed)
            if masked:
                visible = [parent for parent in visible if continuation(parent) is not None]
                if not visible:
                    stop = "no_recorded_continuation"
                    break
            action = validate_action(
                session.select(observe(revealed, batches, spent, rules, beta, visible)),
                revealed, rules.workers)[:rules.max_discoveries - spent]
            if not action:
                stop = "policy_stop"
                break
            additions, batch_cells, kept = [], [], []
            for parent in action:
                node = continuation(parent, {item.id for _, item in additions})
                if masked and node is None:
                    masked_requests += 1
                    continue
                kept.append(parent)
                requests.append({"round": len(batches) + 1, "parent": parent,
                                 "parent_archive_id": original[parent], "covered": node is not None,
                                 "after_end_of_archive": complete})
                if node is not None:
                    additions.append((parent, node))
                    batch_cells.append(chain_index[node.id])
            if masked and not kept:
                stop = "all_requests_masked"
                break
            if not masked and complete:
                stop = "archive_fully_revealed"
                break
            for parent, node in additions:
                name = f"n{len(revealed)}"
                original[name] = node.id
                used.add(node.id)
                revealed += (replace(node, id=name, parent=parent, ordinal=len(revealed)),)
            batches.append(tuple(kept))
            cells.append(batch_cells)
            steps.append({"paid": len(kept), "scores": [node.score for _, node in additions]})
            spent += len(kept)
    return {"stop": stop, "requests": requests, "masked_requests": masked_requests,
            "batches": [list(batch) for batch in batches], "cells": cells,
            "revealed": [original[node.id] for node in revealed[1:]],
            "steps": steps, "best_quality": max(node.score for node in revealed), "nodes": revealed}


def public(result):
    return {key: value for key, value in result.items() if key != "nodes"}


def september(world, policy, runtime, rules):
    result = rollout(world, policy, runtime, rules, masked=False, beta=rules.deployed_beta)
    k = len(result["batches"])
    return {**public(result), "N": len(result["revealed"]), "k": k,
            "score": objective(result["nodes"], k, rules.core)}


def october_row(world, result, rules):
    scores = {node.id: node.score for node in world.nodes}
    best = 0.0
    for cell in result["revealed"]:
        best = max(best, scores[cell])
    rounds = sum(math.ceil(len(batch) / rules.workers) for batch in result["cells"])
    return {"name": world.id, "best": best, "total_budget": len(result["revealed"]),
            "decision_rounds": len(result["cells"]), "effective_sequential_rounds": rounds,
            "batch_sizes": [len(batch) for batch in result["cells"]],
            "run_best": max((node.score for node in world.nodes[1:]), default=0.0),
            "n_evaluated": len(world.nodes) - 1}


def october(worlds, policy, runtime, rules):
    """Official five-beta reward, with the sentinel separated from an interpretable score."""
    grid, trajectories = [], []
    for beta in rules.betas:
        row = {"beta": beta, "status": "ok", "per_trace": []}
        try:
            for world in worlds:
                result = rollout(world, policy, runtime, rules, masked=True, beta=beta)
                row["per_trace"].append(october_row(world, result, rules))
                trajectories.append({"beta": beta, "world": world.id, **public(result)})
        except PolicyError as error:
            row = {"beta": beta, "status": "error", "error": str(error)}
        grid.append(row)
    summary = pareto_summary(grid)
    if abs(summary["parallelism_weight"] - OFFICIAL_PENALTY) > 1e-12:
        raise RuntimeError("official parallelism penalty is not 0.05")
    deployed = pareto_summary([row for row in grid if row["beta"] == rules.deployed_beta])
    errors = [row["beta"] for row in grid if row["status"] != "ok"]
    unscored = [world.id for world in worlds
                if world.id not in {entry["name"] for entry in summary["per_trace"]}]
    reason = None
    if errors:
        reason = f"policy failed at beta {errors}; the official workflow disqualifies it"
    elif not summary["n_traces_scored"]:
        reason = "no admissible trace; the official reward is a sentinel"
    return {"reward": None if reason else summary["reward"], "undefined_reason": reason,
            "official_returned_reward": summary["reward"], "is_sentinel": not summary["n_traces_scored"],
            "unscored_worlds": unscored, "deployed_beta_reward": None if reason else deployed["reward"],
            "pareto": summary, "grid": grid, "trajectories": trajectories}


def coverage(result):
    total = len(result["requests"])
    covered = sum(request["covered"] for request in result["requests"])
    first = next((index for index, request in enumerate(result["requests"]) if not request["covered"]), None)
    return {"requests": total, "covered_by_same_lineage": covered,
            "fraction": covered / total if total else None,
            "requests_before_first_uncovered": total if first is None else first,
            "requests_after_end_of_archive": sum(r["after_end_of_archive"] for r in result["requests"]),
            "uncovered": [r for r in result["requests"] if not r["covered"]]}


def archive_diagnostics(world):
    scores = [node.score for node in world.nodes[1:]]
    valid = [node.record()["result"]["valid"] for node in world.nodes[1:]]
    best = max(scores, default=0.0)
    notes = []
    if best <= 0:
        notes.append("october: run_best <= 0, trace skipped by the official scorer")
    if len(scores) < 2:
        notes.append("october: fewer than two evaluated cells, trace skipped by the official scorer")
    if len({round(score, 9) for score in scores}) <= 1:
        notes.append("all recorded discoveries have the same score; quality cannot separate policies")
    if best <= world.root.score:
        notes.append("no recorded discovery improves on the Best Fit root")
    if best > 0 and min((s for s, ok in zip(scores, valid) if ok), default=0.0) / best > 0.95:
        notes.append("october: attainment of every valid cell exceeds 0.95; the reward mostly ranks request counts")
    return {"world": world.id, "discoveries": len(scores), "valid": sum(valid), "best": best,
            "root": world.root.score, "branch_lengths": [len(chain) for chain in branches(world)],
            "october_scorable": best > 0 and len(scores) >= 2, "notes": notes}


def synthetic_worlds(rules):
    """Trusted trees used only to check that panel programs behave differently."""
    lengths = range(rules.max_discoveries, 0, -1)
    patterns = {"rising": lambda b, a: 100.2 + 0.3 * a + 0.1 * b,
                "falling": lambda b, a: 100.9 - 0.4 * a - 0.1 * b,
                "failures": lambda b, a: 0.0 if (b + a) % 2 == 0 else 100.4 + 0.1 * a,
                "late-branch": lambda b, a: 99.0 + 0.8 * b + 0.2 * a}
    worlds = []
    for name, score in patterns.items():
        nodes = [Node.create("root", None, 0, "", "", {"valid": True, "score": 100.0, "metrics": {}, "diagnostics": ""})]
        last = {}
        for attempt in range(rules.max_discoveries):
            for branch, length in enumerate(lengths):
                if attempt < length:
                    value = score(branch, attempt)
                    identifier = f"n{len(nodes)}"
                    nodes.append(Node.create(identifier, last.get(branch, "root"), len(nodes), "", "",
                                             {"valid": value > 0, "score": value, "metrics": {}, "diagnostics": ""}))
                    last[branch] = identifier
        worlds.append(World(f"synthetic-{name}", tuple(nodes)))
    return tuple(worlds)
