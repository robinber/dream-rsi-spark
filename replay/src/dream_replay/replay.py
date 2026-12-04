"""Replay of declarative policies on recorded trees, and the official October score.

The rollout follows M3 `dream_rsi.binpack.replay.rollout` at W = 1: a request reveals the next unused
recorded child of the archive node behind the requested parent; revealed nodes are renamed in reveal
order. The ranking score is the official October reward, computed by `_pareto_summary` and
`_trace_auc` executed from the hash-checked upstream eval.py that M3 loads.
"""
from __future__ import annotations

import math

from dream_rsi.binpack.replay import OFFICIAL_PENALTY, pareto_summary

from .policies import decide, legal_parents

BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)
WORKERS = 1
TIE_TOLERANCE = 1e-12


def node_score(node):
    """Task score of a recorded node for the upstream scorers: colors saved, 0 when invalid or lost."""
    return node["saved"] if node["valid"] else 0


def rollout(world, spec, budget, masked):
    """world: recorded nodes, root first, each with id, parent, ordinal, valid, saved."""
    children = {}
    for node in world[1:]:
        children.setdefault(node["parent"], []).append(node)
    root = world[0]
    original = {"root": root["id"]}
    revealed = [{**root, "id": "root", "parent": None, "ordinal": 0}]
    used, outcomes, requests, cells, decisions = set(), [], [], [], []
    stop = None

    def continuation(parent):
        return next((node for node in children.get(original[parent], ()) if node["id"] not in used), None)

    while True:
        if len(outcomes) >= budget:
            stop = "max_discoveries"
            break
        complete = len(used) == len(world) - 1
        legal = legal_parents(revealed)
        if masked:
            legal = [parent for parent in legal if continuation(parent) is not None]
            if not legal:
                stop = "no_recorded_continuation"
                break
        parent = decide(spec, revealed, legal, outcomes)
        decisions.append(parent)
        if parent is None:
            stop = "policy_stop"
            break
        node = continuation(parent)
        requests.append({"call": len(outcomes) + 1, "parent": parent, "parent_archive_id": original[parent],
                         "covered": node is not None, "after_end_of_archive": complete})
        if not masked and complete:
            stop = "archive_fully_revealed"
            break
        if node is None:
            outcomes.append(None)
            cells.append([])
            continue
        name = f"n{len(revealed)}"
        original[name] = node["id"]
        used.add(node["id"])
        revealed.append({**node, "id": name, "parent": parent, "ordinal": len(revealed)})
        outcomes.append(node["saved"] if node["valid"] else None)
        cells.append([node["id"]])
    return {"stop": stop, "requests": requests, "decisions": decisions, "outcomes": outcomes,
            "revealed": [original[node["id"]] for node in revealed[1:]], "cells": cells, "paid": len(outcomes)}


def october_row(world, result, *, fill=None):
    """Per-trace row of the official replay, W = 1. `fill` scores uncovered requests (sensitivity only)."""
    scores = {node["id"]: node_score(node) for node in world}
    best = 0.0
    for cell in result["revealed"]:
        best = max(best, scores[cell])
    uncovered = sum(not request["covered"] for request in result["requests"])
    if fill is not None and uncovered:
        best = max(best, fill)
    batches = [batch for batch in result["cells"] if batch] if fill is None else [[None]] * result["paid"]
    return {"name": world[0].get("world", "world"), "best": float(best),
            "total_budget": len(result["revealed"]) if fill is None else result["paid"],
            "decision_rounds": len(batches),
            "effective_sequential_rounds": sum(math.ceil(len(batch) / WORKERS) for batch in batches),
            "batch_sizes": [len(batch) for batch in batches],
            "run_best": float(max((scores[node["id"]] for node in world[1:]), default=0)),
            "n_evaluated": len(world) - 1}


def official(worlds, spec, budget, convention="october_masked"):
    """Official five-beta reward. Policies of this language ignore beta: one rollout serves the five rows."""
    masked = convention == "october_masked"
    rows, rollouts = [], []
    for index, world in enumerate(worlds):
        named = [{**world[0], "world": f"archive-{index}"}, *world[1:]]
        result = rollout(named, spec, budget, masked=masked)
        fill = None
        if convention == "october_optimistic":
            fill = max((node_score(node) for node in world[1:]), default=0)
        elif convention == "october_pessimistic":
            fill = 0
        rows.append(october_row(named, result, fill=fill))
        rollouts.append(result)
    grid = [{"beta": beta, "status": "ok", "per_trace": [dict(row) for row in rows]} for beta in BETAS]
    summary = pareto_summary(grid)
    if abs(summary["parallelism_weight"] - OFFICIAL_PENALTY) > 1e-12:
        raise RuntimeError("official parallelism penalty is not 0.05")
    defined = summary["n_traces_scored"] > 0
    return {"reward": summary["reward"] if defined else None, "official_returned_reward": summary["reward"],
            "is_sentinel": not defined, "auc": summary["auc"], "parallel_penalty": summary["parallel_penalty"],
            "per_trace": summary["per_trace"], "rollouts": rollouts}


def september(worlds, spec, budget):
    """Historical objective max(score) - 0.01 N + 0.01 N / max(1, k), mean over archives, unmasked."""
    values, rollouts = [], []
    for world in worlds:
        result = rollout(world, spec, budget, masked=False)
        scores = {node["id"]: node_score(node) for node in world}
        revealed = result["revealed"]
        rounds = len(result["cells"])
        best = max([0, *(scores[cell] for cell in revealed)])
        values.append(best - 0.01 * len(revealed) + 0.01 * len(revealed) / max(1, rounds))
        rollouts.append(result)
    return {"score": sum(values) / len(values), "per_trace": values, "rollouts": rollouts}


def coverage(rollouts):
    requests = [request for result in rollouts for request in result["requests"]]
    covered = sum(request["covered"] for request in requests)
    first = []
    for result in rollouts:
        index = next((i for i, request in enumerate(result["requests"]) if not request["covered"]), None)
        first.append(len(result["requests"]) if index is None else index)
    return {"requests": len(requests), "covered": covered,
            "fraction": covered / len(requests) if requests else None,
            "requests_before_first_uncovered": first,
            "after_end_of_archive": sum(request["after_end_of_archive"] for request in requests)}


def top_set(scores, order):
    """Policies tied at the maximum; undefined scores tie with each other and rank below defined ones."""
    defined = {name: value for name, value in scores.items() if value is not None}
    if not defined:
        return list(order)
    best = max(defined.values())
    return [name for name in order if name in defined and abs(defined[name] - best) <= TIE_TOLERANCE]
