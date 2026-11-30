"""The four frozen search policies and the development-tuned fixed control."""
from __future__ import annotations

from ..core import INITIAL_POLICY
from ..policy import Policy, PolicyError
from .replay import october, rollout, september, synthetic_worlds

HISTORICAL_NAME = "historical_20260917"
PANEL_ORDER = ("independent", "best_leaf", "fixed_september", "revised", HISTORICAL_NAME)
PANEL_SIZE = 4
HISTORICAL_SHA256 = "fe8ab459cd2a86a8c24fd39f55a2df5d4ca9d08b9f4d14930d31c6feee6f5f4a"
HISTORICAL_PROVENANCE = {
    "path": "evidence/spark-standalone-20260917/selected_policy.py", "sha256": HISTORICAL_SHA256,
    "commit": "e73862b68425a1cecc152ab0f0890c77a4dfda7c", "origin": "revision-1-1 of the 2026-09-17 CUDA pilot",
    "rule": "used only when this block's single revision is invalid or duplicates another panel policy; "
            "its results are never credited to that revision, and its September cost is not in this ledger"}
HISTORICAL = '''def select(observation):
    width = observation["config"]["workers"]
    root = observation["root"]
    
    # Extract previous actions to determine current round
    batches = observation.get("batches", [])
    current_round = len(batches)
    
    # Stop after the first batch to preserve root score and avoid penalized exploration
    # This is based on evidence that children of root often fail and cost is non-trivial
    if current_round >= 1:
        return []
    
    # Initial round: explore root
    return [root]'''

INDEPENDENT = '''def select(observation):
    root = observation["root"]
    return [root] if root in observation["legal_parents"] else []
'''

BEST_LEAF = '''INITIAL_BRANCHES = 2


def select(observation):
    root = observation["root"]
    legal = observation["legal_parents"]
    nodes = observation["nodes"]
    opened = sum(node["parent"] == root for node in nodes)
    if opened < INITIAL_BRANCHES and root in legal:
        return [root]
    leaves = [node for node in nodes if node["id"] != root and node["id"] in legal]
    if not leaves:
        return []
    best = max(leaves, key=lambda node: (node["result"]["valid"], node["result"]["score"], -node["ordinal"]))
    return [best["id"]]
'''

_FIXED_STOP = INITIAL_POLICY.replace("def select(observation):", "def september(observation):") + '''

MAX_DISCOVERIES = {max_discoveries}
PATIENCE = {patience}


def select(observation):
    nodes = observation["nodes"]
    made = len(nodes) - 1
    best = max(node["result"]["score"] for node in nodes)
    first_best = next(node["ordinal"] for node in nodes if node["result"]["score"] == best)
    if made >= MAX_DISCOVERIES or made - first_best >= PATIENCE:
        return []
    return september(observation)[:MAX_DISCOVERIES - made]
'''


def fixed_policies():
    return {"independent": Policy("independent", INDEPENDENT), "best_leaf": Policy("best_leaf", BEST_LEAF),
            "fixed_september": Policy("fixed_september", INITIAL_POLICY)}


def historical_policy():
    policy = Policy(HISTORICAL_NAME, HISTORICAL)
    if policy.sha256 != HISTORICAL_SHA256:
        raise RuntimeError("the historical policy does not match its pinned SHA-256")
    return policy


def fixed_stop(max_discoveries, patience):
    return Policy("fixed_stop", _FIXED_STOP.format(max_discoveries=max_discoveries, patience=patience))


def first_crossing(steps, target, limit):
    """Paid discoveries when the target is first reached; a started batch is paid in full."""
    paid = 0
    for step in steps:
        paid += step["paid"]
        if paid > limit:
            return None
        if any(score >= target for score in step["scores"]):
            return paid
    return None


def tune_stop(worlds, runtime, rules, target, grid):
    """Development only: reach the target with fewest calls, else best quality, then fewest calls."""
    rows = []
    for limit in grid["max_discoveries"]:
        for patience in grid["patience"]:
            policy = fixed_stop(limit, patience)
            paid, quality, requested, uncovered = [], [], 0, 0
            for world in worlds:
                result = rollout(world, policy, runtime, rules, masked=False, beta=rules.deployed_beta)
                paid.append(first_crossing(result["steps"], target, rules.max_discoveries))
                quality.append(result["best_quality"])
                requested += len(result["requests"])
                uncovered += sum(not request["covered"] for request in result["requests"])
            rows.append({"max_discoveries": limit, "patience": patience, "policy_sha256": policy.sha256,
                         "paid_to_target": paid, "reached": sum(p is not None for p in paid),
                         "quality": quality, "mean_quality": sum(quality) / len(quality),
                         "requested": requested, "uncovered_requests": uncovered})

    def preference(row):
        return (-row["reached"], sum(p for p in row["paid_to_target"] if p is not None),
                -round(row["mean_quality"], 9), row["requested"], row["max_discoveries"], row["patience"])

    chosen = min(rows, key=preference)
    return fixed_stop(chosen["max_discoveries"], chosen["patience"]), {"chosen": chosen, "grid": rows}


def signature(policy, worlds, runtime, rules):
    return [rollout(world, policy, runtime, rules, masked=False, beta=rules.deployed_beta)["batches"]
            for world in worlds]


def distinctness(policies, runtime, rules, archives=()):
    """Pairwise behavioral differences on trusted synthetic trees and on recorded archives."""
    synthetic = synthetic_worlds(rules)
    marks = {name: (signature(policy, synthetic, runtime, rules),
                    signature(policy, archives, runtime, rules)) for name, policy in policies.items()}
    names = list(policies)
    pairs = []
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            pairs.append({"pair": [left, right],
                          "same_source": policies[left].sha256 == policies[right].sha256,
                          "same_on_synthetic": marks[left][0] == marks[right][0],
                          "same_on_archives": marks[left][1] == marks[right][1] if archives else None})
    return {"synthetic_worlds": [world.id for world in synthetic], "pairs": pairs,
            "criterion": "same source SHA-256, or the same ordered batches on every synthetic tree",
            "synthetic_batches": {name: mark[0] for name, mark in marks.items()},
            "all_distinct_on_synthetic": not any(p["same_on_synthetic"] or p["same_source"] for p in pairs)}


def duplicates_of(name, distinct):
    return [other for pair in distinct["pairs"] if name in pair["pair"]
            and (pair["same_source"] or pair["same_on_synthetic"]) for other in pair["pair"] if other != name]


def validate_revision(policy, world, runtime, rules):
    """Frozen admission rule, decided on synthetic trees and the development archive only."""
    record = {"status": "accepted", "reason": None, "duplicate_of": []}
    try:
        distinct = distinctness({**fixed_policies(), policy.name: policy}, runtime, rules, (world,))
        sept = september(world, policy, runtime, rules)
        octo = october([world], policy, runtime, rules)
    except PolicyError as error:
        return {**record, "status": "invalid", "reason": f"PolicyError: {error}"[:500]}
    failed = [row["beta"] for row in octo["grid"] if row["status"] != "ok"]
    record.update(distinctness=distinct, development_september=sept["score"],
                  development_october=octo["reward"], duplicate_of=duplicates_of(policy.name, distinct))
    if failed:
        record.update(status="invalid", reason=f"replay failed at beta {failed}")
    elif record["duplicate_of"]:
        record.update(status="duplicate", reason=f"same behavior as {record['duplicate_of']} on every synthetic tree")
    return record
