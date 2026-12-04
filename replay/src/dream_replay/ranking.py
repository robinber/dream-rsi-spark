"""Sealed replay predictions: selection weights from pairs of archives, with the frozen checks."""
from __future__ import annotations

from itertools import combinations

from .replay import coverage, official, rollout, september, top_set

PAIR_SIZE = 2


def constant(archive, value=1):
    """Every node, root included, valid with the same score."""
    return [{**node, "valid": True, "saved": value} for node in archive]


def covering_checks(archive, online, panel, budget):
    """On a covering world: full coverage, masked = unmasked = online, exactly `budget` cells per policy."""
    problems = []
    for name, spec in panel.items():
        masked = rollout(archive, spec, budget, masked=True)
        unmasked = rollout(archive, spec, budget, masked=False)
        cells = {node["id"]: node["cell"] for node in archive}
        replayed = [cells[node] for node in masked["revealed"]]
        if replayed != online[name]:
            problems.append(f"{name}: masked replay differs from the online search")
        if masked["revealed"] != unmasked["revealed"]:
            problems.append(f"{name}: masked and unmasked replays differ")
        if masked["paid"] != budget or len(masked["revealed"]) != budget:
            problems.append(f"{name}: reveals {len(masked['revealed'])} cells, not {budget}")
        if not all(request["covered"] for request in unmasked["requests"]):
            problems.append(f"{name}: an uncovered request on a covering world")
    return problems


def pair_predictions(archives, panel, budget, size=PAIR_SIZE, incumbent=None):
    """Official October reward of every policy on every set of `size` archives, top set and tie-shared weights."""
    order = list(panel)
    rows = []
    for subset in combinations(range(len(archives)), size):
        chosen = [archives[index] for index in subset]
        rewards = {name: official(chosen, spec, budget)["reward"] for name, spec in panel.items()}
        sept = {name: september(chosen, spec, budget)["score"] for name, spec in panel.items()}
        top = top_set(rewards, order)
        bottom = top_set({name: (-value if value is not None else None) for name, value in rewards.items()}, order)
        top_sept = top_set(sept, order)
        flat_archives = [constant(a) for a in chosen]
        flat = {name: official(flat_archives, spec, budget) for name, spec in panel.items()}
        flat_full = all(r["paid"] == budget and len(r["revealed"]) == budget
                        for item in flat.values() for r in item["rollouts"])
        flat = {name: item["reward"] for name, item in flat.items()}
        rows.append({"archives": list(subset), "october": rewards, "top": top, "bottom": bottom,
                     "fully_tied": len(top) == len(order), "undefined": all(v is None for v in rewards.values()),
                     "september": sept, "top_september": top_sept,
                     "constant_scores_top": top_set(flat, order), "constant_scores_full_budget": flat_full,
                     "constant_scores_tie_holds": (len(top_set(flat, order)) == len(order)) if flat_full else None})
    return {"pairs": rows, "weights": weights([row["top"] for row in rows], order),
            "weights_bottom": weights([row["bottom"] for row in rows], order),
            "weights_september": weights([row["top_september"] for row in rows], order),
            "weights_incumbent_kept": weights([[incumbent] if incumbent in row["top"] else row["top"]
                                               for row in rows], order),
            "weights_constant_scores": weights([row["constant_scores_top"] for row in rows], order),
            "constant_scores_tie_failures": sum(row["constant_scores_tie_holds"] is False for row in rows),
            "fully_tied_pairs": sum(row["fully_tied"] for row in rows),
            "undefined_pairs": sum(row["undefined"] for row in rows),
            "modal_policy_share": max(sum(name in row["top"] for row in rows) for name in order) / len(rows),
            "same_policy_tops_every_pair": next((name for name in order if all(row["top"] == [name] for row in rows)),
                                                None)}


def weights(tops, order):
    """Selection frequency of each policy, ties sharing one unit of weight equally."""
    total = {name: 0.0 for name in order}
    for top in tops:
        for name in top:
            total[name] += 1 / len(top)
    return {name: value / len(tops) for name, value in total.items()}


def leave_one_archive_out(archives, panel, budget):
    """Archive sensitivity: the weights again without each archive in turn."""
    result = []
    for skipped in range(len(archives)):
        kept = [archive for index, archive in enumerate(archives) if index != skipped]
        result.append({"without": skipped, "weights": pair_predictions(kept, panel, budget)["weights"]})
    return result


def random_archive_diagnostic(archives, panel, budget, incumbent=None):
    """Secondary: real coverage, constant-score preference and pair weights on random partial archives."""
    predictions = pair_predictions(archives, panel, budget, incumbent=incumbent)
    per_policy = {}
    for name, spec in panel.items():
        results = [rollout(archive, spec, budget, masked=False) for archive in archives]
        masked = [rollout(archive, spec, budget, masked=True) for archive in archives]
        per_policy[name] = {"coverage": coverage(results),
                            "fully_covered_archives": sum(all(r["covered"] for r in result["requests"])
                                                          and result["paid"] == budget for result in results),
                            "masked_cells_revealed": [len(result["revealed"]) for result in masked],
                            "masked_stops": [result["stop"] for result in masked]}
    order = list(panel)
    conventions = {}
    for convention in ("october_optimistic", "october_pessimistic"):
        tops = [top_set({name: official([archives[i] for i in row["archives"]], spec, budget, convention)["reward"]
                         for name, spec in panel.items()}, order) for row in predictions["pairs"]]
        conventions[convention] = weights(tops, order)
    return {**predictions, "policies": per_policy, "weights_by_missing_child_convention": conventions,
            "note": "masked official replay hides parents without a recorded child; the optimistic and pessimistic "
                    "conventions charge such requests and credit them the archive best or 0"}


def covering_world_summary(archive, online, panel):
    cells = len(archive) - 1
    logical = sum(len(online[name]) for name in panel)
    return {"cells": cells, "logical_calls": logical, "calls_saved_by_sharing": logical - cells,
            "run_best": max((node["saved"] if node["valid"] else 0 for node in archive[1:]), default=0)}
