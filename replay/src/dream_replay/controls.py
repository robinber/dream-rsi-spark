"""Synthetic controls of the covering-world pipeline, CPU only, no graphs, no model.

A synthetic program has a latent quality q (colors saved per blind graph). Its working-set saving is a
noisy measure of q and its blind outcome another. The same shared-world rollouts, official ranking on
pairs of archives, sealed weights, final-program rule and primary contrast as the real campaign are used.
"""
from __future__ import annotations

import random

from dream_coloring.graphs import digest

from .analysis import analyze, gain, interval_at
from .policies import FIXED_PANEL, PANEL_ORDER, decide, legal_parents
from .ranking import covering_checks, pair_predictions
from .search import online, outcomes_of, recorder_chooser
from .world import as_archive, final_program, rollout

WORKING, BASE, BUDGET = 1024, 9.0, 8
MODELS = {
    "null_unheritable": {"heritable": False, "valid": 0.95, "jump": 0.08},
    "v3_like_heritable": {"heritable": True, "valid": 0.95, "jump": 0.08},
    "rare_heritable": {"heritable": True, "valid": 0.95, "jump": 0.02},
}


def _rng(*parts):
    return random.Random(int(digest("|".join(str(part) for part in parts)), 16))


def _mutation(rng, base, jump):
    """Shaped on the 16 v3 root children: ~30% much worse, most close, a few jumps of 0.05-0.14 per graph."""
    u = rng.random()
    if u < 0.30:
        return base - rng.uniform(0.2, 1.3)
    if u < 1 - jump:
        return base + rng.gauss(0.0, 0.02)
    return base + rng.uniform(0.05, 0.14)


def generator(model, tag):
    spec = MODELS[model]

    def generate(parent, path):
        rng = _rng(tag, path)
        if rng.random() >= spec["valid"]:
            return {"valid": False, "saved": None, "q": None}
        q = _mutation(rng, parent["q"] if spec["heritable"] else 0.0, spec["jump"])
        return {"valid": True, "saved": round(WORKING * (q + rng.gauss(0, 0.005))), "q": q}
    return generate


def covering_world(model, tag, panel):
    cells = {"": {"valid": True, "saved": 0, "q": 0.0}}
    generate = generator(model, tag)
    paths, finals = {}, {}
    for name, spec in panel.items():
        result = rollout(cells, spec, BUDGET, generate)
        paths[name] = result["cells"]
        path = final_program(result["nodes"])["cell"]
        finals[name] = {"q": cells[path]["q"], "path": path}
    return cells, paths, finals


def fresh_outcomes(model, tag, panel):
    """Blind colors per graph: a final program measured once on the world's blind lot (same program, same value)."""
    _, _, finals = covering_world(model, tag, panel)
    return {name: BASE - cell["q"] + _rng(tag, "blind", cell["path"]).gauss(0, 0.003) for name, cell in finals.items()}


def sealed_weights(model, tag, panel, worlds=8):
    archives = [as_archive(covering_world(model, f"{tag}-rank-{i}", panel)[0]) for i in range(worlds)]
    return pair_predictions(archives, panel, BUDGET)


def population(model, panel, worlds, tag):
    pool = [fresh_outcomes(model, f"{tag}-{i}", panel) for i in range(worlds)]
    return {name: sum(row[name] for row in pool) / len(pool) for name in panel}, pool


def coverage_of_primary(pool, weights, sizes=(12, 32), levels=(0.99, 0.96), repeats=400, seed="coverage"):
    """Fresh worlds resampled from a finite pool taken as the population; the truth is the pool mean."""
    truth = sum(gain(row, weights) for row in pool) / len(pool)
    rng = random.Random(seed)
    result = {"truth": truth}
    for size, level in zip(sizes, levels):
        inside, flat = 0, 0
        for _ in range(repeats):
            ci = interval_at([gain(rng.choice(pool), weights) for _ in range(size)], level)
            if ci["low"] is None:
                flat += 1
                inside += abs(ci["mean"] - truth) <= 1e-12
            else:
                inside += ci["low"] - 1e-12 <= truth <= ci["high"] + 1e-12
        result[f"n{size}"] = {"level": level, "coverage": inside / repeats, "no_variation": flat / repeats}
    return result


def run(campaigns=40, fresh_worlds=12, delta=1 / 32):
    checks = {}
    panel = dict(FIXED_PANEL)

    identical = {name: FIXED_PANEL["deepen_best"] for name in PANEL_ORDER}
    ranking = sealed_weights("v3_like_heritable", "identical", identical)
    rows = [{"world": i, "outcomes": fresh_outcomes("v3_like_heritable", f"identical-{i}", identical)}
            for i in range(6)]
    result = analyze(rows, ranking["weights"], delta, 0.99)
    checks["identical_policies_give_zero"] = {
        "passed": result["primary"]["verdict"] == "identical_outcomes" and ranking["fully_tied_pairs"] == 28,
        "verdict": result["primary"]["verdict"], "fully_tied_pairs": ranking["fully_tied_pairs"]}

    problems = []
    for i in range(4):
        cells, paths, _ = covering_world("v3_like_heritable", f"checks-{i}", panel)
        problems += covering_checks(as_archive(cells), paths, panel, BUDGET)
    flat = sealed_weights("v3_like_heritable", "flat", panel, worlds=4)
    checks["covering_world_invariants"] = {
        "passed": not problems and flat["constant_scores_tie_failures"] == 0, "problems": problems[:10],
        "constant_scores_tie_failures": flat["constant_scores_tie_failures"]}

    null_means, null_pool = population("null_unheritable", panel, 1500, "null-pool")
    wrong, covered = 0, 0
    for c in range(campaigns):
        weights = sealed_weights("null_unheritable", f"null-{c}", panel)["weights"]
        truth = sum(gain(row, weights) for row in null_pool) / len(null_pool)
        sample = [{"world": i, "outcomes": fresh_outcomes("null_unheritable", f"null-{c}-fresh-{i}", panel)}
                  for i in range(fresh_worlds)]
        primary = analyze(sample, weights, delta, 0.99)["primary"]
        wrong += primary["verdict"].startswith("replay_helps")
        covered += primary["low"] is None or primary["low"] - 1e-12 <= truth <= primary["high"] + 1e-12
    checks["null_no_invented_gain"] = {
        "passed": wrong / campaigns <= 0.05 and covered / campaigns >= 0.9,
        "campaigns": campaigns, "fresh_worlds": fresh_worlds, "level": 0.99,
        "verdict_helps_rate": wrong / campaigns, "coverage": covered / campaigns,
        "true_policy_mean_colors": null_means}

    truth, pool = population("v3_like_heritable", panel, 3000, "positive-pool")
    best = min(truth, key=truth.get)
    mean_truth = sum(truth.values()) / len(truth)
    weight_sets = [sealed_weights("v3_like_heritable", f"positive-{c}", panel)["weights"]
                   for c in range(max(4, campaigns // 4))]
    gains = [mean_truth - sum(w[p] * truth[p] for p in panel) for w in weight_sets]
    mass = sum(w[best] for w in weight_sets) / len(weight_sets)
    checks["positive_known_order_recovered"] = {
        "passed": sum(gains) / len(gains) > 0 and mass > 1 / len(panel),
        "model": "v3_like_heritable, 8 covering ranking worlds per campaign",
        "true_policy_mean_colors": truth, "true_best": best, "mean_weight_on_true_best": mass,
        "true_gain_of_sealed_choice": {"mean": sum(gains) / len(gains), "min": min(gains), "max": max(gains)},
        "headroom_best_vs_panel_mean": mean_truth - truth[best]}

    scenarios = {}
    pools = {"v3_like_heritable": pool, "null_unheritable": null_pool,
             "rare_heritable": population("rare_heritable", panel, 3000, "rare-pool")[1]}
    for model, model_pool in pools.items():
        weights = sealed_weights(model, f"coverage-{model}", panel)["weights"]
        scenarios[model] = {"weights": weights, **coverage_of_primary(model_pool, weights)}
    lowest = min(item[key]["coverage"] for item in scenarios.values() for key in ("n12", "n32"))
    checks["primary_interval_coverage"] = {"passed": True, "informational": True, "lowest_coverage": lowest,
                                           "scenarios": scenarios}
    return {"passed": all(item["passed"] for item in checks.values()), "checks": checks}


def divergence(trees, panel):
    """Share of recorded states (tree prefixes) on which two policies choose different parents."""
    states = []
    for nodes in trees:
        for length in range(1, len(nodes) + 1):
            prefix = nodes[:length]
            states.append({name: decide(spec, prefix, legal_parents(prefix), outcomes_of(prefix))
                           for name, spec in panel.items()})
    names = list(panel)
    pairs = []
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            differ = sum(state[left] != state[right] for state in states)
            pairs.append({"pair": [left, right], "states": len(states), "different": differ,
                          "fraction": differ / len(states) if states else None})
    return {"states": len(states), "pairs": pairs}


def distinguishable(divergence_result, panel):
    """Largest set of policies that pairwise differ on at least one recorded state (greedy, panel order)."""
    differ = {tuple(sorted(p["pair"])): p["different"] > 0 for p in divergence_result["pairs"]}
    chosen = []
    for name in panel:
        if all(differ[tuple(sorted((name, other)))] for other in chosen):
            chosen.append(name)
    return chosen


def probe_trees(count=4, calls=16):
    """Frozen synthetic random trees (no model) used for the revision's distinctness check."""
    trees = []
    generate = generator("v3_like_heritable", "distinctness")
    for index in range(count):
        nodes = [{"id": "root", "parent": None, "ordinal": 0, "valid": True, "saved": 0, "q": 0.0}]

        def step(parent, ordinal, index=index):
            cell = generate(parent, f"{index}/{ordinal}")
            return {**cell, "id": f"n{ordinal}", "parent": parent["id"], "ordinal": ordinal}
        online(nodes, recorder_chooser(lambda ordinal, i=index: int(digest(f"distinctness|{i}|{ordinal}"), 16)),
               step, calls)
        trees.append(nodes)
    return trees
