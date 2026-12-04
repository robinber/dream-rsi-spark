"""Independent closing check of the v1.1 prospective campaign. Standard library only; no bench code imported."""
import base64
import hashlib
import itertools
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

RP = Path(sys.argv[1])
DELTA = Fraction(1, 32)
BUDGET = 8


def load(name):
    return json.loads((RP / name).read_text(encoding="utf-8"))


def lines(name):
    return [json.loads(line) for line in (RP / name).read_text(encoding="utf-8").splitlines()]


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def betacf(a, b, x):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
    return h


def betai(a, b, x):
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * betacf(a, b, x) / a
    return 1.0 - front * betacf(b, a, 1.0 - x) / b


def t_quantile(p, df):
    lo, hi = 0.0, 100.0
    for _ in range(100):
        mid = (lo + hi) / 2
        cdf = 1.0 - 0.5 * betai(df / 2.0, 0.5, df / (df + mid * mid))
        lo, hi = (mid, hi) if cdf < p else (lo, mid)
    return hi


# Policies, written from the protocol text.

def stall(outcomes):
    best, since = 0, 0
    for value in outcomes:
        if value is not None and value > best:
            best, since = value, 0
        else:
            since += 1
    return since


def choose(spec, nodes, outcomes, legal=None):
    """nodes: list of dicts {valid, saved, parent(index), path}; returns the index of the parent to mutate."""
    usable = [i for i, n in enumerate(nodes) if n["valid"] and (legal is None or i in legal)]
    since = stall(outcomes)
    forced = len(outcomes) < spec["opening"] or (spec["restart_patience"] and since >= spec["restart_patience"])
    rule = spec["parent"]
    if rule == "root":
        target = 0
    elif rule == "best":
        target = max(usable, key=lambda i: (nodes[i]["saved"], -i)) if usable else None
    else:
        others = [i for i in usable if i != 0]
        parents = {n["parent"] for n in nodes}
        leaves = [i for i in others if i not in parents]
        if rule == "last":
            target = max(others) if others else 0
        elif not leaves:
            target = 0
        elif rule == "best_leaf":
            target = max(leaves, key=lambda i: (nodes[i]["saved"], -i))
        else:
            target = min(leaves)
    for candidate in ((0,) if forced else ()) + (target, 0):
        if candidate is not None and candidate in usable:
            return candidate
    return None


def search_on_world(cells, spec):
    """The policy's own 8-call search on a covering world; cells: path -> record."""
    nodes = [{"valid": True, "saved": 0, "parent": None, "path": ""}]
    asked, outcomes = {}, []
    while len(outcomes) < BUDGET:
        parent = choose(spec, nodes, outcomes)
        index = asked.get(nodes[parent]["path"], 0)
        asked[nodes[parent]["path"]] = index + 1
        path = f"{nodes[parent]['path']}.{index}" if nodes[parent]["path"] else str(index)
        cell = cells[path]
        nodes.append({"valid": cell["valid"], "saved": cell["saved"], "parent": parent, "path": path})
        outcomes.append(cell["saved"] if cell["valid"] else None)
    valid = [i for i, n in enumerate(nodes) if n["valid"]]
    final = max(valid, key=lambda i: (nodes[i]["saved"], -i))
    return [n["path"] for n in nodes[1:]], nodes[final]["path"], max([0] + [n["saved"] for n in nodes[1:] if n["valid"]])


def coverage_on_archive(records, spec):
    """Unmasked replay on a recorded tree: an uncovered request is paid and reveals nothing."""
    children = {}
    for record in records[1:]:
        children.setdefault(record["parent"], []).append(record)
    nodes = [{"valid": True, "saved": 0, "parent": None, "id": records[0]["id"]}]
    used, outcomes, covered = set(), [], 0
    while len(outcomes) < BUDGET:
        parent = choose(spec, nodes, outcomes)
        child = next((r for r in children.get(nodes[parent]["id"], ()) if r["id"] not in used), None)
        if child is None:
            outcomes.append(None)
            continue
        used.add(child["id"])
        covered += 1
        nodes.append({"valid": child["valid"], "saved": child["saved"], "parent": parent, "id": child["id"]})
        outcomes.append(child["saved"] if child["valid"] else None)
    return covered


def world_cells(name):
    return {record["path"]: record for record in lines(f"searches/{name}/cells.jsonl")}


def main():
    out = []
    say = out.append
    panel_record = load("panel.json")
    panel = panel_record["panel"]
    order = panel_record["order"]
    rankings = load("rankings.json")
    # 3. Own searches on ranking and confirmation worlds
    mismatches, sizes, per_world = [], [], {}
    for group, count in (("rank", 8), ("confirm", 12)):
        for index in range(count):
            name = f"{group}-w{index:02d}"
            cells = world_cells(name)
            done = load(f"searches/{name}/done.json")
            run_best = max([0] + [c["saved"] for p, c in cells.items() if p and c["valid"]])
            mine = {}
            for policy in order:
                paths, final, best = search_on_world(cells, panel[policy])
                mine[policy] = {"paths": paths, "final": final, "best": best}
                stored = done["policies"][policy]
                if paths != stored["cells"] or final != stored["final_cell"] or len(paths) != BUDGET:
                    mismatches.append((name, policy))
            union = set().union(*(set(v["paths"]) for v in mine.values()))
            if union != set(cells) - {""}:
                mismatches.append((name, "cell set"))
            per_world[name] = {"mine": mine, "n": len(cells) - 1, "run_best": run_best, "cells": cells}
            sizes.append(len(cells) - 1)
    say(f"own replay of the 6 policies on 20 worlds: mismatches with done.json {mismatches}; every search has 8 cells; "
        f"cells per world {min(sizes)}-{max(sizes)}, total {sum(sizes)}")

    # 4. Weights from my own rewards
    tops, stored_tops_differ, reward_gap, tied_pairs = [], 0, 0.0, 0
    for pair, row in zip(itertools.combinations(range(8), 2), rankings["primary"]["pairs"]):
        rewards = {}
        for policy in order:
            aucs = []
            for index in pair:
                world = per_world[f"rank-w{index:02d}"]
                if world["run_best"] <= 0 or world["n"] < 2:
                    continue
                attain = Fraction(world["mine"][policy]["best"], world["run_best"])
                aucs.append(attain * Fraction(world["n"] - BUDGET, world["n"]))
            rewards[policy] = None if not aucs else sum(aucs) / len(aucs) - Fraction(1, 20)
        if all(v is None for v in rewards.values()):
            top = list(order)
        else:
            best = max(v for v in rewards.values() if v is not None)
            top = [p for p in order if rewards[p] == best]
            reward_gap = max(reward_gap, max(abs(float(rewards[p]) - row["october"][p]) for p in order))
        tops.append(top)
        stored_tops_differ += top != row["top"] or list(pair) != row["archives"]
        tied_pairs += len(top) == len(order)
    weights = {p: sum(Fraction(1, len(top)) for top in tops if p in top) / len(tops) for p in order}
    say(f"28 pairs: top sets differing from the sealed file {stored_tops_differ}; largest reward difference "
        f"{reward_gap:.2e}; fully tied pairs {tied_pairs}")
    say("my weights " + ", ".join(f"{p} {weights[p]} ({float(weights[p]):.5f})" for p in order))
    say(f"largest difference with the sealed weights "
        f"{max(abs(float(weights[p]) - rankings['primary']['weights'][p]) for p in order):.2e}")

    # 5. Gains from sealed weights and blind measures
    blind = load("blind-confirm1.json")
    sealed_weights = rankings["primary"]["weights"]
    worlds = sorted(blind)
    gains, exact, identical, distinct_counts, colors = [], [], 0, [], {p: [] for p in order}
    for name in worlds:
        programs = blind[name]["programs"]
        y = {p: programs[p]["blind_mean_colors"] for p in order}
        totals = {p: Fraction(y[p]) * 4096 for p in order}
        assert all(t.denominator == 1 for t in totals.values())
        gains.append(sum(y.values()) / len(order) - sum(sealed_weights[p] * y[p] for p in order))
        exact.append(sum(Fraction(y[p]) for p in order) / len(order) - sum(weights[p] * Fraction(y[p]) for p in order))
        for p in order:
            colors[p].append(y[p])
        finals = {per_world[name]["mine"][p]["final"] for p in order}
        sources = {per_world[name]["cells"][per_world[name]["mine"][p]["final"]]["source"] for p in order}
        canon = {per_world[name]["cells"][per_world[name]["mine"][p]["final"]]["canonical"] for p in order}
        vectors = {tuple(programs[p]["blind_mean_by_type"]) for p in order}
        distinct_counts.append((len(finals), len(sources), len(canon), len(vectors)))
        identical += len(finals) == 1 or len(sources) == 1 or len(canon) == 1 or len(vectors) == 1
        for p in order:
            if programs[p]["final_cell"] != per_world[name]["mine"][p]["final"] or \
                    programs[p]["source"] != per_world[name]["cells"][programs[p]["final_cell"]]["source"]:
                say(f"MISMATCH blind program {name} {p}")
    n = len(gains)
    mean = sum(gains) / n
    sd = math.sqrt(sum((g - mean) ** 2 for g in gains) / (n - 1))
    say(f"worlds {n}; gains " + " ".join(f"{g:+.5f}" for g in gains))
    say(f"mean {mean:+.6f} (exact rational {float(sum(exact) / n):+.6f}), sd {sd:.6f}, min {min(gains):+.5f}, "
        f"max {max(gains):+.5f}, positive {sum(g > 0 for g in gains)}, negative {sum(g < 0 for g in gains)}")
    for label, level in (("nominal", 0.99), ("guard", 0.995)):
        t = t_quantile(1 - (1 - level) / 2, n - 1)
        low, high = mean - t * sd / math.sqrt(n), mean + t * sd / math.sqrt(n)
        if high < 0:
            verdict = "replay_hurts"
        elif low >= DELTA:
            verdict = "replay_helps_useful"
        elif low > 0 and high < DELTA:
            verdict = "replay_helps_below_margin"
        elif low > 0:
            verdict = "replay_helps"
        elif high < DELTA:
            verdict = "no_useful_gain"
        else:
            verdict = "indeterminate"
        say(f"{label} {level}: t {t:.4f}, interval [{low:+.5f}, {high:+.5f}], verdict {verdict}, "
            f"upper bound below delta {high < DELTA} (margin to delta {float(DELTA) - high:.5f})")
    flips = sum(abs(sum(g if mask >> i & 1 else -g for i, g in enumerate(gains))) >= abs(sum(gains)) - 1e-12
                for mask in range(1 << n))
    say(f"exact sign-flip p {flips / (1 << n):.4f}")
    say(f"worlds whose six final programs are identical (cell, source, canonical key or blind profile): {identical}; "
        f"distinct finals per world (cells, sources, canonical keys, blind profiles): {distinct_counts}")
    means = {p: sum(v) / n for p, v in colors.items()}
    say("mean blind colors " + ", ".join(f"{p} {means[p]:.5f}" for p in order))
    uniform = sum(means.values()) / len(order)
    say(f"uniform mixture {uniform:.5f}; sealed mixture {sum(sealed_weights[p] * means[p] for p in order):.5f}; "
        f"best policy mean {min(means.values()):.5f}, panel mean minus best {uniform - min(means.values()):.5f}")
    oracle = [sum(colors[p][i] for p in order) / len(order) - min(colors[p][i] for p in order) for i in range(n)]
    say(f"per-world oracle (in-sample upper bound of any mixture's gain): mean {sum(oracle) / n:.5f}, max {max(oracle):.5f}")
    for label, other in (("random partial archives", rankings["diagnostic_random_archives"]["weights"]),
                         ("last-ranked", rankings["primary"]["weights_bottom"]),
                         ("september", rankings["primary"]["weights_september"])):
        values = [sum(colors[p][i] for p in order) / len(order) - sum(other[p] * colors[p][i] for p in order)
                  for i in range(n)]
        m = sum(values) / n
        s = math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))
        t = t_quantile(0.995, n - 1)
        say(f"secondary {label}: mean {m:+.5f}, 99% [{m - t * s / math.sqrt(n):+.5f}, {m + t * s / math.sqrt(n):+.5f}]")

    # 6. Diagnostic coverage
    covered_total, full, rows = 0, 0, {}
    for policy in order:
        per = []
        for index in range(6):
            records = lines(f"searches/diag-a{index:02d}/nodes.jsonl")
            per.append(coverage_on_archive(records, panel[policy]))
        rows[policy] = per
        covered_total += sum(per)
        full += sum(c == BUDGET for c in per)
    stored = rankings["diagnostic_random_archives"]["policies"]
    say(f"diagnostic: covered requests {covered_total}/{len(order) * 6 * BUDGET} ({covered_total / (len(order) * 48):.3f}); "
        f"fully covered policy-archive runs {full}/36; per policy {rows}")
    say(f"stored: covered {sum(stored[p]['coverage']['covered'] for p in order)}, fully covered "
        f"{sum(stored[p]['fully_covered_archives'] for p in order)}; per-policy counts equal "
        f"{all(sum(rows[p]) == stored[p]['coverage']['covered'] for p in order)}")
    sizes = [len(lines(f'searches/diag-a{i:02d}/nodes.jsonl')) - 1 for i in range(6)]
    say(f"diagnostic archive sizes {sizes}")

    # 7. Reading aids: simultaneous bound on any mixture's gain, archive sensitivity
    level = 1 - 0.05 / len(order)
    t = t_quantile(1 - (1 - level) / 2, n - 1)
    uppers = []
    for p in order:
        c = [sum(colors[q][i] for q in order) / len(order) - colors[p][i] for i in range(n)]
        m = sum(c) / n
        s = math.sqrt(sum((v - m) ** 2 for v in c) / (n - 1))
        uppers.append(m + t * s / math.sqrt(n))
        say(f"panel mean minus {p}: mean {m:+.5f}, simultaneous 95% [{m - t * s / math.sqrt(n):+.5f}, {uppers[-1]:+.5f}]")
    say(f"simultaneous upper bound on the gain of any mixture {max(uppers):.5f} against delta {float(DELTA):.5f}")
    loo = []
    for item in rankings["sensitivity_leave_one_archive_out"]:
        values = [sum(colors[p][i] for p in order) / len(order) - sum(item["weights"][p] * colors[p][i] for p in order)
                  for i in range(n)]
        loo.append(sum(values) / n)
    say("mean gain with weights from 7 ranking worlds: " + " ".join(f"{v:+.5f}" for v in loo))
    dsatur = sum(blind[w]["dsatur_mean_colors"] for w in worlds) / n
    say(f"DSATUR blind mean {dsatur:.5f}; uniform panel saves {dsatur - uniform:.5f} color per graph against it")
    print("\n".join(out))


main()
