"""Frozen analysis: block gain of the replay choice over the uniform panel expectation."""
from __future__ import annotations

import math
import random

Z_975, Z_80 = 1.959963984540054, 0.8416212335729143
ZERO = 1e-9


def _betacf(a, b, x):
    tiny, c, d = 1e-300, 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        for numerator in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                          -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 + numerator * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + numerator / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return h


def _ibeta(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1 - x) / b


def t_cdf(t, df):
    tail = 0.5 * _ibeta(df / 2, 0.5, df / (df + t * t))
    return 1 - tail if t >= 0 else tail


def t_quantile(p, df):
    low, high = 0.0, 1000.0
    for _ in range(200):
        middle = (low + high) / 2
        if t_cdf(middle, df) < p:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def mean_sd(values):
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else None
    return mean, sd


def interval(values):
    n = len(values)
    mean, sd = mean_sd(values)
    if sd is None:
        return {"n": n, "mean": mean, "sd": None, "low": None, "high": None, "half_width": None}
    half = t_quantile(0.975, n - 1) * sd / math.sqrt(n)
    return {"n": n, "mean": mean, "sd": sd, "low": mean - half, "high": mean + half, "half_width": half}


def sign_flip(values, seed="dream-replay-sign-flip", draws=200000):
    """Two-sided sign-flip test of mean 0: exact up to 16 blocks, frozen Monte Carlo above."""
    n = len(values)
    observed = abs(sum(values))
    if n <= 16:
        total = 1 << n
        hits = sum(abs(sum(v if mask >> i & 1 else -v for i, v in enumerate(values))) >= observed - 1e-12
                   for mask in range(total))
        return {"p": hits / total, "method": "exact", "flips": total}
    rng = random.Random(seed)
    hits = sum(abs(sum(v if rng.random() < 0.5 else -v for v in values)) >= observed - 1e-12 for _ in range(draws))
    return {"p": (hits + 1) / (draws + 1), "method": "monte_carlo", "flips": draws, "seed": seed}


def interval_at(values, level):
    n = len(values)
    mean, sd = mean_sd(values)
    if sd is None or sd <= ZERO:
        return {"n": n, "level": level, "mean": mean, "sd": sd, "low": None, "high": None, "half_width": None}
    half = t_quantile(1 - (1 - level) / 2, n - 1) * sd / math.sqrt(n)
    return {"n": n, "level": level, "mean": mean, "sd": sd, "low": mean - half, "high": mean + half,
            "half_width": half}


def gain(outcomes, weights):
    """Uniform panel mean minus the sealed replay choice; colors per blind graph, positive = replay better."""
    names = list(weights)
    return sum((1 / len(names) - weights[name]) * outcomes[name] for name in names)


VERDICTS = ("technical_break", "ranking_unidentified", "identical_outcomes", "replay_hurts", "replay_helps_useful",
            "replay_helps_below_margin", "replay_helps", "no_useful_gain", "indeterminate")


def verdict(ci, delta, *, technical, unidentified, gains):
    """Fable's exclusive verdicts, read in order."""
    if technical:
        return "technical_break"
    if unidentified:
        return "ranking_unidentified"
    if all(abs(value) <= ZERO for value in gains):
        return "identical_outcomes"
    low, high = ci["low"], ci["high"]
    if low is None:
        return "indeterminate"
    if high < 0:
        return "replay_hurts"
    if low >= delta:
        return "replay_helps_useful"
    if low > 0 and high < delta:
        return "replay_helps_below_margin"
    if low > 0:
        return "replay_helps"
    if high < delta:
        return "no_useful_gain"
    return "indeterminate"


def borderline(ci, delta, tolerance=0.005):
    if ci["low"] is None:
        return False
    return any(abs(bound - edge) <= tolerance for bound in (ci["low"], ci["high"]) for edge in (0.0, delta))


def look_decision(name):
    """Stop at look 1 on every verdict except indeterminate and replay_helps."""
    return name in ("indeterminate", "replay_helps")


def top_weights(rewards):
    best = max(rewards)
    tied = [i for i, value in enumerate(rewards) if abs(value - best) <= 1e-12]
    return [1 / len(tied) if i in tied else 0.0 for i in range(len(rewards))]


def pooled(rewards, outcome, k, level):
    """Exploratory only (Fable's reference estimator): every set of k worlds ranks, every other world measures;
    delete-one-world jackknife. rewards[w][p] replay reward, outcome[w][p] blind colors (lower is better)."""
    from itertools import combinations
    n, p = len(rewards), len(rewards[0])
    if n <= k + 1:
        return None
    means = [sum(row) / p for row in outcome]
    total_mean = sum(means)
    column = [sum(outcome[f][j] for f in range(n)) for j in range(p)]
    total, as_member = 0.0, [0.0] * n
    weight_all, weight_member = [0.0] * p, [[0.0] * p for _ in range(n)]
    for subset in combinations(range(n), k):
        w = top_weights([sum(rewards[b][j] for b in subset) for j in range(p)])
        row = total_mean - sum(means[b] for b in subset)
        for j in range(p):
            if w[j]:
                row -= w[j] * (column[j] - sum(outcome[b][j] for b in subset))
                weight_all[j] += w[j]
                for b in subset:
                    weight_member[b][j] += w[j]
        total += row
        for b in subset:
            as_member[b] += row
    terms = math.comb(n, k) * (n - k)
    left = math.comb(n - 1, k) * (n - 1 - k)
    estimate = total / terms
    leave = []
    for i in range(n):
        as_fresh = math.comb(n - 1, k) * means[i] - sum((weight_all[j] - weight_member[i][j]) * outcome[i][j]
                                                         for j in range(p))
        leave.append((total - as_member[i] - as_fresh) / left)
    center = sum(leave) / n
    variance = (n - 1) / n * sum((v - center) ** 2 for v in leave)
    if variance <= 0:
        return {"estimate": estimate, "low": None, "high": None}
    half = t_quantile(1 - (1 - level) / 2, n - 1) * math.sqrt(variance)
    return {"estimate": estimate, "low": estimate - half, "high": estimate + half, "k": k}


def cross_validated_headroom(outcomes, order):
    """Descriptive: for each world, the policy best on the other worlds, measured on this one, against the panel
    mean. It measures that selector, not a ceiling of the best controller."""
    values = []
    for index, row in enumerate(outcomes):
        others = [other for j, other in enumerate(outcomes) if j != index]
        if not others:
            return None
        means = {name: sum(other[name] for other in others) / len(others) for name in order}
        best = min(means.values())
        chosen = [name for name in order if abs(means[name] - best) <= 1e-12]
        values.append(sum(row[name] for name in order) / len(order) - sum(row[name] for name in chosen) / len(chosen))
    return sum(values) / len(values)


def analyze(worlds, weights, delta, level, *, conservative_level=None, technical=False, unidentified=False,
            secondary_weights=None, rewards=None, incumbent=None):
    """worlds: list of {world, outcomes: policy -> blind colors per graph}; weights: sealed selection frequency.

    The verdict is read at the nominal level. A conservative level, if given, guards against the
    under-coverage measured with rare large gains: when its verdict differs, the reported verdict is
    `borderline` and both readings are kept; no hypothesis is rejected on the nominal reading alone.
    """
    order = list(weights)
    gains = [gain(item["outcomes"], weights) for item in worlds]
    ci = interval_at(gains, level)
    name = verdict(ci, delta, technical=technical, unidentified=unidentified, gains=gains)
    guard = None
    if conservative_level is not None:
        wide = interval_at(gains, conservative_level)
        guard = {**wide, "verdict": verdict(wide, delta, technical=technical, unidentified=unidentified,
                                            gains=gains)}
    reported = name if guard is None or guard["verdict"] == name else "borderline"
    result = {"primary": {**ci, "delta": delta, "verdict_nominal": name, "verdict": reported,
                          "conservative": guard, "borderline_bounds": borderline(ci, delta),
                          "continue_to_next_look": look_decision(name) or (
                              guard is not None and look_decision(guard["verdict"])),
                          "structural_zero": all(abs(w - 1 / len(order)) <= 1e-12 for w in weights.values()),
                          "sign_flip": sign_flip(gains) if gains else None,
                          "orientation": "uniform panel mean minus sealed replay choice, colors per blind graph; "
                                         "positive = replay choice better"},
              "gains": gains, "weights": weights}
    outcomes = [item["outcomes"] for item in worlds]
    result["policy_mean_colors"] = {p: sum(o[p] for o in outcomes) / len(outcomes) for p in order}
    result["identical_final_programs_worlds"] = sum(item.get("identical_finals", False) for item in worlds)
    secondary = {}
    for label, other in (secondary_weights or {}).items():
        values = [gain(o, other) for o in outcomes]
        secondary[label] = {"weights": other, **interval_at(values, level)}
    if incumbent is not None:
        values = [o[incumbent] - sum(weights[p] * o[p] for p in order) for o in outcomes]
        secondary["replay_choice_vs_incumbent"] = interval_at(values, level)
    secondary["cross_validated_headroom_descriptive"] = cross_validated_headroom(outcomes, order)
    if rewards is not None and len(worlds) > 3:
        secondary["exploratory_pooled_jackknife_k2"] = pooled(
            [[rewards[item["world"]][p] if rewards[item["world"]][p] is not None else -1.0 for p in order]
             for item in worlds], [[o[p] for p in order] for o in outcomes], 2, level)
    result["secondary"] = secondary
    return result
