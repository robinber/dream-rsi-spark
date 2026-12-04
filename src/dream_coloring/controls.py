"""CPU controls that must pass before any model call; they use no generated text."""
from __future__ import annotations

from .evaluator import check, reference_dsatur, run
from .graphs import DIMACS, queen, scout_random
from .grammar import GrammarError, parse

ROOT = "sat, deg"
VARIANT = "sat, -deg"
QUEEN_TABLE = {5: (5, 5), 6: (9, 8), 7: (11, 9), 8: (12, 11)}
SCOUT_TOTALS = {"dsatur": 223, "variant": 246, "variant_wins": 1, "variant_losses": 23}
REJECTED_KEYS = {
    "python_import": "__import__('os').system('id')",
    "attribute": "sat.real",
    "string": "'sat'",
    "power": "sat ** 2",
    "lambda": "lambda: sat",
    "unknown_name": "colors",
    "unknown_function": "pow(sat, 2)",
    "too_many_components": "sat, deg, rdeg, cdeg",
    "chained_comparison": "sat < deg < rdeg",
    "large_constant": "sat * 1001",
    "too_many_nodes": " + ".join(["sat"] * 25),
    "too_long": "sat" + " " * 300,
    "deep_parentheses": "(" * 33 + "sat" + ")" * 33,
    "empty": "  ",
    "unicode_digit": "sat + ٣",
    "number_then_name": "2sat",
    "bad_arity": "min(sat)",
    "trailing_comma": "sat, deg,",
    "semicolon": "sat; deg",
}


def _row(name, passed, **fields):
    return {"passed": bool(passed), **fields}


def run_controls():
    checks = {}
    root, variant = parse(ROOT), parse(VARIANT)
    for size, (dsatur, alternative) in QUEEN_TABLE.items():
        graph = queen(size)
        expected = DIMACS[graph.id]
        checks[f"{graph.id}_matches_dimacs"] = _row(
            graph.id, graph.n == expected["vertices"] and len(graph.edges) == expected["edges"]
            and graph.edges_sha256 == expected["edges_sha256"],
            vertices=graph.n, edges=len(graph.edges), edges_sha256=graph.edges_sha256)
        got_root, got_variant = run(graph, root), run(graph, variant)
        reference = reference_dsatur(graph)
        reference_variant = reference_dsatur(graph, minimum_degree=True)
        checks[f"{graph.id}_dsatur"] = _row(graph.id, got_root["colors"] == dsatur, expected=dsatur,
                                            observed=got_root["colors"])
        checks[f"{graph.id}_variant"] = _row(graph.id, got_variant["colors"] == alternative, expected=alternative,
                                             observed=got_variant["colors"])
        checks[f"{graph.id}_interpreter_equals_reference"] = _row(
            graph.id, check(graph, reference)["colors"] == dsatur
            and check(graph, reference_variant)["colors"] == alternative)
        if graph.certificate is not None:
            verdict = check(graph, list(graph.certificate))
            first_row = range(size)
            row_is_clique = all((a, b) in set(graph.edges) for a in first_row for b in first_row if a < b)
            checks[f"{graph.id}_certificate"] = _row(
                graph.id, verdict["valid"] and verdict["colors"] == size and row_is_clique,
                colors=verdict["colors"], lower_bound_from_row_clique=size if row_is_clique else None)
    graph = queen(7)
    checks["negative_monochrome_rejected"] = _row("queen7_7", not check(graph, [0] * graph.n)["valid"])
    checks["negative_incomplete_rejected"] = _row("queen7_7", not check(graph, [0] * (graph.n - 1))["valid"])
    checks["negative_non_integer_rejected"] = _row(
        "queen7_7", not check(graph, [float(c) for c in graph.certificate])["valid"])
    broken = list(graph.certificate)
    broken[1] = broken[0]
    checks["negative_one_conflict_rejected"] = _row("queen7_7", not check(graph, broken)["valid"])
    totals = {"dsatur": 0, "variant": 0, "variant_wins": 0, "variant_losses": 0}
    for seed in range(32):
        graph = scout_random(seed)
        a, b = run(graph, root)["colors"], run(graph, variant)["colors"]
        totals["dsatur"] += a
        totals["variant"] += b
        totals["variant_wins"] += b < a
        totals["variant_losses"] += b > a
    checks["scout_random_graphs"] = _row("scout-er-0..31", totals == SCOUT_TOTALS, expected=SCOUT_TOTALS,
                                         observed=totals)
    for name, text in REJECTED_KEYS.items():
        try:
            parse(text)
            refused = False
        except GrammarError:
            refused = True
        checks[f"grammar_rejects_{name}"] = _row(name, refused)
    for name, text in {"root": ROOT, "variant": VARIANT, "tuple_brackets": "(sat, -deg)",
                       "every_feature": "sat*n + deg - rdeg + cdeg - free + ncolors, nsatmax + nsatsum, "
                                        "max(ndegmax, ndegsum, nrdegsum) + div(deg, 0) + abs(-1) + (sat >= 2)"}.items():
        try:
            parse(text)
            accepted = True
        except GrammarError:
            accepted = False
        checks[f"grammar_accepts_{name}"] = _row(name, accepted)
    checks["variant_brackets_same_source"] = _row(
        "variant", parse("(sat, -deg)").sha256 == variant.sha256 == parse("sat,-(deg)").sha256)
    return {"passed": all(item["passed"] for item in checks.values()), "checks": checks}
