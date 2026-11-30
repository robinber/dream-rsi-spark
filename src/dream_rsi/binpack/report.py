"""Pre-registered outcomes, rank agreement and separated costs."""
from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path

from ..core import World
from ..run import save
from .block import CONTROL, EXTENSION, Block, load
from .panel import PANEL_SIZE
from .task import BEST_FIT, digest

COSTS = ("calls", "input_tokens", "output_tokens", "wall_seconds", "evaluations", "failures")
LEDGER_COSTS = ("calls", "input_tokens", "output_tokens", "evaluations")


def kendall(names, left, right):
    """Tau-b from pairwise signs; undefined when either ranking is constant."""
    concordant = left_only = right_only = 0
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    for a, b in pairs:
        x, y = left(a, b), right(a, b)
        concordant += x * y
        left_only += x != 0
        right_only += y != 0
    if not left_only or not right_only:
        return {"tau_b": None, "reason": "a ranking is constant, the denominator is zero"}
    return {"tau_b": concordant / math.sqrt(left_only * right_only), "reason": None}


def sign(a, b, tolerance):
    return 0 if abs(a - b) <= tolerance else (1 if a > b else -1)


def reconciled(state, usage):
    """Steps with their ledger cost: attempts discarded by a failure are charged to the step that retried them."""
    buckets = {state["bucket"]}
    if "seeded_from" in state:
        buckets.add(f"arm:{state['seeded_from']}")

    def between(start, end=None):
        return usage(lambda event: event["bucket"] in buckets
                     and (start is None or datetime.fromisoformat(event["utc"]) > start)
                     and (end is None or datetime.fromisoformat(event["utc"]) <= end))

    steps, previous = [], None
    for step in state["steps"]:
        finished = datetime.fromisoformat(step["finished_utc"])
        window = between(previous, finished)
        steps.append({**step, "cost": {**step["cost"], **{key: window[key] for key in LEDGER_COSTS}}})
        previous = finished
    rest = between(previous)
    return {**state, "steps": steps, "unretried": {key: rest[key] for key in LEDGER_COSTS}}


def outcome(state, target, budget, tolerance):
    """Everything an arm paid and reached within the common number of discoveries."""
    quality = World.restore(state["world"]).root.score
    cumulative = dict.fromkeys(COSTS, 0)
    crossing, discoveries = None, 0
    for step in state["steps"]:
        if discoveries + step["paid"] > budget:
            break
        discoveries += step["paid"]
        for key in COSTS:
            cumulative[key] += step["cost"][key]
        for score in step["scores"]:
            if score > quality + tolerance:
                quality = score
        if crossing is None and any(score >= target for score in step["scores"]):
            crossing = dict(cumulative)
    return {"reached": crossing is not None, "cost_to_target": crossing, "quality": quality,
            "spent": cumulative}


def actual(state):
    spent = dict.fromkeys(COSTS, 0)
    for step in state["steps"]:
        for key in COSTS:
            spent[key] += step["cost"][key]
    for key, value in state["unretried"].items():
        spent[key] += value
    return spent


def in_bucket(bucket, selector):
    """A selector ending in ':' or '-' names a family of buckets; any other names one exact bucket."""
    return bucket.startswith(selector) if selector.endswith((":", "-")) else bucket == selector


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def compose(block: Block):
    """The complete report, recomputed from recorded files without writing anything."""
    protocol, output = block.protocol, block.output
    sealed = load(output / "sealed.json")
    tolerance, target = protocol["tie_tolerance"], protocol["target"]
    states = {path.stem: reconciled(load(path), block.ledger.usage)
              for path in sorted((output / "searches").glob("*.json"))}
    offered = {name: state.get("offered", len(state["world"]["nodes"]) - 1) for name, state in states.items()}
    arms = [arm for arm in (*sealed["panel"], CONTROL) if arm in states]
    budget = min((offered[arm] for arm in arms), default=0)
    champions = load(output / "champions.json")["champions"] if (output / "champions.json").exists() else {}
    unseen = load(output / "transfer.json") if (output / "transfer.json").exists() else {}

    def unseen_scores(source_sha256):
        entry = unseen.get(source_sha256, {})
        return {name: {"score": entry[name]["score"], "valid": entry[name]["valid"],
                       "bins": entry[name]["metrics"].get("bins")} for name in ("heldout", "transfer") if name in entry}

    results = {}
    for arm in states:
        limit = budget if arm in arms else offered[arm]
        results[arm] = {**outcome(states[arm], target, limit, tolerance),
                        "offered_discoveries": offered[arm], "status": states[arm]["status"],
                        "stop": states[arm].get("stop"), "policy_error": states[arm].get("policy_error"),
                        "final": outcome(states[arm], target, offered[arm], tolerance),
                        "actually_spent": actual(states[arm]),
                        "seeded_discoveries": states[arm].get("seeded_discoveries", 0),
                        "scores": [score for step in states[arm]["steps"] for score in step["scores"]],
                        "champion": {key: value for key, value in champions.get(arm, {}).items() if key != "source"}}
        if arm in champions:
            results[arm]["unseen"] = unseen_scores(champions[arm]["source_sha256"])

    panel = [arm for arm in sealed["panel"] if arm in results]
    complete = len(panel) == PANEL_SIZE

    def prospective(a, b):
        x, y = results[a], results[b]
        if x["reached"] != y["reached"]:
            return 1 if x["reached"] else -1
        if x["reached"]:
            return sign(-x["cost_to_target"]["calls"], -y["cost_to_target"]["calls"], 0)
        return sign(x["quality"], y["quality"], tolerance)

    def quality(a, b):
        return sign(results[a]["quality"], results[b]["quality"], tolerance)

    def summary(names):
        names = list(names)
        reached = [results[name] for name in names if results[name]["reached"]]
        return {"arms": names, "expected_quality": mean(results[name]["quality"] for name in names),
                "expected_spent": {key: mean(results[name]["spent"][key] for name in names) for key in COSTS},
                "expected_actually_spent": {key: mean(results[name]["actually_spent"][key] for name in names) for key in COSTS},
                "probability_target": len(reached) / len(names) if names else None,
                "conditional_cost_to_target": {key: mean(item["cost_to_target"][key] for item in reached)
                                               for key in COSTS} if reached else None}

    selectors, agreement = {}, {}
    for score in ("september", "october", "quality_only"):
        ranked = sealed["rankings"][score]
        values = ranked["values"]
        ready = complete and not ranked["undefined"]
        reason = None if ready else ("panel incomplete" if not complete else f"undefined scores: {ranked['undefined']}")

        def predicted(a, b):
            return sign(values[a], values[b], tolerance)

        agreement[score] = {
            "versus_primary": kendall(panel, predicted, prospective) if ready else {"tau_b": None, "reason": reason},
            "versus_quality_only": kendall(panel, predicted, quality) if ready else {"tau_b": None, "reason": reason}}
        first = [name for name in ranked["first"] if name in results]
        selectors[score] = {"order": ranked["order"], "first": ranked["first"], "undefined": ranked["undefined"],
                            "convention_pick": ranked["convention_pick"],
                            "convention_result": results.get(ranked["convention_pick"]),
                            "uniform_over_tied_first": summary(first) if first else None}

    usage = block.ledger.usage
    buckets = sorted({event["bucket"] for event in block.ledger.events})
    by_bucket = {bucket: usage(lambda event, bucket=bucket: event["bucket"] == bucket) for bucket in buckets}

    def total(*selectors):
        return usage(lambda event: any(in_bucket(event["bucket"], selector) for selector in selectors))

    archives = total("shared:archive-")
    costs = {"by_bucket": by_bucket, "per_arm": {arm: by_bucket.get(f"arm:{arm}") for arm in (*arms, EXTENSION)},
             "shared": total("shared:"), "development": total("development:"),
             "comparison_instrumentation": total("comparison:"), "blind_measurement": total("measurement:"),
             "setup": total("setup"), "everything": usage(),
             "selector_from_scratch": {
                 arm: total("shared:archive-", "development:revision", "comparison:replay-scores", f"arm:{arm}")
                 for arm in panel},
             "fixed_stop_from_scratch": total("shared:archive-development", "development:stop-tuning", f"arm:{CONTROL}"),
             "fixed_september_marginal": by_bucket.get("arm:fixed_september"),
             "archives": archives}

    clock = load(output / "clock.json") if (output / "clock.json").exists() else None
    report = {"schema": 2, "simulated": protocol["simulated"], "target": target,
              "seal_sha256": digest(sealed), "common_budget_discoveries": budget,
              "offered_discoveries": offered, "panel_complete": complete, "panel": panel,
              "fourth_arm": sealed["fourth_arm"],
              "results": results, "uniform_panel_choice": summary(panel) if panel else None,
              "fixed_stop": results.get(CONTROL), "independent_extension": results.get(EXTENSION),
              "selectors": selectors, "rank_agreement": agreement,
              "root_unseen": unseen_scores(digest(BEST_FIT)),
              "archive_diagnostics": sealed["archive_diagnostics"],
              "coverage": {name: item.get("coverage") for name, item in sealed["predictions"].items()},
              "undefined_scores": {name: item.get("october_undefined_reason")
                                   for name, item in sealed["predictions"].items() if item.get("october") is None},
              "seal_warnings": sealed["warnings"] + sealed["blocking_warnings_accepted"],
              "costs": costs, "clock": clock, "last_event_utc": block.ledger.events[-1]["utc"],
              "report_code_sha256": {
                  "at_prepare": load(output / "manifest.json")["source_sha256"]["binpack/report.py"],
                  "now": digest(Path(__file__).read_text(encoding="utf-8"))},
              "unit_of_inference": "one block; streams, calls and batches are not independent replicates",
              "notes": ["wall_seconds cover whole batches; parallel call seconds are not summed as wall time",
                        "costs of censored arms are never used as costs to target",
                        "a call without reported usage is charged at its upper bound",
                        "calls, tokens and evaluations of an arm come from the ledger, attempts discarded by a failure "
                        "included; wall_seconds and failures cover completed batches",
                        "schema 1 matched cost buckets by name prefix and added arm:independent_extension to "
                        "selector_from_scratch.independent; schema 2 matches exact buckets"]}
    if protocol["simulated"]:
        report["notes"].insert(0, "SIMULATED: scripted model; no scientific meaning")
    return report


def build(block: Block, destination=None):
    """Save the report once; an archived report is never overwritten."""
    destination = Path(destination) if destination else block.output / "report.json"
    if destination.exists():
        raise ValueError(f"{destination} already exists; choose another --report-file")
    report = compose(block)
    save(destination, report)
    return report
