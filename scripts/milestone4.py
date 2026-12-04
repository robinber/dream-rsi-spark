"""Recompute the milestone 4 results from evidence/milestone4 with the sealed v1.1 code.

The checks import the replay, ranking and analysis routines that ran on the Spark, unchanged, and compare every
recomputed value with the published records and with the figures quoted in MILESTONE4.md.

  verify      integrity, provenance, replay decisions, rankings, gains, intervals, stop, coverage, costs,
              calibration counts and replication statistics; --rescore blind|full also recolors graphs
  provenance  compare the working tree with the checksum list of the executed v1.1 bundle (host only)
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT / "replay" / "src", ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from dream_coloring import bench as coloring  # noqa: E402
from dream_coloring.evaluator import run as color_graph, score as score_lot  # noqa: E402
from dream_coloring.grammar import parse  # noqa: E402
from dream_coloring.graphs import FAMILIES, digest, fingerprint, make_graph, permutations, relabel  # noqa: E402
from dream_replay import analysis, campaign as replay_campaign  # noqa: E402
from dream_replay.policies import canonical, parse_spec  # noqa: E402
from dream_replay.ranking import (covering_checks, covering_world_summary, leave_one_archive_out,  # noqa: E402
                                  pair_predictions, random_archive_diagnostic)
from dream_replay.replay import official  # noqa: E402
from dream_replay.search import recorder_chooser  # noqa: E402
from dream_replay.task import Lot, disjoint, excluded_fingerprints, score_source  # noqa: E402
from dream_replay.world import as_archive, final_program, rollout  # noqa: E402

PUBLISHED = {
    "weights": {"restart_root": Fraction(1, 24), "deepen_best": Fraction(13, 42), "incumbent": Fraction(73, 168),
                "two_then_best_leaf": Fraction(1, 168), "best_restart2": Fraction(25, 168),
                "revised": Fraction(5, 84)},
    "mean_gain": -0.00315, "nominal": (-0.01622, 0.00992), "guard": (-0.01787, 0.01157),
    "verdict": "no_useful_gain", "worlds": 12, "sign_flip_p": 0.4644,
    "policy_blind_colors": {"restart_root": 7.87885, "deepen_best": 7.85055, "incumbent": 7.89502,
                            "two_then_best_leaf": 7.88564, "best_restart2": 7.86361, "revised": 7.84450},
    "uniform_mixture": 7.86969, "sealed_mixture": 7.87284, "any_mixture_upper": 0.06148, "dsatur_blind": 7.92023,
    "partial_weights_gain": (-0.00699, -0.02686, 0.01288),
    "partial_coverage": (130, 288, 0, 36), "partial_restart_root_weight": 0.66667,
    "calls": 673, "input_tokens": 563932, "output_tokens": 32215, "lost": 0,
    "logical_calls": 1144, "physical_cells": 575, "cells": (671, 660, 11),
    "gpu_minutes": 48.12,
    "calibration": {"valid": 16, "signatures": 13, "improvers": 1, "dsatur": 8168, "best": ("sat, nsatsum, deg", 8030),
                    "calls": 17, "input_tokens": 15143, "output_tokens": 666},
    "replication": {"graphs": 8192, "saved": 899, "mean": 0.10974, "ci": (0.08958, 0.12990),
                    "totals": (64847, 63948, 64017, 63997), "planted5": 648, "others_mean": 0.04085},
}
REPLICATION_MANIFEST_SHA256 = "f2d01e8d4e50dbd7e2a7226f51f9c7947811d33918a6f1df158045eb8fce4546"
ROLE_OF_BUCKET = {"probe": "probe", "revision": "revision"}


class Report:
    def __init__(self):
        self.failed, self.passed = [], 0

    def check(self, name, ok, detail=""):
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else ""), flush=True)
        if ok:
            self.passed += 1
        else:
            self.failed.append(name)
        return ok

    def section(self, title):
        print(f"\n== {title}", flush=True)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def near(value, published, places=5):
    return value is not None and round(value, places) == round(published, places)


def fraction(value):
    return Fraction(value).limit_denominator(10_000)


def fmt(value, places=5):
    return "None" if value is None else f"{value:+.{places}f}"


# Integrity and provenance

def integrity(report, evidence):
    report.section("Integrity of the evidence lot")
    sums = evidence / "SHA256SUMS"
    if not report.check("SHA256SUMS present", sums.exists(), str(sums)):
        return
    listed, bad = set(), []
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split(None, 1)
        name = name.lstrip("*")
        listed.add(name)
        path = evidence / name
        if not path.is_file() or file_sha256(path) != expected:
            bad.append(name)
    present = {str(p.relative_to(evidence)) for p in evidence.rglob("*") if p.is_file()} - {"SHA256SUMS"}
    report.check("every listed file matches its SHA-256", not bad, f"{len(listed)} files" + (f", bad {bad[:5]}"
                                                                                            if bad else ""))
    unlisted = sorted(present - listed)
    report.check("no unlisted file", not unlisted, ", ".join(unlisted[:5]))
    print(f"     SHA256SUMS itself: {file_sha256(sums)}")


def sealed_code(report, label, protocol_defaults, manifest, hashes, sealed, chronology, delivered=None):
    protocol = json.loads(json.dumps(protocol_defaults))
    protocol["simulated"] = False
    report.check(f"{label}: protocol rebuilt from the repository code has the sealed hash",
                 digest(protocol) == hashes["protocol_sha256"], hashes["protocol_sha256"][:16])
    differing = sorted(k for k in set(manifest) | set(hashes["code_sha256"])
                       if manifest.get(k) != hashes["code_sha256"].get(k))
    report.check(f"{label}: repository Python files equal the sealed code manifest",
                 not differing, f"{len(manifest)} files" + (f", differ {differing[:5]}" if differing else ""))
    report.check(f"{label}: code manifest digest equals the seal", digest(hashes["code_sha256"]) == sealed["code_sha256"],
                 sealed["code_sha256"][:16])
    seal = next(e for e in chronology if e["kind"] == "sealed")
    ok = digest(sealed) == seal["seal_sha256"] and (delivered is None or delivered == seal["seal_sha256"])
    report.check(f"{label}: seal recomputed from sealed.json equals the ledger"
                 + (" and the delivered commitment" if delivered else ""), ok, seal["seal_sha256"][:16])
    return protocol


# Replay campaign

def load_world(directory):
    return {cell["path"]: cell for cell in lines(directory / "cells.jsonl")}


def replay_check(report, evidence):
    rp = evidence / "replay"
    sealed, hashes, chronology = load(rp / "sealed.json"), load(rp / "protocol-hashes.json"), load(rp / "chronology.json")
    delivered = {item["object"]: item for item in load(rp / "delivered-commitments.json")}
    report.section("Replay campaign: provenance")
    protocol = sealed_code(report, "replay", replay_campaign.DEFAULTS, replay_campaign.code_manifest(), hashes, sealed,
                           chronology, delivered["sealed.json"]["canonical_sha256"])
    settings = load(rp / "protocol-settings.json")
    report.check("published protocol settings are the sealed protocol, minus omitted keys",
                 all(protocol.get(k) == v for k, v in settings.items()),
                 "omitted: " + ", ".join(sorted(set(protocol) - set(settings))))
    lots = load(rp / "lots.json")
    report.check("lot identities have the sealed hash", digest(lots) == hashes["lots_sha256"] == sealed["lots_sha256"],
                 sealed["lots_sha256"][:16])
    budget, incumbent, worlds = protocol["budget"], protocol["incumbent"], sealed["worlds"]
    events = {e["kind"]: e for e in chronology}

    report.section("Replay campaign: panel and the revised seat")
    record = load(rp / "panel.json")
    panel = {name: record["panel"][name] for name in record["order"]}
    panel_sha = digest({name: canonical(spec) for name, spec in record["panel"].items()})
    report.check("panel hash recomputed equals the ledger", panel_sha == record["panel_sha256"]
                 == events["panel_frozen"]["panel_sha256"], panel_sha[:16])
    design = load_world(rp / "searches" / "design-w00")
    trees = {}
    for name, spec in protocol["panel"].items():
        trees[name] = rollout(design, spec, budget)["nodes"]
    revision = record["revision"]
    admitted = replay_campaign.Campaign.admit(SimpleNamespace(protocol=protocol), revision["source"], trees)
    report.check("the revision proposal is the incumbent's spec and is refused as a duplicate",
                 admitted == {k: revision[k] for k in ("admitted", "admission", "spec")}
                 and parse_spec(revision["source"]) == protocol["panel"][incumbent],
                 f"{revision['source']} -> {admitted['admission']}")
    report.check("the revised seat holds the preregistered fallback", panel["revised"] == protocol["fallback"]["spec"]
                 and record["revised_slot"] == protocol["fallback"]["name"],
                 f"{record['revised_slot']} = {canonical(panel['revised'])}")

    report.section("Replay campaign: searches")
    archives, rows, problems, done_of, cells_of = [], [], [], {}, {}
    replayed = mismatches = 0
    for group in ("design", "pilot", "rank", "confirm1"):
        policies = protocol["panel"] if group == "design" else panel
        for world in worlds[group]:
            directory = rp / "searches" / world
            cells, done = load_world(directory), load(directory / "done.json")
            cells_of[world], done_of[world] = cells, done
            online = {}
            for name, spec in policies.items():
                result = rollout(cells, spec, budget)
                online[name] = result["cells"]
                replayed += 1
                if result["cells"] != done["policies"][name]["cells"] \
                        or final_program(result["nodes"])["cell"] != done["policies"][name]["final_cell"] \
                        or len(result["cells"]) != budget:
                    mismatches += 1
            for name, spec in protocol["secondary_policies"].items():
                result = rollout(cells, spec, budget)
                if final_program(result["nodes"])["cell"] != done["secondary"][name]["final_cell"]:
                    mismatches += 1
            archive = as_archive(cells)
            problems += [f"{world}: {p}" for p in covering_checks(archive, online, policies, budget)]
            if covering_world_summary(archive, online, policies) != done["summary"]:
                problems.append(f"{world}: summary differs")
            if group == "rank":
                archives.append(archive)
    report.check("every policy replays its own recorded search (8 cells, same final program)", mismatches == 0,
                 f"{replayed} searches on {sum(len(worlds[g]) for g in ('design', 'pilot', 'rank', 'confirm1'))} "
                 f"covering worlds, {mismatches} mismatches")
    report.check("covering invariants hold on every covering world", not problems, "; ".join(problems[:3]))
    diagnostic, wrong = [], 0
    for name in worlds["diag"]:
        nodes = lines(rp / "searches" / name / "nodes.jsonl")
        chooser = recorder_chooser(lambda ordinal, name=name: coloring.seed_for(protocol["master_seed"], "recorder",
                                                                                f"{name}/{ordinal}"))
        wrong += sum(chooser(nodes[:i]) != nodes[i]["parent"] for i in range(1, len(nodes)))
        wrong += len(nodes) - 1 != protocol["diagnostic_archives"]["calls"]
        diagnostic.append(nodes)
    report.check("random partial archives: every parent is the frozen uniform recorder's choice", wrong == 0,
                 f"{len(diagnostic)} archives of {protocol['diagnostic_archives']['calls']} calls")

    report.section("Replay campaign: sealed ranking")
    rankings = load(rp / "rankings.json")
    rankings_sha = digest(rankings)
    report.check("rankings.json hash equals the ledger and the delivered commitment",
                 rankings_sha == events["rankings_sealed"]["rankings_sha256"]
                 == delivered["rankings.json"]["canonical_sha256"], rankings_sha[:16])
    primary = pair_predictions(archives, panel, budget, incumbent=incumbent)
    report.check("28 pair predictions recomputed from the 8 ranking worlds equal the sealed ones",
                 digest(primary) == digest(rankings["primary"]),
                 f"{len(primary['pairs'])} pairs, {primary['fully_tied_pairs']} fully tied")
    report.check("leave-one-archive-out weights equal the sealed ones",
                 digest(leave_one_archive_out(archives, panel, budget))
                 == digest(rankings["sensitivity_leave_one_archive_out"]))
    weights = primary["weights"]
    exact = {name: fraction(value) for name, value in weights.items()}
    report.check("sealed weights equal the published fractions", exact == PUBLISHED["weights"],
                 ", ".join(f"{n} {v}" for n, v in exact.items()))
    random_partial = random_archive_diagnostic(diagnostic, panel, budget, incumbent)
    report.check("random-archive diagnostic recomputed equals the sealed one",
                 digest(random_partial) == digest(rankings["diagnostic_random_archives"]))
    covered = sum(item["coverage"]["covered"] for item in random_partial["policies"].values())
    requests = sum(item["coverage"]["requests"] for item in random_partial["policies"].values())
    full = sum(item["fully_covered_archives"] for item in random_partial["policies"].values())
    runs = len(panel) * len(diagnostic)
    report.check("partial archives: covered requests and fully covered runs",
                 (covered, requests, full, runs) == PUBLISHED["partial_coverage"],
                 f"{covered}/{requests} requests ({covered / requests:.1%}), {full}/{runs} runs")
    report.check("partial archives put most weight on restart_root",
                 near(random_partial["weights"]["restart_root"], PUBLISHED["partial_restart_root_weight"]),
                 f"{random_partial['weights']['restart_root']:.5f}; constant scores "
                 f"{random_partial['weights_constant_scores']['restart_root']:.5f}")
    tie = (primary["constant_scores_tie_failures"], random_partial["constant_scores_tie_failures"])
    print(f"     constant-score tie failures among full-budget pairs: primary {tie[0]}, diagnostic {tie[1]}")

    report.section("Replay campaign: blind measurement and analysis")
    blind = load(rp / "blind-confirm1.json")
    report.check("blind-confirm1.json hash equals the ledger",
                 digest(blind) == next(e for e in chronology if e["kind"] == "blind_measured"
                                       and e["group"] == "confirm1")["blind_sha256"])
    finals_ok = all(
        item["programs"][name]["final_cell"] == done_of[world]["policies"][name]["final_cell"]
        and item["programs"][name]["source"] == cells_of[world][item["programs"][name]["final_cell"]]["source"]
        for world, item in blind.items() for name in panel)
    report.check("each blind program is the final program of its policy's search", finals_ok)
    calls = lines(rp / "calls.jsonl")
    costs = cost_table(calls, rp, worlds)
    validity = status_counts(rp, worlds)
    rows, rewards, incomplete, world_problems = [], {}, [], []
    for world, item in blind.items():
        if item.get("missing") or any(name not in item["programs"] for name in panel):
            incomplete.append(world)
            continue
        world_problems += [f"{world}: {p}" for p in done_of[world]["checks"]]
        archive = as_archive(cells_of[world])
        rewards[world] = {name: official([archive], spec, budget)["reward"] for name, spec in panel.items()}
        rows.append({"world": world, "outcomes": {n: item["programs"][n]["blind_mean_colors"] for n in panel},
                     "identical_finals": item["identical_finals"],
                     "secondary": {n: item["programs"][n]["blind_mean_colors"] for n in item["programs"]
                                   if n not in panel}})
    over_cap = sum(c.get("prompt_tokens") is not None and c["prompt_tokens"]
                   > protocol["roles"][ROLE_OF_BUCKET.get(c["bucket"], "mutation")]["max_input_tokens"] for c in calls)
    technical = bool(incomplete or world_problems or rankings["covering_problems"] or over_cap
                     or validity["lost_fraction"] > protocol["lost_fraction_break"])
    look = protocol["looks"][0]
    result = analysis.analyze(
        rows, weights, protocol["delta"], look["level"], conservative_level=look["conservative_level"],
        technical=technical, unidentified=rankings["unidentified"], incumbent=incumbent, rewards=rewards,
        secondary_weights={"september": primary["weights_september"],
                           "incumbent_kept_on_ties": primary["weights_incumbent_kept"],
                           "last_ranked_instead_of_first": primary["weights_bottom"],
                           "constant_score_preference": primary["weights_constant_scores"],
                           "random_partial_archives": random_partial["weights"]})
    result["secondary"]["leave_one_ranking_world_out"] = [
        {"without": item["without"], "mean_gain": sum(analysis.gain(r["outcomes"], item["weights"]) for r in rows)
         / len(rows)} for item in rankings["sensitivity_leave_one_archive_out"]]
    secondary_policies = {}
    for name in protocol["secondary_policies"]:
        values = [r["secondary"][name] for r in rows if name in r["secondary"]]
        if values:
            secondary_policies[name] = {"mean_blind_colors": sum(values) / len(values), "worlds": len(values)}
    result.update({"look": 1, "worlds": [r["world"] for r in rows], "incomplete": incomplete,
                   "covering_problems": world_problems, "calls_over_input_cap": over_cap, "validity": validity,
                   "costs": costs, "secondary_policies": secondary_policies,
                   "same_policy_tops_every_pair": primary["same_policy_tops_every_pair"],
                   "modal_policy_share": primary["modal_policy_share"],
                   "scope": "conditional on the 8 sealed ranking worlds and on this panel; the fresh "
                            "confirmation world is the independent unit"})
    if not result["primary"]["continue_to_next_look"]:
        result["final"] = True
    analyzed = events["analyzed"]
    report.check("recomputed analysis record is identical to the one sealed in the ledger",
                 digest(result) == analyzed["analysis_sha256"], analyzed["analysis_sha256"][:16])
    p = result["primary"]
    guard = p["conservative"]
    print("     gains per world: " + " ".join(fmt(g) for g in result["gains"]))
    report.check("mean gain, colors per graph (positive = replay better)", near(p["mean"], PUBLISHED["mean_gain"]),
                 f"{p['mean']:+.6f} over {p['n']} worlds, sd {p['sd']:.6f}")
    report.check("nominal 99% interval", near(p["low"], PUBLISHED["nominal"][0]) and near(p["high"], PUBLISHED["nominal"][1]),
                 f"[{fmt(p['low'])}, {fmt(p['high'])}]")
    report.check("guard 99.5% interval", near(guard["low"], PUBLISHED["guard"][0]) and near(guard["high"], PUBLISHED["guard"][1]),
                 f"[{fmt(guard['low'])}, {fmt(guard['high'])}]")
    report.check("both readings give no_useful_gain; the margin 0.03125 is above both upper bounds",
                 p["verdict_nominal"] == guard["verdict"] == p["verdict"] == PUBLISHED["verdict"]
                 and guard["high"] < protocol["delta"], f"{p['verdict_nominal']} / {guard['verdict']}")
    confirm2 = [c for c in calls if c["bucket"] == "confirm2"]
    report.check("stop rule: look 1 is final at 12 worlds and no confirm2 call exists",
                 not p["continue_to_next_look"] and p["n"] == PUBLISHED["worlds"] and not confirm2,
                 f"continue_to_next_look={p['continue_to_next_look']}, technical={technical}")
    report.check("exact sign-flip test", near(p["sign_flip"]["p"], PUBLISHED["sign_flip_p"], 4),
                 f"p = {p['sign_flip']['p']:.4f} ({p['sign_flip']['method']})")
    means = result["policy_mean_colors"]
    report.check("blind mean colors per policy", all(near(means[n], v) for n, v in PUBLISHED["policy_blind_colors"].items()),
                 ", ".join(f"{n} {v:.5f}" for n, v in means.items()))
    uniform = sum(means.values()) / len(means)
    mixture = sum(weights[n] * means[n] for n in means)
    report.check("uniform and sealed mixtures", near(uniform, PUBLISHED["uniform_mixture"])
                 and near(mixture, PUBLISHED["sealed_mixture"]), f"{uniform:.5f} vs {mixture:.5f}")
    partial = result["secondary"]["random_partial_archives"]
    report.check("secondary: gain with the partial archives' weights",
                 all(near(a, b) for a, b in zip((partial["mean"], partial["low"], partial["high"]),
                                               PUBLISHED["partial_weights_gain"])),
                 f"{partial['mean']:+.5f}, descriptive 99% [{fmt(partial['low'])}, {fmt(partial['high'])}]")
    report.check("no world has six identical final programs", result["identical_final_programs_worlds"] == 0)
    loo = [item["mean_gain"] for item in result["secondary"]["leave_one_ranking_world_out"]]
    print(f"     leave one ranking world out: mean gain from {min(loo):+.5f} to {max(loo):+.5f}")
    t = analysis.t_quantile(1 - 0.05 / len(panel) / 2, len(rows) - 1)
    uppers = {}
    for name in panel:
        contrast = [sum(r["outcomes"].values()) / len(panel) - r["outcomes"][name] for r in rows]
        mean, sd = analysis.mean_sd(contrast)
        uppers[name] = mean + t * sd / math.sqrt(len(rows))
    dsatur = sum(blind[r["world"]]["dsatur_mean_colors"] for r in rows) / len(rows)
    report.check("post-hoc reading aids: simultaneous 95% bound on any mixture's gain, DSATUR blind mean",
                 near(max(uppers.values()), PUBLISHED["any_mixture_upper"])
                 and near(dsatur, PUBLISHED["dsatur_blind"]),
                 f"upper bound {max(uppers.values()):.5f} ({max(uppers, key=uppers.get)}), panel mean minus best "
                 f"{uniform - min(means.values()):.5f}; DSATUR {dsatur:.5f}, uniform panel saves {dsatur - uniform:.5f}")

    report.section("Replay campaign: chronology and costs")
    first_call = min(c["start_index"] for c in calls)
    first_of = {b: min(c["start_index"] for c in calls if c["bucket"] == b) for b in {c["bucket"] for c in calls}}
    order_ok = (events["sealed"]["index"] < first_call and events["panel_frozen"]["index"] < first_of["pilot"]
                and events["rankings_sealed"]["index"] < first_of["confirm1"]
                and max(c["index"] for c in calls if c["bucket"] == "confirm1") < analyzed["index"])
    report.check("seal before the first call, panel before the pilot, rankings before the first confirmation call",
                 order_ok, f"seal {events['sealed']['index']} < call {first_call}; rankings "
                 f"{events['rankings_sealed']['index']} < confirm1 {first_of['confirm1']}")
    total = costs["total"]
    print("     bucket      calls  lost  input  output  seconds")
    for bucket, row in costs["by_bucket"].items():
        print(f"     {bucket:<10} {row['calls']:>6} {row['lost']:>5} {row['input_tokens']:>6} {row['output_tokens']:>7} "
              f"{row['seconds']:>8.1f}")
    report.check("physical calls, tokens and losses",
                 (total["calls"], total["input_tokens"], total["output_tokens"], total["lost"])
                 == (PUBLISHED["calls"], PUBLISHED["input_tokens"], PUBLISHED["output_tokens"], PUBLISHED["lost"]),
                 f"{total['calls']} calls, {total['input_tokens']} in, {total['output_tokens']} out, {total['lost']} lost")
    seeds = {c["seed"] for c in calls}
    report.check("one distinct seed per call, every call HTTP 200 and finished",
                 len(seeds) == len(calls) and all(c["http_status"] == 200 and c["status"] == "succeeded"
                                                  and c["finish_reason"] == "stop" for c in calls))
    shared = costs["covering_worlds"]
    report.check("covering worlds: logical calls served by physical cells",
                 (shared["logical_calls"], shared["physical_cells"]) == (PUBLISHED["logical_calls"], PUBLISHED["physical_cells"]),
                 f"{shared['logical_calls']} logical, {shared['physical_cells']} physical, "
                 f"{shared['calls_saved_by_sharing']} shared")
    statuses = validity["statuses"]
    report.check("mutation cells: valid and grammar rejections",
                 (validity["cells"], statuses.get("valid"), statuses.get("invalid_grammar")) == PUBLISHED["cells"],
                 f"{validity['cells']} cells: {statuses}")
    usage = load(rp / "resource-use.json")
    minutes = (iso(usage["FinishedAt"]) - iso(usage["StartedAt"])) / 60
    report.check("GPU reservation from the Docker timestamps", near(minutes, PUBLISHED["gpu_minutes"], 2),
                 f"{minutes:.2f} min; server and client HTTP 200 counts {usage['http_counts']['server']} / "
                 f"{usage['http_counts']['client']}")
    return {"protocol": protocol, "lots": lots, "blind": blind, "cells": cells_of, "worlds": worlds,
            "diagnostic": diagnostic, "result": result}


def iso(text):
    from datetime import datetime
    return datetime.fromisoformat(text.replace("Z", "+00:00")[:26] + "+00:00").timestamp()


def cost_table(calls, rp, worlds):
    rows = {}
    for call in calls:
        row = rows.setdefault(call["bucket"], {"calls": 0, "lost": 0, "input_tokens": 0, "output_tokens": 0,
                                               "seconds": 0.0, "unreported_usage": 0})
        row["calls"] += 1
        row["seconds"] += call.get("seconds") or 0.0
        row["lost"] += call["status"] == "infrastructure_error"
        if type(call.get("prompt_tokens")) is int:
            row["input_tokens"] += call["prompt_tokens"]
            row["output_tokens"] += call.get("completion_tokens") or 0
        else:
            row["unreported_usage"] += 1
    total = {key: sum(row[key] for row in rows.values()) for key in
             ("calls", "lost", "input_tokens", "output_tokens", "seconds", "unreported_usage")}
    shared = {"logical_calls": 0, "physical_cells": 0}
    for path in sorted((rp / "searches").glob("*-w*")):
        if (path / "done.json").exists():
            summary = load(path / "done.json")["summary"]
            shared["logical_calls"] += summary["logical_calls"]
            shared["physical_cells"] += summary["cells"]
    shared["calls_saved_by_sharing"] = shared["logical_calls"] - shared["physical_cells"]
    return {"by_bucket": rows, "total": total, "covering_worlds": shared}


def status_counts(rp, worlds):
    counts = {}
    for path in sorted((rp / "searches").glob("*")):
        if (path / "cells.jsonl").exists():
            records = [cell for key, cell in load_world(path).items() if key]
        else:
            records = lines(path / "nodes.jsonl")[1:]
        for record in records:
            counts[record["status"]] = counts.get(record["status"], 0) + 1
    total = sum(counts.values())
    return {"statuses": counts, "cells": total, "lost_fraction": counts.get("lost", 0) / total if total else 0.0}


# Rescoring workers (separate processes)

def _blind_world(args):
    master, name, count, identity, programs, dsatur = args
    lot = Lot(master, name, count)
    differences = [] if lot.identity() == identity else [f"{name}: lot identity differs"]
    if lot.summary(parse("sat, deg"))["mean"] != dsatur:
        differences.append(f"{name}: DSATUR mean differs")
    for policy, (source, mean) in programs.items():
        if lot.summary(parse(source))["mean"] != mean:
            differences.append(f"{name}: {policy} blind mean differs")
    return name, differences


def _working_world(args):
    master, name, count, identity, records = args
    lot = Lot(master, name, count)
    differences = [] if lot.identity() == identity else [f"{name}: lot identity differs"]
    root = next(r for r in records if r.get("status") == "root")
    if lot.summary(parse(root["source"]))["total"] != root["total"]:
        differences.append(f"{name}: root total differs")
    rescored = 0
    for record in records:
        if record.get("status") == "root" or record.get("source") is None:
            continue
        again = score_source(lot, record["source"], root["total"])
        rescored += 1
        if again["valid"] != record["valid"] or again.get("saved") != record.get("saved") \
                or again.get("total") != record.get("total") or again.get("by_type") != record.get("by_type"):
            differences.append(f"{name}: {record.get('path', record.get('id'))} score differs")
    return name, differences, rescored


def _calibration_program(args):
    protocol, source = args
    lots = coloring.Bench.make_lots(protocol)
    labels = coloring.Bench.make_labels(protocol, lots)
    key = parse(source)
    return source, {lot: (lambda row: {"totals": row["totals"], "decisions_sha256": row["decisions_sha256"]})(
        score_lot(lots[lot], labels[lot], key)) for lot in coloring.LOTS}


def _replication_lot(args):
    namespace, lot, rules = args
    keys = [parse(rule) for rule in rules]
    functions = [key.functions() for key in keys]
    rows = []
    for index in range(1024):
        family = FAMILIES[index % 8]
        graph = make_graph(namespace, lot, index, family)
        label, = permutations(namespace, lot, index, graph.n, 1)
        shared = relabel(graph, label)
        rows.append((lot, index, index % 8, fingerprint(graph),
                     *[color_graph(shared, key, fn)["colors"] for key, fn in zip(keys, functions)]))
    return rows


def rescore_replay(report, evidence, state, full, jobs):
    rp = evidence / "replay"
    protocol, lots = state["protocol"], {item["name"]: item for item in state["lots"]}
    report.section("Replay campaign: rescoring from the lot seeds (" + ("full" if full else "blind") + ")")
    started = time.monotonic()
    tasks = []
    for group, path in (("confirm1", "blind-confirm1.json"), ("pilot", "blind-pilot.json")):
        stored = load(rp / path)
        for world, item in stored.items():
            name = f"{world}-blind"
            tasks.append((protocol["master_seed"], name, lots[name]["count"], lots[name],
                          {p: (v["source"], v["blind_mean_colors"]) for p, v in item["programs"].items()},
                          item["dsatur_mean_colors"]))
    with ProcessPoolExecutor(jobs) as pool:
        differences = [d for _, found in pool.map(_blind_world, tasks) for d in found]
    report.check("blind lots regenerate and every final program rescoring gives its recorded mean",
                 not differences, f"{len(tasks)} lots of 4,096 graphs, {time.monotonic() - started:.0f} s"
                 + (f"; {differences[:3]}" if differences else ""))
    if not full:
        return
    started = time.monotonic()
    tasks = []
    for path in sorted((rp / "searches").glob("*")):
        name = f"{path.name}-work"
        records = list(load_world(path).values()) if (path / "cells.jsonl").exists() else lines(path / "nodes.jsonl")
        tasks.append((protocol["master_seed"], name, lots[name]["count"], lots[name], records))
    total, differences = 0, []
    with ProcessPoolExecutor(jobs) as pool:
        for _, found, count in pool.map(_working_world, tasks):
            differences += found
            total += count
    report.check("working lots regenerate and every generated key rescoring gives its recorded score",
                 not differences, f"{total} keys on {len(tasks)} lots of 1,024 graphs, "
                 f"{time.monotonic() - started:.0f} s" + (f"; {differences[:3]}" if differences else ""))
    started = time.monotonic()
    fingerprints = sorted(row["fingerprint"] for row in csv.DictReader(
        (evidence / "replication" / "paired.csv").read_text(encoding="utf-8").splitlines()))
    exclusion = "\n".join(fingerprints) + "\n"
    report.check("the replication fingerprints rebuild the pinned exclusion file",
                 digest(exclusion) == protocol["replication_exclusion_sha256"], digest(exclusion)[:16])
    scratch = Path(os.environ.get("TMPDIR", "/tmp")) / "milestone4-exclusion.txt"
    scratch.write_text(exclusion, encoding="ascii")
    owners, replication = excluded_fingerprints(scratch)
    scratch.unlink()

    def regenerate():
        for name, count in replay_campaign.lot_names(protocol):
            lot = Lot(protocol["master_seed"], name, count)
            if lot.identity() != lots[name]:
                differences.append(f"{name}: identity differs")
            yield lot
    differences = []
    clashes = disjoint(regenerate(), owners)
    report.check("every campaign lot is disjoint from earlier graphs and the replication, up to relabelling",
                 not clashes and not differences, f"{len(owners)} excluded graphs, {len(replication)} replication "
                 f"fingerprints, {len(clashes)} clashes, {time.monotonic() - started:.0f} s")


# Calibration v3

def calibration_check(report, evidence, rescore, jobs):
    cal = evidence / "calibration"
    sealed, hashes, chronology = load(cal / "sealed.json"), load(cal / "protocol-hashes.json"), load(cal / "chronology.json")
    report.section("Calibration v3: provenance and gate")
    protocol = sealed_code(report, "calibration", coloring.DEFAULTS, coloring.code_manifest(), hashes, sealed, chronology)
    evaluation = load(cal / "evaluation.json")
    gate = protocol["gate"]
    programs = evaluation["programs"]
    seeds = [coloring.seed_for(protocol["master_seed"], "draw", i) for i in range(protocol["draws"])]
    report.check("16 draws with the frozen seeds", [p["seed"] for p in programs] == seeds == hashes["draw_seeds"])
    root_total = sum(evaluation["root"]["validation"]["totals"])
    valid = [p for p in programs if p["valid"]]
    for p in valid:
        p["validation_saved"] = root_total - sum(p["scores"]["validation"]["totals"])
        p["signature"] = p["scores"]["probes"]["totals"]
        p["decisions"] = p["scores"]["probes"]["decisions_sha256"]
        p["key"] = {"canonical": parse(p["source"]).canonical}
        if p["key"]["canonical"] != p["canonical"]:
            report.check(f"slot {p['slot']}: canonical key", False)
    signatures = {tuple(p["signature"]) for p in valid}
    improvers = [p for p in valid if p["validation_saved"] >= gate["minimum_saved_colors"]]
    distinct = coloring.distinct_improvers(improvers)
    best = max(valid, key=lambda p: p["validation_saved"])
    expected = PUBLISHED["calibration"]
    report.check("DSATUR validation total and best key",
                 root_total == expected["dsatur"] and (best["source"], root_total - best["validation_saved"])
                 == expected["best"], f"DSATUR {root_total}; {best['source']} {root_total - best['validation_saved']}")
    observed = (len(valid), len(signatures), len(distinct))
    report.check("gate counts: valid draws, probe signatures, distinct improvers",
                 observed == (expected["valid"], expected["signatures"], expected["improvers"]),
                 f"{observed} against thresholds {gate['minimum_valid']}, {gate['minimum_signatures']}, "
                 f"{gate['minimum_improvers']} (improvers save >= {gate['minimum_saved_colors']} colors)")
    outcome = "success" if (observed[0] >= gate["minimum_valid"] and observed[1] >= gate["minimum_signatures"]
                            and observed[2] >= gate["minimum_improvers"]) else "null"
    report.check("calibration verdict is null", outcome == "null", outcome)
    print("     saved colors per draw: " + ", ".join(f"{p['slot']}:{p['validation_saved']:+d}" for p in valid))
    calls = lines(cal / "calls.jsonl")
    tokens = (len(calls), sum(c["prompt_tokens"] for c in calls), sum(c["completion_tokens"] for c in calls))
    report.check("calibration calls and tokens",
                 tokens == (expected["calls"], expected["input_tokens"], expected["output_tokens"]),
                 f"{tokens[0]} calls, {tokens[1]} in, {tokens[2]} out")
    if not rescore:
        return
    started = time.monotonic()
    lots = coloring.Bench.make_lots(protocol)
    labels = coloring.Bench.make_labels(protocol, lots)
    lots_ok = {name: digest([graph.edges_sha256 for graph in lot]) for name, lot in lots.items()} == hashes["lots_sha256"]
    labels_ok = {name: digest(value) for name, value in labels.items()} == hashes["permutations_sha256"]
    report.check("calibration lots and renumberings regenerate with the sealed hashes", lots_ok and labels_ok)
    sources = [protocol["root"]] + sorted({p["source"] for p in valid})
    with ProcessPoolExecutor(jobs) as pool:
        rescored = dict(pool.map(_calibration_program, [(protocol, s) for s in sources]))
    differences = [p["slot"] for p in valid if rescored[p["source"]] != {
        lot: {k: p["scores"][lot][k] for k in ("totals", "decisions_sha256")} for lot in coloring.LOTS}]
    if rescored[protocol["root"]] != {lot: {k: evaluation["root"][lot][k] for k in ("totals", "decisions_sha256")}
                                      for lot in coloring.LOTS}:
        differences.append("root")
    report.check("every calibration key rescoring gives its recorded totals and probe decisions", not differences,
                 f"{len(sources)} keys, {time.monotonic() - started:.0f} s" + (f"; {differences}" if differences else ""))


# CPU replication

def stratified(differences_by_type):
    means, variance = [], 0.0
    for values in differences_by_type:
        n = len(values)
        mean = sum(values) / n
        means.append(mean)
        variance += sum((v - mean) ** 2 for v in values) / (n - 1) / n
    estimate = sum(means) / len(means)
    half = 1.959963984540054 * math.sqrt(variance) / len(means)
    return estimate, estimate - half, estimate + half


def replication_check(report, evidence, rescore, jobs):
    folder = evidence / "replication"
    report.section("CPU replication of sat, nsatsum, deg")
    report.check("frozen replication manifest has its original SHA-256",
                 file_sha256(folder / "manifest.json") == REPLICATION_MANIFEST_SHA256, REPLICATION_MANIFEST_SHA256[:16])
    manifest = load(folder / "manifest.json")
    rows = list(csv.DictReader((folder / "paired.csv").read_text(encoding="utf-8").splitlines()))
    columns = ("dsatur", "winner", "nrdegsum", "rdeg")
    totals = tuple(sum(int(r[c]) for r in rows) for c in columns)
    fingerprints = {r["fingerprint"] for r in rows}
    expected = PUBLISHED["replication"]
    report.check("8,192 distinct graphs and color totals (DSATUR, winner, two controls)",
                 len(rows) == len(fingerprints) == expected["graphs"] and totals == expected["totals"],
                 f"{len(rows)} rows, {len(fingerprints)} fingerprints, totals {totals}")
    by_type = [[int(r["dsatur"]) - int(r["winner"]) for r in rows if int(r["type"]) == t] for t in range(8)]
    estimate, low, high = stratified(by_type)
    saved = totals[0] - totals[1]
    report.check("saved colors and stratified mean against DSATUR with its 95% interval",
                 saved == expected["saved"] and near(estimate, expected["mean"]) and near(low, expected["ci"][0])
                 and near(high, expected["ci"][1]), f"{saved} colors, {estimate:.5f} [{low:.5f}, {high:.5f}]")
    planted5 = sum(sum(by_type[t]) for t in (4, 6))
    others, _, _ = stratified([by_type[t] for t in (0, 1, 2, 3, 5, 7)])
    report.check("planted five-class share and the other six types",
                 planted5 == expected["planted5"] and near(others, expected["others_mean"]),
                 f"{planted5} of {saved} colors; others {others:.5f}")
    for label, column in (("nrdegsum", "nrdegsum"), ("rdeg", "rdeg")):
        estimate, low, high = stratified([[int(r[column]) - int(r["winner"]) for r in rows if int(r["type"]) == t]
                                          for t in range(8)])
        print(f"     winner vs control ending in {label}: {estimate:+.5f} [{low:+.5f}, {high:+.5f}] (descriptive)")
    if not rescore:
        return
    started = time.monotonic()
    tasks = [(manifest["namespace"], lot, manifest["rules"]) for lot in manifest["lots"]]
    with ProcessPoolExecutor(jobs) as pool:
        again = [row for chunk in pool.map(_replication_lot, tasks) for row in chunk]
    stored = [(r["lot"], int(r["index"]), int(r["type"]), r["fingerprint"], *(int(r[c]) for c in columns)) for r in rows]
    report.check("regenerated graphs and four colorings equal every published row", sorted(again) == sorted(stored),
                 f"{len(again)} graphs x {len(manifest['rules'])} rules, {time.monotonic() - started:.0f} s")


# Bundle provenance (host)

def provenance(report, sums):
    report.section(f"Working tree against {sums.relative_to(ROOT)}")
    differ, missing, same = [], [], 0
    for line in sums.read_text(encoding="utf-8").splitlines():
        expected, name = line.split(None, 1)
        path = ROOT / name.lstrip("*")
        if not path.is_file():
            missing.append(name)
        elif file_sha256(path) != expected:
            differ.append(name)
        else:
            same += 1
    print(f"     identical {same}, changed {len(differ)}, absent {len(missing)}")
    for name in differ:
        print(f"     changed: {name}")
    for name in missing:
        print(f"     absent:  {name}")
    executed = [name for name in differ + missing if name.endswith(".py") or Path(name).name.startswith("Dockerfile")]
    report.check("no executed file (Python source, Dockerfile) differs from the bundle", not executed,
                 ", ".join(executed[:5]))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 scripts/milestone4.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify", help="recompute the published results")
    verify.add_argument("--evidence", type=Path, default=ROOT / "evidence" / "milestone4")
    verify.add_argument("--rescore", choices=("none", "blind", "full"), default="none",
                        help="blind: recolor blind lots, calibration and replication graphs (minutes); "
                             "full: also every working-lot key and the lot disjointness (about 7 minutes)")
    verify.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    bundle = sub.add_parser("provenance", help="compare the working tree with the executed bundle's checksums")
    bundle.add_argument("--sums", type=Path, default=ROOT / "replay" / "BUNDLE-SHA256SUMS")
    args = parser.parse_args(argv)
    if args.command == "verify" and sys.version_info < (3, 12):
        print("verify needs Python 3.12 or later, the runtime of the campaign: Python 3.12 changed sum() of floats to "
              "compensated summation, so older versions change the last bits of the analysis record and cannot "
              "reproduce its sealed hash. Use the Docker image or Python 3.12+.", file=sys.stderr)
        return 2
    report = Report()
    started = time.monotonic()
    if args.command == "provenance":
        provenance(report, args.sums.resolve())
    else:
        evidence = args.evidence.resolve()
        integrity(report, evidence)
        state = replay_check(report, evidence)
        if args.rescore != "none":
            rescore_replay(report, evidence, state, args.rescore == "full", args.jobs)
        calibration_check(report, evidence, args.rescore != "none", args.jobs)
        replication_check(report, evidence, args.rescore != "none", args.jobs)
    print(f"\n{report.passed} checks passed, {len(report.failed)} failed, {time.monotonic() - started:.0f} s")
    for name in report.failed:
        print(f"FAILED: {name}")
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
