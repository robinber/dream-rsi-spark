"""Command line of the graph-coloring calibration bench."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
from urllib import request as http

from .agent import ColoringAgent
from .bench import DEFAULTS, Bench, Halt, family_label, load, save
from .controls import run_controls
from .evaluator import score
from .export import export, verify_export
from .graphs import DIMACS, Graph, disjointness, make_lot, parse_dimacs, permutations, queen
from .grammar import parse
from .mock import server
from .recount import intact, programs_csv, recount


def show(value):
    print(json.dumps(value, indent=2, ensure_ascii=False))


def served_models(base_url):
    base = base_url.rstrip("/").removesuffix("/v1")
    with http.build_opener(http.ProxyHandler({})).open(f"{base}/v1/models", timeout=10) as response:
        return json.load(response)["data"]


def open_bench(output, base_url=None):
    protocol = load(Path(output) / "protocol.json")
    agent = ColoringAgent(protocol, Path(output) / "agent_calls", base_url or protocol["base_url"])
    return Bench(output, agent)


def smoke(bench, seal):
    bench.check_seal(seal)
    models = served_models(bench.agent._settings.endpoint.removesuffix("/chat/completions"))
    served = [item for item in models if item.get("id") == bench.protocol["model"]]
    if not served:
        raise ValueError(f"the server does not serve {bench.protocol['model']}")
    served = [{"id": item["id"], "root": item.get("root"), "max_model_len": item.get("max_model_len"),
               "revision_in_root": bench.protocol["model_revision"] in str(item.get("root"))} for item in served]
    return bench.smoke(seal, served)


def brief(report):
    return {"outcome": report["outcome"], "simulated": report["simulated"], "breaks": report["breaks"],
            "criteria": {k: {"observed": v["observed"], "threshold": v["threshold"], "passed": v["passed"]}
                         for k, v in report["criteria"].items()},
            "lost_slots": report["lost_slots"], "physical_calls": report["costs"]["physical_calls"],
            "draws": {k: report["costs"]["draws"][k] for k in ("calls", "lost_or_failed", "candidate_errors",
                                                                "prompt_tokens_reported", "completion_tokens_reported",
                                                                "truncated", "seconds")},
            "probes": report["costs"]["probes"]["calls"], "interpretation": report["interpretation"]}


def write_report(bench):
    report = bench.report()
    path = bench.output / "report.json"
    if path.exists():
        if load(path) != json.loads(json.dumps(report)):
            raise ValueError("report.json exists and differs; run recount to see why")
    else:
        save(path, report)
    csv_path = bench.output / "programs.csv"
    if not csv_path.exists():
        csv_path.write_text(programs_csv(load(bench.output / "evaluation.json")), encoding="utf-8")
    return report


def simulate(output, overrides, fail_on=()):
    """Whole cycle against a scripted server: plumbing only, never a calibration result."""
    Bench.prepare(output, overrides, simulated=True)
    protocol = load(Path(output) / "protocol.json")
    bench = Bench(output)
    bench.record_tokens(bench.simulated_tokens())
    seal, _ = bench.seal()
    with server(fail_on=fail_on) as (base_url, _):
        bench = Bench(output, ColoringAgent(protocol, Path(output) / "agent_calls", base_url))
        smoke(bench, seal)
        try:
            bench.generate(seal)
        except Halt as halt:
            print(f"simulated halt: {halt}", file=sys.stderr)
    bench.evaluate(seal, close=True)
    report = write_report(bench)
    checked = recount(output)
    return {"seal": seal, **brief(report), "recount_intact": intact(checked)}


def status(output):
    bench = Bench(output)
    states = bench.slots()
    count = {state: sum(s["state"] == state for s in states) for state in ("completed", "lost", "not_attempted")}
    return {"version": bench.protocol["version"], "simulated": bench.protocol["simulated"],
            "sealed": bench.sealed()["seal_sha256"] if bench.sealed() else None,
            "tokens": load(bench.output / "tokens.json") if (bench.output / "tokens.json").exists() else None,
            "controls_passed": load(bench.output / "controls.json")["passed"],
            "positive_control_passed": load(bench.output / "controls.json")["positive_control_passed"],
            "draws": count, "lost_slots": [s["slot"] for s in states if s["state"] == "lost"],
            "generation_closed": bench.closed(), "evaluated": (bench.output / "evaluation.json").exists(),
            "probes_used": sum(e["kind"] == "call_started" and e["bucket"] == "probe" for e in bench.ledger.events)}


def dimacs_check(path):
    data = Path(path).read_bytes()
    found = parse_dimacs(data.decode("ascii"), Path(path).stem)
    name = Path(path).stem
    if name not in DIMACS:
        raise ValueError(f"unknown instance {name}; expected one of {sorted(DIMACS)}")
    size = int(name.removeprefix("queen").split("_")[0])
    expected = DIMACS[name]
    return {"instance": name, "file_sha256": hashlib.sha256(data).hexdigest(),
            "file_matches_recorded_download": hashlib.sha256(data).hexdigest() == expected["file_sha256"],
            "edges_equal_generator": found.edges == queen(size).edges and found.n == queen(size).n,
            "vertices": found.n, "edges": len(found.edges)}


def dev_score(keys, master, lot_name, graphs, repeats):
    """Validation design on a development namespace: never on the calibration lots."""
    if master.startswith("dream-coloring-calibration") or master == DEFAULTS["master_seed"]:
        raise ValueError("dev-score refuses the calibration master seeds")
    started = time.monotonic()
    lot = make_lot(master, lot_name, graphs)
    labels = {graph.id: permutations(master, lot_name, index, graph.n, repeats) for index, graph in enumerate(lot)}
    root = score(lot, labels, parse(DEFAULTS["root"]))
    results = {}
    for text in keys:
        found = score(lot, labels, parse(text))
        by_graph = [a - b for a, b in zip(root["totals"], found["totals"])]
        by_family = {}
        for graph, value in zip(lot, by_graph):
            by_family[family_label(graph.family)] = by_family.get(family_label(graph.family), 0) + value
        results[text] = {"total": found["total"], "saved": root["total"] - found["total"],
                         "graphs_better_worse_equal": [sum(v > 0 for v in by_graph), sum(v < 0 for v in by_graph),
                                                       sum(v == 0 for v in by_graph)],
                         "saved_by_family": by_family}
    return {"master_seed": master, "lot": lot_name, "graphs": graphs, "repeats": repeats,
            "dsatur_total": root["total"], "keys": results, "seconds": time.monotonic() - started}


def lots_check(output, against):
    """For a later block: its lots must not repeat any graph of earlier blocks, up to relabelling."""
    mine = {name: tuple(Graph.restore(r) for r in records) for name, records in load(Path(output) / "lots.json").items()}
    earlier = {}
    for directory in against:
        for name, records in load(Path(directory) / "lots.json").items():
            for record in records:
                earlier[f"{Path(directory).name}:{record['id']}"] = record["fingerprint"]
    clashes = disjointness(mine, earlier)
    return {"disjoint": not clashes, "clashes": clashes}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m dream_coloring", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, text, output=True):
        item = sub.add_parser(name, help=text)
        if output:
            item.add_argument("--output", type=Path, required=True)
        return item

    command("controls", "CPU controls only; no directory, no model", output=False)
    command("dimacs-check", "compare a downloaded DIMACS queen file with the generator",
            output=False).add_argument("--file", type=Path, required=True)
    command("prepare", "freeze protocol, lots, renumberings, request and manifest; CPU only").add_argument(
        "--config", type=Path, help="JSON overrides, e.g. the positive control")
    command("tokens", "record the exact input-token count made with the pinned tokenizer").add_argument(
        "--raw", type=Path, required=True)
    command("seal", "seal the version before any model call")
    for name, text in (("smoke", "one technical probe, never a candidate"),
                       ("generate", "the 16 draws, each sent at most once"),
                       ("evaluate", "paired CPU evaluation from the raw responses")):
        item = command(name, text)
        item.add_argument("--seal", required=True)
        if name in ("smoke", "generate"):
            item.add_argument("--base-url")
        if name == "evaluate":
            item.add_argument("--close-generation", action="store_true",
                              help="evaluate although some draws were never sent; they count as lost")
    command("report", "outcome, costs and continuous results; never overwrites")
    command("recount", "recompute everything from the raw logs; writes nothing")
    command("status", "progress of a block")
    exported = command("export", "deterministic archive with SHA256SUMS")
    exported.add_argument("--archive", type=Path, required=True)
    command("verify-export", "check an archive", output=False).add_argument("--archive", type=Path, required=True)
    simulated = command("simulate", "whole cycle with a scripted server; never a result")
    simulated.add_argument("--config", type=Path)
    simulated.add_argument("--fail-on", type=int, nargs="*", default=[],
                           help="scripted HTTP failures on these request numbers (1-based)")
    scored = command("dev-score", "score keys against DSATUR on a development namespace", output=False)
    scored.add_argument("--key", action="append", required=True)
    scored.add_argument("--master-seed", required=True)
    scored.add_argument("--lot", default="development")
    scored.add_argument("--graphs", type=int, default=1024)
    scored.add_argument("--repeats", type=int, default=1)
    checked = command("lots-check", "disjointness of these lots from earlier blocks")
    checked.add_argument("--against", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        if args.command == "controls":
            result = run_controls()
            show({"passed": result["passed"], "failed": [k for k, v in result["checks"].items() if not v["passed"]],
                  "checks": len(result["checks"])})
            return 0 if result["passed"] else 1
        if args.command == "dimacs-check":
            result = dimacs_check(args.file)
            show(result)
            return 0 if result["edges_equal_generator"] else 1
        if args.command == "dev-score":
            show(dev_score(args.key, args.master_seed, args.lot, args.graphs, args.repeats))
            return 0
        if args.command == "verify-export":
            result = verify_export(args.archive)
            show(result)
            return 0 if result["intact"] else 1
        if args.command == "prepare":
            bench = Bench.prepare(args.output, load(args.config) if args.config else {})
            controls = load(args.output / "controls.json")
            show({"version": bench.protocol["version"], "manifest_sha256": bench.ledger.events[-1]["manifest_sha256"],
                  "controls_passed": controls["passed"],
                  "positive_control": controls["checks"]["positive_control_on_public_development"],
                  "request_sha256": json.loads((args.output / "manifest.json").read_text())["request_sha256"],
                  "utf8_bounds": {r: v["utf8_bound"] for r, v in load(args.output / "request.json").items()}})
            return 0 if controls["passed"] else 1
        if args.command == "simulate":
            result = simulate(args.output, load(args.config) if args.config else {}, args.fail_on)
            show(result)
            return 0 if result["recount_intact"] else 1
        if args.command == "tokens":
            show(Bench(args.output).record_tokens(load(args.raw)))
        elif args.command == "seal":
            seal, sealed = Bench(args.output).seal()
            show({"seal": seal, **sealed})
        elif args.command in ("smoke", "generate", "evaluate"):
            bench = open_bench(args.output, getattr(args, "base_url", None))
            if bench.protocol["simulated"] and args.command != "evaluate":
                raise ValueError("a simulated directory cannot host real calls")
            if args.command == "smoke":
                result = smoke(bench, args.seal)
                show(result)
                return 0 if result["schema_respected"] else 1
            if args.command == "generate":
                states = bench.generate(args.seal)
                show({state: sum(s["state"] == state for s in states) for state in ("completed", "lost")})
            else:
                evaluation = bench.evaluate(args.seal, args.close_generation)
                show({"programs": len(evaluation["programs"]), "valid": sum(p["valid"] for p in evaluation["programs"]),
                      "faults": evaluation["faults"], "seconds": evaluation["timing"]["seconds"],
                      "colorings": evaluation["timing"]["colorings"]})
        elif args.command == "report":
            show(brief(write_report(Bench(args.output))))
        elif args.command == "recount":
            result = recount(args.output)
            show(result)
            return 0 if intact(result) else 1
        elif args.command == "status":
            show(status(args.output))
        elif args.command == "export":
            show(export(args.output, args.archive))
        elif args.command == "lots-check":
            result = lots_check(args.output, args.against)
            show(result)
            return 0 if result["disjoint"] else 1
        return 0
    except Halt as halt:
        print(f"halted: {halt}", file=sys.stderr)
        return 3
    except (OSError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
