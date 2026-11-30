"""Command line for one bounded bin-packing block."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
from urllib import request as http

from ..run import save
from .agent import BinPackAgent
from .audit import audit
from .block import Block, Halt, load, utc
from .mock import server
from .preflight import run as run_preflight
from .recount import intact, recount
from .report import build
from .task import FixtureRuntime, SandboxRuntime, digest


def runtime_for(image):
    if image == FixtureRuntime.image:
        return FixtureRuntime()
    runtime = SandboxRuntime(image)
    runtime.pin_image()
    return runtime


def open_block(output, with_agent=False, base_url=None):
    protocol = load(output / "protocol.json")
    agent = None
    if with_agent:
        agent = BinPackAgent(protocol, output / "agent_calls", base_url or protocol["base_url"])
    return Block(output, runtime_for(protocol["sandbox"]["image"]), agent)


def show(value):
    print(json.dumps(value, indent=2, ensure_ascii=False))


def smoke(block):
    """One neutral call: model identity, JSON schema, usage and decode speed."""
    block.verify()
    if not block.protocol["simulated"]:
        base = block.protocol["base_url"].rstrip("/").removesuffix("/v1")
        with http.build_opener(http.ProxyHandler({})).open(f"{base}/v1/models", timeout=10) as response:
            models = json.load(response)
        served = [item for item in models["data"] if item["id"] == block.protocol["model"]]
        if not served:
            raise ValueError(f"the server does not serve {block.protocol['model']}")
    else:
        served = [{"id": block.protocol["model"], "root": "scripted-mock"}]
    generated = block.call("probe", {}, block.seed("smoke", len(block.ledger.events)), "setup", "smoke",
                           len(block.ledger.events))
    usage = generated["usage"]
    seconds = block.ledger.events[-1]["seconds"]
    result = {"served": served, "status": generated["metadata"]["status"], "usage": usage, "seconds": seconds,
              "schema_respected": generated["source"] == "ready" and generated["proposal"] == "ready",
              "reported_usage": block.ledger.events[-1]["usage"] is not None}
    save(block.output / "smoke.json", result)
    return result


def status(output):
    block = open_block_without_runtime(output)
    searches = {path.stem: {key: load(path).get(key) for key in ("status", "stop", "offered")}
                for path in sorted((output / "searches").glob("*.json"))}
    archives = {path.stem: load(path).get("status") for path in sorted((output / "archives").glob("*.json"))}
    clock = load(output / "clock.json") if (output / "clock.json").exists() else None
    return {"utc": utc(), "clock": clock, "generation_seconds_left": block.generation_time_left() if clock else None,
            "archives": archives, "revision_status": load(output / "revision.json")["status"]
            if (output / "revision.json").exists() else None,
            "sealed": digest(load(output / "sealed.json")) if (output / "sealed.json").exists() else None,
            "searches": searches, "closed": block.closed(), "usage": block.ledger.usage()}


def open_block_without_runtime(output):
    class Detached:
        image = load(output / "protocol.json")["sandbox"]["image"]

    return Block(output, Detached())


def simulate(output, sandbox_image, overrides):
    """Full pipeline against a scripted server: checks plumbing, never research claims."""
    runtime = runtime_for(sandbox_image or FixtureRuntime.image)
    Block.prepare(output, {**overrides, "simulated": True}, sandbox_image=runtime.image,
                  driver_image=os.environ.get("DREAM_RSI_DRIVER_IMAGE"))
    protocol = load(output / "protocol.json")
    with server() as (base_url, _):
        block = Block(output, runtime, BinPackAgent(protocol, output / "agent_calls", base_url))
        block.start_clock()
        smoke(block)
        block.collect()
        seal, _ = block.freeze()
        block.online(seal)
        block.extend(seal)
    block.measure(seal)
    return build(block)


def brief(report):
    return {"simulated": report["simulated"], "seal": report["seal_sha256"],
            "common_budget_discoveries": report["common_budget_discoveries"],
            "arms": {name: {"reached": item["reached"], "quality": item["quality"],
                            "cost_to_target": item["cost_to_target"], "spent": item["actually_spent"],
                            "stop": item["stop"], "unseen": {k: v["score"] for k, v in item.get("unseen", {}).items()}}
                     for name, item in report["results"].items()},
            "predictions": {name: {"order": item["order"], "first": item["first"], "undefined": item["undefined"]}
                            for name, item in report["selectors"].items()},
            "fourth_arm": {k: report["fourth_arm"].get(k) for k in (
                "arm", "fallback_applied", "local_revision_status", "distinct_policies")},
            "rank_agreement": report["rank_agreement"], "warnings": report["seal_warnings"],
            "total_usage": report["costs"]["everything"]}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m dream_rsi.binpack", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, text):
        item = sub.add_parser(name, help=text)
        item.add_argument("--output", type=Path, required=True)
        return item

    prepare = command("prepare", "freeze protocol and manifest; CPU only, before any model call")
    prepare.add_argument("--sandbox-image", required=True)
    prepare.add_argument("--config", type=Path, help="JSON overrides of the default protocol")
    clock = command("clock", "start the occupancy clock")
    clock.add_argument("--started-utc", help="ISO 8601 time when the Spark became occupied")
    command("preflight", "adversarial CPU checks of the sandbox and evaluator")
    command("smoke", "one neutral model call")
    command("collect", "development and ranking archives, then the revision")
    command("freeze", "score the panel, tune the control and seal").add_argument(
        "--accept-warnings", action="store_true")
    for name, text in (("online", "fresh searches of every sealed arm"),
                       ("extend", "independent trajectory up to the selector budget"),
                       ("measure", "close generation, freeze champions, score unseen streams")):
        item = command(name, text)
        item.add_argument("--seal", required=True, help="SHA-256 printed by freeze")
        if name == "measure":
            item.add_argument("--accept-interrupted", action="store_true")
            item.add_argument("--after-deadline", action="store_true")
    command("report", "pre-registered outcomes and costs").add_argument(
        "--report-file", type=Path, help="destination; default OUTPUT/report.json, never overwritten")
    command("recount", "recheck hashes and recount costs of a recorded block; CPU only, writes nothing")
    audited = command("audit", "rerun every recorded program on every stream in the sandbox; CPU only")
    audited.add_argument("--sandbox-image", required=True)
    audited.add_argument("--audit-file", type=Path, required=True)
    command("status", "progress, remaining time and usage")
    simulated = command("simulate", "whole pipeline with a scripted server (no model)")
    simulated.add_argument("--sandbox-image", help="Docker image for generated code; default trusted subprocess")
    simulated.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    output = args.output
    try:
        if args.command in ("prepare", "simulate"):
            overrides = load(args.config) if args.config else {}
        if args.command == "prepare":
            image = runtime_for(args.sandbox_image).image
            Block.prepare(output, overrides, sandbox_image=image,
                          driver_image=os.environ.get("DREAM_RSI_DRIVER_IMAGE"))
            show({"protocol": str(output / "protocol.json"), "manifest_sha256": digest(load(output / "manifest.json")),
                  "sandbox_image": image})
        elif args.command == "simulate":
            show(brief(simulate(output, args.sandbox_image, overrides)))
        elif args.command == "status":
            show(status(output))
        elif args.command == "clock":
            open_block_without_runtime(output).start_clock(args.started_utc)
            show(load(output / "clock.json"))
        elif args.command == "report":
            show(brief(build(open_block_without_runtime(output), args.report_file)))
        elif args.command == "recount":
            result = recount(open_block_without_runtime(output))
            show(result)
            return 0 if intact(result) else 1
        elif args.command == "audit":
            if args.audit_file.exists():
                raise ValueError(f"{args.audit_file} already exists")
            result = audit(open_block_without_runtime(output), runtime_for(args.sandbox_image),
                           progress=lambda key: print(key[:12], file=sys.stderr, flush=True))
            save(args.audit_file, result)
            show({key: result[key] for key in ("summary", "best_fit_bins", "september_with_every_request_charged")})
        elif args.command == "preflight":
            protocol = load(output / "protocol.json")
            result = run_preflight(runtime_for(protocol["sandbox"]["image"]), protocol)
            save(output / "preflight.json", result)
            show({"passed": result["passed"], "failed": {k: v for k, v in result["checks"].items() if not v["passed"]},
                  "checks": len(result["checks"])})
            return 0 if result["passed"] else 1
        else:
            block = open_block(output, with_agent=args.command in ("smoke", "collect", "online", "extend"))
            if block.protocol["simulated"]:
                raise ValueError("a simulated directory cannot host real phases")
            if args.command == "smoke":
                result = smoke(block)
                show(result)
                return 0 if result["schema_respected"] and result["reported_usage"] else 1
            if args.command == "collect":
                record = block.collect()
                show({key: record[key] for key in ("status", "reason", "sha256", "duplicate_of", "cost")})
            elif args.command == "freeze":
                seal, sealed = block.freeze(args.accept_warnings)
                show({"seal": seal, "sealed_utc": sealed["sealed_utc"], "warnings": sealed["warnings"],
                      "rankings": {k: {"order": v["order"], "first": v["first"], "undefined": v["undefined"]}
                                   for k, v in sealed["rankings"].items()}, "arm_order": sealed["arm_order"],
                      "fourth_arm": {k: sealed["fourth_arm"].get(k) for k in (
                          "arm", "fallback_applied", "local_revision_status", "distinct_policies")},
                      "blocking_warnings_accepted": sealed["blocking_warnings_accepted"],
                      "cost_before_seal": sealed["cost_before_seal"]})
            elif args.command == "online":
                show(block.online(args.seal))
            elif args.command == "extend":
                show({"stop": block.extend(args.seal)})
            elif args.command == "measure":
                show({"measured_sources": len(block.measure(args.seal, args.accept_interrupted, args.after_deadline))})
        return 0
    except Halt as halt:
        print(f"halted: {halt}", file=sys.stderr)
        return 3
    except (OSError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
