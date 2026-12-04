"""Command line of the prospective replay test. Every phase is a separate, resumable command."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from urllib import request as urlrequest

from dream_coloring.bench import Halt, load
from dream_coloring.export import export, verify_export

from . import controls
from .agent import ReplayAgent
from .campaign import Campaign, recount
from .mock import server

SIMULATION = {
    "graphs": {"working": 48, "blind": 96},
    "worlds": {"design": 1, "pilot": 2, "rank": 4, "confirm": 4},
    "looks": [{"worlds": 2, "level": 0.99, "conservative_level": 0.995},
              {"worlds": 4, "level": 0.96, "conservative_level": 0.99}],
    "diagnostic_archives": {"count": 3, "calls": 8, "recorder": "uniform over the root and every valid node"},
    "synthetic_controls": {"campaigns": 4, "fresh_worlds": 6},
    "pilot_gates": {"minimum_distinguishable": 0, "minimum_valid_fraction": 0.0, "minimum_improving_cells": 0},
}
BLIND_GROUPS = ("pilot", "confirm1", "confirm2")


def show(value):
    print(json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False))


def served_models(base_url):
    with urlrequest.urlopen(base_url.rstrip("/") + "/models", timeout=30) as response:
        return json.loads(response.read())


def open_campaign(output, base_url=None):
    campaign = Campaign(output)
    url = base_url or campaign.protocol["base_url"]
    campaign.agent = ReplayAgent(campaign.protocol, campaign.output / "agent_calls", url)
    return campaign


def simulate(output, fail_on=(), concurrency=2):
    started = time.monotonic()
    campaign = Campaign.prepare(output, SIMULATION, simulated=True)
    campaign.record_tokens(campaign.simulated_tokens())
    seal, _ = campaign.seal()
    looks = []
    with server(fail_on) as (url, instance):
        campaign = open_campaign(output, url)
        campaign.smoke(seal, served_models(url))
        campaign.generate(seal, "design")
        campaign.generate(seal, "pilot", concurrency)
        campaign.pilot_gates()
        campaign.generate(seal, "rank", concurrency)
        campaign.generate(seal, "diag", concurrency)
        campaign.rank()
        for look, group in ((1, "confirm1"), (2, "confirm2")):
            campaign.generate(seal, group, concurrency)
            campaign.close(group)
            campaign.blind(group)
            looks.append(campaign.analyze(look))
            if looks[-1].get("final"):
                break
        requests = len(instance.requests)
    campaign.close("pilot")
    campaign.blind("pilot")
    counted = recount(output)
    final = looks[-1]
    return {"seal": seal, "server_requests": requests, "looks": len(looks), "verdict": final["primary"]["verdict"],
            "primary": final["primary"], "costs": final["costs"], "validity": final["validity"],
            "recount_intact": counted["intact"], "recount_differences": counted["differences"],
            "seconds": time.monotonic() - started,
            "note": "scripted server, simulated seeds: plumbing only, never a result"}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m dream_replay")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, text, output=True):
        sub = commands.add_parser(name, help=text)
        if output:
            sub.add_argument("--output", required=True, type=Path)
        return sub

    sub = command("controls", "synthetic null and positive controls, CPU only", output=False)
    sub.add_argument("--campaigns", type=int, default=40)
    sub = command("prepare", "freeze lots, controls and worst-case requests")
    sub.add_argument("--exclude", type=Path, help="the replication's excluded-from-future.txt")
    sub.add_argument("--name")
    sub = command("tokens", "record the pinned-tokenizer count")
    sub.add_argument("--raw", required=True, type=Path)
    command("seal", "seal the campaign")
    sub = command("smoke", "one technical probe")
    sub.add_argument("--seal", required=True)
    sub.add_argument("--base-url")
    sub = command("generate", "generate one group of worlds or archives")
    sub.add_argument("--seal", required=True)
    sub.add_argument("--group", required=True, choices=("design", "pilot", "rank", "diag", "confirm1", "confirm2"))
    sub.add_argument("--base-url")
    sub.add_argument("--concurrency", type=int, default=1)
    command("gates", "label-blind pilot gates")
    command("rank", "compute and seal the replay predictions")
    sub = command("close", "close the generation of a group")
    sub.add_argument("--group", required=True, choices=("design", "pilot", "rank", "diag", "confirm1", "confirm2"))
    sub = command("blind", "measure the final programs of a group on its blind lots")
    sub.add_argument("--group", required=True, choices=BLIND_GROUPS)
    sub = command("analyze", "frozen analysis at a look")
    sub.add_argument("--look", required=True, type=int, choices=(1, 2))
    sub = command("recount", "rebuild everything from raw evidence")
    sub.add_argument("--no-rescore", action="store_true")
    command("status", "ledger and search counts")
    sub = command("export", "deterministic private archive")
    sub.add_argument("--archive", required=True, type=Path)
    sub = command("verify-export", "check an archive", output=False)
    sub.add_argument("--archive", required=True, type=Path)
    sub = command("simulate", "whole cycle against the scripted server, reduced sizes")
    sub.add_argument("--fail-on", type=int, nargs="*", default=[])
    sub.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args(argv)
    try:
        if args.command == "controls":
            result = controls.run(campaigns=args.campaigns)
            show(result)
            return 0 if result["passed"] else 1
        if args.command == "prepare":
            overrides = {"name": args.name} if args.name else None
            campaign = Campaign.prepare(args.output, overrides, replication_file=args.exclude)
            controls_record = load(args.output / "controls.json")
            show({"controls_passed": controls_record["passed"],
                  "lots_disjoint": controls_record["checks"]["lots_disjoint_up_to_relabelling"],
                  "frozen": {k: v for k, v in campaign.frozen_inputs().items() if k != "code_sha256"}})
            return 0 if controls_record["passed"] else 1
        if args.command == "tokens":
            show(Campaign(args.output).record_tokens(json.loads(args.raw.read_text())))
            return 0
        if args.command == "seal":
            seal, sealed = Campaign(args.output).seal()
            show({"seal": seal, **sealed})
            return 0
        if args.command == "smoke":
            campaign = open_campaign(args.output, args.base_url)
            show(campaign.smoke(args.seal, served_models(args.base_url or campaign.protocol["base_url"])))
            return 0
        if args.command == "generate":
            campaign = open_campaign(args.output, args.base_url)
            result = campaign.generate(args.seal, args.group, args.concurrency)
            if args.group == "design":
                show({key: result[key] for key in ("panel", "revised_slot", "panel_sha256",
                                                   "distinguishable_design_world")}
                     | {"admission": result["revision"]["admission"]})
            else:
                show(campaign.status())
            return 0
        if args.command == "gates":
            result = Campaign(args.output).pilot_gates()
            show(result)
            return 0 if result["continue"] else 4
        if args.command == "rank":
            sealed, record = Campaign(args.output).rank()
            show({"rankings_sha256": sealed, "weights": record["primary"]["weights"],
                  "unidentified": record["unidentified"],
                  "note": "send this hash to scout before the first confirmation call"})
            return 0
        if args.command == "close":
            Campaign(args.output).close(args.group)
            show({"closed": args.group})
            return 0
        if args.command == "blind":
            Campaign(args.output).blind(args.group)
            show({"blind": args.group})
            return 0
        if args.command == "analyze":
            result = Campaign(args.output).analyze(args.look)
            show({"primary": result["primary"], "final": result.get("final", False), "costs": result["costs"]})
            return 0
        if args.command == "recount":
            result = recount(args.output, rescore=not args.no_rescore)
            show(result)
            return 0 if result["intact"] else 1
        if args.command == "status":
            show(Campaign(args.output).status())
            return 0
        if args.command == "export":
            show(export(args.output, args.archive))
            return 0
        if args.command == "verify-export":
            result = verify_export(args.archive)
            show(result)
            return 0 if result["intact"] else 1
        if args.command == "simulate":
            result = simulate(args.output, args.fail_on, args.concurrency)
            show(result)
            return 0 if result["recount_intact"] else 1
    except Halt as error:
        print(f"halted: {error}", file=sys.stderr)
        return 3
    except ValueError as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
