"""Offline recount of a recorded block: no model, no GPU, no Docker socket, nothing written."""
from __future__ import annotations

import math

from ..core import World
from ..run import source_manifest
from .block import CONTROL, EXTENSION, Block, load
from .report import compose
from .task import digest, make_streams

_RELATIVE = 1e-9


def differences(stored, recomputed, path=""):
    """Every field that differs, as dotted path -> [stored, recomputed]."""
    if isinstance(stored, dict) and isinstance(recomputed, dict):
        found = {}
        for key in sorted({*stored, *recomputed}):
            found.update(differences(stored.get(key), recomputed.get(key), f"{path}.{key}" if path else key))
        return found
    if isinstance(stored, list) and isinstance(recomputed, list) and len(stored) == len(recomputed):
        found = {}
        for index, (left, right) in enumerate(zip(stored, recomputed)):
            found.update(differences(left, right, f"{path}[{index}]"))
        return found
    numbers = all(type(value) in (int, float) for value in (stored, recomputed))
    if stored == recomputed or (numbers and math.isclose(stored, recomputed, rel_tol=_RELATIVE)):
        return {}
    return {path: [stored, recomputed]}


def integrity(block: Block):
    """The ledger chain is verified when the block opens; these are the remaining recorded hashes."""
    output, manifest, sealed = block.output, load(block.output / "manifest.json"), load(block.output / "sealed.json")
    seal = digest(sealed)
    sources = source_manifest()
    frozen = manifest["source_sha256"]
    return {"ledger_events": len(block.ledger.events), "ledger_head": block.ledger.head, "seal_sha256": seal,
            "seal_in_ledger": any(event["kind"] == "sealed" and event["seal_sha256"] == seal
                                  for event in block.ledger.events),
            "archives_match_seal": all(digest(load(output / "archives" / f"{name}.json")["world"]) == expected
                                       for name, expected in sealed["archives_sha256"].items()),
            "protocol_matches_manifest": digest(block.protocol) == manifest["protocol_sha256"],
            "streams_regenerate": {name: digest([stream.record() for stream in make_streams(
                name, spec, block.protocol["master_seed"])]) == manifest["streams_sha256"][name]
                for name, spec in block.protocol["streams"].items()},
            "code_changed_since_prepare": sorted(name for name in {*frozen, *sources}
                                                 if frozen.get(name) != sources.get(name))}


def recount(block: Block):
    report = compose(block)
    costs = report["costs"]
    arms = {name: costs["by_bucket"].get(f"arm:{name}", {}).get("calls", 0)
            for name in (*report["panel"], CONTROL, EXTENSION)}
    checks = integrity(block)
    counts = {"physical_calls_in_ledger": costs["everything"]["calls"],
              "input_tokens_in_ledger": costs["everything"]["input_tokens"],
              "output_tokens_in_ledger": costs["everything"]["output_tokens"],
              "evaluations": costs["everything"]["evaluations"],
              "calls_by_arm_at_deployment": arms,
              "selector_from_scratch": {name: cost["calls"] for name, cost in costs["selector_from_scratch"].items()},
              "fixed_stop_from_scratch": costs["fixed_stop_from_scratch"]["calls"],
              "independent_trajectory_with_extension": report["results"].get(EXTENSION, {}).get(
                  "actually_spent", {}).get("calls"),
              "arms_reaching_target": sum(item["reached"] for item in report["results"].values()),
              "best_quality_by_arm": {name: item["final"]["quality"] for name, item in report["results"].items()},
              "best_fit_root": {"quality": World.restore(load(block.output / "roots" / "search.json")).root.score,
                                "calls": costs["by_bucket"]["shared:root"]["calls"]}}
    stored = block.output / "report.json"
    return {"simulated": report["simulated"], "target": report["target"], "integrity": checks, "counts": counts,
            "rank_agreement": report["rank_agreement"],
            "differences_from_stored_report": differences(load(stored), report) if stored.exists() else None}


def intact(result):
    checks = result["integrity"]
    return (checks["seal_in_ledger"] and checks["archives_match_seal"] and checks["protocol_matches_manifest"]
            and all(checks["streams_regenerate"].values()))
