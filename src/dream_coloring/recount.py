"""Offline recount from the raw call logs: no model, no network, nothing written."""
from __future__ import annotations

import csv
import io

from dream_rsi.binpack.recount import differences

from .bench import LOTS, Bench, code_manifest, load, strip_timing
from .graphs import digest


def recount(output):
    bench = Bench(output)
    manifest = load(bench.output / "manifest.json")
    sealed = bench.sealed()
    integrity = {"ledger_events": len(bench.ledger.events), "ledger_head": bench.ledger.head,
                 "seal_in_ledger": bool(sealed) and (bench.output / "sealed.json").exists()
                 and digest(load(bench.output / "sealed.json")) == sealed["seal_sha256"],
                 "code_changed_since_prepare": sorted(name for name in {*manifest["code_sha256"], *code_manifest()}
                                                      if manifest["code_sha256"].get(name) != code_manifest().get(name))}
    try:
        bench.verify()
        integrity["frozen_inputs_regenerate"] = True
    except ValueError as error:
        integrity["frozen_inputs_regenerate"] = False
        integrity["frozen_inputs_error"] = str(error)
    evaluation = bench.compute()
    report = bench.report(evaluation)
    stored_evaluation = bench.output / "evaluation.json"
    stored_report = bench.output / "report.json"
    return {"simulated": bench.protocol["simulated"], "version": bench.protocol["version"],
            "integrity": integrity, "outcome": report["outcome"], "criteria": report["criteria"],
            "physical_calls": report["costs"]["physical_calls"],
            "evaluation_differences": differences(strip_timing(load(stored_evaluation)), strip_timing(evaluation))
            if stored_evaluation.exists() else None,
            "report_differences": differences(load(stored_report), report) if stored_report.exists() else None}


def intact(result):
    integrity = result["integrity"]
    return (integrity["seal_in_ledger"] and integrity["frozen_inputs_regenerate"]
            and not integrity["code_changed_since_prepare"]
            and result["evaluation_differences"] == {} and result["report_differences"] == {})


def programs_csv(evaluation):
    """Continuous raw results, one row per program, lot and graph: mean colors over the renumberings."""
    rows = io.StringIO()
    writer = csv.writer(rows, lineterminator="\n")
    writer.writerow(["program", "slot", "seed", "key", "lot", "graph", "family", "repeats", "colors_total",
                     "colors_mean", "dsatur_total", "dsatur_mean", "saved"])
    root = evaluation["root"]
    entries = [("dsatur_root", None, None, "sat, deg", root)]
    for item in evaluation["programs"]:
        if item["valid"]:
            entries.append((f"draw_{item['slot']:02d}", item["slot"], item["seed"], item["source"], item["scores"]))
    for name, slot, seed, key, scores in entries:
        for lot in LOTS:
            for index, (total, mean) in enumerate(zip(scores[lot]["totals"], scores[lot]["means"])):
                writer.writerow([name, "" if slot is None else slot, "" if seed is None else seed, key, lot,
                                 f"{lot}-{index:02d}", evaluation["families"][lot][index], evaluation["repeats"][lot],
                                 total, f"{mean:.6f}", root[lot]["totals"][index],
                                 f"{root[lot]['means'][index]:.6f}", root[lot]["totals"][index] - total])
    return rows.getvalue()
