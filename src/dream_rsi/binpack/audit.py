"""Post-hoc audit of every recorded program on every stream set of a finished block.

It reads the block and never writes into it. Held-out streams are used only after
champions were frozen; rerunning them here cannot change the recorded selection.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from ..core import World
from ..policy import Policy, PolicyError
from .block import Block, load
from .mock import GAP
from .replay import Rules
from .task import CandidateError, _ProgramSession, count_bins, digest, pack, static_errors


HAND_WRITTEN = {f"gap-{low}-{high}": GAP.format(low=low, high=high)
                for low, high in ((4, 25), (6, 30), (10, 30), (2, 20), (10, 40))}


def programs(block: Block):
    """Each generated node once; the extension re-lists the independent arm's first discoveries."""
    records = []
    for folder in ("archives", "searches"):
        for path in sorted((block.output / folder).glob("*.json")):
            state = load(path)
            seeded = state.get("seeded_discoveries", 0)
            for node in World.restore(state["world"]).nodes[1 + seeded:]:
                result = node.record()["result"]
                records.append({"origin": f"{folder}/{path.stem}", "node": node.id, "stream_set": state["stream_set"],
                                "source": node.source, "source_sha256": digest(node.source),
                                "recorded_score": result["score"], "recorded_bins": result["metrics"].get("bins")})
    return records


def packings(runtime, source, streams, timeout):
    """Verified packings, or None when the program is invalid."""
    if static_errors(source):
        return None
    try:
        return _packings(runtime, source, streams, timeout)
    except (PolicyError, CandidateError):
        return None


def _packings(runtime, source, streams, timeout):
    with _ProgramSession(runtime, Policy("candidate", source), timeout=30) as session:
        session.timeout = timeout
        output = []
        for index, stream in enumerate(streams):
            if index:
                session.reset()
            packing = pack(stream, session.ask)
            count_bins(stream, packing)
            output.append(packing)
    return output


def compare(reference, candidate):
    pairs = [(len(left), len(right)) for left, right in zip(reference, candidate)]
    return {"bins": [right for _, right in pairs], "total_bins": sum(right for _, right in pairs),
            "q": sum(100.0 * left / right for left, right in pairs) / len(pairs),
            "streams_with_identical_packing": sum(left == right for left, right in zip(reference, candidate)),
            "better_on_streams": [index for index, (left, right) in enumerate(pairs) if right < left],
            "streams_better": sum(right < left for left, right in pairs),
            "streams_equal": sum(right == left for left, right in pairs),
            "streams_worse": sum(right > left for left, right in pairs)}


def charged_september(block: Block):
    """Post-seal sensitivity: the sealed September formula with every request charged, recorded or not."""
    sealed, p = load(block.output / "sealed.json"), block.protocol
    rules = Rules(beta1=p["september"]["beta1"], beta2=p["september"]["beta2"])
    rows = {}
    for name, prediction in sealed["predictions"].items():
        detail = prediction["september_detail"]
        requested, k = len(detail["requests"]), detail["k"]
        rows[name] = {"sealed": detail["score"], "revealed": detail["N"], "requested": requested, "batches": k,
                      "every_request_charged": detail["best_quality"] - rules.beta1 * requested
                      + rules.beta2 * requested / max(1, k)}
    return rows


def audit(block: Block, runtime, workers=4, progress=lambda message: None):
    if not block.closed() or not any(event["kind"] == "champions" for event in block.ledger.events):
        raise ValueError("the audit uses unseen streams; close generation and freeze champions with measure first")
    records = programs(block)
    streams = {name: block.streams(name) for name in block.protocol["streams"]}
    timeout = block.protocol["sandbox"]["response_timeout"]
    sources = {record["source_sha256"]: record["source"] for record in records}
    root = World.restore(load(block.output / "roots" / "search.json")).root.source

    def run(item):
        key, source = item
        result = {name: packings(runtime, source, values, timeout) for name, values in streams.items()}
        progress(key)
        return key, result

    with ThreadPoolExecutor(max_workers=workers) as executor:
        outputs = dict(executor.map(run, {digest(root): root, **sources,
                                          **{digest(source): source for source in HAND_WRITTEN.values()}}.items()))
    reference = outputs[digest(root)]
    total = sum(len(values) for values in streams.values())
    rows = []
    for record in records:
        public = {key: value for key, value in record.items() if key not in ("source", "recorded_bins")}
        output = outputs[record["source_sha256"]]
        if any(value is None for value in output.values()):
            rows.append(public | {"valid": False, "reproduces_recorded_bins": record["recorded_bins"] is None,
                                  "identical_packing_on_every_stream": False, "same_bin_counts_on_every_stream": False,
                                  "better_mean_q_on_sets": [], "streams_better": 0, "streams_worse": total})
            continue
        sets = {name: compare(reference[name], output[name]) for name in streams}
        own = sets[record["stream_set"]]
        identical = sum(item["streams_with_identical_packing"] for item in sets.values())
        equal = sum(item["streams_equal"] for item in sets.values())
        rows.append(public | {"valid": True, "reproduces_recorded_bins": own["bins"] == record["recorded_bins"],
                              "identical_packing_on_every_stream": identical == total,
                              "same_bin_counts_on_every_stream": equal == total,
                              "better_mean_q_on_sets": sorted(
                                  name for name, item in sets.items() if item["q"] > 100 + 1e-9),
                              "streams_better": sum(item["streams_better"] for item in sets.values()),
                              "streams_worse": sum(item["streams_worse"] for item in sets.values()), "sets": sets})
    return {"schema": 1, "timing": "computed after the seal and after the block was closed; exploratory",
            "simulated": block.protocol["simulated"], "ledger_head": block.ledger.head,
            "sandbox_image": runtime.image, "streams": {name: len(values) for name, values in streams.items()},
            "best_fit_bins": {name: sum(map(len, reference[name])) for name in streams},
            "capacity_lower_bound": {name: sum(s.lower_bound for s in values) for name, values in streams.items()},
            "summary": {"programs": len(rows), "distinct_sources": len(sources), "streams": total,
                        "reproduce_recorded_bins": sum(row["reproduces_recorded_bins"] for row in rows),
                        "identical_packing_on_every_stream": sum(row["identical_packing_on_every_stream"] for row in rows),
                        "same_bin_counts_on_every_stream": sum(row["same_bin_counts_on_every_stream"] for row in rows),
                        "worse_on_their_recorded_set": sum(row["recorded_score"] < 100 - 1e-9 for row in rows),
                        "better_mean_q_on_any_set": sum(bool(row["better_mean_q_on_sets"]) for row in rows),
                        "better_on_any_stream": sum(row["streams_better"] > 0 for row in rows),
                        "program_stream_wins": sum(row["streams_better"] for row in rows),
                        "distinct_streams_won": len({(name, index) for row in rows
                                                     for name, item in row.get("sets", {}).items()
                                                     for index in item["better_on_streams"]})},
            "september_with_every_request_charged": charged_september(block),
            "hand_written_rules": {
                "origin": "scripted test server of this bench (mock.py); never shown to the model, not part of the "
                          "block; how their constants were chosen was not recorded",
                "rules": {name: {split: compare(reference[split], outputs[digest(source)][split]) for split in streams}
                          for name, source in HAND_WRITTEN.items()}},
            "programs": rows}
