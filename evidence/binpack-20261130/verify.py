"""Verify the archived bin-packing pilot using Python's standard library."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT / path).read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return sha(text.encode())


def verify_files():
    listed = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        checksum, path = line.split("  ", 1)
        assert path not in listed and sha((ROOT / path).read_bytes()) == checksum, path
        listed[path] = checksum
    actual = {str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file()}
    assert actual == set(listed) | {"SHA256SUMS"}, actual.symmetric_difference(set(listed) | {"SHA256SUMS"})
    for name, entry in read("provenance.json")["files"].items():
        assert entry["export_file_sha256"] == listed[name]
        if entry["handling"] == "byte-identical":
            assert entry["historical_file_sha256"] == listed[name]


def verify_seals(rows, seal, protocol, manifest):
    previous = ""
    for index, row in enumerate(rows):
        assert (row["index"], row["previous"]) == (index, previous)
        previous = digest({k: v for k, v in row.items() if k != "sha256"})
        assert previous == row["sha256"], index
    assert len(rows) == 163 and previous == read("provenance.json")["historical_ledger_head"]
    assert digest(manifest) == seal["manifest_sha256"]
    assert digest(protocol) == seal["protocol_sha256"] == manifest["protocol_sha256"]
    for split, expected in seal["archives_sha256"].items():
        assert digest(read(f"archives/{split}.json")["world"]) == expected
    for policy in seal["policies"].values():
        assert digest(policy["source"]) == policy["sha256"]
    stamp, = (e for e in rows if e["kind"] == "sealed")
    opening, = (e for e in rows if e.get("phase") == "online")
    receipt = read("protocol/local-prediction-receipt.json")
    copy = read("protocol/prediction-seal-before-search.json")
    assert sha((ROOT / "sealed.json").read_bytes()) == copy["file_sha256"] == receipt["sha256"]
    assert digest(seal) == receipt["seal"] == copy["seal"] == stamp["seal_sha256"] == opening["seal_sha256"]
    assert stamp["previous"] == seal["ledger_head"] and copy["fresh_search_count"] == 0
    assert stamp["utc"] <= copy["created_utc"] <= receipt["received_utc"] < opening["utc"]
    assert all(opening["index"] < e["index"] for e in rows if e["bucket"].startswith("arm:"))
    frozen, = (e for e in rows if e["kind"] == "champions")
    champions = read("champions.json")
    assert frozen["champions_sha256"] == digest(champions) and champions["seal_sha256"] == digest(seal)
    assert all(e["index"] > frozen["index"] and e["utc"] > champions["frozen_utc"]
               for e in rows if e.get("stream_set") in {"heldout", "transfer"})
    historical = read("provenance.json")["files"]
    for name, checksum in protocol["preregistration_sha256"].items():
        assert historical[f"protocol/{name}"]["historical_file_sha256"] == checksum
    print(f"163 ledger events, historical chain head {previous}; prediction and champion seals match.")


def verify_calls(rows, protocol, manifest, seal, report):
    starts = {e["call"]: e for e in rows if e["kind"] == "call_started"}
    finished = [e for e in rows if e["kind"] == "call"]
    receipts = {p.name: json.loads(p.read_bytes()) for p in (ROOT / "calls").glob("*.json")}
    completion_ids = set()
    per_bucket = {}
    candidates = {}
    for e in finished:
        start = starts.pop(e["call"])
        for field in ("role", "owner", "ordinal", "seed", "bucket", "request_sha256"):
            assert start[field] == e[field]
        name = e["agent_call"] + "-" + e["role"] + ".json"
        call = receipts.pop(name)
        request, response = call["request"], call["response"]
        assert call["id"] == e["agent_call"] and call["role"] == e["role"]
        assert call["http_status"] == 200 and call["status"] == e["status"] == "succeeded"
        assert response["usage"] == e["usage"] and response["finish_reason"] == "stop"
        assert request["model"] == response["model"] == protocol["model"]
        seed = int(digest(f"{protocol['master_seed']}|{e['owner']}|{e['ordinal']}")[:8], 16) % 2**31
        assert seed == request["seed"] == e["seed"]
        assert digest(request) == call["request_body_sha256"]
        if e["role"] != "probe":
            assert digest(json.loads(request["messages"][-1]["content"])) == e["request_sha256"]
            assert digest(request["messages"][0]["content"]) == manifest["prompts_sha256"][e["role"]]
        result = json.loads(response["content"])
        if e["role"] == "discovery":
            candidates[call["id"]] = result
        elif e["role"] == "development":
            revision = read("revision.json")
            assert revision["agent_call"] == e["agent_call"] and revision["source"] == result["source"]
            assert seal["policies"]["revised"]["source"] == result["source"]
        completion_ids.add(response["completion_id_sha256"])
        cost = per_bucket.setdefault(e["bucket"], Counter())
        cost.update(calls=1, input_tokens=e["usage"]["prompt_tokens"], output_tokens=e["usage"]["completion_tokens"])
    assert not starts and not receipts and len(finished) == len(completion_ids) == 36
    assert Counter(e["role"] for e in finished) == {"discovery": 34, "development": 1, "probe": 1}

    def total(*buckets):
        return sum((per_bucket[b] for b in buckets), Counter())

    def check(label, cost, expected):
        measured = tuple(cost[k] for k in ("calls", "input_tokens", "output_tokens"))
        assert measured == expected, (label, measured)
        print(f"{label:36} {measured[0]:2d} calls {measured[1]:6d} input {measured[2]:5d} output")
    dev = "shared:archive-development"
    online = "arm:independent"
    extension = online + "_extension"
    selector = total(dev, "shared:archive-ranking", "development:revision", online)
    print("Physical completions and input/output token counts")
    check("Selector from scratch", selector, (13, 9254, 1916))
    check("Tuned control from scratch", total(dev, "arm:fixed_stop"), (5, 3502, 705))
    check("Independent deployment only", total(online), (4, 2292, 802))
    check("Tuned control deployment only", total("arm:fixed_stop"), (1, 573, 233))
    check("Best Fit root", Counter(), (0, 0, 0))
    check("Nine additional independent draws", total(extension), (9, 5157, 1961))
    check("Equal-budget independent trajectory", total(online, extension), (13, 7449, 2763))
    bug = selector + total(extension)
    check("Historical prefix-matched field", bug, (22, 14411, 3877))
    assert all(report["costs"]["selector_from_scratch"]["independent"][k] == v for k, v in bug.items())
    assert [b for b in sorted(per_bucket) if b.startswith(online)] == [online, extension]
    assert sorted(e["ordinal"] for e in finished if e["bucket"] == extension) == list(range(5, 14))
    physical = total(*per_bucket)
    check("Harness including its probe", physical, (36, 25164, 5678))
    probe = read("service/probe.json")
    response = probe["response"]
    assert probe["status"] == 200 and probe["valid"] and json.loads(response["content"]) == {"ready": True}
    assert response["model"] == protocol["model"] and response["finish_reason"] == "stop"
    completion_ids.add(response["completion_id_sha256"])
    physical.update(calls=1, input_tokens=response["usage"]["prompt_tokens"], output_tokens=response["usage"]["completion_tokens"])
    check("All physical calls incl. service probe", physical, (37, 25186, 5684))
    access = read("service/accounting.json")
    assert len(completion_ids) == access["unique_completion_ids"] == access["http_200_in_vllm_access_log"] == 37
    assert access["usage_all"]["total_tokens"] == physical["input_tokens"] + physical["output_tokens"]
    return candidates


def verify_timing(rows):
    time = datetime.fromisoformat
    timing = read("service/timing.json")
    window = (time(timing["operator_released"]) - time(timing["window_started"])).total_seconds()
    acquisition = timing["acquisition_utc"]
    downloads = sum((time(acquisition[f"end_{name}"]) - time(acquisition[f"begin_{name}"])).total_seconds()
                    for name in ("pull", "weights"))
    reserved = (time(timing["gpu_released"]) - time(timing["gpu_reserved"])).total_seconds()
    starts = {e["call"]: time(e["utc"]) for e in rows if e["kind"] == "call_started"}
    intervals = sorted((starts[e["call"]], time(e["utc"])) for e in rows if e["kind"] == "call")
    first, end = intervals[0]
    covered = (end - first).total_seconds()
    for start, stop in intervals[1:]:
        covered += max(0, (stop - max(start, end)).total_seconds())
        end = max(end, stop)
    assert (window, downloads, reserved, round(covered)) == (8704, 7025, 1148, 671)
    print(f"Operator timestamps: window {window:.0f}s, acquisition {downloads:.0f}s, GPU reservation {reserved:.0f}s.")
    print(f"Union of the 36 harness call intervals: {covered:.3f}s. The external probe preceded them.")


def best_fit(stream):
    free = []
    for item in stream["items"]:
        choices = [i for i, space in enumerate(free) if space >= item]
        if choices:
            free[min(choices, key=free.__getitem__)] -= item
        else:
            free.append(stream["capacity"] - item)
    return len(free)


def verify_scores(protocol, manifest, seal, report, candidates):
    baselines = {}
    for split, expected in manifest["streams_sha256"].items():
        streams = read(f"instances/{split}.json")
        assert digest(streams) == expected and len(streams) == protocol["streams"][split]["count"]
        baselines[split] = [best_fit(s) for s in streams]
    assert sum(map(len, baselines.values())) == 54
    assert protocol["target"] == seal["target"] == report["target"] == 101 and protocol["simulated"] is False

    def verify_score(result, split):
        m = result["metrics"]
        assert result["valid"] and m["stream_set"] == split and m["best_fit_bins"] == baselines[split]
        assert m["streams_sha256"] == manifest["streams_sha256"][split]
        bins = list(zip(m["best_fit_bins"], m["bins"], strict=True))
        q = sum(100 * baseline / used for baseline, used in bins) / len(bins)
        assert abs(q - result["score"]) < 1e-9
        return q

    names = set()
    seen = set()
    for group in ("archives", "searches"):
        for path in sorted((ROOT / group).glob("*.json")):
            tree = read(path)
            scores = []
            for node in tree["world"]["nodes"]:
                score = verify_score(node["result"], tree["stream_set"])
                source = node["workspace"]["candidate.cuh"]
                assert node["result"]["metrics"]["source_sha256"] == digest(source)
                if node["parent"] is None:
                    assert score == 100 and digest(source) == manifest["root_sha256"] and node["generation"] == {}
                else:
                    key = node["generation"]["agent_call"]
                    assert candidates[key] == {"source": source, "proposal": node["workspace"]["proposal.md"]}
                    seen.add(key)
                scores.append(score)
            if group == "searches":
                result = report["results"][tree["name"]]
                assert max(scores) == result["quality"] == 100 and max(scores) < protocol["target"]
                assert result["cost_to_target"] is None and not result["reached"]
                names.add(tree["name"])
    assert seen == set(candidates) and len(seen) == 34
    champions = read("champions.json")["champions"]
    assert names == set(champions) and len(names) == 6
    assert all(c["node"] == "root" and c["source_sha256"] == manifest["root_sha256"] for c in champions.values())
    transfers = read("transfer.json")
    assert set(transfers) == {manifest["root_sha256"]}
    for split, result in transfers[manifest["root_sha256"]].items():
        assert verify_score(result, split) == 100 and result["metrics"]["bins"] == baselines[split]
    assert set(transfers[manifest["root_sha256"]]) == {"heldout", "transfer"}
    original = read("searches/independent.json")
    extended = read("searches/independent_extension.json")
    assert extended["seeded_discoveries"] == 4 and extended["steps"][:4] == original["steps"]
    assert extended["world"]["nodes"][:5] == original["world"]["nodes"]
    assert len(extended["steps"]) == 13
    print("Q = 100 for the free root, all four panel arms, tuned control and independent extension.")
    print("Q >= 101 unreached. All six frozen champions are the root; held-out and transfer Q = 100.")


def verify_coverage(seal):
    expected = {"independent": 2, "best_leaf": 4, "fixed_september": 4, "revised": 2}
    assert set(seal["panel"]) == set(expected)
    crosscheck = read("october/crosscheck.json")
    for name in seal["panel"]:
        pred = seal["predictions"][name]
        sep = pred["september_detail"]
        requests = sep["requests"]
        covered = sum(r["covered"] for r in requests)
        assert covered == expected[name] == pred["coverage"]["covered_by_same_lineage"]
        assert len(requests) == pred["coverage"]["requests"] == 4
        k = len(sep["batches"])
        observed = sep["best_quality"] - 0.01 * covered + 0.01 * covered / k
        assert abs(observed - pred["september"]) < 1e-9
        charged = sep["best_quality"] - 0.01 * len(requests) + 0.01 * len(requests) / k
        october = pred["october_detail"]
        assert not pred["october_is_sentinel"] and len(october["grid"]) == 5
        assert crosscheck["policies"][name]["per_beta_agreement"] == [True] * 5
        assert crosscheck["policies"][name]["upstream_reward"] == pred["october"]
        print(f"{name:18} September support {covered}/{len(requests)}, sealed {observed:.6f}, "
              f"charging every request {charged:.6f}; October {pred['october']:.6f}")
    assert seal["rankings"]["september"]["first"] == ["independent", "revised"]
    assert seal["rankings"]["october"]["first"] == ["independent"]
    assert all(seal["rankings"][mode]["convention_pick"] == "independent" for mode in ("september", "october"))
    grid = seal["stop_tuning"]["grid"]
    assert len(grid) == 16 and all(entry["quality"] == [100.0] for entry in grid)
    chosen = seal["stop_tuning"]["chosen"]
    assert (chosen["max_discoveries"], chosen["patience"]) == (1, 1)
    print("All 16 development stopping configurations tied at Q = 100. The selected caps were (1, 1).")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-programs", action="store_true", help="also execute archived code in the documented container")
    args = parser.parse_args()
    verify_files()
    rows = [json.loads(s) for s in (ROOT / "ledger.jsonl").read_text().splitlines()]
    seal, protocol, manifest, report = (read(s + ".json") for s in ("sealed", "protocol", "manifest", "report"))
    verify_seals(rows, seal, protocol, manifest)
    candidates = verify_calls(rows, protocol, manifest, seal, report)
    verify_timing(rows)
    verify_scores(protocol, manifest, seal, report, candidates)
    verify_coverage(seal)
    if args.replay_programs:
        from replay_programs import replay
        replay()
