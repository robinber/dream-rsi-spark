"""Replay the 34 archived proposals. Run only in the read-only, offline container in README.md."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def pack(stream, priority):
    free = []
    decisions = []
    for item in stream["items"]:
        eligible = [i for i, space in enumerate(free) if space >= item]
        visible = [free[i] for i in eligible] + [stream["capacity"]]
        scores = priority(item, visible)
        assert len(scores) == len(visible) and all(map(math.isfinite, scores))
        choice = scores.index(max(scores))
        if choice == len(eligible):
            bin_id = len(free)
            free.append(stream["capacity"])
        else:
            bin_id = eligible[choice]
        free[bin_id] -= item
        decisions.append(bin_id)
    return len(free), decisions


def replay():
    pools = {p.stem: read(p) for p in sorted((ROOT / "instances").glob("*.json"))}
    reference = {}
    for split, streams in pools.items():
        for stream in streams:
            reference[stream["id"]] = pack(stream, lambda item, spaces: [-s for s in spaces])

    records = defaultdict(list)
    nodes_checked = 0
    for group in ("archives", "searches"):
        for path in sorted((ROOT / group).glob("*.json")):
            tree = read(path)
            for node in tree["world"]["nodes"]:
                metrics = node["result"]["metrics"]
                assert node["result"]["valid"]
                if node["parent"] is None:
                    expected = [reference[s["id"]][0] for s in pools[tree["stream_set"]]]
                    assert metrics["bins"] == metrics["best_fit_bins"] == expected
                else:
                    records[node["generation"]["agent_call"]].append(metrics)
                nodes_checked += 1
    totals = Counter()
    better_on_stream = Counter()
    winning_programs = set()
    example = None
    for path in sorted((ROOT / "calls").glob("*-discovery.json")):
        call = read(path)
        source = json.loads(call["response"]["content"])["source"]
        code = compile(source, "<archived bin priority>", "exec")
        all_counts_match = True
        all_decisions_match = True
        any_split_wins = False
        replay_counts = {}
        for split, streams in pools.items():
            ratios = []
            counts = []
            for stream in streams:
                # The historical evaluator starts fresh on every stream.
                namespace = {}
                exec(code, namespace)
                count, decisions = pack(stream, namespace["priority"])
                base_count, base_decisions = reference[stream["id"]]
                counts.append(count)
                ratios.append(100 * base_count / count)
                all_counts_match &= count == base_count
                all_decisions_match &= decisions == base_decisions
                if count < base_count:
                    better_on_stream[stream["id"]] += 1
                    winning_programs.add(path.name)
                    if example is None:
                        example = (path.name, stream["id"], count, base_count)
            replay_counts[split] = counts
            any_split_wins |= sum(ratios) / len(ratios) > 100 + 1e-9
        measurements = records.pop(call["id"])
        for metrics in measurements:
            assert replay_counts[metrics["stream_set"]] == metrics["bins"]
        totals["lower_origin_Q"] += any(
            sum(100 * b / a for a, b in zip(m["bins"], m["best_fit_bins"], strict=True)) / len(m["bins"]) < 100 - 1e-9
            for m in measurements
        )
        totals["programs"] += 1
        totals["identical_decisions"] += all_decisions_match
        totals["identical_counts"] += all_counts_match
        totals["better_split_means"] += any_split_wins

    assert not records and nodes_checked == 46
    assert totals == dict(programs=34, identical_decisions=21, identical_counts=23, better_split_means=0, lower_origin_Q=11)
    print(f"{nodes_checked} recorded node rows reproduced (includes roots and the reused prefix).")
    print(f"{totals['programs']} discoveries across {len(reference)} streams in {len(pools)} splits.")
    print(f"{totals['identical_decisions']} identical item placements; {totals['identical_counts']} identical bin counts on every stream.")
    print(f"{totals['better_split_means']} programs beat Best Fit on any split mean.")
    print(f"{totals['lower_origin_Q']} programs score below Best Fit on their original split.")
    print(f"{sum(better_on_stream.values())} program/stream comparisons use fewer bins than Best Fit "
          f"on {len(better_on_stream)} distinct streams, involving {len(winning_programs)} programs.")
    if example:
        call, stream, used, base = example
        print(f"Example: calls/{call}, {stream}, {used} bins vs {base} for Best Fit.")
