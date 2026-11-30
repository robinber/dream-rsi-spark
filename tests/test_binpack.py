"""Simulated and CPU-only checks of the bin-packing block; no model is involved."""
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from dream_rsi.binpack import block as block_module
from dream_rsi.binpack.agent import BinPackAgent, lineage_request
from dream_rsi.binpack.block import CONTROL, EXTENSION, Block, Halt, Ledger, load
from dream_rsi.binpack.mock import GAP, server
from dream_rsi.binpack.panel import (HISTORICAL_NAME, HISTORICAL_SHA256, distinctness, duplicates_of, first_crossing,
                                     fixed_policies, fixed_stop, historical_policy, tune_stop)
from dream_rsi.binpack.preflight import run as preflight
from dream_rsi.binpack.replay import (OFFICIAL_EVAL_SHA256, Rules, archive_diagnostics, coverage, october,
                                      pareto_summary, rollout, september, synthetic_worlds)
from dream_rsi.binpack.report import build, kendall, outcome
from dream_rsi.binpack.task import (BEST_FIT, CandidateError, Evaluator, FixtureRuntime, SandboxRuntime, Stream, WORKER,
                                    best_fit_bins, count_bins, digest, make_streams, pack, static_errors)
from dream_rsi.core import INITIAL_POLICY, Node, World, replay
from dream_rsi.policy import Policy, PolicyError
from dream_rsi.remote import RemoteRuntimeError
from dream_rsi.run import save

ROOT = Path(__file__).resolve().parents[1]
UNIFORM = {"family": "uniform", "capacity": 150, "low": 20, "high": 100, "items": 120, "count": 2}
RUNTIME = FixtureRuntime()


def node(identifier, parent, ordinal, score):
    return Node.create(identifier, parent, ordinal, "", "", {"valid": score > 0, "score": score, "metrics": {}, "diagnostics": ""})


def world(scores, lengths, name="w"):
    """Breadth-first archive: every branch's attempt 0, then attempt 1, and so on."""
    nodes, last, values = [node("root", None, 0, 100.0)], {}, iter(scores)
    for attempt in range(max(lengths)):
        for branch, length in enumerate(lengths):
            if attempt < length:
                identifier = f"n{len(nodes)}"
                nodes.append(node(identifier, last.get(branch, "root"), len(nodes), next(values)))
                last[branch] = identifier
    return World(name, tuple(nodes))


class TaskTests(unittest.TestCase):
    def setUp(self):
        self.streams = make_streams("t", UNIFORM, "seed")
        self.evaluator = Evaluator(RUNTIME, response_timeout=1.0, total_timeout=20.0)

    def test_protocol_example(self):
        stream = Stream("x", 10, (4, 4, 6, 6))
        self.assertEqual(best_fit_bins(stream), 3)
        source = ("def priority(item, bins):\n    out = []\n    for b in bins:\n        d = b - item\n"
                  "        out.append(0.0 if 0 < d < 4 else 1.0 + 1.0 / (1 + d))\n    return out\n")
        result = self.evaluator.evaluate(source, (stream,), "x")
        self.assertEqual(result["metrics"]["bins"], [2])
        self.assertEqual(result["score"], 150.0)

    def test_streams_are_deterministic_and_families_differ(self):
        self.assertEqual(self.streams, make_streams("t", UNIFORM, "seed"))
        self.assertNotEqual(self.streams, make_streams("t", UNIFORM, "other"))
        self.assertNotEqual(self.streams[0].items, make_streams("u", UNIFORM, "seed")[0].items)
        weibull = make_streams("t", {"family": "weibull", "capacity": 100, "shape": 3.0, "scale": 45.0,
                                     "items": 500, "count": 1}, "seed")[0]
        self.assertTrue(all(1 <= item <= 100 for item in weibull.items))
        self.assertTrue(38 < sum(weibull.items) / 500 < 43)

    def test_best_fit_is_100_and_invalid_is_zero(self):
        self.assertEqual(self.evaluator.evaluate(BEST_FIT, self.streams, "t")["score"], 100.0)
        for source in ("def priority(item, bins):\n    return [0.0]\n",
                       "def priority(item, bins):\n    return [float('nan') for b in bins]\n",
                       "def priority(item, bins):\n    while True:\n        pass\n",
                       "def priority(item, bins):\n    raise ValueError('no')\n"):
            result = self.evaluator.evaluate(source, self.streams, "t")
            self.assertEqual((result["valid"], result["score"]), (False, 0.0))

    def test_matches_the_notebook_packing_for_pointwise_heuristics(self):
        def notebook(stream, score):
            bins = [stream.capacity] * len(stream.items)
            for item in stream.items:
                valid = [i for i, free in enumerate(bins) if free - item >= 0]
                values = [score(item, bins[i]) for i in valid]
                bins[valid[values.index(max(values))]] -= item
            return sum(free != stream.capacity for free in bins)

        def gap(item, free):
            left = free - item
            return -left if left <= 4 or left >= 25 else -1000 - left

        result = self.evaluator.evaluate(GAP.format(low=4, high=25), self.streams, "t")
        self.assertEqual(result["metrics"]["bins"], [notebook(stream, gap) for stream in self.streams])
        self.assertEqual([best_fit_bins(s) for s in self.streams],
                         [notebook(s, lambda item, free: -(free - item)) for s in self.streams])

    def test_program_sees_one_item_and_one_unopened_bin(self):
        seen = []
        pack(self.streams[0], lambda item, bins: seen.append((item, list(bins))) or [0.0] * len(bins))
        self.assertEqual([item for item, _ in seen], list(self.streams[0].items))
        self.assertEqual(seen[0][1], [150])
        for index, (_, bins) in enumerate(seen):
            self.assertEqual(bins[-1], 150)
            self.assertEqual(sum(free == 150 for free in bins), 1)
            self.assertLessEqual(len(bins), index + 1)

    def test_ties_take_the_first_admissible_bin(self):
        self.assertEqual(pack(Stream("x", 10, (5, 6, 4, 4)), lambda item, bins: [0.0] * len(bins)), [[5, 4], [6, 4]])

    def test_bin_count_is_verified_independently(self):
        stream = Stream("x", 10, (5, 6, 4))
        self.assertEqual(count_bins(stream, [[6, 4], [5]]), 2)
        for broken in ([[5, 6, 4]], [[5], [6]], [[5], [6], [4], []], [[6, 4], [5], [5]]):
            with self.assertRaises(CandidateError):
                count_bins(stream, broken)

    def test_static_contract(self):
        self.assertIsNone(static_errors("import math\nK = 2\ndef priority(item, bins):\n    return [math.sqrt(b) for b in bins]\n"))
        for source in ("import os\ndef priority(item, bins):\n    return []\n", "def other(a, b):\n    return []\n",
                       "def priority(item):\n    return []\n", "def priority(item, bins):\n    return open('x')\n",
                       "def priority(item, bins):\n    return bins.__class__\n", "x = (\n",
                       "class A:\n    pass\ndef priority(item, bins):\n    return []\n", "# " + "x" * 9000):
            self.assertIsNotNone(static_errors(source))

    def test_module_state_resets_between_streams(self):
        source = "seen = []\ndef priority(item, bins):\n    seen.append(item)\n    if len(seen) > 120:\n        raise ValueError('leak')\n    return [-b for b in bins]\n"
        self.assertTrue(self.evaluator.evaluate(source, self.streams, "t")["valid"])

    def test_sandbox_command_is_isolated_and_runs_only_the_worker(self):
        command = SandboxRuntime("sha256:" + "0" * 64)._container("name", "policy")
        text = " ".join(command[:-1])
        for flag in ("--network none", "--read-only", "--cap-drop ALL", "no-new-privileges", "--user 10001:10001",
                     "--pids-limit 32", "--memory 1g", "--runtime runc", "--init", "--ipc none", "NVIDIA_VISIBLE_DEVICES=void"):
            self.assertIn(flag, text)
        for flag in ("--gpus", "--mount", "-v ", "docker.sock", "/opt/dream-rsi"):
            self.assertNotIn(flag, text)
        self.assertEqual(command[-1], WORKER)

    def test_container_launch_failure_is_not_a_candidate_failure(self):
        class Dead(SandboxRuntime):
            def _ssh(self, argv):
                return ["sh", "-c", "exit 125"]

        with self.assertRaises(RemoteRuntimeError):
            Evaluator(Dead("sha256:" + "0" * 64)).evaluate(BEST_FIT, self.streams, "t")

    def test_trusted_preflight_subset(self):
        protocol = json.loads(json.dumps(block_module.DEFAULTS))
        protocol["streams"]["search"] = UNIFORM
        result = preflight(RUNTIME, protocol)
        self.assertEqual({k: v for k, v in result["checks"].items() if not v["passed"]}, {})


class ReplayTests(unittest.TestCase):
    rules = Rules()

    def test_official_file_is_the_pinned_one_and_sentinel_is_separated(self):
        raw = (ROOT / "src/dream_rsi/binpack/official/eval.py").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), OFFICIAL_EVAL_SHA256)
        self.assertEqual(pareto_summary([])["reward"], -0.05)
        failed = world([0.0] * 4, [2, 2])
        score = october([failed], fixed_policies()["independent"], RUNTIME, self.rules)
        self.assertIsNone(score["reward"])
        self.assertTrue(score["is_sentinel"])
        self.assertEqual(score["official_returned_reward"], -0.05)
        self.assertEqual(score["unscored_worlds"], ["w"])

    def test_september_matches_the_historical_engine_over_the_same_rounds(self):
        rng = random.Random(4)
        policies = [Policy("initial", INITIAL_POLICY), historical_policy(),
                    Policy("stop", "def select(o):\n    return [] if o['round'] else [o['root']]\n")]
        for case in range(12):
            tree = world([rng.choice([0.0, rng.uniform(98, 103)]) for _ in range(5)], [2, 2, 1])
            rules = replace(self.rules, max_discoveries=rng.choice([4, 7, 40]))
            policy = policies[case % len(policies)]
            mine = september(tree, policy, RUNTIME, rules)
            core = replace(rules.core, replay_rounds=mine["k"])
            theirs = replay(tree, policy, (), core, RUNTIME)
            self.assertEqual((mine["score"], mine["N"], mine["k"]), (theirs["score"], theirs["N"], theirs["k"]))

    def test_september_objective_by_hand(self):
        tree = world([100.5, 101.5, 102.0, 99.0], [2, 2])
        result = september(tree, fixed_policies()["fixed_september"], RUNTIME, self.rules)
        self.assertEqual(result["batches"], [["root"], ["root", "n1"], ["n2"]])
        self.assertAlmostEqual(result["score"], 102.0 - 0.04 + 0.01 * 4 / 3)

    def test_october_masks_unrecorded_continuations_and_september_does_not(self):
        tree = world([101.0, 100.0, 102.0, 99.0], [2, 2])
        independent = fixed_policies()["independent"]
        masked = rollout(tree, independent, RUNTIME, self.rules, masked=True, beta=0.5)
        self.assertEqual(masked["batches"], [["root"], ["root"]])
        self.assertEqual(masked["stop"], "policy_stop")
        free = rollout(tree, independent, RUNTIME, self.rules, masked=False, beta=0.5)
        self.assertEqual([r["covered"] for r in free["requests"]], [True, True, False, False])
        self.assertEqual(coverage(free)["fraction"], 0.5)
        score = october([tree], independent, RUNTIME, self.rules)
        self.assertAlmostEqual(score["reward"], (101 / 102) * 0.5 - 0.05)

    def test_request_after_the_end_of_the_archive_is_logged_but_not_scored(self):
        tree = world([101.0, 100.0], [1, 1])
        result = september(tree, fixed_policies()["independent"], RUNTIME, self.rules)
        self.assertEqual((result["N"], result["k"], result["stop"]), (2, 2, "archive_fully_revealed"))
        self.assertEqual(coverage(result)["requests_after_end_of_archive"], 1)

    def test_revealed_ids_do_not_disclose_archive_order(self):
        tree = world([101.0, 100.0, 102.0, 99.0], [2, 2])
        deep = Policy("deep", "def select(o):\n    if len(o['nodes']) == 1:\n        return [o['root']]\n    return [o['nodes'][-1]['id']]\n")
        result = rollout(tree, deep, RUNTIME, self.rules, masked=False, beta=0.5)
        self.assertEqual(result["batches"][:2], [["root"], ["n1"]])
        self.assertEqual(result["revealed"], ["n1", "n3"])
        self.assertEqual([r["parent_archive_id"] for r in result["requests"]][:3], ["root", "n1", "n3"])

    def test_policy_failure_is_undefined_not_a_low_score(self):
        broken = Policy("broken", "def select(o):\n    raise ValueError('x')\n")
        score = october([world([101.0, 102.0], [1, 1])], broken, RUNTIME, self.rules)
        self.assertIsNone(score["reward"])
        self.assertIn("beta", score["undefined_reason"])
        with self.assertRaises(PolicyError):
            september(world([101.0, 102.0], [1, 1]), broken, RUNTIME, self.rules)

    def test_archive_diagnostics(self):
        self.assertFalse(archive_diagnostics(world([0.0] * 4, [2, 2]))["october_scorable"])
        self.assertFalse(archive_diagnostics(world([101.0], [1]))["october_scorable"])
        good = archive_diagnostics(world([101.0, 0.0, 102.0, 99.0], [2, 2]))
        self.assertTrue(good["october_scorable"])
        self.assertTrue(any("0.95" in note for note in good["notes"]))


class PanelTests(unittest.TestCase):
    rules = Rules()

    def test_historical_policy_is_the_archived_source(self):
        self.assertEqual(historical_policy().sha256, HISTORICAL_SHA256)
        archived = ROOT / "evidence/spark-standalone-20260917/selected_policy.py"
        if archived.exists():
            self.assertEqual(hashlib.sha256(archived.read_bytes()).hexdigest(), HISTORICAL_SHA256)
        self.assertEqual(fixed_policies()["fixed_september"].source, INITIAL_POLICY)

    def test_synthetic_trees_match_the_preregistered_amendment(self):
        for tree, formula in zip(synthetic_worlds(self.rules), (
                lambda b, a: 100.2 + 0.3 * a + 0.1 * b, lambda b, a: 100.9 - 0.4 * a - 0.1 * b,
                lambda b, a: 0.0 if (b + a) % 2 == 0 else 100.4 + 0.1 * a, lambda b, a: 99.0 + 0.8 * b + 0.2 * a)):
            from dream_rsi.binpack.replay import branches
            chains = branches(tree)
            self.assertEqual([len(chain) for chain in chains], [4, 3, 2, 1])
            self.assertEqual(tree.root.score, 100.0)
            for b, chain in enumerate(chains):
                for a, item in enumerate(chain):
                    self.assertEqual(item.score, formula(b, a))
                    self.assertEqual(item.record()["result"]["valid"], item.score > 0)

    def test_panel_and_fallback_are_pairwise_distinct(self):
        result = distinctness({**fixed_policies(), HISTORICAL_NAME: historical_policy()}, RUNTIME, self.rules)
        self.assertTrue(result["all_distinct_on_synthetic"])
        self.assertEqual(result["synthetic_batches"][HISTORICAL_NAME], [[["root"]]] * 4)
        same = distinctness({"a": Policy("a", INITIAL_POLICY), "b": Policy("b", INITIAL_POLICY + "\n")}, RUNTIME, self.rules)
        self.assertEqual(duplicates_of("a", same), ["b"])

    def test_first_crossing_pays_the_whole_started_batch(self):
        steps = [{"paid": 1, "scores": [100.0]}, {"paid": 2, "scores": [101.0, 99.0]}]
        self.assertEqual(first_crossing(steps, 101.0, 4), 3)
        self.assertIsNone(first_crossing(steps, 101.0, 2))
        self.assertIsNone(first_crossing(steps, 101.5, 4))

    def test_stop_tuning_prefers_reaching_then_fewer_calls(self):
        grid = {"max_discoveries": [1, 2, 3, 4], "patience": [1, 2, 3, 4]}
        policy, record = tune_stop((world([101.2, 100.0, 102.0, 99.0], [2, 2]),), RUNTIME, self.rules, 101.0, grid)
        self.assertEqual(record["chosen"]["paid_to_target"], [1])
        self.assertEqual(policy.sha256, fixed_stop(record["chosen"]["max_discoveries"], record["chosen"]["patience"]).sha256)
        _, missed = tune_stop((world([0.0, 0.0, 100.5, 99.0], [2, 2]),), RUNTIME, self.rules, 101.0, grid)
        self.assertEqual((missed["chosen"]["reached"], missed["chosen"]["quality"]), (0, [100.5]))
        self.assertEqual((missed["chosen"]["max_discoveries"], missed["chosen"]["patience"]), (3, 2))
        self.assertEqual(len(missed["grid"]), 16)


class BlockTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.output = Path(self.directory.name) / "run"
        self.addCleanup(self.directory.cleanup)
        self.config = {"simulated": True, "streams": {name: UNIFORM for name in
                                                      ("development", "ranking", "search", "heldout", "transfer")}}

    @contextmanager
    def opened(self, config=None, now=None, prepare=True, **scripted):
        if prepare:
            Block.prepare(self.output, {**self.config, **(config or {})}, sandbox_image=RUNTIME.image)
        with server(**scripted) as (url, instance):
            block = Block(self.output, RUNTIME, BinPackAgent(load(self.output / "protocol.json"),
                                                             self.output / "agent_calls", url),
                          **({"now": now} if now else {}))
            yield block, instance

    def test_complete_block_is_sealed_before_any_fresh_search(self):
        with self.opened() as (block, instance):
            with self.assertRaisesRegex(ValueError, "occupancy clock"):
                block.collect()
            block.start_clock()
            self.assertEqual(block.collect()["status"], "accepted")
            with self.assertRaises(FileNotFoundError):
                block.online("0" * 64)
            seal, sealed = block.freeze()
            before = len(instance.requests)
            with self.assertRaisesRegex(ValueError, "does not match"):
                block.online("0" * 64)
            self.assertEqual(len(instance.requests), before)
            with self.assertRaisesRegex(ValueError, "champions"):
                block.streams("transfer")
            with self.assertRaisesRegex(ValueError, "already sealed"):
                block.freeze()
            with self.assertRaisesRegex(ValueError, "sealed"):
                block.collect()
            stops = block.online(seal)
            self.assertEqual(set(stops), {*sealed["panel"], CONTROL})
            block.extend(seal)
            fresh = [r for r in instance.requests[before:]]
            block.measure(seal)
            with self.assertRaisesRegex(ValueError, "closed"):
                block.online(seal)
            report = build(block)
        kinds = [event["kind"] for event in block.ledger.events]
        self.assertLess(kinds.index("sealed"), min(i for i, e in enumerate(block.ledger.events)
                                                   if e["bucket"].startswith("arm:")))
        self.assertLess(max(i for i, e in enumerate(block.ledger.events) if e["kind"] == "call"),
                        kinds.index("generation_closed"))
        self.assertLess(kinds.index("generation_closed"), kinds.index("champions"))
        self.assertLess(kinds.index("champions"), min(i for i, e in enumerate(block.ledger.events)
                                                      if e["bucket"].startswith("measurement:")))
        self.assertTrue(report["simulated"] and report["panel_complete"])
        self.assertEqual(len(report["results"][EXTENSION]["scores"]), 13)
        self.assertEqual(report["results"][EXTENSION]["scores"][:4], report["results"]["independent"]["scores"])
        self.assertEqual(report["costs"]["per_arm"][EXTENSION]["calls"], 9)
        self.assertEqual(report["costs"]["everything"]["calls"], len(instance.requests))
        for request in fresh:
            self.assertEqual(request["max_tokens"], 1200)
            self.assertEqual(set(json.loads(request["messages"][1]["content"])), {"lineage"})
        roots = {r["messages"][1]["content"] for r in fresh if len(json.loads(r["messages"][1]["content"])["lineage"]) == 1}
        self.assertEqual(len(roots), 1)
        self.assertEqual(len({r["seed"] for r in fresh}), len(fresh))

    def test_invalid_revision_uses_the_historical_arm_and_keeps_its_cost(self):
        with self.opened(revision="def select(observation:\n    return []\n") as (block, _):
            block.start_clock()
            record = block.collect()
            self.assertEqual(record["status"], "invalid")
            seal, sealed = block.freeze()
            self.assertEqual(sealed["panel"], ["independent", "best_leaf", "fixed_september", HISTORICAL_NAME])
            self.assertNotIn("revised", sealed["predictions"])
            fourth = sealed["fourth_arm"]
            self.assertTrue(fourth["fallback_applied"])
            self.assertEqual(fourth["local_revision_classification"], "undefined")
            self.assertEqual(fourth["local_revision_cost"]["calls"], 1)
            self.assertEqual(fourth["historical"]["sha256"], HISTORICAL_SHA256)
            self.assertEqual(fourth["distinct_policies"], 4)
            slot = load(self.output / "manifest.json")["arm_order"].index("revised")
            self.assertEqual(sealed["arm_order"][slot], HISTORICAL_NAME)
            block.online(seal)
            block.measure(seal)
            report = build(block)
        self.assertNotIn("revised", report["results"])
        self.assertEqual(report["results"][HISTORICAL_NAME]["actually_spent"]["calls"], 1)
        self.assertGreaterEqual(report["costs"]["selector_from_scratch"][HISTORICAL_NAME]["calls"], 4 + 4 + 1 + 1)
        self.assertEqual(report["costs"]["development"]["calls"], 1)
        self.assertEqual(sum(r["call"].startswith("revision/") for r in
                             (e for e in block.ledger.events if e["kind"] == "call")), 1)

    def test_malformed_revision_output_is_invalid_and_not_redrawn(self):
        with self.opened() as (block, instance):
            block.start_clock()
            original = block.agent.generate
            block.agent.generate = lambda role, request, seed, timeout: (
                {**original(role, request, seed, timeout), "source": "", "error": "Malformed Qwen candidate"}
                if role == "development" else original(role, request, seed, timeout))
            self.assertEqual(block.collect()["status"], "invalid")
            calls = len(instance.requests)
            self.assertEqual(block.collect()["status"], "invalid")
            self.assertEqual(len(instance.requests), calls)

    def test_duplicate_revision_is_reported_and_replaced(self):
        with self.opened(revision=INITIAL_POLICY + "\nUNUSED = 1\n") as (block, _):
            block.start_clock()
            record = block.collect()
            self.assertEqual((record["status"], record["duplicate_of"]), ("duplicate", ["fixed_september"]))
            _, sealed = block.freeze()
            self.assertEqual(sealed["fourth_arm"]["local_revision_classification"], "duplicate")
            self.assertEqual(sealed["fourth_arm"]["arm"], HISTORICAL_NAME)

    def test_indistinct_fallback_leaves_three_policies_and_undefined_agreement(self):
        with self.opened(revision="def select(o):\n    return 3\n") as (block, _):
            block.start_clock()
            block.collect()
            clone = Policy(HISTORICAL_NAME, INITIAL_POLICY)
            with patch.object(block_module, "historical_policy", return_value=clone):
                with self.assertRaisesRegex(ValueError, "fourth_arm_fallback"):
                    block.freeze()
                with patch.object(Block, "verify", lambda self: load(self.output / "manifest.json")):
                    with self.assertRaisesRegex(ValueError, "only 3 distinct"):
                        block.freeze()
                    seal, sealed = block.freeze(accept_warnings=True)
                    self.assertEqual(sealed["fourth_arm"]["distinct_policies"], 3)
                    self.assertIsNone(sealed["fourth_arm"]["arm"])
                    self.assertEqual(sealed["fourth_arm"]["historical_duplicate_of"], ["fixed_september"])
                    self.assertEqual(len(sealed["arm_order"]), 4)
                    block.online(seal)
                    block.measure(seal)
                    report = build(block)
        self.assertFalse(report["panel_complete"])
        for agreement in report["rank_agreement"].values():
            self.assertIsNone(agreement["versus_primary"]["tau_b"])
            self.assertEqual(agreement["versus_primary"]["reason"], "panel incomplete")

    def test_frozen_inputs_and_archives_cannot_change(self):
        with self.opened() as (block, _):
            block.start_clock()
            block.collect()
            seal, _ = block.freeze()
            path = self.output / "archives" / "ranking.json"
            original = path.read_text()
            state = json.loads(original)
            state["world"]["nodes"][1]["result"]["score"] = 103.0
            save(path, state)
            with self.assertRaisesRegex(ValueError, "changed after the seal"):
                block.online(seal)
            path.write_text(original)
            sealed = load(self.output / "sealed.json")
            sealed["target"] = 99.0
            save(self.output / "sealed.json", sealed)
            with self.assertRaisesRegex(ValueError, "does not match"):
                block.online(seal)
            with self.assertRaisesRegex(ValueError, "absent from the ledger"):
                block.online(digest(sealed))
            protocol = load(self.output / "protocol.json")
            protocol["target"] = 99.0
            save(self.output / "protocol.json", protocol)
            with self.assertRaisesRegex(ValueError, "frozen inputs changed"):
                Block(self.output, RUNTIME).verify()

    def test_outage_halts_then_resumes_the_same_prefix(self):
        with self.opened() as (block, _):
            block.start_clock()
            block.collect()
            seal, _ = block.freeze()
        with self.opened(prepare=False, fail_after=3) as (block, _):
            with self.assertRaises(Halt):
                block.online(seal)
        interrupted = [load(p) for p in (self.output / "searches").glob("*.json")]
        self.assertTrue(any(s["status"] == "interrupted" for s in interrupted))
        with self.opened(prepare=False) as (block, _):
            with self.assertRaisesRegex(ValueError, "not complete"):
                block.measure(seal)
            block.online(seal)
            usage = block.ledger.usage()
            self.assertGreaterEqual(usage["infrastructure_errors"], 1)
            self.assertGreaterEqual(usage["bounded_usage_calls"], 1)
            block.measure(seal)
            build(block)

    def test_operator_stop_and_deadline_refuse_calls(self):
        clock = [1000.0]
        with self.opened(now=lambda: clock[0]) as (block, instance):
            block.start_clock()
            block.collect()
            seal, _ = block.freeze()
            count = len(instance.requests)
            (self.output / "STOP").touch()
            self.assertEqual(set(block.online(seal).values()), {"block:operator_stop"})
            (self.output / "STOP").unlink()
            clock[0] += 10800 - 1200 - 59
            self.assertEqual(set(block.online(seal).values()), {"block:occupancy_deadline"})
            self.assertEqual(len(instance.requests), count)
            clock[0] += 5000
            with self.assertRaisesRegex(ValueError, "deadline"):
                block.measure(seal, accept_interrupted=True)
            block.measure(seal, accept_interrupted=True, after_deadline=True)
            report = build(block)
        self.assertEqual(report["common_budget_discoveries"], 0)

    def test_caps_count_calls_and_tokens_before_spending(self):
        with self.opened({"block_caps": {"calls": 10}}) as (block, instance):
            block.start_clock()
            block.collect()
            seal, _ = block.freeze()
            stops = block.online(seal)
            self.assertIn("block:calls", set(stops.values()))
            self.assertEqual(len(instance.requests), 10)

    def test_arm_caps_truncate_a_batch_or_refuse_it(self):
        with self.opened() as (block, _):
            block.start_clock()
            caps = {**block.protocol["arm_caps"], "output_tokens": 1250}
            self.assertEqual(block.authorize("discovery", [100, 100], "arm:x", caps, 0), (1, "arm:output_tokens"))
            allowed, reason = block.authorize("discovery", [100], "arm:x", caps, 1500)
            self.assertEqual((allowed, reason), (0, "arm:seconds"))

    def test_ledger_detects_tampering_and_counts_lost_calls(self):
        self.output.mkdir()
        ledger = Ledger(self.output / "ledger.jsonl")
        ledger.add("call_started", "arm:x", call="a", input_bound=50, output_bound=7)
        self.assertEqual({k: Ledger(ledger.path).usage()[k] for k in ("calls", "lost_calls", "input_tokens", "output_tokens")},
                         {"calls": 1, "lost_calls": 1, "input_tokens": 50, "output_tokens": 7})
        text = ledger.path.read_text()
        ledger.path.write_text(text.replace("50", "51"))
        with self.assertRaisesRegex(ValueError, "chain"):
            Ledger(ledger.path)

    def test_prepare_rejects_unknown_or_unsupported_protocols(self):
        for config in ({"targets": 1}, {"block_caps": {"call": 1}}, {"model": "other"},
                       {"october": {"betas": [0.5]}}, {"archive_branch_lengths": [1]}):
            with self.assertRaises(ValueError):
                Block.prepare(self.output / digest(config)[:8], config, sandbox_image=RUNTIME.image)

    def test_lineage_hides_siblings_and_call_identity(self):
        tree = world([101.0, 100.0, 102.0, 99.0], [2, 2])
        request = lineage_request(tree.nodes, "n3")
        self.assertEqual([item["result"]["score"] for item in request["lineage"]], [100.0, 101.0, 102.0])
        self.assertNotIn("agent_call", json.dumps(request))

    def test_default_client_body_is_unchanged_without_overrides(self):
        from dream_rsi.agents import QwenAgent
        with server() as (url, instance), tempfile.TemporaryDirectory() as logs:
            agent = QwenAgent(base_url=url, log_dir=logs)
            agent.discover({"observation": {}})
            self.assertNotIn("seed", instance.requests[0])
            self.assertEqual(instance.requests[0]["max_tokens"], 8192)


class ReportTests(unittest.TestCase):
    def state(self, steps):
        return {"world": world([0.0], [1]).record(), "steps": [
            {"paid": len(scores), "scores": scores, "cost": {"calls": len(scores), "input_tokens": 10, "output_tokens": 5,
             "wall_seconds": 1.0, "evaluations": len(scores), "failures": 0}} for scores in steps]}

    def test_censored_cost_is_absent_and_common_budget_truncates(self):
        state = self.state([[100.2], [100.0, 101.0], [103.0]])
        full = outcome(state, 101.0, 4, 1e-9)
        self.assertEqual((full["cost_to_target"]["calls"], full["quality"]), (3, 103.0))
        cut = outcome(state, 101.0, 2, 1e-9)
        self.assertEqual((cut["reached"], cut["cost_to_target"], cut["quality"]), (False, None, 100.2))

    def test_exact_target_is_reached_at_full_precision(self):
        self.assertTrue(outcome(self.state([[101.0]]), 101.0, 4, 1e-9)["reached"])
        self.assertFalse(outcome(self.state([[101.0 - 1e-12]]), 101.0, 4, 1e-9)["reached"])

    def test_kendall_tau_b(self):
        values = {"a": 4, "b": 3, "c": 2, "d": 1}

        def sign(scores):
            return lambda x, y: (scores[x] > scores[y]) - (scores[x] < scores[y])

        names = list(values)
        self.assertEqual(kendall(names, sign(values), sign(values))["tau_b"], 1.0)
        self.assertEqual(kendall(names, sign(values), sign({k: -v for k, v in values.items()}))["tau_b"], -1.0)
        self.assertIsNone(kendall(names, sign(values), sign(dict.fromkeys(names, 0)))["tau_b"])
        tied = {"a": 1, "b": 1, "c": 0, "d": 0}
        self.assertAlmostEqual(kendall(names, sign(values), sign(tied))["tau_b"], 4 / (6 * 4) ** 0.5)


if __name__ == "__main__":
    unittest.main()
