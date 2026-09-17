"""Hand-calculated section-3 conformance cases S02–S12.

All executable policies and adapters here are trusted deterministic fixtures.
They are test oracles, not a production policy-development implementation.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
import threading
import time
import unittest

from dream_rsi.core import (Config, Node, World, evaluate_policy, improve,
                            legal_parents, objective, online, replay, validate_action)
from dream_rsi.policy import LocalTestRuntime, Policy, PolicyError


def node(name="root", parent=None, ordinal=0, score=0, *, source=None):
    return Node.create(name, parent, ordinal, name if source is None else source,
                       f"proposal for {name}",
                       {"valid": True, "score": score, "metrics": {"fixture": name}, "diagnostics": ""})


def script(actions, name="scripted-fixture"):
    return Policy(name, "actions = iter(" + repr(actions) + ")\n"
                  "def select(observation):\n    return next(actions, [])\n")


STOP = Policy("stop-fixture", "def select(observation):\n    return []\n")
ROOT = Policy("root-fixture", "def select(observation):\n    return [observation['root']]\n")
LAST = Policy("last-fixture", "def select(observation):\n    return [observation['nodes'][-1]['id']]\n")


class ReplayConformanceTests(unittest.TestCase):
    def setUp(self):
        self.runtime = LocalTestRuntime()

    def test_s08_root_reveals_creation_order_not_hidden_score(self):
        world = World("ordered", (node(score=-10), node("a", "root", 1, -20),
                                   node("b", "root", 2, 100), node("c", "root", 3, 30)))
        policy = Policy("visibility-fixture", """
def select(observation):
    assert set(observation) == {'nodes', 'root', 'legal_parents', 'history', 'batches', 'round', 'rounds_remaining', 'config'}
    assert observation['history'] == []
    if observation['round'] == 0:
        assert [n['id'] for n in observation['nodes']] == ['root']
        assert observation['legal_parents'] == ['root']
    else:
        assert [n['id'] for n in observation['nodes']] == ['root', 'a']
        assert observation['nodes'][1]['result']['score'] == -20
    return ['root']
""")
        result = replay(world, policy, (), Config(replay_rounds=2, beta1=0, beta2=0), self.runtime)
        self.assertEqual(result["revealed_ids"], ["root", "a", "b"])
        self.assertEqual([step["revealed"][0]["id"] for step in result["trace"]], ["a", "b"])
        self.assertEqual((result["N"], result["k"], result["score"]), (2, 2, 100))

    def test_s08_s10_parallel_revelation_and_signed_equation_one(self):
        world = World("signed", (node(score=-10), node("a", "root", 1, -5),
                                  node("b", "root", 2, -3), node("a2", "a", 3, -1)))
        result = replay(world, script([["root"], ["a", "root"]]), (),
                        Config(workers=2, replay_rounds=8, beta1=0.5, beta2=0.4), self.runtime)
        self.assertEqual(result["revealed_ids"], ["root", "a", "a2", "b"])
        self.assertEqual((result["N"], result["k"]), (3, 2))
        # max=-1; node cost=.5*3; bonus=.4*3/2 => -1.9.
        self.assertAlmostEqual(result["score"], -1.9)
        self.assertEqual([n["id"] for n in result["trace"][1]["revealed"]], ["a2", "b"])

    def test_s09_nonproductive_batches_consume_rounds_not_nodes(self):
        world = World("stalls", (node(score=-5), node("a", "root", 1, -4), node("b", "root", 2, -1)))
        result = replay(world, script([["root"], ["a"], ["root"]]), (),
                        Config(replay_rounds=10, beta1=0.3, beta2=0.6), self.runtime)
        self.assertEqual((result["N"], result["k"]), (2, 3))
        self.assertEqual(result["trace"][1]["revealed"], [])
        self.assertEqual(result["trace"][1]["N"], 1)
        self.assertAlmostEqual(result["score"], -1.2)  # -1 - .3*2 + .6*2/3.
        stalled = replay(world, script([["root"], ["a"], ["a"], ["a"], ["a"]]), (),
                         Config(replay_rounds=5, beta1=0.3, beta2=0.6), self.runtime)
        self.assertEqual((stalled["N"], stalled["k"]), (1, 5))
        self.assertAlmostEqual(stalled["score"], -4.18)  # -4 - .3 + .6/5.

    def test_s09_s10_root_only_empty_action_and_zero_round_limit(self):
        root_only = World("root-only", (node(score=-7),))
        never_called = Policy("no-decision-fixture", "def select(observation):\n    raise AssertionError('unexpected decision')\n")
        result = replay(root_only, never_called, (), Config(replay_rounds=9), self.runtime)
        self.assertEqual((result["score"], result["N"], result["k"], result["trace"]), (-7, 0, 0, []))
        hidden = World("hidden", (node(score=-7), node("a", "root", 1, 500)))
        stopped = replay(hidden, STOP, (), Config(replay_rounds=10), self.runtime)
        bounded = replay(hidden, never_called, (), Config(replay_rounds=0), self.runtime)
        for report in (stopped, bounded):
            self.assertEqual((report["score"], report["N"], report["k"]), (-7, 0, 0))
            self.assertEqual(report["revealed_ids"], ["root"])
        self.assertEqual(objective((node(score=-7),), 0, Config(beta1=100, beta2=100)), -7)

    def test_s10_root_quality_remains_in_maximum_after_worse_children(self):
        world = World("keep-root", (node(score=-2), node("a", "root", 1, -9)))
        result = replay(world, ROOT, (), Config(replay_rounds=10, beta1=0.4, beta2=0.1), self.runtime)
        self.assertEqual((result["N"], result["k"]), (1, 1))
        self.assertAlmostEqual(result["score"], -2.3)  # Root wins: -2 - .4 + .1.

    def test_s04_rejects_invalid_actions_and_keeps_only_observed_frontier(self):
        nodes = (node(), node("a", "root", 1), node("b", "root", 2), node("a2", "a", 3))
        self.assertEqual(legal_parents(nodes), ["root", "b", "a2"])
        for action in (["root", "root"], ["a"], ["hidden"], ["root", "b", "a2"],
                       ["a", "a2"], [True], "root", {"parent": "root"}):
            with self.subTest(action=action), self.assertRaises(PolicyError):
                validate_action(action, nodes, 2)
        self.assertEqual(validate_action([], nodes, 2), ())
        self.assertEqual(validate_action(["a2", "root"], nodes, 2), ("a2", "root"))
        world = World("invalid-policy", nodes)
        with self.assertRaises(PolicyError):
            replay(world, script([["root", "root"]]), (), Config(), self.runtime)

    def test_s07_policy_state_persists_within_episode_and_resets_between_replays(self):
        world = World("state", (node(), node("a", "root", 1, 1),
                                node("b", "root", 2, 100), node("a2", "a", 3, 5)))
        policy = Policy("stateful-fixture", """
calls = 0
def select(observation):
    global calls
    calls += 1
    if calls == 1:
        return ['root']
    if calls == 2:
        return ['a']
    return []
""")
        first = replay(world, policy, (), Config(replay_rounds=8), self.runtime)
        second = replay(world, policy, (), Config(replay_rounds=8), self.runtime)
        self.assertEqual(first, second)
        self.assertEqual(first["revealed_ids"], ["root", "a", "a2"])
        self.assertEqual((first["N"], first["k"]), (2, 2))

    def test_s07_original_prior_history_only_and_mutations_do_not_escape(self):
        earlier = World("earlier", (node(score=2),))
        current = World("current", (node(), node("a", "root", 1, 1), node("b", "root", 2, 2)),
                        history_ids=("earlier",))
        frozen_earlier, frozen_current = earlier.record(), current.record()
        policy = Policy("context-fixture", """
def select(observation):
    assert [w['id'] for w in observation['history']] == ['earlier']
    assert observation['history'][0]['nodes'][0]['result']['score'] == 2
    assert observation['nodes'][0]['result']['score'] == 0
    observation['history'][0]['nodes'][0]['result']['score'] = 9999
    observation['nodes'][0]['workspace']['candidate.cuh'] = 'changed locally'
    return ['root']
""")
        replay(current, policy, (earlier,), Config(replay_rounds=2), self.runtime)
        self.assertEqual(earlier.record(), frozen_earlier)
        self.assertEqual(current.record(), frozen_current)
        for wrong_history in ((), (earlier, current), (World("future", (node(),)),)):
            with self.subTest(history=wrong_history), self.assertRaises(ValueError):
                replay(current, policy, wrong_history, Config(), self.runtime)

    def test_s10_unweighted_mean_uses_entire_history_and_resets_every_world(self):
        first = World("one", (node(), node("a", "root", 1, 10)))
        second = World("two", (node(score=2), node("a", "root", 1, 4), node("b", "root", 2, 6)),
                       history_ids=("one",))
        third = World("three", (node(score=-3),), history_ids=("one", "two"))
        policy = Policy("all-history-fixture", """
calls = 0
def select(observation):
    global calls
    calls += 1
    assert calls == observation['round'] + 1
    if observation['nodes'][0]['result']['score'] == 0:
        assert observation['history'] == []
    else:
        assert [w['id'] for w in observation['history']] == ['one']
    return ['root']
""")
        config = Config(replay_rounds=3, beta1=0.5, beta2=0.2)
        result = evaluate_policy(policy, (first, second, third), config, self.runtime)
        self.assertEqual([r["world_id"] for r in result["worlds"]], ["one", "two", "three"])
        self.assertAlmostEqual(result["worlds"][0]["score"], 9.7)
        self.assertAlmostEqual(result["worlds"][1]["score"], 5.2)
        self.assertAlmostEqual(result["worlds"][2]["score"], -3)
        self.assertAlmostEqual(result["score"], 119 / 30)  # (9.7 + 5.2 - 3) / 3.
        self.assertEqual(result, evaluate_policy(policy, (first, second, third), config, self.runtime))
        with self.assertRaises(ValueError):
            evaluate_policy(policy, (), config, self.runtime)


class OnlineConformanceTests(unittest.TestCase):
    def setUp(self):
        self.runtime = LocalTestRuntime()

    def test_s03_frozen_workspace_reconstructs_and_tampering_is_detected(self):
        root = node(source="root source")
        child = node("a", "root", 1, 2, source="child source")
        world = World("archive", (root, child))
        restored = World.restore(world.record())
        self.assertEqual(restored, world)
        copy = child.record()
        copy["workspace"]["candidate.cuh"] = "changed"
        copy["result"]["metrics"]["fixture"] = "changed"
        self.assertEqual(child.source, "child source")
        self.assertEqual(root.source, "root source")
        with self.assertRaises(FrozenInstanceError):
            child.workspace_json = "changed"
        altered = world.record()
        altered["nodes"][1]["workspace"]["proposal.md"] = "forged"
        with self.assertRaises(ValueError):
            World.restore(altered)

    def test_s05_s06_round_limits_and_failed_attempts_are_archived(self):
        calls = []
        checkpoints = []
        def discover(request):
            index = request["observation"]["round"]
            return {"source": f"source-{index}", "proposal": f"proposal-{index}",
                    "error": "fixture generation failure" if index == 1 else "", "metadata": {"attempt": index}}
        def evaluate(source):
            calls.append(source)
            return {"valid": True, "score": 5, "metrics": {}, "diagnostics": ""}
        world = online("limited", node(), ROOT, (), Config(online_rounds=3), self.runtime,
                       discover, evaluate, lambda value: checkpoints.append(value.record()))
        self.assertEqual(len(world.nodes), 4)
        self.assertEqual(world.batches, (("root",),) * 3)
        self.assertEqual(calls, ["source-0", "source-2"])
        failure = world.nodes[2].record()
        self.assertEqual(failure["workspace"]["proposal.md"], "proposal-1")
        self.assertEqual(failure["generation"], {"attempt": 1})
        self.assertFalse(failure["result"]["valid"])
        self.assertEqual(failure["result"]["diagnostics"], "fixture generation failure")
        self.assertEqual([len(record["nodes"]) for record in checkpoints], [1, 2, 3, 4])
        self.assertEqual(world.policy_sha256, ROOT.sha256)
        def forbidden(*args):
            self.fail("an empty/zero-round online cycle must not generate or evaluate")
        for policy, rounds in ((STOP, 10), (ROOT, 0)):
            empty = online("empty", node(score=-4), policy, (), Config(online_rounds=rounds),
                           self.runtime, forbidden, forbidden)
            self.assertEqual((len(empty.nodes), len(empty.batches), empty.root.score), (1, 0, -4))

    def test_s04_invalid_online_batch_is_rejected_before_any_attempt(self):
        def forbidden(*args):
            self.fail("invalid action reached discovery or evaluator")
        for action in (["root", "root"], ["hidden-child"]):
            with self.subTest(action=action), self.assertRaises(PolicyError):
                online("invalid", node(), script([action]), (), Config(workers=2),
                       self.runtime, forbidden, forbidden)

    def test_s03_s05_batch_barrier_clone_isolation_and_deterministic_commit(self):
        earlier = World("earlier", (node(score=3, source="history source"),))
        history_snapshot = earlier.record()
        policy = Policy("barrier-fixture", """
def select(observation):
    expected_sizes = [1, 2, 4]
    assert len(observation['nodes']) == expected_sizes[observation['round']]
    assert [w['id'] for w in observation['history']] == ['earlier']
    return [['root'], ['root', 'n1'], []][observation['round']]
""")
        records = []
        completions = []
        for slow_parent in ("root", "n1"):
            barrier = threading.Barrier(2)
            fast_done = threading.Event()
            completed = set()
            finished = []
            checkpoints = []
            guard = threading.Lock()
            def discover(request):
                round_number = request["observation"]["round"]
                parent = request["parent_id"]
                self.assertEqual(request["lineage"][-1]["id"], parent)
                self.assertEqual(request["observation"]["nodes"][0]["workspace"]["candidate.cuh"], "original root")
                self.assertEqual(request["observation"]["history"][0]["nodes"][0]["workspace"]["candidate.cuh"], "history source")
                # Every request owns its mutable JSON view, including sibling/history records.
                request["observation"]["nodes"][0]["workspace"]["candidate.cuh"] = "local mutation"
                request["observation"]["history"][0]["nodes"][0]["workspace"]["candidate.cuh"] = "local history mutation"
                if round_number == 1:
                    self.assertEqual([n["id"] for n in request["observation"]["nodes"]], ["root", "n1"])
                    barrier.wait(timeout=2)
                    if parent == slow_parent:
                        if not fast_done.wait(2):
                            raise AssertionError("fixture concurrent generation did not start")
                        time.sleep(0.02)
                with guard:
                    completed.add((round_number, parent))
                    finished.append((round_number, parent))
                if round_number == 1 and parent != slow_parent:
                    fast_done.set()
                return {"source": f"{round_number}:{parent}", "proposal": f"from {parent}", "metadata": {}}
            def evaluate(source):
                round_number = int(source.split(":")[0])
                expected = {(0, "root")} if round_number == 0 else {(1, "root"), (1, "n1")}
                with guard:
                    self.assertTrue(expected.issubset(completed), "GPU evaluation began before the complete generation batch")
                return {"valid": True, "score": len(source), "metrics": {}, "diagnostics": ""}
            world = online("deterministic", node(source="original root"), policy, (earlier,),
                           Config(workers=2, online_rounds=3), self.runtime, discover, evaluate,
                           lambda value: checkpoints.append(value.record()))
            records.append(world.record())
            completions.append(finished)
            self.assertEqual([len(item["nodes"]) for item in checkpoints], [1, 2, 4])
            self.assertEqual([(n.id, n.parent, n.ordinal) for n in world.nodes[1:]],
                             [("n1", "root", 1), ("n2", "root", 2), ("n3", "n1", 3)])
            self.assertEqual(world.root.source, "original root")
            self.assertEqual(earlier.record(), history_snapshot)
        self.assertEqual(records[0], records[1])
        self.assertEqual(completions[0][1:], list(reversed(completions[1][1:])))


class ImprovementConformanceTests(unittest.TestCase):
    def setUp(self):
        self.runtime = LocalTestRuntime()
        self.world = World("training", (node(), node("a", "root", 1, 1), node("a2", "a", 2, 10)))

    def test_s11_incumbent_is_retained_on_worse_and_tied_revisions(self):
        frozen = self.world.record()
        requests = []
        candidates = iter((STOP.source, LAST.source))
        checkpoints = []
        def develop(request):
            requests.append(json.loads(json.dumps(request)))
            return {"source": next(candidates), "proposal": "fixture revision"}
        winner, records = improve(LAST, (self.world,), Config(versions=3, beta1=0, beta2=0),
                                  self.runtime, develop, lambda rows: checkpoints.append(rows))
        self.assertEqual(winner, LAST)
        self.assertEqual([r["evaluation"]["score"] for r in records], [10, 0, 10])
        self.assertEqual([len(rows) for rows in checkpoints], [1, 2, 3])
        self.assertEqual(requests[0]["current_policy"]["source"], LAST.source)
        self.assertEqual(requests[1]["current_policy"]["source"], STOP.source)
        self.assertEqual(len(requests[1]["feedback"]), 2)
        self.assertEqual(requests[1]["feedback"][-1]["evaluation"]["score"], 0)
        self.assertIn("trace", requests[1]["feedback"][0]["evaluation"]["worlds"][0])
        self.assertEqual(self.world.record(), frozen)

    def test_s11_version_count_includes_incumbent(self):
        def forbidden(request):
            self.fail("M=1 must evaluate only the incumbent")
        winner, records = improve(LAST, (self.world,), Config(versions=1), self.runtime, forbidden)
        self.assertEqual(winner, LAST)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["origin"], "incumbent")

    def test_s11_invalid_revision_is_archived_and_next_developer_receives_failure(self):
        requests = []
        sources = iter(("def broken syntax", LAST.source))
        def develop(request):
            requests.append(json.loads(json.dumps(request)))
            # Mutations to a development view must not rewrite the archive or feedback.
            request["history"][0]["nodes"][0]["workspace"]["candidate.cuh"] = "local only"
            return {"source": next(sources)}
        winner, records = improve(STOP, (self.world,), Config(versions=3, beta1=0, beta2=0), self.runtime, develop)
        self.assertFalse(records[1]["evaluation"]["valid"])
        self.assertIsNone(records[1]["evaluation"]["score"])
        self.assertIn("error", records[1]["evaluation"])
        self.assertFalse(requests[1]["feedback"][-1]["evaluation"]["valid"])
        self.assertEqual(requests[1]["current_policy"]["source"], "def broken syntax")
        self.assertEqual(winner.source, LAST.source)
        self.assertEqual(self.world.root.source, "root")
        with self.assertRaises(PolicyError):
            improve(Policy("broken-incumbent", "invalid Python @"), (self.world,),
                    Config(versions=1), self.runtime, develop)

    def test_s02_s12_selected_source_is_redeployed_in_a_fresh_second_online_tree(self):
        config = Config(workers=1, online_rounds=2, replay_rounds=2, versions=2, beta1=2, beta2=0)
        root = node(source="baseline")
        discoveries = []
        def discover(request):
            discoveries.append(request)
            source = "best" if request["observation"]["round"] == 0 else "extra"
            return {"source": source, "proposal": "fixture proposal"}
        def evaluate(source):
            return {"valid": True, "score": {"best": 10, "extra": 1}[source], "metrics": {}, "diagnostics": ""}
        first = online("cycle-1", root, ROOT, (), config, self.runtime, discover, evaluate)
        first_snapshot = first.record()
        stop_after_first = "def select(observation):\n    return [observation['root']] if observation['round'] == 0 else []\n"
        winner, records = improve(ROOT, (first,), config, self.runtime,
                                  lambda request: {"source": stop_after_first, "proposal": "avoid unproductive extra attempt"})
        self.assertEqual([r["evaluation"]["score"] for r in records], [6, 8])
        self.assertEqual(winner.source, stop_after_first)
        second = online("cycle-2", root, winner, (first,), config, self.runtime, discover, evaluate)
        self.assertEqual(second.policy_sha256, winner.sha256)
        self.assertNotEqual(second.policy_sha256, first.policy_sha256)
        self.assertEqual(second.history_ids, ("cycle-1",))
        self.assertEqual(first.record(), first_snapshot)
        self.assertIsNot(second.root, first.root)
        self.assertEqual(second.root.source, "baseline")
        self.assertEqual((len(first.nodes), len(second.nodes), len(discoveries)), (3, 2, 3))
        self.assertEqual([w["id"] for w in discoveries[-1]["observation"]["history"]], ["cycle-1"])
        self.assertEqual([n["id"] for n in discoveries[-1]["observation"]["nodes"]], ["root"])


if __name__ == "__main__":
    unittest.main()
