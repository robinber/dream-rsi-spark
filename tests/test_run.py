"""S01–S03/S06/S07/S11/S12 integration with trusted fixtures, never GPU evidence.

The generated candidate strings are deliberately not CUDA, and all scores below
are synthetic. Only the real persistent Python policy worker is exercised.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest

from dream_rsi.core import Config, INITIAL_POLICY, World
from dream_rsi.policy import LocalTestRuntime, Policy
from dream_rsi.run import execute, load_history


STOP_AFTER_ONE = '''def select(observation):
    return [observation["root"]] if observation["round"] == 0 else []
'''


class FixtureRuntime(LocalTestRuntime):
    """TEST ONLY: trusted policy subprocesses and invented evaluator scores."""

    image = "test-only-no-container"
    host = "test-only-local"
    options = {"kind": "test-only-synthetic-evaluator"}

    def __init__(self, fail_candidate=False, invalid_root=False):
        self.evaluations = []
        self.fail_candidate = fail_candidate
        self.invalid_root = invalid_root
        self._lock = threading.Lock()

    def evaluate(self, source):
        with self._lock:
            self.evaluations.append(source)
        is_candidate = source.startswith("TEST_ONLY_CANDIDATE:")
        if self.fail_candidate and is_candidate:
            raise RuntimeError("TEST_ONLY_TRANSPORT_FAILURE")
        valid = is_candidate or not self.invalid_root
        return {"valid": valid, "score": (10 if is_candidate else 1) if valid else 0,
                "metrics": {"source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                            "test_only": True},
                "diagnostics": "Invented fixture result; no GPU execution."}


class FixtureAgent:
    """TEST ONLY: scripted responses, not a discovery or development model."""

    provenance = {"provider": "test-only", "model": "deterministic-fixture"}

    def __init__(self, revision_source=STOP_AFTER_ONE, discovery_error=False):
        self.revision_source = revision_source
        self.discovery_error = discovery_error
        self.discovery_requests = []
        self.development_requests = []
        self._lock = threading.Lock()

    @property
    def call_counts(self):
        return {"discovery": len(self.discovery_requests),
                "development": len(self.development_requests)}

    def discover(self, request):
        with self._lock:
            self.discovery_requests.append(deepcopy(request))
        generated = {"source": "TEST_ONLY_CANDIDATE:" + json.dumps(request, sort_keys=True),
                     "proposal": "Synthetic fixture proposal; never compile this as CUDA.",
                     "metadata": {"test_only": True, "usage": {"input_tokens": 1, "output_tokens": 1}}}
        if self.discovery_error:
            generated["error"] = "TEST_ONLY_MALFORMED_MODEL_RESPONSE"
        return generated

    def develop(self, request):
        self.development_requests.append(deepcopy(request))
        return {"source": self.revision_source, "proposal": "Trusted fixture stops after one node.",
                "metadata": {"test_only": True, "usage": {"input_tokens": 1, "output_tokens": 1}}}


class RunTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="dream-rsi-run-test-")
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name)
        self.config = Config(workers=2, online_rounds=3, replay_rounds=3,
                             versions=2, beta1=0.1, beta2=0)
        self.runtime = FixtureRuntime()
        self.agent = FixtureAgent()

    def read(self, relative):
        return json.loads((self.output / relative).read_text())

    def run_fixture(self, **kwargs):
        return execute(self.output, 2, self.config, self.runtime, self.agent,
                       progress=lambda message: None, **kwargs)

    def test_two_cycles_evaluate_two_versions_and_deploy_the_winner(self):
        manifest = self.run_fixture()
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(self.read("run.json"), manifest)
        initial = Policy("initial", INITIAL_POLICY)
        revised = Policy("fixture", STOP_AFTER_ONE)
        world1, world2 = load_history(self.output / "worlds")
        self.assertEqual(world1.policy_sha256, initial.sha256)
        self.assertEqual(world2.policy_sha256, revised.sha256)
        self.assertEqual((len(world1.nodes), len(world2.nodes)), (6, 2))
        first, second = self.read("phases/phase-1.json"), self.read("phases/phase-2.json")
        self.assertEqual(first["incumbent"], initial.sha256)
        self.assertEqual(first["selected"], revised.sha256)
        self.assertEqual(second["incumbent"], revised.sha256)
        self.assertEqual(second["selected"], revised.sha256)
        self.assertAlmostEqual(first["candidates"][0]["evaluation"]["score"], 9.5)
        self.assertAlmostEqual(first["candidates"][1]["evaluation"]["score"], 9.9)
        for phase, expected_worlds in [(first, 1), (second, 2)]:
            self.assertEqual(len(phase["candidates"]), 2)
            self.assertEqual(phase["candidates"][0]["origin"], "incumbent")
            for candidate in phase["candidates"]:
                self.assertEqual(candidate["sha256"], hashlib.sha256(candidate["source"].encode()).hexdigest())
                self.assertEqual(len(candidate["evaluation"]["worlds"]), expected_worlds)
                for replay in candidate["evaluation"]["worlds"]:
                    self.assertEqual(replay["policy_sha256"], candidate["sha256"])
        saved_source = (self.output / "selected_policy.py").read_text()
        self.assertEqual(saved_source, STOP_AFTER_ONE)
        self.assertEqual(hashlib.sha256(saved_source.encode()).hexdigest(), manifest["selected_policy_sha256"])
        self.assertEqual(self.read("progress.json")["completed_cycles"], 2)
        # The next revision receives the policy actually selected previously.
        self.assertEqual(self.agent.development_requests[1]["current_policy"]["source"], STOP_AFTER_ONE)
        self.assertEqual(len(self.agent.development_requests[1]["feedback"][0]["evaluation"]["worlds"]), 2)

    def test_archived_workspaces_restore_and_keep_original_history_context(self):
        self.run_fixture()
        world1, world2 = load_history(self.output / "worlds")
        self.assertEqual(world1.history_ids, ())
        self.assertEqual(world2.history_ids, ("world-1",))
        self.assertEqual(world1.record(), self.read("worlds/world-1.json"))
        self.assertEqual(world2.record(), self.read("worlds/world-2.json"))
        for world in (world1, world2):
            for node in world.nodes:
                record = node.record()
                self.assertEqual(record["result"]["metrics"]["source_sha256"], hashlib.sha256(node.source.encode()).hexdigest())
                self.assertIn("proposal.md", record["workspace"])
        for request in self.agent.discovery_requests:
            observation = request["observation"]
            history = observation["history"]
            self.assertIn([item["id"] for item in history], [[], ["world-1"]])
            if history:
                self.assertEqual(history[0], world1.record())
            self.assertEqual(request["lineage"][-1]["id"], request["parent_id"])
            self.assertEqual(request["lineage"][0]["id"], "root")
            # Every request in round two sees all completed branches from round one.
            if observation["round"] == 2:
                self.assertEqual(len(observation["nodes"]), 4)
        phase2 = self.read("phases/phase-2.json")
        for candidate in phase2["candidates"]:
            self.assertEqual([item["history_ids"] for item in candidate["evaluation"]["worlds"]],
                             [[], ["world-1"]])
        tampered = world1.record()
        tampered["nodes"][1]["workspace"]["candidate.cuh"] += "TAMPER"
        with self.assertRaisesRegex(ValueError, "hashes"):
            World.restore(tampered)

    def test_control_shares_only_first_world_and_costs_match_actual_calls(self):
        manifest = self.run_fixture()
        shared = self.read("baseline/world-1.json")
        self.assertEqual(shared["shared_from"], "worlds/world-1.json")
        self.assertEqual(shared["world"], self.read("worlds/world-1.json"))
        control = World.restore(self.read("baseline/control-2.json"))
        self.assertEqual(control.policy_sha256, Policy("initial", INITIAL_POLICY).sha256)
        self.assertEqual(control.history_ids, ("world-1",))
        self.assertEqual((len(control.nodes) - 1, len(control.batches)), (5, 3))
        self.assertEqual(manifest["physical_attempts"], 11)
        self.assertEqual(manifest["root_evaluations"], 1)
        self.assertEqual(len(self.agent.discovery_requests), 11)
        self.assertEqual(len(self.agent.development_requests), 2)
        self.assertEqual(len(self.runtime.evaluations), 12)
        self.assertEqual(manifest["agent_calls"], {"discovery": 11, "development": 2})
        self.assertEqual(manifest["gpu_evaluations"],
                         {"calls": 12, "valid": 12, "invalid": 0, "infrastructure_errors": 0})
        self.assertEqual(manifest["logical_attempts"], {"adaptive": 6, "fixed": 10})
        logical_attempts = sum(row["adaptive_attempts"] + row["fixed_attempts"] for row in manifest["comparisons"])
        shared_attempts = manifest["comparisons"][0]["adaptive_attempts"]
        self.assertEqual(logical_attempts, 16)
        self.assertEqual(logical_attempts - shared_attempts, manifest["physical_attempts"])
        self.assertEqual([row["shared_world"] for row in manifest["comparisons"]], [True, False])

    def test_without_control_generates_no_hidden_baseline_work(self):
        manifest = self.run_fixture(fixed_baseline=False)
        self.assertFalse((self.output / "baseline").exists())
        self.assertEqual(manifest["physical_attempts"], 6)
        self.assertEqual(len(self.agent.discovery_requests), 6)
        self.assertEqual(len(self.runtime.evaluations), 7)
        self.assertEqual(manifest["logical_attempts"], {"adaptive": 6, "fixed": 0})
        self.assertTrue(all("fixed_attempts" not in row for row in manifest["comparisons"]))

    def test_bad_policy_revision_is_archived_and_incumbent_is_retained(self):
        self.agent.revision_source = "def select(observation):\n    return ['unknown-node']\n"
        manifest = self.run_fixture(fixed_baseline=False)
        initial_hash = Policy("initial", INITIAL_POLICY).sha256
        self.assertEqual(manifest["selected_policy_sha256"], initial_hash)
        for index in (1, 2):
            phase = self.read(f"phases/phase-{index}.json")
            invalid = phase["candidates"][1]
            self.assertFalse(invalid["evaluation"]["valid"])
            self.assertIsNone(invalid["evaluation"]["score"])
            self.assertEqual(invalid["source"], self.agent.revision_source)
            self.assertIn("observed leaves", invalid["evaluation"]["error"])
            self.assertEqual(phase["selected"], initial_hash)
        self.assertEqual(load_history(self.output / "worlds")[1].policy_sha256, initial_hash)

    def test_non_string_revision_source_is_archived_as_invalid(self):
        self.agent.revision_source = None
        manifest = self.run_fixture(fixed_baseline=False)
        initial_hash = Policy("initial", INITIAL_POLICY).sha256
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(manifest["selected_policy_sha256"], initial_hash)
        for index in (1, 2):
            candidate = self.read(f"phases/phase-{index}.json")["candidates"][1]
            self.assertFalse(candidate["evaluation"]["valid"])
            self.assertIsNone(candidate["returned_source"])
            self.assertIn("must be a string", candidate["evaluation"]["error"])

    def test_evaluation_transport_failure_archives_failed_run_and_root_checkpoint(self):
        self.runtime.fail_candidate = True
        with self.assertRaisesRegex(RuntimeError, "TEST_ONLY_TRANSPORT_FAILURE"):
            self.run_fixture()
        manifest = self.read("run.json")
        self.assertEqual(manifest["status"], "failed")
        self.assertIn("TEST_ONLY_TRANSPORT_FAILURE", manifest["error"])
        self.assertEqual(manifest["completed_online_worlds"], 0)
        self.assertEqual(manifest["completed_phases"], 0)
        self.assertEqual(len(World.restore(self.read("worlds/world-1.json")).nodes), 1)
        self.assertEqual(len(self.agent.discovery_requests), 1)
        self.assertEqual(len(self.runtime.evaluations), 2)
        self.assertEqual(manifest["agent_calls"], {"discovery": 1, "development": 0})
        self.assertEqual(manifest["gpu_evaluations"],
                         {"calls": 2, "valid": 1, "invalid": 0, "infrastructure_errors": 1})
        self.assertFalse((self.output / "selected_policy.py").exists())

    def test_development_transport_failure_keeps_completed_world_and_incumbent_replay(self):
        def fail_development(request):
            self.agent.development_requests.append(deepcopy(request))
            raise ConnectionError("TEST_ONLY_MODEL_TRANSPORT_FAILURE")

        self.agent.develop = fail_development
        with self.assertRaisesRegex(ConnectionError, "TEST_ONLY_MODEL_TRANSPORT_FAILURE"):
            self.run_fixture()
        manifest = self.read("run.json")
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["completed_online_worlds"], 1)
        self.assertEqual(manifest["completed_phases"], 0)
        self.assertEqual(manifest["agent_calls"], {"discovery": 5, "development": 1})
        self.assertEqual(manifest["gpu_evaluations"]["calls"], 6)
        self.assertEqual(len(load_history(self.output / "worlds")[0].nodes), 6)
        phase = self.read("phases/phase-1.json")
        self.assertIsNone(phase["selected"])
        self.assertEqual(len(phase["candidates"]), 1)
        self.assertTrue(phase["candidates"][0]["evaluation"]["valid"])

    def test_s06_partial_second_world_is_preserved_but_excluded_from_history(self):
        self.agent.revision_source = INITIAL_POLICY
        original_discover = self.agent.discover
        running_snapshots = []

        def interrupt_second_world(request):
            observation = request["observation"]
            if not observation["history"] and observation["round"] == 0:
                running_snapshots.append((self.read("run.json"),
                                          [w.id for w in load_history(self.output / "worlds")]))
            if observation["history"] and observation["round"] == 1:
                running_snapshots.append((self.read("run.json"),
                                          [w.id for w in load_history(self.output / "worlds")]))
                raise ConnectionError("TEST_ONLY_SECOND_WORLD_INTERRUPTION")
            return original_discover(request)

        self.agent.discover = interrupt_second_world
        with self.assertRaisesRegex(ConnectionError, "TEST_ONLY_SECOND_WORLD_INTERRUPTION"):
            self.run_fixture(fixed_baseline=False)
        manifest = self.read("run.json")
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["history_ids"], ["world-1"])
        self.assertEqual(manifest["completed_online_worlds"], 1)
        self.assertEqual(manifest["completed_phases"], 1)
        partial = World.restore(self.read("worlds/world-2.json"))
        self.assertEqual((len(partial.nodes), len(partial.batches)), (2, 1))
        self.assertEqual(partial.history_ids, ("world-1",))
        self.assertEqual([world.id for world in load_history(self.output / "worlds")], ["world-1"])
        self.assertFalse((self.output / "phases/phase-2.json").exists())
        self.assertEqual(running_snapshots[0][0]["history_ids"], [])
        self.assertEqual(running_snapshots[0][1], [])
        for saved_manifest, loaded_ids in running_snapshots[1:]:
            self.assertEqual(saved_manifest["status"], "running")
            self.assertEqual(saved_manifest["history_ids"], ["world-1"])
            self.assertEqual(loaded_ids, ["world-1"])

    def test_s06_completed_second_world_enters_history_before_its_offline_phase_finishes(self):
        original_develop = self.agent.develop
        phase_snapshot = []

        def interrupt_second_phase(request):
            if len(request["history"]) == 2:
                phase_snapshot.append((self.read("run.json"),
                                       [w.id for w in load_history(self.output / "worlds")]))
                raise ConnectionError("TEST_ONLY_SECOND_PHASE_INTERRUPTION")
            return original_develop(request)

        self.agent.develop = interrupt_second_phase
        with self.assertRaisesRegex(ConnectionError, "TEST_ONLY_SECOND_PHASE_INTERRUPTION"):
            self.run_fixture(fixed_baseline=False)
        manifest = self.read("run.json")
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["history_ids"], ["world-1", "world-2"])
        self.assertEqual(manifest["completed_online_worlds"], 2)
        self.assertEqual(manifest["completed_phases"], 1)
        self.assertEqual([world.id for world in load_history(self.output / "worlds")],
                         ["world-1", "world-2"])
        running_manifest, running_history = phase_snapshot[0]
        self.assertEqual(running_manifest["status"], "running")
        self.assertEqual(running_manifest["history_ids"], ["world-1", "world-2"])
        self.assertEqual(running_history, ["world-1", "world-2"])
        partial_phase = self.read("phases/phase-2.json")
        self.assertIsNone(partial_phase["selected"])
        self.assertEqual(len(partial_phase["candidates"]), 1)
        self.assertTrue(partial_phase["candidates"][0]["evaluation"]["valid"])

    def test_invalid_root_is_archived_and_prevents_model_calls(self):
        self.runtime.invalid_root = True
        with self.assertRaisesRegex(RuntimeError, "initial workspace failed correctness"):
            self.run_fixture()
        self.assertEqual(self.read("run.json")["status"], "failed")
        self.assertFalse(self.read("root.json")["result"]["valid"])
        self.assertEqual(self.agent.discovery_requests, [])
        self.assertEqual(self.agent.development_requests, [])

    def test_reported_discovery_failure_becomes_a_recorded_node_without_evaluation(self):
        self.agent.discovery_error = True
        manifest = self.run_fixture(fixed_baseline=False)
        self.assertEqual(manifest["status"], "complete")
        worlds = load_history(self.output / "worlds")
        for world in worlds:
            for node in world.nodes[1:]:
                record = node.record()
                self.assertFalse(record["result"]["valid"])
                self.assertEqual(record["result"]["score"], 0)
                self.assertIn("TEST_ONLY_MALFORMED_MODEL_RESPONSE", record["result"]["diagnostics"])
                self.assertTrue(record["generation"]["test_only"])
        self.assertEqual(len(self.runtime.evaluations), 1)
        self.assertEqual(len(self.agent.discovery_requests), manifest["physical_attempts"])


if __name__ == "__main__":
    unittest.main()
