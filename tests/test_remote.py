from __future__ import annotations

import hashlib
import io
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from dream_rsi.remote import RemoteRuntimeError, SparkRuntime
from dream_rsi.policy import Policy, PolicyError, PolicySession


def worker_result(source: str, valid: bool = True) -> str:
    return json.dumps({"valid": valid, "score": 1.25 if valid else 0.0,
                       "metrics": {"source_sha256": hashlib.sha256(source.encode()).hexdigest()},
                       "diagnostics": "" if valid else "compile error"})


def evaluation_process(stdout: str, stderr: str = "", returncode: int = 0):
    process = MagicMock()
    process.__enter__.return_value = process
    process.returncode = returncode
    process.communicate.return_value = stdout, stderr
    process.pid = 12345
    return process


def cleanup_result(returncode: int = 0, stderr: str = ""):
    return subprocess.CompletedProcess([], returncode, "", stderr)


class SparkEvaluationTests(unittest.TestCase):
    def test_local_docker_pins_runs_and_cleans_without_ssh(self):
        image_id = "sha256:" + "b" * 64
        runtime = SparkRuntime(host="local")
        inspected = subprocess.CompletedProcess([], 0, image_id + "\n", "")
        process = evaluation_process(worker_result("local source"))
        with patch("dream_rsi.remote.subprocess.run", side_effect=[inspected, cleanup_result()]) as run, \
             patch("dream_rsi.remote.subprocess.Popen", return_value=process) as popen:
            self.assertEqual(runtime.pin_image(), image_id)
            result = runtime.evaluate("local source")
        self.assertEqual(run.call_args_list[0].args[0],
                         ["docker", "image", "inspect", "--format", "{{.Id}}", "dream-rsi-spark:loop"])
        command = popen.call_args.args[0]
        self.assertEqual(command[:4], ["docker", "run", "--rm", "-i"])
        self.assertEqual(command[command.index("--network") + 1], "none")
        self.assertNotIn("--mount", command)
        self.assertIn(image_id, command)
        self.assertEqual(json.loads(process.communicate.call_args.args[0])["source"], "local source")
        name = command[command.index("--name") + 1]
        self.assertEqual(run.call_args_list[1].args[0], ["docker", "rm", "-f", name])
        self.assertTrue(result["valid"])

    def test_waiting_for_previous_evaluation_preserves_full_execution_timeout(self):
        runtime = SparkRuntime(timeout=180, evaluation_timeout=120)
        clock = {"now": 100.0}
        def wait_for_previous(*, timeout):
            self.assertEqual(timeout, 180)
            clock["now"] += 120.0  # Previous candidate uses two minutes of GPU time.
            return True
        runtime._gpu_lock = MagicMock()
        runtime._gpu_lock.acquire.side_effect = wait_for_previous
        process = evaluation_process(worker_result("queued candidate"))
        with patch("dream_rsi.remote.time.monotonic", side_effect=lambda: clock["now"]), \
             patch("dream_rsi.remote.subprocess.Popen", return_value=process), \
             patch("dream_rsi.remote.subprocess.run", return_value=cleanup_result()):
            runtime.evaluate("queued candidate")
        self.assertEqual(process.communicate.call_args.kwargs["timeout"], 180)
        runtime._gpu_lock.release.assert_called_once()

    def test_wait_for_gpu_lock_itself_remains_bounded(self):
        runtime = SparkRuntime()
        runtime._gpu_lock = MagicMock()
        runtime._gpu_lock.acquire.return_value = False
        with patch("dream_rsi.remote.subprocess.Popen") as popen:
            with self.assertRaisesRegex(RemoteRuntimeError, "waiting for this runtime's GPU evaluation lock"):
                runtime.evaluate("never launched")
        runtime._gpu_lock.acquire.assert_called_once_with(timeout=180)
        runtime._gpu_lock.release.assert_not_called()
        popen.assert_not_called()

    def test_source_goes_only_through_stdin_and_container_is_isolated(self):
        source = "// ' ; $(printf unsafe)\n__global__ void kernel() {}"
        process = evaluation_process(worker_result(source))
        with patch.dict(os.environ, {"PROVIDER_API_KEY": "secret"}), \
             patch("dream_rsi.remote.subprocess.Popen", return_value=process) as popen, \
             patch("dream_rsi.remote.subprocess.run", return_value=cleanup_result()) as run:
            result = SparkRuntime().evaluate(source)
        argv = popen.call_args.args[0]
        self.assertEqual(argv[:3], ["tailscale", "ssh", "spark"])
        docker = shlex.split(argv[3])
        self.assertNotIn(source, argv[3])
        self.assertEqual(docker[:4], ["docker", "run", "--rm", "-i"])
        self.assertEqual(docker[-3:], ["-m", "dream_rsi.remote_worker", "evaluate"])
        self.assertEqual(docker[docker.index("--network") + 1], "none")
        self.assertIn("--read-only", docker)
        self.assertIn("--gpus", docker)
        self.assertNotIn("--mount", docker)
        self.assertNotIn("--volume", docker)
        self.assertNotIn("-v", docker)
        self.assertNotIn("PROVIDER_API_KEY", popen.call_args.kwargs["env"])
        self.assertTrue(popen.call_args.kwargs["start_new_session"])
        request = json.loads(process.communicate.call_args.args[0])
        self.assertEqual(request, {"source": source, "nvcc": "nvcc", "arch": "sm_121", "repeats": 10, "timeout": 120})
        name = docker[docker.index("--name") + 1]
        self.assertEqual(shlex.split(run.call_args.args[0][3]), ["docker", "rm", "-f", name])
        self.assertTrue(result["valid"])
        self.assertEqual(result["metrics"]["remote"]["image"], "dream-rsi-spark:loop")

    def test_invalid_candidate_is_a_result_not_a_transport_failure(self):
        with patch("dream_rsi.remote.subprocess.Popen", return_value=evaluation_process(worker_result("bad", False))), \
             patch("dream_rsi.remote.subprocess.run", return_value=cleanup_result()):
            result = SparkRuntime().evaluate("bad")
        self.assertFalse(result["valid"])
        self.assertEqual(result["score"], 0)

    def test_nonzero_or_invalid_protocol_always_cleans_exact_container(self):
        cases = [(worker_result("kernel"), "worker failed", 1), ("{}", "", 0),
                 ("not JSON", "", 0), (worker_result("different source"), "", 0),
                 (worker_result("kernel") + " extra", "", 0)]
        names = set()
        for stdout, stderr, code in cases:
            with self.subTest(stdout=stdout), \
                 patch("dream_rsi.remote.subprocess.Popen", return_value=evaluation_process(stdout, stderr, code)) as popen, \
                 patch("dream_rsi.remote.subprocess.run", return_value=cleanup_result()) as run:
                with self.assertRaises(RemoteRuntimeError):
                    SparkRuntime().evaluate("kernel")
                docker = shlex.split(popen.call_args.args[0][3])
                name = docker[docker.index("--name") + 1]
                names.add(name)
                self.assertEqual(shlex.split(run.call_args.args[0][3]), ["docker", "rm", "-f", name])
        self.assertEqual(len(names), len(cases))

    def test_timeout_kills_local_process_group_and_removes_remote_container(self):
        process = evaluation_process("")
        process.communicate.side_effect = subprocess.TimeoutExpired("ssh", 180)
        with patch("dream_rsi.remote.subprocess.Popen", return_value=process), \
             patch("dream_rsi.remote.subprocess.run", return_value=cleanup_result()) as run, \
             patch("dream_rsi.remote.os.killpg") as kill:
            with self.assertRaisesRegex(RemoteRuntimeError, "transport failed"):
                SparkRuntime().evaluate("kernel")
        kill.assert_called_once_with(process.pid, signal.SIGKILL)
        self.assertEqual(shlex.split(run.call_args.args[0][3])[:3], ["docker", "rm", "-f"])

    def test_cleanup_failure_is_reported_and_releases_lock(self):
        runtime = SparkRuntime()
        with patch("dream_rsi.remote.subprocess.Popen", return_value=evaluation_process(worker_result("kernel"))), \
             patch("dream_rsi.remote.subprocess.run", return_value=cleanup_result(1, "Docker unavailable")):
            with self.assertRaisesRegex(RemoteRuntimeError, "could not remove container"):
                runtime.evaluate("kernel")
        self.assertTrue(runtime._gpu_lock.acquire(blocking=False))
        runtime._gpu_lock.release()

    def test_already_removed_container_counts_as_cleanup(self):
        with patch("dream_rsi.remote.subprocess.Popen", return_value=evaluation_process(worker_result("kernel"))), \
             patch("dream_rsi.remote.subprocess.run", return_value=cleanup_result(1, "Error: No such container: unique-name")):
            self.assertTrue(SparkRuntime().evaluate("kernel")["valid"])

    def test_protocol_rejects_nonfinite_duplicate_or_inconsistent_scores(self):
        base = json.loads(worker_result("kernel"))
        bad = []
        for score in (float("nan"), float("inf"), -1, True, 0, 10**1000):
            bad.append(json.dumps({**base, "score": score}))
        bad.append(worker_result("kernel").replace('"valid": true', '"valid": true, "valid": true'))
        bad.append(json.dumps({**base, "valid": False}))
        for stdout in bad:
            with self.subTest(stdout=stdout[:80]), \
                 patch("dream_rsi.remote.subprocess.Popen", return_value=evaluation_process(stdout)), \
                 patch("dream_rsi.remote.subprocess.run", return_value=cleanup_result()):
                with self.assertRaises(RemoteRuntimeError):
                    SparkRuntime().evaluate("kernel")

    def test_image_is_resolved_once_and_subsequent_runs_use_id(self):
        image_id = "sha256:" + "a" * 64
        inspected = subprocess.CompletedProcess([], 0, image_id + "\n", "")
        runtime = SparkRuntime()
        with patch("dream_rsi.remote.subprocess.run", side_effect=[inspected, cleanup_result()]) as run, \
             patch("dream_rsi.remote.subprocess.Popen", return_value=evaluation_process(worker_result("kernel"))) as popen:
            self.assertEqual(runtime.pin_image(), image_id)
            self.assertEqual(runtime.pin_image(), image_id)
            runtime.evaluate("kernel")
        self.assertEqual(run.call_count, 2)
        self.assertIn(image_id, shlex.split(popen.call_args.args[0][3]))

    def test_one_runtime_serializes_simultaneous_gpu_requests(self):
        runtime = SparkRuntime()
        entered = threading.Event()
        release = threading.Event()
        errors = []
        active = 0
        maximum = 0
        def communicate(request, timeout):
            nonlocal active, maximum
            active += 1
            maximum = max(maximum, active)
            entered.set()
            release.wait(2)
            source = json.loads(request)["source"]
            active -= 1
            return worker_result(source), ""
        def make_process(*args, **kwargs):
            process = evaluation_process("")
            process.communicate.side_effect = communicate
            return process
        def evaluate(source):
            try:
                runtime.evaluate(source)
            except BaseException as error:
                errors.append(error)
        with patch("dream_rsi.remote.subprocess.Popen", side_effect=make_process) as popen, \
             patch("dream_rsi.remote.subprocess.run", return_value=cleanup_result()):
            first = threading.Thread(target=evaluate, args=("first",))
            second = threading.Thread(target=evaluate, args=("second",))
            first.start()
            self.assertTrue(entered.wait(1))
            second.start()
            time.sleep(0.03)
            self.assertEqual(popen.call_count, 1)
            release.set()
            first.join(2)
            second.join(2)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(maximum, 1)


class PolicyTransportTests(unittest.TestCase):
    def test_ssh_255_is_transport_failure_at_initialization_or_decision(self):
        # Exercise real PolicySession EOF/error handling, but replace SSH with a
        # tiny local protocol process so this regression needs no Spark/network.
        real_popen = subprocess.Popen
        for phase in ("initialization", "decision"):
            for host, exit_code, expected_error in (("spark", 255, RemoteRuntimeError),
                                                    ("spark", 1, PolicyError),
                                                    ("local", 255, PolicyError), ("local", 1, PolicyError)):
                with self.subTest(host=host, phase=phase, exit_code=exit_code):
                    script = "import sys\n"
                    if phase == "decision":
                        script += "input()\nprint('{\"ready\": true}', flush=True)\ninput()\n"
                    script += f"sys.exit({exit_code})\n"
                    processes = []
                    commands = []
                    def local_process(argv, **kwargs):
                        commands.append(argv)
                        process = real_popen([sys.executable, "-u", "-c", script], **kwargs)
                        processes.append(process)
                        return process
                    with patch("dream_rsi.remote.subprocess.Popen", side_effect=local_process), \
                         patch("dream_rsi.remote.subprocess.run", return_value=cleanup_result()) as cleanup:
                        with self.assertRaises(expected_error):
                            with PolicySession(SparkRuntime(host=host), Policy("trusted fixture", ""), timeout=2) as session:
                                session.select({"nodes": []})
                    docker = commands[0] if host == "local" else shlex.split(commands[0][3])
                    name = docker[docker.index("--name") + 1]
                    cleanup_command = cleanup.call_args.args[0]
                    if host != "local":
                        cleanup_command = shlex.split(cleanup_command[3])
                    self.assertEqual(cleanup_command, ["docker", "rm", "-f", name])
                    self.assertEqual(processes[0].returncode, exit_code)
                    self.assertTrue(processes[0].stdin.closed)
                    self.assertTrue(processes[0].stdout.closed)

    def test_policy_has_text_pipes_no_gpu_no_mounts_and_exact_cleanup(self):
        process = MagicMock()
        process.stdin = io.StringIO()
        process.stdout = io.StringIO('{"action":{"kind":"stop"}}\n')
        process.wait.return_value = 0
        with patch("dream_rsi.remote.subprocess.Popen", return_value=process) as popen, \
             patch("dream_rsi.remote.subprocess.run", return_value=cleanup_result()) as run:
            with SparkRuntime().policy_process() as child:
                self.assertIs(child, process)
                child.stdin.write(json.dumps({"source": "def policy(x): return x"}) + "\n")
                self.assertIn("action", child.stdout.readline())
        docker = shlex.split(popen.call_args.args[0][3])
        self.assertNotIn("--gpus", docker)
        self.assertEqual(docker[docker.index("--runtime") + 1], "runc")
        self.assertIn("NVIDIA_VISIBLE_DEVICES=void", docker)
        self.assertNotIn("--mount", docker)
        self.assertNotIn("-v", docker)
        self.assertEqual(docker[-3:], ["-m", "dream_rsi.remote_worker", "policy"])
        self.assertEqual(popen.call_args.kwargs["stdin"], subprocess.PIPE)
        self.assertEqual(popen.call_args.kwargs["stdout"], subprocess.PIPE)
        self.assertTrue(popen.call_args.kwargs["text"])
        self.assertTrue(popen.call_args.kwargs["start_new_session"])
        name = docker[docker.index("--name") + 1]
        self.assertEqual(shlex.split(run.call_args.args[0][3]), ["docker", "rm", "-f", name])
        self.assertTrue(process.stdin.closed)
        self.assertTrue(process.stdout.closed)

    def test_policy_exception_and_stuck_child_are_cleaned(self):
        process = MagicMock()
        process.stdin = io.StringIO()
        process.stdout = io.StringIO()
        process.pid = 54321
        process.wait.side_effect = [subprocess.TimeoutExpired("ssh", 2), 0]
        with patch("dream_rsi.remote.subprocess.Popen", return_value=process), \
             patch("dream_rsi.remote.subprocess.run", return_value=cleanup_result()) as run, \
             patch("dream_rsi.remote.os.killpg") as kill:
            with self.assertRaisesRegex(ValueError, "policy response failed"):
                with SparkRuntime().policy_process():
                    raise ValueError("policy response failed")
        kill.assert_called_once_with(process.pid, signal.SIGKILL)
        self.assertEqual(run.call_count, 1)


if __name__ == "__main__":
    unittest.main()
