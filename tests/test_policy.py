"""S07: episode persistence/reset and bounded generated-policy execution."""

from contextlib import contextmanager
from dataclasses import FrozenInstanceError
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from dream_rsi.policy import LocalTestRuntime, Policy, PolicyError, PolicySession
from dream_rsi.remote_worker import main as worker_main


class ScriptRuntime:
    """Trusted deliberately broken workers for wire-protocol regression tests."""

    def __init__(self, script):
        self.script = script
        self.process = None

    @contextmanager
    def policy_process(self):
        with tempfile.TemporaryFile() as stderr:
            self.process = subprocess.Popen([sys.executable, "-I", "-u", "-c", self.script],
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=stderr, text=True, start_new_session=True)
            try:
                yield self.process
            finally:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait(timeout=2)
                self.process.stdin.close()
                self.process.stdout.close()


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.runtime = LocalTestRuntime()

    def test_policy_is_frozen_and_content_addressed(self):
        policy = Policy("example", "def select(o): return []\n")
        self.assertEqual(policy.sha256, hashlib.sha256(policy.source.encode()).hexdigest())
        self.assertEqual(policy.sha256, Policy("renamed", policy.source).sha256)
        with self.assertRaises(FrozenInstanceError):
            policy.source = "changed"

    def test_state_persists_between_decisions_and_resets_between_episodes(self):
        policy = Policy("counter", "calls = 0\ndef select(o):\n global calls\n calls += 1\n return [o['prefix'] + str(calls)]\n")
        with PolicySession(self.runtime, policy) as session:
            self.assertEqual(session.select({"prefix": "a"}), ["a1"])
            self.assertEqual(session.select({"prefix": "b"}), ["b2"])
        with PolicySession(self.runtime, policy) as session:
            self.assertEqual(session.select({"prefix": "a"}), ["a1"])

    def test_print_and_fd_writes_do_not_corrupt_protocol(self):
        policy = Policy("output", "import os\nprint('initialization')\nos.write(1, b'raw startup\\n')\ndef select(o):\n print('decision')\n os.write(1, b'raw decision\\n')\n return ['root']\n")
        with PolicySession(self.runtime, policy) as session:
            self.assertEqual(session.select({}), ["root"])
            self.assertEqual(session.select({}), ["root"])

    def test_initialization_failures_are_policy_errors(self):
        for source, expected in [("bad ! syntax", "SyntaxError"),
                                 ("x = 1", "select"),
                                 ("raise RuntimeError('broken')", "broken"),
                                 ("raise SystemExit(7)", "SystemExit")]:
            with self.subTest(source=source), self.assertRaisesRegex(PolicyError, expected):
                with PolicySession(self.runtime, Policy("bad", source)):
                    self.fail("broken policy initialized")

    def test_selection_exception_and_wrong_action_are_policy_errors(self):
        for expression, expected in [("1 / 0", "ZeroDivisionError"), ("'root'", "list"),
                                     ("[1]", "list"), ("None", "list")]:
            with self.subTest(expression=expression):
                with PolicySession(self.runtime, Policy("bad", "def select(o): return " + expression)) as session:
                    with self.assertRaisesRegex(PolicyError, expected):
                        session.select({})

    def test_empty_action_is_valid(self):
        with PolicySession(self.runtime, Policy("stop", "def select(o): return []")) as session:
            self.assertEqual(session.select({}), [])

    def test_startup_and_selection_have_deadlines(self):
        for source, during_selection in [("while True: pass", False),
                                         ("import time\ndef select(o): time.sleep(10)", True)]:
            start = time.monotonic()
            with self.subTest(source=source), self.assertRaisesRegex(PolicyError, "timed out"):
                with PolicySession(self.runtime, Policy("stall", source), timeout=0.3) as session:
                    self.assertTrue(during_selection)
                    session.select({})
            self.assertLess(time.monotonic() - start, 2)

    def test_partial_response_cannot_defeat_deadline(self):
        runtime = ScriptRuntime("import sys, time\nsys.stdin.readline()\nsys.stdout.write('{\"ready\":')\nsys.stdout.flush()\ntime.sleep(10)")
        start = time.monotonic()
        with self.assertRaisesRegex(PolicyError, "timed out"):
            with PolicySession(runtime, Policy("unused", ""), timeout=0.3):
                pass
        self.assertLess(time.monotonic() - start, 2)
        self.assertIsNotNone(runtime.process.returncode)

    def test_worker_that_stops_reading_cannot_block_request_write(self):
        runtime = ScriptRuntime("import sys, time\nsys.stdin.readline()\nprint('{\"ready\":true}', flush=True)\ntime.sleep(10)")
        with PolicySession(runtime, Policy("unused", ""), timeout=0.3) as session:
            start = time.monotonic()
            with self.assertRaisesRegex(PolicyError, "timed out"):
                session.select({"large": "a" * (2 * 1024 * 1024)})
            self.assertLess(time.monotonic() - start, 2)

    def test_response_size_is_bounded(self):
        with PolicySession(self.runtime, Policy("huge", "def select(o): return ['a' * (1024 * 1024)]")) as session:
            with self.assertRaisesRegex(PolicyError, "one MiB"):
                session.select({})

    def test_invalid_protocol_responses(self):
        for response in ["not JSON", "[]", '{"ready":1}', '{"ready":true,"ready":false}',
                         '{"ready":true}\n{"action":[]}']:
            runtime = ScriptRuntime("import sys\nsys.stdin.readline()\nprint(" + repr(response) + ", flush=True)\n")
            with self.subTest(response=response), self.assertRaises(PolicyError):
                with PolicySession(runtime, Policy("unused", "")):
                    pass

    def test_process_exit_is_a_policy_error(self):
        with self.assertRaisesRegex(PolicyError, "closed its output|pipe failed"):
            with PolicySession(ScriptRuntime("pass"), Policy("unused", "")):
                pass

    def test_infrastructure_errors_keep_their_type(self):
        class TransportFailure(RuntimeError):
            pass

        class BrokenRuntime:
            @contextmanager
            def policy_process(self):
                raise TransportFailure("SSH failed")
                yield

        with self.assertRaises(TransportFailure):
            with PolicySession(BrokenRuntime(), Policy("unused", "")):
                pass

    def test_local_fixture_directory_and_process_are_cleaned(self):
        with self.runtime.policy_process() as process:
            # Inspect a fixture's cwd through a trusted policy response.
            process.stdin.write('{"source":"import os\\ndef select(o): return [os.getcwd()]"}\n')
            process.stdin.flush()
            self.assertEqual(process.stdout.readline().strip(), '{"ready": true}')
            process.stdin.write('{"observation":{}}\n')
            process.stdin.flush()
            directory = Path(json.loads(process.stdout.readline())["action"][0])
            self.assertTrue(directory.is_dir())
        self.assertIsNotNone(process.returncode)
        self.assertFalse(directory.exists())


class EvaluationWorkerTests(unittest.TestCase):
    def test_evaluate_passes_configuration_and_returns_result(self):
        result = {"valid": False, "score": 0, "metrics": {}, "diagnostics": "compile error"}
        with patch("dream_rsi.remote_worker.CudaEvaluator") as evaluator:
            evaluator.return_value.evaluate.return_value = result
            with patch("sys.stdin", io.StringIO('{"source":"code","nvcc":"nvcc","arch":"sm_121","repeats":10,"timeout":120}')):
                with patch("sys.stdout", new_callable=io.StringIO) as stdout:
                    worker_main(["evaluate"])
            evaluator.assert_called_once_with(nvcc="nvcc", arch="sm_121", repeats=10, timeout=120)
            evaluator.return_value.evaluate.assert_called_once_with("code")
            self.assertEqual(json.loads(stdout.getvalue()), result)

    def test_evaluator_infrastructure_error_is_not_an_invalid_candidate(self):
        with patch("dream_rsi.remote_worker.CudaEvaluator", side_effect=FileNotFoundError("nvcc")):
            with patch("sys.stdin", io.StringIO('{"source":"code"}')):
                with self.assertRaises(FileNotFoundError):
                    worker_main(["evaluate"])


if __name__ == "__main__":
    unittest.main()
