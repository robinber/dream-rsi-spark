import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dream_rsi.cli import benchmark, main


class StubEvaluator:
    def evaluate(self, source):
        if source == "this is not valid CUDA;":
            return {"valid": False, "score": 0, "metrics": {}, "diagnostics": "CUDA compilation failed"}
        if "output[0] = -1.0f;" in source:
            return {"valid": False, "score": 0, "metrics": {}, "diagnostics": "incorrect sum"}
        if "output[1] = 42.0f;" in source:
            return {"valid": False, "score": 0, "metrics": {}, "diagnostics": "sentinel overwritten"}
        return {"valid": True, "score": 1, "diagnostics": "", "metrics": {
            "timings": [{"n": 100, "median_ms": 2 if "dream_seed_reduce" in source else 1}]}}


class BenchmarkReportTests(unittest.TestCase):
    def run_report(self, evaluator):
        with contextlib.redirect_stderr(io.StringIO()):
            return benchmark(evaluator)

    def test_known_failures_must_be_rejected_for_the_expected_reason(self):
        result = self.run_report(StubEvaluator())
        self.assertTrue(result["passed"])
        self.assertEqual(result["comparison"][0]["seed_over_parallel"], 2)
        self.assertEqual(result["agent_calls"], 0)

    def test_missing_compiler_cannot_pass_negative_tests(self):
        class MissingCompiler:
            def evaluate(self, source):
                return {"valid": False, "score": 0, "metrics": {}, "diagnostics": "compiler not found"}
        result = self.run_report(MissingCompiler())
        self.assertFalse(result["passed"])
        self.assertTrue(all(not item["passed"] for item in result["negative_checks"].values()))
        self.assertEqual(result["comparison"], [])

    def test_accepting_bad_candidates_fails_the_milestone(self):
        class AcceptAnything(StubEvaluator):
            def evaluate(self, source):
                return super().evaluate("dream_seed_reduce")
        self.assertFalse(self.run_report(AcceptAnything())["passed"])


class RunArgumentTests(unittest.TestCase):
    def test_default_and_explicit_agent_timeouts_reach_the_model_adapter(self):
        # Trusted mocks only: this CLI check never contacts Spark or a model.
        for option, expected in [([], 1800), (["--agent-timeout", "2400"], 2400)]:
            with self.subTest(option=option), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "run"
                with patch("dream_rsi.remote.SparkRuntime") as runtime:
                    with patch("dream_rsi.agents.QwenAgent") as agent:
                        with patch("dream_rsi.run.execute", return_value={"status": "complete", "comparisons": []}) as execute:
                            with contextlib.redirect_stdout(io.StringIO()):
                                status = main(["run", "--output", str(output), *option])
                self.assertEqual(status, 0)
                agent.assert_called_once_with(base_url="http://127.0.0.1:18000/v1",
                                              model="Qwen/Qwen3.8-27B-FP8",
                                              log_dir=output / "agent_calls", timeout=expected)
                runtime.return_value.pin_image.assert_called_once_with()
                self.assertIs(execute.call_args.args[4], agent.return_value)
                self.assertEqual(execute.call_args.args[2].policy_timeout, 30)


if __name__ == "__main__":
    unittest.main()
