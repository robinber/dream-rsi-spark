"""Protocol/lifecycle tests run everywhere; actual CUDA tests need nvcc and a GPU."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from dream_rsi import gpu


def payload(repeats: int = 3) -> dict:
    return {
        "schema_version": 2,
        "timing_scope": "synchronized_host_launch_latency",
        "correctness_cases": 60,
        "device": {"name": "Protocol-test GPU", "compute_capability": "12.1",
                   "sm_count": 48, "total_memory_bytes": 128 * 1024**3,
                   "driver_version": 13000, "runtime_version": 13000},
        "timings": [{"n": n, "samples": repeats, "min_ms": value / 2,
                     "median_ms": value, "max_ms": value * 2,
                     "event_min_ms": value / 4, "event_median_ms": value / 3,
                     "event_max_ms": value / 2}
                    for n, value in zip((65537, 1048583, 8388609), (0.01, 0.1, 1.0))],
    }


def completed(stdout: str = "", stderr: str = "", returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


class ProtocolTests(unittest.TestCase):
    def test_score_is_reciprocal_geometric_mean_milliseconds(self):
        score, metrics = gpu._parse_result(json.dumps(payload()), 3)
        self.assertAlmostEqual(score, 10.0)
        self.assertAlmostEqual(metrics["geometric_mean_ms"], 0.1)
        self.assertEqual(metrics["score_units"], "1/ms")
        self.assertEqual(metrics["backend"], "cuda")
        self.assertEqual(metrics["timing_scope"], "synchronized_host_launch_latency")

    def test_events_are_diagnostics_and_never_determine_score(self):
        data = payload()
        for row in data["timings"]:
            row.update(event_min_ms=0.0, event_median_ms=0.0, event_max_ms=0.0)
        score, metrics = gpu._parse_result(json.dumps(data), 3)
        self.assertAlmostEqual(score, 10.0)
        self.assertEqual(metrics["timings"][0]["event_median_ms"], 0)

    def test_rejects_legacy_timing_scope_and_invalid_event_diagnostics(self):
        bad_payloads = []
        for value in ("cuda_event", "", None):
            data = payload()
            data["timing_scope"] = value
            bad_payloads.append(data)
        data = payload()
        data["schema_version"] = 1
        bad_payloads.append(data)
        for value in (-1, float("nan"), True, "0.1"):
            data = payload()
            data["timings"][0]["event_median_ms"] = value
            bad_payloads.append(data)
        data = payload()
        data["timings"][0]["event_min_ms"] = 10
        bad_payloads.append(data)
        for data in bad_payloads:
            with self.subTest(data=data), self.assertRaises(ValueError):
                gpu._parse_result(json.dumps(data), 3)

    def test_rejects_incomplete_or_extra_output(self):
        valid = json.dumps(payload())
        for text in ("", "{}", "[]", "null", valid[:-1], "debug\n" + valid,
                     valid + "\n" + valid, valid + " trailing"):
            with self.subTest(text=text[:30]), self.assertRaises(ValueError):
                gpu._parse_result(text, 3)

    def test_rejects_nonfinite_zero_negative_boolean_and_huge_timing(self):
        for bad in (float("nan"), float("inf"), -float("inf"), 0, -1, True,
                    "0.1", None, 10**1000):
            data = payload()
            data["timings"][0]["median_ms"] = bad
            with self.subTest(value=str(bad)[:30]), self.assertRaises(ValueError):
                gpu._parse_result(json.dumps(data), 3)

    def test_rejects_missing_checks_device_or_workload(self):
        bad_payloads = []
        for field in ("correctness_cases", "device", "timings", "schema_version"):
            data = payload()
            del data[field]
            bad_payloads.append(data)
        data = payload()
        data["correctness_cases"] = 59
        bad_payloads.append(data)
        data = payload()
        data["device"]["sm_count"] = 0
        bad_payloads.append(data)
        data = payload()
        data["device"]["name"] = ""
        bad_payloads.append(data)
        data = payload()
        data["timings"].pop()
        bad_payloads.append(data)
        data = payload()
        data["timings"][0]["n"] = 65536
        bad_payloads.append(data)
        data = payload()
        data["timings"][1]["samples"] = 2
        bad_payloads.append(data)
        data = payload()
        data["timings"][1]["min_ms"] = 2
        bad_payloads.append(data)
        for data in bad_payloads:
            with self.subTest(data=data), self.assertRaises(ValueError):
                gpu._parse_result(json.dumps(data), 3)

    def test_rejects_duplicate_keys_and_provenance_overwrite(self):
        valid = json.dumps(payload())
        duplicate = valid.replace('"schema_version": 2', '"schema_version": 2, "schema_version": 2')
        forged = payload()
        forged["source_sha256"] = "fabricated"
        for data in (duplicate, json.dumps(forged)):
            with self.assertRaises(ValueError):
                gpu._parse_result(data, 3)

    def test_rejects_oversized_and_excessively_nested_json(self):
        for data in (" " * (gpu._OUTPUT_LIMIT + 1), "[" * 2000 + "0" + "]" * 2000):
            with self.assertRaises(ValueError):
                gpu._parse_result(data, 3)


class EvaluationLifecycleTests(unittest.TestCase):
    def test_missing_compiler_never_uses_cpu_fallback(self):
        with patch.object(gpu.shutil, "which", return_value=None):
            result = gpu.CudaEvaluator().evaluate(gpu.seed_source())
        self.assertFalse(result["valid"])
        self.assertEqual(result["score"], 0)
        self.assertIn("no CPU fallback", result["diagnostics"])
        self.assertNotIn("timings", result["metrics"])

    def test_success_captures_hashes_compiler_flags_and_cleans_build_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            build_root = Path(temporary)
            observed = []
            def run(command, directory, deadline):
                observed.append(copy.deepcopy(command))
                if "--version" in command:
                    return completed("nvcc test fixture")
                if "harness.cu" in command:
                    self.assertEqual((directory / "candidate.cuh").read_text(), gpu.seed_source())
                    self.assertIn("double reference", (directory / "harness.cu").read_text())
                    return completed()
                return completed(json.dumps(payload()))
            with patch.object(gpu.shutil, "which", return_value="/test/nvcc"), \
                 patch.object(gpu, "_run_command", side_effect=run):
                result = gpu.CudaEvaluator(build_root=build_root, repeats=3).evaluate(gpu.seed_source())
            self.assertEqual(list(build_root.iterdir()), [])
        self.assertTrue(result["valid"], result["diagnostics"])
        self.assertAlmostEqual(result["score"], 10)
        self.assertEqual(result["metrics"]["source_sha256"], hashlib.sha256(gpu.seed_source().encode()).hexdigest())
        self.assertEqual(result["metrics"]["compiler_version"], "nvcc test fixture")
        self.assertEqual(result["metrics"]["compile_flags"], ["-O3", "-std=c++17", "-arch=native"])
        self.assertEqual(len(observed), 3)

    def test_compile_failure_nonzero_benchmark_and_timeout_remain_invalid(self):
        scenarios = [
            [completed("nvcc"), completed(stderr="invalid CUDA", returncode=1)],
            [completed("nvcc"), completed(), completed(json.dumps(payload()), "bad kernel", 1)],
            [completed("nvcc"), completed(), completed("not JSON")],
            [completed("nvcc"), TimeoutError("deadline exceeded")],
        ]
        for commands in scenarios:
            with self.subTest(commands=commands), tempfile.TemporaryDirectory() as temporary:
                with patch.object(gpu.shutil, "which", return_value="/test/nvcc"), \
                     patch.object(gpu, "_run_command", side_effect=commands):
                    result = gpu.CudaEvaluator(build_root=Path(temporary), repeats=3).evaluate(gpu.seed_source())
                self.assertFalse(result["valid"])
                self.assertEqual(result["score"], 0)
                self.assertTrue(result["diagnostics"])
                self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_candidate_does_not_inherit_orchestrator_secrets(self):
        with patch.dict(os.environ, {"PROVIDER_API_KEY": "test-secret", "CUDA_VISIBLE_DEVICES": "0"}):
            environment = gpu._child_environment(Path("/tmp/test-build"))
        self.assertNotIn("PROVIDER_API_KEY", environment)
        self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(environment["HOME"], "/tmp/test-build")

    def test_process_timeout_reaps_child(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(TimeoutError):
                gpu._run_command([sys.executable, "-c", "import time; time.sleep(30)"],
                                 Path(temporary), time.monotonic() + 0.1)

    def test_process_output_limit_rejects_noisy_candidate(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "256 KiB"):
                gpu._run_command([sys.executable, "-c", "print('x' * 300000)"],
                                 Path(temporary), time.monotonic() + 5)

    def test_gpu_lock_times_out_instead_of_overlapping(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(gpu, "_LOCK_PATH", Path(temporary) / "gpu.lock"):
                with gpu._gpu_lock(time.monotonic() + 1):
                    with self.assertRaisesRegex(TimeoutError, "GPU evaluator lock"):
                        with gpu._gpu_lock(time.monotonic() + 0.05):
                            self.fail("a concurrent GPU benchmark acquired the lock")

    def test_variant_parameters_reject_invalid_launch_shapes(self):
        for block, items in ((0, 1), (127, 1), (2048, 1), (True, 1), (256, 0), (256, 3)):
            with self.subTest(block=block, items=items), self.assertRaises(ValueError):
                gpu.variant_source(block, items)


_NVCC = shutil.which(os.environ.get("NVCC", "nvcc"))


@unittest.skipUnless(_NVCC, "nvcc is unavailable; no GPU result is simulated")
class CudaIntegrationTests(unittest.TestCase):
    """When nvcc exists, missing/unusable GPU is a FAILURE, not a silent skip."""

    def evaluator(self):
        return gpu.CudaEvaluator(nvcc=_NVCC, repeats=3, timeout=180)

    def test_seed_and_parallel_variant_pass_real_cuda_harness(self):
        for name, source in (("seed", gpu.seed_source()), ("parallel", gpu.variant_source(256, 4))):
            with self.subTest(kernel=name):
                result = self.evaluator().evaluate(source)
                self.assertTrue(result["valid"], result["diagnostics"])
                self.assertGreater(result["score"], 0)
                self.assertTrue(math.isfinite(result["score"]))
                self.assertEqual(result["metrics"]["correctness_cases"], 60)
                self.assertEqual(len(result["metrics"]["timings"]), 3)

    def test_noop_wrong_answer_and_output_overwrite_are_rejected(self):
        no_op = """
#include <cuda_runtime.h>
#include <cstddef>
inline cudaError_t dream_launch(const float*, float*, size_t, cudaStream_t) {
    return cudaSuccess;
}
"""
        wrong = no_op.replace("const float*, float*, size_t, cudaStream_t",
                              "const float*, float* out, size_t, cudaStream_t stream")
        wrong = wrong.replace("return cudaSuccess;", "return cudaMemsetAsync(out, 0, sizeof(float), stream);")
        overwrite = gpu.seed_source().replace("output[0] = partial[0];", "{ output[0] = partial[0]; output[1] = 0; }")
        for name, source in (("noop", no_op), ("wrong", wrong), ("overwrite", overwrite)):
            with self.subTest(kernel=name):
                result = self.evaluator().evaluate(source)
                self.assertFalse(result["valid"])
                self.assertEqual(result["score"], 0)
                self.assertIn("CUDA benchmark failed", result["diagnostics"])

    def test_offstream_work_is_included_in_primary_launch_latency(self):
        # A controlled five-millisecond device delay makes an empty-stream timing
        # impossible to mistake for the primary score. This asserts a workload
        # lower bound, not a hardware-dependent performance ratio.
        source = gpu.seed_source().replace("__shared__ float partial[256];", """
    if (threadIdx.x == 0) {
        unsigned long long started, now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(started));
        do {
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        } while (now - started < 5000000ULL);
    }
    __syncthreads();
    __shared__ float partial[256];
""")
        source = source.replace("dream_seed_reduce<<<1, 256, 0, stream>>>", """
    static cudaStream_t offstream = nullptr;
    if (!offstream) {
        const cudaError_t error = cudaStreamCreateWithFlags(&offstream, cudaStreamNonBlocking);
        if (error != cudaSuccess) return error;
    }
    dream_seed_reduce<<<1, 256, 0, offstream>>>""")
        result = self.evaluator().evaluate(source)
        self.assertTrue(result["valid"], result["diagnostics"])
        self.assertEqual(result["metrics"]["timing_scope"], "synchronized_host_launch_latency")
        for row in result["metrics"]["timings"]:
            # One millisecond margin is generous for cross-clock quantization.
            self.assertGreaterEqual(row["min_ms"], 4.0)
            self.assertGreaterEqual(row["event_median_ms"], 0.0)
        expected = 1 / math.exp(sum(math.log(row["median_ms"]) for row in result["metrics"]["timings"]) / 3)
        self.assertAlmostEqual(result["score"], expected)


if __name__ == "__main__":
    unittest.main()
