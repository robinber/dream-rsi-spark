"""Real CUDA evaluation of sum-of-squares candidates, without CPU fallback.

Candidate interface (provided by a complete CUDA header)::

    cudaError_t dream_launch(const float* input, float* output, size_t n,
                            cudaStream_t stream);

The function must enqueue its work on the supplied stream, overwrite output[0],
leave input and surrounding output memory unchanged, and support n == 0.
The frozen harness uses a double CPU reference, |error| <= 1e-6 + 5e-4*|ref|,
60 correctness cases, output sentinels and ten warmups. Primary latency uses a
host steady clock around CUDA-event recording, candidate launch and device-wide
synchronization. It includes CPU launch/synchronization/event overhead, excludes
harness allocation, input transfers, output reset and validation, and includes
accidental offstream work. CUDA-event timings are diagnostics only.
Score is 1 / geometric_mean(primary median_ms), in 1/ms: higher is better.
It is NOT a speedup versus the seed and must be compared on the same GPU.

This compiles and executes arbitrary candidate code. It is not a sandbox and
cannot establish correctness of adversarial code that tampers with the harness.
Use a disposable GPU container with no credentials or valuable host mounts.
The file lock serializes evaluators sharing this filesystem; it does not reserve
the GPU against unrelated workloads or containers with separate /tmp mounts.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import tempfile
import time
from typing import Any, Iterator


_KERNELS = Path(__file__).with_name("kernels")
_TIMING_SIZES = (65537, 1048583, 8388609)
_CORRECTNESS_CASES = 60
_OUTPUT_LIMIT = 256 * 1024
_LOCK_PATH = Path(tempfile.gettempdir()) / "dream-rsi-cuda-evaluator.lock"


def seed_source() -> str:
    """Return the complete, intentionally simple single-block baseline header."""
    return (_KERNELS / "seed.cuh").read_text(encoding="utf-8")


def variant_source(block_size: int, items_per_thread: int) -> str:
    """Return a trusted parallel-reduction candidate for offline smoke runs."""
    if type(block_size) is not int or block_size not in (32, 64, 128, 256, 512, 1024):
        raise ValueError("block_size must be a power of two from 32 to 1024")
    if type(items_per_thread) is not int or items_per_thread not in (1, 2, 4, 8, 16):
        raise ValueError("items_per_thread must be one of 1, 2, 4, 8, 16")
    return ((_KERNELS / "variant.cuh.in").read_text(encoding="utf-8")
            .replace("@BLOCK@", str(block_size))
            .replace("@ITEMS@", str(items_per_thread)))


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _finite_number(value: Any, field: str, *, allow_zero: bool = False) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{field} must be a finite positive number")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{field} is out of range") from error
    if not math.isfinite(number) or number < 0 or (number == 0 and not allow_zero):
        raise ValueError(f"{field} must be a finite positive number")
    return number


def _parse_result(stdout: str, repeats: int) -> tuple[float, dict[str, Any]]:
    """Validate the entire benchmark protocol; partial/extra output is invalid."""
    if len(stdout) > _OUTPUT_LIMIT:
        raise ValueError("benchmark output is too large")
    try:
        data = json.loads(stdout, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
    except RecursionError as error:
        raise ValueError("benchmark JSON is excessively nested") from error
    if not isinstance(data, dict):
        raise ValueError("benchmark must return one JSON object")
    if set(data) != {"schema_version", "timing_scope", "correctness_cases", "device", "timings"}:
        raise ValueError("unexpected or missing benchmark fields")
    if type(data.get("schema_version")) is not int or data["schema_version"] != 2:
        raise ValueError("unsupported benchmark schema")
    if data["timing_scope"] != "synchronized_host_launch_latency":
        raise ValueError("unsupported primary timing scope")
    if type(data.get("correctness_cases")) is not int or data["correctness_cases"] != _CORRECTNESS_CASES:
        raise ValueError("incomplete correctness suite")
    device = data.get("device")
    if not isinstance(device, dict):
        raise ValueError("missing CUDA device metadata")
    if set(device) != {"name", "compute_capability", "sm_count", "total_memory_bytes", "driver_version", "runtime_version"}:
        raise ValueError("unexpected or missing CUDA device fields")
    for key in ("name", "compute_capability"):
        if not isinstance(device.get(key), str) or not device[key].strip():
            raise ValueError(f"missing device.{key}")
    for key in ("sm_count", "total_memory_bytes", "driver_version", "runtime_version"):
        if type(device.get(key)) is not int or device[key] <= 0:
            raise ValueError(f"invalid device.{key}")
    timings = data.get("timings")
    if not isinstance(timings, list) or len(timings) != len(_TIMING_SIZES):
        raise ValueError("missing benchmark workloads")
    medians = []
    for row, expected_n in zip(timings, _TIMING_SIZES):
        if not isinstance(row, dict) or type(row.get("n")) is not int or row["n"] != expected_n:
            raise ValueError("unexpected benchmark workload")
        if set(row) != {"n", "samples", "min_ms", "median_ms", "max_ms",
                        "event_min_ms", "event_median_ms", "event_max_ms"}:
            raise ValueError("unexpected or missing timing fields")
        if type(row.get("samples")) is not int or row["samples"] != repeats:
            raise ValueError("incorrect timing sample count")
        lo = _finite_number(row.get("min_ms"), "min_ms")
        median = _finite_number(row.get("median_ms"), "median_ms")
        hi = _finite_number(row.get("max_ms"), "max_ms")
        if not lo <= median <= hi:
            raise ValueError("inconsistent timing quantiles")
        medians.append(median)
        event_values = [_finite_number(row.get(field), field, allow_zero=True)
                        for field in ("event_min_ms", "event_median_ms", "event_max_ms")]
        if not event_values[0] <= event_values[1] <= event_values[2]:
            raise ValueError("inconsistent CUDA-event timing quantiles")
    geometric_ms = math.exp(sum(math.log(value) for value in medians) / len(medians))
    score = 1.0 / geometric_ms
    if not math.isfinite(score) or score <= 0:
        raise ValueError("invalid aggregate score")
    data.update({"geometric_mean_ms": geometric_ms, "score_units": "1/ms",
                 "absolute_tolerance": 1e-6, "relative_tolerance": 5e-4,
                 "warmups": 10, "backend": "cuda",
                 "timing_clock": "std::chrono::steady_clock",
                 "timing_includes": ["candidate host launch", "CUDA-event recording", "device synchronization"],
                 "timing_excludes": ["harness allocation", "input transfer", "output reset", "correctness validation"],
                 "event_timing_scope": "supplied CUDA stream only; diagnostic, not scored"})
    return score, data


@contextmanager
def _gpu_lock(deadline: float) -> Iterator[None]:
    # flock is available on the Linux GPU host and macOS orchestration host.
    import fcntl
    with _LOCK_PATH.open("a") as lock:
        while True:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("timed out waiting for the GPU evaluator lock")
                time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _child_environment(directory: Path) -> dict[str, str]:
    # The candidate must not inherit provider API keys from the orchestrator.
    keys = ("PATH", "LD_LIBRARY_PATH", "LIBRARY_PATH", "CPATH", "CPLUS_INCLUDE_PATH",
            "CUDA_HOME", "CUDA_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES",
            "NVIDIA_DRIVER_CAPABILITIES", "SYSTEMROOT")
    environment = {key: os.environ[key] for key in keys if key in os.environ}
    environment.update({"HOME": str(directory), "TMPDIR": str(directory),
                        "LANG": "C", "LC_ALL": "C"})
    return environment


def _run_command(command: list[str], directory: Path, deadline: float) -> subprocess.CompletedProcess[str]:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("CUDA evaluation timeout exceeded")
    # File-backed output keeps noisy candidates from consuming unbounded RAM.
    with tempfile.TemporaryFile(dir=directory) as stdout, tempfile.TemporaryFile(dir=directory) as stderr:
        process = subprocess.Popen(command, cwd=directory, env=_child_environment(directory),
                                   stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                   start_new_session=True)
        try:
            while True:
                if any(os.fstat(stream.fileno()).st_size > _OUTPUT_LIMIT for stream in (stdout, stderr)):
                    raise ValueError("compiler or benchmark output exceeded 256 KiB")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("CUDA evaluation timeout exceeded")
                try:
                    process.wait(timeout=min(remaining, 0.05))
                    break
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
        # Also terminate any children left running after the main process exits.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        outputs = []
        for stream in (stdout, stderr):
            stream.seek(0)
            raw = stream.read(_OUTPUT_LIMIT + 1)
            if len(raw) > _OUTPUT_LIMIT:
                raise ValueError("compiler or benchmark output exceeded 256 KiB")
            outputs.append(raw.decode("utf-8", errors="strict"))
    return subprocess.CompletedProcess(command, process.returncode, outputs[0], outputs[1])


class CudaEvaluator:
    def __init__(self, build_root: Path | None = None, nvcc: str = "nvcc",
                 arch: str = "native", timeout: float = 120, repeats: int = 30):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        if type(repeats) is not int or not 3 <= repeats <= 10000:
            raise ValueError("repeats must be an integer from 3 to 10000")
        if not isinstance(arch, str) or not arch or any(c.isspace() for c in arch):
            raise ValueError("arch must be one nvcc architecture value, e.g. native or sm_121")
        self.build_root = Path(build_root).resolve() if build_root is not None else None
        self.nvcc = nvcc
        self.arch = arch
        self.timeout = float(timeout)
        self.repeats = repeats

    def evaluate(self, source: str) -> dict[str, Any]:
        """Compile, check and measure one candidate, returning invalid on failure."""
        if not isinstance(source, str):
            raise TypeError("candidate source must be a string")
        started = time.monotonic()
        harness = (_KERNELS / "harness.cu").read_text(encoding="utf-8")
        metadata: dict[str, Any] = {
            "backend": "cuda", "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "harness_sha256": hashlib.sha256(harness.encode()).hexdigest(),
            "architecture": self.arch, "repeats": self.repeats,
            "score_units": "1/ms", "input_seed": secrets.randbits(63),
        }
        result: dict[str, Any] = {"valid": False, "score": 0.0, "metrics": metadata, "diagnostics": ""}
        try:
            compiler = shutil.which(self.nvcc)
            if compiler is None:
                raise RuntimeError(f"CUDA compiler not found: {self.nvcc}; no CPU fallback is used")
            metadata["compiler_path"] = compiler
            if self.build_root is not None:
                self.build_root.mkdir(parents=True, exist_ok=True)
            deadline = started + self.timeout
            with _gpu_lock(deadline):
                with tempfile.TemporaryDirectory(prefix="dream-rsi-cuda-", dir=self.build_root) as temporary:
                    directory = Path(temporary)
                    (directory / "candidate.cuh").write_text(source, encoding="utf-8")
                    (directory / "harness.cu").write_text(harness, encoding="utf-8")
                    version = _run_command([compiler, "--version"], directory, deadline)
                    if version.returncode != 0:
                        raise RuntimeError(f"nvcc --version failed ({version.returncode}): {version.stderr}")
                    metadata["compiler_version"] = version.stdout.strip()
                    command = [compiler, "-O3", "-std=c++17", f"-arch={self.arch}",
                               "harness.cu", "-o", "benchmark"]
                    metadata["compile_flags"] = command[1:4]
                    compiled = _run_command(command, directory, deadline)
                    if compiled.returncode != 0:
                        raise RuntimeError(f"CUDA compilation failed ({compiled.returncode}):\n{compiled.stderr}\n{compiled.stdout}")
                    measured = _run_command([str(directory / "benchmark"), str(self.repeats),
                                             str(metadata["input_seed"])], directory, deadline)
                    if measured.returncode != 0:
                        raise RuntimeError(f"CUDA benchmark failed ({measured.returncode}):\n{measured.stderr}\n{measured.stdout}")
                    score, measurements = _parse_result(measured.stdout, self.repeats)
                    metadata.update(measurements)
                    result.update(valid=True, score=score,
                                  diagnostics=(compiled.stderr + measured.stderr).strip())
        except (OSError, ValueError, RuntimeError, TimeoutError, subprocess.TimeoutExpired) as error:
            result["diagnostics"] = str(error)[:16000]
        finally:
            metadata["elapsed_seconds"] = time.monotonic() - started
        return result
