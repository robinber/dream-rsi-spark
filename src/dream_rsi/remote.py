"""Docker workers on Spark, through Tailscale SSH or directly with host="local".

Only source/protocol JSON crosses stdin. The containers receive no host mounts,
provider credentials, network or writable image filesystem. The policy worker
uses runc without GPU devices. GPU evaluation is serialized within this runtime
instance; other workloads on the Spark remain outside that lock's scope.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
import re
import shlex
import signal
import subprocess
import tempfile
import threading
import time
from typing import Any, Iterator
import uuid


class RemoteRuntimeError(RuntimeError):
    """Transport or worker-protocol failure, distinct from an invalid candidate."""


def _environment() -> dict[str, str]:
    # SSH authentication remains available locally; provider keys are not inherited.
    names = ("PATH", "HOME", "USER", "LOGNAME", "SSH_AUTH_SOCK", "TMPDIR", "XDG_RUNTIME_DIR")
    return {**{key: os.environ[key] for key in names if key in os.environ}, "LANG": "C", "LC_ALL": "C"}


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RemoteRuntimeError(f"worker returned a duplicate JSON key: {key}")
        result[key] = value
    return result


def _bad_constant(value: str) -> None:
    raise RemoteRuntimeError(f"worker returned a non-finite JSON constant: {value}")


def _decode_result(stdout: str, source: str) -> dict[str, Any]:
    if len(stdout) > 1024 * 1024:
        raise RemoteRuntimeError("worker result exceeds one MiB")
    try:
        result = json.loads(stdout, object_pairs_hook=_unique_object, parse_constant=_bad_constant)
    except (ValueError, RecursionError) as error:
        raise RemoteRuntimeError("worker did not return one valid JSON result") from error
    if not isinstance(result, dict) or set(result) != {"valid", "score", "metrics", "diagnostics"}:
        raise RemoteRuntimeError("worker returned an unexpected result schema")
    if type(result["valid"]) is not bool or type(result["score"]) not in (int, float):
        raise RemoteRuntimeError("worker returned invalid valid/score fields")
    try:
        score = float(result["score"])
    except OverflowError as error:
        raise RemoteRuntimeError("worker score is out of range") from error
    if not math.isfinite(score) or score < 0 or (result["valid"] and score == 0) or (not result["valid"] and score != 0):
        raise RemoteRuntimeError("worker returned an inconsistent score")
    if not isinstance(result["metrics"], dict) or not isinstance(result["diagnostics"], str):
        raise RemoteRuntimeError("worker returned invalid metrics/diagnostics")
    expected_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if result["metrics"].get("source_sha256") != expected_hash:
        raise RemoteRuntimeError("worker result does not match the submitted source")
    return result


class SparkRuntime:
    def __init__(self, host: str = "spark", image: str = "dream-rsi-spark:loop",
                 timeout: float = 180, *, nvcc: str = "nvcc", arch: str = "sm_121",
                 repeats: int = 10, evaluation_timeout: float = 120):
        if not host or host.startswith("-") or any(character.isspace() for character in host):
            raise ValueError("host must be one SSH destination")
        if not image or image.startswith("-") or any(character.isspace() for character in image):
            raise ValueError("image must be one Docker image reference")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        if not math.isfinite(evaluation_timeout) or not 0 < evaluation_timeout < timeout:
            raise ValueError("evaluation_timeout must be positive and below the transport timeout")
        if type(repeats) is not int or not 3 <= repeats <= 10000:
            raise ValueError("repeats must be an integer between 3 and 10000")
        self.host = host
        self.image = image
        self.timeout = timeout
        self.options = {"nvcc": nvcc, "arch": arch, "repeats": repeats, "timeout": evaluation_timeout}
        self._gpu_lock = threading.Lock()

    def _ssh(self, argv: list[str]) -> list[str]:
        if self.host == "local":
            return list(argv)
        # SSH uses a remote shell; quote each argument even though the local call
        # is shell=False. Candidate/policy source is never present in this string.
        return ["tailscale", "ssh", self.host, shlex.join(argv)]

    def _container(self, name: str, mode: str) -> list[str]:
        gpu = mode == "evaluate"
        command = ["docker", "run", "--rm", "-i", "--name", name, "--user", "10001:10001",
                   "--network", "none", "--read-only", "--cap-drop", "ALL",
                   "--security-opt", "no-new-privileges", "--pids-limit", "128" if gpu else "32",
                   "--memory", "8g" if gpu else "1g", "--cpus", "8" if gpu else "1",
                   "--tmpfs", "/tmp:rw,exec,size=2g" if gpu else "/tmp:rw,noexec,size=64m",
                   "--tmpfs", "/data:rw,noexec,size=16m,uid=10001,gid=10001,mode=700"]
        if gpu:
            command += ["--gpus", "all"]
        else:
            command += ["--runtime", "runc", "--env", "NVIDIA_VISIBLE_DEVICES=void"]
        return command + ["--entrypoint", "python3", self.image, "-m", "dream_rsi.remote_worker", mode]

    def _cleanup(self, name: str) -> None:
        try:
            result = subprocess.run(self._ssh(["docker", "rm", "-f", name]), stdin=subprocess.DEVNULL,
                                    capture_output=True, text=True, timeout=15, env=_environment())
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RemoteRuntimeError(f"could not confirm cleanup of container {name}: {error}") from error
        # --rm commonly removes it before this fallback cleanup reaches Docker.
        if result.returncode != 0 and "No such container" not in result.stderr:
            raise RemoteRuntimeError(f"could not remove container {name}: {result.stderr[:4000]}")

    def pin_image(self) -> str:
        """Resolve this runtime's image once to an immutable local Docker image ID."""
        if re.fullmatch(r"sha256:[0-9a-f]{64}", self.image):
            return self.image
        try:
            result = subprocess.run(self._ssh(["docker", "image", "inspect", "--format", "{{.Id}}", self.image]),
                                    stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                    timeout=min(self.timeout, 30), env=_environment())
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RemoteRuntimeError(f"could not inspect Spark image: {error}") from error
        image_id = result.stdout.strip()
        if result.returncode != 0 or not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
            raise RemoteRuntimeError(f"Spark image inspection failed: {result.stderr[:4000]}")
        self.image = image_id
        return image_id

    def evaluate(self, source: str) -> dict[str, Any]:
        """Return an evaluator result; infrastructure/protocol failures raise."""
        if not isinstance(source, str):
            raise TypeError("source must be a string")
        if not self._gpu_lock.acquire(timeout=self.timeout):
            raise RemoteRuntimeError("timed out waiting for this runtime's GPU evaluation lock")
        # Queueing and execution have separate budgets: a preceding compilation
        # must not consume this candidate's own transport/evaluation allowance.
        deadline = time.monotonic() + self.timeout
        name = "dream-rsi-eval-" + uuid.uuid4().hex
        try:
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RemoteRuntimeError("GPU transport timeout expired before launch")
                with subprocess.Popen(self._ssh(self._container(name, "evaluate")),
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      text=True, start_new_session=True, env=_environment()) as process:
                    try:
                        stdout, stderr = process.communicate(
                            json.dumps({"source": source, **self.options}, allow_nan=False) + "\n",
                            timeout=remaining)
                    except BaseException:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait(timeout=2)
                        raise
                    if process.returncode != 0:
                        raise RemoteRuntimeError(f"Spark evaluator exited with {process.returncode}: {stderr[:8000]}")
                decoded = _decode_result(stdout, source)
                decoded["metrics"]["remote"] = {"host": self.host, "image": self.image}
                return decoded
            except (OSError, UnicodeError, subprocess.TimeoutExpired) as error:
                raise RemoteRuntimeError(f"Spark evaluator transport failed: {error}") from error
            finally:
                self._cleanup(name)
        finally:
            self._gpu_lock.release()

    @staticmethod
    def _stop_process(process: subprocess.Popen[str]) -> None:
        if process.stdin is not None:
            try:
                process.stdin.close()
            except (BrokenPipeError, OSError):
                pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=2)
        finally:
            if process.stdout is not None:
                process.stdout.close()

    @contextmanager
    def policy_process(self) -> Iterator[subprocess.Popen[str]]:
        """Yield JSONL stdin/stdout pipes; caller enforces each response deadline.

        Send {"source": ...} first, then {"observation": ...} lines, and read
        {"action": ...} lines. Exiting always stops the local SSH process and
        removes only this session's container. stderr is file-backed, avoiding
        pipe deadlock, and included in an exception note when a session fails.
        Exit 255 is classified as SSH transport failure. A container can also
        deliberately exit 255; conservatively aborting is preferable to recording
        a disconnected SSH session as an invalid policy revision.
        """
        name = "dream-rsi-policy-" + uuid.uuid4().hex
        process = None
        episode_error = None
        with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as stderr:
            try:
                try:
                    process = subprocess.Popen(self._ssh(self._container(name, "policy")),
                                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                                               text=True, bufsize=1, start_new_session=True, env=_environment())
                except OSError as error:
                    raise RemoteRuntimeError(f"could not start Spark policy transport: {error}") from error
                yield process
            except BaseException as error:
                episode_error = error
                stderr.seek(0)
                detail = stderr.read(8000)
                if detail:
                    error.add_note("Spark policy stderr: " + detail)
                raise
            finally:
                try:
                    if process is not None:
                        self._stop_process(process)
                finally:
                    self._cleanup(name)
                # Polling immediately after EOF can race SSH's exit. Check after
                # wait/cleanup, when the process status has been collected.
                if process is not None and process.returncode == 255 and self.host != "local":
                    stderr.seek(0)
                    detail = stderr.read(8000)
                    raise RemoteRuntimeError("Spark policy SSH transport exited with 255: " + detail) from episode_error
