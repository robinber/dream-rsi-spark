"""Persistent Python policy episodes over a bounded JSON-lines protocol.

Generated policies must run through the disposable Docker runtime. The local
runtime below exists only for trusted test fixtures; it is not a sandbox.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator


_RESPONSE_LIMIT = 1024 * 1024


class PolicyError(RuntimeError):
    """A generated policy failed to start, respond, or return an action."""


@dataclass(frozen=True)
class Policy:
    name: str
    source: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("policy name must be a nonempty string")
        if not isinstance(self.source, str):
            raise TypeError("policy source must be a string")

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.source.encode("utf-8")).hexdigest()


def _bad_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


class PolicySession:
    """One process per episode; module state survives successive decisions.

Each request has a wall-clock deadline that includes writing the request and
reading the entire response. Raw nonblocking descriptors avoid ``readline``
waiting indefinitely when a worker sends a partial line and then stalls.
The runtime owns process/container cleanup and its infrastructure errors retain
their original type.
"""

    def __init__(self, runtime: Any, policy: Policy, timeout: float = 30):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("policy timeout must be positive and finite")
        self.runtime = runtime
        self.policy = policy
        self.timeout = timeout
        self._stack: ExitStack | None = None
        self._process: subprocess.Popen[str] | None = None

    def __enter__(self) -> PolicySession:
        if self._stack is not None:
            raise RuntimeError("policy session is already open")
        self._stack = ExitStack()
        try:
            self._process = self._stack.enter_context(self.runtime.policy_process())
            if self._process.stdin is None or self._process.stdout is None:
                raise PolicyError("policy process has no protocol pipes")
            os.set_blocking(self._process.stdin.fileno(), False)
            os.set_blocking(self._process.stdout.fileno(), False)
            response = self._exchange({"source": self.policy.source})
            if set(response) != {"ready"} or response["ready"] is not True:
                raise PolicyError("policy worker did not acknowledge initialization")
            return self
        except BaseException:
            stack, self._stack = self._stack, None
            self._process = None
            stack.__exit__(*sys.exc_info())
            raise

    def __exit__(self, *exception: Any) -> bool | None:
        stack, self._stack = self._stack, None
        self._process = None
        return stack.__exit__(*exception) if stack is not None else None

    def _exchange(self, request: dict[str, Any]) -> dict[str, Any]:
        process = self._process
        if process is None or process.stdin is None or process.stdout is None:
            raise RuntimeError("policy session is not open")
        outgoing = (json.dumps(request, allow_nan=False, ensure_ascii=True) + "\n").encode("utf-8")
        incoming = bytearray()
        sent = 0
        deadline = time.monotonic() + self.timeout
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdin.fileno(), selectors.EVENT_WRITE, "write")
            selector.register(process.stdout.fileno(), selectors.EVENT_READ, "read")
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise PolicyError(f"policy response timed out after {self.timeout:g}s")
                for key, _ in selector.select(remaining):
                    try:
                        if key.data == "write":
                            sent += os.write(key.fd, outgoing[sent:sent + 65536])
                            if sent == len(outgoing):
                                selector.unregister(key.fd)
                            continue
                        chunk = os.read(key.fd, 65536)
                    except BlockingIOError:
                        continue
                    except OSError as error:
                        raise PolicyError(f"policy protocol pipe failed: {error}") from error
                    if not chunk:
                        raise PolicyError(f"policy process closed its output (exit={process.poll()})")
                    incoming.extend(chunk)
                    if len(incoming) > _RESPONSE_LIMIT:
                        raise PolicyError("policy response exceeds one MiB")
                    if b"\n" not in incoming:
                        continue
                    line, extra = incoming.split(b"\n", 1)
                    if extra or sent != len(outgoing):
                        raise PolicyError("policy worker sent unsolicited protocol data")
                    try:
                        response = json.loads(line, parse_constant=_bad_constant,
                                              object_pairs_hook=_unique_object)
                    except (ValueError, RecursionError) as error:
                        raise PolicyError("policy worker returned invalid JSON") from error
                    if not isinstance(response, dict):
                        raise PolicyError("policy worker returned an invalid response object")
                    if set(response) == {"error"} and isinstance(response["error"], str):
                        raise PolicyError(response["error"])
                    return response

    def select(self, observation: dict[str, Any]) -> list[str]:
        response = self._exchange({"observation": observation})
        if set(response) != {"action"}:
            raise PolicyError("policy worker returned an invalid action response")
        action = response["action"]
        if not isinstance(action, list) or any(not isinstance(item, str) for item in action):
            raise PolicyError("policy action must be a list of node IDs")
        return action


class LocalTestRuntime:
    """Subprocess runtime for deterministic TRUSTED tests only, never LLM code.

    A fresh temporary working directory and minimal environment help test state
    isolation. They do not prevent filesystem, network, or process access.
    """

    @contextmanager
    def policy_process(self) -> Iterator[subprocess.Popen[str]]:
        package_root = str(Path(__file__).resolve().parents[1])
        bootstrap = ("import sys; sys.path.insert(0, " + repr(package_root) + "); "
                     "from dream_rsi.remote_worker import main; main(['policy'])")
        with tempfile.TemporaryDirectory(prefix="dream-rsi-policy-test-") as directory:
            with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as stderr:
                process = subprocess.Popen([sys.executable, "-I", "-u", "-c", bootstrap],
                                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                                           text=True, start_new_session=True, cwd=directory,
                                           env={"PATH": os.defpath, "LANG": "C", "LC_ALL": "C"})
                try:
                    yield process
                except BaseException as error:
                    stderr.seek(0)
                    detail = stderr.read(8000)
                    if detail:
                        error.add_note("Trusted test policy stderr: " + detail)
                    raise
                finally:
                    if process.stdin is not None:
                        process.stdin.close()
                    # Kill the group even after the worker exits: a trusted test
                    # may intentionally spawn a child to exercise cleanup.
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=2)
                    if process.stdout is not None:
                        process.stdout.close()
