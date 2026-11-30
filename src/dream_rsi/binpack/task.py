"""Frozen 1D online bin-packing task and its trusted, stream-hiding evaluator.

The caller owns each stream. A generated program only receives the current item
and the remaining capacity of its admissible bins, one decision at a time. The
last admissible bin is always the single unopened one: the FunSearch notebook
passes ``num_items`` unopened bins, which would disclose the stream length.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import time

from ..policy import Policy, PolicyError, PolicySession
from ..remote import RemoteRuntimeError, SparkRuntime

WORKER = Path(__file__).with_name("worker.py").read_text(encoding="utf-8")
SOURCE_LIMIT = 8000
BEST_FIT = '''def priority(item, bins):
    return [-(remaining - item) for remaining in bins]
'''


class CandidateError(RuntimeError):
    """The generated program, not the infrastructure, failed."""


def digest(value) -> str:
    text = value if isinstance(value, str) else json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Stream:
    id: str
    capacity: int
    items: tuple[int, ...]

    @property
    def lower_bound(self):
        return -(-sum(self.items) // self.capacity)

    def record(self):
        return {"id": self.id, "capacity": self.capacity, "items": list(self.items)}


def make_streams(name, spec, seed):
    streams = []
    for index in range(spec["count"]):
        rng = random.Random(int(digest(f"{seed}|{name}|{index}"), 16))
        capacity, items = spec["capacity"], []
        for _ in range(spec["items"]):
            u = rng.random()
            if spec["family"] == "uniform":
                size = spec["low"] + int(u * (spec["high"] - spec["low"] + 1))
            elif spec["family"] == "weibull":
                size = round(spec["scale"] * (-math.log(1.0 - u)) ** (1.0 / spec["shape"]))
            else:
                raise ValueError(f"unknown stream family: {spec['family']}")
            items.append(min(max(int(size), 1), capacity))
        streams.append(Stream(f"{name}-{index}", capacity, tuple(items)))
    return tuple(streams)


def pack(stream, ask):
    remaining, packing = [], []
    for item in stream.items:
        admissible = [index for index, free in enumerate(remaining) if free >= item]
        visible = [remaining[index] for index in admissible] + [stream.capacity]
        scores = ask(item, visible)
        if (not isinstance(scores, list) or len(scores) != len(visible)
                or any(type(score) not in (int, float) or not math.isfinite(score) for score in scores)):
            raise CandidateError("priority must return one finite score per admissible bin")
        choice = max(range(len(scores)), key=scores.__getitem__)
        if choice == len(admissible):
            remaining.append(stream.capacity - item)
            packing.append([item])
        else:
            remaining[admissible[choice]] -= item
            packing[admissible[choice]].append(item)
    return packing


def count_bins(stream, packing):
    """Independently verify a packing before trusting its bin count."""
    if any(not contents for contents in packing):
        raise CandidateError("packing contains an empty bin")
    if sorted(item for contents in packing for item in contents) != sorted(stream.items):
        raise CandidateError("packing does not contain exactly the stream items")
    if any(sum(contents) > stream.capacity for contents in packing):
        raise CandidateError("a bin exceeds its capacity")
    if len(packing) < stream.lower_bound:
        raise CandidateError("bin count is below the capacity lower bound")
    return len(packing)


def best_fit_bins(stream):
    return count_bins(stream, pack(stream, lambda item, bins: [-(free - item) for free in bins]))


_FORBIDDEN_NODES = (ast.ClassDef, ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await,
                    ast.With, ast.Yield, ast.YieldFrom, ast.Global, ast.Nonlocal, ast.Delete)
_FORBIDDEN_NAMES = {"exec", "eval", "compile", "open", "input", "globals", "locals", "vars",
                    "getattr", "setattr", "delattr", "breakpoint", "help", "memoryview", "type",
                    "object", "super", "id", "hash", "print", "dir", "exit", "quit"}


def static_errors(source):
    """Contract hygiene for candidate programs; this is not an isolation boundary."""
    if len(source.encode("utf-8")) > SOURCE_LIMIT:
        return f"source exceeds {SOURCE_LIMIT} bytes"
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
        return f"syntax error: {error}"
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODES):
            return f"{type(node).__name__} is not allowed"
        if isinstance(node, ast.Import) and any(alias.name != "math" for alias in node.names):
            return "only the math module may be imported"
        if isinstance(node, ast.ImportFrom) and (node.module != "math" or node.level):
            return "only the math module may be imported"
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or not isinstance(node.ctx, ast.Load)):
            return f"attribute {node.attr} is not allowed"
        if isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            return f"name {node.id} is not allowed"
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "priority"]
    if len(functions) != 1:
        return "source must define exactly one priority(item, bins)"
    arguments = functions[0].args
    if len(arguments.posonlyargs) + len(arguments.args) != 2 or arguments.vararg or arguments.kwonlyargs or arguments.kwarg:
        return "priority must take exactly item and bins"
    return None


class SandboxRuntime(SparkRuntime):
    """Disposable local container running ``worker.py``; CPU only, no mounts, no network."""

    def __init__(self, image, timeout=180):
        super().__init__(host="local", image=image, timeout=timeout)

    def _container(self, name, mode):
        command = super()._container(name, "policy")
        tail = command.index("--entrypoint")
        return command[:tail] + ["--init", "--ipc", "none", "--entrypoint", "python3", self.image, "-I", "-u", "-c", WORKER]

    @contextmanager
    def policy_process(self):
        process = None
        try:
            with super().policy_process() as process:
                yield process
        finally:
            if process is not None and process.returncode in (125, 126, 127):
                raise RemoteRuntimeError(f"sandbox container could not run (exit={process.returncode})")


class FixtureRuntime:
    """Plain subprocess for TRUSTED fixtures and simulations only; never for model output."""

    image, host = "trusted-fixture-subprocess", "local"

    def pin_image(self):
        return self.image

    @contextmanager
    def policy_process(self):
        with tempfile.TemporaryDirectory(prefix="dream-rsi-binpack-") as directory:
            process = subprocess.Popen([sys.executable, "-I", "-u", "-c", WORKER], stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                       start_new_session=True, cwd=directory,
                                       env={"PATH": os.defpath, "LANG": "C", "LC_ALL": "C"})
            try:
                yield process
            finally:
                process.stdin.close()
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=5)
                process.stdout.close()


class _ProgramSession(PolicySession):
    def ask(self, item, bins):
        response = self._exchange({"item": item, "bins": bins})
        if set(response) != {"scores"}:
            raise PolicyError("program returned an invalid response")
        return response["scores"]

    def reset(self):
        if self._exchange({"reset": True}) != {"ready": True}:
            raise PolicyError("program did not reset")


class Evaluator:
    """Score = mean over streams of 100 * best_fit_bins / candidate_bins; 0 when invalid."""

    def __init__(self, runtime, response_timeout=5.0, total_timeout=120.0):
        self.runtime = runtime
        self.response_timeout = response_timeout
        self.total_timeout = total_timeout
        self._references = {}

    @property
    def options(self):
        return {"response_timeout": self.response_timeout, "total_timeout": self.total_timeout,
                "worker_sha256": digest(WORKER), "image": self.runtime.image,
                "score": "mean(100 * best_fit_bins / candidate_bins); invalid = 0"}

    def _reference(self, stream):
        key = digest(stream.record())
        if key not in self._references:
            self._references[key] = best_fit_bins(stream)
        return self._references[key]

    def evaluate(self, source, streams, set_name):
        started = time.monotonic()
        references = [self._reference(stream) for stream in streams]
        metrics = {"source_sha256": digest(source), "stream_set": set_name,
                   "streams_sha256": digest([stream.record() for stream in streams])}

        def finish(diagnostics, bins=None):
            score = 0.0
            if bins is not None:
                score = sum(100.0 * reference / count for reference, count in zip(references, bins)) / len(bins)
                metrics.update(bins=bins, best_fit_bins=references,
                               lower_bounds=[stream.lower_bound for stream in streams])
            metrics["evaluation_seconds"] = time.monotonic() - started
            return {"valid": bins is not None, "score": score, "metrics": metrics, "diagnostics": diagnostics}

        error = static_errors(source)
        if error:
            return finish(f"rejected before execution: {error}"[:300])
        bins = []
        try:
            with _ProgramSession(self.runtime, Policy("candidate", source), timeout=30) as session:
                session.timeout = self.response_timeout
                for index, stream in enumerate(streams):
                    if index:
                        session.reset()

                    def ask(item, visible):
                        if time.monotonic() - started > self.total_timeout:
                            raise CandidateError(f"evaluation exceeded {self.total_timeout:g}s")
                        return session.ask(item, visible)

                    bins.append(count_bins(stream, pack(stream, ask)))
        except (PolicyError, CandidateError) as failure:
            return finish(f"{type(failure).__name__}: {failure}"[:300])
        return finish("", bins)
