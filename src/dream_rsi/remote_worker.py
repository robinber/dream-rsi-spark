"""Container entrypoints for CUDA evaluation and persistent Python policies.

This module is a protocol adapter, not a sandbox. Production callers must use
the isolated container configuration supplied by ``SparkRuntime``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from .gpu import CudaEvaluator


def _error(error: BaseException) -> dict[str, str]:
    return {"error": f"{type(error).__name__}: {error}"[:8000]}


def _policy() -> None:
    # Keep a private protocol descriptor. Redirect fd 1, not just sys.stdout,
    # so prints, os.write(1, ...), and ordinary subprocess output stay on stderr.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1) as protocol:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

        def respond(value: dict[str, Any]) -> None:
            protocol.write(json.dumps(value, allow_nan=False, ensure_ascii=True) + "\n")
            protocol.flush()

        try:
            initialization = json.loads(sys.stdin.readline())
            if not isinstance(initialization, dict) or set(initialization) != {"source"}:
                raise ValueError("expected a source initialization object")
            source = initialization["source"]
            if not isinstance(source, str):
                raise TypeError("policy source must be a string")
            namespace = {"__name__": "dream_rsi_policy"}
            exec(compile(source, "<dream-rsi-policy>", "exec"), namespace)
            select = namespace.get("select")
            if not callable(select):
                raise TypeError("policy must define select(observation)")
        except BaseException as error:
            respond(_error(error))
            return
        respond({"ready": True})
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if not isinstance(request, dict) or set(request) != {"observation"}:
                    raise ValueError("expected an observation object")
                if not isinstance(request["observation"], dict):
                    raise TypeError("observation must be an object")
                action = select(request["observation"])
                if not isinstance(action, list) or any(not isinstance(item, str) for item in action):
                    raise TypeError("select must return a list of node IDs")
                respond({"action": action})
            except BaseException as error:
                respond(_error(error))
                return


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("evaluate", "policy"))
    args = parser.parse_args(argv)
    if args.mode == "policy":
        _policy()
    else:
        request = json.load(sys.stdin)
        source = request.pop("source")
        result = CudaEvaluator(**request).evaluate(source)
        # Infrastructure exceptions deliberately propagate and exit nonzero.
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
