"""Self-contained worker passed to ``python3 -I -u -c`` inside the sandbox.

It receives one observation (policy) or one item with its admissible bins
(candidate) per line. Streams, scores and later items stay with the caller.
This script is a protocol adapter; the container is the isolation boundary.
"""
import json
import math
import os
import signal
import sys

REQUEST_SECONDS = 60


def finite(value):
    number = float(value)
    if math.isnan(number):
        raise ValueError("priority is NaN")
    return min(max(number, -sys.float_info.max), sys.float_info.max)


def load(source):
    namespace = {"__name__": "dream_rsi_generated"}
    exec(compile(source, "<generated>", "exec"), namespace)
    if not callable(namespace.get("select")) and not callable(namespace.get("priority")):
        raise TypeError("source must define select or priority")
    return namespace


def handle(namespace, request):
    if set(request) == {"observation"}:
        action = namespace["select"](request["observation"])
        if not isinstance(action, list) or any(not isinstance(item, str) for item in action):
            raise TypeError("select must return a list of node IDs")
        return {"action": action}
    if set(request) == {"item", "bins"}:
        bins = request["bins"]
        expected = len(bins)
        scores = namespace["priority"](request["item"], bins)
        if not isinstance(scores, (list, tuple)) or len(scores) != expected:
            raise TypeError("priority must return one score per admissible bin")
        return {"scores": [finite(score) for score in scores]}
    raise ValueError("unexpected request")


def main():
    with os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1) as protocol:
        os.dup2(2, 1)

        def respond(value):
            protocol.write(json.dumps(value, allow_nan=False, ensure_ascii=True) + "\n")
            protocol.flush()

        source = None
        namespace = None
        for line in sys.stdin:
            signal.alarm(REQUEST_SECONDS)
            try:
                request = json.loads(line)
                if set(request) == {"source"}:
                    source = request["source"]
                    namespace = load(source)
                    respond({"ready": True})
                elif set(request) == {"reset"}:
                    namespace = load(source)
                    respond({"ready": True})
                else:
                    respond(handle(namespace, request))
            except BaseException as error:
                respond({"error": f"{type(error).__name__}: {error}"[:500]})
                return
            signal.alarm(0)


main()
