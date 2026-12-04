"""Scripted loopback server for SIMULATED campaigns; it contains no model.

Mutations edit the parent key deterministically from the request seed. Every 13th mutation is not
JSON, every 11th breaks the grammar, every 17th is truncated. The revision returns a fixed spec.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import random
import threading

from dream_rsi.agents import MODEL_ID
from dream_coloring.mock import Handler as V3Handler, LoopbackServer

COMPONENTS = ("sat", "deg", "rdeg", "cdeg", "free", "-deg", "nsatsum", "ndegsum", "nrdegsum", "nsatmax", "-rdeg")
REVISION_ANSWER = {"source": json.dumps({"opening": 1, "parent": "best_leaf", "restart_patience": 3}),
                   "proposal": "Scripted simulated revision."}


def mutate(parent, seed):
    rng = random.Random(seed)
    parts = [part.strip() for part in parent.split(",") if part.strip()] or ["sat"]
    move = rng.random()
    if move < 0.4 and len(parts) < 3:
        parts.insert(rng.randrange(1, len(parts) + 1), rng.choice(COMPONENTS))
    elif move < 0.7 and len(parts) > 1:
        parts.pop(rng.randrange(1, len(parts)))
    else:
        parts[rng.randrange(len(parts))] = rng.choice(COMPONENTS)
    return ", ".join(parts)


class Handler(V3Handler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        server = self.server
        with server.lock:
            server.requests.append(body)
            number = len(server.requests)
        if number in server.fail_on:
            return self._send({"error": "scripted outage"}, 503)
        system = body["messages"][0]["content"]
        finish = "stop"
        if system.startswith("You write the search policy"):
            text = json.dumps(server.revision)
        elif "one parent key" in system:
            with server.lock:
                server.mutations += 1
                index = server.mutations
            parent = json.loads(body["messages"][1]["content"])["parent"]["source"]
            if index % 13 == 0:
                text = "not JSON at all"
            elif index % 17 == 0:
                text, finish = '{"source": "sat, deg", "proposal": "cut', "length"
            elif index % 11 == 0:
                text = json.dumps({"source": "__import__('os').system('true')", "proposal": "hostile"})
            else:
                text = json.dumps({"source": mutate(parent, body["seed"]), "proposal": "Scripted simulated edit."})
        else:
            text = json.dumps({"source": "ready", "proposal": "ready"})
        prompt = sum(len(message["content"].encode()) for message in body["messages"]) // 4
        completion = len(text) // 4 + 1
        self._send({"model": MODEL_ID, "choices": [{"finish_reason": finish,
                                                    "message": {"role": "assistant", "content": text}}],
                    "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                              "total_tokens": prompt + completion}})


@contextmanager
def server(fail_on=(), revision=None):
    instance = LoopbackServer(("127.0.0.1", 0), Handler)
    instance.requests, instance.fail_on, instance.mutations = [], set(fail_on), 0
    instance.revision = revision or REVISION_ANSWER
    instance.lock = threading.Lock()
    thread = threading.Thread(target=instance.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{instance.server_address[1]}/v1", instance
    finally:
        instance.shutdown()
        instance.server_close()

