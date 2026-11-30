"""Scripted loopback chat-completions server for SIMULATED runs; it contains no model."""
from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socketserver
import threading

from ..agents import MODEL_ID

GAP = '''def priority(item, bins):
    scores = []
    for remaining in bins:
        left = remaining - item
        scores.append(-left if left <= {low} or left >= {high} else -1000 - left)
    return scores
'''
CANDIDATES = [GAP.format(low=low, high=high) for low, high in ((4, 25), (6, 30), (10, 30), (2, 20), (10, 40))] + [
    "def priority(item, bins):\n    return [-(b - item) for b in bins]\n",
    "def priority(item, bins):\n    return [0.0]\n",
    "import os\n\ndef priority(item, bins):\n    return [0.0 for b in bins]\n",
    "def priority(item, bins):\n    return [1.0 / (b - item) for b in bins]\n",
]
REVISION = '''def select(observation):
    root = observation["root"]
    legal = observation["legal_parents"]
    nodes = [n for n in observation["nodes"] if n["id"] != root]
    if any(n["result"]["score"] > 101 for n in nodes):
        return []
    if len(nodes) < 2 and root in legal:
        return [root]
    leaves = [n for n in nodes if n["id"] in legal and n["result"]["valid"]]
    best = max(leaves, key=lambda n: n["result"]["score"], default=None)
    action = [root] if root in legal else []
    if best is not None:
        action.append(best["id"])
    return action[:observation["config"]["workers"]]
'''


def reply(body, revision=REVISION):
    seed = body.get("seed", 0)
    system = body["messages"][0]["content"]
    if "search policy" in system:
        content = {"source": revision, "proposal": "Scripted revision: stop after a clear success."}
    elif "heuristic" in system:
        if seed % 11 == 3:
            return "not JSON"
        content = {"source": CANDIDATES[seed % len(CANDIDATES)], "proposal": "Scripted candidate."}
    else:
        content = {"source": "ready", "proposal": "ready"}
    return json.dumps(content)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *arguments):
        pass

    def _send(self, value, status=200):
        raw = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self._send({"object": "list", "data": [{"id": MODEL_ID, "root": "scripted-mock", "max_model_len": 65536}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        if self.server.fail_after is not None and len(self.server.requests) > self.server.fail_after:
            return self._send({"error": "scripted outage"}, 503)
        text = reply(body, self.server.revision)
        prompt = sum(len(message["content"].encode()) for message in body["messages"]) // 4
        self._send({"model": MODEL_ID, "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
                    "usage": {"prompt_tokens": prompt, "completion_tokens": len(text) // 4 + 1,
                              "total_tokens": prompt + len(text) // 4 + 1}})


class LoopbackServer(ThreadingHTTPServer):
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


@contextmanager
def server(fail_after=None, revision=REVISION):
    instance = LoopbackServer(("127.0.0.1", 0), Handler)
    instance.requests, instance.fail_after, instance.revision = [], fail_after, revision
    thread = threading.Thread(target=instance.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{instance.server_address[1]}/v1", instance
    finally:
        instance.shutdown()
        instance.server_close()
