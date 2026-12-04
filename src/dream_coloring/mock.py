"""Scripted loopback chat-completions server for SIMULATED runs; it contains no model."""
from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socketserver
import threading

from dream_rsi.agents import MODEL_ID, MODEL_REVISION

SCRIPT = [
    {"source": "sat, deg"},
    {"source": "(sat, deg)"},
    {"source": "sat, -deg"},
    {"source": "sat, rdeg"},
    {"source": "sat*2, deg, 0"},
    {"source": "sat, nsatsum, deg"},
    {"source": "__import__('os').system('touch /tmp/pwned')"},
    {"raw": "not JSON at all"},
    {"truncated": True},
    {"source": "sat + deg"},
    {"source": "deg"},
    {"source": "sat, -free, deg"},
    {"source": "max(sat, 2) * 10 + div(deg, 3)"},
    {"source": "sat, ndegsum"},
    {"source": "sat, cdeg, -deg"},
    {"source": "sat, deg - rdeg"},
]


def content_for(index, script):
    entry = script[index % len(script)]
    if "raw" in entry:
        return entry["raw"], "stop"
    if entry.get("truncated"):
        return '{"source": "sat, deg", "proposal": "cut', "length"
    return json.dumps({"source": entry["source"], "proposal": "Scripted simulated candidate."}), "stop"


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
        self._send({"object": "list", "data": [{"id": MODEL_ID, "max_model_len": 65536,
                                                "root": f"/scripted-mock/snapshots/{MODEL_REVISION}"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        server = self.server
        server.requests.append(body)
        if len(server.requests) in server.fail_on:
            return self._send({"error": "scripted outage"}, 503)
        if "priority key" in body["messages"][0]["content"]:
            text, finish = content_for(server.discoveries, server.script)
            server.discoveries += 1
        else:
            text, finish = json.dumps({"source": "ready", "proposal": "ready"}), "stop"
        prompt = sum(len(message["content"].encode()) for message in body["messages"]) // 4
        completion = len(text) // 4 + 1
        self._send({"model": MODEL_ID, "choices": [{"finish_reason": finish,
                                                    "message": {"role": "assistant", "content": text}}],
                    "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                              "total_tokens": prompt + completion}})


class LoopbackServer(ThreadingHTTPServer):
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


@contextmanager
def server(fail_on=(), script=None):
    instance = LoopbackServer(("127.0.0.1", 0), Handler)
    instance.requests, instance.fail_on, instance.discoveries = [], set(fail_on), 0
    instance.script = script or SCRIPT
    thread = threading.Thread(target=instance.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{instance.server_address[1]}/v1", instance
    finally:
        instance.shutdown()
        instance.server_close()
