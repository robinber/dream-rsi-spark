"""Qwen HTTP protocol tests; no live server, model download, GPU or generated-code execution."""
from concurrent.futures import ThreadPoolExecutor
import base64
import hashlib
from http.client import IncompleteRead
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError, URLError
from unittest.mock import patch

from dream_rsi.agents import MODEL_ID, MODEL_REVISION, QwenAgent


class Response(io.BytesIO):
    status = 200


def answer(content=None, *, model=MODEL_ID, finish="stop", usage=None):
    return {"model": model,
            "choices": [{"finish_reason": finish, "message": {
                "content": content if content is not None else json.dumps({"source": "kernel source", "proposal": "A measured hypothesis."}),
                "reasoning_content": "Reasoning must not be mistaken for final source."}}],
            "usage": usage if usage is not None else {"prompt_tokens": 111, "completion_tokens": 23, "total_tokens": 134}}


def response(data):
    return Response(json.dumps(data, ensure_ascii=False).encode())


class QwenAgentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.agent = QwenAgent(log_dir=self.directory, timeout=7, max_tokens=2048, temperature=0.6)

    def logs(self):
        return [json.loads(path.read_text()) for path in sorted(self.directory.glob("*.json"))]

    def test_request_preserves_full_context_and_records_exact_exchange(self):
        request = {"observation": {"history": ["earlier " * 12000], "nodes": ["sibling"]},
                   "lineage": ["parent"], "parent_id": "n1"}
        envelope = answer()
        raw = json.dumps(envelope, ensure_ascii=False).encode()
        with patch.object(self.agent._opener, "open", return_value=Response(raw)) as opened:
            generated = self.agent.discover(request)
        self.assertEqual(generated["source"], "kernel source")
        sent = opened.call_args.args[0]
        self.assertEqual(sent.full_url, "http://127.0.0.1:18000/v1/chat/completions")
        self.assertEqual(sent.method, "POST")
        self.assertEqual(opened.call_args.kwargs["timeout"], 7)
        payload = json.loads(sent.data)
        self.assertEqual(json.loads(payload["messages"][1]["content"]), request)
        self.assertEqual(payload["model"], MODEL_ID)
        self.assertEqual(payload["max_tokens"], 2048)
        self.assertEqual(payload["temperature"], 0.6)
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assertFalse(payload["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(self.agent.provenance["generation"]["reasoning_effort"], "low")
        self.assertFalse(payload["stream"])
        log, = self.logs()
        self.assertEqual(log["request_body"].encode(), sent.data)
        self.assertEqual(log["request"], payload)
        self.assertEqual(base64.b64decode(log["response_body_base64"]), raw)
        self.assertEqual(log["usage"], envelope["usage"])
        self.assertEqual(log["actual_model"], MODEL_ID)
        self.assertEqual(log["requested_model"], MODEL_ID)
        self.assertEqual(log["candidate"]["proposal"], generated["proposal"])
        self.assertNotIn("log_path", generated["metadata"])
        self.assertIn("log_path", self.agent.calls[0])
        self.assertEqual(self.agent.call_counts["succeeded"], 1)
        self.assertEqual(list(self.directory.glob("*.tmp")), [])

    def test_discovery_includes_exact_frozen_harness(self):
        with patch.object(self.agent._opener, "open", return_value=response(answer())) as opened:
            self.agent.discover({})
        system = json.loads(opened.call_args.args[0].data)["messages"][0]["content"]
        from dream_rsi import agents
        harness = Path(agents.__file__).with_name("kernels").joinpath("harness.cu").read_text()
        self.assertIn(harness, system)
        self.assertIn("cudaError_t dream_launch", system)
        self.assertIn("event timings are diagnostic only", system)

    def test_both_roles_request_the_same_strict_candidate_schema(self):
        expected = {
            "type": "json_schema",
            "json_schema": {
                "name": "dream_rsi_candidate", "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"source": {"type": "string"}, "proposal": {"type": "string"}},
                    "required": ["source", "proposal"], "additionalProperties": False,
                },
            },
        }
        for generate in (self.agent.discover, self.agent.develop):
            with self.subTest(role=generate.__name__):
                with patch.object(self.agent._opener, "open", return_value=response(answer())) as opened:
                    generate({})
                payload = json.loads(opened.call_args.args[0].data)
                self.assertEqual(payload["response_format"], expected)
                self.assertEqual(payload["model"], MODEL_ID)
                self.assertEqual(payload["chat_template_kwargs"],
                                 {"enable_thinking": False, "preserve_thinking": False})
        encoded_format = json.dumps(expected, ensure_ascii=False, allow_nan=False, sort_keys=True)
        self.assertEqual(self.agent.provenance["response_format_sha256"],
                         hashlib.sha256(encoded_format.encode()).hexdigest())
        self.assertTrue(all(log["request"]["response_format"] == expected for log in self.logs()))

    def test_development_receives_every_revision_and_persistent_state_contract(self):
        evidence = {"current_policy": {"source": "old"}, "feedback": [{"revision": i} for i in range(9)]}
        content = json.dumps({"source": "def select(observation):\n    return []\n", "proposal": "Stop when work exceeds marginal benefit."})
        with patch.object(self.agent._opener, "open", return_value=response(answer(content))) as opened:
            self.agent.develop(evidence)
        payload = json.loads(opened.call_args.args[0].data)
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assertFalse(payload["chat_template_kwargs"]["enable_thinking"])
        messages = payload["messages"]
        self.assertEqual(json.loads(messages[1]["content"]), evidence)
        self.assertIn("state persists", messages[0]["content"])
        self.assertIn("M includes incumbent", messages[0]["content"])
        self.assertIn("beta2*N/max(1,k)", messages[0]["content"])
        self.assertIn("NEVER encode memorized", messages[0]["content"])
        self.assertEqual(self.agent.call_counts["development"], 1)

    def test_fenced_json_and_reasoning_parser_content_are_supported(self):
        content = '```json\n{"source":"def select(observation): return []","proposal":"Changed stopping."}\n```'
        with patch.object(self.agent._opener, "open", return_value=response(answer(content))):
            generated = self.agent.develop({})
        self.assertEqual(generated["source"], "def select(observation): return []")
        self.assertNotIn("Reasoning", generated["source"])
        self.assertNotIn("log_path", generated["metadata"])

    def test_malformed_model_content_is_failed_candidate_not_run_failure(self):
        bad = ["not json", "null", "[]", '{}', '{"source":"x","proposal":""}',
               '{"source":"x","proposal.md":"p"}',
               '{"source":1,"proposal":"ok"}', '{"source":"x","proposal":"p","extra":true}',
               '{"source":"x","source":"y","proposal":"p"}',
               '{"source":NaN,"proposal":"p"}', 'prefix {"source":"x","proposal":"p"}']
        for content in bad:
            with self.subTest(content=content), patch.object(self.agent._opener, "open", return_value=response(answer(content))):
                generated = self.agent.discover({})
            self.assertEqual(generated["source"], "")
            self.assertEqual(generated["proposal"], "")
            self.assertIn("Malformed Qwen candidate", generated["error"])
        self.assertEqual(self.agent.call_counts["candidate_errors"], len(bad))
        self.assertTrue(all(log["status"] == "candidate_error" for log in self.logs()))

    def test_truncated_or_reasoning_only_answer_never_becomes_success(self):
        values = [answer(finish="length"), answer(finish="tool_calls")]
        missing = answer()
        missing["choices"][0]["message"]["content"] = None
        values.append(missing)
        for value in values:
            with patch.object(self.agent._opener, "open", return_value=response(value)):
                self.assertIn("error", self.agent.develop({}))

    def test_transport_and_http_errors_abort_without_retries_or_substitution(self):
        cases = [URLError("connection refused"), TimeoutError("request timed out"),
                 IncompleteRead(b"partial", 50),
                 HTTPError("http://localhost", 401, "Unauthorized", {}, io.BytesIO(b"auth error")),
                 HTTPError("http://localhost", 400, "Bad Request", {}, io.BytesIO(b"context length exceeded"))]
        for failure in cases:
            with self.subTest(failure=failure), patch.object(self.agent._opener, "open", side_effect=failure) as opened:
                with self.assertRaisesRegex(RuntimeError, "Qwen infrastructure failure"):
                    self.agent.discover({})
            opened.assert_called_once()
            if isinstance(failure, HTTPError):
                self.assertTrue(failure.closed)
        self.assertEqual(self.agent.call_counts["infrastructure_errors"], len(cases))
        self.assertTrue(all(log["status"] == "infrastructure_error" for log in self.logs()))
        bodies = [base64.b64decode(log["response_body_base64"]) for log in self.logs() if "response_body_base64" in log]
        self.assertIn(b"context length exceeded", bodies)

    def test_mismatched_missing_model_or_invalid_api_envelope_aborts(self):
        values = [answer(model="Qwen/Qwen3.5-27B"), answer(model=None), [], {"error": "server failed"}]
        invalid_usage = answer(usage={"prompt_tokens": True})
        values.append(invalid_usage)
        for value in values:
            with self.subTest(value=value), patch.object(self.agent._opener, "open", return_value=response(value)):
                with self.assertRaises(RuntimeError):
                    self.agent.develop({})
        with patch.object(self.agent._opener, "open", return_value=Response(b"not API JSON")):
            with self.assertRaises(RuntimeError):
                self.agent.develop({})
        self.assertEqual(self.agent.call_counts["infrastructure_errors"], 6)

    def test_missing_usage_is_unknown_not_fabricated_zero(self):
        envelope = answer()
        del envelope["usage"]
        with patch.object(self.agent._opener, "open", return_value=response(envelope)):
            generated = self.agent.discover({})
        self.assertIsNone(generated["metadata"]["usage"])

    def test_concurrent_requests_have_unique_complete_atomic_logs(self):
        barrier = threading.Barrier(4)
        def serve(*args, **kwargs):
            barrier.wait(timeout=5)
            return response(answer())
        with patch.object(self.agent._opener, "open", side_effect=serve), ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(self.agent.discover, [{"parent_id": str(i)} for i in range(4)]))
        self.assertEqual(len({result["metadata"]["id"] for result in results}), 4)
        self.assertEqual(len(self.logs()), 4)
        self.assertEqual(self.agent.call_counts["succeeded"], 4)
        self.assertTrue(all(log["status"] == "succeeded" for log in self.logs()))
        self.assertEqual(list(self.directory.glob("*.tmp")), [])

    def test_provenance_is_a_copy_and_generated_source_is_never_executed(self):
        sentinel = self.directory / "MUST_NOT_EXIST"
        source = f"open({str(sentinel)!r}, 'w').write('executed')"
        with patch.object(self.agent._opener, "open", return_value=response(answer(json.dumps({"source": source, "proposal": "test"})))):
            self.assertEqual(self.agent.develop({})["source"], source)
        self.assertFalse(sentinel.exists())
        provenance = self.agent.provenance
        provenance["model"] = "modified"
        self.assertEqual(self.agent.provenance["model"], MODEL_ID)
        self.assertEqual(self.agent.provenance["expected_model_revision"], MODEL_REVISION)
        self.assertFalse(self.agent.provenance["checkpoint_bytes_attested_by_api"])
        self.agent.calls[0]["status"] = "modified"
        self.assertEqual(self.agent.call_counts["succeeded"], 1)

    def test_endpoint_and_fixed_model_configuration_are_validated(self):
        for url in ("https://example.com/v1", "http://10.0.0.1:8000/v1", "http://user:password@localhost/v1",
                    "http://localhost/v1?redirect=x", "http://localhost/other", "http://localhost:bad/v1"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                QwenAgent(base_url=url, log_dir=self.directory)
        with self.assertRaises(ValueError):
            QwenAgent(model="Qwen/Qwen3.6-27B", log_dir=self.directory)
        for kwargs in ({"timeout": 0}, {"timeout": float("nan")}, {"max_tokens": True},
                       {"max_tokens": 32768}, {"temperature": float("inf")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                QwenAgent(log_dir=self.directory, **kwargs)


if __name__ == "__main__":
    unittest.main()
