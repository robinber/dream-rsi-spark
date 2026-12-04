"""Calibration block: frozen inputs, sealed version, 16 independent draws, paired CPU evaluation, outcome."""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import re
import time
import os

from dream_rsi.agents import MODEL_ID, MODEL_REVISION, _RESPONSE_FORMAT
from dream_rsi.binpack.block import Ledger

from .agent import DISCOVERY, PROBE, PROBE_REQUEST, byte_bound, chat_body, root_request
from .controls import run_controls
from .evaluator import EvaluatorFault, check, partition_sha256, reference_dsatur, run, score
from .graphs import Graph, digest, disjointness, exclusions, make_lot, permutations, relabel
from .grammar import GrammarError, parse, specification

VERSION = "coloring-calibration-v3"
REFERENCE_COMMIT = "7c4300a810f17213d931883b8afc84eb490e97af"
LOTS = ("development", "validation", "probes")
INTERPRETATIONS = {
    "success": "The frozen generator (prompt, grammar, model, sampling, token envelope) met all three thresholds. "
               "Comparison blocks may use exactly this generator. Nothing is shown about replay ranking or any "
               "policy, and the validation lot is now used: later blocks need new lots.",
    "null": "The instrument worked, and lost responses, if any, cannot change the decision, but the frozen generator "
            "missed at least one threshold. Close the version and report grammar coverage, validity, collisions, "
            "signatures and control scores. Any change of prompt, grammar, target or thresholds is a new experiment "
            "with new lots; this version is neither rerun nor relaxed.",
    "technical_break": "No conclusion on the generator: a control, the seal, the token envelope, the evaluator or the "
                       "transport failed, or lost responses could reverse the decision. Received outputs are "
                       "described but do not count as a calibration. A new attempt needs a new directory and a "
                       "decision by scout and Robin.",
}
DEFAULTS = {
    "schema": 2,
    "version": VERSION,
    "amendments": [
        {"id": "A1", "source": "scout, before any seal and any model output",
         "change": "paired evaluation on 64 frozen renumberings per graph; improvement means at least 64 colors "
                   "saved over the 16 x 64 validation colorings; probe signature is the per-graph total over the "
                   "64 renumberings; improvers differ in seed, canonical key and probe decisions; no resend; lost "
                   "responses that could reverse the decision make a technical break; a CPU positive control "
                   "is required before the seal; raw continuous results per program"},
        {"id": "A2", "source": "scout, before any seal and any model output, after Fable's series B",
         "change": "the validation lot becomes 1,024 fresh graphs, 128 per family type, each under one frozen "
                   "renumbering shared by DSATUR and every key; the minimum saving stays 64 colors in total, "
                   "1/16 color per graph; the 8 probe graphs stay separate with 64 renumberings; the positive "
                   "control is fixed, hidden from the model and checked on CPU on development lots only; "
                   "new master seed, so no v2 lot is reused"}],
    "name": "coloring-calibration-1",
    "simulated": False,
    "master_seed": "dream-coloring-calibration-v3",
    "draws": 16,
    "root": "sat, deg",
    "repeats": {"development": 64, "validation": 1, "probes": 64, "public_development": 1},
    "lots": {"development": 16, "validation": 1024, "probes": 8},
    "public_development": {"master_seed": "dream-coloring-public-development-v3", "count": 1024},
    "positive_control": {"key": "sat, nsatsum, nrdegsum",
                         "origin": "Fable, independent and expressible; sent by scout on 2026-12-02 before the seal"},
    "gate": {"minimum_valid": 12, "minimum_signatures": 3, "minimum_improvers": 2, "minimum_saved_colors": 64},
    "roles": {"discovery": {"max_input_tokens": 1536, "max_output_tokens": 384},
              "probe": {"max_input_tokens": 256, "max_output_tokens": 64}},
    "probes_allowed": 2,
    "call_max_seconds": 300,
    "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "thinking": False},
    "model": MODEL_ID,
    "model_revision": MODEL_REVISION,
    "base_url": "http://127.0.0.1:18000/v1",
    "cpu_library": {"dsatur": "sat, deg", "dsatur_min_degree": "sat, -deg", "dsatur_residual": "sat, rdeg",
                    "dsatur_residual_degree": "sat, rdeg, deg", "largest_first": "deg", "residual_first": "rdeg"},
    "interpretations": INTERPRETATIONS,
}


REAL_OVERRIDES = frozenset({"name", "public_development", "base_url", "call_max_seconds"})


class Halt(RuntimeError):
    """Controlled stop; recorded work stays on disk."""


def utc():
    return datetime.now(timezone.utc).isoformat()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, **(
        {"separators": (",", ":")} if compact else {"indent": 1}))
    temporary.write_text(text + "\n", encoding="utf-8")
    temporary.replace(path)


def code_manifest():
    root = Path(__file__).resolve().parents[2]
    files = sorted((root / "src").rglob("*.py")) + sorted((root / "scripts").glob("coloring_*.py"))
    return {str(path.relative_to(root)): digest(path.read_bytes().decode("utf-8")) for path in files
            if "__pycache__" not in path.parts}


def seed_for(master, purpose, index):
    return int(digest(f"{master}|{purpose}|{index}")[:8], 16) % 2**31


def merge(protocol, overrides):
    for key, value in overrides.items():
        if key not in protocol:
            raise ValueError(f"unknown protocol key: {key}")
        if isinstance(protocol[key], dict) and isinstance(value, dict):
            unknown = set(value) - set(protocol[key])
            if unknown:
                raise ValueError(f"unknown protocol keys in {key}: {sorted(unknown)}")
            protocol[key].update(value)
        else:
            protocol[key] = value
    return protocol


def classify(message):
    text = message.lower()
    for cause, words in (("timeout", ("timed out", "timeout")), ("connection", ("refused", "connection", "urlopen")),
                         ("http_status", ("qwen http",)), ("model_mismatch", ("model mismatch",)),
                         ("malformed_api_response", ("malformed http api", "invalid api envelope", "usage metadata"))):
        if any(word in text for word in words):
            return cause
    return "other"


def _strict(text):
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError(f"duplicate key {key}")
            value[key] = item
        return value

    def constant(name):
        raise ValueError(f"non-finite constant {name}")
    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def extract(log):
    """Independent decoding of the raw response bytes, without the adapter's code."""
    if "response_body_base64" not in log:
        return {"status": "no_response", "candidate": None, "finish_reason": None, "usage": None}
    try:
        envelope = _strict(base64.b64decode(log["response_body_base64"]).decode("utf-8"))
    except (ValueError, UnicodeDecodeError, RecursionError):
        return {"status": "invalid_envelope", "candidate": None, "finish_reason": None, "usage": None}
    usage = envelope.get("usage") if isinstance(envelope, dict) else None
    try:
        choice = envelope["choices"][0]
        finish = choice.get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        return {"status": "invalid_envelope", "candidate": None, "finish_reason": None, "usage": usage}
    if len(envelope["choices"]) != 1 or finish != "stop":
        return {"status": "not_finished", "candidate": None, "finish_reason": finish, "usage": usage}
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(message, dict) or message.get("tool_calls") or message.get("refusal") or not isinstance(content, str):
        return {"status": "no_content", "candidate": None, "finish_reason": finish, "usage": usage}
    fenced = re.fullmatch(r"\s*```(?:json)?\s*\n(.*?)\n```\s*", content, flags=re.DOTALL)
    try:
        value = _strict(fenced.group(1) if fenced else content)
    except (ValueError, RecursionError):
        return {"status": "not_json", "candidate": None, "finish_reason": finish, "usage": usage}
    if (not isinstance(value, dict) or set(value) != {"source", "proposal"}
            or any(not isinstance(value[k], str) or not value[k].strip() for k in value)):
        return {"status": "bad_fields", "candidate": None, "finish_reason": finish, "usage": usage}
    return {"status": "candidate", "candidate": {"source": value["source"], "proposal": value["proposal"]},
            "finish_reason": finish, "usage": usage}


class Bench:
    def __init__(self, output, agent=None):
        self.output = Path(output)
        self.protocol = load(self.output / "protocol.json")
        self.ledger = Ledger(self.output / "ledger.jsonl")
        self.agent = agent
        self._lots = None

    # Frozen inputs

    @staticmethod
    def prepare(output, overrides=None, simulated=False):
        output = Path(output)
        if (output / "ledger.jsonl").exists() or (output / "protocol.json").exists():
            raise ValueError(f"{output} already holds a block; use a new directory")
        if not simulated and set(overrides or {}) - REAL_OVERRIDES:
            raise ValueError(f"a real block may only set {sorted(REAL_OVERRIDES)}; the rest is frozen in the code")
        protocol = merge(json.loads(json.dumps(DEFAULTS)), overrides or {})
        protocol["simulated"] = bool(simulated)
        if simulated and protocol["master_seed"] == DEFAULTS["master_seed"]:
            protocol["master_seed"] = "dream-coloring-simulated-v3"
            protocol["name"] = "simulated-" + protocol["name"]
        if protocol["model"] != MODEL_ID or protocol["model_revision"] != MODEL_REVISION:
            raise ValueError(f"the adapter requires {MODEL_ID} at {MODEL_REVISION}")
        if any(protocol["sampling"][k] != DEFAULTS["sampling"][k] for k in ("top_p", "top_k", "thinking")):
            raise ValueError("the adapter sends fixed top_p, top_k and thinking settings")
        parse(protocol["root"])
        for text in protocol["cpu_library"].values():
            parse(text)
        if protocol["positive_control"]["key"] is not None:
            parse(protocol["positive_control"]["key"])
        output.mkdir(parents=True, exist_ok=True)
        save(output / "protocol.json", protocol)
        lots = Bench.make_lots(protocol)
        save(output / "lots.json", {name: [graph.record() for graph in lot] for name, lot in lots.items()}, compact=True)
        save(output / "permutations.json", Bench.make_labels(protocol, lots), compact=True)
        controls = Bench.controls(protocol, lots)
        save(output / "controls.json", controls)
        bench = Bench(output)
        save(output / "request.json", bench.bodies())
        manifest = {**bench.frozen_inputs(), "created_utc": utc(), "python": platform.python_version(),
                    "machine": platform.machine(), "platform": platform.platform(),
                    "driver_image": os.environ.get("DREAM_COLORING_DRIVER_IMAGE"),
                    "serving_image": os.environ.get("DREAM_COLORING_SERVING_IMAGE")}
        save(output / "manifest.json", manifest)
        bench.ledger.add("prepared", "setup", manifest_sha256=digest(manifest), controls_passed=controls["passed"])
        return bench

    @staticmethod
    def make_lots(protocol):
        master = protocol["master_seed"]
        lots = {name: make_lot(master, name, protocol["lots"][name]) for name in LOTS}
        public = protocol["public_development"]
        lots["public_development"] = make_lot(public["master_seed"], "public_development", public["count"])
        return lots

    @staticmethod
    def make_labels(protocol, lots):
        labels = {}
        for name, lot in lots.items():
            master = protocol["public_development"]["master_seed"] if name == "public_development" \
                else protocol["master_seed"]
            labels[name] = {graph.id: [list(label) for label in permutations(master, name, index, graph.n,
                                                                             protocol["repeats"][name])]
                            for index, graph in enumerate(lot)}
        return labels

    @staticmethod
    def controls(protocol, lots):
        """CPU only, before any call. The real validation and probe lots are not colored here."""
        result = run_controls()
        checks = result["checks"]
        clashes = disjointness(lots, exclusions())
        checks["lots_disjoint_up_to_relabelling"] = {"passed": not clashes, "clashes": clashes}
        draws = [seed_for(protocol["master_seed"], "draw", i) for i in range(protocol["draws"])]
        checks["draw_seeds_distinct"] = {"passed": len(set(draws)) == len(draws)}
        public = lots["public_development"]
        labels = Bench.make_labels(protocol, {"public_development": public})["public_development"]
        root = parse(protocol["root"])
        base = score(public, labels, root)
        copy = score(public, labels, parse("(" + protocol["root"].replace(" ", "") + ")"))
        checks["root_copy_identical_under_same_renumberings"] = {
            "passed": all(base[k] == copy[k] for k in ("colors", "decisions_sha256", "partitions_sha256")),
            "lot": "public_development"}
        planted = [graph for graph in public if graph.certificate is not None]
        checks["planted_certificates_valid"] = {
            "passed": all(check(graph, list(graph.certificate))["colors"] <= graph.family["k"] for graph in planted),
            "graphs": len(planted)}
        control = protocol["positive_control"]
        if control["key"] is None:
            checks["positive_control_on_public_development"] = {
                "passed": False, "reason": "no positive control key is fixed yet (reserved for Fable's control)"}
        else:
            found = score(public, labels, parse(control["key"]))
            saved = base["total"] - found["total"]
            checks["positive_control_on_public_development"] = {
                "passed": saved >= protocol["gate"]["minimum_saved_colors"], "key": control["key"],
                "origin": control["origin"], "saved_colors": saved, "dsatur_total": base["total"],
                "control_total": found["total"], "colorings": sum(len(row) for row in base["colors"])}
        result["passed"] = all(item["passed"] for name, item in checks.items()
                               if name != "positive_control_on_public_development")
        result["positive_control_passed"] = checks["positive_control_on_public_development"]["passed"]
        return result

    def lots(self):
        if self._lots is None:
            stored = load(self.output / "lots.json")
            self._lots = {name: tuple(Graph.restore(record) for record in records) for name, records in stored.items()}
        return self._lots

    def labels(self):
        return load(self.output / "permutations.json")

    def bodies(self):
        lots, labels = self.lots(), self.labels()
        root = score(lots["development"], labels["development"], parse(self.protocol["root"]))
        request = root_request(self.protocol["root"], lots["development"], root)
        discovery = chat_body(DISCOVERY, request, self.protocol, "discovery")
        probe = chat_body(PROBE, PROBE_REQUEST, self.protocol, "probe")
        return {"discovery": {"request": request, "body": discovery, "body_sha256": digest(discovery),
                              "utf8_bound": byte_bound(discovery)},
                "probe": {"request": PROBE_REQUEST, "body": probe, "body_sha256": digest(probe),
                          "utf8_bound": byte_bound(probe)}}

    def frozen_inputs(self):
        p = self.protocol
        stored = load(self.output / "lots.json")
        return {"schema": 2, "version": p["version"], "reference_commit": REFERENCE_COMMIT,
                "protocol_sha256": digest(p), "code_sha256": code_manifest(),
                "grammar_sha256": digest(specification()), "prompt_sha256": {"discovery": digest(DISCOVERY),
                                                                             "probe": digest(PROBE)},
                "response_format_sha256": digest(_RESPONSE_FORMAT),
                "lots_sha256": {name: digest([record["edges_sha256"] for record in records])
                                for name, records in stored.items()},
                "fingerprints": {name: [record["fingerprint"] for record in records] for name, records in stored.items()},
                "permutations_sha256": {name: digest(labels) for name, labels in self.labels().items()},
                "request_sha256": digest(load(self.output / "request.json")),
                "controls_sha256": digest(load(self.output / "controls.json")),
                "root_sha256": parse(p["root"]).sha256,
                "draw_seeds": [seed_for(p["master_seed"], "draw", i) for i in range(p["draws"])],
                "probe_seeds": [seed_for(p["master_seed"], "probe", i) for i in range(p["probes_allowed"])]}

    def verify(self):
        """Refuse any phase whose frozen inputs no longer regenerate exactly."""
        manifest = load(self.output / "manifest.json")
        expected = self.frozen_inputs()
        changed = [key for key, value in expected.items() if manifest.get(key) != value]
        if changed:
            raise ValueError(f"frozen inputs changed since prepare: {changed}")
        regenerated = self.make_lots(self.protocol)
        if any([g.record() for g in lot] != load(self.output / "lots.json")[name] for name, lot in regenerated.items()):
            raise ValueError("the lots no longer regenerate from their seeds")
        if self.make_labels(self.protocol, regenerated) != self.labels():
            raise ValueError("the renumberings no longer regenerate from their seeds")
        if self.bodies() != load(self.output / "request.json"):
            raise ValueError("the request bodies no longer regenerate")
        return manifest

    # Token envelope

    def record_tokens(self, raw):
        if (self.output / "tokens.json").exists():
            raise ValueError("tokens are already recorded")
        if self.sealed():
            raise ValueError("the version is sealed")
        request = load(self.output / "request.json")
        if raw.get("request_sha256") != digest(request):
            raise ValueError("the token count was made on another request file")
        counts = raw.get("input_tokens", {})
        for role, caps in self.protocol["roles"].items():
            if type(counts.get(role)) is not int or counts[role] <= 0:
                raise ValueError(f"no exact token count for {role}")
        if raw.get("method") != ("simulated_estimate" if self.protocol["simulated"] else "pinned_tokenizer"):
            raise ValueError("a real block needs the pinned tokenizer count; only a simulated one uses an estimate")
        record = {**raw, "within_caps": {role: counts[role] <= caps["max_input_tokens"]
                                         for role, caps in self.protocol["roles"].items()}, "recorded_utc": utc()}
        save(self.output / "tokens.json", record)
        self.ledger.add("tokens", "setup", tokens_sha256=digest(record), counts=counts,
                        within_caps=record["within_caps"])
        return record

    def simulated_tokens(self):
        """Simulated runs only: a third of the UTF-8 bound, close to the measured ratio, never a measurement."""
        request = load(self.output / "request.json")
        return {"method": "simulated_estimate", "request_sha256": digest(request),
                "input_tokens": {role: -(-request[role]["utf8_bound"] // 3) for role in self.protocol["roles"]}}

    def input_tokens(self, role):
        return load(self.output / "tokens.json")["input_tokens"][role]

    # Seal

    def sealed(self):
        return next((e for e in self.ledger.events if e["kind"] == "sealed"), None)

    def seal(self):
        if self.sealed():
            raise ValueError("the version is already sealed")
        manifest = self.verify()
        controls = load(self.output / "controls.json")
        problems = []
        if not controls["passed"]:
            problems.append("CPU controls failed")
        if not controls["positive_control_passed"] and not self.protocol["simulated"]:
            problems.append("no passing positive control")
        if not (self.output / "tokens.json").exists():
            problems.append("no recorded token count")
        elif not all(load(self.output / "tokens.json")["within_caps"].values()):
            problems.append("the request exceeds the input-token cap")
        if any(e["kind"] in ("call_started", "call") for e in self.ledger.events):
            problems.append("a model call precedes the seal")
        if problems:
            raise ValueError("cannot seal: " + "; ".join(problems))
        sealed = {"version": self.protocol["version"], "name": self.protocol["name"],
                  "simulated": self.protocol["simulated"], "manifest_sha256": digest(manifest),
                  "tokens_sha256": digest(load(self.output / "tokens.json")),
                  "controls_sha256": digest(controls), "request_sha256": digest(load(self.output / "request.json")),
                  "code_sha256": digest(manifest["code_sha256"]), "gate": self.protocol["gate"],
                  "positive_control_passed": controls["positive_control_passed"], "sealed_utc": utc()}
        save(self.output / "sealed.json", sealed)
        seal = digest(sealed)
        self.ledger.add("sealed", "setup", seal_sha256=seal)
        return seal, sealed

    def check_seal(self, seal):
        event = self.sealed()
        if event is None or not (self.output / "sealed.json").exists():
            raise ValueError("the version is not sealed")
        if digest(load(self.output / "sealed.json")) != event["seal_sha256"] or seal != event["seal_sha256"]:
            raise ValueError("wrong seal")
        self.verify()

    # Calls

    def call(self, role, slot, seed, bucket):
        frozen = load(self.output / "request.json")[role]
        cap = self.protocol["roles"][role]
        common = {"call": f"{bucket}/{slot}", "role": role, "slot": slot, "seed": seed,
                  "request_sha256": frozen["body_sha256"], "input_bound": self.input_tokens(role),
                  "output_bound": cap["max_output_tokens"]}
        before = {item["id"] for item in self.agent.calls}
        started_event = self.ledger.add("call_started", bucket, **common)
        started = time.monotonic()
        try:
            if role == "probe":
                generated = self.agent.probe(seed, self.protocol["call_max_seconds"])
            else:
                generated = self.agent.generate(frozen["request"], seed, self.protocol["call_max_seconds"])
        except RuntimeError as error:
            new = [item["id"] for item in self.agent.calls if item["id"] not in before]
            self.ledger.add("call", bucket, **common, status="infrastructure_error", usage=None,
                            seconds=time.monotonic() - started, started_utc=started_event["utc"],
                            agent_call=new[0] if new else None, cause=classify(str(error)), error=str(error)[:500])
            raise Halt(f"infrastructure failure on {bucket} slot {slot}: {error}") from error
        metadata = generated["metadata"]
        log = load(self.output / "agent_calls" / f"{metadata['id']}-{role}.json")
        sent = {k: v for k, v in log["request"].items() if k != "seed"}
        decoded = extract(log)
        usage = metadata["usage"]
        if not usage or type(usage.get("prompt_tokens")) is not int or type(usage.get("completion_tokens")) is not int:
            usage = None
        self.ledger.add("call", bucket, **common, status=metadata["status"], usage=usage, agent_call=metadata["id"],
                        seconds=time.monotonic() - started, started_utc=started_event["utc"],
                        finish_reason=decoded["finish_reason"], http_status=log.get("http_status"),
                        response_sha256=digest(log.get("response_body_base64", "")),
                        request_matches_frozen=digest(sent) == frozen["body_sha256"] and log["request"]["seed"] == seed,
                        error=generated.get("error"))
        return generated

    def smoke(self, seal, served):
        self.check_seal(seal)
        done = [e for e in self.ledger.events if e["kind"] == "call_started" and e["bucket"] == "probe"]
        if len(done) >= self.protocol["probes_allowed"]:
            raise ValueError(f"the {self.protocol['probes_allowed']} technical probes are spent")
        if any(e["kind"] == "call_started" and e["bucket"] == "calibration" for e in self.ledger.events):
            raise ValueError("probes come before the first draw")
        slot = len(done)
        generated = self.call("probe", slot, seed_for(self.protocol["master_seed"], "probe", slot), "probe")
        event = self.ledger.events[-1]
        result = {"slot": slot, "served": served, "status": event["status"], "usage": event["usage"],
                  "seconds": event["seconds"], "finish_reason": event["finish_reason"],
                  "schema_respected": generated.get("source") == "ready" and generated.get("proposal") == "ready",
                  "request_matches_frozen": event["request_matches_frozen"],
                  "tokens_match_count": bool(event["usage"]) and event["usage"]["prompt_tokens"] == self.input_tokens("probe")}
        path = self.output / "smoke.json"
        save(path, [*(load(path) if path.exists() else []), result])
        return result

    def slots(self):
        """One state per draw: completed, lost (started, never answered or failed in transport) or not attempted."""
        states = []
        for slot in range(self.protocol["draws"]):
            started = [e for e in self.ledger.events if e["kind"] == "call_started"
                       and e["bucket"] == "calibration" and e["slot"] == slot]
            ended = [e for e in self.ledger.events if e["kind"] == "call"
                     and e["bucket"] == "calibration" and e["slot"] == slot]
            if len(started) > 1 or len(ended) > 1:
                raise ValueError(f"slot {slot} was sent more than once")
            if not started:
                states.append({"slot": slot, "state": "not_attempted", "cause": None, "event": None})
            elif not ended:
                states.append({"slot": slot, "state": "lost", "cause": "no_answer_recorded", "event": started[0]})
            elif ended[0]["status"] == "infrastructure_error":
                states.append({"slot": slot, "state": "lost", "cause": ended[0]["cause"], "event": ended[0]})
            else:
                states.append({"slot": slot, "state": "completed", "cause": None, "event": ended[0]})
        return states

    def generate(self, seal):
        """Each draw is sent at most once, in order; nothing is ever resent or replaced."""
        self.check_seal(seal)
        if self.closed():
            raise ValueError("generation is closed")
        for state in self.slots():
            if state["state"] != "not_attempted":
                continue
            if (self.output / "STOP").exists():
                raise Halt("operator stop before the next draw")
            slot = state["slot"]
            self.call("discovery", slot, seed_for(self.protocol["master_seed"], "draw", slot), "calibration")
        return self.slots()

    def closed(self):
        return any(e["kind"] == "generation_closed" for e in self.ledger.events)

    def close(self):
        if not self.closed():
            states = self.slots()
            self.ledger.add("generation_closed", "setup",
                            not_attempted=[s["slot"] for s in states if s["state"] == "not_attempted"],
                            lost=[s["slot"] for s in states if s["state"] == "lost"])

    # Evaluation

    def candidates(self):
        """Candidates read from the raw call logs, never from the adapter's in-memory result."""
        found = {}
        for state in self.slots():
            event = state["event"]
            if state["state"] != "completed":
                found[state["slot"]] = {"state": state["state"], "cause": state["cause"], "candidate": None,
                                        "status": None}
                continue
            log = load(self.output / "agent_calls" / f"{event['agent_call']}-discovery.json")
            decoded = extract(log)
            candidate = decoded["candidate"] if decoded["status"] == "candidate" else None
            adapter = log.get("candidate") if event["status"] == "succeeded" else None
            agrees = (candidate is None and adapter is None) or (
                candidate is not None and adapter is not None
                and all(candidate[k] == adapter[k] for k in ("source", "proposal")))
            found[state["slot"]] = {"state": "completed", "cause": None, "candidate": candidate,
                                    "status": decoded["status"], "seed": event["seed"],
                                    "agent_call": event["agent_call"], "adapter_agrees": agrees}
        return found

    def evaluate(self, seal, close=False):
        self.check_seal(seal)
        states = self.slots()
        if any(s["state"] == "not_attempted" for s in states) and not (close or self.closed()):
            raise ValueError("some draws were never sent; pass --close-generation to evaluate what exists")
        self.close()
        evaluation = self.compute()
        save(self.output / "evaluation.json", evaluation)
        self.ledger.add("evaluated", "evaluation", evaluation_sha256=digest(strip_timing(evaluation)),
                        seconds=evaluation["timing"]["seconds"])
        return evaluation

    def compute(self):
        started = time.monotonic()
        lots, labels, p = self.lots(), self.labels(), self.protocol
        root_key = parse(p["root"])
        faults = []
        root = {name: score(lots[name], labels[name], root_key) for name in LOTS}
        for name in LOTS:
            for graph in lots[name]:
                checked = labels[name][graph.id][:4] if name != "validation" else labels[name][graph.id][:1]
                for label in ([list(range(graph.n))] if name != "validation" else []) + checked:
                    image = relabel(graph, label)
                    mine, theirs = run(image, root_key), reference_dsatur(image)
                    if partition_sha256(theirs) != mine["partition_sha256"]:
                        faults.append(f"root interpreter differs from the reference DSATUR on {graph.id}")
        library = {}
        for name, text in p["cpu_library"].items():
            key = parse(text)
            rows = {lot: score(lots[lot], labels[lot], key) for lot in ("development", "validation")}
            library[name] = {"key": text, "development_total": rows["development"]["total"],
                             "validation_total": rows["validation"]["total"],
                             "validation_saved": root["validation"]["total"] - rows["validation"]["total"]}
        best = min(library, key=lambda name: (library[name]["development_total"], list(library).index(name)))
        control = None
        if p["positive_control"]["key"] is not None:
            found = score(lots["development"], labels["development"], parse(p["positive_control"]["key"]))
            control = {"key": p["positive_control"]["key"], "lot": "development",
                       "development_saved": root["development"]["total"] - found["total"],
                       "colorings": sum(len(row) for row in found["colors"])}

        def colorings_of(names):
            return sum(len(lots[lot]) * p["repeats"][lot] for lot in names)
        programs = []
        colorings = colorings_of(LOTS) + (colorings_of(["development"]) if control else 0)
        colorings += colorings_of(["development", "validation"]) * len(library)
        for slot, item in sorted(self.candidates().items()):
            if item["state"] == "completed" and not item["adapter_agrees"]:
                faults.append(f"slot {slot}: the raw response and the adapter disagree on the candidate")
            record = {"slot": slot, "state": item["state"], "cause": item["cause"], "seed": item.get("seed"),
                      "response_status": item["status"], "valid": False, "reason": None, "source": None,
                      "proposal": None, "key": None}
            if item["state"] == "completed" and item["candidate"] is None:
                record["reason"] = f"response: {item['status']}"
            elif item["candidate"] is not None:
                record["source"], record["proposal"] = item["candidate"]["source"], item["candidate"]["proposal"]
                try:
                    key = parse(item["candidate"]["source"])
                except GrammarError as error:
                    record["reason"] = f"grammar: {error}"
                else:
                    record["key"] = key.record()
                    try:
                        rows = {lot: score(lots[lot], labels[lot], key) for lot in LOTS}
                    except EvaluatorFault as error:
                        faults.append(f"slot {slot}: {error}")
                        record["reason"] = "evaluator fault"
                    else:
                        colorings += colorings_of(LOTS)
                        record["valid"] = True
                        record["scores"] = {lot: {k: rows[lot][k] for k in ("colors", "totals", "total", "means",
                                                                              "decisions_sha256", "partitions_sha256")}
                                            for lot in LOTS}
                        record["probe_orders"] = rows["probes"]["orders"]
                        record["validation_saved"] = root["validation"]["total"] - rows["validation"]["total"]
                        by_graph = [a - b for a, b in zip(root["validation"]["totals"], rows["validation"]["totals"])]
                        record["validation_saved_by_graph"] = by_graph
                        record["validation_graphs_better_worse_equal"] = [sum(v > 0 for v in by_graph),
                                                                          sum(v < 0 for v in by_graph),
                                                                          sum(v == 0 for v in by_graph)]
                        by_family = {}
                        for graph, value in zip(lots["validation"], by_graph):
                            label = family_label(graph.family)
                            by_family[label] = by_family.get(label, 0) + value
                        record["validation_saved_by_family"] = by_family
                        record["development_saved"] = root["development"]["total"] - rows["development"]["total"]
                        record["signature"] = rows["probes"]["totals"]
                        record["decisions"] = rows["probes"]["decisions_sha256"]
                        if key.canonical == root_key.canonical and any(
                                rows[lot][k] != root[lot][k] for lot in LOTS
                                for k in ("colors", "decisions_sha256", "partitions_sha256")):
                            faults.append(f"slot {slot}: a copy of the root differs from the root")
            programs.append(record)
        return {"version": p["version"], "simulated": p["simulated"], "repeats": p["repeats"],
                "families": {lot: [family_label(graph.family) for graph in lots[lot]] for lot in LOTS},
                "root": {lot: {k: root[lot][k] for k in ("colors", "totals", "total", "means", "decisions_sha256",
                                                          "partitions_sha256")} for lot in LOTS},
                "cpu_library": library, "cpu_library_choice": {"rule": best, **library[best]},
                "positive_control": control, "programs": programs, "faults": faults,
                "timing": {"seconds": time.monotonic() - started, "colorings": colorings}}

    # Outcome

    def report(self, evaluation=None):
        evaluation = evaluation or load(self.output / "evaluation.json")
        result = decide(self.protocol, evaluation, self.slots())
        breaks = list(result["breaks"])
        controls = load(self.output / "controls.json")
        if not controls["passed"]:
            breaks.append("CPU controls failed")
        if not controls["positive_control_passed"] and not self.protocol["simulated"]:
            breaks.append("no passing positive control")
        costs = accounting(self.ledger, self.protocol)
        breaks += costs["envelope_violations"]
        breaks += evaluation["faults"]
        if result["outcome"] != "technical_break" and breaks:
            result["outcome"] = "technical_break"
        result["breaks"] = breaks
        result["interpretation"] = self.protocol["interpretations"][result["outcome"]]
        report = {"version": self.protocol["version"], "name": self.protocol["name"],
                  "simulated": self.protocol["simulated"], "seal_sha256": self.sealed()["seal_sha256"],
                  **result, "costs": costs, "cpu_library_choice": evaluation["cpu_library_choice"],
                  "positive_control": evaluation["positive_control"],
                  "physical_failures": [{k: c[k] for k in ("bucket", "slot", "seed", "status", "cause", "started_utc")}
                                        for c in costs["calls"] if c["status"] in ("lost", "infrastructure_error")],
                  "root": {lot: {"total": evaluation["root"][lot]["total"]} for lot in LOTS},
                  "programs": [summary(item) for item in evaluation["programs"]],
                  "evaluation_sha256": digest(strip_timing(evaluation))}
        return report


def family_label(family):
    if family["family"] == "planted":
        return f"planted-{family['n']}-{family['k']}"
    return f"erdos_renyi-{family['n']}-{family['p']:.2f}"


def strip_timing(evaluation):
    return {k: v for k, v in evaluation.items() if k != "timing"}


def summary(item):
    keep = ("slot", "state", "cause", "seed", "response_status", "valid", "reason", "source", "validation_saved",
            "validation_saved_by_family", "validation_graphs_better_worse_equal", "development_saved", "signature",
            "decisions")
    record = {k: item.get(k) for k in keep}
    if item.get("key"):
        record["canonical"] = item["key"]["canonical"]
    if item.get("scores"):
        record["means"] = {lot: item["scores"][lot]["means"] for lot in LOTS}
        record["totals"] = {lot: item["scores"][lot]["total"] for lot in LOTS}
    return record


def distinct_improvers(improvers):
    """Largest set pairwise distinct in seed, canonical key and probe decisions (greedy is exact for equality keys)."""
    chosen = []
    for item in improvers:
        if all(item["seed"] != other["seed"] and item["key"]["canonical"] != other["key"]["canonical"]
               and item["decisions"] != other["decisions"] for other in chosen):
            chosen.append(item)
    return chosen


def decide(protocol, evaluation, states):
    gate = protocol["gate"]
    programs = evaluation["programs"]
    breaks = []
    if len(programs) != protocol["draws"] or len(states) != protocol["draws"]:
        breaks.append("the evaluation does not cover exactly the frozen draws")
    lost = [s["slot"] for s in states if s["state"] != "completed"]
    valid = [item for item in programs if item["valid"]]
    signatures = sorted({tuple(item["signature"]) for item in valid})
    improvers = [item for item in valid if item["validation_saved"] >= gate["minimum_saved_colors"]]
    chosen = distinct_improvers(improvers)

    def passes(counts):
        return (counts["valid"] >= gate["minimum_valid"] and counts["signatures"] >= gate["minimum_signatures"]
                and counts["improvers"] >= gate["minimum_improvers"])

    observed = {"valid": len(valid), "signatures": len(signatures), "improvers": len(chosen)}
    optimistic = {key: value + len(lost) for key, value in observed.items()}
    if breaks:
        outcome = "technical_break"
    elif passes(observed):
        outcome = "success"
    elif not passes(optimistic):
        outcome = "null"
    else:
        outcome = "technical_break"
        breaks.append(f"{len(lost)} lost responses could reverse the decision")
    return {"outcome": outcome, "breaks": breaks, "gate": gate,
            "criteria": {"valid": {"observed": observed["valid"], "threshold": gate["minimum_valid"],
                                   "passed": observed["valid"] >= gate["minimum_valid"]},
                         "signatures": {"observed": observed["signatures"], "threshold": gate["minimum_signatures"],
                                        "passed": observed["signatures"] >= gate["minimum_signatures"],
                                        "values": [list(s) for s in signatures]},
                         "improvers": {"observed": observed["improvers"], "threshold": gate["minimum_improvers"],
                                       "passed": observed["improvers"] >= gate["minimum_improvers"],
                                       "saving_at_least": gate["minimum_saved_colors"],
                                       "improving_slots": [item["slot"] for item in improvers],
                                       "distinct_slots": [item["slot"] for item in chosen]}},
            "lost_slots": lost, "if_lost_were_favourable": optimistic,
            "diagnostics": diagnostics(evaluation, parse(protocol["root"]).canonical)}


def diagnostics(evaluation, root):
    valid = [item for item in evaluation["programs"] if item["valid"]]
    canon = [item["key"]["canonical"] for item in valid]
    by_signature = {}
    for item in valid:
        by_signature.setdefault(tuple(item["signature"]), set()).add(item["decisions"])
    reasons = {}
    for item in evaluation["programs"]:
        if not item["valid"]:
            label = (item["reason"] or "unknown").split(":")[0] if item["state"] == "completed" else item["state"]
            reasons[label] = reasons.get(label, 0) + 1
    return {"invalid_by_reason": reasons, "root_copies": sum(c == root for c in canon),
            "distinct_canonical_keys": len(set(canon)), "distinct_probe_decisions": len({i["decisions"] for i in valid}),
            "signature_collisions": sum(len(v) > 1 for v in by_signature.values()),
            "variables_used": sorted({v for item in valid for v in item["key"]["variables"]}),
            "improving_on_development": [item["slot"] for item in valid if item["development_saved"] > 0]}


def accounting(ledger, protocol):
    finished = {e["call"]: e for e in ledger.events if e["kind"] == "call"}
    calls, violations, mismatches = [], [], []
    for event in ledger.events:
        if event["kind"] != "call_started":
            continue
        end = finished.get(event["call"])
        usage = end["usage"] if end else None
        cap = protocol["roles"][event["role"]]
        row = {"bucket": event["bucket"], "slot": event["slot"], "seed": event["seed"], "started_utc": event["utc"],
               "finished_utc": end["utc"] if end else None, "seconds": end["seconds"] if end else None,
               "status": end["status"] if end else "lost", "cause": end.get("cause") if end else "no_answer_recorded",
               "finish_reason": end.get("finish_reason") if end else None,
               "prompt_tokens": usage["prompt_tokens"] if usage else None,
               "completion_tokens": usage["completion_tokens"] if usage else None,
               "request_matches_frozen": end.get("request_matches_frozen") if end else None}
        calls.append(row)
        if usage and usage["prompt_tokens"] != event["input_bound"]:
            mismatches.append({"call": event["call"], "counted": event["input_bound"],
                               "reported": usage["prompt_tokens"]})
        if usage and usage["prompt_tokens"] > cap["max_input_tokens"]:
            violations.append(f"{event['call']}: {usage['prompt_tokens']} input tokens above {cap['max_input_tokens']}")
        if usage and usage["completion_tokens"] > cap["max_output_tokens"]:
            violations.append(f"{event['call']}: {usage['completion_tokens']} output tokens above "
                              f"{cap['max_output_tokens']}")
        if end and end["status"] != "infrastructure_error" and not end.get("request_matches_frozen"):
            violations.append(f"{event['call']}: the request sent differs from the frozen request")
    probes = [c for c in calls if c["bucket"] == "probe"]
    draws = [c for c in calls if c["bucket"] == "calibration"]
    if len(probes) > protocol["probes_allowed"]:
        violations.append(f"{len(probes)} probes, more than {protocol['probes_allowed']}")
    if len(draws) > protocol["draws"]:
        violations.append(f"{len(draws)} draws sent, more than {protocol['draws']}")
    intervals = sorted((datetime.fromisoformat(c["started_utc"]).timestamp(),
                        datetime.fromisoformat(c["finished_utc"]).timestamp()) for c in calls if c["finished_utc"])
    union, current = 0.0, None
    for start, end in intervals:
        if current is None or start > current[1]:
            if current:
                union += current[1] - current[0]
            current = [start, end]
        else:
            current[1] = max(current[1], end)
    if current:
        union += current[1] - current[0]

    def total(rows):
        return {"calls": len(rows), "lost_or_failed": sum(r["status"] in ("lost", "infrastructure_error") for r in rows),
                "candidate_errors": sum(r["status"] == "candidate_error" for r in rows),
                "prompt_tokens_reported": sum(r["prompt_tokens"] or 0 for r in rows),
                "completion_tokens_reported": sum(r["completion_tokens"] or 0 for r in rows),
                "calls_without_usage": sum(r["prompt_tokens"] is None for r in rows),
                "truncated": sum(r["finish_reason"] == "length" for r in rows),
                "seconds": sum(r["seconds"] or 0.0 for r in rows),
                "max_prompt_tokens": max((r["prompt_tokens"] or 0 for r in rows), default=0),
                "max_completion_tokens": max((r["completion_tokens"] or 0 for r in rows), default=0)}

    return {"physical_calls": len(calls), "probes": total(probes), "draws": total(draws),
            "union_of_call_intervals_seconds": union,
            "first_call_utc": calls[0]["started_utc"] if calls else None,
            "last_answer_utc": max((c["finished_utc"] for c in calls if c["finished_utc"]), default=None),
            "calls": calls, "envelope_violations": violations, "token_count_mismatches": mismatches}
