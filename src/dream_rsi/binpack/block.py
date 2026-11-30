"""One bounded block: archives, revision, sealed predictions, fresh searches, blind measurement."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import random
import threading
import time

from ..agents import MODEL_ID, MODEL_REVISION
from ..core import Node, World, validate_action
from ..policy import Policy, PolicyError, PolicySession
from ..run import save, source_manifest
from .agent import lineage_request, prompt_hashes
from .panel import (HISTORICAL_NAME, HISTORICAL_PROVENANCE, PANEL_ORDER, PANEL_SIZE, distinctness, duplicates_of,
                    fixed_policies, historical_policy, tune_stop, validate_revision)
from .replay import (OFFICIAL_COMMIT, OFFICIAL_EVAL_SHA256, Rules, archive_diagnostics, branches, coverage,
                     frontier, observe, october, september)
from .task import BEST_FIT, WORKER, Evaluator, digest, make_streams

CONTROL = "fixed_stop"
EXTENSION = "independent_extension"
UNIFORM = {"family": "uniform", "capacity": 150, "low": 20, "high": 100, "items": 500, "count": 8}
DEFAULTS = {
    "schema": 1,
    "name": "binpack-20261130",
    "simulated": False,
    "preregistration_sha256": {
        "PREENREGISTREMENT.md": "fb57d02aa4d61b206e4e56e000a03922708425c40ae6b402ccd35948cb86f66f",
        "AMENDEMENT-01.md": "7f15d4aa204a089545d698e32db125689e75cb6398de553e77b1c0577d89fef0",
        "REPLI-REVISION.md": "e3d9a5b3d55de57f46095d8af5dab67e51699e0cd3b6c440cad77f93d2367bb9",
        "AMENDEMENT-02.md": "6118fef020fb9c7b679a653f69296f3981a0dcd636e56bddf89f3636c3184e39"},
    "master_seed": "binpack-20261130-block-1",
    "target": 101.0,
    "tie_tolerance": 1e-9,
    "workers": 2,
    "max_discoveries": 4,
    "archive_branch_lengths": [2, 2],
    "september": {"beta1": 0.01, "beta2": 0.01},
    "october": {"betas": [0.0, 0.25, 0.5, 0.75, 1.0], "deployed_beta": 0.5},
    "stop_grid": {"max_discoveries": [1, 2, 3, 4], "patience": [1, 2, 3, 4]},
    "revision": {"objective": "september"},
    "extension_calls": 13,
    "arm_caps": {"input_tokens": 100000, "output_tokens": 11000, "seconds": 1500},
    "extension_caps": {"input_tokens": 260000, "output_tokens": 32000, "seconds": 4500},
    "block_caps": {"occupancy_seconds": 10800, "reserve_seconds": 1200, "calls": 45,
                   "input_tokens": 600000, "output_tokens": 70000},
    "roles": {"discovery": {"max_tokens": 1200}, "development": {"max_tokens": 2400}},
    "call_max_seconds": 420,
    "call_min_seconds": 60,
    "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "thinking": False},
    "model": MODEL_ID,
    "model_revision": MODEL_REVISION,
    "base_url": "http://127.0.0.1:18000/v1",
    "sandbox": {"image": None, "response_timeout": 5.0, "total_timeout": 120.0},
    "streams": {"development": UNIFORM, "ranking": UNIFORM, "search": UNIFORM,
                "heldout": {**UNIFORM, "count": 20},
                "transfer": {"family": "weibull", "capacity": 100, "shape": 3.0, "scale": 45.0,
                             "items": 1000, "count": 10}},
}


class Halt(RuntimeError):
    """Controlled stop; completed work stays on disk and can be resumed."""


def utc(seconds=None):
    moment = datetime.now(timezone.utc) if seconds is None else datetime.fromtimestamp(seconds, timezone.utc)
    return moment.isoformat()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Ledger:
    """Append-only, hash-chained accounting of every call, evaluation and phase."""

    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self.events = []
        previous = ""
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                event = json.loads(line)
                body = {key: value for key, value in event.items() if key != "sha256"}
                if body["previous"] != previous or event["sha256"] != digest(body):
                    raise ValueError("ledger hash chain is broken")
                previous = event["sha256"]
                self.events.append(event)
        self._head = previous

    @property
    def head(self):
        return self._head

    def add(self, kind, bucket, **fields):
        with self._lock:
            event = {"index": len(self.events), "utc": utc(), "kind": kind, "bucket": bucket,
                     **fields, "previous": self._head}
            event["sha256"] = digest(event)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            self.events.append(event)
            self._head = event["sha256"]
            return event

    def usage(self, select=lambda event: True):
        """Physical cost; a call without reported usage is charged at its upper bound."""
        total = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "call_seconds": 0.0,
                 "candidate_errors": 0, "infrastructure_errors": 0, "lost_calls": 0, "bounded_usage_calls": 0,
                 "evaluations": 0, "valid_evaluations": 0, "invalid_evaluations": 0,
                 "evaluation_seconds": 0.0, "replay_seconds": 0.0, "policy_seconds": 0.0}
        finished = {event["call"] for event in self.events if event["kind"] == "call"}
        for event in self.events:
            if not select(event):
                continue
            if event["kind"] == "call" or (event["kind"] == "call_started" and event["call"] not in finished):
                lost = event["kind"] == "call_started"
                usage = None if lost else event["usage"]
                total["calls"] += 1
                total["lost_calls"] += lost
                total["bounded_usage_calls"] += usage is None
                total["input_tokens"] += usage["prompt_tokens"] if usage else event["input_bound"]
                total["output_tokens"] += usage["completion_tokens"] if usage else event["output_bound"]
                total["call_seconds"] += 0.0 if lost else event["seconds"]
                total["candidate_errors"] += not lost and event["status"] == "candidate_error"
                total["infrastructure_errors"] += not lost and event["status"] == "infrastructure_error"
            elif event["kind"] == "evaluation":
                total["evaluations"] += 1
                total["valid_evaluations"] += event["valid"]
                total["invalid_evaluations"] += not event["valid"]
                total["evaluation_seconds"] += event["seconds"]
            elif event["kind"] == "replay":
                total["replay_seconds"] += event["seconds"]
            elif event["kind"] == "policy":
                total["policy_seconds"] += event["seconds"]
        return total


class Block:
    def __init__(self, output, runtime, agent=None, now=time.time):
        self.output = Path(output)
        self.runtime = runtime
        self.agent = agent
        self.now = now
        self.protocol = load(self.output / "protocol.json")
        self.ledger = Ledger(self.output / "ledger.jsonl")
        sandbox = self.protocol["sandbox"]
        self.evaluator = Evaluator(runtime, sandbox["response_timeout"], sandbox["total_timeout"])
        p = self.protocol
        self.rules = Rules(workers=p["workers"], max_discoveries=p["max_discoveries"],
                           beta1=p["september"]["beta1"], beta2=p["september"]["beta2"],
                           betas=tuple(p["october"]["betas"]), deployed_beta=p["october"]["deployed_beta"])
        self._streams = {}
        self._roots = {}

    # Frozen inputs

    @staticmethod
    def prepare(output, overrides=None, sandbox_image=None, driver_image=None):
        output = Path(output)
        if (output / "ledger.jsonl").exists():
            raise ValueError("a ledger already exists; use a new directory")
        protocol = json.loads(json.dumps(DEFAULTS))
        for key, value in (overrides or {}).items():
            if key not in protocol:
                raise ValueError(f"unknown protocol key: {key}")
            if isinstance(protocol[key], dict):
                unknown = set(value) - set(protocol[key])
                if unknown:
                    raise ValueError(f"unknown protocol keys in {key}: {sorted(unknown)}")
                protocol[key].update(value)
            else:
                protocol[key] = value
        if sandbox_image:
            protocol["sandbox"]["image"] = sandbox_image
        if protocol["model"] != MODEL_ID:
            raise ValueError(f"the client requires the exact model {MODEL_ID}")
        if any(protocol["sampling"][key] != DEFAULTS["sampling"][key] for key in ("top_p", "top_k", "thinking")):
            raise ValueError("the client sends fixed top_p, top_k and thinking settings")
        if sum(protocol["archive_branch_lengths"]) < 2:
            raise ValueError("an archive needs at least two discoveries")
        if list(protocol["october"]["betas"]) != [0.0, 0.25, 0.5, 0.75, 1.0]:
            raise ValueError("the October score uses the five official beta values")
        if protocol["october"]["deployed_beta"] not in protocol["october"]["betas"]:
            raise ValueError("deployed_beta must be one of the swept betas")
        output.mkdir(parents=True, exist_ok=True)
        save(output / "protocol.json", protocol)
        save(output / "manifest.json", {**Block.frozen_inputs(protocol), "created_utc": utc(),
                                        "driver_image": driver_image, "python": platform.python_version(),
                                        "machine": platform.machine()})
        return protocol

    @staticmethod
    def frozen_inputs(protocol):
        arms = [*PANEL_ORDER[:PANEL_SIZE], CONTROL]
        random.Random(int(digest(f"{protocol['master_seed']}|order"), 16)).shuffle(arms)
        return {"schema": 1, "protocol_sha256": digest(protocol), "source_sha256": source_manifest(),
                "worker_sha256": digest(WORKER), "prompts_sha256": prompt_hashes(protocol),
                "official_commit": OFFICIAL_COMMIT, "official_eval_sha256": OFFICIAL_EVAL_SHA256,
                "streams_sha256": {name: digest([s.record() for s in make_streams(name, spec, protocol["master_seed"])])
                                   for name, spec in protocol["streams"].items()},
                "arm_order": arms, "root_sha256": digest(BEST_FIT),
                "fourth_arm_fallback": {**HISTORICAL_PROVENANCE, "name": HISTORICAL_NAME,
                                        "embedded_sha256": historical_policy().sha256,
                                        "position": "takes the revised slot in arm order and tie priority"},
                "fixed_policies_sha256": {name: policy.sha256 for name, policy in fixed_policies().items()},
                "seed_rule": "int(sha256(master_seed|owner|ordinal)[:8 hex], 16) % 2**31"}

    def verify(self):
        manifest = load(self.output / "manifest.json")
        expected = self.frozen_inputs(self.protocol)
        changed = [key for key, value in expected.items() if manifest.get(key) != value]
        if changed:
            raise ValueError(f"frozen inputs changed since prepare: {changed}")
        if self.protocol["sandbox"]["image"] != self.runtime.image:
            raise ValueError("runtime image differs from the frozen sandbox image")
        return manifest

    def streams(self, name):
        if name in ("heldout", "transfer") and not (self.output / "champions.json").exists():
            raise ValueError(f"{name} streams stay unused until champions are frozen")
        if name not in self._streams:
            self._streams[name] = make_streams(name, self.protocol["streams"][name], self.protocol["master_seed"])
        return self._streams[name]

    def seed(self, owner, ordinal):
        return int(digest(f"{self.protocol['master_seed']}|{owner}|{ordinal}")[:8], 16) % 2**31

    # Occupancy and caps

    def start_clock(self, started_utc=None):
        path = self.output / "clock.json"
        if path.exists():
            raise ValueError("the occupancy clock already runs")
        started = datetime.fromisoformat(started_utc).timestamp() if started_utc else self.now()
        if started > self.now() + 1:
            raise ValueError("the occupancy start cannot be in the future")
        seconds = self.protocol["block_caps"]["occupancy_seconds"]
        save(path, {"started_utc": utc(started), "deadline_utc": utc(started + seconds),
                    "started": started, "deadline": started + seconds})

    def generation_time_left(self):
        path = self.output / "clock.json"
        if not path.exists():
            raise ValueError("start the occupancy clock before any model call")
        return load(path)["deadline"] - self.protocol["block_caps"]["reserve_seconds"] - self.now()

    def block_refusal(self):
        if (self.output / "STOP").exists():
            return "operator_stop"
        if self.generation_time_left() < self.protocol["call_min_seconds"]:
            return "occupancy_deadline"
        return None

    def authorize(self, role, bounds, bucket, caps, arm_seconds):
        """How many of these calls fit every cap, charging each at its upper bound."""
        reason = self.block_refusal()
        if reason:
            return 0, f"block:{reason}"
        block, output_bound = self.protocol["block_caps"], self.protocol["roles"][role]["max_tokens"]
        spent = self.ledger.usage()
        buckets = (bucket, "arm:independent") if bucket == f"arm:{EXTENSION}" else (bucket,)
        own = self.ledger.usage(lambda event: event["bucket"] in buckets)
        if arm_seconds >= caps["seconds"]:
            return 0, "arm:seconds"
        for count, bound in enumerate(bounds):
            ahead = sum(bounds[:count + 1])
            checks = (("block:calls", spent["calls"] + count + 1, block["calls"]),
                      ("block:input_tokens", spent["input_tokens"] + ahead, block["input_tokens"]),
                      ("block:output_tokens", spent["output_tokens"] + (count + 1) * output_bound, block["output_tokens"]),
                      ("arm:input_tokens", own["input_tokens"] + ahead, caps["input_tokens"]),
                      ("arm:output_tokens", own["output_tokens"] + (count + 1) * output_bound, caps["output_tokens"]))
            for name, value, limit in checks:
                if value > limit:
                    return count, name
        return len(bounds), None

    # Model calls and evaluations

    def call(self, role, request, seed, bucket, owner, ordinal):
        bound = self.agent.input_bound(role, request) if role in self.protocol["roles"] else 1024
        output_bound = self.protocol["roles"].get(role, {"max_tokens": 64})["max_tokens"]
        timeout = min(self.protocol["call_max_seconds"], self.generation_time_left())
        identity = f"{owner}/{ordinal}/{len(self.ledger.events)}"
        common = {"call": identity, "role": role, "owner": owner, "ordinal": ordinal, "seed": seed,
                  "request_sha256": digest(request), "input_bound": bound, "output_bound": output_bound}
        self.ledger.add("call_started", bucket, **common)
        started = time.monotonic()
        try:
            generated = (self.agent.probe(seed, timeout) if role == "probe"
                         else self.agent.generate(role, request, seed, timeout))
        except RuntimeError as error:
            self.ledger.add("call", bucket, **common, status="infrastructure_error", usage=None,
                            seconds=time.monotonic() - started, error=str(error)[:500])
            raise Halt(f"infrastructure failure in {identity}: {error}") from error
        metadata = generated["metadata"]
        usage = metadata["usage"]
        if not usage or type(usage.get("prompt_tokens")) is not int or type(usage.get("completion_tokens")) is not int:
            usage = None
        self.ledger.add("call", bucket, **common, status=metadata["status"], usage=usage, agent_call=metadata["id"],
                        seconds=time.monotonic() - started)
        generated["usage"] = usage or {"prompt_tokens": bound, "completion_tokens": output_bound}
        return generated

    def evaluate(self, source, set_name, bucket, owner):
        result = self.evaluator.evaluate(source, self.streams(set_name), set_name)
        self.ledger.add("evaluation", bucket, owner=owner, stream_set=set_name, valid=result["valid"],
                        score=result["score"], source_sha256=digest(source),
                        seconds=result["metrics"]["evaluation_seconds"])
        return result

    def root(self, set_name):
        path = self.output / "roots" / f"{set_name}.json"
        if path.exists():
            record = load(path)
            return World.restore(record).root
        result = self.evaluate(BEST_FIT, set_name, "shared:root", f"root-{set_name}")
        if not result["valid"] or abs(result["score"] - 100.0) > 1e-9:
            raise RuntimeError(f"the Best Fit root must score 100, got {result}")
        node = Node.create("root", None, 0, BEST_FIT, "Best Fit.", result)
        save(path, World(f"root-{set_name}", (node,)).record())
        return node

    def expand(self, nodes, action, bucket, owner, set_name):
        """Generate the whole batch, then evaluate it: inference and scoring never overlap."""
        requests = [lineage_request(nodes, parent) for parent in action]
        seeds = [self.seed(owner, len(nodes) + offset) for offset in range(len(action))]
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=self.rules.workers) as executor:
            futures = [executor.submit(self.call, "discovery", request, seed, bucket, owner, len(nodes) + offset)
                       for offset, (request, seed) in enumerate(zip(requests, seeds))]
            failures = [future.exception() for future in futures]
        for failure in failures:
            if failure:
                raise failure
        generated = [future.result() for future in futures]
        generation_seconds = time.monotonic() - started
        children = []
        for offset, (parent, item) in enumerate(zip(action, generated)):
            if item.get("error"):
                result = {"valid": False, "score": 0.0, "metrics": {"evaluation_seconds": 0.0},
                          "diagnostics": item["error"][:300]}
            else:
                result = self.evaluate(item["source"], set_name, bucket, owner)
            ordinal = len(nodes) + offset
            children.append(Node.create(f"n{ordinal}", parent, ordinal, item["source"], item["proposal"], result,
                                        {"agent_call": item["metadata"]["id"], "status": item["metadata"]["status"],
                                         "usage": item["usage"], "request_sha256": digest(requests[offset])}))
        wall = time.monotonic() - started
        return tuple(children), {
            "calls": len(generated), "input_tokens": sum(item["usage"]["prompt_tokens"] for item in generated),
            "output_tokens": sum(item["usage"]["completion_tokens"] for item in generated),
            "wall_seconds": wall, "generation_wall_seconds": generation_seconds,
            "evaluations": sum(not item.get("error") for item in generated),
            "failures": sum(not child.record()["result"]["valid"] for child in children)}

    # Trees

    def grow(self, name, path, choose, limit, caps, bucket, set_name, policy_sha256="", seed_state=None):
        """Generator: one completed batch per step, checkpointed, resumable from its prefix."""
        if path.exists():
            state = load(path)
        elif seed_state is not None:
            state = {"name": name, "world": seed_state["world"], "steps": seed_state["steps"],
                     "seeded_discoveries": len(seed_state["world"]["nodes"]) - 1, "seeded_from": seed_state["name"]}
        else:
            root = replace(self.root(set_name), id="root", parent=None, ordinal=0)
            world = World(name, (root,), policy_sha256=policy_sha256)
            state = {"name": name, "world": world.record(), "steps": [], "seeded_discoveries": 0}
        if state.get("status") == "complete":
            return
        state.update(status="running", limit=limit, stream_set=set_name, bucket=bucket)
        state.pop("stop", None)
        world = World.restore(state["world"])
        nodes, batches = world.nodes[:1], ()
        for step in state["steps"]:
            action = choose(nodes, batches, limit)
            if list(action)[:len(step["batch"])] != step["batch"]:
                raise Halt(f"{name}: the policy did not reproduce its recorded prefix")
            nodes = world.nodes[:len(nodes) + len(step["batch"])]
            batches += (tuple(step["batch"]),)
        nodes = world.nodes

        def checkpoint():
            state["world"] = replace(world, id=name, nodes=nodes, batches=batches).record()
            save(path, state)

        def finish(stop, complete):
            made = len(nodes) - 1
            state.update(stop=stop, status="complete" if complete else "interrupted",
                         offered=limit if complete else made)
            checkpoint()

        while True:
            made = len(nodes) - 1
            if made >= limit:
                finish("max_discoveries", True)
                return
            started = time.monotonic()
            try:
                action = choose(nodes, batches, limit)
            except PolicyError as error:
                state["policy_error"] = str(error)[:500]
                finish("policy_error", True)
                return
            policy_seconds = time.monotonic() - started
            self.ledger.add("policy", bucket, owner=name, seconds=policy_seconds, action=list(action))
            if not action:
                finish("policy_stop", True)
                return
            bounds = [self.agent.input_bound("discovery", lineage_request(nodes, parent)) for parent in action]
            spent_seconds = sum(step["cost"]["wall_seconds"] for step in state["steps"])
            allowed, reason = self.authorize("discovery", bounds, bucket, caps, spent_seconds)
            if not allowed:
                finish(reason, reason.startswith("arm:"))
                return
            action = list(action)[:allowed]
            try:
                children, cost = self.expand(nodes, action, bucket, name, set_name)
            except Halt as error:
                state["interruption"] = str(error)[:500]
                finish("infrastructure", False)
                raise
            nodes += children
            batches += (tuple(action),)
            state["steps"].append({"batch": action, "paid": len(children), "scores": [c.score for c in children],
                                   "children": [c.id for c in children], "cost": cost, "truncated_by": reason,
                                   "finished_utc": utc()})
            checkpoint()
            yield

    def policy_search(self, name, policy, limit, caps, bucket, seed_state=None):
        path = self.output / "searches" / f"{name}.json"
        rules = replace(self.rules, max_discoveries=limit)
        with ExitStack() as stack:
            sessions = []

            def choose(nodes, batches, limit):
                if not sessions:
                    sessions.append(stack.enter_context(
                        PolicySession(self.runtime, policy, timeout=rules.policy_timeout)))
                made = len(nodes) - 1
                visible = observe(nodes, batches, made, rules, rules.deployed_beta, frontier(nodes))
                return list(validate_action(sessions[0].select(visible), nodes, rules.workers))[:limit - made]

            yield from self.grow(name, path, choose, limit, caps, bucket, "search", policy.sha256, seed_state)

    def collect_archive(self, name):
        lengths = self.protocol["archive_branch_lengths"]

        def choose(nodes, batches, limit):
            chains = branches(World("plan", nodes))
            plan = []
            for attempt in range(max(lengths)):
                for branch, length in enumerate(lengths):
                    if attempt < length:
                        plan.append((branch, attempt))
            done = {(b, a): node.id for b, chain in enumerate(chains) for a, node in enumerate(chain)}
            pending = [cell for cell in plan if cell not in done]
            if not pending:
                return []
            wave = [cell for cell in pending if cell[1] == pending[0][1]][:self.rules.workers]
            return ["root" if attempt == 0 else done[(branch, attempt - 1)] for branch, attempt in wave]

        path = self.output / "archives" / f"{name}.json"
        for _ in self.grow(name, path, choose, sum(lengths), self.protocol["arm_caps"],
                           f"shared:archive-{name}", name):
            pass
        state = load(path)
        if state["status"] != "complete" or state["stop"] != "max_discoveries":
            raise Halt(f"archive {name} is incomplete: {state['stop']}")
        return World.restore(state["world"])

    def archive(self, name):
        state = load(self.output / "archives" / f"{name}.json")
        if state["status"] != "complete" or state["stop"] != "max_discoveries":
            raise ValueError(f"archive {name} is not complete")
        return World.restore(state["world"])

    # Phases

    def collect(self):
        self.verify()
        if (self.output / "sealed.json").exists():
            raise ValueError("the block is sealed; archives are closed")
        for name in ("development", "ranking"):
            self.collect_archive(name)
        return self.revise()

    def replayed(self, bucket, label, function):
        started = time.monotonic()
        value = function()
        self.ledger.add("replay", bucket, label=label, seconds=time.monotonic() - started)
        return value

    def revise(self):
        path = self.output / "revision.json"
        if path.exists():
            return load(path)
        world = self.archive("development")
        fixed = fixed_policies()
        feedback = []
        for name, policy in fixed.items():
            replayed = self.replayed("development:revision", name,
                                     lambda: september(world, policy, self.runtime, self.rules))
            scored = self.replayed("development:revision", name,
                                   lambda: october([world], policy, self.runtime, self.rules))
            feedback.append({"policy": name, "september_score": replayed["score"],
                             "october_reward": scored["reward"], "batches": replayed["batches"],
                             "revealed_programs": replayed["revealed"], "best_quality": replayed["best_quality"],
                             "stop": replayed["stop"], "coverage": coverage(replayed)["fraction"]})
        cells = [{"id": node.id, "parent": node.parent, "branch": branch, "attempt": attempt,
                  "score": node.score, "valid": node.record()["result"]["valid"],
                  "diagnostics": node.record()["result"]["diagnostics"]}
                 for branch, chain in enumerate(branches(world)) for attempt, node in enumerate(chain)]
        request = {"archive": {"root_score": world.root.score, "programs": cells},
                   "config": {"workers": self.rules.workers, "max_discoveries": self.rules.max_discoveries,
                              "beta1": self.rules.beta1, "beta2": self.rules.beta2},
                   "current_policy": {"name": "fixed_september", "source": fixed["fixed_september"].source},
                   "replays": feedback}
        allowed, reason = self.authorize("development", [self.agent.input_bound("development", request)],
                                         "development:revision", self.protocol["arm_caps"], 0)
        if not allowed:
            raise Halt(f"revision refused: {reason}")
        generated = self.call("development", request, self.seed("revision", 0), "development:revision", "revision", 0)
        policy = Policy("revised", generated["source"])
        record = {"source": policy.source, "sha256": policy.sha256, "proposal": generated["proposal"],
                  "agent_call": generated["metadata"]["id"], "usage": generated["usage"]}
        if generated.get("error"):
            record.update(status="invalid", reason=generated["error"], duplicate_of=[])
        else:
            record.update(self.replayed("development:revision", "validation", lambda: validate_revision(
                policy, world, self.runtime, self.rules)))
        record["cost"] = self.ledger.usage(lambda event: event["bucket"] == "development:revision")
        save(path, record)
        self.ledger.add("revision", "development:revision", status=record["status"], reason=record["reason"],
                        policy_sha256=record["sha256"])
        return record

    def panel(self):
        """The accepted revision, else the pre-registered historical arm if it is itself distinct."""
        record = load(self.output / "revision.json")
        policies = fixed_policies()
        fourth = {"local_revision_status": record["status"], "local_revision_reason": record["reason"],
                  "local_revision_sha256": record["sha256"], "local_revision_cost": record["cost"],
                  "local_revision_duplicate_of": record["duplicate_of"], "fallback_applied": False}
        if record["status"] == "accepted":
            policies["revised"] = Policy("revised", record["source"])
            fourth["arm"] = "revised"
        else:
            fallback = historical_policy()
            distinct = distinctness({**policies, HISTORICAL_NAME: fallback}, self.runtime, self.rules)
            fourth.update(fallback_applied=True, historical=HISTORICAL_PROVENANCE, arm=None,
                          historical_duplicate_of=duplicates_of(HISTORICAL_NAME, distinct),
                          local_revision_classification="undefined" if record["status"] == "invalid" else "duplicate")
            if not fourth["historical_duplicate_of"]:
                policies[HISTORICAL_NAME] = fallback
                fourth["arm"] = HISTORICAL_NAME
        fourth["distinct_policies"] = len(policies)
        return policies, fourth

    def freeze(self, accept_warnings=False):
        manifest = self.verify()
        path = self.output / "sealed.json"
        if path.exists():
            raise ValueError("already sealed")
        if any((self.output / "searches").glob("*.json")):
            raise ValueError("fresh searches exist before the seal")
        development, ranking = self.archive("development"), self.archive("ranking")
        policies, fourth = self.panel()
        control, tuning = self.replayed("development:stop-tuning", "stop-tuning", lambda: tune_stop(
            (development,), self.runtime, self.rules, self.protocol["target"], self.protocol["stop_grid"]))
        warnings, blocking = [], []
        if fourth["fallback_applied"]:
            warnings.append(f"local revision {fourth['local_revision_status']}: {fourth['local_revision_reason']}; "
                            f"fourth arm is {fourth['arm']}")
        if len(policies) < PANEL_SIZE:
            blocking.append(f"panel incomplete: only {len(policies)} distinct policies, no further draw allowed")
        predictions = {}
        for name, policy in policies.items():
            try:
                sept = self.replayed("comparison:replay-scores", f"september/{name}",
                                     lambda: september(ranking, policy, self.runtime, self.rules))
                octo = self.replayed("comparison:replay-scores", f"october/{name}",
                                     lambda: october([ranking], policy, self.runtime, self.rules))
                cover = coverage(sept)
                covered = [r["covered"] for r in sept["requests"] if not r["after_end_of_archive"]]
                predictions[name] = {
                    "policy_sha256": policy.sha256, "september": sept["score"], "october": octo["reward"],
                    "quality_only": sept["best_quality"],
                    "october_undefined_reason": octo["undefined_reason"],
                    "october_official_returned_reward": octo["official_returned_reward"],
                    "october_is_sentinel": octo["is_sentinel"],
                    "october_deployed_beta_reward": octo["deployed_beta_reward"],
                    "october_masked_requests": sum(t["masked_requests"] for t in octo["trajectories"]),
                    "coverage": {**cover, "fraction_before_end_of_archive":
                                 sum(covered) / len(covered) if covered else None},
                    "september_detail": sept, "october_detail": octo}
                if octo["undefined_reason"]:
                    warnings.append(f"{name}: October score undefined ({octo['undefined_reason']})")
                if cover["fraction"] is not None and cover["fraction"] < 0.8:
                    warnings.append(f"{name}: {cover['covered_by_same_lineage']}/{cover['requests']} requests covered")
            except PolicyError as error:
                predictions[name] = {"policy_sha256": policy.sha256, "september": None, "october": None,
                                     "quality_only": None, "error": str(error)[:500]}
                warnings.append(f"{name}: replay failed ({error})")
        distinct = self.replayed("comparison:distinctness", "panel", lambda: distinctness(
            {**policies, CONTROL: control}, self.runtime, self.rules, (development, ranking)))
        for pair in distinct["pairs"]:
            if pair["same_on_synthetic"] or pair["same_source"]:
                (warnings if CONTROL in pair["pair"] else blocking).append(
                    f"{pair['pair'][0]} and {pair['pair'][1]} behave identically on synthetic trees")
            elif pair["same_on_archives"]:
                warnings.append(f"{pair['pair'][0]} and {pair['pair'][1]} coincide on the recorded archives")
        rankings = {score: self.ranking({n: p[score] for n, p in predictions.items()})
                    for score in ("september", "october", "quality_only")}
        for score, ranked in rankings.items():
            if ranked["undefined"]:
                warnings.append(f"{score}: undefined for {ranked['undefined']}")
            if len(ranked["first"]) > 1:
                warnings.append(f"{score}: tied first {ranked['first']}")
        diagnostics = [archive_diagnostics(world) for world in (development, ranking)]
        if blocking and not accept_warnings:
            raise ValueError("refusing to seal without --accept-warnings: " + "; ".join(blocking))
        sealed = {"schema": 1, "sealed_utc": utc(), "simulated": self.protocol["simulated"],
                  "manifest_sha256": digest(manifest), "protocol_sha256": digest(self.protocol),
                  "ledger_head": self.ledger.head,
                  "archives_sha256": {name: digest(world.record()) for name, world in
                                      (("development", development), ("ranking", ranking))},
                  "target": self.protocol["target"],
                  "policies": {name: {"sha256": policy.sha256, "source": policy.source}
                               for name, policy in {**policies, CONTROL: control}.items()},
                  "panel": list(policies), "fourth_arm": fourth, "stop_tuning": tuning, "predictions": predictions, "rankings": rankings,
                  "distinctness": distinct, "archive_diagnostics": diagnostics,
                  "arm_order": [arm for arm in (fourth["arm"] if slot == "revised" else slot
                                                for slot in manifest["arm_order"]) if arm],
                  "warnings": warnings, "blocking_warnings_accepted": blocking,
                  "cost_before_seal": self.ledger.usage(),
                  "october_scope": {
                      "called": "_pareto_summary and _trace_auc executed from the pinned official eval.py",
                      "ported": "TraceEnv replay legality, batch order, ceil(batch/workers) rounds, best_so_far from 0",
                      "quality_scale": "raw Q divided by the best recorded Q of the archive, clipped to [0, 1]",
                      "root": "excluded; it is the official baseline, not a cell",
                      "reference_budget": "recorded discoveries of the archive",
                      "policy_budget": "the same cap on requested discoveries as online; official eval passes none",
                      "unavailable_parents": "hidden from legal_parents; a request for one is dropped and counted"}}
        save(path, sealed)
        seal = digest(sealed)
        self.ledger.add("sealed", "comparison:seal", seal_sha256=seal)
        return seal, sealed

    def ranking(self, values):
        tolerance = self.protocol["tie_tolerance"]
        undefined = [name for name in values if values[name] is None]
        defined = {name: value for name, value in values.items() if value is not None}
        ordered = sorted(defined, key=lambda name: (-defined[name], PANEL_ORDER.index(name)))
        first = [name for name in PANEL_ORDER
                 if name in defined and defined[name] >= max(defined.values()) - tolerance] if defined else []
        return {"values": values, "order": ordered, "first": first, "convention_pick": first[0] if first else None,
                "undefined": undefined}

    def sealed(self, seal):
        self.verify()
        sealed = load(self.output / "sealed.json")
        if digest(sealed) != seal:
            raise ValueError("the provided seal does not match sealed.json")
        if not any(e["kind"] == "sealed" and e["seal_sha256"] == seal for e in self.ledger.events):
            raise ValueError("the seal is absent from the ledger")
        for name, expected in sealed["archives_sha256"].items():
            if digest(self.archive(name).record()) != expected:
                raise ValueError(f"archive {name} changed after the seal")
        policies = {name: Policy(name, item["source"]) for name, item in sealed["policies"].items()}
        if any(policies[name].sha256 != item["sha256"] for name, item in sealed["policies"].items()):
            raise ValueError("a sealed policy does not match its hash")
        return sealed, policies

    def closed(self):
        return any(event["kind"] == "generation_closed" for event in self.ledger.events)

    def online(self, seal):
        """Fresh searches, one batch per arm in turn so a shared deadline exposes arms evenly."""
        sealed, policies = self.sealed(seal)
        if self.closed():
            raise ValueError("generation is closed")
        self.ledger.add("phase", "comparison:seal", phase="online", seal_sha256=seal)
        self.root("search")
        active = [(arm, self.policy_search(arm, policies[arm], self.rules.max_discoveries,
                                           self.protocol["arm_caps"], f"arm:{arm}")) for arm in sealed["arm_order"]]
        try:
            while active:
                for item in list(active):
                    try:
                        next(item[1])
                    except StopIteration:
                        active.remove(item)
        finally:
            for _, search in active:
                search.close()
        return {arm: load(self.output / "searches" / f"{arm}.json")["stop"] for arm in sealed["arm_order"]}

    def extend(self, seal):
        """Continue the independent trajectory to the selector budget, only after every sealed arm."""
        sealed, policies = self.sealed(seal)
        if self.closed():
            raise ValueError("generation is closed")
        for arm in sealed["arm_order"]:
            if load(self.output / "searches" / f"{arm}.json")["status"] != "complete":
                raise ValueError(f"{arm} is not complete; the extension must wait")
        base = load(self.output / "searches" / "independent.json")
        for _ in self.policy_search(EXTENSION, policies["independent"], self.protocol["extension_calls"],
                                    self.protocol["extension_caps"], f"arm:{EXTENSION}", seed_state=base):
            pass
        return load(self.output / "searches" / f"{EXTENSION}.json")["stop"]

    def measure(self, seal, accept_interrupted=False, after_deadline=False):
        """Close generation, freeze champions, then score them once on unseen streams."""
        sealed, _ = self.sealed(seal)
        late = self.now() > load(self.output / "clock.json")["deadline"]
        if late and not after_deadline:
            raise ValueError("the occupancy deadline has passed; --after-deadline records a late CPU measurement")
        names = list(sealed["arm_order"])
        if (self.output / "searches" / f"{EXTENSION}.json").exists():
            names.append(EXTENSION)
        states = {name: load(self.output / "searches" / f"{name}.json") for name in names
                  if (self.output / "searches" / f"{name}.json").exists()}
        pending = [name for name in names if name not in states or states[name]["status"] != "complete"]
        if pending and not accept_interrupted:
            raise ValueError(f"searches are not complete: {pending}")
        if not self.closed():
            self.ledger.add("generation_closed", "comparison:seal", pending=pending)
        path = self.output / "champions.json"
        if not path.exists():
            champions = {name: self.champion(state) for name, state in states.items()}
            save(path, {"frozen_utc": utc(), "seal_sha256": seal, "champions": champions})
        record = load(path)
        self.ledger.add("champions", "comparison:seal", champions_sha256=digest(record), after_deadline=late)
        results = load(self.output / "transfer.json") if (self.output / "transfer.json").exists() else {}
        sources = {"root": BEST_FIT, **{name: item["source"] for name, item in record["champions"].items()}}
        for source in sources.values():
            for set_name in ("heldout", "transfer"):
                entry = results.setdefault(digest(source), {})
                if set_name not in entry:
                    entry[set_name] = self.evaluate(source, set_name, f"measurement:{set_name}", "champions")
                    save(self.output / "transfer.json", results)
        return results

    def champion(self, state):
        nodes = World.restore(state["world"]).nodes
        best = nodes[0]
        for node in nodes[1:]:
            if node.record()["result"]["valid"] and node.score > best.score + self.protocol["tie_tolerance"]:
                best = node
        return {"node": best.id, "score": best.score, "source": best.source, "source_sha256": digest(best.source)}

