"""Prospective replay campaign on covering worlds: frozen inputs, seal, design, pilot gates, sealed rankings,
confirmation looks at 12 and 32 fresh worlds, per-look blind measurement, analysis and recount."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import threading
import time

from dream_rsi.agents import MODEL_ID, MODEL_REVISION, _RESPONSE_FORMAT
from dream_rsi.binpack.block import Ledger
from dream_rsi.binpack.replay import OFFICIAL_COMMIT, OFFICIAL_EVAL_SHA256
from dream_coloring.bench import Halt, classify, extract, load, merge, save, seed_for, utc
from dream_coloring.graphs import digest
from dream_coloring.grammar import parse, specification

from . import analysis, controls
from .agent import (BOUNDARY_SLACK, PARENT_SOURCE_TOKEN_BOUND, mutation_request, prompt_hashes, revision_request,
                    tree_rows, worst_case_bodies)
from .policies import (FALLBACK, FIXED_PANEL, INCUMBENT, ORIGINS, PANEL_ORDER, REVISED, SECONDARY, SpecError,
                       canonical, parse_spec, spec_sha256)
from .ranking import (covering_checks, covering_world_summary, leave_one_archive_out, pair_predictions,
                      random_archive_diagnostic)
from .replay import BETAS, WORKERS, official
from .search import online, recorder_chooser
from .task import Lot, disjoint, excluded_fingerprints, score_source
from .world import as_archive, final_program, rollout

VERSION = "coloring-replay-v1.1"
REPLICATION_EXCLUSION_SHA256 = "ef856746b4969c78648829c8b2a710edb2b6602db6b7b9ceca4acc77f100efa4"
GROUPS = ("design", "pilot", "rank", "diag", "confirm1", "confirm2")
DEFAULTS = {
    "schema": 1,
    "version": VERSION,
    "amendments": [
        {"id": "F1", "source": "Fable's review of v1.0 (C1), applied by scout's decision before any seal or call",
         "change": "gains and their standard deviation count as zero within 1e-9, so identical outcomes under "
                   "non-uniform weights give identical_outcomes instead of a rounding-residue verdict"},
        {"id": "F2", "source": "Fable's review of v1.0 (C2), applied by scout's decision before any seal or call",
         "change": "look 1 continues to look 2 when either the nominal or the guard reading is indeterminate or "
                   "replay_helps; looks, levels, cap of 32 worlds, lots, seeds, panel and thresholds unchanged"}],
    "name": "coloring-replay-1",
    "simulated": False,
    "master_seed": "dream-coloring-replay-v1",
    "root": "sat, deg",
    "budget": 8,
    "workers": WORKERS,
    "worlds": {"design": 1, "pilot": 3, "rank": 8, "confirm": 32},
    "looks": [{"worlds": 12, "level": 0.99, "conservative_level": 0.995},
              {"worlds": 32, "level": 0.96, "conservative_level": 0.99}],
    "diagnostic_archives": {"count": 6, "calls": 16,
                            "recorder": "uniform over the root and every valid node, one frozen seed per call"},
    "graphs": {"working": 1024, "blind": 4096},
    "delta": 1 / 32,
    "roles": {"mutation": {"max_input_tokens": 2048, "max_output_tokens": 384},
              "revision": {"max_input_tokens": 3072, "max_output_tokens": 512},
              "probe": {"max_input_tokens": 256, "max_output_tokens": 64}},
    "probes_allowed": 6,
    "call_max_seconds": 300,
    "max_consecutive_lost": 3,
    "lost_fraction_break": 0.05,
    "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "thinking": False},
    "model": MODEL_ID,
    "model_revision": MODEL_REVISION,
    "base_url": "http://127.0.0.1:18000/v1",
    "panel": FIXED_PANEL,
    "secondary_policies": SECONDARY,
    "panel_origins": ORIGINS,
    "fallback": {"name": FALLBACK[0], "spec": FALLBACK[1]},
    "incumbent": INCUMBENT,
    "ranking": {"primary": "official October reward (pinned eval.py _pareto_summary/_trace_auc), masked replay, "
                           "five betas, W = 1, node score = colors saved vs DSATUR on the world's working graphs, "
                           "on each of the 28 pairs of the 8 ranking worlds; weight of a policy = its frequency in "
                           "the top set, ties sharing one unit equally",
                "official_commit": OFFICIAL_COMMIT, "official_eval_sha256": OFFICIAL_EVAL_SHA256,
                "betas": list(BETAS), "unidentified": "more than half of the pairs fully tied"},
    "pilot_gates": {"minimum_distinguishable": 4, "minimum_valid_fraction": 0.5, "minimum_improving_cells": 1},
    "synthetic_controls": {"campaigns": 40, "fresh_worlds": 12},
    "replication_exclusion_sha256": REPLICATION_EXCLUSION_SHA256,
}
REAL_OVERRIDES = frozenset({"name", "base_url", "call_max_seconds"})


def world_names(protocol, group):
    if group == "diag":
        return [f"diag-a{i:02d}" for i in range(protocol["diagnostic_archives"]["count"])]
    if group in ("confirm1", "confirm2"):
        first = protocol["looks"][0]["worlds"]
        indices = range(first) if group == "confirm1" else range(first, protocol["looks"][1]["worlds"])
        return [f"confirm-w{i:02d}" for i in indices]
    return [f"{group}-w{i:02d}" for i in range(protocol["worlds"][group])]


def lot_names(protocol):
    for group in GROUPS:
        for world in world_names(protocol, group):
            yield f"{world}-work", protocol["graphs"]["working"]
            if group in ("pilot", "confirm1", "confirm2"):
                yield f"{world}-blind", protocol["graphs"]["blind"]


def code_manifest():
    root = Path(__file__).resolve().parents[3]
    files = (sorted((root / "src").rglob("*.py")) + sorted((root / "replay" / "src").rglob("*.py"))
             + sorted((root / "scripts").glob("coloring_*.py")))
    return {str(path.relative_to(root)): digest(path.read_bytes().decode("utf-8")) for path in files
            if "__pycache__" not in path.parts}


class Campaign:
    def __init__(self, output, agent=None):
        self.output = Path(output)
        self.protocol = load(self.output / "protocol.json")
        self.ledger = Ledger(self.output / "ledger.jsonl")
        self.agent = agent
        self._lots = {}
        self._lock = threading.Lock()
        self._lost_streak = 0
        self._halt = threading.Event()

    # Frozen inputs

    @staticmethod
    def prepare(output, overrides=None, simulated=False, replication_file=None):
        output = Path(output)
        if (output / "ledger.jsonl").exists() or (output / "protocol.json").exists():
            raise ValueError(f"{output} already holds a campaign; use a new directory")
        if not simulated and set(overrides or {}) - REAL_OVERRIDES:
            raise ValueError(f"a real campaign may only set {sorted(REAL_OVERRIDES)}")
        protocol = merge(json.loads(json.dumps(DEFAULTS)), overrides or {})
        protocol["simulated"] = bool(simulated)
        if simulated and protocol["master_seed"] == DEFAULTS["master_seed"]:
            protocol["master_seed"] = "dream-coloring-replay-simulated-v1"
            protocol["name"] = "simulated-" + protocol["name"]
        if not simulated:
            if replication_file is None:
                raise ValueError("a real campaign needs --exclude, the replication's excluded-from-future.txt")
            if digest(Path(replication_file).read_bytes().decode("ascii")) != protocol["replication_exclusion_sha256"]:
                raise ValueError("the replication exclusion file differs from the pinned SHA-256")
        if protocol["model"] != MODEL_ID or protocol["model_revision"] != MODEL_REVISION:
            raise ValueError(f"the adapter requires {MODEL_ID} at {MODEL_REVISION}")
        parse(protocol["root"])
        output.mkdir(parents=True, exist_ok=True)
        save(output / "protocol.json", protocol)
        started = time.monotonic()
        owners, replication = excluded_fingerprints(replication_file)
        identities = []

        def lots():
            for name, count in lot_names(protocol):
                lot = Lot(protocol["master_seed"], name, count)
                identities.append(lot.identity())
                yield lot
        clashes = disjoint(lots(), owners)
        save(output / "lots.json", identities)
        synthetic = controls.run(**protocol["synthetic_controls"], delta=protocol["delta"])
        checks = {"lots_disjoint_up_to_relabelling": {"passed": not clashes, "clashes": clashes[:20],
                                                      "excluded_graphs": len(owners),
                                                      "replication_fingerprints": len(replication)},
                  "synthetic_controls": synthetic}
        save(output / "controls.json", {"passed": all(item["passed"] for item in checks.values()), "checks": checks,
                                        "seconds": time.monotonic() - started})
        save(output / "request.json", worst_case_bodies(protocol, protocol["panel"]))
        campaign = Campaign(output)
        manifest = {**campaign.frozen_inputs(), "created_utc": utc(), "python": platform.python_version(),
                    "machine": platform.machine(), "platform": platform.platform(),
                    "driver_image": os.environ.get("DREAM_REPLAY_DRIVER_IMAGE"),
                    "serving_image": os.environ.get("DREAM_REPLAY_SERVING_IMAGE")}
        save(output / "manifest.json", manifest)
        campaign.ledger.add("prepared", "setup", manifest_sha256=digest(manifest),
                            controls_passed=load(output / "controls.json")["passed"])
        return campaign

    def frozen_inputs(self):
        p = self.protocol
        return {"schema": 1, "version": p["version"], "protocol_sha256": digest(p), "code_sha256": code_manifest(),
                "grammar_sha256": digest(specification()), "prompt_sha256": prompt_hashes(),
                "response_format_sha256": digest(_RESPONSE_FORMAT),
                "lots_sha256": digest(load(self.output / "lots.json")),
                "request_sha256": digest(load(self.output / "request.json")),
                "controls_sha256": digest(load(self.output / "controls.json")),
                "panel_sha256": {name: spec_sha256(spec) for name, spec in p["panel"].items()},
                "worlds": {group: world_names(p, group) for group in GROUPS}}

    def verify(self, lots=False):
        manifest = load(self.output / "manifest.json")
        expected = self.frozen_inputs()
        differences = [key for key in expected if manifest.get(key) != expected[key]]
        if differences:
            raise ValueError(f"frozen inputs differ from the manifest: {differences}")
        if lots:
            for record, (name, count) in zip(load(self.output / "lots.json"), lot_names(self.protocol)):
                if Lot(self.protocol["master_seed"], name, count).identity() != record:
                    raise ValueError(f"lot {name} no longer regenerates exactly")
        return manifest

    def lot(self, name):
        with self._lock:
            if name not in self._lots:
                count = dict(lot_names(self.protocol))[name]
                lot = Lot(self.protocol["master_seed"], name, count)
                stored = next(item for item in load(self.output / "lots.json") if item["name"] == name)
                if lot.identity() != stored:
                    raise ValueError(f"lot {name} differs from its frozen identity")
                self._lots[name] = lot
            return self._lots[name]

    def release(self, name):
        with self._lock:
            self._lots.pop(name, None)

    # Tokens and seal

    def record_tokens(self, raw):
        if (self.output / "tokens.json").exists():
            raise ValueError("tokens are already recorded")
        request = load(self.output / "request.json")
        if raw.get("request_sha256") != digest(request):
            raise ValueError("the token count was made on another request file")
        if raw.get("method") != ("simulated_estimate" if self.protocol["simulated"] else "pinned_tokenizer"):
            raise ValueError("a real campaign needs the pinned tokenizer count")
        counts = raw.get("input_tokens", {})
        if any(type(counts.get(role)) is not int or counts[role] <= 0 for role in request):
            raise ValueError("an exact count is missing")
        bounds = {"mutation": counts["mutation"] + PARENT_SOURCE_TOKEN_BOUND + BOUNDARY_SLACK,
                  "revision": counts["revision"] + BOUNDARY_SLACK, "probe": counts["probe"]}
        within = {role: bounds[role] <= self.protocol["roles"][role]["max_input_tokens"] for role in bounds}
        record = {**raw, "upper_bounds": bounds, "within_caps": within, "recorded_utc": utc(),
                  "bound_rule": "mutation: empty parent source + 600 (a valid parent key has at most 300 ASCII "
                                "characters, at most 2 JSON bytes each) + 8; revision: widest rows + 8"}
        save(self.output / "tokens.json", record)
        self.ledger.add("tokens", "setup", tokens_sha256=digest(record), bounds=bounds, within_caps=within)
        return record

    def simulated_tokens(self):
        request = load(self.output / "request.json")
        return {"method": "simulated_estimate", "request_sha256": digest(request),
                "input_tokens": {role: sum(len(m["content"].encode()) for m in item["body"]["messages"]) // 4
                                 for role, item in request.items()}}

    def sealed(self):
        return next((e for e in self.ledger.events if e["kind"] == "sealed"), None)

    def seal(self):
        if self.sealed():
            raise ValueError("the campaign is already sealed")
        manifest = self.verify(lots=True)
        problems = []
        if not load(self.output / "controls.json")["passed"]:
            problems.append("CPU controls failed")
        if not (self.output / "tokens.json").exists():
            problems.append("no recorded token count")
        elif not all(load(self.output / "tokens.json")["within_caps"].values()):
            problems.append("a worst-case request exceeds its input-token cap")
        if self._events("call_started"):
            problems.append("a model call precedes the seal")
        if problems:
            raise ValueError("cannot seal: " + "; ".join(problems))
        p = self.protocol
        sealed = {"version": p["version"], "name": p["name"], "simulated": p["simulated"],
                  "manifest_sha256": digest(manifest), "tokens_sha256": digest(load(self.output / "tokens.json")),
                  "controls_sha256": manifest["controls_sha256"], "code_sha256": digest(manifest["code_sha256"]),
                  "lots_sha256": manifest["lots_sha256"], "worlds": manifest["worlds"],
                  "analysis": {"delta": p["delta"], "looks": p["looks"],
                               "primary": "mean over fresh confirmation worlds of (uniform panel mean - sealed "
                                          "replay weights) blind colors per graph; t interval at the look's level; "
                                          "Fable's exclusive verdicts; conservative level guards rejections"},
                  "sealed_utc": utc()}
        save(self.output / "sealed.json", sealed)
        seal = digest(sealed)
        self.ledger.add("sealed", "setup", seal_sha256=seal)
        return seal, sealed

    def check_seal(self, seal):
        event = self.sealed()
        if event is None or digest(load(self.output / "sealed.json")) != event["seal_sha256"] \
                or seal != event["seal_sha256"]:
            raise ValueError("wrong or missing seal")
        self.verify()

    # Calls

    def _events(self, kind, **match):
        return [e for e in self.ledger.events if e["kind"] == kind and all(e.get(k) == v for k, v in match.items())]

    def call(self, role, request, seed, bucket, slot):
        if self._halt.is_set():
            raise Halt("stopped after transport failures")
        if (self.output / "STOP").exists():
            raise Halt("STOP file present")
        common = {"call": f"{bucket}/{slot}", "role": role, "slot": slot, "seed": seed,
                  "output_bound": self.protocol["roles"][role]["max_output_tokens"],
                  "input_bound": load(self.output / "tokens.json")["upper_bounds"][role]}
        started_event = self.ledger.add("call_started", bucket, **common)
        started = time.monotonic()
        try:
            generated = self.agent.ask(role, request, seed, self.protocol["call_max_seconds"])
        except RuntimeError as error:
            self.ledger.add("call", bucket, **common, status="infrastructure_error", usage=None,
                            seconds=time.monotonic() - started, started_utc=started_event["utc"],
                            cause=classify(str(error)), error=str(error)[:500])
            with self._lock:
                self._lost_streak += 1
                if self._lost_streak >= self.protocol["max_consecutive_lost"]:
                    self._halt.set()
            return {"status": "lost", "cause": classify(str(error)), "candidate": None, "usage": None,
                    "agent_call": None}
        with self._lock:
            self._lost_streak = 0
        metadata = generated["metadata"]
        log = load(self.output / "agent_calls" / f"{metadata['id']}-{role}.json")
        decoded = extract(log)
        usage = metadata["usage"]
        within = None
        if usage and type(usage.get("prompt_tokens")) is int:
            within = usage["prompt_tokens"] <= self.protocol["roles"][role]["max_input_tokens"]
        self.ledger.add("call", bucket, **common, status=metadata["status"], usage=usage, agent_call=metadata["id"],
                        seconds=time.monotonic() - started, started_utc=started_event["utc"],
                        finish_reason=decoded["finish_reason"], http_status=log.get("http_status"),
                        response_sha256=digest(log.get("response_body_base64", "")),
                        request_sha256=digest(log["request"]), within_input_cap=within,
                        error=generated.get("error"))
        candidate = None if generated.get("error") else {"source": generated["source"],
                                                         "proposal": generated["proposal"]}
        return {"status": "candidate" if candidate else "candidate_error", "candidate": candidate,
                "usage": usage, "agent_call": metadata["id"], "error": generated.get("error")}

    def smoke(self, seal, served):
        self.check_seal(seal)
        done = self._events("call_started", role="probe")
        if len(done) >= self.protocol["probes_allowed"]:
            raise ValueError("the technical probes are spent")
        slot = len(done)
        result = self.call("probe", {"source": "ready", "proposal": "ready"},
                           seed_for(self.protocol["master_seed"], "probe", slot), "probe", slot)
        event = self.ledger.events[-1]
        record = {"slot": slot, "served": served, "status": result["status"], "usage": result["usage"],
                  "seconds": event.get("seconds"), "within_input_cap": event.get("within_input_cap"),
                  "tokens_match_count": bool(result["usage"]) and result["usage"].get("prompt_tokens")
                  == load(self.output / "tokens.json")["input_tokens"]["probe"]}
        path = self.output / "smoke.json"
        save(path, [*(load(path) if path.exists() else []), record])
        if result["status"] == "lost":
            raise Halt("the probe was lost")
        return record

    # Generation of one cell

    def directory(self, name):
        return self.output / "searches" / name

    @staticmethod
    def _append(path, record):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def root_cell(self, lot):
        root = parse(self.protocol["root"])
        summary = lot.summary(root)
        return {"valid": True, "saved": 0, "status": "root", "source": self.protocol["root"],
                "canonical": root.canonical, "total": summary["total"], "by_type": summary["by_type"]}

    def make_child(self, lot, root, parent, bucket, slot):
        """One physical generation from the full prompt of its parent; never resent."""
        seed = seed_for(self.protocol["master_seed"], "cell", slot)
        base = {"seed": seed, "slot": slot}
        if self._events("call_started", call=f"{bucket}/{slot}"):
            return {**base, "valid": False, "saved": None, "status": "lost", "cause": "interrupted_before_record"}
        root_summary = lot.summary(parse(root["source"]))
        request = mutation_request(parent["source"], lot.summary(parse(parent["source"])), root_summary)
        result = self.call("mutation", request, seed, bucket, slot)
        cell = {**base, "agent_call": result["agent_call"], "usage": result["usage"],
                "request_sha256": digest(request)}
        if result["status"] == "lost":
            return {**cell, "valid": False, "saved": None, "status": "lost", "cause": result["cause"]}
        if result["status"] == "candidate_error":
            return {**cell, "valid": False, "saved": None, "status": "candidate_error", "cause": result["error"][:300]}
        return {**cell, "source": result["candidate"]["source"], "proposal": result["candidate"]["proposal"],
                **score_source(lot, result["candidate"]["source"], root["total"])}

    # Covering worlds

    def load_world(self, world):
        path = self.directory(world) / "cells.jsonl"
        cells = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                cells[record["path"]] = record
        return cells

    def run_world(self, world, panel, bucket):
        directory = self.directory(world)
        if (directory / "done.json").exists():
            return load(directory / "done.json")
        lot = self.lot(f"{world}-work")
        cells = self.load_world(world)
        if "" not in cells:
            cells[""] = {"path": "", "parent_path": None, **self.root_cell(lot)}
            self._append(directory / "cells.jsonl", cells[""])

        def generate(parent, path):
            cell = {"path": path, "parent_path": parent["path"],
                    **self.make_child(lot, cells[""], parent, bucket, f"{world}/{path}")}
            self._append(directory / "cells.jsonl", cell)
            if self._halt.is_set():
                raise Halt("consecutive transport failures; rerun the same command to continue")
            return cell

        policies, budget = {}, self.protocol["budget"]
        for name, spec in panel.items():
            result = rollout(cells, spec, budget, generate)
            final = final_program(result["nodes"])
            policies[name] = {"cells": result["cells"], "stop": result["stop"], "final_cell": final["cell"],
                              "final_saved": final["saved"]}
        secondary = {}
        for name, spec in self.protocol["secondary_policies"].items():
            try:
                result = rollout(cells, spec, budget)
                final = final_program(result["nodes"])
                secondary[name] = {"cells": result["cells"], "stop": result["stop"], "final_cell": final["cell"],
                                   "final_saved": final["saved"], "extra_calls": 0}
            except KeyError as missing:
                secondary[name] = {"unavailable": f"needs cell {missing}, never generated for it"}
        archive = as_archive(cells)
        online_paths = {name: item["cells"] for name, item in policies.items()}
        done = {"world": world, "policies": policies, "secondary": secondary,
                "summary": covering_world_summary(archive, online_paths, panel),
                "checks": covering_checks(archive, online_paths, panel, budget),
                "cells_sha256": digest([cells[path] for path in sorted(cells)]), "closed_utc": utc()}
        save(directory / "done.json", done)
        self.ledger.add("world_done", bucket, world=world, cells=done["summary"]["cells"],
                        calls_saved_by_sharing=done["summary"]["calls_saved_by_sharing"],
                        checks_passed=not done["checks"], cells_sha256=done["cells_sha256"])
        self.release(f"{world}-work")
        return done

    def run_archive(self, name, bucket):
        """Diagnostic random archive: a sequential tree recorded by the uniform recorder."""
        directory = self.directory(name)
        if (directory / "done.json").exists():
            return load(directory / "done.json")
        lot = self.lot(f"{name}-work")
        nodes = [json.loads(line) for line in (directory / "nodes.jsonl").read_text().splitlines()] \
            if (directory / "nodes.jsonl").exists() else []
        if not nodes:
            nodes = [{"id": "root", "parent": None, "ordinal": 0, **self.root_cell(lot)}]
            self._append(directory / "nodes.jsonl", nodes[0])

        def step(parent, ordinal):
            node = {"id": f"n{ordinal}", "parent": parent["id"], "ordinal": ordinal,
                    **self.make_child(lot, nodes[0], parent, bucket, f"{name}/{ordinal}")}
            self._append(directory / "nodes.jsonl", node)
            if self._halt.is_set():
                raise Halt("consecutive transport failures; rerun the same command to continue")
            return node

        stop = online(nodes, self.recorder(name), step, self.protocol["diagnostic_archives"]["calls"])
        done = {"archive": name, "stop": stop, "calls": len(nodes) - 1, "nodes_sha256": digest(nodes),
                "closed_utc": utc()}
        save(directory / "done.json", done)
        self.ledger.add("archive_done", bucket, archive=name, calls=done["calls"], nodes_sha256=done["nodes_sha256"])
        self.release(f"{name}-work")
        return done

    def recorder(self, name):
        master = self.protocol["master_seed"]
        return recorder_chooser(lambda ordinal: seed_for(master, "recorder", f"{name}/{ordinal}"))

    def load_archive(self, name):
        return [json.loads(line) for line in (self.directory(name) / "nodes.jsonl").read_text().splitlines()]

    # Phases

    def closed(self, group):
        return bool(self._events("generation_closed", group=group))

    def _parallel(self, jobs, concurrency):
        if concurrency <= 1:
            return [job() for job in jobs]
        with ThreadPoolExecutor(concurrency) as pool:
            futures = [pool.submit(job) for job in jobs]
            return [future.result() for future in futures]

    def generate(self, seal, group, concurrency=1):
        self.check_seal(seal)
        if self.closed(group):
            raise ValueError(f"generation of {group} is closed")
        if group == "design":
            panel = dict(self.protocol["panel"])
            self.run_world("design-w00", panel, "design")
            return self.panel_record() if (self.output / "panel.json").exists() else self.revise()
        panel = self.panel()
        if group in ("rank", "diag", "confirm1", "confirm2"):
            gates = self.output / "pilot-gates.json"
            if not gates.exists() or not load(gates)["continue"]:
                raise ValueError("the pilot gates have not passed; the coordinator decides")
        if group in ("confirm1", "confirm2"):
            self.sealed_rankings()
        if group == "confirm2":
            look = self.output / "analysis-look1.json"
            if not look.exists() or not load(look)["primary"]["continue_to_next_look"]:
                raise ValueError("look 1 did not call for the second look")
            if not self._events("look2_opened"):
                self.ledger.add("look2_opened", "setup", analysis_look1_sha256=digest(load(look)))
        if group == "diag":
            jobs = [lambda name=name: self.run_archive(name, "diag") for name in world_names(self.protocol, "diag")]
        else:
            jobs = [lambda name=name: self.run_world(name, panel, group) for name in world_names(self.protocol, group)]
        return self._parallel(jobs, concurrency)

    def design_trees(self):
        done = load(self.directory("design-w00") / "done.json")
        cells = self.load_world("design-w00")
        trees = {}
        for name in self.protocol["panel"]:
            nodes = rollout(cells, self.protocol["panel"][name], self.protocol["budget"])["nodes"]
            if [node["cell"] for node in nodes[1:]] != done["policies"][name]["cells"]:
                raise ValueError(f"design search of {name} does not replay")
            trees[name] = nodes
        return trees

    def revise(self):
        trees = self.design_trees()
        fixed = {name: canonical(spec) for name, spec in self.protocol["panel"].items()}
        request = revision_request(fixed, {name: tree_rows(nodes) for name, nodes in trees.items()})
        seed = seed_for(self.protocol["master_seed"], "revision", 0)
        if self._events("call_started", call="revision/0"):
            result = {"status": "lost", "cause": "interrupted_before_record", "candidate": None, "agent_call": None}
        else:
            result = self.call("revision", request, seed, "revision", 0)
        record = {"request_sha256": digest(request), "seed": seed, "agent_call": result["agent_call"],
                  "status": result["status"], "source": (result["candidate"] or {}).get("source"),
                  "proposal": (result["candidate"] or {}).get("proposal")}
        record.update(self.admit(record["source"], trees))
        panel = dict(self.protocol["panel"])
        panel[REVISED] = record["spec"] if record["admitted"] else self.protocol["fallback"]["spec"]
        divergence = controls.divergence(list(trees.values()), panel)
        frozen = {"panel": panel, "order": list(PANEL_ORDER), "revision": record,
                  "revised_slot": "qwen" if record["admitted"] else self.protocol["fallback"]["name"],
                  "panel_sha256": digest({name: canonical(spec) for name, spec in panel.items()}),
                  "divergence_design_world": divergence,
                  "distinguishable_design_world": controls.distinguishable(divergence, panel), "frozen_utc": utc()}
        save(self.output / "panel.json", frozen)
        self.ledger.add("panel_frozen", "revision", panel_sha256=frozen["panel_sha256"],
                        revised_slot=frozen["revised_slot"], admission=record["admission"])
        return frozen

    def admit(self, source, trees):
        """Frozen admission: a valid spec whose decisions differ from every fixed policy on some probe state."""
        if source is None:
            return {"admitted": False, "admission": "no_candidate", "spec": None}
        try:
            spec = parse_spec(source)
        except SpecError as error:
            return {"admitted": False, "admission": f"invalid: {error}"[:300], "spec": None}
        probes = list(trees.values()) + controls.probe_trees()
        for name, fixed in self.protocol["panel"].items():
            if controls.divergence(probes, {"revised": spec, name: fixed})["pairs"][0]["different"] == 0:
                return {"admitted": False, "admission": f"duplicate of {name}", "spec": spec}
        return {"admitted": True, "admission": "admitted", "spec": spec}

    def panel_record(self):
        return load(self.output / "panel.json")

    def panel(self):
        frozen = self.panel_record() if (self.output / "panel.json").exists() else None
        event = self._events("panel_frozen")
        if frozen is None or not event or event[0]["panel_sha256"] != frozen["panel_sha256"] \
                or frozen["panel_sha256"] != digest({n: canonical(s) for n, s in frozen["panel"].items()}):
            raise ValueError("the panel is not frozen or differs from its ledger record")
        return {name: frozen["panel"][name] for name in frozen["order"]}

    def pilot_gates(self):
        panel = self.panel()
        gates = self.protocol["pilot_gates"]
        reasons, trees, problems, cells_total, valid, improving = [], [], [], 0, 0, 0
        for world in world_names(self.protocol, "pilot"):
            path = self.directory(world) / "done.json"
            if not path.exists():
                raise ValueError(f"pilot world {world} is not complete")
            done = load(path)
            problems += [f"{world}: {item}" for item in done["checks"]]
            cells = self.load_world(world)
            for name, spec in panel.items():
                trees.append(rollout(cells, spec, self.protocol["budget"])["nodes"])
            records = [cell for key, cell in cells.items() if key]
            cells_total += len(records)
            valid += sum(cell["valid"] for cell in records)
            improving += sum(cell["valid"] and cell["saved"] > 0 for cell in records)
        divergence = controls.divergence(trees + list(self.design_trees().values()), panel)
        distinct = controls.distinguishable(divergence, panel)
        if problems:
            reasons.append("covering-world invariants failed")
        if len(distinct) < gates["minimum_distinguishable"]:
            reasons.append(f"only {len(distinct)} policies are distinguishable on recorded states")
        if cells_total and valid / cells_total < gates["minimum_valid_fraction"]:
            reasons.append(f"valid fraction {valid / cells_total:.2f} below {gates['minimum_valid_fraction']}")
        if improving < gates["minimum_improving_cells"]:
            reasons.append("no pilot cell saves colors against DSATUR on its working set")
        record = {"continue": not reasons, "reasons": reasons, "problems": problems[:20],
                  "label_blind": {"cells": cells_total, "valid": valid, "improving_cells": improving,
                                  "distinguishable": distinct, "divergence": divergence["pairs"]},
                  "costs": self.costs(), "utc": utc(),
                  "note": "no blind lot is opened; pilot blind lots open after the last look"}
        save(self.output / "pilot-gates.json", record)
        self.ledger.add("pilot_gates", "setup", proceed=record["continue"], gates_sha256=digest(record))
        return record

    def rank(self):
        panel = self.panel()
        if self._events("rankings_sealed"):
            raise ValueError("the rankings are already sealed")
        if self._events("call_started", bucket="confirm1"):
            raise ValueError("a confirmation call precedes the rankings")
        archives, problems, summaries = [], [], {}
        for world in world_names(self.protocol, "rank"):
            path = self.directory(world) / "done.json"
            if not path.exists():
                raise ValueError(f"ranking world {world} is not complete")
            done = load(path)
            problems += [f"{world}: {item}" for item in done["checks"]]
            archives.append(as_archive(self.load_world(world)))
            summaries[world] = done["summary"]
        diagnostic_trees = []
        for name in world_names(self.protocol, "diag"):
            if not (self.directory(name) / "done.json").exists():
                raise ValueError(f"diagnostic archive {name} is not complete")
            diagnostic_trees.append(self.load_archive(name))
        budget, incumbent = self.protocol["budget"], self.protocol["incumbent"]
        primary = pair_predictions(archives, panel, budget, incumbent=incumbent)
        record = {"primary": primary, "covering_problems": problems, "ranking_worlds": summaries,
                  "unidentified": primary["fully_tied_pairs"] * 2 > len(primary["pairs"]),
                  "sensitivity_leave_one_archive_out": leave_one_archive_out(archives, panel, budget),
                  "diagnostic_random_archives": random_archive_diagnostic(diagnostic_trees, panel, budget, incumbent),
                  "sealed_utc": utc()}
        save(self.output / "rankings.json", record)
        sealed = digest(record)
        self.ledger.add("rankings_sealed", "ranking", rankings_sha256=sealed, weights=primary["weights"],
                        unidentified=record["unidentified"])
        return sealed, record

    def sealed_rankings(self):
        path = self.output / "rankings.json"
        events = self._events("rankings_sealed")
        if not path.exists() or not events or events[-1]["rankings_sha256"] != digest(load(path)):
            raise ValueError("the rankings are not sealed")
        return load(path)

    def close(self, group):
        if self.closed(group):
            raise ValueError(f"{group} is already closed")
        self.ledger.add("generation_closed", "setup", group=group)

    def blind(self, group):
        if group not in ("pilot", "confirm1", "confirm2"):
            raise ValueError("blind lots exist for pilot, confirm1 and confirm2")
        if not self.closed(group):
            raise ValueError(f"close {group} generation before the blind measurement")
        self.sealed_rankings()
        if group == "pilot" and not (self.output / "analysis-final.json").exists():
            raise ValueError("pilot blind lots open after the final analysis")
        panel = self.panel()
        root = parse(self.protocol["root"])
        result = {}
        for world in world_names(self.protocol, group):
            done_path = self.directory(world) / "done.json"
            if not done_path.exists():
                result[world] = {"missing": True}
                continue
            done = load(done_path)
            cells = self.load_world(world)
            lot = self.lot(f"{world}-blind")
            dsatur = lot.summary(root)
            programs = {}
            for name, item in [*done["policies"].items(), *done["secondary"].items()]:
                if "final_cell" not in item:
                    continue
                source = cells[item["final_cell"]]["source"]
                summary = lot.summary(parse(source))
                programs[name] = {"final_cell": item["final_cell"], "source": source,
                                  "blind_mean_colors": summary["mean"],
                                  "blind_saved_vs_dsatur": dsatur["total"] - summary["total"],
                                  "blind_mean_by_type": summary["mean_by_type"]}
            finals = {done["policies"][name]["final_cell"] for name in panel}
            result[world] = {"dsatur_mean_colors": dsatur["mean"], "programs": programs,
                             "identical_finals": len(finals) == 1}
            self.release(f"{world}-blind")
        save(self.output / f"blind-{group}.json", result)
        self.ledger.add("blind_measured", f"{group}-blind", group=group, blind_sha256=digest(result))
        return result

    def world_rows(self, groups):
        panel = self.panel()
        rows, incomplete, problems, rewards = [], [], [], {}
        for group in groups:
            blind = load(self.output / f"blind-{group}.json")
            for world, item in blind.items():
                if item.get("missing") or any(name not in item["programs"] for name in panel):
                    incomplete.append(world)
                    continue
                done = load(self.directory(world) / "done.json")
                problems += [f"{world}: {p}" for p in done["checks"]]
                archive = as_archive(self.load_world(world))
                rewards[world] = {name: official([archive], spec, self.protocol["budget"])["reward"]
                                  for name, spec in panel.items()}
                rows.append({"world": world, "outcomes": {name: item["programs"][name]["blind_mean_colors"]
                                                          for name in panel},
                             "identical_finals": item["identical_finals"],
                             "secondary": {name: item["programs"][name]["blind_mean_colors"]
                                           for name in item["programs"] if name not in panel}})
        return rows, incomplete, problems, rewards

    def analyze(self, look):
        rankings = self.sealed_rankings()
        spec = self.protocol["looks"][look - 1]
        groups = ["confirm1"] if look == 1 else ["confirm1", "confirm2"]
        for group in groups:
            if not (self.output / f"blind-{group}.json").exists():
                raise ValueError(f"measure {group} blind before the analysis")
        rows, incomplete, problems, rewards = self.world_rows(groups)
        validity = self.validity()
        calls_over_cap = sum(e.get("within_input_cap") is False for e in self._events("call"))
        technical = bool(incomplete or problems or rankings["covering_problems"] or calls_over_cap
                         or validity["lost_fraction"] > self.protocol["lost_fraction_break"])
        primary = rankings["primary"]
        diagnostic = rankings["diagnostic_random_archives"]
        result = analysis.analyze(
            rows, primary["weights"], self.protocol["delta"], spec["level"],
            conservative_level=spec["conservative_level"], technical=technical,
            unidentified=rankings["unidentified"], incumbent=self.protocol["incumbent"], rewards=rewards,
            secondary_weights={"september": primary["weights_september"],
                               "incumbent_kept_on_ties": primary["weights_incumbent_kept"],
                               "last_ranked_instead_of_first": primary["weights_bottom"],
                               "constant_score_preference": primary["weights_constant_scores"],
                               "random_partial_archives": diagnostic["weights"]})
        result["secondary"]["leave_one_ranking_world_out"] = [
            {"without": item["without"],
             "mean_gain": sum(analysis.gain(row["outcomes"], item["weights"]) for row in rows) / len(rows)}
            for item in rankings["sensitivity_leave_one_archive_out"]] if rows else []
        secondary_policies = {}
        for name in self.protocol["secondary_policies"]:
            values = [row["secondary"][name] for row in rows if name in row["secondary"]]
            if values:
                secondary_policies[name] = {"mean_blind_colors": sum(values) / len(values), "worlds": len(values)}
        result.update({"look": look, "worlds": [row["world"] for row in rows], "incomplete": incomplete,
                       "covering_problems": problems, "calls_over_input_cap": calls_over_cap, "validity": validity,
                       "costs": self.costs(), "secondary_policies": secondary_policies,
                       "same_policy_tops_every_pair": primary["same_policy_tops_every_pair"],
                       "modal_policy_share": primary["modal_policy_share"],
                       "scope": "conditional on the 8 sealed ranking worlds and on this panel; the fresh "
                                "confirmation world is the independent unit"})
        if look == 2 or not result["primary"]["continue_to_next_look"]:
            result["final"] = True
        name = f"analysis-look{look}.json"
        save(self.output / name, result)
        if result.get("final"):
            save(self.output / "analysis-final.json", result)
        self.ledger.add("analyzed", "analysis", look=look, analysis_sha256=digest(result),
                        verdict=result["primary"]["verdict"])
        return result

    def costs(self):
        rows = {}
        for event in self._events("call"):
            row = rows.setdefault(event["bucket"], {"calls": 0, "lost": 0, "input_tokens": 0, "output_tokens": 0,
                                                    "seconds": 0.0, "unreported_usage": 0})
            row["calls"] += 1
            row["seconds"] += event.get("seconds") or 0.0
            row["lost"] += event["status"] == "infrastructure_error"
            usage = event.get("usage")
            if usage and type(usage.get("prompt_tokens")) is int:
                row["input_tokens"] += usage["prompt_tokens"]
                row["output_tokens"] += usage.get("completion_tokens", 0)
            else:
                row["unreported_usage"] += 1
        total = {key: sum(row[key] for row in rows.values()) for key in
                 ("calls", "lost", "input_tokens", "output_tokens", "seconds", "unreported_usage")}
        shared = {"logical_calls": 0, "physical_cells": 0}
        for path in sorted((self.output / "searches").glob("*-w*")):
            if (path / "done.json").exists():
                summary = load(path / "done.json")["summary"]
                shared["logical_calls"] += summary["logical_calls"]
                shared["physical_cells"] += summary["cells"]
        shared["calls_saved_by_sharing"] = shared["logical_calls"] - shared["physical_cells"]
        return {"by_bucket": rows, "total": total, "covering_worlds": shared}

    def validity(self):
        counts = {}
        for path in sorted((self.output / "searches").glob("*")):
            if (path / "cells.jsonl").exists():
                records = [cell for key, cell in self.load_world(path.name).items() if key]
            else:
                records = self.load_archive(path.name)[1:]
            for record in records:
                counts[record["status"]] = counts.get(record["status"], 0) + 1
        total = sum(counts.values())
        return {"statuses": counts, "cells": total, "lost_fraction": counts.get("lost", 0) / total if total else 0.0}

    def status(self):
        kinds = {}
        for event in self.ledger.events:
            kinds[event["kind"]] = kinds.get(event["kind"], 0) + 1
        searches = sorted(p.name for p in (self.output / "searches").glob("*")) \
            if (self.output / "searches").exists() else []
        done = [name for name in searches if (self.directory(name) / "done.json").exists()]
        return {"events": kinds, "searches": len(searches), "searches_done": len(done), "costs": self.costs()["total"]}


def recount(output, rescore=True):
    """Rebuild every decision, cell score, ranking, blind value and analysis from raw evidence."""
    campaign = Campaign(output)
    differences = []
    protocol = campaign.protocol
    panel = campaign.panel_record()["panel"] if (campaign.output / "panel.json").exists() else protocol["panel"]
    for path in sorted((campaign.output / "searches").glob("*")):
        name = path.name
        world = (path / "cells.jsonl").exists()
        records = list(campaign.load_world(name).values()) if world else campaign.load_archive(name)
        lot = campaign.lot(f"{name}-work") if rescore else None
        root = next(r for r in records if r.get("status") == "root")
        for record in records:
            if record.get("agent_call"):
                log = load(campaign.output / "agent_calls" / f"{record['agent_call']}-mutation.json")
                decoded = extract(log)
                source = decoded["candidate"]["source"] if decoded["candidate"] else None
                if source != record.get("source"):
                    differences.append(f"{name}/{record['slot']}: decoded source differs")
                if log["request"].get("seed") != record["seed"]:
                    differences.append(f"{name}/{record['slot']}: request seed differs")
            if lot is not None and record.get("source") is not None and record.get("status") != "root":
                again = score_source(lot, record["source"], root["total"])
                if again.get("saved") != record.get("saved") or again["valid"] != record["valid"]:
                    differences.append(f"{name}/{record['slot']}: score differs")
        if lot is not None:
            campaign.release(f"{name}-work")
        if not (path / "done.json").exists():
            continue
        done = load(path / "done.json")
        if world:
            cells = campaign.load_world(name)
            policies = protocol["panel"] if name.startswith("design-") else panel
            for policy, spec in policies.items():
                try:
                    result = rollout(cells, spec, protocol["budget"])
                except KeyError as missing:
                    differences.append(f"{name}: {policy} needs cell {missing}, absent from the record")
                    continue
                if result["cells"] != done["policies"][policy]["cells"]:
                    differences.append(f"{name}: {policy} does not replay its own search")
                if final_program(result["nodes"])["cell"] != done["policies"][policy]["final_cell"]:
                    differences.append(f"{name}: {policy} final program differs")
            for record in cells.values():
                if record["path"] and record["slot"] != f"{name}/{record['path']}":
                    differences.append(f"{name}/{record['path']}: slot differs")
        else:
            chooser = campaign.recorder(name)
            for ordinal in range(1, len(records)):
                if chooser(records[:ordinal]) != records[ordinal]["parent"]:
                    differences.append(f"{name}/{ordinal}: recorder decision differs")
    if (campaign.output / "panel.json").exists():
        revision = campaign.panel_record()["revision"]
        source = None
        if revision["agent_call"]:
            decoded = extract(load(campaign.output / "agent_calls" / f"{revision['agent_call']}-revision.json"))
            source = decoded["candidate"]["source"] if decoded["candidate"] else None
        if source != revision["source"]:
            differences.append("revision: decoded source differs")
        again = campaign.admit(source, campaign.design_trees())
        if again["admitted"] != revision["admitted"] or again["spec"] != revision["spec"]:
            differences.append("revision: admission differs")
    if (campaign.output / "rankings.json").exists():
        stored = load(campaign.output / "rankings.json")
        archives = [as_archive(campaign.load_world(w)) for w in world_names(protocol, "rank")]
        again = pair_predictions(archives, campaign.panel(), protocol["budget"], incumbent=protocol["incumbent"])
        if digest(again) != digest(stored["primary"]):
            differences.append("rankings: primary predictions differ")
    if rescore:
        for group in ("pilot", "confirm1", "confirm2"):
            path = campaign.output / f"blind-{group}.json"
            if path.exists():
                stored = load(path)
                for world, item in stored.items():
                    if item.get("missing"):
                        continue
                    lot = campaign.lot(f"{world}-blind")
                    for policy, program in item["programs"].items():
                        if lot.summary(parse(program["source"]))["mean"] != program["blind_mean_colors"]:
                            differences.append(f"{world}: blind value of {policy} differs")
                    campaign.release(f"{world}-blind")
    for look in (1, 2):
        path = campaign.output / f"analysis-look{look}.json"
        if path.exists():
            stored = load(path)
            rankings = campaign.sealed_rankings()
            rows, _, _, _ = campaign.world_rows(["confirm1"] if look == 1 else ["confirm1", "confirm2"])
            gains = [analysis.gain(row["outcomes"], rankings["primary"]["weights"]) for row in rows]
            if gains != stored["gains"]:
                differences.append(f"look {look}: gains differ")
    return {"intact": not differences, "differences": differences, "ledger_events": len(campaign.ledger.events),
            "rescored": rescore}
