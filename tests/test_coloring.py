import ast
import builtins
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from dream_coloring import __main__ as cli
from dream_coloring.agent import ColoringAgent
from dream_coloring.bench import DEFAULTS, Bench, Halt, accounting, decide, load
from dream_coloring.controls import REJECTED_KEYS, run_controls
from dream_coloring.evaluator import check, greedy, paired, reference_dsatur, run, score
from dream_coloring.export import export, verify_export
from dream_coloring.graphs import (Graph, disjointness, exclusions, fingerprint, make_graph, make_lot, parse_dimacs,
                                   permutations, queen, relabel, FAMILIES)
from dream_coloring.grammar import LIMITS, GrammarError, parse
from dream_coloring.mock import server
from dream_coloring.recount import intact, recount

SMALL = {"repeats": {"development": 2, "validation": 1, "probes": 2, "public_development": 1},
         "lots": {"development": 4, "validation": 8, "probes": 2}, "public_development": {"count": 8}}
PACKAGE = Path(__file__).resolve().parents[1] / "src" / "dream_coloring"


def small_graph(n, edges, name="g"):
    return Graph(name, n, tuple(sorted(edges)))


class GrammarTests(unittest.TestCase):
    def test_root_and_variant_parse_with_spelling_ignored(self):
        variant = parse("sat, -deg")
        for spelling in ("(sat, -deg)", "sat,-(deg)", " sat ,\n- deg "):
            self.assertEqual(parse(spelling).sha256, variant.sha256)
        self.assertNotEqual(parse("sat, -deg, 0").sha256, variant.sha256)
        self.assertNotEqual(parse("2*sat, -deg").sha256, variant.sha256)

    def test_every_rejected_key_is_refused(self):
        for name, text in REJECTED_KEYS.items():
            with self.subTest(name=name), self.assertRaises(GrammarError):
                parse(text)

    def test_bounds_are_exact(self):
        parse(" + ".join(["sat"] * 24))
        with self.assertRaises(GrammarError):
            parse(" + ".join(["sat"] * 25))
        parse("sat, deg, rdeg")
        parse("sat" + " " * (LIMITS["characters"] - 3))
        with self.assertRaises(GrammarError):
            parse("sat" + " " * (LIMITS["characters"] - 2))
        parse("(" * 32 + "sat" + ")" * 32)
        parse("1000")
        with self.assertRaises(GrammarError):
            parse("1001")
        parse("max(sat, deg, rdeg, cdeg)")
        with self.assertRaises(GrammarError):
            parse("max(sat, deg, rdeg, cdeg, n)")

    def test_semantics(self):
        x = [0] * 12

        def value(text, **features):
            from dream_coloring.grammar import INDEX
            vector = list(x)
            for name, number in features.items():
                vector[INDEX[name]] = number
            return tuple(f(vector) for f in parse(text).functions())

        self.assertEqual(value("div(deg, 0)", deg=5), (0,))
        self.assertEqual(value("div(-7, 2)"), (-4,))
        self.assertEqual(value("sat >= 2, sat == 1", sat=2), (1, 0))
        self.assertEqual(value("-sat - -3", sat=1), (2,))
        self.assertEqual(value("abs(min(sat, -5, 4))", sat=1), (5,))
        self.assertEqual(value("2 + 3 * 4"), (14,))
        with self.assertRaises(GrammarError):
            parse("sat < deg < rdeg")

    def test_no_generated_text_reaches_python_execution(self):
        calls = {"eval", "exec", "compile", "__import__", "system", "popen", "exec_module", "run_path"}
        modules = {"importlib", "subprocess", "pickle", "marshal", "ctypes", "runpy", "code"}
        for path in PACKAGE.glob("*.py"):
            found = []
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Call):
                    name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
                    if name in calls:
                        found.append(name)
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [alias.name for alias in node.names] + [getattr(node, "module", None) or ""]
                    found += [name for name in names if name.split(".")[0] in modules]
            self.assertEqual(found, [], path.name)
        hostile = "__import__('os').system('touch /tmp/dream-coloring-pwned')"

        def refuse(*arguments, **keywords):
            raise AssertionError("Python execution was requested")

        with mock.patch.object(builtins, "eval", refuse), mock.patch.object(builtins, "exec", refuse), \
                mock.patch.object(builtins, "compile", refuse):
            with self.assertRaises(GrammarError):
                parse(hostile)
            run(queen(5), parse("sat*100 + nsatsum, max(ndegmax, ndegsum, nrdegsum) - free"))
        self.assertFalse(Path("/tmp/dream-coloring-pwned").exists())


class EvaluatorTests(unittest.TestCase):
    def test_cpu_controls_pass(self):
        result = run_controls()
        failed = [name for name, item in result["checks"].items() if not item["passed"]]
        self.assertEqual(failed, [])
        checks = result["checks"]
        self.assertEqual(checks["queen7_7_dsatur"]["observed"], 11)
        self.assertEqual(checks["queen7_7_variant"]["observed"], 9)
        self.assertEqual(checks["queen7_7_certificate"]["colors"], 7)

    def test_checker_rejects_invalid_colorings(self):
        graph = queen(7)
        self.assertFalse(check(graph, [0] * graph.n)["valid"])
        self.assertFalse(check(graph, list(range(graph.n - 1)))["valid"])
        self.assertFalse(check(graph, [True] * graph.n)["valid"])
        self.assertFalse(check(graph, [-1] + list(range(1, graph.n)))["valid"])
        self.assertTrue(check(small_graph(3, []), [0, 0, 0])["valid"])

    def test_ties_go_to_the_smallest_vertex(self):
        graph = small_graph(4, [(0, 1), (2, 3)])
        colors, order = greedy(graph, parse("0"))
        self.assertEqual(order, [0, 1, 2, 3])
        self.assertEqual(colors, [0, 1, 0, 1])
        colors, order = greedy(graph, parse("-deg, sat"))
        self.assertEqual(order[0], 0)

    def test_neighbor_aggregates(self):
        star = small_graph(4, [(0, 1), (0, 2), (0, 3)])
        _, order = greedy(star, parse("ndegmax"))
        self.assertEqual(order[0], 1)
        _, order = greedy(star, parse("-ndegmax"))
        self.assertEqual(order[0], 0)
        _, order = greedy(star, parse("ndegsum"))
        self.assertEqual(order[0], 0)
        path = small_graph(4, [(0, 1), (1, 2), (2, 3)])
        _, order = greedy(path, parse("nrdegsum"))
        self.assertEqual(order[:2], [1, 2])
        _, order = greedy(path, parse("sat, nsatsum"))
        self.assertEqual(order, [0, 1, 2, 3])

    def test_interpreter_matches_reference_on_fresh_graphs(self):
        for index, family in enumerate(FAMILIES):
            graph = make_graph("unit-test", "reference", index, family)
            for minimum, text in ((False, "sat, deg"), (True, "sat, -deg")):
                ours = run(graph, parse(text))
                theirs = reference_dsatur(graph, minimum_degree=minimum)
                self.assertTrue(check(graph, theirs)["valid"])
                self.assertEqual(len(set(theirs)), ours["colors"])

    def test_paired_renumberings_are_shared_and_mapped_back(self):
        graph = make_graph("unit-test", "paired", 0, FAMILIES[4])
        labels = permutations("unit-test", "paired", 0, graph.n, 3)
        self.assertEqual(labels, permutations("unit-test", "paired", 0, graph.n, 3))
        root = paired(graph, labels, parse("sat, deg"))
        copy = paired(graph, labels, parse("(sat,deg)"))
        self.assertEqual(root, copy)
        image = relabel(graph, labels[0])
        self.assertEqual(fingerprint(image), fingerprint(graph))
        self.assertEqual(run(image, parse("sat, deg"))["colors"], root["colors"][0])

    def test_planted_certificate_and_lot_regeneration(self):
        lot = make_lot("unit-test", "lot", 8)
        self.assertEqual([g.record() for g in lot], [g.record() for g in make_lot("unit-test", "lot", 8)])
        for graph in lot:
            if graph.certificate is not None:
                verdict = check(graph, list(graph.certificate))
                self.assertTrue(verdict["valid"])
                self.assertLessEqual(verdict["colors"], graph.family["k"])
            self.assertEqual(Graph.restore(graph.record()), graph)

    def test_disjointness_catches_relabelled_copies(self):
        lot = make_lot("unit-test", "lot", 2)
        copy = relabel(lot[0], tuple(reversed(range(lot[0].n))))
        clashes = disjointness({"a": lot, "b": (copy,)}, exclusions())
        self.assertEqual(len(clashes), 1)
        self.assertEqual(disjointness({"q": (relabel(queen(7), tuple(range(49))[::-1]),)}, exclusions())[0][1:],
                         ["queen7_7"])

    def test_dimacs_parser(self):
        graph = parse_dimacs("c x\np edge 3 4\ne 1 2\ne 2 1\ne 2 3\ne 3 2\n")
        self.assertEqual(graph.edges, ((0, 1), (1, 2)))
        for text in ("e 1 2\n", "p edge 2 1\ne 1 1\n", "p edge 2 1\ne 1 3\n", "p edge 2 1\nx 1\n"):
            with self.assertRaises(ValueError):
                parse_dimacs(text)


def program(slot, saved=0, signature=(10,), decisions=None, canonical=None, valid=True):
    return {"slot": slot, "seed": 1000 + slot, "state": "completed", "valid": valid,
            "reason": None if valid else "grammar: x", "validation_saved": saved, "development_saved": 0,
            "signature": list(signature), "decisions": decisions or f"d{slot}",
            "key": {"canonical": canonical or f"(k{slot})", "variables": ["sat"]}}


def states(lost=()):
    return [{"slot": s, "state": "lost" if s in lost else "completed", "cause": None} for s in range(16)]


class DecisionTests(unittest.TestCase):
    protocol = json.loads(json.dumps(DEFAULTS))

    def outcome(self, programs, lost=()):
        for item in programs:
            if item["slot"] in lost:
                item.update(valid=False, state="lost", reason=None)
        return decide(self.protocol, {"programs": programs}, states(lost))

    def base(self):
        programs = [program(s, signature=(10 + s % 3,)) for s in range(16)]
        programs[0]["validation_saved"] = programs[1]["validation_saved"] = 64
        return programs

    def test_success(self):
        self.assertEqual(self.outcome(self.base())["outcome"], "success")

    def test_saving_of_63_is_not_an_improvement(self):
        programs = self.base()
        programs[1]["validation_saved"] = 63
        result = self.outcome(programs)
        self.assertEqual(result["outcome"], "null")
        self.assertEqual(result["criteria"]["improvers"]["observed"], 1)

    def test_improvers_with_same_decisions_or_key_count_once(self):
        programs = self.base()
        programs[1]["decisions"] = programs[0]["decisions"]
        self.assertEqual(self.outcome(programs)["outcome"], "null")
        programs = self.base()
        programs[1]["key"]["canonical"] = programs[0]["key"]["canonical"]
        self.assertEqual(self.outcome(programs)["outcome"], "null")

    def test_validity_and_signature_thresholds(self):
        programs = self.base()
        for item in programs[11:]:
            item.update(valid=False, reason="grammar: x")
        self.assertEqual(self.outcome(programs)["criteria"]["valid"]["observed"], 11)
        self.assertEqual(self.outcome(programs)["outcome"], "null")
        programs = self.base()
        for item in programs:
            item["signature"] = [10 + item["slot"] % 2]
        self.assertEqual(self.outcome(programs)["outcome"], "null")

    def test_lost_responses_that_could_reverse_make_a_technical_break(self):
        programs = self.base()
        programs[1]["validation_saved"] = 0
        result = self.outcome(programs, lost={5})
        self.assertEqual(result["outcome"], "technical_break")
        self.assertIn("could reverse", result["breaks"][0])

    def test_lost_responses_that_cannot_reverse_keep_the_decision(self):
        result = self.outcome(self.base(), lost={5})
        self.assertEqual(result["outcome"], "success")
        programs = [program(s, signature=(10,)) for s in range(16)]
        result = self.outcome(programs, lost={5})
        self.assertEqual(result["outcome"], "null")


def simulated_bench(directory, fail_on=(), script=None):
    Bench.prepare(directory, SMALL, simulated=True)
    bench = Bench(directory)
    bench.record_tokens(bench.simulated_tokens())
    seal, _ = bench.seal()
    protocol = load(Path(directory) / "protocol.json")
    return seal, protocol


class CycleTests(unittest.TestCase):
    def test_simulated_cycle_counts_only_the_16_draws(self):
        with tempfile.TemporaryDirectory() as tmp:
            block = Path(tmp) / "block"
            result = cli.simulate(block, SMALL)
            self.assertTrue(result["recount_intact"])
            self.assertTrue(result["simulated"])
            report = load(block / "report.json")
            self.assertEqual(len(report["programs"]), 16)
            self.assertEqual(report["costs"]["probes"]["calls"], 1)
            self.assertEqual(report["costs"]["draws"]["calls"], 16)
            self.assertEqual(report["costs"]["physical_calls"], 17)
            self.assertEqual(report["costs"]["draws"]["truncated"], 1)
            reasons = report["diagnostics"]["invalid_by_reason"]
            self.assertEqual(reasons, {"response": 2, "grammar": 1})
            self.assertEqual(report["criteria"]["valid"]["observed"], 13)
            self.assertEqual(report["diagnostics"]["root_copies"], 2)
            ledger = [json.loads(line) for line in (block / "ledger.jsonl").read_text().splitlines()]
            draws = [e for e in ledger if e["kind"] == "call_started" and e["bucket"] == "calibration"]
            self.assertEqual(sorted(e["slot"] for e in draws), list(range(16)))
            self.assertTrue(all(e["request_matches_frozen"] for e in ledger if e["kind"] == "call"))
            copies = [p for p in load(block / "evaluation.json")["programs"]
                      if p.get("key") and p["key"]["canonical"] == "(sat,deg)"]
            self.assertEqual(len(copies), 2)
            self.assertEqual(copies[0]["scores"], copies[1]["scores"])
            self.assertTrue((block / "programs.csv").read_text().startswith("program,slot,seed,key,lot,graph,family"))
            evaluation = load(block / "evaluation.json")
            self.assertEqual(evaluation["positive_control"]["lot"], "development")
            self.assertNotIn("validation_saved", evaluation["positive_control"])
            valid = [p for p in evaluation["programs"] if p["valid"]]
            self.assertTrue(all(len(p["scores"]["validation"]["colors"]) == 8 for p in valid))
            self.assertTrue(all(sum(p["validation_saved_by_family"].values()) == p["validation_saved"] for p in valid))
            self.assertEqual(cli.main(["generate", "--output", str(block), "--seal", result["seal"]]), 2)
            self.assertEqual(cli.main(["report", "--output", str(block)]), 0)
            archive = Path(tmp) / "export" / "block.tar.gz"
            exported = export(block, archive)
            self.assertTrue(verify_export(archive)["intact"])
            again = export(block, Path(tmp) / "export2" / "block.tar.gz")
            self.assertEqual(again["sha256"], exported["sha256"])
            (block / "report.json").write_text("{}\n")
            self.assertFalse(intact(recount(block)))

    def test_no_resend_after_a_transport_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            block = Path(tmp) / "block"
            seal, protocol = simulated_bench(block)
            with server(fail_on={2}) as (base_url, instance):
                bench = Bench(block, ColoringAgent(protocol, block / "agent_calls", base_url))
                with self.assertRaises(Halt):
                    bench.generate(seal)
                states = bench.slots()
                self.assertEqual(states[0]["state"], "completed")
                self.assertEqual(states[1]["state"], "lost")
                self.assertEqual(states[1]["cause"], "http_status")
                bench.generate(seal)
                self.assertEqual(len(instance.requests), 16)
            bench.evaluate(seal)
            report = bench.report()
            self.assertEqual(report["lost_slots"], [1])
            self.assertEqual(report["costs"]["draws"]["calls"], 16)
            self.assertEqual(report["costs"]["draws"]["lost_or_failed"], 1)
            self.assertIn(report["outcome"], ("null", "technical_break"))

    def test_operator_stop_and_closing_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            block = Path(tmp) / "block"
            seal, protocol = simulated_bench(block)
            (block / "STOP").write_text("")
            with server() as (base_url, _):
                bench = Bench(block, ColoringAgent(protocol, block / "agent_calls", base_url))
                with self.assertRaises(Halt):
                    bench.generate(seal)
            with self.assertRaises(ValueError):
                bench.evaluate(seal)
            bench.evaluate(seal, close=True)
            report = bench.report()
            self.assertEqual(report["outcome"], "technical_break")
            self.assertEqual(len(report["lost_slots"]), 16)

    def test_real_block_defaults_and_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            block = Path(tmp) / "block"
            for loose in ({"gate": {"minimum_valid": 8}}, {"positive_control": {"key": "sat, deg"}},
                          {"lots": {"validation": 16}}, {"repeats": {"validation": 64}}):
                with self.assertRaisesRegex(ValueError, "may only set"):
                    Bench.prepare(Path(tmp) / "loose", loose)
            bench = Bench.prepare(block)
            controls = load(block / "controls.json")
            self.assertTrue(controls["passed"])
            self.assertTrue(controls["positive_control_passed"])
            control = controls["checks"]["positive_control_on_public_development"]
            self.assertEqual((control["dsatur_total"], control["saved_colors"], control["colorings"]), (8096, 113, 1024))
            protocol = load(block / "protocol.json")
            self.assertEqual(len(bench.lots()["validation"]), 1024)
            self.assertEqual({len(v) for v in bench.labels()["validation"].values()}, {1})
            self.assertEqual({len(v) for v in bench.labels()["probes"].values()}, {64})
            families = [graph.family["family"] + str(graph.family["n"]) for graph in bench.lots()["validation"]]
            self.assertEqual({families.count(f) for f in set(families)}, {256})
            request = json.dumps(load(block / "request.json"))
            self.assertNotIn(protocol["positive_control"]["key"], request)
            self.assertNotIn("nrdegsum, ", request)
            self.assertNotIn("validation", request)
            with self.assertRaisesRegex(ValueError, "no recorded token count"):
                bench.seal()
            with self.assertRaisesRegex(ValueError, "pinned tokenizer"):
                bench.record_tokens(bench.simulated_tokens())
            raw = {"method": "pinned_tokenizer", "request_sha256": "0" * 64, "input_tokens": {"discovery": 900, "probe": 40}}
            with self.assertRaisesRegex(ValueError, "another request"):
                bench.record_tokens(raw)
            with self.assertRaises(ValueError):
                Bench.prepare(block)
            with mock.patch.object(cli, "served_models", side_effect=AssertionError("server contacted")):
                self.assertEqual(cli.main(["smoke", "--output", str(block), "--seal", "0" * 64,
                                           "--base-url", "http://127.0.0.1:9/v1"]), 2)

    def test_positive_control_is_checked_on_development_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            block = Path(tmp) / "block"
            Bench.prepare(block, {**SMALL, "positive_control": {"key": "sat, deg", "origin": "unit test"}},
                          simulated=True)
            control = load(block / "controls.json")["checks"]["positive_control_on_public_development"]
            self.assertFalse(control["passed"])
            self.assertEqual(control["saved_colors"], 0)
            self.assertEqual(control["colorings"], 8)

    def test_dev_score_refuses_calibration_lots(self):
        with self.assertRaises(ValueError):
            cli.dev_score(["sat, -deg"], DEFAULTS["master_seed"], "validation", 8, 1)
        result = cli.dev_score(["sat, deg", "sat, -deg"], "unit-test-dev", "development", 8, 1)
        self.assertEqual(result["keys"]["sat, deg"]["saved"], 0)
        self.assertEqual(sum(result["keys"]["sat, -deg"]["graphs_better_worse_equal"]), 8)

    def test_envelope_violation_is_a_technical_break(self):
        with tempfile.TemporaryDirectory() as tmp:
            from dream_rsi.binpack.block import Ledger
            ledger = Ledger(Path(tmp) / "ledger.jsonl")
            common = {"call": "calibration/0", "role": "discovery", "slot": 0, "seed": 1, "input_bound": 900,
                      "output_bound": 384}
            ledger.add("call_started", "calibration", **common)
            ledger.add("call", "calibration", **common, status="succeeded", seconds=1.0,
                       usage={"prompt_tokens": 1600, "completion_tokens": 100}, request_matches_frozen=True)
            costs = accounting(ledger, DEFAULTS)
            self.assertEqual(len(costs["envelope_violations"]), 1)


if __name__ == "__main__":
    unittest.main()
