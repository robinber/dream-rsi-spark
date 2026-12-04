"""Tests of the prospective replay instrument. CPU only; the scripted server stands in for the model."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from dream_rsi.binpack.panel import BEST_LEAF, INDEPENDENT
from dream_rsi.binpack.replay import Rules, october as m3_october, rollout as m3_rollout
from dream_rsi.core import INITIAL_POLICY, Node, World
from dream_rsi.policy import LocalTestRuntime, Policy
from dream_coloring.bench import Halt, load
from dream_coloring.graphs import fingerprint

from dream_replay import analysis, controls
from dream_replay.__main__ import SIMULATION, open_campaign, simulate
from dream_replay.agent import MUTATION, REVISION, worst_case_bodies
from dream_replay.campaign import DEFAULTS, Campaign, recount
from dream_replay.mock import server
from dream_replay.policies import FIXED_PANEL, SpecError, decide, legal_parents, parse_spec
from dream_replay.ranking import covering_checks, pair_predictions, weights
from dream_replay.replay import official, rollout as replay_rollout
from dream_replay.task import Lot, disjoint
from dream_replay.world import as_archive, rollout

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "dream_replay"


def all_valid_world(tag, panel):
    controls.MODELS["all_valid_test"] = {"heritable": True, "valid": 1.0, "jump": 0.1}
    return controls.covering_world("all_valid_test", tag, panel)


def m3_world(archive):
    nodes = tuple(Node.create(node["id"], node["parent"], node["ordinal"], "", "",
                              {"valid": True, "score": float(node["saved"]), "metrics": {}, "diagnostics": ""})
                  for node in archive)
    return World("archive", nodes)


class Language(unittest.TestCase):
    def test_spec_is_strict(self):
        self.assertEqual(parse_spec('{"opening": 2, "parent": "best", "restart_patience": 0}')["opening"], 2)
        for text in ('{"opening": 2, "opening": 1, "parent": "best", "restart_patience": 0}',
                     '{"opening": true, "parent": "best", "restart_patience": 0}',
                     '{"opening": 9, "parent": "best", "restart_patience": 0}',
                     '{"opening": 1, "parent": "worst", "restart_patience": 0}',
                     '{"opening": 1, "parent": "best", "restart_patience": 0, "stop_patience": 3}',
                     '{"opening": 1, "parent": "best"}', 'opening = 1', '[1, 2]', "x" * 500,
                     '{"opening": NaN, "parent": "best", "restart_patience": 0}'):
            with self.assertRaises(SpecError, msg=text):
                parse_spec(text)

    def test_rules_on_a_hand_tree(self):
        nodes = [{"id": "root", "parent": None, "ordinal": 0, "valid": True, "saved": 0},
                 {"id": "n1", "parent": "root", "ordinal": 1, "valid": True, "saved": 5},
                 {"id": "n2", "parent": "n1", "ordinal": 2, "valid": False, "saved": None},
                 {"id": "n3", "parent": "root", "ordinal": 3, "valid": True, "saved": 2}]
        outcomes = [5, None, 2]
        legal = legal_parents(nodes)
        expected = {"restart_root": "root", "deepen_best": "n1", "incumbent": "n3",
                    "two_then_best_leaf": "n3", "best_restart2": "root"}
        for name, spec in FIXED_PANEL.items():
            self.assertEqual(decide(spec, nodes, legal, outcomes), expected[name], name)
        self.assertIsNone(decide({**FIXED_PANEL["deepen_best"], "stop_patience": 2}, nodes, legal, outcomes))


class DreamRsiEquivalence(unittest.TestCase):
    def test_policies_match_m3_programs_and_official_reward(self):
        runtime = LocalTestRuntime()
        rules = Rules(workers=1, max_discoveries=8)
        pairs = {"incumbent": Policy("initial", INITIAL_POLICY), "restart_root": Policy("independent", INDEPENDENT),
                 "two_then_best_leaf": Policy("best_leaf", BEST_LEAF)}
        panel = {name: FIXED_PANEL[name] for name in pairs}
        for index in range(3):
            for name, policy in pairs.items():
                cells, _, _ = all_valid_world(f"m3-{index}-{name}", {name: panel[name]})
                archive = as_archive(cells)
                world = m3_world(archive)
                for masked in (False, True):
                    theirs = m3_rollout(world, policy, runtime, rules, masked=masked, beta=0.5)
                    ours = replay_rollout(archive, panel[name], 8, masked=masked)
                    self.assertEqual(ours["revealed"], theirs["revealed"], (index, name, masked))
                reference = m3_october([world], policy, runtime, rules)
                mine = official([archive], panel[name], 8)
                self.assertAlmostEqual(mine["reward"], reference["reward"], places=12)


class CoveringWorlds(unittest.TestCase):
    def test_invariants(self):
        for index in range(3):
            cells, paths, _ = controls.covering_world("v3_like_heritable", f"inv-{index}", dict(FIXED_PANEL))
            self.assertEqual(covering_checks(as_archive(cells), paths, FIXED_PANEL, 8), [])
            for name, spec in FIXED_PANEL.items():
                self.assertEqual(rollout(cells, spec, 8)["cells"], paths[name])
            self.assertLess(len(cells) - 1, 8 * len(FIXED_PANEL))

    def test_shared_cell_is_one_generation(self):
        calls = []
        cells = {"": {"valid": True, "saved": 0, "q": 0.0}}

        def generate(parent, path):
            calls.append(path)
            return {"valid": True, "saved": 1, "q": 0.0}
        for spec in FIXED_PANEL.values():
            rollout(cells, spec, 8, generate)
        self.assertEqual(len(calls), len(set(calls)))
        self.assertIn("0", calls)

    def test_unscorable_archives_tie_the_whole_panel(self):
        cells, _, _ = controls.covering_world("v3_like_heritable", "flat", dict(FIXED_PANEL))
        archive = [{**node, "valid": True, "saved": 0 if node["id"] == "root" else -3} for node in as_archive(cells)]
        result = pair_predictions([archive, archive, archive], FIXED_PANEL, 8)
        self.assertEqual(result["fully_tied_pairs"], 3)
        for value in result["weights"].values():
            self.assertAlmostEqual(value, 1 / len(FIXED_PANEL), places=12)

    def test_weights_share_ties(self):
        self.assertEqual(weights([["a"], ["a", "b"]], ["a", "b", "c"]), {"a": 0.75, "b": 0.25, "c": 0.0})


class Analysis(unittest.TestCase):
    def test_t_quantile(self):
        self.assertAlmostEqual(analysis.t_quantile(0.975, 10), 2.228139, places=5)
        self.assertAlmostEqual(analysis.t_quantile(0.995, 11), 3.105807, places=5)

    def test_verdict_table(self):
        delta = 1 / 32
        cases = [((-0.02, -0.001), "replay_hurts"), ((0.04, 0.06), "replay_helps_useful"),
                 ((0.001, 0.02), "replay_helps_below_margin"), ((0.001, 0.05), "replay_helps"),
                 ((-0.01, 0.02), "no_useful_gain"), ((-0.01, 0.05), "indeterminate")]
        for (low, high), expected in cases:
            ci = {"low": low, "high": high}
            self.assertEqual(analysis.verdict(ci, delta, technical=False, unidentified=False, gains=[1]), expected)
        self.assertEqual(analysis.verdict({"low": None, "high": None}, delta, technical=False, unidentified=False,
                                          gains=[0, 0]), "identical_outcomes")
        self.assertEqual(analysis.verdict({"low": 1, "high": 2}, delta, technical=True, unidentified=False,
                                          gains=[1]), "technical_break")

    def test_uniform_weights_give_exact_zero(self):
        rows = [{"world": i, "outcomes": {"a": 8.0 + i, "b": 9.5, "c": 7.25}} for i in range(5)]
        result = analysis.analyze(rows, {"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}, 1 / 32, 0.99)
        self.assertEqual(result["gains"], [0.0] * 5)
        self.assertEqual(result["primary"]["verdict"], "identical_outcomes")

    def test_conservative_reading_marks_borderline(self):
        rows = [{"world": i, "outcomes": {"a": 8.0, "b": 8.0 + value}}
                for i, value in enumerate([0.01, 0.02, 0.012, 0.018, 0.011, 0.019, 0.015, 0.016])]
        weights_a = {"a": 1.0, "b": 0.0}
        nominal = analysis.analyze(rows, weights_a, 1 / 32, 0.5)["primary"]
        guarded = analysis.analyze(rows, weights_a, 1 / 32, 0.5, conservative_level=0.99999999)["primary"]
        self.assertEqual(nominal["verdict"], "replay_helps_below_margin")
        self.assertEqual(guarded["verdict"], "borderline")

    def test_synthetic_controls_pass(self):
        result = controls.run(campaigns=8, fresh_worlds=8)
        self.assertTrue(result["passed"], json.dumps(result)[:2000])


class RegressionsV11(unittest.TestCase):
    """Fable's review of v1.0: C1 (exact float zeros) and C2 (look 1 stop read on the nominal verdict only)."""

    ORDER = ["a", "b", "c", "d", "e", "f"]
    GUARD_ONLY = [0.0316 if i % 2 else -0.0316 for i in range(12)]

    def test_identical_outcomes_under_non_uniform_weights(self):
        cases = (weights([["a"], ["a", "b"], ["c", "d", "e"], ["f"]], self.ORDER),
                 {name: 1.0 if name == "a" else 0.0 for name in self.ORDER})
        for sealed in cases:
            rows = [{"world": i, "outcomes": {name: 8.0 + 0.1 * i + (i % 3) / 4096 for name in self.ORDER}}
                    for i in range(12)]
            result = analysis.analyze(rows, sealed, 1 / 32, 0.99, conservative_level=0.995)
            self.assertTrue(any(value != 0 for value in result["gains"]), "the case must carry rounding residues")
            self.assertEqual(result["primary"]["verdict"], "identical_outcomes")
            self.assertEqual(result["primary"]["verdict_nominal"], "identical_outcomes")

    def test_look_two_when_only_the_guard_is_undecided(self):
        rows = [{"world": i, "outcomes": {"a": 8.0, "b": 8.0 + 2 * gain}} for i, gain in enumerate(self.GUARD_ONLY)]
        primary = analysis.analyze(rows, {"a": 1.0, "b": 0.0}, 1 / 32, 0.99, conservative_level=0.995)["primary"]
        self.assertEqual(primary["verdict_nominal"], "no_useful_gain")
        self.assertEqual(primary["conservative"]["verdict"], "indeterminate")
        self.assertEqual(primary["verdict"], "borderline")
        self.assertTrue(primary["continue_to_next_look"])

    def test_normal_path_opens_look_two_and_the_cap_stays_32(self):
        from dream_replay.campaign import world_names
        confirm = world_names(DEFAULTS, "confirm1") + world_names(DEFAULTS, "confirm2")
        self.assertEqual((len(confirm), confirm[-1], DEFAULTS["looks"][1]["worlds"]), (32, "confirm-w31", 32))
        root = Path(tempfile.mkdtemp(prefix="dream-replay-look2-"))
        try:
            small = json.loads(json.dumps(SIMULATION))
            small["synthetic_controls"] = {"campaigns": 2, "fresh_worlds": 4}
            small["looks"][0]["worlds"] = 1
            output = root / "campaign"
            campaign = Campaign.prepare(output, small, simulated=True)
            campaign.record_tokens(campaign.simulated_tokens())
            seal, _ = campaign.seal()
            with server() as (url, _):
                campaign = open_campaign(output, url)
                for group in ("design", "pilot"):
                    campaign.generate(seal, group)
                campaign.pilot_gates()
                for group in ("rank", "diag"):
                    campaign.generate(seal, group)
                campaign.rank()
                campaign.generate(seal, "confirm1")
                campaign.close("confirm1")
                campaign.blind("confirm1")
                stored = campaign.sealed_rankings()
                sealed = {**stored, "unidentified": False, "covering_problems": [],
                          "primary": {**stored["primary"], "weights": {name: 1.0 if name == "restart_root" else 0.0
                                                                       for name in stored["primary"]["weights"]}}}
                order = list(sealed["primary"]["weights"])
                rows = [{"world": f"w{i}", "identical_finals": False, "secondary": {},
                         "outcomes": {name: 8.0 + (2 * gain if name != "restart_root" else 0.0) * len(order)
                                      / (len(order) - 1) / 2 for name in order}}
                        for i, gain in enumerate(self.GUARD_ONLY)]
                campaign.sealed_rankings = lambda: sealed
                campaign.world_rows = lambda groups: (rows, [], [], {row["world"]: {n: 0.0 for n in order}
                                                                     for row in rows})
                look1 = campaign.analyze(1)
                self.assertEqual(look1["primary"]["verdict"], "borderline")
                self.assertTrue(look1["primary"]["continue_to_next_look"])
                self.assertFalse((output / "analysis-final.json").exists())
                campaign.generate(seal, "confirm2")
            done = sorted(path.parent.name for path in (output / "searches").glob("confirm-w*/done.json"))
            self.assertEqual(done, world_names(campaign.protocol, "confirm1") + world_names(campaign.protocol,
                                                                                             "confirm2"))
            self.assertTrue(campaign._events("look2_opened"))
        finally:
            shutil.rmtree(root, ignore_errors=True)


class Hygiene(unittest.TestCase):
    def test_no_dynamic_code(self):
        forbidden = {"eval", "exec", "compile", "__import__", "system"}
        for path in PACKAGE.glob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, forbidden, path.name)
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [alias.name for alias in node.names] + [getattr(node, "module", None) or ""]
                    for name in names:
                        self.assertFalse(name.split(".")[0] in {"subprocess", "importlib", "pickle", "marshal",
                                                                "ctypes"}, path.name)

    def test_v3_manifest_is_untouched(self):
        from dream_coloring.bench import code_manifest
        self.assertFalse(any(name.startswith("replay/") for name in code_manifest()))

    def test_prompts_hold_no_known_winner_or_control(self):
        bodies = json.dumps(worst_case_bodies(DEFAULTS, FIXED_PANEL))
        for text in (MUTATION, REVISION, bodies):
            for key in ("sat, nsatsum, deg", "sat, nsatsum, nrdegsum", "sat, nsatsum, rdeg"):
                self.assertNotIn(key, text)

    def test_exclusion_clash_is_detected(self):
        lot = Lot("test-master", "x-work", 8)
        owners = {"replication:0": fingerprint(lot.shared[3])}
        self.assertEqual(len(disjoint([lot], owners)), 1)
        self.assertEqual(disjoint([Lot("test-master", "y-work", 8)], {}), [])


class SimulatedCampaign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp(prefix="dream-replay-test-"))
        cls.result = simulate(cls.root / "campaign")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def test_cycle_is_intact(self):
        self.assertTrue(self.result["recount_intact"], self.result["recount_differences"])
        self.assertIn(self.result["verdict"], analysis.VERDICTS + ("borderline",))
        panel = load(self.root / "campaign" / "panel.json")
        self.assertEqual(panel["revised_slot"], "qwen")
        self.assertEqual(load(self.root / "campaign" / "rankings.json")["covering_problems"], [])

    def test_every_seed_sent_once(self):
        seeds = []
        for path in (self.root / "campaign" / "agent_calls").glob("*-mutation.json"):
            seeds.append(load(path)["request"]["seed"])
        self.assertEqual(len(seeds), len(set(seeds)))

    def test_recount_detects_tampering(self):
        copy = self.root / "tampered"
        shutil.copytree(self.root / "campaign", copy)
        path = copy / "searches" / "rank-w00" / "cells.jsonl"
        lines = path.read_text().splitlines()
        record = json.loads(lines[1])
        record["saved"] = (record["saved"] or 0) + 1000
        record["valid"] = True
        lines[1] = json.dumps(record)
        path.write_text("\n".join(lines) + "\n")
        self.assertFalse(recount(copy, rescore=False)["intact"])

    def test_gates_refuse_out_of_order(self):
        campaign = Campaign(self.root / "campaign")
        with self.assertRaises(ValueError):
            campaign.rank()
        with self.assertRaises(ValueError):
            campaign.close("confirm1")
        with self.assertRaises(ValueError):
            campaign.check_seal("0" * 64)


class Refusals(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="dream-replay-refusals-"))

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_real_prepare_needs_the_pinned_exclusion_file(self):
        with self.assertRaises(ValueError):
            Campaign.prepare(self.root / "a")
        wrong = self.root / "wrong.txt"
        wrong.write_text("0" * 64 + "\n")
        with self.assertRaises(ValueError):
            Campaign.prepare(self.root / "b", replication_file=wrong)
        with self.assertRaises(ValueError):
            Campaign.prepare(self.root / "c", {"delta": 0.1}, replication_file=wrong)

    def test_order_lost_calls_and_resume(self):
        small = json.loads(json.dumps(SIMULATION))
        small["synthetic_controls"] = {"campaigns": 2, "fresh_worlds": 4}
        output = self.root / "lost"
        campaign = Campaign.prepare(output, small, simulated=True)
        campaign.record_tokens(campaign.simulated_tokens())
        seal, _ = campaign.seal()
        with server(fail_on={3}) as (url, _):
            campaign = open_campaign(output, url)
            with self.assertRaises(ValueError):
                campaign.generate(seal, "pilot")
            with self.assertRaises(ValueError):
                campaign.generate(seal, "confirm1")
            campaign.generate(seal, "design")
        cells = Campaign(output).load_world("design-w00")
        self.assertEqual(sum(cell.get("status") == "lost" for cell in cells.values()), 1)
        output2 = self.root / "halt"
        campaign = Campaign.prepare(output2, small, simulated=True)
        campaign.record_tokens(campaign.simulated_tokens())
        seal2, _ = campaign.seal()
        with server(fail_on={2, 3, 4}) as (url, _):
            with self.assertRaises(Halt):
                open_campaign(output2, url).generate(seal2, "design")
        with server() as (url, instance):
            open_campaign(output2, url).generate(seal2, "design")
            resent = [body["seed"] for body in instance.requests if "seed" in body]
        cells = Campaign(output2).load_world("design-w00")
        lost_seeds = {cell["seed"] for cell in cells.values() if cell.get("status") == "lost"}
        self.assertEqual(len(lost_seeds), 3)
        self.assertFalse(lost_seeds & set(resent))
        self.assertTrue((output2 / "panel.json").exists())


if __name__ == "__main__":
    unittest.main()
