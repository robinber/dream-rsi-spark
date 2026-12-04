"""Bounded declarative search policies, interpreted by trusted code.

A policy only chooses the next parent to mutate. One worker (W = 1): one call per decision.
The primary panel spends its full budget; the language has no stop rule. Generated specs are
parsed as strict JSON and never executed.
"""
from __future__ import annotations

import hashlib
import json

PARENT_RULES = ("root", "best", "last", "best_leaf", "oldest_leaf")
FIELDS = ("opening", "parent", "restart_patience")
INTEGER_BOUNDS = {"opening": (0, 8), "restart_patience": (0, 8)}
SOURCE_LIMIT = 400

FIXED_PANEL = {
    "restart_root": {"opening": 0, "parent": "root", "restart_patience": 0},
    "deepen_best": {"opening": 0, "parent": "best", "restart_patience": 0},
    "incumbent": {"opening": 0, "parent": "oldest_leaf", "restart_patience": 0},
    "two_then_best_leaf": {"opening": 2, "parent": "best_leaf", "restart_patience": 0},
    "best_restart2": {"opening": 0, "parent": "best", "restart_patience": 2},
}
SECONDARY = {"best_stop3": {"opening": 0, "parent": "best", "restart_patience": 0, "stop_patience": 3}}
FALLBACK = ("explore4_then_best", {"opening": 4, "parent": "best", "restart_patience": 0})
REVISED = "revised"
INCUMBENT = "incumbent"
PANEL_ORDER = (*FIXED_PANEL, REVISED)
ORIGINS = {
    "restart_root": "M3 `independent`: every call from the root (DSATUR)",
    "deepen_best": "always mutate the best program so far",
    "incumbent": "Dream-RSI INITIAL_POLICY at W = 1: oldest valid leaf, else root",
    "two_then_best_leaf": "M3 `best_leaf`: two root draws, then the best leaf",
    "best_restart2": "deepen the best, back to the root after 2 non-improving calls",
    "best_stop3": "secondary, out of the panel: deepen_best stopped after 3 non-improving calls (a prefix of "
                  "deepen_best on a shared world, so it costs no call)",
}


class SpecError(ValueError):
    """The policy spec is outside the frozen language."""


def validate(spec):
    if not isinstance(spec, dict) or set(spec) != set(FIELDS):
        raise SpecError(f"a spec has exactly the fields {list(FIELDS)}")
    for name, (low, high) in INTEGER_BOUNDS.items():
        value = spec[name]
        if type(value) is not int or not low <= value <= high:
            raise SpecError(f"{name} must be an integer from {low} to {high}")
    if spec["parent"] not in PARENT_RULES:
        raise SpecError(f"parent must be one of {list(PARENT_RULES)}")
    return {name: spec[name] for name in FIELDS}


def _pairs(items):
    value = {}
    for key, item in items:
        if key in value:
            raise SpecError(f"duplicate field {key}")
        value[key] = item
    return value


def _constant(name):
    raise SpecError(f"non-finite constant {name}")


def parse_spec(text):
    if not isinstance(text, str) or len(text) > SOURCE_LIMIT:
        raise SpecError(f"a spec is a JSON object of at most {SOURCE_LIMIT} characters")
    try:
        value = json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)
    except SpecError:
        raise
    except (ValueError, RecursionError) as error:
        raise SpecError(f"not JSON: {error}") from None
    return validate(value)


def canonical(spec):
    return json.dumps(spec, sort_keys=True, separators=(",", ":"))


def spec_sha256(spec):
    return hashlib.sha256(canonical(spec).encode("utf-8")).hexdigest()


def stall(outcomes):
    """Paid calls since the last strict improvement of the best saving (root counts as 0)."""
    best, since = 0, 0
    for value in outcomes:
        if value is not None and value > best:
            best, since = value, 0
        else:
            since += 1
    return since


def _target(rule, nodes, legal):
    root = nodes[0]["id"]
    candidates = [node for node in nodes if node["id"] in legal]
    if rule == "root":
        return root
    if rule == "best":
        return max(candidates, key=lambda node: (node["saved"], -node["ordinal"]))["id"] if candidates else None
    others = [node for node in candidates if node["id"] != root]
    if rule == "last":
        return max(others, key=lambda node: node["ordinal"])["id"] if others else root
    parents = {node["parent"] for node in nodes}
    leaves = [node for node in others if node["id"] not in parents]
    if not leaves:
        return root
    if rule == "best_leaf":
        return max(leaves, key=lambda node: (node["saved"], -node["ordinal"]))["id"]
    return min(leaves, key=lambda node: node["ordinal"])["id"]


def decide(spec, nodes, legal, outcomes):
    """Next parent ID, or None to stop.

    nodes: the policy's own revealed nodes in reveal order, root first; each has id, parent, ordinal,
    valid, saved. legal: IDs the policy may request (its valid nodes; under the masked replay convention,
    only those with a recorded continuation). outcomes: one entry per paid call, the saving or None.
    A forced root that is not legal yields to the rule's target, then to the root, then to a stop.
    `stop_patience` exists only in the trusted secondary specs.
    """
    since = stall(outcomes)
    stop = spec.get("stop_patience", 0)
    if stop and since >= stop:
        return None
    root = nodes[0]["id"]
    forced = len(outcomes) < spec["opening"] or (spec["restart_patience"] and since >= spec["restart_patience"])
    for target in ((root,) if forced else ()) + (_target(spec["parent"], nodes, legal), root):
        if target is not None and target in legal:
            return target
    return None


def legal_parents(nodes):
    return [node["id"] for node in nodes if node["valid"]]
