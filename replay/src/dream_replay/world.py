"""Covering worlds: one lazily expanded tree shared by every policy of the panel.

A cell is addressed by its path from the root: the j-th request a policy makes for a parent cell
reveals that parent's child j. The first policy that needs a cell generates it; every later policy
reads the same recorded cell. Each policy sees only its own revealed cells, so an online rollout on a
world is that policy's own search, with common random draws across policies.
"""
from __future__ import annotations

from .policies import decide, legal_parents
from .search import outcomes_of


def child_path(parent, index):
    return f"{parent}.{index}" if parent else str(index)


def parent_path(path):
    return path.rpartition(".")[0] if "." in path else ""


def path_key(path):
    return tuple(int(part) for part in path.split(".")) if path else ()


def rollout(cells, spec, budget, generate=None):
    """Online search of one policy on a world. `cells` maps path -> recorded cell (root at "").

    `generate(parent_cell, path)` makes a missing cell; without it a missing cell raises KeyError.
    Returns the policy's own nodes (local IDs) with their cell paths.
    """
    root = cells[""]
    nodes = [{**local(root), "id": "root", "parent": None, "ordinal": 0, "cell": ""}]
    requested = {}
    stop = "budget"
    while len(nodes) - 1 < budget:
        parent = decide(spec, nodes, legal_parents(nodes), outcomes_of(nodes))
        if parent is None:
            stop = "policy_stop"
            break
        parent_node = next(node for node in nodes if node["id"] == parent)
        index = requested.get(parent_node["cell"], 0)
        requested[parent_node["cell"]] = index + 1
        path = child_path(parent_node["cell"], index)
        if path not in cells:
            if generate is None:
                raise KeyError(path)
            cells[path] = generate(cells[parent_node["cell"]], path)
        ordinal = len(nodes)
        nodes.append({**local(cells[path]), "id": f"n{ordinal}", "parent": parent, "ordinal": ordinal, "cell": path})
    return {"nodes": nodes, "cells": [node["cell"] for node in nodes[1:]], "stop": stop}


def local(cell):
    return {"valid": cell["valid"], "saved": cell["saved"]}


def as_archive(cells):
    """The world as a recorded tree for M3-style replay: children of a parent in child-index order."""
    order = sorted(cells, key=path_key)
    ids = {path: ("root" if path == "" else f"c{path}") for path in order}
    return [{"id": ids[path], "parent": None if path == "" else ids[parent_path(path)], "ordinal": ordinal,
             "valid": cells[path]["valid"], "saved": cells[path]["saved"], "cell": path}
            for ordinal, path in enumerate(order)]


def final_program(nodes):
    """Best working-set saving among the root and the policy's own valid cells; ties to the root, then the oldest."""
    return max((node for node in nodes if node["valid"]), key=lambda node: (node["saved"], -node["ordinal"]))
