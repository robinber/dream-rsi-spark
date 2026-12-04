"""Sequential online search used by the random diagnostic archives and the synthetic probe trees."""
from __future__ import annotations

import random

from .policies import legal_parents


def outcomes_of(nodes):
    return [node["saved"] if node["valid"] else None for node in nodes[1:]]


def recorder_chooser(seed_of):
    """Uniform over the root and every valid node; one frozen seed per call ordinal."""
    def choose(nodes):
        legal = legal_parents(nodes)
        return random.Random(seed_of(len(nodes))).choice(legal)
    return choose


def online(nodes, choose, step, budget):
    """Extend `nodes` in place until the budget is spent or the policy stops; resumable from any prefix."""
    while True:
        if len(nodes) - 1 >= budget:
            return "budget"
        parent = choose(nodes)
        if parent is None:
            return "policy_stop"
        nodes.append(step(next(node for node in nodes if node["id"] == parent), len(nodes)))
