"""Trusted greedy coloring driven by a parsed key, with an independent edge check."""
from __future__ import annotations

from .graphs import digest, relabel
from .grammar import INDEX, NEIGHBOR_VARIABLES

_SAT, _DEG, _RDEG, _CDEG, _FREE, _NCOLORS, _N = (INDEX[name] for name in
                                                 ("sat", "deg", "rdeg", "cdeg", "free", "ncolors", "n"))
_NSATMAX, _NSATSUM, _NDEGMAX, _NDEGSUM, _NRDEGSUM = (INDEX[name] for name in
                                                     ("nsatmax", "nsatsum", "ndegmax", "ndegsum", "nrdegsum"))


class EvaluatorFault(RuntimeError):
    """The trusted evaluator broke an invariant: a bench defect, never a candidate failure."""


def _smallest_absent(colors):
    value = 0
    while value in colors:
        value += 1
    return value


def greedy(graph, key, functions=None):
    """Pick the uncolored vertex with the largest key, ties to the smallest number; give it the smallest free color."""
    functions = functions or key.functions()
    need_free = "free" in key.variables
    need_neighbors = bool(key.variables & NEIGHBOR_VARIABLES)
    adjacency, n = graph.adjacency, graph.n
    degree = [len(neighbors) for neighbors in adjacency]
    color = [-1] * n
    seen = [set() for _ in range(n)]
    residual = degree[:]
    uncolored = list(range(n))
    used = 0
    order = []
    for _ in range(n):
        best, best_key = -1, None
        for v in uncolored:
            x = [0] * len(INDEX)
            x[_SAT] = len(seen[v])
            x[_DEG] = degree[v]
            x[_RDEG] = residual[v]
            x[_CDEG] = degree[v] - residual[v]
            x[_NCOLORS] = used
            x[_N] = n
            if need_free:
                x[_FREE] = _smallest_absent(seen[v])
            if need_neighbors:
                open_neighbors = [u for u in adjacency[v] if color[u] < 0]
                if open_neighbors:
                    saturations = [len(seen[u]) for u in open_neighbors]
                    degrees = [degree[u] for u in open_neighbors]
                    x[_NSATMAX], x[_NSATSUM] = max(saturations), sum(saturations)
                    x[_NDEGMAX], x[_NDEGSUM] = max(degrees), sum(degrees)
                    x[_NRDEGSUM] = sum(residual[u] for u in open_neighbors)
            value = tuple(function(x) for function in functions)
            if best_key is None or value > best_key:
                best, best_key = v, value
        chosen = _smallest_absent(seen[best])
        color[best] = chosen
        used = max(used, chosen + 1)
        order.append(best)
        uncolored.remove(best)
        for u in adjacency[best]:
            seen[u].add(chosen)
            residual[u] -= 1
    return color, order


def check(graph, colors):
    """Independent of the greedy loop: complete, non-negative integer colors, no edge inside a color."""
    if not isinstance(colors, (list, tuple)) or len(colors) != graph.n:
        return {"valid": False, "reason": "one color per vertex is required", "colors": None}
    for vertex, value in enumerate(colors):
        if type(value) is not int or value < 0:
            return {"valid": False, "reason": f"vertex {vertex} has no valid color", "colors": None}
    for u, v in graph.edges:
        if colors[u] == colors[v]:
            return {"valid": False, "reason": f"edge {u}-{v} joins two vertices of color {colors[u]}", "colors": None}
    return {"valid": True, "reason": None, "colors": len(set(colors))}


def partition_sha256(colors):
    classes = {}
    for vertex, value in enumerate(colors):
        classes.setdefault(value, []).append(vertex)
    return digest(sorted(classes.values()))


def run(graph, key, functions=None):
    colors, order = greedy(graph, key, functions)
    verdict = check(graph, colors)
    if not verdict["valid"]:
        raise EvaluatorFault(f"{graph.id}: the greedy evaluator produced an invalid coloring: {verdict['reason']}")
    if sorted(order) != list(range(graph.n)):
        raise EvaluatorFault(f"{graph.id}: the vertex order is not a permutation")
    return {"graph": graph.id, "colors": verdict["colors"], "partition_sha256": partition_sha256(colors),
            "order": order, "assignment": colors}


def paired(graph, labels, key, functions=None):
    """Color every frozen renumbering; decisions are mapped back to the graph's own vertex numbers."""
    functions = functions or key.functions()
    counts, orders, partitions = [], [], []
    for label in labels:
        result = run(relabel(graph, label), key, functions)
        inverse = [0] * graph.n
        for vertex, image in enumerate(label):
            inverse[image] = vertex
        counts.append(result["colors"])
        orders.append(digest([inverse[u] for u in result["order"]]))
        partitions.append(partition_sha256([result["assignment"][label[v]] for v in range(graph.n)]))
    return {"colors": counts, "total": sum(counts), "orders": orders, "partitions": partitions}


def score(lot, labels, key):
    functions = key.functions()
    rows = [paired(graph, labels[graph.id], key, functions) for graph in lot]
    return {"graphs": [graph.id for graph in lot], "colors": [row["colors"] for row in rows],
            "totals": [row["total"] for row in rows], "total": sum(row["total"] for row in rows),
            "means": [row["total"] / len(row["colors"]) for row in rows],
            "decisions_sha256": digest([row["orders"] for row in rows]),
            "partitions_sha256": digest([row["partitions"] for row in rows]),
            "orders": [[value[:16] for value in row["orders"]] for row in rows]}


def reference_dsatur(graph, minimum_degree=False):
    """Second implementation, NetworkX-style and recomputed from scratch at each step, for cross-checks."""
    colors = {}
    sign = -1 if minimum_degree else 1
    degree = {v: len(graph.adjacency[v]) for v in range(graph.n)}
    while len(colors) < graph.n:
        saturation = {v: len({colors[u] for u in graph.adjacency[v] if u in colors})
                      for v in range(graph.n) if v not in colors}
        vertex = max(saturation, key=lambda v: (saturation[v], sign * degree[v]))
        taken = {colors[u] for u in graph.adjacency[vertex] if u in colors}
        colors[vertex] = next(value for value in range(graph.n) if value not in taken)
    return [colors[v] for v in range(graph.n)]
