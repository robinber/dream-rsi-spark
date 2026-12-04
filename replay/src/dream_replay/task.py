"""Graph lots of the replay test and key scoring with the unchanged v3 evaluator."""
from __future__ import annotations

from pathlib import Path
import threading

from dream_coloring.graphs import FAMILIES, digest, exclusions, fingerprint, make_lot, permutations, relabel
from dream_coloring.evaluator import run
from dream_coloring.grammar import GrammarError, parse

TYPE_LABELS = tuple(f"{'ER' if f['family'] == 'erdos_renyi' else 'planted'} n{f['n']} "
                    + (f"p{f['p']}" if f["family"] == "erdos_renyi" else f"k{f['k']}") for f in FAMILIES)

V3_LOTS = (
    ("dream-coloring-calibration-v3", "development", 16), ("dream-coloring-calibration-v3", "validation", 1024),
    ("dream-coloring-calibration-v3", "probes", 8),
    ("dream-coloring-public-development-v3", "public_development", 1024),
    ("dream-coloring-public-development-v3", "development", 1024),
    ("dream-coloring-simulated-v3", "development", 16), ("dream-coloring-simulated-v3", "validation", 1024),
    ("dream-coloring-simulated-v3", "probes", 8),
)


class Lot:
    """A frozen lot: each graph under one frozen renumbering, shared by DSATUR and every key."""

    def __init__(self, master, name, count):
        self.master, self.name, self.count = master, name, count
        graphs = make_lot(master, name, count)
        self.shared = tuple(relabel(graph, permutations(master, name, index, graph.n, 1)[0])
                            for index, graph in enumerate(graphs))
        self._identity = {"master": master, "name": name, "count": count,
                          "edges_sha256": digest([graph.edges_sha256 for graph in graphs]),
                          "shared_sha256": digest([graph.edges_sha256 for graph in self.shared])}
        self.types = tuple(index % len(FAMILIES) for index in range(count))
        self._cache = {}
        self._lock = threading.Lock()

    def identity(self):
        return dict(self._identity)

    def colors(self, key):
        with self._lock:
            cached = self._cache.get(key.canonical)
        if cached is not None:
            return cached
        functions = key.functions()
        counts = tuple(run(graph, key, functions)["colors"] for graph in self.shared)
        with self._lock:
            self._cache[key.canonical] = counts
        return counts

    def summary(self, key):
        counts = self.colors(key)
        by_type = [0] * len(FAMILIES)
        sizes = [0] * len(FAMILIES)
        for value, kind in zip(counts, self.types):
            by_type[kind] += value
            sizes[kind] += 1
        return {"total": sum(counts), "by_type": by_type, "mean": sum(counts) / len(counts),
                "mean_by_type": [total / size if size else None for total, size in zip(by_type, sizes)]}


def score_source(lot, source, root_total):
    """Parse a generated key and score it on a working lot; grammar failures are invalid nodes."""
    try:
        key = parse(source)
    except GrammarError as error:
        return {"valid": False, "saved": None, "status": "invalid_grammar", "reason": str(error)[:300]}
    summary = lot.summary(key)
    return {"valid": True, "status": "valid", "canonical": key.canonical, "key_sha256": key.sha256,
            "total": summary["total"], "by_type": summary["by_type"], "saved": root_total - summary["total"]}


def excluded_fingerprints(replication_file=None):
    """Graphs already opened elsewhere: queens, scout graphs, every v3 lot and the replication's 8,192 graphs."""
    owners = {f"fixed:{name}": value for name, value in exclusions().items()}
    for master, name, count in V3_LOTS:
        for graph in make_lot(master, name, count):
            owners[f"v3:{master}:{graph.id}"] = fingerprint(graph)
    replication = []
    if replication_file is not None:
        text = Path(replication_file).read_text(encoding="ascii")
        replication = [line.strip() for line in text.splitlines() if line.strip()]
        if any(len(value) != 64 or set(value) - set("0123456789abcdef") for value in replication):
            raise ValueError("the replication exclusion file must hold one SHA-256 fingerprint per line")
        for index, value in enumerate(replication):
            owners[f"replication:{index}"] = value
    return owners, replication


def disjoint(lots, owners):
    """Every lot graph distinct from every other lot graph and every excluded graph, up to relabelling.

    `lots` may be a generator: each lot is fingerprinted and released before the next is built.
    """
    seen, clashes = {}, []
    for name, value in owners.items():
        seen.setdefault(value, []).append(name)
    for lot in lots:
        for graph in lot.shared:
            value = fingerprint(graph)
            if value in seen:
                clashes.append([f"{lot.name}:{graph.id}", *seen[value][:3]])
            seen.setdefault(value, []).append(f"{lot.name}:{graph.id}")
    return clashes
