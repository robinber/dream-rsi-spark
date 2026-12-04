"""Frozen graph families, public control instances and permutation-invariant fingerprints."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import random


def digest(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Graph:
    id: str
    n: int
    edges: tuple
    family: dict = field(default_factory=dict)
    certificate: tuple | None = None

    def __post_init__(self):
        seen = set()
        for u, v in self.edges:
            if not (type(u) is int and type(v) is int and 0 <= u < v < self.n):
                raise ValueError(f"{self.id}: edge {(u, v)} is not a canonical pair below {self.n}")
            if (u, v) in seen:
                raise ValueError(f"{self.id}: duplicate edge {(u, v)}")
            seen.add((u, v))
        if list(self.edges) != sorted(self.edges):
            raise ValueError(f"{self.id}: edges must be sorted")

    @property
    def adjacency(self):
        cached = self.__dict__.get("_adjacency")
        if cached is None:
            lists = [[] for _ in range(self.n)]
            for u, v in self.edges:
                lists[u].append(v)
                lists[v].append(u)
            cached = tuple(tuple(sorted(item)) for item in lists)
            object.__setattr__(self, "_adjacency", cached)
        return cached

    @property
    def edges_sha256(self):
        return digest({"n": self.n, "edges": [list(edge) for edge in self.edges]})

    def record(self):
        return {"id": self.id, "n": self.n, "edges": [list(edge) for edge in self.edges], "family": self.family,
                "certificate": list(self.certificate) if self.certificate is not None else None,
                "edges_sha256": self.edges_sha256, "fingerprint": fingerprint(self)}

    @staticmethod
    def restore(record):
        graph = Graph(record["id"], record["n"], tuple(tuple(edge) for edge in record["edges"]), record["family"],
                      tuple(record["certificate"]) if record["certificate"] is not None else None)
        if graph.edges_sha256 != record["edges_sha256"] or fingerprint(graph) != record["fingerprint"]:
            raise ValueError(f"{record['id']}: stored hashes do not match its edges")
        return graph


def fingerprint(graph, rounds=3):
    """1-WL colour refinement: equal for isomorphic graphs, so a relabelled copy is caught."""
    labels = [str(len(neighbors)) for neighbors in graph.adjacency]
    for _ in range(rounds):
        labels = [digest(labels[v] + "|" + ",".join(sorted(labels[u] for u in graph.adjacency[v])))[:20]
                  for v in range(graph.n)]
    return digest({"n": graph.n, "m": len(graph.edges), "labels": sorted(labels)})


def queen(size):
    """Stanford GraphBase queen graph, DIMACS numbering row * size + column (0-based here)."""
    edges = []
    for a in range(size * size):
        for b in range(a + 1, size * size):
            ra, ca, rb, cb = a // size, a % size, b // size, b % size
            if ra == rb or ca == cb or abs(ra - rb) == abs(ca - cb):
                edges.append((a, b))
    certificate = tuple((r + 2 * c) % size for r in range(size) for c in range(size)) if size in (5, 7) else None
    return Graph(f"queen{size}_{size}", size * size, tuple(edges), {"family": "queen", "size": size}, certificate)


# SHA-256 of the files downloaded from https://mat.tepper.cmu.edu/COLOR/instances/ on 2026-12-02,
# with the canonical edge-set hash of their undirected, 0-based content.
DIMACS = {
    "queen5_5": {"file_sha256": "d3b770332eb3897d35a7332baece51ea7bce99150bb900f49b27eff234d8cfac",
                 "vertices": 25, "edges": 160,
                 "edges_sha256": "90b2a5117fe326c873b0aa32c9fc536bbdb1e6e137417e8bbd650179f7ee22e8"},
    "queen6_6": {"file_sha256": "ab44cb3ab4c30b3b9f4b8c8afbdb87947d287af8cdb7428e0f75d17199da512c",
                 "vertices": 36, "edges": 290,
                 "edges_sha256": "6872ea03a01ac9a1fc8213bf8e5d7244d204130586933dbd23a2534aead2b01e"},
    "queen7_7": {"file_sha256": "c4646d934b3ded04029da32bb72b62af6f157ff84faf8aefb1496143adfcb983",
                 "vertices": 49, "edges": 476,
                 "edges_sha256": "cb6b7c94a77aad2bf26832ba3c406d9544356e7d106af0242db5539f25a3ab7d"},
    "queen8_8": {"file_sha256": "1579f7e1cf2d5ab7a0bdd1682a4dad3131084dca54c4690547383dbf44731948",
                 "vertices": 64, "edges": 728,
                 "edges_sha256": "5d22cdf7b2c68138a725662758a41d1eb23cceef3dc20c605acc4cb62a71be99"},
}


def parse_dimacs(text, name="dimacs"):
    declared, pairs = None, set()
    for number, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if not parts or parts[0] == "c":
            continue
        if parts[0] == "p":
            if declared is not None or len(parts) != 4 or parts[1] not in ("edge", "col"):
                raise ValueError(f"line {number}: malformed problem line")
            declared = int(parts[2])
        elif parts[0] == "e":
            if declared is None or len(parts) != 3:
                raise ValueError(f"line {number}: edge before problem line or malformed")
            u, v = int(parts[1]) - 1, int(parts[2]) - 1
            if u == v or not (0 <= u < declared and 0 <= v < declared):
                raise ValueError(f"line {number}: invalid edge")
            pairs.add((min(u, v), max(u, v)))
        else:
            raise ValueError(f"line {number}: unknown record {parts[0]!r}")
    if declared is None:
        raise ValueError("no problem line")
    return Graph(name, declared, tuple(sorted(pairs)), {"family": "dimacs"})


def scout_random(seed, n=48, p=0.3):
    """Development graphs of the 2026-12-02 scout measurement: excluded from every future lot."""
    rng = random.Random(seed)
    edges = tuple((i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p)
    return Graph(f"scout-er-{seed}", n, edges, {"family": "scout_erdos_renyi", "seed": seed, "n": n, "p": p})


FAMILIES = (
    {"family": "erdos_renyi", "n": 48, "p": 0.25}, {"family": "erdos_renyi", "n": 48, "p": 0.40},
    {"family": "erdos_renyi", "n": 64, "p": 0.25}, {"family": "erdos_renyi", "n": 64, "p": 0.40},
    {"family": "planted", "n": 48, "k": 5, "p": 0.45}, {"family": "planted", "n": 48, "k": 7, "p": 0.45},
    {"family": "planted", "n": 64, "k": 5, "p": 0.45}, {"family": "planted", "n": 64, "k": 7, "p": 0.45},
)


def graph_seed(master, lot, index, purpose):
    return int(digest(f"{master}|{lot}|{index}|{purpose}"), 16)


def make_graph(master, lot, index, family):
    """Structure and labelling each come from their own seed; vertex numbers hide planted classes."""
    structure = random.Random(graph_seed(master, lot, index, "structure"))
    labelling = random.Random(graph_seed(master, lot, index, "labelling"))
    n, p = family["n"], family["p"]
    if family["family"] == "erdos_renyi":
        classes = None
        raw = [(i, j) for i in range(n) for j in range(i + 1, n) if structure.random() < p]
    elif family["family"] == "planted":
        classes = [i % family["k"] for i in range(n)]
        raw = [(i, j) for i in range(n) for j in range(i + 1, n)
               if classes[i] != classes[j] and structure.random() < p]
    else:
        raise ValueError(f"unknown family {family['family']}")
    label = list(range(n))
    labelling.shuffle(label)
    edges = tuple(sorted((min(label[i], label[j]), max(label[i], label[j])) for i, j in raw))
    certificate = None
    if classes is not None:
        planted = [0] * n
        for i in range(n):
            planted[label[i]] = classes[i]
        certificate = tuple(planted)
    return Graph(f"{lot}-{index:02d}", n, edges, dict(family), certificate)


def make_lot(master, lot, count):
    return tuple(make_graph(master, lot, index, FAMILIES[index % len(FAMILIES)]) for index in range(count))


def permutations(master, lot, index, n, repeats):
    """Frozen vertex renumberings of one graph; DSATUR and every candidate see the same ones."""
    labels = []
    for repeat in range(repeats):
        label = list(range(n))
        random.Random(graph_seed(master, lot, index, f"permutation|{repeat}")).shuffle(label)
        labels.append(tuple(label))
    return tuple(labels)


def relabel(graph, label):
    edges = tuple(sorted((min(label[u], label[v]), max(label[u], label[v])) for u, v in graph.edges))
    return Graph(graph.id, graph.n, edges, graph.family)


def exclusions():
    """Graphs already opened before this bench: public queen files and the 32 scout graphs."""
    return {**{f"queen{size}_{size}": fingerprint(queen(size)) for size in (5, 6, 7, 8)},
            **{f"scout-er-{seed}": fingerprint(scout_random(seed)) for seed in range(32)}}


def disjointness(lots, excluded):
    """Every graph distinct from every other lot graph and every excluded graph, up to relabelling."""
    owners, clashes = {}, []
    for name, value in excluded.items():
        owners.setdefault(value, []).append(name)
    for lot in lots.values():
        for graph in lot:
            value = fingerprint(graph)
            if value in owners:
                clashes.append([graph.id, *owners[value]])
            owners.setdefault(value, []).append(graph.id)
    return clashes
