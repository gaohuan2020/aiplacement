"""Budgeted recursive placement. Every recorded graph includes its context nodes."""

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import ArpackNoConvergence, eigsh

from .clustering import coarse_graph, partition, statistics
from .legalize import legalize
from .netlist import Netlist


def spectral_layout(graph: Netlist, seed=0) -> np.ndarray:
    n = len(graph.nodes)
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0.2, 0.8, (n, 2)) * [graph.width, graph.height]
    rows, cols, weights = [], [], []
    for net in graph.nets:
        vs = list(dict.fromkeys(p.node for p in net.pins))
        for j in vs[1:]:
            rows.extend([vs[0], j])
            cols.extend([j, vs[0]])
            weights.extend([net.weight / max(len(vs) - 1, 1)] * 2)
    if n > 3 and weights:
        a = coo_matrix((weights, (rows, cols)), shape=(n, n)).tocsr()
        try:
            _, v = eigsh(laplacian(a), k=3, which="SM", v0=rng.normal(size=n), tol=1e-4)
            embedding = v[:, 1:3]
            span = np.ptp(embedding, axis=0)
            xy = (0.1 + 0.8 * (embedding - embedding.min(axis=0)) / np.maximum(span, 1e-8)) * [
                graph.width,
                graph.height,
            ]
        except (ArpackNoConvergence, ValueError) as e:
            # Numerical nonconvergence has a deterministic random fallback, recorded by caller's method.
            import warnings

            warnings.warn(f"Spectral initializer fell back to random coordinates: {e}")
    xy[graph.fixed] = graph.positions[graph.fixed]
    return xy


def _regions(groups, graph, region, xy):
    """Area-weighted recursive slicing, ordered by generated coarse centers."""
    areas = np.array([sum(graph.nodes[i].width * graph.nodes[i].height for i in g) for g in groups])
    result = [None] * len(groups)

    def split(ids, r):
        if len(ids) == 1:
            result[ids[0]] = r
            return
        x0, y0, x1, y1 = r
        axis = 0 if x1 - x0 >= y1 - y0 else 1
        ids = sorted(ids, key=lambda i: (xy[i, axis], i))
        weights = areas[ids]
        k = int(np.argmin(np.abs(np.cumsum(weights)[:-1] - weights.sum() / 2))) + 1
        f = weights[:k].sum() / weights.sum()
        if axis == 0:
            m = x0 + (x1 - x0) * f
            split(ids[:k], (x0, y0, m, y1))
            split(ids[k:], (m, y0, x1, y1))
        else:
            m = y0 + (y1 - y0) * f
            split(ids[:k], (x0, y0, x1, m))
            split(ids[k:], (x0, m, x1, y1))

    split(list(range(len(groups))), region)
    return result


@dataclass
class HierarchicalPlacer:
    budget: int = 128
    partition_method: str = "connectivity"
    initializer: str = "spectral"
    context_nodes: int = 8
    seed: int = 0
    sampler: object = None
    hmetis: str | None = None
    refinement_passes: int = 0
    trace: list = field(default_factory=list, init=False)

    def place(self, graph: Netlist):
        if not 4 <= self.budget <= 128:
            raise ValueError("budget must be in [4,128] (experiments use 32/64/128)")
        if not 0 <= self.context_nodes < self.budget - 1:
            raise ValueError("Context nodes must leave at least two movable slots")
        if self.initializer == "diffusion" and self.sampler is None:
            raise ValueError("Diffusion requires a trained checkpoint/sampler")
        self.trace = []
        output = graph.positions.copy()
        movable = np.flatnonzero(~graph.fixed).tolist()
        capacity = self.budget - self.context_nodes
        start = time.perf_counter()

        def descend(ids, region, depth, exterior):
            if not ids:
                return
            hard = [i for i in ids if graph.nodes[i].kind == "macro"]
            soft = [i for i in ids if graph.nodes[i].kind != "macro"]
            if len(ids) <= capacity:
                groups = [[i] for i in ids]
            elif hard and soft and len(hard) < capacity:
                # Preserve individual hard macros whenever the input budget permits.
                groups = [[i] for i in hard] + partition(
                    graph,
                    soft,
                    min(capacity - len(hard), len(soft)),
                    self.partition_method,
                    self.seed + depth,
                    self.hmetis,
                )
            else:
                groups = partition(
                    graph, ids, capacity, self.partition_method, self.seed + depth, self.hmetis
                )
            coarse = coarse_graph(graph, groups, region, self.context_nodes, exterior)
            assert len(coarse.nodes) <= self.budget
            tick = time.perf_counter()
            if self.initializer == "diffusion":
                xy = self.sampler(coarse, self.seed + len(self.trace))
            elif self.initializer == "spectral":
                xy = spectral_layout(coarse, self.seed + len(self.trace))
            elif self.initializer == "random":
                xy = np.random.default_rng(self.seed + len(self.trace)).uniform(
                    0, 1, (len(coarse.nodes), 2)
                ) * [coarse.width, coarse.height]
                xy[coarse.fixed] = coarse.positions[coarse.fixed]
            else:
                raise ValueError(f"Unknown initializer {self.initializer}")
            self.trace.append(
                {
                    "depth": depth,
                    "input_nodes": len(coarse.nodes),
                    "movable_groups": len(groups),
                    "region": list(region),
                    "members": groups,
                    "sampler_seconds": time.perf_counter() - tick,
                    **statistics(graph, groups),
                }
            )
            if all(len(g) == 1 for g in groups):
                for k, g in enumerate(groups):
                    output[g[0]] = xy[k] + region[:2]
            else:
                regions = _regions(groups, graph, region, xy)
                estimates = dict(exterior)
                for g, r in zip(groups, regions, strict=True):
                    for i in g:
                        estimates[i] = [(r[0] + r[2]) / 2, (r[1] + r[3]) / 2]
                for g, r in zip(groups, regions, strict=True):
                    if len(g) == 1:
                        output[g[0]] = [(r[0] + r[2]) / 2, (r[1] + r[3]) / 2]
                    else:
                        descend(g, r, depth + 1, estimates)

        descend(movable, (0, 0, graph.width, graph.height), 0, {})
        placement_seconds = time.perf_counter() - start
        before = output.copy()
        tick = time.perf_counter()
        output, packing = legalize(graph, output)
        legalization_seconds = time.perf_counter() - tick
        refinement = {}
        tick = time.perf_counter()
        if self.refinement_passes:
            from .metrics import evaluate
            from .refine import refine

            if evaluate(graph, output)["legal"]:
                output, refinement = refine(graph, output, self.refinement_passes)
        return output, {
            "trace": self.trace,
            "max_input_nodes": max((s["input_nodes"] for s in self.trace), default=0),
            "placement_seconds": placement_seconds,
            "legalization_seconds": legalization_seconds,
            "refinement_seconds": time.perf_counter() - tick,
            "pre_legalization_positions": before.tolist(),
            **packing,
            **refinement,
        }
