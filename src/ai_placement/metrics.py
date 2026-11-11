"""Metrics always evaluated on original hypernets and physical pin positions."""

import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union

from .netlist import Netlist, placement_array


def hpwl(graph: Netlist, xy: np.ndarray) -> float:
    xy = placement_array(graph, xy)
    total = 0.0
    for net in graph.nets:
        p = np.array([xy[p.node] + (p.dx, p.dy) for p in net.pins])
        total += net.weight * np.ptp(p, axis=0).sum()
    return float(total)


def evaluate(graph: Netlist, xy: np.ndarray, tolerance: float = 1e-7) -> dict:
    xy = placement_array(graph, xy)
    sizes = graph.sizes
    lo, hi = xy - sizes / 2, xy + sizes / 2
    physical = np.flatnonzero(np.prod(sizes, axis=1) > 0)
    rectangles = [box(*lo[i], *hi[i]) for i in physical]
    area = float(np.prod(sizes, axis=1).sum())
    canvas = box(0, 0, graph.width, graph.height)
    occupied = unary_union(rectangles) if rectangles else box(0, 0, 0, 0)
    overlap_count, overlap_sum = 0, 0.0
    # Vectorized rows avoid allocating an N*N array for large original netlists.
    for k, i in enumerate(physical):
        js = physical[k + 1 :]
        extent = np.minimum(hi[i], hi[js]) - np.maximum(lo[i], lo[js])
        a = np.maximum(extent, 0).prod(axis=1)
        overlap_count += int((extent > tolerance).all(axis=1).sum())
        overlap_sum += float(a.sum())
    out = (lo[physical] < -tolerance).any(axis=1) | (
        hi[physical] > np.array([graph.width, graph.height]) + tolerance
    ).any(axis=1)
    fixed_errors = np.linalg.norm(xy[graph.fixed] - graph.positions[graph.fixed], axis=1)
    blockage_area, blockage_count = 0.0, 0
    for b in graph.blockages:
        ext = np.minimum(hi[physical], b[2:]) - np.maximum(lo[physical], b[:2])
        a = np.maximum(ext, 0).prod(axis=1)
        blockage_area += float(a.sum())
        blockage_count += int((ext > tolerance).all(axis=1).sum())
    # RUDY-style proxy, not routed congestion or Circuit Training PLC congestion.
    bins = 16
    rudy = np.zeros((bins, bins))
    for net in graph.nets:
        p = np.array([xy[p.node] + (p.dx, p.dy) for p in net.pins])
        low, high = p.min(axis=0), p.max(axis=0)
        ix0, iy0 = np.clip(
            np.floor(low / [graph.width, graph.height] * bins).astype(int), 0, bins - 1
        )
        ix1, iy1 = np.clip(
            np.floor(high / [graph.width, graph.height] * bins).astype(int), 0, bins - 1
        )
        span = np.maximum(high - low, np.array([graph.width, graph.height]) / bins)
        rudy[iy0 : iy1 + 1, ix0 : ix1 + 1] += net.weight * span.sum() / span.prod()
    violations = int((fixed_errors > tolerance).sum())
    return {
        "hpwl": hpwl(graph, xy),
        "legality": min(1.0, float(occupied.intersection(canvas).area / area)) if area else 1.0,
        "overlap_pairs": overlap_count,
        "overlap_area_pairwise": overlap_sum,
        "out_of_bounds": int(out.sum()),
        "fixed_violations": violations,
        "blockage_violations": blockage_count,
        "blockage_overlap_area": blockage_area,
        "legal": overlap_count == 0 and not out.any() and not violations and not blockage_count,
        "utilization": area / (graph.width * graph.height),
        "rudy_proxy_peak": float(rudy.max()),
        "rudy_proxy_mean": float(rudy.mean()),
    }
