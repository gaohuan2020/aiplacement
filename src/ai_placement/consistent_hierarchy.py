"""One decomposition for both training frames and inference frames.

Root cause of the previous training/inference mismatch: training graphs were
balanced kd-tree regions cut over the *reference* layout (`spatial_data.py`),
while inference replayed a *connectivity* partition whose groups are spatially
dispersed.  The model was trained on compact frames and evaluated on stretched
ones, and 98.9% of reference targets would have been clipped if the connectivity
groups had been used for supervision.

This module builds a single spatially-and-connectivity-aware hierarchy and emits
the supervised dataset *from that same hierarchy*, using exactly the functions
inference uses (`hierarchy._regions`, `clustering.coarse_graph`,
`hierarchical_inference._extend_exterior`).  Nothing about node features, edge
features, anchors, coordinate frames or normalization differs between the two
paths; only the training targets (reference group centres) are extra.

Partition rule per record: balanced kd split of the record's own cells over the
reference positions, then label propagation on net affinity with a spatial gate
and a cluster-size cap.  The kd split preserves locality; the propagation
recovers the connectivity the splice cut away.  Group regions used for the next
level are derived from a *simulated parent prediction* (reference + noise), not
from the reference, so training never sees an oracle parent.
"""

from __future__ import annotations

import gzip
import json
import math
import resource
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .clustering import coarse_graph, statistics
from .hierarchy import _regions
from .hierarchical_inference import _extend_exterior, build_tree, load_hierarchy
from .netlist import Netlist


@dataclass
class _View:
    """Netlist view used to build local graphs without scanning the full netlist."""

    nodes: list
    nets: list
    width: float
    height: float


def _incidence(graph: Netlist) -> list[list[int]]:
    incident: list[list[int]] = [[] for _ in range(len(graph.nodes))]
    for k, net in enumerate(graph.nets):
        for node in {p.node for p in net.pins}:
            incident[node].append(k)
    return incident


def _adjacency(graph: Netlist) -> list[dict]:
    adj: list[dict] = [dict() for _ in range(len(graph.nodes))]
    for net in graph.nets:
        vs = list(dict.fromkeys(p.node for p in net.pins))
        if len(vs) < 2:
            continue
        weight = net.weight / (len(vs) - 1)
        for a in vs:
            da = adj[a]
            for b in vs:
                if b != a:
                    da[b] = da.get(b, 0.0) + weight
    return adj


def _kd_parts(positions: np.ndarray, k: int) -> list[np.ndarray]:
    """Balanced kd partition of local indices into exactly `k` contiguous groups."""
    parts = [np.arange(len(positions))]
    while len(parts) < k:
        j = max(range(len(parts)), key=lambda t: len(parts[t]))
        part = parts.pop(j)
        if len(part) < 2:
            parts.append(part)
            break
        span = positions[part].max(axis=0) - positions[part].min(axis=0)
        axis = int(span[1] > span[0])
        order = part[np.argsort(positions[part, axis], kind="stable")]
        mid = len(order) // 2
        parts.extend([order[:mid], order[mid:]])
    return parts


def _group_count(n: int, depth: int, levels: int, capacity: int, max_groups: int) -> int:
    if levels <= 0:
        k = math.ceil(n / capacity)
    else:
        remaining = levels - 1 - depth
        if remaining <= 0:
            k = math.ceil(n / capacity)
        else:
            k = math.ceil((n / capacity) ** (1.0 / remaining))
    return int(max(2, min(max_groups, capacity, k)))


def _cut_fraction(nets: list, labels: np.ndarray, index_of: dict[int, int]) -> float:
    total = cut = 0.0
    for net in nets:
        touched = {
            int(labels[j]) for p in net.pins if (j := index_of.get(int(p.node))) is not None
        }
        total += net.weight
        if len(touched) > 1:
            cut += net.weight
    return cut / total if total else 0.0


def _rectify(groups, view, positions, region, rounds):
    """Make each group the set of cells inside the slice `_regions` would allocate.

    `_regions` slices a parent region by group area and predicted centre order.
    Groups whose extent does not match their slice produce out-of-frame targets,
    so the final partition is the fixed point of that assignment rule: centres
    come from cluster assignment, slices from centres, assignment from slices.
    """
    for _ in range(rounds):
        centres = np.array([positions[g].mean(axis=0) for g in groups])
        rects = _regions(groups, view, tuple(region), centres)
        cells = np.concatenate([np.asarray(g, dtype=np.int64) for g in groups])
        xy = positions[cells]
        labels = np.full(len(cells), -1, dtype=np.int64)
        for j, (x0, y0, x1, y1) in enumerate(rects):
            if not (labels < 0).any():
                break
            mask = (
                (xy[:, 0] >= x0)
                & (xy[:, 0] <= x1)
                & (xy[:, 1] >= y0)
                & (xy[:, 1] <= y1)
                & (labels < 0)
            )
            labels[mask] = j
        if (labels < 0).any():
            centres_xy = np.array([[(r[0] + r[2]) / 2, (r[1] + r[3]) / 2] for r in rects])
            left = np.flatnonzero(labels < 0)
            dist = ((xy[left, None, :] - centres_xy[None, :, :]) ** 2).sum(axis=-1)
            labels[left] = dist.argmin(axis=1)
        groups = [
            sorted(int(cells[i]) for i in np.flatnonzero(labels == j)) for j in range(len(groups))
        ]
        groups = [g for g in groups if g]
    return groups


def _partition(
    cells: np.ndarray,
    positions: np.ndarray,
    nets: list,
    adjacency: list[dict],
    k: int,
    region: tuple,
    rng: np.random.Generator,
    refine_rounds: int,
    gate: float,
    max_imbalance: float,
    view=None,
    rectify_rounds: int = 0,
) -> tuple[list[list[int]], dict]:
    """Spatial kd split refined by net-affinity label propagation."""
    local = positions[cells]
    parts = _kd_parts(local, k)
    labels = np.empty(len(cells), dtype=np.int64)
    for j, part in enumerate(parts):
        labels[part] = j
    index_of = {int(c): i for i, c in enumerate(cells)}
    before = _cut_fraction(nets, labels, index_of)
    diag = math.hypot(region[2] - region[0], region[3] - region[1]) or 1.0
    moved = 0
    if refine_rounds and k > 1:
        sizes = np.bincount(labels, minlength=k)
        hi = max(max_imbalance * len(cells) / k, len(cells) / k + 1)
        box = [
            (
                local[labels == j, 0].min(),
                local[labels == j, 1].min(),
                local[labels == j, 0].max(),
                local[labels == j, 1].max(),
            )
            if (labels == j).any()
            else (0.0, 0.0, 0.0, 0.0)
            for j in range(k)
        ]
        for _ in range(refine_rounds):
            round_moves = 0
            for li in rng.permutation(len(cells)):
                own = labels[li]
                votes: dict[int, float] = {}
                own_weight = 0.0
                for neighbour, weight in adjacency[int(cells[li])].items():
                    lj = index_of.get(neighbour)
                    if lj is None:
                        continue
                    other = labels[lj]
                    if other == own:
                        own_weight += weight
                    else:
                        votes[other] = votes.get(other, 0.0) + weight
                if not votes:
                    continue
                best, best_weight = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))
                if best_weight <= own_weight or sizes[best] + 1 > hi:
                    continue
                x0, y0, x1, y1 = box[best]
                dx = min(max(local[li, 0], x0), x1) - local[li, 0]
                dy = min(max(local[li, 1], y0), y1) - local[li, 1]
                if math.hypot(dx, dy) > gate * diag:
                    continue
                labels[li] = best
                sizes[own] -= 1
                sizes[best] += 1
                round_moves += 1
            moved += round_moves
            if not round_moves:
                break
    groups = [sorted(int(cells[i]) for i in np.flatnonzero(labels == j)) for j in range(k)]
    groups = [g for g in groups if g]
    if rectify_rounds and view is not None:
        groups = _rectify(groups, view, positions, region, rectify_rounds)
    after = _cut_fraction(nets, labels, index_of)
    return groups, {"cut_before": before, "cut_after": after, "moved": moved}


def _box_sizes(members, region, graph, pack=None, pack_scale=1.5):
    """Area share of every group as a (width, height) box, clipped to the parent."""
    x0, y0, x1, y1 = region
    w, h = max(x1 - x0, 1e-9), max(y1 - y0, 1e-9)
    cell_area = [max(sum(graph.nodes[i].width * graph.nodes[i].height for i in g), 1e-12)
                 for g in members]
    if pack is None:
        pack = (w * h) / max(sum(cell_area), 1e-12)
    pack *= pack_scale
    sizes = []
    for area in cell_area:
        bw = min(math.sqrt(area * pack * w / h), w)
        bh = min(math.sqrt(area * pack * h / w), h)
        sizes.append((float(bw), float(bh)))
    return sizes


def box_regions(members, region, xy, graph, pack=None, pack_scale=1.5):
    """Child frames centred on each predicted group position.

    `_regions` allocates a global guillotine slice per group, so a group's cells
    fall outside their slice whenever the design's density is not uniform (measures
    8-11% containment on RocketTile even with perfect centres).  A frame centred on
    the predicted position with the group's fair share of the parent area keeps the
    frame where the group actually is; frames may overlap, which legalization
    resolves, and no cell is ever allocated a frame that excludes it by construction.

    Ownership is *not* geometric.  The hierarchy partition already assigns every
    movable cell to exactly one group of exactly one record (singletons are the
    leaves), so overlapping frames are contextual only: they let boundary anchors
    and neighbouring groups be modelled together without granting a second output
    owner.  A local graph's anchors are fixed inputs and are never written to the
    assembled placement.  Physical overlap between predictions from different
    frames is expected and is removed by row/site legalization, not by this
    allocator.
    """
    x0, y0, x1, y1 = region
    frames = []
    for k, (bw, bh) in enumerate(_box_sizes(members, region, graph, pack, pack_scale)):
        cx = min(max(float(xy[k, 0]), x0), x1)
        cy = min(max(float(xy[k, 1]), y0), y1)
        # Deliberately not clipped to the parent frame: clipping off-centres the
        # frame and pushes the group's own reference target outside it. A frame
        # that overhangs the canvas costs legalization displacement, not validity.
        frames.append((float(cx - bw / 2), float(cy - bh / 2),
                       float(cx + bw / 2), float(cy + bh / 2)))
    return frames


def _cell_region(group: list[int], positions: np.ndarray) -> tuple[float, float, float, float]:
    xy = positions[group]
    x0, y0 = xy.min(axis=0)
    x1, y1 = xy.max(axis=0)
    pad = max(1.0, 1e-3 * max(x1 - x0, y1 - y0))
    return (float(x0 - pad), float(y0 - pad), float(x1 + pad), float(y1 + pad))


def build_hierarchy(
    graph: Netlist,
    budget: int = 128,
    context_nodes: int = 8,
    levels: int = 4,
    max_groups: int = 120,
    seed: int = 0,
    refine_rounds: int = 2,
    gate: float = 0.12,
    max_imbalance: float = 1.35,
    rectify_rounds: int = 0,
) -> tuple[list, dict]:
    if not 4 <= budget <= 128:
        raise ValueError("budget must be in [4,128]")
    if not 0 <= context_nodes < budget - 1:
        raise ValueError("context nodes must leave at least two movable slots")
    if levels not in (0,) and levels < 2:
        raise ValueError("levels must be >= 2")
    capacity = budget - context_nodes
    positions = graph.positions
    incident = _incidence(graph)
    adjacency = _adjacency(graph)
    rng = np.random.default_rng(seed)
    records: list = []
    started = time.perf_counter()

    def nets_of(cells: list[int]) -> list:
        seen: set[int] = set()
        for cell in cells:
            seen.update(incident[cell])
        return [graph.nets[k] for k in sorted(seen)]

    def emit(members: list[list[int]], region, depth: int) -> int:
        cells = [c for g in members for c in g]
        nets = nets_of(cells)
        view = _View(graph.nodes, nets, graph.width, graph.height)
        stats = statistics(view, members)
        coarse = coarse_graph(view, members, tuple(region), context_nodes, {})
        records.append(
            {
                "index": len(records),
                "depth": depth,
                "input_nodes": len(cells),
                "movable_groups": len(members),
                "context_nodes": context_nodes,
                "coarse_nodes": len(coarse.nodes),
                "local_nets_in": len(nets),
                "coarse_nets": len(coarse.nets),
                "region": [float(v) for v in region],
                "member_sizes": [len(g) for g in members],
                "members": [[int(c) for c in g] for g in members],
                "clusters": len(members),
                "area_imbalance": float(stats["area_imbalance"]),
                "cut_net_weight_fraction": float(stats["cut_net_weight_fraction"]),
                "covered_vertices": int(stats["covered_vertices"]),
                "seconds": 0.0,
            }
        )
        return len(records) - 1

    def descend(cells: list[int], region, depth: int) -> None:
        if len(cells) <= capacity:
            emit([[c] for c in cells], region, depth)
            return
        k = _group_count(len(cells), depth, levels, capacity, max_groups)
        cells_array = np.asarray(cells, dtype=np.int64)
        nets = nets_of(cells)
        groups, _ = _partition(
            cells_array,
            positions,
            nets,
            adjacency,
            k,
            region,
            rng,
            refine_rounds,
            gate,
            max_imbalance,
            view=_View(graph.nodes, nets, graph.width, graph.height),
            rectify_rounds=rectify_rounds,
        )
        emit(groups, region, depth)
        for group in groups:
            if len(group) > 1:
                descend(group, _cell_region(group, positions), depth + 1)

    descend(np.flatnonzero(~graph.fixed).tolist(), (0.0, 0.0, graph.width, graph.height), 0)

    # Replay places every singleton group (in any record) directly; only
    # multi-cell groups are recursed, so singletons are the effective leaves.
    leaf_cells = [g[0] for r in records for g in r["members"] if len(g) == 1]
    movable = np.flatnonzero(~graph.fixed)
    covered = np.zeros(len(graph.nodes), dtype=np.int64)
    covered[leaf_cells] += 1
    summary = {
        "name": graph.name,
        "partition": "spatial-connectivity",
        "initializer": "simulated-parent",
        "region_rule": "box",
        "seed": seed,
        "budget": budget,
        "context_nodes": context_nodes,
        "target_levels": levels,
        "max_groups": max_groups,
        "refine_rounds": refine_rounds,
        "movable_nodes": int(len(movable)),
        "fixed_nodes": int(graph.fixed.sum()),
        "levels": int(max(r["depth"] for r in records)) + 1,
        "local_graphs": len(records),
        "max_input_nodes": int(max(r["input_nodes"] for r in records)),
        "max_coarse_nodes": int(max(r["coarse_nodes"] for r in records)),
        "max_anchors": int(max(r["coarse_nodes"] - r["movable_groups"] for r in records)),
        "max_group_cells": int(max(max(r["member_sizes"]) for r in records)),
        "graphs_by_depth": {
            str(d): sum(1 for r in records if r["depth"] == d)
            for d in sorted({r["depth"] for r in records})
        },
        "leaf_coverage": {
            "unique_leaves": int(len(leaf_cells)),
            "duplicates": int((covered[movable] > 1).sum()),
            "missing_movable": int((covered[movable] == 0).sum()),
            "extra_nonmovable": int(covered[graph.fixed].sum()),
        },
        "mean_cut_net_weight_fraction": float(
            np.mean([r["cut_net_weight_fraction"] for r in records])
        ),
        "runtime_seconds": time.perf_counter() - started,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    if summary["leaf_coverage"]["duplicates"] or summary["leaf_coverage"]["missing_movable"]:
        raise ValueError(f"hierarchy does not partition movable cells: {summary['leaf_coverage']}")
    return records, summary


def save_hierarchy(trace: list, summary: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=1) as stream:
        json.dump({"summary": summary, "trace": trace}, stream)
    (path.parent / "hierarchy-audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    return path


def audit_compactness(graph: Netlist, trace: list, rule: str = "box") -> dict:
    """Per-level node distribution, group compactness and oracle target containment."""
    positions = graph.positions
    sizes = graph.sizes
    levels: dict[str, dict] = {}
    ratios: list[float] = []
    oracle_ok = 0
    oracle_total = 0
    for record in trace:
        level = levels.setdefault(
            str(record["depth"]),
            {"graphs": 0, "nodes": [], "coarse": [], "anchors": [], "nets": []},
        )
        level["graphs"] += 1
        level["nodes"].append(record["input_nodes"])
        level["coarse"].append(record["coarse_nodes"])
        level["anchors"].append(record["coarse_nodes"] - record["movable_groups"])
        level["nets"].append(record["local_nets_in"])
        region = np.asarray(record["region"], dtype=float)
        groups = record["members"]
        for group in groups:
            if len(group) < 2:
                continue
            xy = positions[group]
            cell_area = float(sizes[group].prod(axis=1).sum())
            extent = xy.max(axis=0) - xy.min(axis=0)
            ratios.append(float(extent.prod() / max(cell_area, 1e-12)))
        if len(groups) == 1:
            continue
        # What `place()`/replay would allocate given perfect group centres: the
        # sharpest measure of whether this partition is representable at all.
        w = max(region[2] - region[0], 1e-9)
        h = max(region[3] - region[1], 1e-9)
        centres = np.array(
            [[(positions[g].mean(axis=0)[0] - region[0]) / w,
              (positions[g].mean(axis=0)[1] - region[1]) / h] for g in groups]
        )
        if rule == "box":
            regions = box_regions(groups, tuple(region), centres * [w, h] + region[:2], graph)
        else:
            regions = _regions(groups, graph, tuple(region), centres * [w, h] + region[:2])
        for group, box in zip(groups, regions):
            if len(group) < 2:
                continue
            xy = positions[group]
            inside = (
                (xy[:, 0] >= box[0] - 1e-6)
                & (xy[:, 0] <= box[2] + 1e-6)
                & (xy[:, 1] >= box[1] - 1e-6)
                & (xy[:, 1] <= box[3] + 1e-6)
            )
            oracle_ok += int(inside.all())
            oracle_total += 1
    out = {}
    for depth, level in levels.items():
        nodes = np.asarray(level["nodes"])
        out[depth] = {
            "graphs": level["graphs"],
            "input_nodes_max": int(nodes.max()),
            "input_nodes_median": float(np.median(nodes)),
            "coarse_max": int(max(level["coarse"])),
            "anchors_max": int(max(level["anchors"])),
            "local_nets_max": int(max(level["nets"])),
            "graphs_without_nets": int(sum(1 for v in level["nets"] if v == 0)),
        }
    return {
        "levels": out,
        "group_count": len(ratios),
        "bbox_to_cell_area_ratio_median": float(np.median(ratios)),
        "bbox_to_cell_area_ratio_p90": float(np.percentile(ratios, 90)),
        "oracle_groups_inside_slice": oracle_ok,
        "oracle_groups_total": oracle_total,
        "oracle_groups_inside_fraction": oracle_ok / max(oracle_total, 1),
    }


@dataclass
class _FramePlan:
    """Frames, exterior estimates and simulated parent output for every record.

    `frames[index]` is exactly the frame inference assigns to that record:
    the root uses the canvas, every other record uses the box frame its parent
    produces from the simulated parent layout.  `predictions[index]` is that
    simulated layout in the record's own normalised frame.
    """

    frames: dict[int, tuple]
    exterior: dict[int, dict]
    predictions: dict[int, np.ndarray]


_PARENT_ERROR_BOUND = 0.9


def _simulated_parent_error(target, half, rng, noise: float):
    """Perturb normalised group centres by an inference-compatible parent error.

    The draw depends only on the record's frame geometry (`half`, already the
    child half-size normalised by the parent frame), the configured noise scale
    and the RNG state.  Reference group spread never enters: a tight group and a
    dispersed group with the same frame receive the same perturbation.
    """
    if noise <= 0:
        return target
    draw = rng.normal(0.0, 1.0, size=target.shape) * noise * half
    limit = _PARENT_ERROR_BOUND * half
    return target + np.clip(draw, -limit, limit)


def _frame_plan(graph: Netlist, trace: list, seed: int = 0, copy: int = 0, noise: float = 0.3):
    """Single source of truth for training frames and anchor exteriors.

    The chain mirrors `hierarchical_inference._replay_shard`: a record's frame is
    `box_regions` applied to its parent frame and the parent's predicted group
    centres, and its exterior estimates are `_extend_exterior` over those same
    rectangles.  Parent error is a fixed-bound Gaussian offset scaled by each
    child frame's half-size; it uses no reference spread or target slack.
    """
    positions = graph.positions
    _parent, _slot, children = build_tree(trace)
    rng = np.random.default_rng(seed * 1000 + copy)
    frames: dict[int, tuple] = {0: tuple(float(v) for v in trace[0]["region"])}
    exterior: dict[int, dict] = {0: {}}
    predictions: dict[int, np.ndarray] = {}
    stack = [0]
    while stack:
        index = stack.pop()
        record = trace[index]
        frame = frames[index]
        groups = record["members"]
        w, h = max(frame[2] - frame[0], 1e-9), max(frame[3] - frame[1], 1e-9)
        sizes = _box_sizes(groups, frame, graph)
        centres = np.array([positions[group].mean(axis=0) for group in groups])
        target = (centres - np.asarray(frame[:2])) / [w, h]
        half = np.array([[sizes[k][0] / 2 / w, sizes[k][1] / 2 / h]
                         for k in range(len(groups))])
        prediction = _simulated_parent_error(target, half, rng, noise)
        predictions[index] = prediction
        rects = box_regions(groups, frame, prediction * [w, h] + np.asarray(frame[:2]), graph)
        estimates = _extend_exterior(record, rects, exterior[index])
        for k in range(len(groups)):
            child = children.get((index, k))
            if child is None:
                continue
            frames[child] = tuple(float(v) for v in rects[k])
            exterior[child] = estimates
            stack.append(child)
    return _FramePlan(frames=frames, exterior=exterior, predictions=predictions)


def emit_consistent_dataset(
    graph: Netlist,
    trace_path: str | Path,
    output: str | Path,
    copies: int = 4,
    noise: float = 0.03,
    anchor_limit: int = 8,
    seed: int = 0,
    val_fraction: float = 0.125,
    test_fraction: float = 0.125,
) -> dict:
    output = Path(output)
    if (output / "manifest.json").exists():
        raise FileExistsError("dataset manifest exists; choose a new output directory")
    if copies < 1:
        raise ValueError("copies must be >= 1")
    summary, trace = load_hierarchy(trace_path)
    if int(anchor_limit) != int(summary["context_nodes"]):
        raise ValueError(
            "training anchor limit must equal the hierarchy context_nodes used at inference"
        )
    parent, _slot, _children = build_tree(trace)
    positions = graph.positions
    incident = _incidence(graph)

    # Split by depth-1 subtree: no region, frame or cell is shared across splits.
    subtree = np.full(len(trace), -1, dtype=np.int64)
    for index in range(len(trace)):
        node = index
        while trace[node]["depth"] > 1:
            node = int(parent[node])
        subtree[index] = node if trace[node]["depth"] == 1 else -1
    roots = sorted({int(s) for s in subtree if s >= 0})
    order = np.random.default_rng(seed).permutation(len(roots))
    n_test = max(1, int(round(len(roots) * test_fraction)))
    n_val = max(1, int(round(len(roots) * val_fraction)))
    split_of_root = {}
    for position, pick in enumerate(order):
        split_of_root[roots[pick]] = (
            "test" if position < n_test else "val" if position < n_test + n_val else "train"
        )

    def nets_of(cells: list[int]) -> list:
        seen: set[int] = set()
        for cell in cells:
            seen.update(incident[cell])
        return [graph.nets[k] for k in sorted(seen)]

    stats = {
        "records": len(trace),
        "emitted": 0,
        "candidate_samples": 0,
        "candidate_targets": 0,
        "cells": 0,
        "anchors": 0,
        "targets": 0,
        "targets_out_of_frame": 0,
        "targets_clipped": 0,
        "max_target_deviation": 0.0,
        "root_train_samples": 0,
        "root_diagnostic_samples": 0,
        "skipped_no_nets": 0,
        "skipped_clipped_samples": 0,
        "skipped_sample_targets": 0,
        "skipped_clipped_groups": 0,
        "skipped_clipped_targets": 0,
        "records_emitted": 0,
        "records_clipped": 0,
        "records_fully_clipped": 0,
        "node_count_histogram": {},
        "splits": {"train": 0, "val": 0, "test": 0},
    }
    samples = []
    emitted_records: set[int] = set()
    clipped_records: set[int] = set()

    for copy in range(copies):
        plan = _frame_plan(graph, trace, seed, copy, noise)
        for record in trace:
            index = record["index"]
            groups = record["members"]
            cells = [c for g in groups for c in g]
            nets = nets_of(cells)
            if not nets:
                stats["skipped_no_nets"] += 1
            if record["depth"] == 0:
                # Every copy of the root sees the same input; the first one trains
                # the actual Root task, the others are held-out diagnostics only.
                split = "train" if copy == 0 else "val"
                diagnostic = split != "train"
            else:
                split = split_of_root[int(subtree[index])]
                diagnostic = False
            frame = np.asarray(plan.frames[index], dtype=np.float64)
            w, h = frame[2] - frame[0], frame[3] - frame[1]
            centres = np.array([positions[g].mean(axis=0) for g in groups])
            source = (centres - frame[:2]) / [w, h]
            outside = (source < 0.0) | (source > 1.0)
            clipped = int(outside.any(axis=1).sum())
            stats["candidate_samples"] += 1
            stats["candidate_targets"] += len(groups)
            if clipped:
                # The denoising loss has no per-node supervision mask, so a sample
                # with any out-of-frame target is excluded rather than clipped.
                stats["skipped_clipped_samples"] += 1
                stats["skipped_sample_targets"] += len(groups)
                stats["skipped_clipped_groups"] += clipped
                stats["skipped_clipped_targets"] += int(outside.sum())
                clipped_records.add(index)
                continue
            target = source
            deviation = 0.0
            view = _View(graph.nodes, nets, graph.width, graph.height)
            sample = coarse_graph(
                view, groups, tuple(frame), anchor_limit, plan.exterior[index]
            )
            if len(sample.nodes) > int(summary["budget"]):
                raise ValueError(
                    f"record {index} has {len(sample.nodes)} nodes above budget "
                    f"{summary['budget']}"
                )
            for k in range(len(groups)):
                node = sample.nodes[k]
                node.x = float(target[k, 0] * w)
                node.y = float(target[k, 1] * h)
            sample.metadata = {
                "source": "rockettile-original-consistent",
                "record": int(index),
                "depth": int(record["depth"]),
                "copy": int(copy),
                "frame": [float(v) for v in frame],
                "frame_rule": "box",
                "root": bool(record["depth"] == 0),
                "diagnostic": bool(diagnostic),
                "targets_clipped": clipped,
                "target_deviation": deviation,
                "spatial_bin": f"sub-{int(subtree[index])}",
                "notes": "frame is the inference box frame from the simulated parent "
                "chain; targets are reference group centres, and samples whose "
                "targets leave the frame are excluded",
            }
            name = Path(split) / f"r{index:05d}-c{copy}.json"
            sample.save(output / name)
            emitted_records.add(index)
            inside = int(np.sum((target < 0.0) | (target > 1.0), axis=1).sum())
            stats["emitted"] += 1
            stats["splits"][split] += 1
            stats["cells"] += len(cells)
            stats["anchors"] += len(sample.nodes) - len(groups)
            stats["targets"] += len(groups)
            stats["targets_out_of_frame"] += inside
            stats["targets_clipped"] += clipped
            stats["max_target_deviation"] = max(stats["max_target_deviation"], deviation)
            if record["depth"] == 0:
                key = "root_train_samples" if split == "train" else "root_diagnostic_samples"
                stats[key] += 1
            key = str(len(sample.nodes))
            stats["node_count_histogram"][key] = stats["node_count_histogram"].get(key, 0) + 1
            samples.append(
                {
                    "path": str(name),
                    "split": split,
                    "nodes": len(sample.nodes),
                    "parent_id": f"sub-{int(subtree[index])}",
                    "fingerprint": sample.fingerprint(),
                    "record": int(index),
                    "copy": int(copy),
                    "depth": int(record["depth"]),
                    "root": bool(record["depth"] == 0),
                    "diagnostic": bool(diagnostic),
                    "frame": [float(v) for v in frame],
                }
            )

    stats["emitted"] = len(samples)
    stats["records_emitted"] = len(emitted_records)
    stats["records_clipped"] = len(clipped_records)
    stats["records_fully_clipped"] = len(clipped_records - emitted_records)
    manifest = {
        "version": 3,
        "generator": "rockettile-original-consistent",
        "seed": seed,
        "copies": copies,
        "noise": noise,
        "anchor_limit": anchor_limit,
        "capacity": int(summary["budget"]),
        "hierarchy": str(Path(trace_path).resolve()),
        "hierarchy_summary": summary,
        "samples": samples,
        "statistics": stats,
        "split_policy": (
            "depth-1 subtree; root trains on copy 0 and is a val diagnostic on later "
            "copies; no cell or frame is shared across non-root splits"
        ),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {
        "output": str(output),
        "samples": len(samples),
        "splits": stats["splits"],
        "records": stats["records"],
        "targets": stats["targets"],
        "targets_out_of_frame": stats["targets_out_of_frame"],
        "targets_clipped": stats["targets_clipped"],
        "candidate_samples": stats["candidate_samples"],
        "candidate_targets": stats["candidate_targets"],
        "skipped_clipped_samples": stats["skipped_clipped_samples"],
        "skipped_sample_targets": stats["skipped_sample_targets"],
        "skipped_clipped_groups": stats["skipped_clipped_groups"],
        "skipped_clipped_targets": stats["skipped_clipped_targets"],
        "records_emitted": stats["records_emitted"],
        "records_clipped": stats["records_clipped"],
        "records_fully_clipped": stats["records_fully_clipped"],
        "max_target_deviation": stats["max_target_deviation"],
        "root_train_samples": stats["root_train_samples"],
        "root_diagnostic_samples": stats["root_diagnostic_samples"],
        "max_nodes": max((s["nodes"] for s in samples), default=0),
    }
