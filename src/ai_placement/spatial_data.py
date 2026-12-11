"""Supervised local training graphs from a recovered reference placement.

The recovered hierarchy's groups are connectivity-derived and spatially dispersed:
measured on RocketTile, the median group occupies 75-120x the bounding area of its
own cells, so a group's reference positions cannot be normalized into one rectangle.
Training on those frames would clip 98.9% of targets and teach boundary placement.

This builder instead cuts the reference layout into a balanced kd-tree of spatial
regions and emits one supervised local graph per region: real cells with real sizes
and exact pin offsets, exterior endpoints pooled into at most `anchor_limit`
zero-size anchors exactly as `clustering.coarse_graph` does at inference, and the
reference centres normalized into the region as targets. It matches the majority of
inference calls, which are all-singleton local graphs of real cells.

Inference never reads this file or any reference coordinate; the hierarchy replay
uses only the netlist, the trace and the trained weights. The split is by top-level
spatial bin, so no region is shared between train, validation and test.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .netlist import Net, Netlist, Node, Pin


class _KdRegions:
    """Balanced spatial kd-tree; leaves hold at most `capacity` cell centres."""

    def __init__(self, capacity, min_cells, split_probability, rng, depth=3):
        self.capacity = capacity
        self.min_cells = min_cells
        self.split_probability = split_probability
        self.rng = rng
        self.depth = depth
        self.leaves: list = []

    def run(self, centers, ids, region):
        self._walk(centers, ids, region, ())
        return self.leaves

    def _walk(self, centers, ids, region, path):
        x0, y0, x1, y1 = region
        if len(ids) <= 2 or (
            len(ids) <= self.capacity
            and (len(ids) <= self.min_cells * 4 or self.rng.random() < self.split_probability)
        ):
            bin_id = path[: self.depth]
            self.leaves.append((region, ids, bin_id + (0,) * (self.depth - len(bin_id))))
            return
        axis = 0 if (x1 - x0) >= (y1 - y0) else 1
        order = ids[np.argsort(centers[ids, axis], kind="stable")]
        mid = len(order) // 2
        cut = float(centers[order[mid - 1], axis] + centers[order[mid], axis]) / 2
        left = (x0, y0, cut, y1) if axis == 0 else (x0, y0, x1, cut)
        right = (cut, y0, x1, y1) if axis == 0 else (x0, cut, x1, y1)
        self._walk(centers, order[:mid], left, path + (0,))
        self._walk(centers, order[mid:], right, path + (1,))


def _anchor_key(position, offset, region, limit):
    x0, y0, x1, y1 = region
    w, h = x1 - x0, y1 - y0
    px = float(np.clip(position[0] + offset[0] - x0, 0, w))
    py = float(np.clip(position[1] + offset[1] - y0, 0, h))
    angle = np.arctan2(py - h / 2, px - w / 2)
    return int((angle + np.pi) / (2 * np.pi) * limit) % limit, px, py


def build_spatial_reference_dataset(
    graph: Netlist,
    output,
    capacity: int = 120,
    anchor_limit: int = 8,
    seed: int = 0,
    val_fraction: float = 0.125,
    test_fraction: float = 0.125,
    min_cells: int = 8,
    split_probability: float = 0.5,
) -> dict:
    output = Path(output)
    if (output / "manifest.json").exists():
        raise FileExistsError("dataset manifest exists; choose a new output directory")
    positions = graph.positions
    sizes = graph.sizes
    fixed = graph.fixed
    movable = np.flatnonzero(~fixed)

    rng = np.random.default_rng(seed)
    leaves = _KdRegions(capacity, min_cells, split_probability, rng).run(
        positions, movable, (0.0, 0.0, graph.width, graph.height)
    )

    incident: dict[int, list[int]] = {}
    for k, net in enumerate(graph.nets):
        for node in {p.node for p in net.pins}:
            incident.setdefault(node, []).append(k)

    bins = sorted({path for _, _, path in leaves})
    order = [bins[i] for i in rng.permutation(len(bins))]
    n_test = max(1, int(round(len(bins) * test_fraction)))
    n_val = max(1, int(round(len(bins) * val_fraction)))
    split_of_bin = {}
    for position, path in enumerate(order):
        split_of_bin[path] = "test" if position < n_test else (
            "val" if position < n_test + n_val else "train"
        )

    samples = []
    stats = {
        "regions": len(leaves),
        "emitted": 0,
        "skipped": 0,
        "cells": 0,
        "anchors": 0,
        "node_count_histogram": {},
        "clipped_targets": 0,
    }
    for region, ids, path in leaves:
        x0, y0, x1, y1 = region
        w, h = x1 - x0, y1 - y0
        if len(ids) > capacity or w <= 0 or h <= 0:
            stats["skipped"] += 1
            continue
        local = {int(i) for i in ids}
        net_seen = set()
        projected = []
        anchors: dict[int, tuple] = {}
        for node in ids:
            for k in incident.get(int(node), ()):
                if k in net_seen:
                    continue
                net_seen.add(k)
                net = graph.nets[k]
                pins = []
                for pin in net.pins:
                    if pin.node in local:
                        pins.append((pin.node, float(pin.dx), float(pin.dy)))
                    elif anchor_limit:
                        key, px, py = _anchor_key(
                            positions[pin.node], (pin.dx, pin.dy), region, anchor_limit
                        )
                        anchors.setdefault(key, (px, py))
                        pins.append((("a", key), 0.0, 0.0))
                if len({p[0] for p in pins}) >= 2:
                    projected.append((pins, net.weight, net.name))
        if not projected:
            stats["skipped"] += 1
            continue

        nodes = []
        cell_index = {}
        for i in ids:
            cell_index[int(i)] = len(nodes)
            nodes.append(
                Node(
                    f"c{int(i)}",
                    float(sizes[i, 0]),
                    float(sizes[i, 1]),
                    0.0,
                    0.0,
                    graph.nodes[i].kind,
                    False,
                    graph.nodes[i].orientation,
                )
            )
        anchor_keys = sorted(anchors)
        anchor_index = {key: len(nodes) + k for k, key in enumerate(anchor_keys)}
        for key in anchor_keys:
            px, py = anchors[key]
            nodes.append(Node(f"anchor{key}", 0, 0, px, py, "port", True))
        if len(nodes) > 128:
            stats["skipped"] += 1
            continue

        nets = []
        for pins, weight, name in projected:
            resolved = []
            seen = set()
            for node, dx, dy in pins:
                index = cell_index[node] if not isinstance(node, tuple) else anchor_index[node[1]]
                key = (index, round(dx, 6), round(dy, 6))
                if key in seen:
                    continue
                seen.add(key)
                resolved.append(Pin(index, dx, dy))
            if len({p.node for p in resolved}) >= 2:
                nets.append(Net(resolved, weight, name))
        if not nets:
            stats["skipped"] += 1
            continue

        for k, i in enumerate(ids):
            u = (positions[i, 0] - x0) / w
            v = (positions[i, 1] - y0) / h
            if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
                stats["clipped_targets"] += 1
            nodes[k].x = float(np.clip(u, 0, 1) * w)
            nodes[k].y = float(np.clip(v, 0, 1) * h)

        sample = Netlist("spatial-local", w, h, nodes, nets).validate()
        split = split_of_bin[path]
        name = Path(split) / f"rkt-s{len(samples):05d}.json"
        sample.metadata = {
            "source": "rockettile-original-reference",
            "region": [float(v) for v in region],
            "cells": int(len(ids)),
            "anchors": len(anchor_keys),
            "spatial_bin": "".join(map(str, path)),
            "notes": "spatial subset of the recovered reference; targets are reference centres",
        }
        sample.save(output / name)
        stats["emitted"] += 1
        stats["cells"] += int(len(ids))
        stats["anchors"] += len(anchor_keys)
        stats["node_count_histogram"][str(len(nodes))] = (
            stats["node_count_histogram"].get(str(len(nodes)), 0) + 1
        )
        samples.append(
            {
                "path": str(name),
                "split": split,
                "nodes": len(nodes),
                "parent_id": f"bin-{''.join(map(str, path))}",
                "fingerprint": sample.fingerprint(),
            }
        )

    train = {s["fingerprint"] for s in samples if s["split"] == "train"}
    kept, dropped = [], 0
    for s in samples:
        if s["split"] != "train" and s["fingerprint"] in train:
            (output / s["path"]).unlink()
            dropped += 1
            continue
        kept.append(s)
    manifest = {
        "version": 1,
        "generator": "rockettile-original-spatial",
        "seed": seed,
        "capacity": capacity,
        "anchor_limit": anchor_limit,
        "samples": kept,
        "statistics": stats | {"dropped_structural_leak": dropped},
        "split_policy": "top-level spatial bin (kd-tree depth 3); no region shared across splits",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {
        "output": str(output),
        "samples": len(kept),
        "splits": {s: sum(1 for r in kept if r["split"] == s) for s in ("train", "val", "test")},
        **stats,
    }
