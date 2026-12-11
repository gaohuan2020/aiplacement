"""Bounded device cache and checked, precomputed conditioning for large datasets."""

import hashlib
import io
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from .conditioning import condition_arrays
from .netlist import Netlist


def _selection_identity(record):
    """Identity of the hierarchy record, shared by its different copies."""
    if "record" in record:
        return ("record", int(record["record"]))
    if "fingerprint" in record:
        return ("fingerprint", str(record["fingerprint"]))
    if "path" in record:
        return ("path", str(record["path"]))
    return ("row", id(record))


def _representative_order(record):
    return (
        int(record.get("copy", 0)),
        str(record.get("path", record.get("index", ""))),
        int(record.get("nodes", 0)),
        int(record.get("depth", -1)),
    )


def _diversity_key(record, seen_depths, seen_subtrees, seen_sizes):
    depth = record.get("depth")
    subtree = record.get("parent_id")
    size = int(record["nodes"])
    return (
        0 if depth is not None and depth not in seen_depths else 1,
        0 if subtree is not None and subtree not in seen_subtrees else 1,
        0 if size not in seen_sizes else 1,
        -size,
        str(record.get("path", record.get("index", ""))),
        int(record.get("copy", 0)),
    )


def validation_records(records, count, balanced=False):
    """Deterministic validation selection over unique hierarchy records.

    Copies of one hierarchy record are not independent validation examples, so
    only the lowest-copy representative is eligible.  `balanced=False` round-
    robins over available depth-1 subtrees; `balanced=True` round-robins over
    exact node counts (the documented size-coverage mode).  Within a bucket the
    next record maximizes new depth, subtree and node-size coverage.  If `count`
    reaches the number of unique records, every unique record is returned.
    """
    if count < 1 or not records:
        return []

    unique: dict[tuple, dict] = {}
    for record in records:
        key = _selection_identity(record)
        current = unique.get(key)
        if current is None or _representative_order(record) < _representative_order(current):
            unique[key] = record
    records = list(unique.values())

    groups: dict[object, list[dict]] = {}
    if balanced:
        for record in records:
            groups.setdefault(int(record["nodes"]), []).append(record)
        buckets = [groups[size] for size in sorted(groups, reverse=True)]
    else:
        for record in records:
            groups.setdefault(str(record.get("parent_id", "")), []).append(record)
        buckets = [groups[subtree] for subtree in sorted(groups, key=str)]

    picks: list[dict] = []
    seen_depths: set = set()
    seen_subtrees: set = set()
    seen_sizes: set = set()
    while len(picks) < count:
        advanced = False
        for bucket in buckets:
            if not bucket:
                continue
            record = min(
                bucket,
                key=lambda r: _diversity_key(r, seen_depths, seen_subtrees, seen_sizes),
            )
            bucket.remove(record)
            picks.append(record)
            advanced = True
            if record.get("depth") is not None:
                seen_depths.add(record["depth"])
            if record.get("parent_id") is not None:
                seen_subtrees.add(record["parent_id"])
            seen_sizes.add(int(record["nodes"]))
            if len(picks) == count:
                return picks
        if not advanced:
            break
    return picks


class ConditionCache:
    def __init__(self, root, device, conditioning_v2, capacity=128):
        if capacity < 1:
            raise ValueError("Condition cache capacity must be positive")
        self.root, self.device = Path(root), device
        self.conditioning_v2, self.capacity = conditioning_v2, capacity
        self.items = OrderedDict()
        self.hits = self.misses = 0

    def get(self, record):
        key = record["path"]
        if key in self.items:
            self.hits += 1
            self.items.move_to_end(key)
            return self.items[key]
        self.misses += 1
        if self.conditioning_v2 and "conditioning_v2_path" in record:
            data = (self.root / record["conditioning_v2_path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != record["conditioning_sha256"]:
                raise ValueError(f"Packed conditioning checksum mismatch: {key}")
            with np.load(io.BytesIO(data), allow_pickle=False) as packed:
                if str(packed["fingerprint"]) != record["fingerprint"]:
                    raise ValueError(f"Packed conditioning fingerprint mismatch: {key}")
                arrays = {
                    k: packed[k] for k in ["x", "edge_index", "edge_attr", "fixed", "reference"]
                }
        else:
            graph = Netlist.load(self.root / key)
            if graph.fingerprint() != record["fingerprint"]:
                raise ValueError(f"Dataset changed since manifest was written: {key}")
            arrays = condition_arrays(graph, self.conditioning_v2)
        n = len(arrays["x"])
        if n > 128 or n != record["nodes"] or arrays["fixed"].all():
            raise ValueError(f"Invalid training graph size or movable objects: {key}")
        features = 6 if self.conditioning_v2 else 2
        edge_features = 5 if self.conditioning_v2 else 4
        edges = arrays["edge_index"]
        if (
            arrays["x"].shape != (n, features)
            or arrays["reference"].shape != (n, 2)
            or arrays["fixed"].shape != (n,)
            or edges.ndim != 2
            or edges.shape[0] != 2
            or arrays["edge_attr"].shape != (edges.shape[1], edge_features)
            or edges.min() < 0
            or edges.max() >= n
            or not all(np.isfinite(v).all() for v in arrays.values())
        ):
            raise ValueError(f"Invalid conditioning tensor shapes or values: {key}")
        cond = Data(**{k: torch.as_tensor(v, device=self.device) for k, v in arrays.items()})
        self.items[key] = cond
        if len(self.items) > self.capacity:
            self.items.popitem(last=False)
        return cond
