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


def validation_records(records, count, balanced=False):
    if not balanced:
        return records[:count]
    groups = {}
    for record in records:
        groups.setdefault(record["nodes"], []).append(record)
    chosen = []
    for i in range(max(map(len, groups.values()), default=0)):
        for n in sorted(groups):
            if i < len(groups[n]):
                chosen.append(groups[n][i])
                if len(chosen) == count:
                    return chosen
    return chosen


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
