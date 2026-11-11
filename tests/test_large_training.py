import runpy

import numpy as np
import pytest
import torch

from ai_placement.diffusion import condition
from ai_placement.netlist import Netlist
from ai_placement.training_data import ConditionCache, validation_records


def test_packed_conditioning_matches_physical_graph_and_checks_integrity(tmp_path):
    generate_one = runpy.run_path("scripts/generate_large_dataset.py")["generate_one"]
    record = generate_one((str(tmp_path), 0, "train", 32, 101234))
    graph = Netlist.load(tmp_path / record["path"])
    assert graph.fingerprint() == record["fingerprint"]
    cache = ConditionCache(tmp_path, "cpu", True, capacity=1)
    packed = cache.get(record)
    direct = condition(graph, "cpu", True)
    for key in ["x", "edge_index", "edge_attr", "fixed", "reference"]:
        torch.testing.assert_close(packed[key], direct[key], rtol=0, atol=0)
    assert np.isfinite(graph.positions).all()
    path = tmp_path / record["conditioning_v2_path"]
    path.write_bytes(path.read_bytes() + b"corrupted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        ConditionCache(tmp_path, "cpu", True).get(record)


def test_large_validation_covers_all_node_budgets():
    records = [{"nodes": n, "index": i} for n in [32, 64, 128] for i in range(100)]
    chosen = validation_records(records, 30, balanced=True)
    assert len(chosen) == 30
    assert all(sum(r["nodes"] == n for r in chosen) == 10 for n in [32, 64, 128])
