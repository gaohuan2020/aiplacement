import json

import numpy as np
import pytest
from _fixtures import grid_design

from ai_placement.netlist import Netlist
from ai_placement.spatial_data import build_spatial_reference_dataset


def test_spatial_dataset_is_consistent_and_disjoint(tmp_path):
    graph = grid_design(cells=120)
    result = build_spatial_reference_dataset(graph, tmp_path / "ds", capacity=24, min_cells=6)
    manifest = json.loads((tmp_path / "ds" / "manifest.json").read_text())
    assert result["samples"] == len(manifest["samples"]) > 4
    assert set(result["splits"]) == {"train", "val", "test"}
    train = {s["parent_id"] for s in manifest["samples"] if s["split"] == "train"}
    other = {s["parent_id"] for s in manifest["samples"] if s["split"] != "train"}
    assert not train & other
    for record in manifest["samples"]:
        local = Netlist.load(tmp_path / "ds" / record["path"])
        assert len(local.nodes) <= 128
        movable = [n for n in local.nodes if not n.fixed]
        for node in movable:
            assert -1e-9 <= node.x <= local.width + 1e-9
            assert -1e-9 <= node.y <= local.height + 1e-9
        assert len({(p.node, p.dx, p.dy) for net in local.nets for p in net.pins}) >= 1


def test_spatial_dataset_refuses_to_overwrite(tmp_path):
    graph = grid_design(cells=40)
    build_spatial_reference_dataset(graph, tmp_path / "ds", capacity=24, min_cells=6)
    with pytest.raises(FileExistsError):
        build_spatial_reference_dataset(graph, tmp_path / "ds", capacity=24, min_cells=6)
