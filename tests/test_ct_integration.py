import numpy as np
import pytest

from ai_placement.ct_integration import ROOT, dreamplace_ct, evaluate_ct, group_ct
from ai_placement.io import orient_offset, read_ct
from ai_placement.netlist import Netlist


def runtime_available():
    return (ROOT / "runtimes/ct/.venv/bin/python").exists()


@pytest.mark.skipif(not runtime_available(), reason="uv CT runtime not installed")
def test_native_grouping_preserves_members_area_and_plc_indices(tmp_path):
    root = ROOT / "vendor/circuit_training/circuit_training/environment/test_data/toy_macro_stdcell"
    result = group_ct(
        root / "netlist.pb.txt", root / "initial.plc", tmp_path / "group", soft_clusters=12
    )
    assert result["backend"] == "circuit_training.Grouping"
    assert result["original_stdcells"] == 12
    assert result["soft_macros"] == 2
    assert result["grouped_soft_macro_area"] == pytest.approx(24 / 0.7, rel=1e-6)
    grouped = Netlist.load(result["canonical"])
    reread = read_ct(result["netlist"], result["placement"])
    np.testing.assert_allclose(grouped.positions, reread.positions)
    assert grouped.metadata["ct_node_indices"][0] == 0
    assert not any(n.kind == "stdcell" for n in grouped.nodes)


@pytest.mark.skipif(not runtime_available(), reason="uv CT runtime not installed")
def test_actual_tilos_scores_match_manual_pin_hpwl(tmp_path):
    if not (ROOT / "vendor/macroplacement/CodeElements/Plc_client/plc_client_os.py").exists():
        pytest.skip("pinned TILOS source not installed")
    root = ROOT / "vendor/circuit_training/circuit_training/environment/test_data/toy_macro_stdcell"
    result = evaluate_ct(
        root / "netlist.pb.txt", root / "initial.plc", tmp_path / "eval", backend="tilos"
    )
    assert result["backend"] == "tilos"
    assert result["scores"]["wirelength"] == pytest.approx(829)
    assert result["scores"]["wirelength"] == pytest.approx(result["geometry"]["hpwl"])
    assert result["geometry"]["legal"]


@pytest.mark.skipif(not runtime_available(), reason="uv CT runtime not installed")
def test_orientation_matches_upstream_definitions():
    # Import the standalone dataclasses and conversion function without mixing TF into torch.
    import json
    import subprocess

    code = """
import sys,json
sys.path.insert(0,'vendor/circuit_training')
from circuit_training.grouping import meta_netlist_convertor as c
from circuit_training.grouping import meta_netlist_data_structure as m
values={}
for o in ['N','S','FN','FS','E','W','FE','FW']:
 p=m.NetlistNode(type=m.Type.MACRO_PIN,offset=m.Offset(1,2),coord=m.Coord(0,0))
 n=m.NetlistNode(type=m.Type.MACRO,coord=m.Coord(0,0),orientation=m.Orientation[o])
 c.place_macro_pin(p,n)
 values[o]=[p.coord.x,p.coord.y]
print(json.dumps(values))
"""
    output = subprocess.check_output(
        [str(ROOT / "runtimes/ct/.venv/bin/python"), "-c", code], cwd=ROOT, text=True
    )
    for o, offset in json.loads(output.strip().splitlines()[-1]).items():
        assert orient_offset(1, 2, o) == tuple(offset)


@pytest.mark.skipif(
    not (ROOT / "vendor/dreamplace-install/dreamplace/configure.py").exists(),
    reason="native DREAMPlace build not installed",
)
def test_original_dreamplace_places_cells_and_keeps_hard_macros(tmp_path):
    root = ROOT / "vendor/circuit_training/circuit_training/environment/test_data/toy_macro_stdcell"
    result = dreamplace_ct(
        root / "netlist.pb.txt",
        root / "initial.plc",
        tmp_path / "dp",
        backend="tilos",
        dreamplace_root=ROOT / "vendor/dreamplace-install",
        iterations=20,
        bins=16,
    )
    assert result["hard_macro_locations_preserved"]
    assert result["movable_stdcells"] == 12
    assert result["geometry"]["legal"]
    assert result["geometry"]["hpwl"] == pytest.approx(result["scores"]["wirelength"])
    assert "global_geometry" in result
