from pathlib import Path

import numpy as np
import pytest

from ai_placement.io import orient_offset, read_bookshelf, read_ct, write_plc
from ai_placement.metrics import hpwl


def test_ct_real_fixture_roundtrip(tmp_path):
    root = Path("vendor/circuit_training/circuit_training/environment/test_data/toy_macro_stdcell")
    if not root.exists():
        pytest.skip("fetch upstream fixtures first")
    graph = read_ct(root / "netlist.pb.txt", root / "initial.plc")
    assert len(graph.nodes) == 26
    assert len(graph.nets) == 20
    assert sum(n.kind == "macro" for n in graph.nodes) == 2
    assert hpwl(graph, graph.positions) == 829
    write_plc(graph, graph.positions, tmp_path / "test.plc")
    reread = read_ct(root / "netlist.pb.txt", tmp_path / "test.plc")
    np.testing.assert_allclose(graph.positions, reread.positions)
    assert graph.nets == reread.nets


def test_bookshelf_nonzero_origin_pins_and_orientation(tmp_path):
    (tmp_path / "c.aux").write_text("RowBasedPlacement : c.nodes c.nets c.pl c.scl\n")
    (tmp_path / "c.nodes").write_text(
        "UCLA nodes 1.0\nNumNodes : 2\nNumTerminals : 1\na 2 4\np 0 0 terminal\n"
    )
    (tmp_path / "c.pl").write_text("UCLA pl 1.0\na 10 20 : E\np 15 25 : N /FIXED\n")
    (tmp_path / "c.nets").write_text(
        "UCLA nets 1.0\nNumNets : 1\nNumPins : 2\nNetDegree : 2 n\na O : 1 2\np I : 0 0\n"
    )
    (tmp_path / "c.scl").write_text(
        "UCLA scl 1.0\nNumRows : 1\nCoreRow Horizontal\nCoordinate : 20\nHeight : 10\nSitewidth : 1\nSubrowOrigin : 10 NumSites : 10\nEnd\n"
    )
    g = read_bookshelf(tmp_path / "c.aux")
    assert (g.width, g.height) == (10, 10)
    assert (g.nodes[0].width, g.nodes[0].height) == (4, 2)
    assert (g.nodes[0].x, g.nodes[0].y) == (2, 1)
    assert (g.nets[0].pins[0].dx, g.nets[0].pins[0].dy) == (2, -1)
    assert hpwl(g, g.positions) == 6


@pytest.mark.parametrize(
    "orientation,expected",
    [
        ("N", (1, 2)),
        ("S", (-1, -2)),
        ("FN", (-1, 2)),
        ("FS", (1, -2)),
        ("E", (2, -1)),
        ("W", (-2, 1)),
        ("FE", (-2, -1)),
        ("FW", (2, 1)),
    ],
)
def test_orientation(orientation, expected):
    assert orient_offset(1, 2, orientation) == expected
