import numpy as np
import pytest

from ai_placement.metrics import evaluate, hpwl
from ai_placement.netlist import Net, Netlist, Node, Pin


def test_hypernet_pin_offsets_weights_and_legality():
    g = Netlist(
        "manual",
        10,
        10,
        [Node("a", 2, 2, 2, 2), Node("b", 2, 2, 7, 2), Node("c", 2, 2, 7, 8)],
        [Net([Pin(0, 1, 0), Pin(1, -1, 0), Pin(2, 0, -1)], weight=2)],
    ).validate()
    assert hpwl(g, g.positions) == 18  # x range 4, y range 5, weight 2
    assert evaluate(g, g.positions)["legal"]
    xy = g.positions.copy()
    xy[1] = [2, 2]
    metrics = evaluate(g, xy)
    assert metrics["overlap_pairs"] == 1
    assert metrics["overlap_area_pairwise"] == 4
    assert metrics["legality"] == pytest.approx(2 / 3)


def test_out_of_bounds_fixed_and_blockages():
    g = Netlist(
        "fixed",
        10,
        10,
        [Node("a", 2, 2, 1, 1, fixed=True), Node("b", 2, 2, 5, 5)],
        [],
        blockages=[[4, 4, 6, 6]],
    )
    xy = np.array([[0.0, 0.0], [5.0, 5.0]])
    m = evaluate(g, xy)
    assert m["fixed_violations"] == 1
    assert m["out_of_bounds"] == 1
    assert m["blockage_violations"] == 1
    assert not m["legal"]


def test_serialization_fingerprint_and_validation(tmp_path):
    g = Netlist("a", 1, 1, [Node("n", 0.1, 0.2, 0.5, 0.5)], [])
    g.save(tmp_path / "a.json")
    loaded = Netlist.load(tmp_path / "a.json")
    assert loaded == g
    loaded.nodes[0].x = 0.7
    assert loaded.fingerprint() == g.fingerprint()
    with pytest.raises(ValueError):
        evaluate(g, np.array([[float("nan"), 0]]))
    with pytest.raises(ValueError):
        Netlist("bad", 1, 1, [Node("p", 0, 0, kind="port")], []).validate()
