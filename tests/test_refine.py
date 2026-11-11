import numpy as np

from ai_placement.metrics import evaluate, hpwl
from ai_placement.netlist import Net, Netlist, Node, Pin
from ai_placement.refine import refine


def test_refinement_reduces_original_hypernet_hpwl_and_preserves_fixed():
    g = Netlist(
        "refine",
        10,
        10,
        [Node("a", 1, 1, 1, 1), Node("b", 1, 1, 9, 9), Node("p", 0, 0, 0, 0, "port", True)],
        [Net([Pin(0), Pin(1), Pin(2)])],
    )
    xy, r = refine(g, g.positions, passes=3)
    assert hpwl(g, xy) < hpwl(g, g.positions)
    assert evaluate(g, xy)["legal"]
    np.testing.assert_array_equal(xy[2], g.positions[2])
    assert r["refinement_accepted_moves"] > 0
