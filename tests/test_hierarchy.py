import copy

import numpy as np
import pytest

from ai_placement.clustering import coarse_graph, partition
from ai_placement.hierarchy import HierarchicalPlacer
from ai_placement.legalize import legalize
from ai_placement.metrics import evaluate
from ai_placement.netlist import Net, Netlist, Node, Pin
from ai_placement.synthetic import generate


@pytest.mark.parametrize("budget", [32, 64, 128])
@pytest.mark.parametrize("method", ["random", "connectivity"])
def test_budget_coverage_and_final_legality(budget, method):
    g = generate(140, 22, density=0.3)
    seen = []

    def sample(coarse, seed):
        seen.append(len(coarse.nodes))
        return np.random.default_rng(seed).uniform(0, 1, (len(coarse.nodes), 2)) * [
            coarse.width,
            coarse.height,
        ]

    xy, report = HierarchicalPlacer(budget, method, "diffusion", 8, 0, sample).place(g)
    assert max(seen) <= budget
    assert report["max_input_nodes"] == max(seen)
    assert sorted(i for group in report["trace"][0]["members"] for i in group) == list(range(140))
    assert evaluate(g, xy)["legal"]


def test_no_movable_reference_leakage():
    a = generate(140, 8, density=0.25)
    b = copy.deepcopy(a)
    for n in b.nodes:
        n.x, n.y = 100, 200
    xa, ra = HierarchicalPlacer(32, initializer="random").place(a)
    xb, rb = HierarchicalPlacer(32, initializer="random").place(b)
    np.testing.assert_allclose(xa, xb)
    assert ra["max_input_nodes"] == rb["max_input_nodes"]


def test_fixed_ports_context_and_external_predictions():
    g = Netlist(
        "ctx",
        10,
        10,
        [Node("m", 1, 1, 3, 3), Node("other", 1, 1, 8, 8), Node("p", 0, 0, 0, 2, "port", True)],
        [Net([Pin(0), Pin(1), Pin(2)])],
    )
    c = coarse_graph(g, [[0]], (0, 0, 5, 5), 8, {1: [8, 8]})
    assert len(c.nodes) == 3
    assert len(c.nets) == 1
    assert sum(c.fixed) == 2
    xy, _ = HierarchicalPlacer(32).place(g)
    np.testing.assert_array_equal(xy[2], g.positions[2])


def test_hard_macros_remain_singleton_when_budget_permits():
    g = generate(80, 18, density=0.2)
    for n in g.nodes[2:]:
        n.kind = "stdcell"
    _, r = HierarchicalPlacer(32, initializer="random").place(g)
    assert [0] in r["trace"][0]["members"]
    assert [1] in r["trace"][0]["members"]


def test_impossible_packing_reports_failure():
    g = Netlist("impossible", 1, 1, [Node("a", 1, 1), Node("b", 1, 1)], [])
    xy, report = legalize(g, np.array([[0.5, 0.5], [0.5, 0.5]]))
    assert not report["packing_success"]
    assert not evaluate(g, xy)["legal"]


def test_synthetic_reproducible_legal_and_partition_complete():
    a, b = generate(64, 8), generate(64, 8)
    assert a == b
    assert evaluate(a, a.positions)["legal"]
    groups = partition(a, list(range(64)), 8)
    assert len(groups) == 8
    assert sorted(i for g in groups for i in g) == list(range(64))
