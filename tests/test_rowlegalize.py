import numpy as np
import pytest
from _fixtures import grid_design, strict_design

from ai_placement.netlist import Netlist, Node
from ai_placement.rowlegalize import (
    core_from_metadata,
    infer_row_grid,
    legalize_rows,
    strict_layout_grid,
    verify_rows,
)


def test_row_grid_is_inferred_from_physical_regularity():
    graph = grid_design(cells=18)
    grid = infer_row_grid(graph)
    assert grid["pitch"] == 1800.0
    assert grid["offset"] == 0.0
    assert grid["rows"] == 5
    assert grid["phase_support"] == 1.0


def test_legalization_is_exact_deterministic_and_preserves_fixed():
    graph = grid_design(cells=60)
    rng = np.random.default_rng(3)
    noisy = graph.positions + rng.normal(0, 300, graph.positions.shape)
    noisy[graph.fixed] = graph.positions[graph.fixed]
    grid = infer_row_grid(graph)
    placed, report = legalize_rows(graph, noisy, grid)
    verification = verify_rows(graph, placed, grid)
    assert report["packing_success"], report["packing_failed_nodes"]
    assert verification["legal"], verification
    assert verification["row_overlaps"] == 0
    assert np.allclose(placed[graph.fixed], graph.positions[graph.fixed], atol=0, rtol=0)
    again, _ = legalize_rows(graph, noisy, grid)
    assert np.array_equal(placed, again)


def test_placement_avoids_fixed_macro_and_stays_on_rows():
    graph = grid_design(cells=60)
    grid = infer_row_grid(graph)
    placed, _ = legalize_rows(graph, graph.positions, grid)
    verification = verify_rows(graph, placed, grid)
    assert verification["fixed_overlaps"] == 0
    macro = graph.nodes[-3]
    assert macro.name == "macro0"
    movable = placed[~graph.fixed]
    inside = (
        (np.abs(movable[:, 0] - macro.x) < macro.width / 2)
        & (np.abs(movable[:, 1] - macro.y) < macro.height / 2)
    )
    assert not inside.any()


def test_shortfall_is_reported_not_silently_dropped():
    from ai_placement.netlist import Net, Netlist, Node, Pin

    nodes = [Node(f"c{i}", 560, 1800, 300 + (i % 2) * 560, 900, "stdcell") for i in range(6)]
    nets = [Net([Pin(0), Pin(i)], 1.0, f"n{i}") for i in range(1, 6)]
    graph = Netlist("dense", 1200.0, 1800.0, nodes, nets).validate()
    grid = infer_row_grid(graph)
    assert grid["rows"] == 1
    _, report = legalize_rows(graph, graph.positions, grid)
    assert not report["packing_success"]
    assert len(report["packing_failed_nodes"]) >= 4


def test_nonuniform_heights_are_rejected():
    graph = grid_design(cells=8)
    graph.nodes[0].height = 3600.0
    with pytest.raises(ValueError, match="not uniform"):
        infer_row_grid(graph)


def test_core_from_metadata_translates_canvas_origin():
    graph = strict_design(cells=12)
    graph.metadata["canvas_origin_dbu"] = [100.0, 50.0]
    graph.metadata["core_dbu"] = {
        "lx": 380.0,
        "ly": 50.0,
        "ux": 11780.0,
        "uy": graph.height + 50.0,
    }
    assert core_from_metadata(graph) == (280.0, 0.0, 11680.0, graph.height)


def test_strict_grid_infers_site_and_core():
    graph = strict_design()
    grid = strict_layout_grid(graph)
    assert grid["site_pitch"] == 280.0
    assert grid["site_origin"] == 0.0
    assert grid["site_support"] == 1.0
    assert grid["core"] == (280.0, 0.0, 11680.0, graph.height)
    assert grid["core_rows"] == grid["rows"] == 4


def test_strict_legalization_enforces_site_core_and_rows():
    graph = strict_design()
    grid = strict_layout_grid(graph)
    rng = np.random.default_rng(7)
    noisy = graph.positions + rng.normal(0, 250, graph.positions.shape)
    noisy[graph.fixed] = graph.positions[graph.fixed]
    placed, report = legalize_rows(graph, noisy, grid, mode="strict")
    verification = verify_rows(graph, placed, grid, strict=True)
    assert report["packing_success"], report["packing_failed_nodes"]
    assert verification["legal"], verification
    assert verification["site_checked"] is True
    assert verification["core_checked"] is True
    assert verification["site_misaligned"] == 0
    assert verification["core_violations"] == 0
    assert verification["row_overlaps"] == 0
    assert verification["fixed_overlaps"] == 0
    assert verification["packing_failures"] == 0
    assert verification["movable_checked"] == int((~graph.fixed).sum())


def test_strict_legalizer_leaves_a_legal_placement_untouched():
    graph = strict_design()
    grid = strict_layout_grid(graph)
    placed, report = legalize_rows(graph, graph.positions, grid, mode="strict")
    assert report["moved_nodes"] == 0
    assert report["mean_displacement"] == 0.0
    assert report["protected_legal_nodes"] == int((~graph.fixed).sum())
    assert np.array_equal(placed, graph.positions)
    assert verify_rows(graph, placed, grid, strict=True)["legal"]


def test_strict_legalizer_does_not_move_already_legal_cells_in_a_mixed_input():
    graph = strict_design()
    grid = strict_layout_grid(graph)
    movable = np.flatnonzero(~graph.fixed)
    perturbed = graph.positions.copy()
    perturbed[movable[0], 0] += 140.0  # one illegal cell, all others legal
    placed, report = legalize_rows(graph, perturbed, grid, mode="strict")
    others = np.ones(len(movable), dtype=bool)
    others[0] = False
    assert report["protected_legal_nodes"] == len(movable) - 1
    assert np.array_equal(placed[movable[others]], graph.positions[movable[others]])
    assert verify_rows(graph, placed, grid, strict=True)["legal"]


def test_strict_verifier_detects_site_core_and_finite_defects():
    graph = strict_design()
    grid = strict_layout_grid(graph)
    legal, _ = legalize_rows(graph, graph.positions, grid, mode="strict")
    movable = np.flatnonzero(~graph.fixed)
    bad = legal.copy()
    bad[movable[0], 0] += 140.0  # half a site, still inside the core
    bad[movable[1], 0] = 0.0  # cell box leaves the core
    verification = verify_rows(graph, bad, grid, strict=True)
    assert not verification["legal"]
    assert verification["site_misaligned"] >= 1
    assert verification["core_violations"] >= 1
    assert verification["packing_failures"] >= 2

    nonfinite = legal.copy()
    nonfinite[movable[0], 0] = np.nan
    report = verify_rows(graph, nonfinite, grid, strict=True)
    assert not report["finite"] and not report["legal"]
    assert report["packing_failures"] == len(movable)


def test_default_mode_is_unchanged_and_remains_legal():
    graph = strict_design()
    grid = strict_layout_grid(graph)
    rng = np.random.default_rng(11)
    noisy = graph.positions + rng.normal(0, 250, graph.positions.shape)
    noisy[graph.fixed] = graph.positions[graph.fixed]
    placed, report = legalize_rows(graph, noisy, grid)
    assert report["mode"] == "default"
    verification = verify_rows(graph, placed, grid)
    assert verification["legal"], verification
    assert verification["packing_failures"] == 0


def test_strict_verification_requires_a_site_and_core_grid():
    graph = strict_design()
    with pytest.raises(ValueError, match="strict verification requires"):
        verify_rows(graph, graph.positions, infer_row_grid(graph), strict=True)


@pytest.mark.parametrize("keyword,value", [("net_aware", True), ("net_aware", False), ("row_penalty", 0.25)])
def test_default_mode_rejects_strict_only_options(keyword, value):
    graph = strict_design()
    grid = infer_row_grid(graph)
    with pytest.raises(ValueError, match=f"{keyword} is only supported with mode='strict'"):
        legalize_rows(graph, graph.positions, grid, **{keyword: value})


def _spill_design():
    """One off-site cell whose home row is full except a far slot.

    The fixed macro covers the desired x on the home row, so the cell starts
    illegal while every other movable cell is protected and legal.
    """
    nodes = [Node("m", 300, 1800, 150, 900, "macro", True)]
    nodes += [
        Node(f"f{i}", 100, 1800, 350 + 100 * i, 900, "stdcell") for i in range(16)
    ]
    nodes.append(Node("spill", 100, 1800, 150, 900, "stdcell"))
    return Netlist("spill", 2000, 3600, nodes, []).validate()


def _spill_grid():
    return {
        "pitch": 1800.0,
        "offset": 0.0,
        "rows": 2,
        "core": (0.0, 0.0, 2000.0, 3600.0),
        "site_pitch": 100.0,
        "site_origin": 0.0,
    }


def test_strict_mode_actually_applies_row_penalty_and_net_aware():
    graph = _spill_design()
    grid = _spill_grid()
    xy = graph.positions.copy()
    spill = len(graph.nodes) - 1

    loose, loose_report = legalize_rows(graph, xy, grid, mode="strict", row_penalty=0.0)
    assert loose_report["mode"] == "strict"
    assert loose_report["row_penalty"] == 0.0
    assert loose[spill, 1] == 2700.0  # cheap spill to the adjacent row
    assert loose[spill, 0] == 150.0

    tight, tight_report = legalize_rows(graph, xy, grid, mode="strict", row_penalty=2.0)
    assert tight_report["row_penalty"] == 2.0
    assert tight[spill, 1] == 900.0  # home row despite the distant free slot
    assert tight[spill, 0] == 1950.0
    assert verify_rows(graph, tight, grid, strict=True)["legal"]

    disabled, disabled_report = legalize_rows(graph, xy, grid, mode="strict", net_aware=False)
    assert disabled_report["net_aware"] is False
    assert disabled_report["protected_legal_nodes"] == 0
    assert verify_rows(graph, disabled, grid, strict=True)["legal"]


def test_default_mode_placement_is_unchanged_without_optional_parameters():
    graph = strict_design()
    grid = infer_row_grid(graph)
    rng = np.random.default_rng(5)
    noisy = graph.positions + rng.normal(0, 250, graph.positions.shape)
    noisy[graph.fixed] = graph.positions[graph.fixed]
    implicit, report = legalize_rows(graph, noisy, grid)
    explicit, _ = legalize_rows(graph, noisy, grid, mode="default")
    assert np.array_equal(implicit, explicit)
    assert report["mode"] == "default"
    assert verify_rows(graph, implicit, grid)["legal"]
