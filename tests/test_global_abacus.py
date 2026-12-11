import numpy as np
import pytest

from ai_placement.global_abacus import (
    _abacus_segment,
    build_row_site_layout,
    legalize_global_abacus,
)
from ai_placement.netlist import Net, Netlist, Node, Pin


def _cell(name, left_site, row, width_sites=1, *, fixed=False):
    width = width_sites * 280.0
    return Node(
        name,
        width,
        1800.0,
        left_site * 280.0 + width / 2,
        row * 1800.0 + 900.0,
        "stdcell",
        fixed,
    )


def _macro(name, left_site, row, width_sites, height_rows=1):
    width = width_sites * 280.0
    height = height_rows * 1800.0
    return Node(
        name,
        width,
        height,
        left_site * 280.0 + width / 2,
        row * 1800.0 + height / 2,
        "macro",
        True,
    )


def _design(rows, sites, cells, fixed=(), nets=(), width=None, height=None, blockages=()):
    width = sites * 280.0 if width is None else width
    height = rows * 1800.0 if height is None else height
    nodes = list(cells) + list(fixed)
    return Netlist(
        "global-abacus-test",
        width,
        height,
        nodes,
        list(nets),
        blockages=list(blockages),
    ).validate()


def _grid(rows, sites, core=None, *, offset=0.0, site_origin=0.0):
    core = (0.0, 0.0, sites * 280.0, rows * 1800.0) if core is None else core
    return {
        "pitch": 1800.0,
        "offset": offset,
        "rows": rows,
        "core": core,
        "site_pitch": 280.0,
        "site_origin": site_origin,
    }


def test_balanced_rows_are_legal_and_deterministic():
    graph = _design(4, 10, [_cell(f"c{i}", i % 5, i // 5) for i in range(20)])
    grid = _grid(4, 10)
    placed, report = legalize_global_abacus(graph, graph.positions, grid, bands=4)
    assert report["legal"], report
    assert report["packing"]["unplaced"] == []
    assert report["verification"]["site_misaligned"] == 0
    assert report["verification"]["core_violations"] == 0
    assert report["assignment"]["row_capacity_violations"] == 0
    assert report["assignment"]["band_capacity_violations"] == 0
    again, report_again = legalize_global_abacus(graph, graph.positions, grid, bands=4)
    assert np.array_equal(placed, again)
    assert report["assignment"]["assigned_rows"] == report_again["assignment"]["assigned_rows"]


def test_overloaded_home_rows_spill_to_spare_rows():
    graph = _design(4, 10, [_cell(f"c{i}", i % 10, 0) for i in range(20)])
    grid = _grid(4, 10)
    placed, report = legalize_global_abacus(graph, graph.positions, grid, bands=4)
    assert report["legal"], report
    final = np.asarray(report["packing"]["final_row_demand_sites"])
    assert int(final.max()) <= 10
    assert report["packing"]["mean_row_move"] > 0
    assert report["packing"]["unplaced"] == []


def test_macro_blocked_row_is_avoided():
    graph = _design(
        2,
        20,
        [_cell(f"c{i}", 7 + (i % 3), 0) for i in range(8)],
        fixed=[_macro("m", 5, 0, 10)],
    )
    grid = _grid(2, 20)
    placed, report = legalize_global_abacus(graph, graph.positions, grid, bands=4)
    assert report["legal"], report
    assert report["verification"]["fixed_overlaps"] == 0
    macro = graph.nodes[-1]
    movable = ~graph.fixed
    inside = (
        (np.abs(placed[movable, 0] - macro.x) < macro.width / 2)
        & (np.abs(placed[movable, 1] - macro.y) < macro.height / 2)
    )
    assert not inside.any()


def test_multiple_obstacle_segments_are_used():
    fixed = [_cell(f"f{i}", site, 0, fixed=True) for i, site in enumerate((5, 10, 15))]
    cells = [_cell(f"c{i}", site, 0) for i, site in enumerate((5, 10, 15, 5, 10, 15))]
    graph = _design(1, 20, cells, fixed=fixed)
    grid = _grid(1, 20)
    placed, report = legalize_global_abacus(graph, graph.positions, grid, bands=4)
    assert report["legal"], report
    assert report["packing"]["abacus_segments"] >= 2
    assert report["verification"]["row_overlaps"] == 0
    assert report["verification"]["fixed_overlaps"] == 0


def test_variable_width_cells_are_site_aligned():
    widths = [1, 2, 3]
    cells = [
        _cell(f"c{i}", (i * 4) % 20, i % 3, widths[i % len(widths)]) for i in range(18)
    ]
    graph = _design(3, 20, cells)
    grid = _grid(3, 20)
    placed, report = legalize_global_abacus(graph, graph.positions, grid, bands=4)
    assert report["legal"], report
    assert report["verification"]["site_misaligned"] == 0
    assert report["packing"]["unplaced"] == []


def test_insufficient_global_capacity_is_reported_not_dropped():
    graph = _design(1, 5, [_cell(f"c{i}", i % 5, 0) for i in range(6)])
    grid = _grid(1, 5)
    placed, report = legalize_global_abacus(graph, graph.positions, grid, bands=1)
    assert report["legal"] is False
    assert len(report["packing"]["unplaced"]) == 1
    assert report["packing"]["packing_success"] is False


def test_x_band_capacity_is_a_hard_assignment_constraint():
    cells = [_cell(f"c{i}", (i // 4) % 5, i % 4) for i in range(30)]
    graph = _design(4, 20, cells)
    grid = _grid(4, 20)
    placed, report = legalize_global_abacus(graph, graph.positions, grid, bands=4)
    assert report["legal"], report
    used = np.asarray(report["assignment"]["band_used_sites"])
    capacity = np.asarray(report["assignment"]["band_capacity_sites"])
    assert np.all(used <= capacity)
    assert int(used[:, 0].sum()) == 20
    assert report["assignment"]["band_capacity_violations"] == 0


def test_connectivity_breaks_a_displacement_tie():
    macro = _macro("m", 0, 1, 10)
    port = Node("p", 0.0, 0.0, 5 * 280.0 + 140.0, 2 * 1800.0 + 900.0, "port", True)
    cell = _cell("c", 5, 1)
    net = Net([Pin(0), Pin(2)], 1.0, "n")
    graph = _design(3, 10, [cell], fixed=[macro, port], nets=[net])
    grid = _grid(3, 10)
    placed, report = legalize_global_abacus(graph, graph.positions, grid, bands=4)
    assert report["legal"], report
    assert report["assignment"]["net_rows"][0] == 2
    assert report["assignment"]["assigned_rows"][0] == 2

    # Without the net, the same displacement tie is broken by row order: row 0.
    bare = _design(
        3,
        10,
        [_cell("c", 5, 1)],
        fixed=[_macro("m", 0, 1, 10), Node("p", 0.0, 0.0, 5 * 280.0 + 140.0, 2 * 1800.0 + 900.0, "port", True)],
        nets=[],
    )
    _, bare_report = legalize_global_abacus(bare, bare.positions, grid, bands=4)
    assert bare_report["legal"], bare_report
    assert bare_report["assignment"]["assigned_rows"][0] == 0


def test_fixed_objects_are_preserved_exactly():
    fixed = [
        _macro("m", 0, 0, 4),
        _cell("f0", 10, 0, fixed=True),
        _cell("f1", 10, 1, fixed=True),
    ]
    cells = [_cell(f"c{i}", 5 + (i % 4), i % 2) for i in range(6)]
    graph = _design(2, 20, cells, fixed=fixed)
    grid = _grid(2, 20)
    xy = graph.positions.copy()
    snapshot = xy.copy()
    placed, report = legalize_global_abacus(graph, xy, grid, bands=4)
    assert np.array_equal(xy, snapshot)
    assert np.array_equal(placed[graph.fixed], graph.positions[graph.fixed])
    assert report["verification"]["fixed_max_deviation"] == 0.0
    assert report["verification"]["fixed_overlaps"] == 0


def test_abacus_cluster_shift_beats_sequential_first_fit():
    # Targets 2,3,4 with width 2: sequential first-fit would place at 2,4,6
    # (cost 3).  Cluster median places 1,3,5 (cost 2).
    items = [(0, 2, 2.0), (1, 2, 3.0), (2, 2, 4.0)]
    starts, fallback = _abacus_segment(items, 0, 10)
    assert fallback is False
    assert starts == {0: 1, 1: 3, 2: 5}


def test_total_row_capacity_does_not_imply_segment_feasibility():
    # Free row capacity is 6 sites, demand is 6 sites, but the row has two
    # 3-site segments and every cell needs 2 contiguous sites.
    fixed = [_cell("f", 3, 0, fixed=True)]
    cells = [_cell(f"c{i}", i, 0, 2) for i in range(3)]
    graph = _design(1, 7, cells, fixed=fixed)
    grid = _grid(1, 7)
    placed, report = legalize_global_abacus(graph, graph.positions, grid, bands=1)
    assert report["legal"] is False
    assert report["packing"]["packing_success"] is False
    assert len(report["packing"]["unplaced"]) == 1


def test_core_containment_clamps_outside_targets():
    cells = [_cell(f"c{i}", 15 + i, 0) for i in range(5)]
    graph = _design(1, 20, cells, width=20 * 280.0)
    grid = _grid(1, 20, core=(0.0, 0.0, 10 * 280.0, 1800.0))
    placed, report = legalize_global_abacus(graph, graph.positions, grid, bands=4)
    assert report["legal"], report
    assert report["verification"]["core_violations"] == 0
    movable = ~graph.fixed
    assert (placed[movable, 0] - graph.sizes[movable, 0] / 2 >= -1e-9).all()
    assert (placed[movable, 0] + graph.sizes[movable, 0] / 2 <= 10 * 280.0 + 1e-9).all()


def test_non_site_multiple_width_is_rejected():
    graph = _design(1, 10, [_cell("c", 0, 0, 1.5)])
    grid = _grid(1, 10)
    with pytest.raises(ValueError, match="integer multiples of the site pitch"):
        legalize_global_abacus(graph, graph.positions, grid, bands=2)


def test_report_separates_stage_a_rows_from_final_rows_after_repair():
    # Row 0 has only one 2-site segment; the second width-2 cell must repair
    # into row 1.  Stage A and final accounting must not be conflated.
    fixed = [_cell("f0", 2, 0, fixed=True), _cell("f1", 4, 0, fixed=True)]
    cells = [_cell("c0", 0, 0, 2), _cell("c1", 2, 0, 2)]
    graph = _design(2, 6, cells, fixed=fixed)
    grid = _grid(2, 6)
    placed, report = legalize_global_abacus(graph, graph.positions, grid, bands=1)
    assert report["legal"], report
    assert report["packing"]["repair_moves"] == 1
    assert report["assignment"]["assigned_rows"] == [0, 0]
    assert report["packing"]["final_rows"] == [0, 1]
    assert report["assignment"]["row_used_sites"] == [4, 0]
    assert report["packing"]["final_row_demand_sites"] == [2, 2]


def test_nonzero_row_and_site_phase_with_unaligned_core():
    rows, sites = 2, 10
    offset, site_origin = 840.0, 220.0
    core = (500.0, offset, 3300.0, offset + rows * 1800.0)
    nodes = []
    for i in range(10):
        width_sites = 1 + i % 2
        left_site = 1 + i % 5
        width = width_sites * 280.0
        left = site_origin + left_site * 280.0
        nodes.append(
            Node(
                f"c{i}",
                width,
                1800.0,
                left + width / 2,
                offset + (i % rows) * 1800.0 + 900.0,
                "stdcell",
            )
        )
    graph = Netlist("phase", 3300.0, offset + rows * 1800.0, nodes, []).validate()
    grid = _grid(rows, sites, core=core, offset=offset, site_origin=site_origin)
    placed, report = legalize_global_abacus(graph, graph.positions, grid, bands=4)
    assert report["legal"], report
    assert report["verification"]["site_misaligned"] == 0
    assert report["verification"]["core_violations"] == 0


def test_blockage_creates_a_sub_row_and_is_avoided():
    blockage = (4 * 280.0, 0.0, 8 * 280.0, 1800.0)
    cells = [_cell("c0", 5, 0), _cell("c1", 6, 0), _cell("c2", 5, 0)]
    graph = _design(1, 12, cells, blockages=[blockage])
    grid = _grid(1, 12)
    placed, report = legalize_global_abacus(graph, graph.positions, grid, bands=4)
    assert report["legal"], report
    movable = ~graph.fixed
    left = placed[movable, 0] - graph.sizes[movable, 0] / 2
    right = placed[movable, 0] + graph.sizes[movable, 0] / 2
    overlap = (left < blockage[2]) & (right > blockage[0])
    assert not overlap.any()


def test_zero_capacity_band_is_avoided():
    # A macro fills the first 5-site band; cells targeting that band must use
    # the remaining band in the same row.
    graph = _design(
        1,
        10,
        [_cell(f"c{i}", 2, 0) for i in range(3)],
        fixed=[_macro("m", 0, 0, 5)],
    )
    grid = _grid(1, 10)
    placed, report = legalize_global_abacus(graph, graph.positions, grid, bands=2)
    assert report["legal"], report
    assert report["assignment"]["band_capacity_violations"] == 0
    assert report["assignment"]["assigned_bands"] == [1, 1, 1]


def test_empty_movable_set_is_legal():
    graph = _design(1, 10, [], fixed=[_macro("m", 0, 0, 4)])
    grid = _grid(1, 10)
    placed, report = legalize_global_abacus(graph, graph.positions, grid, bands=4)
    assert report["legal"], report
    assert report["assignment"]["assigned_rows"] == []
    assert report["packing"]["unplaced"] == []
    assert report["verification"]["movable_checked"] == 0


def test_cell_wider_than_core_or_band_is_rejected():
    graph = _design(1, 5, [_cell("c", 0, 0, 6)])
    grid = _grid(1, 5)
    with pytest.raises(ValueError, match="bands are too narrow"):
        legalize_global_abacus(graph, graph.positions, grid, bands=1)

    graph2 = _design(1, 10, [_cell("c", 0, 0, 6)])
    grid2 = _grid(1, 10)
    with pytest.raises(ValueError, match="bands are too narrow"):
        legalize_global_abacus(graph2, graph2.positions, grid2, bands=2)


def test_layout_reports_obstacle_segments_and_capacity():
    fixed = [_cell(f"f{i}", site, 0, fixed=True) for i, site in enumerate((2, 7, 12))]
    graph = _design(1, 16, [], fixed=fixed)
    grid = _grid(1, 16)
    layout = build_row_site_layout(graph, grid, bands=2)
    assert layout.nsites == 16
    assert layout.row_free[0] == 13
    assert layout.runs[0] == [(0, 2), (3, 7), (8, 12), (13, 16)]
    assert layout.row_max_run[0] == 4
    assert layout.band_free[0].sum() == 13
