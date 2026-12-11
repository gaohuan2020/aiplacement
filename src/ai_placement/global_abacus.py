"""EXPERIMENTAL: global capacity-aware row assignment followed by Abacus packing.

Status: experimental.  This is an isolated candidate legalizer used to
investigate capacity-aware legalization on RocketTile; it is not validated as
the production legalizer and makes no global-optimality or HPWL-optimality
claim.  It does not replace the existing greedy/default or strict legalizers;
callers opt in through :func:`legalize_global_abacus`.

The algorithm has two stages:

1. Whole-cell row assignment.  Cells are indivisible.  Candidate bins are
   ``(row, x-band)``; a bin's capacity is the number of fully free sites in
   that row/band, after subtracting every fixed object and blockage.  The
   assignment is a bounded greedy heuristic: difficult cells (scarce target
   band, large width, overloaded home row) are assigned first.  The primary
   objective is physical displacement from the raw placement; connectivity is
   a deterministic tie-breaker within one site pitch.

2. Abacus packing inside the free-site segments of each assigned row.  Cells
   are assigned to obstacle-created segments, then packed with the classic
   Abacus cluster/median algorithm on the integer site lattice.  A cell that
   cannot fit its assigned row is repaired into another row's free segment;
   if no segment can hold it, the candidate fails.

All physical checks are delegated to the existing strict verifier in
``rowlegalize.verify_rows``.  The module never moves fixed objects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .netlist import Netlist, placement_array
from .rowlegalize import verify_rows


@dataclass
class RowSiteLayout:
    """Site-level free capacity of a row grid."""

    pitch: float
    offset: float
    rows: int
    site_pitch: float
    site_origin: float
    core: tuple[float, float, float, float]
    valid_rows: np.ndarray
    k_min: int
    k_max: int
    nsites: int
    free: np.ndarray
    runs: list[list[tuple[int, int]]]
    row_free: np.ndarray
    row_max_run: np.ndarray
    band_edges: np.ndarray
    band_free: np.ndarray
    band_width_dbu: float


def _subtract_box(
    free: np.ndarray,
    *,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    core: tuple[float, float, float, float],
    pitch: float,
    offset: float,
    site_pitch: float,
    site_origin: float,
    k_min: int,
    k_max: int,
    tolerance: float,
) -> None:
    """Mark every site whose site interval overlaps a physical box."""
    cx0, cy0, cx1, cy1 = core
    if x1 <= cx0 or x0 >= cx1 or y1 <= cy0 or y0 >= cy1:
        return
    first = max(k_min, math.floor((max(x0, cx0) - site_origin) / site_pitch + tolerance))
    last = min(
        k_max,
        math.ceil((min(x1, cx1) - site_origin) / site_pitch - tolerance) - 1,
    )
    if last < first:
        return
    rel0 = first - k_min
    rel1 = last - k_min + 1
    row0 = max(0, math.floor((max(y0, cy0) - offset) / pitch))
    row1 = min(len(free) - 1, math.floor((min(y1, cy1) - offset) / pitch))
    for row in range(row0, row1 + 1):
        top = offset + row * pitch
        if min(y1, top + pitch) <= max(y0, top) + tolerance:
            continue
        free[row, rel0:rel1] = False


def _runs_from_mask(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate(([False], mask.astype(bool), [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]


def build_row_site_layout(
    graph: Netlist, grid: dict, bands: int = 4, tolerance: float = 1e-6
) -> RowSiteLayout:
    """Build the integer site mask, free-segment runs, and X-band capacities."""
    for key in ("pitch", "offset", "rows", "core", "site_pitch", "site_origin"):
        if key not in grid:
            raise ValueError(f"grid is missing {key!r}")
    if bands < 1:
        raise ValueError("bands must be positive")
    pitch = float(grid["pitch"])
    offset = float(grid["offset"])
    rows = int(grid["rows"])
    site_pitch = float(grid["site_pitch"])
    site_origin = float(grid["site_origin"])
    core = tuple(float(v) for v in grid["core"])
    if pitch <= 0 or site_pitch <= 0 or rows <= 0:
        raise ValueError("row/site pitch and row count must be positive")
    cx0, cy0, cx1, cy1 = core
    if not (cx0 < cx1 and cy0 < cy1):
        raise ValueError("core rectangle must be non-empty")

    valid_rows = np.array(
        [
            offset + row * pitch >= cy0 - tolerance
            and offset + (row + 1) * pitch <= cy1 + tolerance
            for row in range(rows)
        ],
        dtype=bool,
    )
    if not valid_rows.any():
        raise ValueError("no row band lies inside the core")

    k_min = math.ceil((cx0 - site_origin) / site_pitch - tolerance)
    k_max = math.floor((cx1 - site_origin) / site_pitch + tolerance) - 1
    nsites = k_max - k_min + 1
    if nsites <= 0:
        raise ValueError("no complete site lies inside the core")

    free = np.zeros((rows, nsites), dtype=bool)
    free[valid_rows] = True
    for box in graph.blockages:
        _subtract_box(
            free,
            x0=float(box[0]),
            y0=float(box[1]),
            x1=float(box[2]),
            y1=float(box[3]),
            core=core,
            pitch=pitch,
            offset=offset,
            site_pitch=site_pitch,
            site_origin=site_origin,
            k_min=k_min,
            k_max=k_max,
            tolerance=tolerance,
        )
    for node in graph.nodes:
        if node.fixed and node.width > 0 and node.height > 0:
            _subtract_box(
                free,
                x0=node.x - node.width / 2,
                y0=node.y - node.height / 2,
                x1=node.x + node.width / 2,
                y1=node.y + node.height / 2,
                core=core,
                pitch=pitch,
                offset=offset,
                site_pitch=site_pitch,
                site_origin=site_origin,
                k_min=k_min,
                k_max=k_max,
                tolerance=tolerance,
            )

    runs = [_runs_from_mask(free[row]) if valid_rows[row] else [] for row in range(rows)]
    row_free = free.sum(axis=1).astype(np.int64)
    row_max_run = np.array(
        [max((end - start for start, end in row), default=0) for row in runs],
        dtype=np.int64,
    )

    raw_edges = np.linspace(0, nsites, bands + 1)
    edges = np.rint(raw_edges).astype(np.int64)
    edges[0] = 0
    edges[-1] = nsites
    band_free = np.zeros((rows, bands), dtype=np.int64)
    for band in range(bands):
        band_free[:, band] = free[:, edges[band] : edges[band + 1]].sum(axis=1)
    return RowSiteLayout(
        pitch=pitch,
        offset=offset,
        rows=rows,
        site_pitch=site_pitch,
        site_origin=site_origin,
        core=core,
        valid_rows=valid_rows,
        k_min=k_min,
        k_max=k_max,
        nsites=nsites,
        free=free,
        runs=runs,
        row_free=row_free,
        row_max_run=row_max_run,
        band_edges=edges,
        band_free=band_free,
        band_width_dbu=float(nsites) / bands * site_pitch,
    )


def connectivity_targets(graph: Netlist, xy: np.ndarray) -> np.ndarray:
    """Net-aware target position for every node (median of each net's other pins)."""
    n = len(graph.nodes)
    total_x = np.zeros(n)
    total_y = np.zeros(n)
    total_w = np.zeros(n)
    for net in graph.nets:
        if len(net.pins) < 2:
            continue
        px = np.array([xy[pin.node, 0] + pin.dx for pin in net.pins])
        py = np.array([xy[pin.node, 1] + pin.dy for pin in net.pins])
        weight = float(net.weight)
        for index, pin in enumerate(net.pins):
            total_x[pin.node] += weight * float(np.median(np.delete(px, index)))
            total_y[pin.node] += weight * float(np.median(np.delete(py, index)))
            total_w[pin.node] += weight
    target = xy.copy()
    seen = total_w > 0
    target[seen, 0] = total_x[seen] / total_w[seen]
    target[seen, 1] = total_y[seen] / total_w[seen]
    return target


def _nearest_valid_rows(values: np.ndarray, valid_rows: np.ndarray) -> np.ndarray:
    valid = np.flatnonzero(valid_rows)
    if len(valid) == 0:
        raise ValueError("no valid rows")
    pos = np.searchsorted(valid, values)
    left = valid[np.clip(pos - 1, 0, len(valid) - 1)]
    right = valid[np.clip(pos, 0, len(valid) - 1)]
    choose_left = np.abs(values - left) <= np.abs(right - values)
    return np.where(choose_left, left, right).astype(np.int64)


def assign_rows_global(
    graph: Netlist,
    xy: np.ndarray,
    layout: RowSiteLayout,
    bands: int | None = None,
    tie_tolerance_sites: float = 1.0,
) -> dict:
    """Whole-cell row/X-band assignment with hard row and band capacities.

    Returns arrays aligned with ``np.flatnonzero(~graph.fixed)``.  Unassigned
    cells have row/band ``-1``.  The assignment is a deterministic bounded
    greedy: candidate bins are scored by physical displacement, and
    connectivity breaks ties within ``tie_tolerance_sites`` sites.
    """
    layout_bands = len(layout.band_edges) - 1
    if bands is None:
        bands = layout_bands
    elif int(bands) != layout_bands:
        raise ValueError("bands must match the layout's band count")
    bands = int(bands)
    if tie_tolerance_sites < 0:
        raise ValueError("tie_tolerance_sites must be non-negative")
    movable = np.flatnonzero(~graph.fixed)
    n = len(movable)
    if n == 0:
        return {
            "row": np.zeros(0, dtype=np.int64),
            "band": np.zeros(0, dtype=np.int64),
            "target_center_x": np.zeros(0),
            "home_row": np.zeros(0, dtype=np.int64),
            "net_row": np.zeros(0, dtype=np.int64),
            "unplaced": [],
            "row_used": np.zeros(layout.rows, dtype=np.int64),
            "band_used": np.zeros_like(layout.band_free),
            "row_capacity": layout.row_free.copy(),
            "band_capacity": layout.band_free.copy(),
        }
    sizes = graph.sizes
    mw = sizes[movable, 0]
    mh = sizes[movable, 1]
    if not np.allclose(mh, layout.pitch, rtol=0, atol=1e-6):
        raise ValueError("all movable cells must have the row pitch as height")
    widths = mw / layout.site_pitch
    if not np.allclose(widths, np.rint(widths), rtol=0, atol=1e-6):
        raise ValueError("all movable widths must be integer multiples of the site pitch")
    width_sites = np.rint(widths).astype(np.int64)
    if np.any(width_sites <= 0):
        raise ValueError("movable cell width must be positive")
    band_widths = np.diff(layout.band_edges)
    if int(width_sites.max()) > int(band_widths.max()):
        raise ValueError(
            "bands are too narrow for the widest cell; reduce the number of bands"
        )

    cx0, cy0, cx1, cy1 = layout.core
    rows = layout.rows
    target_center = np.clip(xy[movable, 0], cx0 + mw / 2, cx1 - mw / 2)
    # A cell wider than the core has no physical placement; keep a finite target
    # so it is reported as unplaced rather than crashing the clamp.
    too_wide = (cx0 + mw / 2) > (cx1 - mw / 2)
    target_center[too_wide] = (cx0 + cx1) / 2

    home_raw = np.rint((xy[movable, 1] - mh / 2 - layout.offset) / layout.pitch).astype(np.int64)
    home_row = _nearest_valid_rows(home_raw, layout.valid_rows)
    target_site = (target_center - mw / 2 - layout.site_origin) / layout.site_pitch - layout.k_min
    target_band = np.searchsorted(layout.band_edges[1:-1], target_site, side="right")
    target_band = np.clip(target_band, 0, bands - 1).astype(np.int64)

    net_xy = connectivity_targets(graph, xy)
    net_raw = np.rint((net_xy[movable, 1] - mh / 2 - layout.offset) / layout.pitch).astype(
        np.int64
    )
    net_row = _nearest_valid_rows(net_raw, layout.valid_rows)

    row_rem = layout.row_free.astype(np.int64).copy()
    band_rem = layout.band_free.astype(np.int64).copy()
    row = np.full(n, -1, dtype=np.int64)
    band = np.full(n, -1, dtype=np.int64)
    unplaced: list[int] = []

    band_demand = np.bincount(target_band, weights=width_sites, minlength=bands)
    band_total = layout.band_free.sum(axis=0)
    pressure = band_demand / np.maximum(band_total, 1)
    home_demand = np.bincount(home_row, weights=width_sites, minlength=rows)
    home_deficit = home_demand - layout.row_free
    order = sorted(
        range(n),
        key=lambda index: (
            -float(pressure[target_band[index]]),
            -int(width_sites[index]),
            -int(max(0, home_deficit[home_row[index]])),
            int(index),
        ),
    )

    row_ids = np.arange(rows, dtype=np.int64)
    band_ids = np.arange(bands, dtype=np.int64)
    band_width_dbu = layout.band_width_dbu
    tie_tolerance = float(tie_tolerance_sites) * layout.site_pitch
    row_span = layout.row_max_run[:, None]
    for index in order:
        width = int(width_sites[index])
        hrow = int(home_row[index])
        tband = int(target_band[index])
        row_cost = np.abs(row_ids - hrow) * layout.pitch
        band_cost = np.abs(band_ids - tband) * band_width_dbu
        cost = row_cost[:, None] + band_cost[None, :]
        valid = (
            layout.valid_rows[:, None]
            & (row_rem[:, None] >= width)
            & (band_rem >= width)
            & (row_span >= width)
        )
        if not bool(valid.any()):
            unplaced.append(index)
            continue
        flat = np.where(valid, cost, np.inf)
        minimum = float(flat.min())
        tied = flat <= minimum + tie_tolerance
        net_distance = np.abs(row_ids[:, None] - int(net_row[index]))
        score = np.where(tied, net_distance, np.inf)
        flat_index = int(np.argmin(score))
        chosen_row, chosen_band = divmod(flat_index, bands)
        row[index] = chosen_row
        band[index] = chosen_band
        row_rem[chosen_row] -= width
        band_rem[chosen_row, chosen_band] -= width

    row_used = layout.row_free - row_rem
    band_used = layout.band_free - band_rem

    # Keep the packing target inside the assigned X band when that band can
    # hold the cell width; otherwise leave it at the raw (clamped) x.
    pack_center = target_center.copy()
    for index in np.flatnonzero(row >= 0):
        chosen_band = int(band[index])
        left = layout.site_origin + layout.band_edges[chosen_band] * layout.site_pitch
        right = layout.site_origin + layout.band_edges[chosen_band + 1] * layout.site_pitch
        lo = left + mw[index] / 2
        hi = right - mw[index] / 2
        if lo <= hi:
            pack_center[index] = min(max(pack_center[index], lo), hi)

    return {
        "row": row,
        "band": band,
        "target_center_x": pack_center,
        "home_row": home_row,
        "net_row": net_row,
        "unplaced": unplaced,
        "row_used": row_used,
        "band_used": band_used,
        "row_capacity": layout.row_free.copy(),
        "band_capacity": layout.band_free.copy(),
    }


def _make_cluster(
    items: list[tuple[int, int, float]], segment_start: int, segment_end: int
) -> dict:
    span = sum(item[1] for item in items)
    prefix: list[int] = []
    cursor = 0
    for _, width, _ in items:
        prefix.append(cursor)
        cursor += width
    values = [target - offset for (_, _, target), offset in zip(items, prefix, strict=True)]
    optimal = float(np.median(values))
    if segment_end - segment_start >= span:
        optimal = min(max(optimal, float(segment_start)), float(segment_end - span))
    return {"items": items, "span": span, "prefix": prefix, "optimal": optimal}


def _abacus_segment(
    items: list[tuple[int, int, float]], segment_start: int, segment_end: int
) -> tuple[dict[int, int], bool]:
    """Pack one free segment; returns (start_site_by_cell, used_fallback)."""
    ordered = sorted(items, key=lambda item: (item[2], item[0]))
    if not ordered:
        return {}, False
    clusters: list[dict] = []
    for item in ordered:
        clusters.append(_make_cluster([item], segment_start, segment_end))
        while len(clusters) >= 2:
            previous, current = clusters[-2], clusters[-1]
            if previous["optimal"] + previous["span"] <= current["optimal"] + 1e-9:
                break
            merged_items = previous["items"] + current["items"]
            clusters.pop()
            clusters.pop()
            clusters.append(_make_cluster(merged_items, segment_start, segment_end))

    starts: dict[int, int] = {}
    cursor = segment_start
    for cluster in clusters:
        position = max(int(math.floor(cluster["optimal"] + 0.5)), cursor)
        for item, offset in zip(cluster["items"], cluster["prefix"], strict=True):
            starts[item[0]] = position + offset
        cursor = position + cluster["span"]

    if starts:
        first = min(starts.values())
        last = max(starts[index] + width for index, width, _ in ordered)
        lo = segment_start - first
        hi = segment_end - last
        if lo <= hi:
            delta = min(max(0, lo), hi)
            if delta:
                starts = {index: position + delta for index, position in starts.items()}
            left_cursor = segment_start
            valid = True
            for index, width, _ in sorted(ordered, key=lambda item: starts[item[0]]):
                position = starts[index]
                if position < left_cursor or position + width > segment_end:
                    valid = False
                    break
                left_cursor = position + width
            if valid:
                return starts, False

    # Defensive fallback: a tight legal packing always exists when the segment
    # assignment respected total segment width.
    fallback: dict[int, int] = {}
    cursor = segment_start
    for index, width, _ in ordered:
        fallback[index] = cursor
        cursor += width
    if cursor > segment_end:
        return {}, True
    return fallback, True


def _pack_rows(
    graph: Netlist,
    xy: np.ndarray,
    layout: RowSiteLayout,
    assignment: dict,
    width_sites: np.ndarray,
    target_center: np.ndarray,
) -> tuple[np.ndarray, dict]:
    movable = np.flatnonzero(~graph.fixed)
    sizes = graph.sizes
    rows = layout.rows
    row = assignment["row"].copy()
    band = assignment["band"].copy()
    target_site = (
        (target_center - sizes[movable, 0] / 2 - layout.site_origin) / layout.site_pitch
        - layout.k_min
    )
    target_site = np.clip(target_site, 0, np.maximum(layout.nsites - width_sites, 0))

    row_cells: list[list[int]] = [[] for _ in range(rows)]
    unplaced = list(assignment["unplaced"])
    for index in range(len(movable)):
        if row[index] >= 0:
            row_cells[int(row[index])].append(index)

    segment_remaining = [[end - start for start, end in row_runs] for row_runs in layout.runs]
    segment_cells: list[list[list[int]]] = [[[] for _ in row_runs] for row_runs in layout.runs]
    failed_rows: list[int] = []

    band_width_sites = np.diff(layout.band_edges)
    for row_index in range(rows):
        cells = row_cells[row_index]
        if not cells:
            continue
        runs = layout.runs[row_index]
        if not runs:
            failed_rows.extend(cells)
            continue
        for index in sorted(cells, key=lambda cell: (target_site[cell], cell)):
            width = int(width_sites[index])
            target = float(target_site[index])
            chosen = None
            for segment_index, (start, end) in enumerate(runs):
                if segment_remaining[row_index][segment_index] < width:
                    continue
                position = min(max(target, float(start)), float(end - width))
                distance = abs(position - target)
                chosen_band = int(band[index]) if band[index] >= 0 else 0
                band_start = layout.band_edges[chosen_band]
                band_end = layout.band_edges[chosen_band + 1]
                if end <= band_start or start >= band_end:
                    distance += float(band_width_sites[chosen_band])
                key = (distance, segment_index)
                if chosen is None or key < chosen[0]:
                    chosen = (key, segment_index)
            if chosen is None:
                failed_rows.append(index)
                continue
            segment_index = chosen[1]
            segment_remaining[row_index][segment_index] -= width
            segment_cells[row_index][segment_index].append(index)

    # Repair cells that did not fit their assigned row's segments.  This is a
    # bounded search over all actual free segments, not an assumption that row
    # totals imply feasibility.
    repair_moves = 0
    still_unplaced: list[int] = []
    home_row = assignment["home_row"]
    net_row = assignment["net_row"]
    for index in failed_rows:
        width = int(width_sites[index])
        target = float(target_site[index])
        best = None
        for candidate_row in range(rows):
            if not layout.valid_rows[candidate_row]:
                continue
            for segment_index, (start, end) in enumerate(layout.runs[candidate_row]):
                if segment_remaining[candidate_row][segment_index] < width:
                    continue
                position = min(max(target, float(start)), float(end - width))
                distance = abs(position - target)
                cost = (
                    abs(candidate_row - int(home_row[index])) * layout.pitch
                    + distance * layout.site_pitch
                )
                key = (
                    cost,
                    abs(candidate_row - int(net_row[index])),
                    candidate_row,
                    segment_index,
                )
                if best is None or key < best[0]:
                    best = (key, candidate_row, segment_index)
        if best is None:
            still_unplaced.append(index)
            row[index] = -1
            continue
        _, candidate_row, segment_index = best
        row[index] = candidate_row
        repair_moves += 1
        segment_remaining[candidate_row][segment_index] -= width
        segment_cells[candidate_row][segment_index].append(index)

    unplaced = sorted(set(unplaced) | set(still_unplaced))
    abacus_segments = 0
    abacus_fallbacks = 0
    packed = np.zeros(len(movable), dtype=bool)
    for row_index in range(rows):
        for segment_index, cells in enumerate(segment_cells[row_index]):
            if not cells:
                continue
            start, end = layout.runs[row_index][segment_index]
            items = [
                (index, int(width_sites[index]), float(target_site[index])) for index in cells
            ]
            starts, fallback = _abacus_segment(items, start, end)
            if fallback:
                abacus_fallbacks += 1
            if not starts:
                still_unplaced.extend(cells)
                continue
            abacus_segments += 1
            for index, position in starts.items():
                left = layout.site_origin + (layout.k_min + position) * layout.site_pitch
                xy[movable[index], 0] = left + sizes[movable[index], 0] / 2
                xy[movable[index], 1] = (
                    layout.offset
                    + row_index * layout.pitch
                    + sizes[movable[index], 1] / 2
                )
                packed[index] = True

    unplaced = sorted(set(unplaced) | set(still_unplaced))
    final_row = row.copy()
    final_demand = np.bincount(
        final_row[final_row >= 0], weights=width_sites[final_row >= 0], minlength=rows
    )
    rows_over = int((final_demand > layout.row_free).sum())

    # Displacement is measured against the input placement captured by caller.
    return xy, {
        "unplaced": unplaced,
        "repair_moves": repair_moves,
        "abacus_segments": abacus_segments,
        "abacus_fallbacks": abacus_fallbacks,
        "packed": packed,
        "row": final_row,
        "final_row_demand": final_demand.astype(np.int64),
        "rows_over_capacity": rows_over,
    }


def legalize_global_abacus(
    graph: Netlist,
    xy: np.ndarray,
    grid: dict | None = None,
    *,
    bands: int = 4,
    tie_tolerance_sites: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Run global row assignment + Abacus packing + strict verification.

    ``grid`` must provide the strict layout keys (``pitch``, ``offset``,
    ``rows``, ``core``, ``site_pitch``, ``site_origin``).  The fixed nodes are
    copied from the graph and never moved.
    """
    if grid is None:
        from .rowlegalize import strict_layout_grid

        grid = strict_layout_grid(graph)
    original = placement_array(graph, xy).copy()
    placed = original.copy()
    placed[graph.fixed] = graph.positions[graph.fixed]
    layout = build_row_site_layout(graph, grid, bands=bands)
    assignment = assign_rows_global(
        graph,
        placed,
        layout,
        bands=bands,
        tie_tolerance_sites=tie_tolerance_sites,
    )
    movable = np.flatnonzero(~graph.fixed)
    sizes = graph.sizes
    width_sites = np.rint(sizes[movable, 0] / layout.site_pitch).astype(np.int64)
    packed_xy, packing = _pack_rows(
        graph,
        placed,
        layout,
        assignment,
        width_sites,
        assignment["target_center_x"],
    )
    packed_xy[graph.fixed] = graph.positions[graph.fixed]

    verification = verify_rows(graph, packed_xy, grid, strict=True)
    placed_mask = packing["packed"]
    if placed_mask.any():
        dx = packed_xy[movable[placed_mask], 0] - original[movable[placed_mask], 0]
        dy = packed_xy[movable[placed_mask], 1] - original[movable[placed_mask], 1]
        manhattan = np.abs(dx) + np.abs(dy)
        euclidean = np.hypot(dx, dy)
        row_move = np.abs(packing["row"][placed_mask] - assignment["home_row"][placed_mask])
        displacement = {
            "placed_cells": int(placed_mask.sum()),
            "moved_cells": int((manhattan > 1e-9).sum()),
            "mean_manhattan_displacement": float(manhattan.mean()),
            "median_manhattan_displacement": float(np.median(manhattan)),
            "p95_manhattan_displacement": float(np.percentile(manhattan, 95)),
            "median_euclidean_displacement": float(np.median(euclidean)),
            "p95_euclidean_displacement": float(np.percentile(euclidean, 95)),
            "mean_abs_dx": float(np.abs(dx).mean()),
            "mean_abs_dy": float(np.abs(dy).mean()),
            "mean_row_move": float(row_move.mean()),
            "max_row_move": int(row_move.max()),
        }
    else:
        displacement = {
            "placed_cells": 0,
            "moved_cells": 0,
            "mean_manhattan_displacement": 0.0,
            "median_manhattan_displacement": 0.0,
            "p95_manhattan_displacement": 0.0,
            "median_euclidean_displacement": 0.0,
            "p95_euclidean_displacement": 0.0,
            "mean_abs_dx": 0.0,
            "mean_abs_dy": 0.0,
            "mean_row_move": 0.0,
            "max_row_move": 0,
        }

    band_capacity = assignment["band_capacity"]
    band_used = assignment["band_used"]
    row_capacity = assignment["row_capacity"]
    row_used = assignment["row_used"]
    assignment_report = {
        "cells": int(len(movable)),
        "unplaced": [int(index) for index in assignment["unplaced"]],
        "row_capacity_violations": int((row_used > row_capacity).sum()),
        "band_capacity_violations": int((band_used > band_capacity).sum()),
        "max_row_utilization": float(
            np.max(row_used / np.maximum(row_capacity, 1))
        )
        if np.any(row_capacity)
        else 0.0,
        "max_band_utilization": float(
            np.max(band_used / np.maximum(band_capacity, 1))
        )
        if np.any(band_capacity)
        else 0.0,
        "row_used_sites": [int(value) for value in row_used.tolist()],
        "row_capacity_sites": [int(value) for value in row_capacity.tolist()],
        "band_used_sites": [[int(value) for value in row] for row in band_used.tolist()],
        "band_capacity_sites": [
            [int(value) for value in row] for row in band_capacity.tolist()
        ],
        "assigned_rows": [int(value) for value in assignment["row"].tolist()],
        "assigned_bands": [int(value) for value in assignment["band"].tolist()],
        "home_rows": [int(value) for value in assignment["home_row"].tolist()],
        "net_rows": [int(value) for value in assignment["net_row"].tolist()],
    }
    packing_report = {
        "unplaced": [int(index) for index in packing["unplaced"]],
        "repair_moves": int(packing["repair_moves"]),
        "abacus_segments": int(packing["abacus_segments"]),
        "abacus_fallbacks": int(packing["abacus_fallbacks"]),
        "rows_over_capacity": int(packing["rows_over_capacity"]),
        "final_rows": [int(value) for value in packing["row"].tolist()],
        "final_row_demand_sites": [
            int(value) for value in packing["final_row_demand"].tolist()
        ],
        "packing_success": not packing["unplaced"] and not packing["rows_over_capacity"],
        **displacement,
    }
    legal = bool(
        packing_report["packing_success"]
        and assignment_report["row_capacity_violations"] == 0
        and assignment_report["band_capacity_violations"] == 0
        and verification["legal"]
        and verification["site_checked"]
        and verification["core_checked"]
        and verification["site_misaligned"] == 0
        and verification["core_violations"] == 0
    )
    report = {
        "mode": "global-abacus",
        "status": "experimental",
        "optimality_claim": "none; bounded greedy assignment plus Abacus packing",
        "accounting_note": (
            "assigned_rows/assigned_bands/row_used_sites/band_used_sites are Stage A; "
            "packing.final_rows and packing.final_row_demand_sites are post-packing"
        ),
        "grid": {
            "pitch": layout.pitch,
            "offset": layout.offset,
            "rows": layout.rows,
            "site_pitch": layout.site_pitch,
            "site_origin": layout.site_origin,
            "core": [float(value) for value in layout.core],
            "bands": int(len(layout.band_edges) - 1),
            "nsites": int(layout.nsites),
            "k_min": int(layout.k_min),
            "k_max": int(layout.k_max),
        },
        "assignment": assignment_report,
        "packing": packing_report,
        "verification": verification,
        "legal": legal,
    }
    return packed_xy, report
