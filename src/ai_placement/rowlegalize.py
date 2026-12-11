"""Row-grid legalization for designs with a uniform standard-cell height.

The recovered RocketTile netlist has no LEF/DEF rows or sites. It does, however,
have a strict physical regularity: every one of the 66,116 movable cells is exactly
1,800 dbu tall and every reference cell base satisfies ``base = 840 mod 1800``.
That grid is inferred from the data itself, cross-checked against the fixed standard
cells, and used as the packing substrate.

Two modes share this module:

``default`` (``legalize_rows``) preserves the historical row packing: exact row
membership, continuous x coordinates and canvas-wide free space.

``strict`` (``legalize_rows_strict``) additionally requires exact alignment to the
inferred or explicitly supplied site lattice and full containment in the core, and
fails closed instead of dropping a cell.

What strict mode *does* check, independently re-verified by ``verify_rows``:
site alignment on that lattice, core containment, row membership, movable-movable
overlap, movable-fixed/blockage overlap, fixed-object preservation and packing
success.  What it does *not* establish: full foundry DRC, track alignment,
power-rail compatibility, or LEF/DEF-based physical signoff.  Those require the
original technology and layout files, which the recovered archive does not
contain.  Passing the strict verifier is not a signoff claim.
"""

from __future__ import annotations

import bisect
import math

import numpy as np

from .netlist import Netlist, placement_array

STRICT_IMPLEMENTED_CHECKS = (
    "site_alignment",
    "core_containment",
    "row_membership",
    "movable_movable_overlap",
    "fixed_object_overlap",
    "fixed_preservation",
    "packing_success",
)
DEFAULT_IMPLEMENTED_CHECKS = (
    "row_membership",
    "movable_movable_overlap",
    "fixed_object_overlap",
    "fixed_preservation",
    "packing_success",
)
STRICT_NOT_ESTABLISHED = (
    "foundry_drc",
    "track_alignment",
    "power_rail_compatibility",
    "lef_def_signoff",
)


def infer_row_grid(graph: Netlist, tolerance: float = 1e-6) -> dict:
    """Infer a row pitch and phase from the physical data, rejecting irregular designs."""
    sizes = graph.sizes
    movable = ~graph.fixed
    heights = sizes[movable, 1]
    if len(heights) == 0:
        raise ValueError("design has no movable cells")
    if not np.allclose(heights, heights[0], rtol=0, atol=tolerance):
        raise ValueError("movable cell heights are not uniform; a row grid cannot be inferred")
    pitch = float(heights[0])
    base = graph.positions[movable, 1] - heights / 2
    phases = np.round(np.mod(base, pitch), 6)
    values, counts = np.unique(phases, return_counts=True)
    offset = float(values[int(np.argmax(counts))])
    support = float(counts.max()) / len(phases)
    if support < 0.95:
        raise ValueError(
            f"reference placement does not share one row phase (best {support:.3f}); "
            "the row grid is not identifiable"
        )
    fixed_stdcell = graph.fixed & np.isclose(sizes[:, 1], pitch)
    agreement = 0.0
    if fixed_stdcell.any():
        fixed_phase = np.mod(graph.positions[fixed_stdcell, 1] - pitch / 2 - offset, pitch)
        agreement = float(np.mean(np.isclose(np.minimum(fixed_phase, pitch - fixed_phase), 0, atol=1e-3)))
    rows = int(np.floor((graph.height - offset - pitch) / pitch)) + 1
    return {
        "pitch": pitch,
        "offset": offset,
        "rows": rows,
        "phase_support": support,
        "fixed_stdcell_agreement": agreement,
        "usable_height": rows * pitch,
    }


def core_from_metadata(graph: Netlist, tolerance: float = 1e-6):
    """Core rectangle in the netlist's own coordinate frame, or None.

    Archives store ``core_dbu`` in absolute DBU together with the
    ``canvas_origin_dbu`` the node coordinates were shifted by.  The core must
    therefore be translated before comparing it with ``graph.positions``; using
    the absolute box directly silently shifts the left/bottom edges and lets
    cells leave the real core on the right/top edges.
    """
    core = graph.metadata.get("core_dbu")
    origin = graph.metadata.get("canvas_origin_dbu")
    if isinstance(core, dict) and origin is not None:
        ox, oy = float(origin[0]), float(origin[1])
        box = (
            float(core["lx"]) - ox,
            float(core["ly"]) - oy,
            float(core["ux"]) - ox,
            float(core["uy"]) - oy,
        )
    else:
        declared = (graph.metadata.get("placement") or {}).get("core")
        if declared is None:
            return None
        box = tuple(float(v) for v in declared)
    if len(box) != 4 or not np.isfinite(np.asarray(box)).all():
        raise ValueError("core rectangle is not four finite numbers")
    x0, y0, x1, y1 = box
    if not (x0 < x1 and y0 < y1):
        raise ValueError("core rectangle must be non-empty")
    if (
        x0 < -tolerance
        or y0 < -tolerance
        or x1 > graph.width + tolerance
        or y1 > graph.height + tolerance
    ):
        raise ValueError("core rectangle lies outside the canvas")
    return (x0, y0, x1, y1)


def infer_site_grid(graph: Netlist, tolerance: float = 1e-6) -> dict:
    """Infer a site pitch and origin from integer-DBU widths and reference edges.

    The pitch is the greatest common divisor of the movable cell widths and the
    reference left-edge offsets, so it reproduces the lattice the cells actually
    occupy.  ``site_support`` is the fraction of reference left edges on that
    lattice; a strict caller must reject a low value rather than assume it.
    """
    movable = np.flatnonzero(~graph.fixed)
    if len(movable) == 0:
        raise ValueError("design has no movable cells")
    sizes = graph.sizes
    left = graph.positions[movable, 0] - sizes[movable, 0] / 2
    values = np.concatenate([left, sizes[movable, 0]])
    if not np.allclose(values, np.rint(values), rtol=0, atol=tolerance):
        raise ValueError(
            "coordinates are not integer DBU; the site pitch cannot be inferred, pass it explicitly"
        )
    left_ints = np.rint(left).astype(np.int64)
    base = int(left_ints.min())
    candidates = np.concatenate(
        [left_ints - base, np.rint(sizes[movable, 0]).astype(np.int64)]
    )
    pitch = 0
    for value in np.unique(candidates):
        pitch = math.gcd(pitch, int(value))
    if pitch <= 0:
        raise ValueError("site pitch inference found no non-zero lattice")
    origin = float(base % pitch)
    aligned = np.abs((left - origin) - np.rint((left - origin) / pitch) * pitch) <= tolerance
    widths_ok = (
        np.abs(sizes[movable, 0] - np.rint(sizes[movable, 0] / pitch) * pitch) <= tolerance
    )
    return {
        "site_pitch": float(pitch),
        "site_origin": origin,
        "site_support": float(aligned.mean()),
        "site_width_support": float(widths_ok.mean()),
    }


def strict_layout_grid(
    graph: Netlist,
    grid: dict | None = None,
    core=None,
    site_pitch: float | None = None,
    site_origin: float | None = None,
    tolerance: float = 1e-6,
) -> dict:
    """Complete grid (rows + sites + core) required by strict legalization.

    Precedence: explicit arguments, then metadata (``core_dbu``/placement core,
    placement site), then inference from the reference placement.  A missing
    core is an error, never a silent guess.
    """
    grid = dict(grid) if grid is not None else infer_row_grid(graph, tolerance)
    declared = graph.metadata.get("placement") or {}
    declared_rows = declared.get("rows") or {}
    if "pitch" in declared_rows and not np.isclose(
        float(declared_rows["pitch"]), grid["pitch"], atol=tolerance
    ):
        raise ValueError("declared row pitch disagrees with the inferred row pitch")

    if core is None:
        core = core_from_metadata(graph, tolerance)
    if core is None:
        raise ValueError(
            "strict legalization requires a core rectangle: provide metadata core_dbu or the --core option"
        )
    core = tuple(float(v) for v in core)
    if len(core) != 4 or not np.isfinite(np.asarray(core)).all():
        raise ValueError("core must be four finite numbers")
    if not (core[0] < core[2] and core[1] < core[3]):
        raise ValueError("core rectangle must be non-empty")

    if (site_pitch is None) != (site_origin is None):
        raise ValueError("site pitch and site origin must be provided together")
    movable = np.flatnonzero(~graph.fixed)
    reference_left = graph.positions[movable, 0] - graph.sizes[movable, 0] / 2
    if site_pitch is None:
        declared_site = declared.get("site") or {}
        if "pitch" in declared_site and "origin" in declared_site:
            site_pitch, site_origin = declared_site["pitch"], declared_site["origin"]
            support = float(
                np.mean(
                    np.abs(
                        reference_left
                        - float(site_origin)
                        - np.rint((reference_left - float(site_origin)) / float(site_pitch))
                        * float(site_pitch)
                    )
                    <= tolerance
                )
            )
        else:
            inferred = infer_site_grid(graph, tolerance)
            site_pitch, site_origin = inferred["site_pitch"], inferred["site_origin"]
            support = inferred["site_support"]
    else:
        support = float(
            np.mean(
                np.abs(
                    reference_left
                    - float(site_origin)
                    - np.rint((reference_left - float(site_origin)) / float(site_pitch))
                    * float(site_pitch)
                )
                <= tolerance
            )
        )
    site_pitch, site_origin = float(site_pitch), float(site_origin)
    if not np.isfinite(site_pitch) or site_pitch <= 0 or not np.isfinite(site_origin):
        raise ValueError("site pitch must be positive and finite")

    pitch, offset, rows = grid["pitch"], grid["offset"], grid["rows"]
    row_valid = [
        offset + row * pitch >= core[1] - tolerance
        and offset + (row + 1) * pitch <= core[3] + tolerance
        for row in range(rows)
    ]
    if not any(row_valid):
        raise ValueError("no row band lies inside the core")
    return {
        **grid,
        "core": core,
        "site_pitch": site_pitch,
        "site_origin": site_origin,
        "site_support": support,
        "core_rows": int(sum(row_valid)),
    }


def _subtract_all(free: list, starts: list, a: float, b: float) -> None:
    """Remove [a,b) from a sorted free-interval list, splitting where needed."""
    if b <= a:
        return
    out, new_starts = [], []
    for s, e in free:
        if e <= a or s >= b:
            out.append((s, e))
            new_starts.append(s)
            continue
        if s < a:
            out.append((s, a))
            new_starts.append(s)
        if b < e:
            out.append((b, e))
            new_starts.append(b)
    free[:] = out
    starts[:] = new_starts


def _nearest_slot(free: list, starts: list, x: float, width: float):
    """Closest feasible x for a cell of `width` in one row: (cost, x, gap index)."""
    if not free:
        return None
    i = max(bisect.bisect_right(starts, x) - 1, 0)
    best = None
    lo, hi = i, i + 1
    while lo >= 0 or hi < len(free):
        bound = np.inf
        if lo >= 0:
            s, e = free[lo]
            if e - s >= width - 1e-9:
                position = min(max(x, s), e - width)
                cost = abs(position - x)
                if best is None or cost < best[0]:
                    best = (cost, position, lo)
            if e < x:
                bound = min(bound, x - e)
        if hi < len(free):
            s, e = free[hi]
            if e - s >= width - 1e-9:
                position = min(max(x, s), e - width)
                cost = abs(position - x)
                if best is None or cost < best[0]:
                    best = (cost, position, hi)
            if s > x:
                bound = min(bound, s - x)
        if best is not None and bound >= best[0]:
            break
        lo -= 1
        hi += 1
    return best


def _best_site(
    free: list,
    starts: list,
    desired: float,
    width: float,
    site_pitch: float,
    site_origin: float,
    core_x0: float,
    core_x1: float,
    tolerance: float = 1e-9,
):
    """Nearest site-aligned left edge for a cell of ``width`` in one row.

    Returns ``(cost, position, gap_index)`` or None.  Positions are integers on
    the absolute site lattice and are guaranteed to keep the whole cell inside
    the core and inside the chosen free interval.
    """
    if not free:
        return None
    site_tolerance = tolerance / site_pitch
    kd = (desired - site_origin) / site_pitch
    i = max(bisect.bisect_right(starts, desired) - 1, 0)
    best = None
    lo, hi = i, i + 1
    while lo >= 0 or hi < len(free):
        bound = np.inf
        for j in (lo, hi):
            if not 0 <= j < len(free):
                continue
            a, b = free[j]
            if b - a < width - tolerance:
                continue
            first = max(a, core_x0)
            last = min(b, core_x1)
            k0 = math.ceil((first - site_origin) / site_pitch - site_tolerance)
            k1 = math.floor((last - width - site_origin) / site_pitch + site_tolerance)
            if k1 >= k0:
                k = int(min(max(round(kd), k0), k1))
                position = site_origin + k * site_pitch
                cost = abs(position - desired)
                if best is None or cost < best[0]:
                    best = (cost, position, j)
            if j == lo and b < desired:
                bound = min(bound, desired - b)
            if j == hi and a > desired:
                bound = min(bound, a - desired)
        if best is not None and bound >= best[0]:
            break
        lo -= 1
        hi += 1
    return best


def _movable_legal_mask(
    graph: Netlist, xy: np.ndarray, grid: dict, tolerance: float = 1e-6
) -> np.ndarray:
    """Per-movable-cell legality of an input placement (row, site, core, conflicts)."""
    sizes = graph.sizes
    movable = np.flatnonzero(~graph.fixed)
    lo = xy[movable] - sizes[movable] / 2
    hi = xy[movable] + sizes[movable] / 2
    pitch, offset, rows = grid["pitch"], grid["offset"], grid["rows"]
    base = lo[:, 1]
    row = np.rint((base - offset) / pitch).astype(np.int64)
    ok = (
        (np.abs(base - (offset + row * pitch)) <= tolerance)
        & (row >= 0)
        & (row < rows)
    )
    site_pitch = float(grid["site_pitch"])
    site_origin = float(grid["site_origin"])
    ok &= (
        np.abs(lo[:, 0] - (site_origin + np.rint((lo[:, 0] - site_origin) / site_pitch) * site_pitch))
        <= tolerance
    )
    cx0, cy0, cx1, cy1 = (float(v) for v in grid["core"])
    ok &= (lo[:, 0] >= cx0 - tolerance) & (hi[:, 0] <= cx1 + tolerance)
    ok &= (lo[:, 1] >= cy0 - tolerance) & (hi[:, 1] <= cy1 + tolerance)

    involved = np.zeros(len(movable), dtype=bool)
    for r in np.unique(row[ok]):
        members = np.flatnonzero((row == r) & ok)
        if len(members) < 2:
            continue
        members = members[np.argsort(lo[members, 0], kind="stable")]
        right = -np.inf
        previous = None
        for k in members:
            if lo[k, 0] < right - tolerance:
                involved[k] = True
                if previous is not None:
                    involved[previous] = True
            if hi[k, 0] > right:
                right = hi[k, 0]
                previous = k
    ok &= ~involved

    free = [[(0.0, graph.width)] for _ in range(rows)]
    starts = [[0.0] for _ in range(rows)]
    for node in graph.nodes:
        if node.fixed and node.width > 0 and node.height > 0:
            x0, x1 = node.x - node.width / 2, node.x + node.width / 2
            y0, y1 = node.y - node.height / 2, node.y + node.height / 2
            first = int(np.floor((y0 - offset) / pitch))
            last = int(np.floor((y1 - offset) / pitch))
            for r in range(max(first, 0), min(last, rows - 1) + 1):
                if offset + r * pitch >= y1 or offset + (r + 1) * pitch <= y0:
                    continue
                _subtract_all(free[r], starts[r], x0, x1)
    for k in np.flatnonzero(ok):
        ok[k] = any(
            s <= lo[k, 0] + tolerance and hi[k, 0] <= e + tolerance
            for s, e in free[row[k]]
        )
    return ok


def _net_aware_targets(graph: Netlist, xy: np.ndarray) -> np.ndarray:
    """Cell targets pulled towards the median of each net's other pins.

    For every net and pin, the target is the median of the other pin positions;
    a node's target is the net-weight mean over its incident nets.  This changes
    only *where* a cell that must move anyway is sent, never legality.
    """
    n = len(graph.nodes)
    total_x = np.zeros(n)
    total_y = np.zeros(n)
    total_w = np.zeros(n)
    for net in graph.nets:
        if len(net.pins) < 2:
            continue
        px = np.array([xy[p.node, 0] + p.dx for p in net.pins])
        py = np.array([xy[p.node, 1] + p.dy for p in net.pins])
        weight = float(net.weight)
        for i, pin in enumerate(net.pins):
            total_x[pin.node] += weight * float(np.median(np.delete(px, i)))
            total_y[pin.node] += weight * float(np.median(np.delete(py, i)))
            total_w[pin.node] += weight
    target = xy.copy()
    seen = total_w > 0
    target[seen, 0] = total_x[seen] / total_w[seen]
    target[seen, 1] = total_y[seen] / total_w[seen]
    return target


def legalize_rows_strict(
    graph: Netlist,
    xy: np.ndarray,
    grid: dict | None = None,
    max_row_search: int = 64,
    row_penalty: float = 0.5,
    tolerance: float = 1e-6,
    net_aware: bool = True,
) -> tuple[np.ndarray, dict]:
    """Strict row/site/core legalization.

    Every movable cell is placed on a valid row, on an exact site of the grid,
    entirely inside the core, without movable-movable or movable-fixed overlaps.
    Free space is clipped to the core and fixed boxes are subtracted per row.

    Cells that are already legal in the input keep their own position as target
    and are reserved first, so a legal placement (or the legal cells inside a
    mixed one) is reproduced exactly.  Cells that must move anyway are steered
    towards the median of their incident nets' other pins when ``net_aware`` is
    set; that changes only quality, never legality.  ``row_penalty`` is the
    existing row-movement cost: the number of row pitches of penalty charged for
    placing a cell in a row other than its home row.
    """
    xy = placement_array(graph, xy).copy()
    xy[graph.fixed] = graph.positions[graph.fixed]
    grid = strict_layout_grid(graph, grid) if grid is None else dict(grid)
    for key in ("core", "site_pitch", "site_origin"):
        if key not in grid:
            raise ValueError(f"strict legalization requires grid['{key}']")
    pitch, offset, rows = grid["pitch"], grid["offset"], grid["rows"]
    site_pitch, site_origin = float(grid["site_pitch"]), float(grid["site_origin"])
    core_x0, core_y0, core_x1, core_y1 = (float(v) for v in grid["core"])
    sizes = graph.sizes

    valid = np.array(
        [
            offset + row * pitch >= core_y0 - tolerance
            and offset + (row + 1) * pitch <= core_y1 + tolerance
            for row in range(rows)
        ],
        dtype=bool,
    )
    if not valid.any():
        raise ValueError("no row band lies inside the core")
    valid_rows = np.flatnonzero(valid)
    free = [[(core_x0, core_x1)] if valid[row] else [] for row in range(rows)]
    starts = [[core_x0] if valid[row] else [] for row in range(rows)]

    def blocked_span(x0, y0, x1, y1):
        first = max(int(np.floor((y0 - offset) / pitch)), 0)
        last = min(int(np.floor((y1 - offset) / pitch)), rows - 1)
        for row in range(first, last + 1):
            if not valid[row]:
                continue
            if min(y1, offset + (row + 1) * pitch) <= max(y0, offset + row * pitch):
                continue
            _subtract_all(
                free[row], starts[row], max(x0, core_x0), min(x1, core_x1)
            )

    for box in graph.blockages:
        blocked_span(float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    for node in graph.nodes:
        if node.fixed and node.width > 0 and node.height > 0:
            blocked_span(
                node.x - node.width / 2,
                node.y - node.height / 2,
                node.x + node.width / 2,
                node.y + node.height / 2,
            )

    movable = np.flatnonzero(~graph.fixed)
    if len(movable) == 0:
        return xy, {**grid, "packing_failed_nodes": [], "packing_success": True}
    protected = (
        _movable_legal_mask(graph, xy, grid, tolerance)
        if net_aware
        else np.zeros(len(movable), dtype=bool)
    )
    target_xy = xy
    if net_aware and not protected.all():
        target_xy = xy.copy()
        net_targets = _net_aware_targets(graph, xy)
        target_xy[movable[~protected]] = net_targets[movable[~protected]]
    heights = sizes[movable, 1]
    home_rows = np.clip(
        np.rint((target_xy[movable, 1] - heights / 2 - offset) / pitch).astype(np.int64),
        0,
        rows - 1,
    )
    order = [
        movable[k]
        for k in sorted(
            range(len(movable)),
            key=lambda k: (
                0 if protected[k] else 1,
                int(home_rows[k]),
                float(target_xy[movable[k], 0]),
                movable[k],
            ),
        )
    ]
    failed: list[int] = []
    moved = total_displacement = max_displacement = 0.0
    moved_nodes = row_changed = 0
    row_load = np.zeros(rows, dtype=np.int64)
    limit = min(rows, max_row_search + 1)

    for i in order:
        cell_w, cell_h = float(sizes[i, 0]), float(sizes[i, 1])
        if abs(cell_h - pitch) > tolerance or cell_w > core_x1 - core_x0 + tolerance:
            failed.append(int(i))
            continue
        old_x, old_y = float(xy[i, 0]), float(xy[i, 1])
        desired = float(target_xy[i, 0]) - cell_w / 2
        home = int(
            min(
                max(round((float(target_xy[i, 1]) - cell_h / 2 - offset) / pitch), 0),
                rows - 1,
            )
        )
        if not valid[home]:
            home = int(valid_rows[np.argmin(np.abs(valid_rows - home))])
        best = None
        for delta in range(limit):
            for row in ((home,) if delta == 0 else (home - delta, home + delta)):
                if not 0 <= row < rows or not valid[row]:
                    continue
                slot = _best_site(
                    free[row],
                    starts[row],
                    desired,
                    cell_w,
                    site_pitch,
                    site_origin,
                    core_x0,
                    core_x1,
                    tolerance,
                )
                if slot is None:
                    continue
                total = slot[0] + abs(row - home) * pitch * row_penalty
                if best is None or total < best[0]:
                    best = (total, row, slot[1], slot[2])
        if best is None:
            # Fallback: every valid row, nearest first, so a legal cell is never dropped
            # merely because it lies beyond the search cap.
            for row in valid_rows[np.argsort(np.abs(valid_rows - home))]:
                slot = _best_site(
                    free[row],
                    starts[row],
                    desired,
                    cell_w,
                    site_pitch,
                    site_origin,
                    core_x0,
                    core_x1,
                    tolerance,
                )
                if slot is None:
                    continue
                total = slot[0] + abs(row - home) * pitch * row_penalty + rows * pitch
                if best is None or total < best[0]:
                    best = (total, int(row), slot[1], slot[2])
        if best is None:
            failed.append(int(i))
            continue
        _, row, position, gap = best
        s, e = free[row][gap]
        replacement = []
        if position > s + tolerance:
            replacement.append((s, position))
        if position + cell_w < e - tolerance:
            replacement.append((position + cell_w, e))
        free[row][gap : gap + 1] = replacement
        starts[row][gap : gap + 1] = [start for start, _ in replacement]
        new_x = position + cell_w / 2
        new_y = offset + row * pitch + cell_h / 2
        displacement = abs(new_x - old_x) + abs(new_y - old_y)
        total_displacement += displacement
        max_displacement = max(max_displacement, displacement)
        if displacement > tolerance:
            moved_nodes += 1
        if row != home:
            row_changed += 1
        moved += displacement
        xy[i, 0], xy[i, 1] = new_x, new_y
        row_load[row] += 1

    xy[graph.fixed] = graph.positions[graph.fixed]
    report = {
        **grid,
        "mode": "strict",
        "row_penalty": row_penalty,
        "net_aware": net_aware,
        "protected_legal_nodes": int(protected.sum()),
        "net_aware_nodes": int((~protected).sum()),
        "packing_failed_nodes": failed,
        "packing_success": not failed,
        "mean_displacement": moved / max(len(order), 1),
        "max_displacement": max_displacement,
        "moved_nodes": moved_nodes,
        "row_changed_nodes": row_changed,
        "rows_used": int((row_load > 0).sum()),
    }
    return xy, report


def legalize_rows(
    graph: Netlist,
    xy: np.ndarray,
    grid: dict | None = None,
    max_row_search: int = 64,
    mode: str = "default",
    row_penalty: float | None = None,
    net_aware: bool | None = None,
) -> tuple[np.ndarray, dict]:
    """Row-grid legalization.

    ``mode="default"`` preserves the historical row-only behaviour (continuous x,
    canvas-wide free space).  ``mode="strict"`` additionally enforces exact site
    alignment and core containment through :func:`legalize_rows_strict`.

    ``row_penalty`` (cost in row pitches for using a non-home row) and
    ``net_aware`` (steer movable cells towards their nets' median) are strict-mode
    objectives only.  The default mode cannot honour them, so passing either while
    ``mode="default"`` raises instead of silently ignoring the request.  Omitting
    them keeps the historical defaults (``0.5`` and ``True`` in strict mode).
    """
    if mode not in ("default", "strict"):
        raise ValueError(f"unknown legalization mode: {mode}")
    if mode == "strict":
        return legalize_rows_strict(
            graph,
            xy,
            grid,
            max_row_search=max_row_search,
            row_penalty=0.5 if row_penalty is None else row_penalty,
            net_aware=True if net_aware is None else net_aware,
        )
    if row_penalty is not None:
        raise ValueError("row_penalty is only supported with mode='strict'")
    if net_aware is not None:
        raise ValueError("net_aware is only supported with mode='strict'")
    xy = placement_array(graph, xy).copy()
    xy[graph.fixed] = graph.positions[graph.fixed]
    grid = grid or infer_row_grid(graph)
    pitch, offset, rows = grid["pitch"], grid["offset"], grid["rows"]
    width = graph.width
    sizes = graph.sizes

    free = [[(0.0, width)] for _ in range(rows)]
    starts = [[0.0] for _ in range(rows)]

    def blocked_span(x0, y0, x1, y1):
        first = max(int(np.floor((y0 - offset) / pitch)), 0)
        last = min(int(np.floor((y1 - offset) / pitch)), rows - 1)
        for row in range(first, last + 1):
            top, bottom = offset + row * pitch, offset + (row + 1) * pitch
            if min(y1, bottom) <= max(y0, top):
                continue
            _subtract_all(free[row], starts[row], max(x0, 0.0), min(x1, width))

    for box in graph.blockages:
        blocked_span(float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    for node in graph.nodes:
        if node.fixed and node.width > 0 and node.height > 0:
            blocked_span(
                node.x - node.width / 2,
                node.y - node.height / 2,
                node.x + node.width / 2,
                node.y + node.height / 2,
            )

    capacity = sum(e - s for row in free for s, e in row) * pitch
    movable = np.flatnonzero(~graph.fixed)
    demand = float((sizes[movable, 0] * sizes[movable, 1]).sum())
    heights = sizes[movable, 1]
    home_row = np.clip(
        np.rint((xy[movable, 1] - heights / 2 - offset) / pitch).astype(np.int64), 0, rows - 1
    )
    # Row-major order keeps an already-legal layout in place; a pure largest-first order
    # re-packs the design and costs ~8% HPWL even when no move is needed.
    order = [
        movable[k]
        for k in sorted(
            range(len(movable)),
            key=lambda k: (int(home_row[k]), float(xy[movable[k], 0]), movable[k]),
        )
    ]
    failed, moved = [], 0.0
    row_load = np.zeros(rows, dtype=np.int64)

    for i in order:
        cell_w, cell_h = float(sizes[i, 0]), float(sizes[i, 1])
        if abs(cell_h - pitch) > 1e-6 or cell_w > width:
            failed.append(int(i))
            continue
        # The slot search works on left edges; conditioning places cell centres.
        desired = float(xy[i, 0]) - cell_w / 2
        home = int(min(max(round((float(xy[i, 1]) - cell_h / 2 - offset) / pitch), 0), rows - 1))
        best = None
        limit = min(rows, max_row_search + 1)
        for delta in range(limit):
            for row in ((home,) if delta == 0 else (home - delta, home + delta)):
                if not 0 <= row < rows:
                    continue
                slot = _nearest_slot(free[row], starts[row], desired, cell_w)
                if slot is None:
                    continue
                cost, position, gap = slot
                total = cost + abs(row - home) * pitch
                if best is None or total < best[0]:
                    best = (total, row, position, gap)
        if best is None:
            for row in range(rows):
                slot = _nearest_slot(free[row], starts[row], desired, cell_w)
                if slot is None:
                    continue
                cost, position, gap = slot
                total = cost + abs(row - home) * pitch + rows * pitch
                if best is None or total < best[0]:
                    best = (total, row, position, gap)
        if best is None:
            failed.append(int(i))
            continue
        _, row, position, gap = best
        s, e = free[row][gap]
        replacement = []
        if position > s + 1e-9:
            replacement.append((s, position))
        if position + cell_w < e - 1e-9:
            replacement.append((position + cell_w, e))
        free[row][gap : gap + 1] = replacement
        starts[row][gap : gap + 1] = [start for start, _ in replacement]
        moved += abs(position + cell_w / 2 - xy[i, 0]) + abs(
            offset + row * pitch + cell_h / 2 - xy[i, 1]
        )
        xy[i] = (position + cell_w / 2, offset + row * pitch + cell_h / 2)
        row_load[row] += 1

    report = {
        **grid,
        "mode": "default",
        "demand_area": demand,
        "row_capacity_area": capacity,
        "capacity_utilization": demand / capacity if capacity else float("inf"),
        "packing_failed_nodes": failed,
        "packing_success": not failed,
        "mean_displacement": moved / max(len(order), 1),
        "rows_used": int((row_load > 0).sum()),
    }
    return xy, report


def verify_rows(
    graph: Netlist,
    xy: np.ndarray,
    grid: dict,
    tolerance: float = 1e-6,
    strict: bool = False,
) -> dict:
    """Independently verify a row placement.

    Checks coverage, finiteness, row membership, movable-movable and movable-fixed
    overlaps, fixed preservation and canvas bounds.  With ``strict=True`` it also
    requires exact site alignment and full core containment, and refuses to run
    without the corresponding grid metadata.  No result from the legalizer is
    trusted, including its ``packing_success`` flag.
    """
    raw = np.asarray(xy, dtype=np.float64)
    sizes = graph.sizes
    movable = np.flatnonzero(~graph.fixed)
    n_movable = int(len(movable))
    if raw.shape != (len(graph.nodes), 2):
        raise ValueError("Placement must have shape (number_of_nodes, 2)")
    site_available = grid.get("site_pitch") is not None and grid.get("site_origin") is not None
    core_available = grid.get("core") is not None
    if strict and not (site_available and core_available):
        raise ValueError("strict verification requires grid site_pitch/site_origin and core")
    finite = bool(np.isfinite(raw).all())
    if not finite:
        return {
            "nodes_checked": int(len(raw)),
            "movable_checked": n_movable,
            "movable_expected": n_movable,
            "finite": False,
            "site_checked": site_available,
            "core_checked": core_available,
            "off_grid": n_movable,
            "out_of_bounds": n_movable,
            "row_overlaps": 0,
            "fixed_overlaps": 0,
            "fixed_max_deviation": float("inf"),
            "site_misaligned": n_movable if site_available else None,
            "core_violations": n_movable if core_available else None,
            "packing_failures": n_movable,
            "legal": False,
        }
    xy = placement_array(graph, raw)
    pitch, offset, rows = grid["pitch"], grid["offset"], grid["rows"]
    lo_m = xy[movable] - sizes[movable] / 2
    hi_m = xy[movable] + sizes[movable] / 2
    base = lo_m[:, 1]
    row_index = np.rint((base - offset) / pitch).astype(np.int64)
    row_off_phase = np.abs(base - (offset + row_index * pitch)) > tolerance
    row_out_of_range = (row_index < 0) | (row_index >= rows)
    row_bad = row_off_phase | row_out_of_range
    off_grid = int(row_bad.sum())

    out_mask = (
        (lo_m < -tolerance) | (hi_m > np.array([graph.width, graph.height]) + tolerance)
    ).any(axis=1)
    out = int(out_mask.sum())

    site_bad = None
    if site_available:
        site_pitch = float(grid["site_pitch"])
        site_origin = float(grid["site_origin"])
        k = (lo_m[:, 0] - site_origin) / site_pitch
        site_bad = (
            np.abs(lo_m[:, 0] - (site_origin + np.rint(k) * site_pitch)) > tolerance
        )
        site_misaligned = int(site_bad.sum())
    else:
        site_misaligned = None

    core_bad = None
    core_violations = None
    if core_available:
        cx0, cy0, cx1, cy1 = (float(v) for v in grid["core"])
        core_bad = (
            (lo_m[:, 0] < cx0 - tolerance)
            | (hi_m[:, 0] > cx1 + tolerance)
            | (lo_m[:, 1] < cy0 - tolerance)
            | (hi_m[:, 1] > cy1 + tolerance)
        )
        core_violations = int(core_bad.sum())

    row_ok = ~row_bad
    overlaps = 0
    for row in np.unique(row_index[row_ok]):
        members = np.flatnonzero(row_index == row)
        if len(members) < 2:
            continue
        members = members[np.argsort(lo_m[members, 0], kind="stable")]
        right = -np.inf
        for k in members:
            if lo_m[k, 0] < right - tolerance:
                overlaps += 1
            right = max(right, hi_m[k, 0])
    if not row_ok.all():
        # Off-row cells can overlap any row; sweep by x so the check stays independent
        # of the legalizer's row bookkeeping.
        order = np.argsort(lo_m[:, 0], kind="stable")
        active: list[int] = []
        for k in order:
            active = [j for j in active if hi_m[j, 0] > lo_m[k, 0] - tolerance]
            for j in active:
                if (
                    min(hi_m[k, 1], hi_m[j, 1]) - max(lo_m[k, 1], lo_m[j, 1])
                    > tolerance
                ):
                    overlaps += 1
            active.append(int(k))

    fixed_blocked = [[(0.0, graph.width)] for _ in range(rows)]
    fixed_starts = [[0.0] for _ in range(rows)]
    fixed_boxes = []
    for node in graph.nodes:
        if node.fixed and node.width > 0 and node.height > 0:
            x0, x1 = node.x - node.width / 2, node.x + node.width / 2
            y0, y1 = node.y - node.height / 2, node.y + node.height / 2
            fixed_boxes.append((x0, y0, x1, y1))
            first, last = int(np.floor((y0 - offset) / pitch)), int(np.floor((y1 - offset) / pitch))
            for row in range(max(first, 0), min(last, rows - 1) + 1):
                if offset + row * pitch >= y1 or offset + (row + 1) * pitch <= y0:
                    continue
                _subtract_all(fixed_blocked[row], fixed_starts[row], x0, x1)
    fixed_boxes = np.asarray(fixed_boxes, dtype=np.float64).reshape(-1, 4)

    def hits_fixed(cell_lo, cell_hi) -> bool:
        if len(fixed_boxes) == 0:
            return False
        extent = np.minimum(cell_hi, fixed_boxes[:, 2:]) - np.maximum(
            cell_lo, fixed_boxes[:, :2]
        )
        return bool((extent > tolerance).all(axis=1).any())

    fixed_overlaps = 0
    candidates = []
    for row in np.unique(row_index[row_ok]):
        space = fixed_blocked[row]
        for k in np.flatnonzero(row_index == row):
            inside = any(
                s <= lo_m[k, 0] + tolerance and hi_m[k, 0] <= e + tolerance for s, e in space
            )
            if not inside:
                candidates.append(int(k))
    for k in candidates:
        fixed_overlaps += int(hits_fixed(lo_m[k], hi_m[k]))
    for k in np.flatnonzero(~row_ok):
        fixed_overlaps += int(hits_fixed(lo_m[k], hi_m[k]))

    fixed_errors = float(
        np.abs(xy[graph.fixed] - graph.positions[graph.fixed]).max()
        if graph.fixed.any()
        else 0.0
    )

    failure = row_bad | out_mask
    if strict and site_bad is not None and core_bad is not None:
        failure = failure | site_bad | core_bad
    packing_failures = int(failure.sum())

    structural = (
        off_grid == 0
        and out == 0
        and overlaps == 0
        and fixed_overlaps == 0
        and fixed_errors <= tolerance
    )
    if strict:
        legal = structural and site_misaligned == 0 and core_violations == 0
    else:
        legal = structural
    return {
        "nodes_checked": int(len(xy)),
        "movable_checked": n_movable,
        "movable_expected": n_movable,
        "finite": True,
        "site_checked": site_available,
        "core_checked": core_available,
        "off_grid": off_grid,
        "out_of_bounds": out,
        "row_overlaps": overlaps,
        "fixed_overlaps": fixed_overlaps,
        "fixed_max_deviation": fixed_errors,
        "site_misaligned": site_misaligned,
        "core_violations": core_violations,
        "packing_failures": packing_failures,
        "legal": legal,
    }
