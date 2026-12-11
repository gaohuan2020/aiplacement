"""Deterministic rectangle packing legalizer with explicit failure reporting."""

import numpy as np

from .netlist import Netlist, placement_array


def legalize(graph: Netlist, xy: np.ndarray) -> tuple[np.ndarray, dict]:
    xy = placement_array(graph, xy).copy()
    xy[graph.fixed] = graph.positions[graph.fixed]
    eps = 1e-12 * max(graph.width, graph.height)
    free = [(0.0, 0.0, graph.width, graph.height)]

    def subtract(rect):
        nonlocal free
        a, b, c, d = rect
        updated = []
        for x0, y0, x1, y1 in free:
            if c <= x0 + eps or a >= x1 - eps or d <= y0 + eps or b >= y1 - eps:
                updated.append((x0, y0, x1, y1))
                continue
            # MaxRects overlapping free spaces; remove contained rectangles below.
            if a > x0 + eps:
                updated.append((x0, y0, min(a, x1), y1))
            if c < x1 - eps:
                updated.append((max(c, x0), y0, x1, y1))
            if b > y0 + eps:
                updated.append((x0, y0, x1, min(b, y1)))
            if d < y1 - eps:
                updated.append((x0, max(d, y0), x1, y1))
        if not updated:
            free = []
            return
        a = np.array(updated)
        # Larger rectangles first, so exact duplicates are also removed.
        # Vectorized containment test; identical result to the former per-tuple any().
        order = np.argsort(-((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])), kind="stable")
        keep_arr = np.empty((len(order), 4), dtype=a.dtype)
        n_keep = 0
        for i in order:
            r = a[i]
            if n_keep:
                k = keep_arr[:n_keep]
                if np.any(
                    (k[:, 0] <= r[0] + eps)
                    & (k[:, 1] <= r[1] + eps)
                    & (k[:, 2] >= r[2] - eps)
                    & (k[:, 3] >= r[3] - eps)
                ):
                    continue
            keep_arr[n_keep] = r
            n_keep += 1
        free = [tuple(v) for v in keep_arr[:n_keep]]

    for b in graph.blockages:
        subtract(b)
    for n in graph.nodes:
        if n.fixed and n.width * n.height > 0:
            subtract((n.x - n.width / 2, n.y - n.height / 2, n.x + n.width / 2, n.y + n.height / 2))
    movable = [i for i, n in enumerate(graph.nodes) if not n.fixed]
    movable.sort(
        key=lambda i: (
            -max(graph.nodes[i].width, graph.nodes[i].height),
            -graph.nodes[i].width * graph.nodes[i].height,
            i,
        )
    )
    failed = []
    for i in movable:
        n = graph.nodes[i]
        choices = []
        for r in free:
            if r[2] - r[0] + eps < n.width or r[3] - r[1] + eps < n.height:
                continue
            p = np.clip(
                xy[i],
                [r[0] + n.width / 2, r[1] + n.height / 2],
                [r[2] - n.width / 2, r[3] - n.height / 2],
            )
            distance = np.square((p - xy[i]) / [graph.width, graph.height]).sum()
            choices.append((distance, r, p))
        if not choices:
            failed.append(i)
            continue
        _, r, p = min(choices, key=lambda c: c[0])
        xy[i] = p
        subtract((p[0] - n.width / 2, p[1] - n.height / 2, p[0] + n.width / 2, p[1] + n.height / 2))
    return xy, {"packing_failed_nodes": failed, "packing_success": not failed}
