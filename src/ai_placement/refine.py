"""Pin-aware coordinate descent that accepts only legal HPWL improvements."""

import numpy as np

from .netlist import Netlist, placement_array


def refine(graph: Netlist, xy, passes=2):
    xy = placement_array(graph, xy).copy()
    sizes = graph.sizes
    half = sizes / 2
    incident = [[] for _ in graph.nodes]
    nets = []
    for k, net in enumerate(graph.nets):
        ids = np.array([p.node for p in net.pins])
        offsets = np.array([[p.dx, p.dy] for p in net.pins])
        nets.append((ids, offsets, net.weight))
        for i in set(ids):
            incident[i].append(k)
    physical = sizes.prod(axis=1) > 0
    blocks = np.asarray(graph.blockages).reshape(-1, 4)
    accepted = 0
    for _ in range(passes):
        changed = 0
        for i, n in enumerate(graph.nodes):
            if n.fixed or not incident[i]:
                continue
            desired, weights = [], []
            for k in incident[i]:
                ids, off, weight = nets[k]
                own = ids == i
                if own.all():
                    continue
                other = xy[ids[~own]] + off[~own]
                desired.extend(
                    [
                        other.min(axis=0) - off[own].min(axis=0),
                        other.max(axis=0) - off[own].max(axis=0),
                    ]
                )
                weights.extend([weight, weight])
            if not desired:
                continue
            d, w = np.asarray(desired), np.asarray(weights)
            target = np.empty(2)
            for axis in range(2):
                order = np.argsort(d[:, axis], kind="stable")
                target[axis] = d[order[np.searchsorted(np.cumsum(w[order]), w.sum() / 2)], axis]
            target = np.clip(target, half[i], [graph.width, graph.height] - half[i])
            lo, hi = xy - half, xy + half
            # Exclude this node by constructing physical obstacle IDs explicitly.
            indices = np.flatnonzero(physical & (np.arange(len(xy)) != i))
            obstacles = np.r_[np.c_[lo[indices], hi[indices]], blocks]
            corridor = xy[i].copy()
            for axis in range(2):
                other = 1 - axis
                crossing = (obstacles[:, other] < hi[i, other] - 1e-9) & (
                    obstacles[:, other + 2] > lo[i, other] + 1e-9
                )
                left = obstacles[
                    crossing & (obstacles[:, axis + 2] <= lo[i, axis] + 1e-9), axis + 2
                ]
                right = obstacles[crossing & (obstacles[:, axis] >= hi[i, axis] - 1e-9), axis]
                lower = max(0, float(left.max()) if len(left) else 0) + half[i, axis]
                upper = (
                    min(
                        [graph.width, graph.height][axis],
                        float(right.min()) if len(right) else [graph.width, graph.height][axis],
                    )
                    - half[i, axis]
                )
                corridor[axis] = np.clip(target[axis], lower, upper)
            candidates = [
                xy[i].copy(),
                target,
                np.array([corridor[0], xy[i, 1]]),
                np.array([xy[i, 0], corridor[1]]),
            ]
            original = xy[i].copy()

            def cost(p):
                total = 0.0
                for k in incident[i]:
                    ids, off, weight = nets[k]
                    points = xy[ids].copy()
                    points[ids == i] = p
                    total += weight * np.ptp(points + off, axis=0).sum()
                return total

            best, best_cost = original, cost(original)
            for p in candidates[1:]:
                extent = np.minimum(p + half[i], obstacles[:, 2:]) - np.maximum(
                    p - half[i], obstacles[:, :2]
                )
                if (extent > 1e-9).all(axis=1).any():
                    continue
                value = cost(p)
                if value < best_cost - 1e-9:
                    best, best_cost = p, value
            if not np.array_equal(best, original):
                xy[i] = best
                changed += 1
        accepted += changed
        if not changed:
            break
    return xy, {"refinement_accepted_moves": accepted, "refinement_passes": passes}
