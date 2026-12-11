"""Shared synthetic design and hierarchy used by the placement tests."""

import numpy as np

from ai_placement.clustering import coarse_graph, partition
from ai_placement.hierarchy import _regions, spectral_layout
from ai_placement.netlist import Net, Netlist, Node, Pin


def grid_design(cells=12, seed=0):
    """Uniform 1,800-tall stdcells on a row-pitched canvas with one fixed macro."""
    columns = 6
    rows = max(1, -(-cells // columns))
    width = max(columns * 1500.0, 10000.0)
    height = max(rows * 1800.0, 9000.0)
    nodes = []
    for i in range(cells):
        x = 700 + (i % columns) * 1500
        y = 900 + (i // columns) * 1800
        nodes.append(Node(f"c{i}", 560, 1800, x, y, "stdcell"))
    nodes.append(Node("macro0", 2000, 3600, width - 1400, 1200, "macro", True))
    nodes.append(Node("p0", 0, 0, 0, 0, "port", True))
    nodes.append(Node("p1", 0, 0, width, height, "port", True))
    rng = np.random.default_rng(seed)
    nets = []
    for i in range(cells):
        nets.append(Net([Pin(i), Pin((i + 1) % cells)], 1.0, f"n{i}"))
        if i % 3 == 0:
            nets.append(Net([Pin(i), Pin(cells, dx=0, dy=0)], 2.0, f"m{i}"))
        if i % 4 == 0:
            nets.append(Net([Pin(i), Pin(cells + 1 + i % 2)], 1.0, f"p{i}"))
    for k in range(cells // 3):
        a, b = rng.choice(cells, size=2, replace=False)
        nets.append(Net([Pin(int(a)), Pin(int(b)), Pin(int(rng.integers(cells)))], 4.0, f"x{k}"))
    return Netlist("synthetic-grid", width, height, nodes, nets).validate()


def mini_trace(graph, budget=8, context=2):
    """Replay the production recursion to build a small, verifiable trace."""
    trace = []
    capacity = budget - context
    region0 = (0.0, 0.0, graph.width, graph.height)

    def descend(ids, region, depth, exterior):
        hard = [i for i in ids if graph.nodes[i].kind == "macro"]
        soft = [i for i in ids if graph.nodes[i].kind != "macro"]
        if len(ids) <= capacity:
            groups = [[i] for i in ids]
        elif hard and soft and len(hard) < capacity:
            groups = [[i] for i in hard] + partition(
                graph, soft, min(capacity - len(hard), len(soft)), "connectivity", depth
            )
        else:
            groups = partition(graph, ids, capacity, "connectivity", depth)
        coarse = coarse_graph(graph, groups, region, context, exterior)
        xy = spectral_layout(coarse, len(trace))
        trace.append(
            {
                "index": len(trace),
                "depth": depth,
                "input_nodes": len(ids),
                "members": groups,
                "region": list(region),
                "coarse_nodes": len(coarse.nodes),
                "coarse_nets": len(coarse.nets),
                "context_nodes": len(coarse.nodes) - len(groups),
            }
        )
        if all(len(g) == 1 for g in groups):
            return
        regions = _regions(groups, graph, region, xy)
        estimates = dict(exterior)
        for group, r in zip(groups, regions, strict=True):
            center = ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)
            for i in group:
                estimates[i] = center
        for group, r in zip(groups, regions, strict=True):
            if len(group) > 1:
                descend(group, r, depth + 1, estimates)

    descend(np.flatnonzero(~graph.fixed).tolist(), region0, 0, {})
    return trace


def deterministic_sampler(graph, seed):
    """Fixed-clamping placement that depends only on the coarse graph and the seed."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0.1, 0.9, (len(graph.nodes), 2)) * [graph.width, graph.height]
    xy[graph.fixed] = graph.positions[graph.fixed]
    return xy


def strict_design(cells=24, seed=0):
    """Uniform 560-wide cells on a 280-site / 1800-row lattice, with a fixed macro.

    Metadata carries the core in absolute DBU plus the canvas origin, so tests
    exercise the same coordinate translation as the recovered RocketTile archive.
    """
    cell_w, cell_h = 560.0, 1800.0
    columns = 6
    rows = max(1, -(-cells // columns))
    width = 12000.0
    height = rows * cell_h
    nodes = []
    for i in range(cells):
        col, row = i % columns, i // columns
        left = 560.0 + col * 1400.0  # = 280 * (2 + 5*col)
        nodes.append(
            Node(f"c{i}", cell_w, cell_h, left + cell_w / 2, 900.0 + row * cell_h, "stdcell")
        )
    nodes.append(Node("macro0", 1120.0, 1800.0, 10920.0, 900.0, "macro", True))
    nodes.append(Node("p0", 0, 0, 0, 0, "port", True))
    nodes.append(Node("p1", 0, 0, width, height, "port", True))
    rng = np.random.default_rng(seed)
    nets = []
    for i in range(cells):
        nets.append(Net([Pin(i), Pin((i + 1) % cells)], 1.0, f"n{i}"))
        if i % 3 == 0:
            nets.append(Net([Pin(i), Pin(cells, dx=0, dy=0)], 2.0, f"m{i}"))
        if i % 4 == 0:
            nets.append(Net([Pin(i), Pin(cells + 1 + i % 2)], 1.0, f"p{i}"))
    for k in range(cells // 3):
        a, b = rng.choice(cells, size=2, replace=False)
        nets.append(
            Net([Pin(int(a)), Pin(int(b)), Pin(int(rng.integers(cells)))], 4.0, f"x{k}")
        )
    metadata = {
        "core_dbu": {"lx": 280.0, "ly": 0.0, "ux": 11680.0, "uy": height},
        "canvas_origin_dbu": [0.0, 0.0],
    }
    return Netlist(
        "synthetic-strict", width, height, nodes, nets, metadata=metadata
    ).validate()
