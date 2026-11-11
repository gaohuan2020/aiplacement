"""Area-aware graph coarsening. The native backend requires no external binary."""

from __future__ import annotations

import heapq
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .netlist import Net, Netlist, Node, Pin


def partition(
    graph: Netlist,
    ids: list[int],
    count: int,
    method="connectivity",
    seed=0,
    hmetis: str | None = None,
) -> list[list[int]]:
    if count < 1 or count > len(ids):
        raise ValueError("Partition count must be between one and the vertex count")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate partition vertices")
    areas = {i: max(graph.nodes[i].width * graph.nodes[i].height, 1e-12) for i in ids}
    if method == "hmetis":
        if not hmetis:
            raise ValueError("hmetis backend requires an executable path")
        index = {v: i + 1 for i, v in enumerate(ids)}
        edges = []
        for n in graph.nets:
            vertices = sorted({index[p.node] for p in n.pins if p.node in index})
            if len(vertices) > 1:
                edges.append(vertices)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graph.hgr"
            # hMETIS format 10: vertex weights only. Edge multiplicities retained as nets.
            scale = 1000 / min(areas.values())
            text = [f"{len(edges)} {len(ids)} 10"]
            text += [" ".join(map(str, e)) for e in edges]
            text += [str(max(1, round(areas[i] * scale))) for i in ids]
            path.write_text("\n".join(text) + "\n")
            subprocess.run(
                [str(Path(hmetis).resolve()), str(path), str(count), "5"],
                check=True,
                timeout=300,
                capture_output=True,
                text=True,
            )
            labels = [int(s) for s in Path(f"{path}.part.{count}").read_text().split()]
        if len(labels) != len(ids) or set(labels) != set(range(count)):
            raise ValueError("hMETIS returned incomplete/empty partitions")
        return [[v for v, k in zip(ids, labels, strict=True) if k == j] for j in range(count)]
    if method == "random":
        order = np.random.default_rng(seed).permutation(ids)
        groups, loads = [[] for _ in range(count)], [0.0] * count
        for i in order:
            k = int(np.argmin(loads))
            groups[k].append(int(i))
            loads[k] += areas[int(i)]
        return groups
    if method != "connectivity":
        raise ValueError(f"Unknown partition method: {method}")
    active = set(ids)
    adjacency = {i: {} for i in ids}
    for net in graph.nets:
        vs = list(dict.fromkeys(p.node for p in net.pins if p.node in active))
        if len(vs) > 1:
            src = vs[0]
            for dst in vs[1:]:
                weight = net.weight / (len(vs) - 1)
                adjacency[src][dst] = adjacency[src].get(dst, 0) + weight
                adjacency[dst][src] = adjacency[dst].get(src, 0) + weight
    members = {i: [i] for i in ids}
    versions = {i: 0 for i in ids}
    target_area = sum(areas.values()) / count
    heap = []

    def push(i, j):
        if i > j:
            i, j = j, i
        affinity = adjacency[i].get(j, 0)
        score = affinity / np.sqrt(areas[i] + areas[j])
        heapq.heappush(heap, (-score, i, j, versions[i], versions[j]))

    for i in ids:
        for j in adjacency[i]:
            if i < j:
                push(i, j)
    while len(active) > count:
        pair = None
        while heap:
            _, i, j, vi, vj = heapq.heappop(heap)
            if i not in active or j not in active or vi != versions[i] or vj != versions[j]:
                continue
            if areas[i] + areas[j] <= max(2 * target_area, max(areas[i], areas[j]) * 1.1):
                pair = i, j
                break
        if pair is None:
            pair = tuple(sorted(active, key=lambda i: (areas[i], i))[:2])
        i, j = pair
        active.remove(j)
        members[i] += members.pop(j)
        areas[i] += areas[j]
        versions[i] += 1
        for k, w in list(adjacency[j].items()):
            if k in active and k != i:
                adjacency[i][k] = adjacency[i].get(k, 0) + w
                adjacency[k][i] = adjacency[i][k]
            adjacency[k].pop(j, None)
        adjacency[i].pop(i, None)
        adjacency.pop(j)
        for k in adjacency[i]:
            if k in active:
                push(i, k)
    groups = [sorted(members[i]) for i in sorted(active)]
    assert sorted(v for g in groups for v in g) == sorted(ids)
    return groups


def statistics(graph: Netlist, groups: list[list[int]]) -> dict:
    labels = {i: k for k, g in enumerate(groups) for i in g}
    areas = [sum(graph.nodes[i].width * graph.nodes[i].height for i in g) for g in groups]
    total, cut = 0.0, 0.0
    for net in graph.nets:
        touched = {labels[p.node] for p in net.pins if p.node in labels}
        if touched:
            total += net.weight
            if len(touched) > 1:
                cut += net.weight
    return {
        "clusters": len(groups),
        "area_imbalance": max(areas) / max(np.mean(areas), 1e-12),
        "cut_net_weight_fraction": cut / total if total else 0.0,
        "covered_vertices": len(labels),
    }


def coarse_graph(
    graph: Netlist,
    groups: list[list[int]],
    region: tuple,
    anchor_limit: int,
    exterior_positions: dict | None = None,
) -> Netlist:
    """Coarsen movable groups and pool exterior endpoints into fixed boundary anchors.

    No movable reference coordinates are read. Exterior movable positions come only
    from the parent's coarse predictions. Fixed endpoints retain known positions.
    Original pins and nets remain in the original netlist for final evaluation.
    """
    x0, y0, x1, y1 = region
    w, h = x1 - x0, y1 - y0
    labels = {i: k for k, g in enumerate(groups) for i in g}
    nodes = []
    for k, g in enumerate(groups):
        area = sum(graph.nodes[i].width * graph.nodes[i].height for i in g)
        if len(g) == 1:
            n = graph.nodes[g[0]]
            bw, bh = n.width, n.height
        else:
            bw, bh = np.sqrt(area * w / h), np.sqrt(area * h / w)
        nodes.append(Node(f"group{k}", float(bw), float(bh), w / 2, h / 2, "soft_macro"))
    anchor_keys = {}

    def endpoint(p):
        if p.node in labels:
            k = labels[p.node]
            # Original offsets are exact for singleton leaves only.
            return Pin(k, p.dx, p.dy) if len(groups[k]) == 1 else Pin(k)
        n = graph.nodes[p.node]
        if anchor_limit == 0:
            return None
        if n.fixed:
            location = np.array([n.x, n.y])
        elif exterior_positions is not None and p.node in exterior_positions:
            location = np.asarray(exterior_positions[p.node])
        else:
            return None
        px, py = np.clip(location + [p.dx - x0, p.dy - y0], [0, 0], [w, h])
        angle = np.arctan2(py - h / 2, px - w / 2)
        key = int((angle + np.pi) / (2 * np.pi) * anchor_limit) % anchor_limit
        if key not in anchor_keys:
            anchor_keys[key] = len(nodes)
            nodes.append(Node(f"anchor{key}", 0, 0, float(px), float(py), "port", True))
        return Pin(anchor_keys[key])

    nets = []
    for net in graph.nets:
        if not any(p.node in labels for p in net.pins):
            continue
        pins = list(dict.fromkeys(q for p in net.pins if (q := endpoint(p)) is not None))
        if len({p.node for p in pins}) > 1:
            nets.append(Net(pins, net.weight, net.name))
    return Netlist("coarse", w, h, nodes, nets).validate()
