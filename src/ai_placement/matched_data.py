"""Feasible labels with density, ports, aspect ratio and weighted hypernets."""

import numpy as np

from .netlist import Net, Node, Pin
from .synthetic import generate


def generate_matched(budget, seed, density=None, ports=None, aspect=None):
    if budget not in (32, 64, 128):
        raise ValueError("Matched graphs use 32/64/128 total input nodes")
    rng = np.random.default_rng(seed)
    density = float(rng.uniform(0.55, 0.85)) if density is None else float(density)
    ports = int(rng.integers(2, min(9, budget - 2))) if ports is None else int(ports)
    aspect = (
        float(np.exp(rng.uniform(np.log(0.4), np.log(2.5)))) if aspect is None else float(aspect)
    )
    if not 0.05 <= density <= 0.85 or not 0 <= ports <= budget - 2 or aspect <= 0:
        raise ValueError("Invalid density, port count or aspect ratio")
    graph = generate(budget - ports, seed, density=density)
    graph.name = f"matched-{budget}-{seed}"
    width, height = np.sqrt(aspect), 1 / np.sqrt(aspect)
    graph.width, graph.height = float(width), float(height)
    for n in graph.nodes:
        n.x *= width
        n.y *= height
        n.width *= width
        n.height *= height
        if rng.random() < 0.75:
            n.kind = "soft_macro"
    for k in range(ports):
        t = float(rng.random())
        x, y = [(0, t * height), (width, t * height), (t * width, 0), (t * width, height)][k % 4]
        graph.nodes.append(Node(f"p{k}", 0, 0, x, y, "port", True))
    scale = float(np.exp(rng.uniform(np.log(0.025), np.log(0.8))))
    xy = graph.positions / [width, height]
    distances = np.abs(xy[:, None] - xy[None, :]).sum(axis=-1)
    probabilities = np.exp(-distances / scale)
    np.fill_diagonal(probabilities, 0)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    degree = float(np.exp(rng.uniform(np.log(2), np.log(50))))
    count = max(1, int(budget * degree))
    nets = []

    def pin(i):
        n = graph.nodes[i]
        if n.kind in ("soft_macro", "port"):
            return Pin(i)
        return Pin(
            i,
            float(rng.uniform(-n.width / 2, n.width / 2)),
            float(rng.uniform(-n.height / 2, n.height / 2)),
        )

    for k in range(count):
        src = int(rng.integers(budget))
        fanout = int(rng.integers(1, min(7, budget - 1)))
        ids = rng.choice(budget, size=fanout, replace=False, p=probabilities[src])
        endpoints = [pin(src)] + [pin(int(i)) for i in ids]
        weight = float(rng.choice([1, 1, 1, 2, 4, 8, 16]))
        nets.append(Net(endpoints, weight, name=f"n{k}"))
    graph.nets = nets
    graph.metadata = {
        "source": "matched-synthetic",
        "seed": seed,
        "density": density,
        "ports": ports,
        "aspect_ratio": aspect,
        "scale": scale,
        "net_count": count,
        "paper_exact_generator": False,
        "labels": "legal tiling labels; no real-circuit target placement used",
    }
    return graph.validate()
