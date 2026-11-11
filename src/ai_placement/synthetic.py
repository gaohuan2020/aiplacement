"""Placement-first synthetic data, following Lee et al. §4.1 (adapted node budget)."""

import numpy as np

from .netlist import Net, Netlist, Node, Pin


def generate(n: int, seed: int, scale: float | None = None, density: float = 0.45) -> Netlist:
    if n < 2 or not 0.05 <= density <= 0.85:
        raise ValueError("Require n>=2 and density in [0.05, 0.85]")
    rng = np.random.default_rng(seed)
    scale = float(np.exp(rng.uniform(np.log(0.05), np.log(1.6)))) if scale is None else scale
    if scale <= 0:
        raise ValueError("scale must be positive")
    # Recursive rectangular tiling guarantees feasible labels even for dense datasets.
    cells = [(0.0, 0.0, 1.0, 1.0)]
    while len(cells) < n:
        k = max(
            range(len(cells)),
            key=lambda i: (cells[i][2] - cells[i][0]) * (cells[i][3] - cells[i][1]),
        )
        x0, y0, x1, y1 = cells.pop(k)
        split_x = (x1 - x0) / (y1 - y0) > rng.uniform(0.75, 1.33)
        f = rng.uniform(0.35, 0.65)
        if split_x:
            m = x0 + f * (x1 - x0)
            cells.extend([(x0, y0, m, y1), (m, y0, x1, y1)])
        else:
            m = y0 + f * (y1 - y0)
            cells.extend([(x0, y0, x1, m), (x0, m, x1, y1)])
    rng.shuffle(cells)
    nodes, pins = [], []
    for i, (x0, y0, x1, y1) in enumerate(cells):
        shrink = np.sqrt(density)
        w, h = (x1 - x0) * shrink, (y1 - y0) * shrink
        x = rng.uniform(x0 + w / 2, x1 - w / 2)
        y = rng.uniform(y0 + h / 2, y1 - h / 2)
        nodes.append(Node(f"m{i}", w, h, x, y))
        count = int(np.clip(rng.pareto(2.0) + 2, 2, 10))
        pins.append(
            [Pin(i, rng.uniform(-w / 2, w / 2), rng.uniform(-h / 2, h / 2)) for _ in range(count)]
        )
    # Pin-pair sampling with distance-dependent probability; cap expected degree.
    nets = []
    multiplier = min(0.9, 6 / max(n * scale, 1))
    for i in range(n):
        for j in range(i + 1, n):
            a, b = pins[i][rng.integers(len(pins[i]))], pins[j][rng.integers(len(pins[j]))]
            pa = np.array([nodes[i].x + a.dx, nodes[i].y + a.dy])
            pb = np.array([nodes[j].x + b.dx, nodes[j].y + b.dy])
            if rng.random() < min(0.9, multiplier * np.exp(-np.abs(pa - pb).sum() / scale)):
                nets.append(Net([a, b], name=f"n{len(nets)}"))
    # Deliberately do not force connectivity: disconnected cases belong in evaluation.
    return Netlist(
        f"synth-{n}-{seed}",
        1,
        1,
        nodes,
        nets,
        metadata={
            "source": "synthetic-tiling",
            "seed": seed,
            "scale": scale,
            "density": density,
            "paper_exact_generator": False,
        },
    ).validate()
