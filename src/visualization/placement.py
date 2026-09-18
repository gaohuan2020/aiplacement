from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from torch_geometric.data import Data


def _draw(
    axis: plt.Axes,
    pos: np.ndarray,
    size: np.ndarray,
    is_port: np.ndarray,
    edge_index: np.ndarray | None,
    title: str,
) -> None:
    axis.set_xlim(-1.05, 1.05)
    axis.set_ylim(-1.05, 1.05)
    axis.set_aspect("equal")
    axis.set_title(title)
    axis.set_xlabel("normalized x")
    axis.set_ylabel("normalized y")
    for center, dimensions, port in zip(pos, size, is_port):
        lower_left = center - dimensions / 2
        color = "tab:orange" if port else "tab:blue"
        axis.add_patch(
            Rectangle(lower_left, dimensions[0], dimensions[1], color=color, alpha=0.65)
        )
    if edge_index is not None:
        source, target = edge_index
        keep = source < target
        for i, j in zip(source[keep], target[keep]):
            axis.plot(
                [pos[i, 0], pos[j, 0]],
                [pos[i, 1], pos[j, 1]],
                color="0.25",
                alpha=0.08,
                linewidth=0.4,
            )


def plot_placement(
    graph: Data,
    output_path: str | Path,
    pos: torch.Tensor | np.ndarray | None = None,
    title: str = "Synthetic placement",
    show_edges: bool = True,
) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    coordinates = graph.pos if pos is None else pos
    coordinates = torch.as_tensor(coordinates).detach().cpu().numpy()
    figure, axis = plt.subplots(figsize=(7, 7), constrained_layout=True)
    _draw(
        axis,
        coordinates,
        graph.node_size.cpu().numpy(),
        graph.is_port.cpu().numpy(),
        graph.edge_index.cpu().numpy() if show_edges else None,
        title,
    )
    figure.savefig(output, dpi=160)
    plt.close(figure)


def plot_trajectory(
    graph: Data,
    trajectory: list[torch.Tensor],
    target: torch.Tensor,
    output_path: str | Path,
) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    indices = sorted(set([0, len(trajectory) // 3, 2 * len(trajectory) // 3, len(trajectory) - 1]))
    panels = [trajectory[index] for index in indices] + [target]
    titles = [f"ODE step {index}" for index in indices] + ["Target"]
    figure, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4), constrained_layout=True)
    for axis, coordinates, title in zip(axes, panels, titles):
        _draw(
            axis,
            coordinates.detach().cpu().numpy(),
            graph.node_size.cpu().numpy(),
            graph.is_port.cpu().numpy(),
            None,
            title,
        )
    figure.savefig(output, dpi=150)
    plt.close(figure)

