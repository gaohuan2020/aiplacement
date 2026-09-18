from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch_geometric.data import Data

from src.metrics import legality


def _row(graph: Data) -> dict[str, float]:
    source, target = graph.edge_index
    keep = source < target
    edge_length = torch.abs(graph.pos[source[keep]] - graph.pos[target[keep]]).sum(dim=-1)
    density = (graph.node_size[:, 0] * graph.node_size[:, 1]).sum() / 4
    return {
        "sample_id": int(graph.sample_id),
        "nodes": graph.num_nodes,
        "edges": int(keep.sum()),
        "density": float(density),
        "scale": float(graph.scale),
        "mean_edge_length": float(edge_length.mean()),
        "mean_width": float(graph.node_size[:, 0].mean()),
        "mean_height": float(graph.node_size[:, 1].mean()),
        "legality": float(legality(graph.pos, graph.node_size)),
    }


def create_dataset_report(samples: list[Data], output_dir: str | Path) -> list[dict[str, float]]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = [_row(sample) for sample in samples]
    with (output / "sample_stats.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metrics = [
        ("nodes", "Nodes per graph"),
        ("edges", "Undirected edges per graph"),
        ("density", "Occupied canvas fraction"),
        ("scale", "Edge scale parameter"),
        ("mean_edge_length", "Mean L1 edge length"),
        ("legality", "Legality proxy"),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for axis, (key, title) in zip(axes.flat, metrics):
        axis.hist(np.asarray([row[key] for row in rows]), bins=24, color="tab:blue", alpha=0.8)
        axis.set_title(title)
        axis.set_xlabel(key.replace("_", " "))
        axis.set_ylabel("sample count")
    figure.savefig(output / "dataset_distributions.png", dpi=160)
    plt.close(figure)
    return rows


def create_split_comparison(
    split_map: dict[str, list[Data]], output_dir: str | Path
) -> dict[str, list[dict[str, float]]]:
    """Overlay per-split histograms so train/val/test distribution drift is visible."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    split_rows = {name: [_row(sample) for sample in samples] for name, samples in split_map.items()}

    metrics = [
        ("nodes", "Nodes per graph"),
        ("edges", "Undirected edges per graph"),
        ("density", "Occupied canvas fraction"),
        ("scale", "Edge scale parameter"),
        ("mean_edge_length", "Mean L1 edge length"),
        ("mean_width", "Mean block width"),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for axis, (key, title) in zip(axes.flat, metrics):
        values = {name: np.asarray([row[key] for row in rows]) for name, rows in split_rows.items()}
        edges = np.histogram_bin_edges(np.concatenate(list(values.values())), bins=24)
        for name, split_values in values.items():
            axis.hist(
                split_values,
                bins=edges,
                density=True,
                histtype="step",
                linewidth=1.8,
                label=f"{name} (n={len(split_values)})",
            )
        axis.set_title(title)
        axis.set_xlabel(key.replace("_", " "))
        axis.set_ylabel("density")
        axis.legend(fontsize=8)
    figure.savefig(output / "split_distributions.png", dpi=160)
    plt.close(figure)
    return split_rows

