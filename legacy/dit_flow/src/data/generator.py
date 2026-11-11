from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data


@dataclass(frozen=True)
class GeneratorConfig:
    num_samples: int = 1000
    splits: tuple[int, int, int] = (800, 100, 100)
    min_nodes: int = 32
    max_nodes: int = 128
    density_low: float = 0.75
    density_high: float = 0.90
    aspect_low: float = 0.25
    aspect_high: float = 1.0
    size_scale: float = 0.08
    size_min: float = 0.02
    size_max: float = 0.35
    scale_low: float = 0.05
    scale_high: float = 1.6
    max_edge_probability: float = 0.9
    edge_multiplier: float = 0.0212
    edge_exponent: float = -1.42
    seed: int = 61

    def validate(self) -> None:
        if sum(self.splits) != self.num_samples:
            raise ValueError("splits must add up to num_samples")
        if not 0 < self.density_low <= self.density_high < 1:
            raise ValueError("density must be in (0, 1)")
        if self.min_nodes < 2 or self.min_nodes > self.max_nodes:
            raise ValueError("invalid node range")


def _split_canvas(rng: np.random.Generator, count: int) -> np.ndarray:
    """Create non-overlapping cells with randomized guillotine partitioning."""
    cells = [(-1.0, -1.0, 2.0, 2.0)]
    while len(cells) < count:
        areas = np.asarray([w * h for _, _, w, h in cells])
        top = np.argpartition(areas, -min(8, len(cells)))[-min(8, len(cells)) :]
        idx = int(rng.choice(top))
        x, y, w, h = cells.pop(idx)
        ratio = float(rng.uniform(0.38, 0.62))
        split_x = (w >= h and rng.random() < 0.8) or rng.random() < 0.2
        if split_x:
            cells.extend([(x, y, w * ratio, h), (x + w * ratio, y, w * (1 - ratio), h)])
        else:
            cells.extend([(x, y, w, h * ratio), (x, y + h * ratio, w, h * (1 - ratio))])
    return np.asarray(cells, dtype=np.float32)


def _make_legal_rectangles(
    rng: np.random.Generator, count: int, target_density: float
) -> tuple[np.ndarray, np.ndarray]:
    cells = _split_canvas(rng, count)
    # A common shrink factor makes the total occupied area exactly target_density.
    shrink = math.sqrt(target_density)
    sizes = cells[:, 2:4] * shrink
    slack = cells[:, 2:4] - sizes
    offset = rng.uniform(0.05, 0.95, size=(count, 2)).astype(np.float32) * slack
    lower_left = cells[:, :2] + offset
    centers = lower_left + sizes / 2
    order = rng.permutation(count)
    return centers[order].astype(np.float32), sizes[order].astype(np.float32)


def _make_edges(
    rng: np.random.Generator,
    pos: np.ndarray,
    size: np.ndarray,
    scale: float,
    cfg: GeneratorConfig,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(pos)
    delta = np.abs(pos[:, None, :] - pos[None, :, :]).sum(axis=-1)
    gamma = cfg.edge_multiplier * scale**cfg.edge_exponent
    probability = np.minimum(cfg.max_edge_probability, gamma * np.exp(-delta / scale))
    sampled = rng.random((n, n)) < probability
    sampled = np.triu(sampled, 1)

    # Connect every node to its nearest neighbor to avoid isolated graph tokens.
    nearest = np.argmin(delta + np.eye(n, dtype=np.float32) * 1e9, axis=1)
    sampled[np.minimum(np.arange(n), nearest), np.maximum(np.arange(n), nearest)] = True
    source, target = np.nonzero(sampled)

    src_pin = rng.uniform(-0.5, 0.5, size=(len(source), 2)).astype(np.float32) * size[source]
    dst_pin = rng.uniform(-0.5, 0.5, size=(len(source), 2)).astype(np.float32) * size[target]
    edge_attr = np.concatenate([src_pin, dst_pin], axis=1)

    undirected_index = np.concatenate(
        [np.stack([source, target]), np.stack([target, source])], axis=1
    )
    reverse_attr = np.concatenate([dst_pin, src_pin], axis=1)
    undirected_attr = np.concatenate([edge_attr, reverse_attr], axis=0)
    return undirected_index.astype(np.int64), undirected_attr.astype(np.float32)


def generate_sample(cfg: GeneratorConfig, index: int) -> Data:
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, index]))
    n = int(rng.integers(cfg.min_nodes, cfg.max_nodes + 1))
    target_density = float(rng.uniform(cfg.density_low, cfg.density_high))
    scale = float(np.exp(rng.uniform(np.log(cfg.scale_low), np.log(cfg.scale_high))))
    pos, size = _make_legal_rectangles(rng, n, target_density)
    edge_index, edge_attr = _make_edges(rng, pos, size, scale, cfg)

    return Data(
        pos=torch.from_numpy(pos),
        node_size=torch.from_numpy(size),
        edge_index=torch.from_numpy(edge_index),
        edge_attr=torch.from_numpy(edge_attr),
        is_port=torch.zeros(n, dtype=torch.bool),
        sample_id=torch.tensor(index, dtype=torch.long),
        scale=torch.tensor(scale, dtype=torch.float32),
        target_density=torch.tensor(target_density, dtype=torch.float32),
    )


def _sample_features(samples: list[Data]) -> dict[str, np.ndarray]:
    """Latent factors that define the distribution of a split."""
    return {
        "nodes": np.asarray([sample.num_nodes for sample in samples], dtype=np.float64),
        "edges": np.asarray(
            [sample.edge_index.shape[1] // 2 for sample in samples], dtype=np.float64
        ),
        "density": np.asarray(
            [
                float((sample.node_size[:, 0] * sample.node_size[:, 1]).sum()) / 4
                for sample in samples
            ],
            dtype=np.float64,
        ),
        "scale": np.asarray([float(sample.scale) for sample in samples], dtype=np.float64),
    }


def _sample_stats(samples: list[Data]) -> dict[str, float]:
    features = _sample_features(samples)
    stats: dict[str, float] = {"samples": len(samples)}
    for name, values in features.items():
        stats[f"{name}_min"] = float(values.min())
        stats[f"{name}_max"] = float(values.max())
        stats[f"{name}_mean"] = float(values.mean())
        stats[f"{name}_std"] = float(values.std())
    return stats


def _ks_statistic(left: np.ndarray, right: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov distance; 0 means identical distributions."""
    left_sorted = np.sort(left)
    right_sorted = np.sort(right)
    grid = np.concatenate([left_sorted, right_sorted])
    left_cdf = np.searchsorted(left_sorted, grid, side="right") / len(left_sorted)
    right_cdf = np.searchsorted(right_sorted, grid, side="right") / len(right_sorted)
    return float(np.max(np.abs(left_cdf - right_cdf)))


def split_consistency(split_map: dict[str, list[Data]]) -> dict[str, dict[str, float]]:
    """KS distance per latent factor between the training split and every other split."""
    features = {name: _sample_features(samples) for name, samples in split_map.items()}
    reference = features["train"]
    report: dict[str, dict[str, float]] = {}
    for name, split_features in features.items():
        if name == "train":
            continue
        distances = {
            key: _ks_statistic(reference[key], values) for key, values in split_features.items()
        }
        distances["max_ks"] = max(distances.values())
        report[f"train_vs_{name}"] = distances
    return report


def _rank_features(samples: list[Data]) -> np.ndarray:
    """Stack latent factors as normalized ranks so every factor gets equal weight."""
    columns = []
    for values in _sample_features(samples).values():
        order = np.argsort(values, kind="stable")
        ranks = np.empty(len(values), dtype=np.float64)
        ranks[order] = np.arange(len(values), dtype=np.float64)
        columns.append(ranks / max(len(values) - 1, 1))
    return np.stack(columns, axis=1)


def _homogeneous_blocks(features: np.ndarray, block_size: int) -> list[np.ndarray]:
    """Recursively halve the sample set along its widest factor, k-d tree style.

    Leaves end up tight in every factor at once, so any assignment of a leaf's
    members to train/val/test keeps the splits distribution-matched.
    """
    leaves: list[np.ndarray] = []
    stack = [np.arange(len(features), dtype=np.int64)]
    while stack:
        current = stack.pop()
        if len(current) <= block_size:
            leaves.append(current)
            continue
        values = features[current]
        axis = int(np.argmax(values.max(axis=0) - values.min(axis=0)))
        order = current[np.argsort(values[:, axis], kind="stable")]
        cut = max(len(order) // 2 // block_size, 1) * block_size
        stack.append(order[:cut])
        stack.append(order[cut:])
    return leaves


def _stratified_split(
    samples: list[Data], splits: tuple[int, int, int], seed: int
) -> tuple[list[Data], list[Data], list[Data]]:
    """Interleave similar graphs across splits so train/val/test match in distribution."""
    rng = np.random.default_rng(seed + 17_001)
    targets = np.asarray(splits, dtype=np.int64)
    total = int(targets.sum())
    ratios = targets / total
    pattern_length = total // math.gcd(*splits)
    block_size = pattern_length if 2 <= pattern_length <= 64 else 32

    leaves = _homogeneous_blocks(_rank_features(samples), block_size)

    buckets: list[list[Data]] = [[], [], []]
    assigned = np.zeros(3, dtype=np.int64)
    placed = 0
    for leaf_index in rng.permutation(len(leaves)):
        leaf = leaves[int(leaf_index)]
        placed += len(leaf)
        # Largest-remainder quotas against the running total keep leaf drift from accumulating.
        wanted = np.clip(ratios * placed - assigned, 0.0, None)
        quota = np.floor(wanted).astype(np.int64)
        for index in np.argsort(quota - wanted)[: max(len(leaf) - int(quota.sum()), 0)]:
            quota[index] += 1
        while int(quota.sum()) > len(leaf):
            quota[int(np.argmax(quota))] -= 1
        labels = np.repeat(np.arange(3, dtype=np.int64), quota)
        rng.shuffle(labels)
        for index, label in zip(rng.permutation(leaf), labels):
            buckets[int(label)].append(samples[int(index)])
        assigned += quota
    # Repair any residual drift by moving from the largest surplus to the largest deficit.
    while True:
        surplus = [len(bucket) - int(target) for bucket, target in zip(buckets, targets)]
        if not any(surplus):
            break
        buckets[int(np.argmin(surplus))].append(buckets[int(np.argmax(surplus))].pop())
    for bucket in buckets:
        rng.shuffle(bucket)
    return buckets[0], buckets[1], buckets[2]


def generate_dataset(cfg: GeneratorConfig, output_dir: str | Path) -> dict[str, float]:
    cfg.validate()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    samples = [generate_sample(cfg, index) for index in range(cfg.num_samples)]
    train, val, test = _stratified_split(samples, cfg.splits, cfg.seed)
    split_map = {"train": train, "val": val, "test": test}
    for name, split_samples in split_map.items():
        torch.save(split_samples, output / f"{name}.pt")

    stats = _sample_stats(samples)
    split_stats = {name: _sample_stats(split_samples) for name, split_samples in split_map.items()}
    consistency = split_consistency(split_map)
    (output / "metadata.json").write_text(
        json.dumps(
            {
                "config": asdict(cfg),
                "stats": stats,
                "split_stats": split_stats,
                "split_consistency": consistency,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {**stats, "max_ks": max(row["max_ks"] for row in consistency.values())}

