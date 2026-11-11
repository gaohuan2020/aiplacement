from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data


class PlacementDataset(Dataset[Data]):
    def __init__(self, root: str | Path, split: str) -> None:
        path = Path(root) / f"{split}.pt"
        if not path.exists():
            raise FileNotFoundError(f"dataset split not found: {path}")
        self.samples: list[Data] = torch.load(path, map_location="cpu", weights_only=False)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Data:
        return self.samples[index]


def collate_graphs(samples: list[Data]) -> dict[str, Any]:
    batch_size = len(samples)
    max_nodes = max(sample.num_nodes for sample in samples)
    pos = torch.zeros(batch_size, max_nodes, 2)
    size = torch.zeros_like(pos)
    mask = torch.zeros(batch_size, max_nodes, dtype=torch.bool)
    is_port = torch.zeros_like(mask)
    adjacency = torch.zeros(batch_size, max_nodes, max_nodes)
    edge_features = torch.zeros(batch_size, max_nodes, max_nodes, 4)
    sample_ids = torch.zeros(batch_size, dtype=torch.long)

    for batch_index, sample in enumerate(samples):
        n = sample.num_nodes
        pos[batch_index, :n] = sample.pos
        size[batch_index, :n] = sample.node_size
        mask[batch_index, :n] = True
        is_port[batch_index, :n] = sample.is_port
        source, target = sample.edge_index
        adjacency[batch_index, source, target] = 1
        edge_features[batch_index, source, target] = sample.edge_attr
        sample_ids[batch_index] = sample.sample_id

    return {
        "pos": pos,
        "size": size,
        "mask": mask,
        "is_port": is_port,
        "adjacency": adjacency,
        "edge_features": edge_features,
        "sample_id": sample_ids,
        "graphs": samples,
    }

