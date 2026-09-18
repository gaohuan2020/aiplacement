from __future__ import annotations

import torch


def pairwise_overlap(pos: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    delta = torch.abs(pos[:, None, :] - pos[None, :, :])
    extent = (size[:, None, :] + size[None, :, :]) / 2
    overlap_xy = torch.relu(extent - delta)
    area = overlap_xy[..., 0] * overlap_xy[..., 1]
    return torch.triu(area, diagonal=1)


def overlap_area(pos: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    return pairwise_overlap(pos, size).sum()


def boundary_penalty(pos: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    lower_violation = torch.relu(-1 - (pos - size / 2))
    upper_violation = torch.relu((pos + size / 2) - 1)
    return (lower_violation.square() + upper_violation.square()).sum()


def hpwl_proxy(
    pos: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor | None = None
) -> torch.Tensor:
    source, target = edge_index
    keep = source < target
    source, target = source[keep], target[keep]
    source_pos, target_pos = pos[source], pos[target]
    if edge_attr is not None:
        attr = edge_attr[keep]
        source_pos = source_pos + attr[:, :2]
        target_pos = target_pos + attr[:, 2:]
    return torch.abs(source_pos - target_pos).sum()


def legality(pos: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    total_area = (size[:, 0] * size[:, 1]).sum().clamp_min(1e-8)
    invalid = overlap_area(pos, size)
    # This smooth proxy agrees with 1 for legal layouts and decreases with overlap.
    return (1 - invalid / total_area).clamp(0, 1)

