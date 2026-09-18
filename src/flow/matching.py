from __future__ import annotations

import torch


def make_flow_batch(
    target: torch.Tensor,
    mask: torch.Tensor,
    is_port: torch.Tensor,
    time: torch.Tensor | None = None,
    noise: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = target.shape[0]
    if time is None:
        time = torch.rand(batch_size, device=target.device, dtype=target.dtype)
    if noise is None:
        noise = torch.randn_like(target)
    movable = mask & ~is_port
    # Fixed ports remain at their conditioned target position along the full path.
    noise = torch.where(movable[..., None], noise, target)
    x_t = (1 - time[:, None, None]) * noise + time[:, None, None] * target
    target_velocity = target - noise
    target_velocity = target_velocity * movable[..., None]
    return x_t, target_velocity, time


def flow_matching_loss(
    prediction: torch.Tensor,
    target_velocity: torch.Tensor,
    mask: torch.Tensor,
    is_port: torch.Tensor,
) -> torch.Tensor:
    movable = mask & ~is_port
    squared_error = (prediction - target_velocity).square().sum(dim=-1)
    return squared_error[movable].mean()

