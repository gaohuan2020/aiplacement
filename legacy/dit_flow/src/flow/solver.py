from __future__ import annotations

from collections.abc import Callable

import torch


@torch.no_grad()
def sample_ode(
    velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    initial: torch.Tensor,
    steps: int = 50,
    method: str = "heun",
    fixed_values: torch.Tensor | None = None,
    fixed_mask: torch.Tensor | None = None,
    return_trajectory: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
    if steps <= 0:
        raise ValueError("steps must be positive")
    if method not in {"euler", "heun"}:
        raise ValueError(f"unknown solver: {method}")

    state = initial.clone()
    trajectory = [state.detach().cpu()]
    dt = 1.0 / steps
    batch_size = state.shape[0]
    for step in range(steps):
        time = torch.full(
            (batch_size,), step / steps, device=state.device, dtype=state.dtype
        )
        velocity = velocity_fn(state, time)
        if method == "euler":
            next_state = state + dt * velocity
        else:
            proposal = state + dt * velocity
            next_time = torch.full_like(time, (step + 1) / steps)
            next_velocity = velocity_fn(proposal, next_time)
            next_state = state + 0.5 * dt * (velocity + next_velocity)
        if fixed_values is not None and fixed_mask is not None:
            next_state = torch.where(fixed_mask[..., None], fixed_values, next_state)
        state = next_state
        if return_trajectory:
            trajectory.append(state.detach().cpu())
    if return_trajectory:
        return state, trajectory
    return state

