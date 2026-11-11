import torch

from src.flow import flow_matching_loss, make_flow_batch, sample_ode


def test_flow_endpoints_and_port_mask() -> None:
    target = torch.tensor([[[1.0, -1.0], [0.25, 0.5]]])
    mask = torch.ones(1, 2, dtype=torch.bool)
    is_port = torch.tensor([[False, True]])
    noise = torch.zeros_like(target)
    x_t, velocity, _ = make_flow_batch(
        target, mask, is_port, time=torch.tensor([0.0]), noise=noise
    )
    assert torch.equal(x_t[:, 0], noise[:, 0])
    assert torch.equal(x_t[:, 1], target[:, 1])
    assert torch.equal(velocity[:, 1], torch.zeros_like(velocity[:, 1]))
    assert float(flow_matching_loss(velocity, velocity, mask, is_port)) == 0


def test_ode_solver_constant_velocity() -> None:
    initial = torch.zeros(1, 3, 2)

    def velocity(state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(state)

    result = sample_ode(velocity, initial, steps=10, method="heun")
    assert torch.allclose(result, torch.ones_like(initial), atol=1e-6)

