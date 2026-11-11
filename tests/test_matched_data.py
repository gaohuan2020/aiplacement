import pytest
import torch

from ai_placement.diffusion import Denoiser, condition, potentials
from ai_placement.matched_data import generate_matched
from ai_placement.metrics import evaluate, hpwl


@pytest.mark.parametrize("n", [32, 64, 128])
def test_matched_density_ports_aspect_labels(n):
    g = generate_matched(n, 7, density=0.78, ports=8, aspect=2.5)
    assert len(g.nodes) == n
    assert g.fixed.sum() == 8
    assert g.width / g.height == pytest.approx(2.5)
    m = evaluate(g, g.positions)
    assert m["utilization"] == pytest.approx(0.78)
    assert m["legal"]
    assert max(net.weight for net in g.nets) > 1


def test_conditioning_v2_exposes_weights_geometry_and_mask():
    g = generate_matched(32, 8)
    a = condition(g, conditioning_v2=True)
    before = a.edge_attr[0, -1].item()
    g.nets[0].weight *= 4
    b = condition(g, conditioning_v2=True)
    assert a.x.shape == (32, 6)
    assert a.edge_attr.shape[-1] == 5
    assert b.edge_attr[0, -1].item() > before
    assert a.fixed.any()
    model = Denoiser(conditioning_v2=True)
    output = model(a.reference[None], torch.tensor([500]), a)
    assert output.shape == (1, 32, 2) and output.isfinite().all()


def test_rectangular_canvas_guidance_matches_physical_objective():
    g = generate_matched(32, 9, aspect=4)
    x = torch.tensor(
        g.positions * 2 / [g.width, g.height] - 1, dtype=torch.float32, requires_grad=True
    )
    _, wire = potentials(x, g, "cpu")
    assert float(wire.detach()) == pytest.approx(
        2 * hpwl(g, g.positions) / max(g.width, g.height), rel=1e-5
    )
    wire.backward()
    assert torch.isfinite(x.grad).all()


def test_guidance_never_moves_fixed_ports_in_inner_steps(tmp_path, monkeypatch):
    import ai_placement.diffusion as diffusion

    g = generate_matched(32, 12, ports=4)
    model = Denoiser(conditioning_v2=True)
    path = tmp_path / "mask.pt"
    torch.save(
        {
            "format": "ai-placement-v1",
            "model_config": model.config,
            "trained_steps": 1,
            "model": model.state_dict(),
        },
        path,
    )
    expected = condition(g, conditioning_v2=True).reference[g.fixed]
    original = diffusion.potentials
    calls = []

    def checked(x, graph, device, cached=None):
        torch.testing.assert_close(x[g.fixed], expected)
        calls.append(True)
        return original(x, graph, device, cached)

    monkeypatch.setattr(diffusion, "potentials", checked)
    sampler = diffusion.Sampler(path, steps=2, guidance="joint", device="cpu")
    xy = sampler(g, 0)
    assert len(calls) == 3
    torch.testing.assert_close(torch.tensor(xy[g.fixed]), torch.tensor(g.positions[g.fixed]))
