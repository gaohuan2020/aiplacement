from pathlib import Path

import numpy as np
import pytest
import torch

from ai_placement.diffusion import Denoiser, Sampler, condition, cosine_schedule, potentials
from ai_placement.experiments import make_dataset
from ai_placement.netlist import Netlist
from ai_placement.synthetic import generate


def test_requested_gpu_never_silently_falls_back_to_cpu(tmp_path, monkeypatch):
    from ai_placement.diffusion import train

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA training requested"):
        train(tmp_path / "missing", tmp_path / "out", device="cuda", steps=1)


def test_dataset_splits_do_not_leak(tmp_path):
    make_dataset(tmp_path, counts=[8, 12], train_count=2, val_count=1, test_count=1)
    import json

    m = json.loads((tmp_path / "manifest.json").read_text())
    assert len(m["samples"]) == 8
    hashes = [r["fingerprint"] for r in m["samples"]]
    assert len(set(hashes)) == len(hashes)
    for r in m["samples"]:
        assert Netlist.load(tmp_path / r["path"]).fingerprint() == r["fingerprint"]


def test_schedule_and_differentiable_pin_hpwl():
    a = cosine_schedule()
    assert len(a) == 1000 and torch.all(a[:-1] > a[1:])
    assert 0 < a[-1] < a[0] < 1
    g = generate(8, 5)
    x = torch.tensor(g.positions * 2 - 1, dtype=torch.float32, requires_grad=True)
    leg, wire = potentials(x, g, "cpu")
    from ai_placement.metrics import hpwl

    assert float(wire.detach()) == pytest.approx(2 * hpwl(g, g.positions), rel=1e-5)
    (leg + wire).backward()
    assert x.grad.isfinite().all()


def test_official_backbone_shapes_and_strict_checkpoint(tmp_path):
    if not Path("vendor/chipdiffusion/diffusion").exists():
        pytest.skip("fetch author source first")
    torch.set_num_threads(2)
    model = Denoiser()
    assert sum(p.numel() for p in model.parameters()) == 233410
    g = generate(8, 2)
    c = condition(g)
    out = model(c.reference[None], torch.tensor([50]), c)
    assert out.shape == (1, 8, 2)
    assert out.isfinite().all()
    payload = {
        "format": "ai-placement-v1",
        "model_config": model.config,
        "trained_steps": 1,
        "model": model.state_dict(),
    }
    torch.save(payload, tmp_path / "ok.pt")
    sampler = Sampler(tmp_path / "ok.pt", steps=2, guidance="none", device="cpu")
    assert np.isfinite(sampler(g, 0)).all()
    payload["model"].pop(next(iter(payload["model"])))
    torch.save(payload, tmp_path / "bad.pt")
    with pytest.raises(RuntimeError):
        Sampler(tmp_path / "bad.pt", device="cpu")


def test_resume_restores_optimizer_and_random_state(tmp_path):
    if not Path("vendor/chipdiffusion/diffusion").exists():
        pytest.skip("fetch author source first")
    from ai_placement.diffusion import train

    make_dataset(tmp_path / "data", counts=[8], train_count=2, val_count=1, test_count=0)
    train(tmp_path / "data", tmp_path / "whole", steps=4, batch_size=2, device="cpu")
    train(tmp_path / "data", tmp_path / "part", steps=2, batch_size=2, device="cpu")
    train(
        tmp_path / "data",
        tmp_path / "resumed",
        steps=2,
        batch_size=2,
        device="cpu",
        resume=tmp_path / "part/latest.pt",
    )
    whole = torch.load(tmp_path / "whole/latest.pt", weights_only=True)
    resumed = torch.load(tmp_path / "resumed/latest.pt", weights_only=True)
    assert resumed["trained_steps"] == 4
    for name in whole["model"]:
        torch.testing.assert_close(whole["model"][name], resumed["model"][name], rtol=0, atol=0)


def test_interval_checkpoints_are_complete_and_loadable(tmp_path):
    if not Path("vendor/chipdiffusion/diffusion").exists():
        pytest.skip("fetch author source first")
    from ai_placement.diffusion import train

    make_dataset(tmp_path / "data", counts=[8], train_count=2, val_count=1, test_count=0)
    result = train(
        tmp_path / "data",
        tmp_path / "out",
        steps=4,
        batch_size=2,
        device="cpu",
        validation_every=2,
        checkpoint_every=2,
    )
    intervals = sorted((tmp_path / "out").glob("step-*.pt"))
    assert [p.name for p in intervals] == ["step-000002.pt", "step-000004.pt"]
    assert result["checkpoints"] == [str(p) for p in intervals]
    assert not (tmp_path / "out/step-000001.pt").exists()

    payload = torch.load(intervals[0], weights_only=True)
    assert payload["trained_steps"] == 2
    assert payload["training_config"]["checkpoint_every"] == 2
    assert payload["initialization"]["method"] == "random"
    assert len(payload["initialization"]["initial_parameters_sha256"]) == 64
    assert payload["optimizer"]["state"] and payload["dataset_manifest"]["samples"]
    latest = torch.load(tmp_path / "out/latest.pt", weights_only=True)
    final = torch.load(intervals[-1], weights_only=True)
    assert final["trained_steps"] == latest["trained_steps"] == 4
    for name in latest["model"]:
        torch.testing.assert_close(final["model"][name], latest["model"][name], rtol=0, atol=0)


def test_checkpoint_every_zero_keeps_no_interval_files(tmp_path):
    if not Path("vendor/chipdiffusion/diffusion").exists():
        pytest.skip("fetch author source first")
    from ai_placement.diffusion import train

    make_dataset(tmp_path / "data", counts=[8], train_count=2, val_count=1, test_count=0)
    result = train(
        tmp_path / "data",
        tmp_path / "out",
        steps=2,
        batch_size=2,
        device="cpu",
        validation_every=1,
    )
    assert result["checkpoints"] == []
    assert not list((tmp_path / "out").glob("step-*.pt"))
    assert (tmp_path / "out/latest.pt").is_file()
    assert (tmp_path / "out/best-denoising.pt").is_file()
