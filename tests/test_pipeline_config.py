"""Pipeline configuration: portability, precedence and fail-closed validation."""

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

MODULE = Path(__file__).resolve().parents[1] / "operations/run_corrected_pipeline.py"


def load_pipeline():
    spec = importlib.util.spec_from_file_location("run_corrected_pipeline", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def profile(**overrides):
    payload = {
        "candidate": "test-candidate",
        "experiment": "experiments/run",
        "checkpoint": "checkpoints/run",
        "graph": "datasets/graph.json.gz",
        "graph_sha": "0" * 64,
        "warm_start": "checkpoints/warm.pt",
        "hierarchy": "datasets/hierarchy",
        "ai_placement": "envs/bin/ai-placement",
        "python": "envs/bin/python",
        "trace_sha": "1" * 64,
        "expected_records": 3,
        "expected_samples": 6,
        "expected_splits": {"train": 4, "val": 1, "test": 1},
        "expected_unique_val": 1,
        "expected_root_train": 1,
        "baseline_hpwl": 1234,
        "seeds": [0, 1],
    }
    payload.update(overrides)
    return payload


def write_profile(path, payload):
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return path


def test_relative_paths_resolve_against_root(tmp_path):
    module = load_pipeline()
    path = write_profile(tmp_path / "profile.yaml", profile())
    config = module.Config.from_sources(path, {"root": str(tmp_path / "machine")})
    root = (tmp_path / "machine").resolve()
    assert config.root == root
    assert config.experiment == root / "experiments/run"
    assert config.checkpoint == root / "checkpoints/run"
    assert config.graph == root / "datasets/graph.json.gz"
    assert config.warm_start == root / "checkpoints/warm.pt"
    assert config.hierarchy == root / "datasets/hierarchy"
    assert config.dataset == root / "datasets/hierarchy/dataset"
    assert config.ai_placement == root / "envs/bin/ai-placement"
    assert config.python == root / "envs/bin/python"
    assert config.seeds == (0, 1)
    assert config.expected_splits == {"train": 4, "val": 1, "test": 1}
    # The repository-relative default must not depend on the machine root.
    assert config.repo == MODULE.parents[1]


def test_absolute_paths_ignore_root(tmp_path):
    module = load_pipeline()
    absolute = tmp_path / "elsewhere" / "graph.json.gz"
    path = write_profile(tmp_path / "profile.yaml", profile(graph=str(absolute)))
    config = module.Config.from_sources(path, {"root": str(tmp_path / "machine")})
    assert config.graph == absolute


def test_relative_repo_resolves_against_root(tmp_path):
    module = load_pipeline()
    path = write_profile(
        tmp_path / "profile.yaml", profile(repo="project/aiplacement")
    )
    config = module.Config.from_sources(path, {"root": str(tmp_path / "machine")})
    assert config.repo == (tmp_path / "machine" / "project/aiplacement").resolve()


def test_cli_beats_env_and_env_beats_profile(tmp_path, monkeypatch):
    module = load_pipeline()
    path = write_profile(tmp_path / "profile.yaml", profile(steps=5, device="cpu"))
    monkeypatch.setenv("RKT_STEPS", "7")
    monkeypatch.setenv("RKT_DEVICE", "cuda:1")
    from_env = module.Config.from_sources(path, {"root": str(tmp_path)})
    assert from_env.steps == 7
    assert from_env.device == "cuda:1"
    from_cli = module.Config.from_sources(
        path, {"root": str(tmp_path), "steps": 3, "device": "cpu"}
    )
    assert from_cli.steps == 3
    assert from_cli.device == "cpu"


def test_unknown_key_is_rejected(tmp_path):
    module = load_pipeline()
    path = write_profile(tmp_path / "profile.yaml", profile(machine_path="/tmp/x"))
    with pytest.raises(module.ConfigError, match="unknown pipeline config keys"):
        module.Config.from_sources(path, {"root": str(tmp_path)})


def test_missing_required_value_names_the_key(tmp_path):
    module = load_pipeline()
    payload = profile()
    payload.pop("warm_start")
    path = write_profile(tmp_path / "profile.yaml", payload)
    with pytest.raises(module.ConfigError, match="warm_start"):
        module.Config.from_sources(path, {"root": str(tmp_path)})


def test_missing_hierarchy_is_reported_by_key(tmp_path):
    module = load_pipeline()
    payload = profile()
    payload.pop("hierarchy")
    path = write_profile(tmp_path / "profile.yaml", payload)
    with pytest.raises(module.ConfigError, match="hierarchy"):
        module.Config.from_sources(path, {"root": str(tmp_path)})


def test_expected_splits_must_be_exact(tmp_path):
    module = load_pipeline()
    path = write_profile(
        tmp_path / "profile.yaml", profile(expected_splits={"train": 4, "val": 2})
    )
    with pytest.raises(module.ConfigError, match="expected_splits"):
        module.Config.from_sources(path, {"root": str(tmp_path)})


def test_missing_config_file_is_reported(tmp_path):
    module = load_pipeline()
    with pytest.raises(module.ConfigError, match="pipeline config not found"):
        module.Config.from_sources(tmp_path / "absent.yaml", {"root": str(tmp_path)})


def test_missing_input_reports_the_config_key(monkeypatch, tmp_path):
    module = load_pipeline()
    monkeypatch.setattr(module, "GRAPH", tmp_path / "absent.json.gz")
    with pytest.raises(RuntimeError, match="missing graph.*set 'graph'"):
        module.preflight()


def test_main_prints_resolved_config_and_rejects_bad_config(tmp_path, capsys):
    module = load_pipeline()
    path = write_profile(tmp_path / "profile.yaml", profile())
    assert module.main(["--config", str(path), "--root", str(tmp_path), "--print-config"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["candidate"] == "test-candidate"
    assert printed["experiment"] == str((tmp_path / "experiments/run").resolve())

    bad = write_profile(tmp_path / "bad.yaml", profile(unknown_key=1))
    assert module.main(["--config", str(bad), "--print-config"]) == 2
    assert "unknown pipeline config keys" in capsys.readouterr().err
