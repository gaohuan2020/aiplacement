"""Focused regression: the evaluation report consumes the Phase-1 payloads."""

import importlib.util
import json
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "operations/run_corrected_pipeline.py"


def load_pipeline():
    spec = importlib.util.spec_from_file_location("run_corrected_pipeline", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PREFLIGHT = {
    "device": "cuda",
    "device_plan": {
        "requested": "cuda:2",
        "cli_device": "cuda",
        "cuda_visible_devices": "2",
        "physical_index": 2,
        "torch": {"name": "NVIDIA A800 80GB PCIe", "uuid": "ee8de9f3-1b6c-022c-2d08-7f35dec2ad57"},
        "target": {"index": 2, "uuid": "ee8de9f3-1b6c-022c-2d08-7f35dec2ad57"},
    },
    "device_reason": "explicit cuda:2 -> CUDA_VISIBLE_DEVICES=2, logical cuda on GPU 2",
    "warm_start": {
        "path": "/data/fengliyu/AI_Placement/checkpoints/rockettile-corrected-20261202/latest.pt",
        "sha256": "3f916b34f316c06f4970dea2d27bc9f9c25a5ff67ee0950c44a96f88d39403ac",
        "role": "warm-start; optimizer and RNG start fresh",
    },
    "dataset": {"unique_val": 161},
    "cpu": {"threads_training": 8, "workers_inference": 12},
}

HIERARCHY = {
    "selected": "phase1-1530",
    "candidate": {
        "id": "phase1-1530",
        "trace": "/data/fengliyu/AI_Placement/datasets/rockettile-phase1-1530-20261207/trace.json.gz",
        "records": 1530,
        "levels": 4,
        "budget": 128,
        "context_nodes": 8,
        "max_groups": 120,
        "max_group_cells": 1031,
        "graphs_by_depth": {"0": 1, "1": 120, "2": 631, "3": 778},
        "mean_cut_net_weight_fraction": 0.0742,
        "leaf_coverage": {"unique_leaves": 66116, "duplicates": 0, "missing_movable": 0},
    },
    "l4_l6_generation": "bypassed",
}

AUDIT = {
    "samples": 2683,
    "records": 1530,
    "copies": 2,
    "splits": {"train": 2020, "val": 301, "test": 362},
    "splits_disjoint": True,
    "loadable": True,
    "budget_ok": True,
    "coverage_ok": True,
    "targets": 114795,
    "targets_out_of_frame": 0,
    "targets_out_of_frame_fraction": 0.0,
    "targets_clipped": 0,
    "max_target_deviation": 0.0,
}

SELECTION = {
    "checkpoint": "/data/fengliyu/AI_Placement/checkpoints/rockettile-phase1-1530-20261207/best-denoising.pt",
    "step": 12500,
    "val_loss": 0.31,
    "first_val_loss": 0.42,
    "final_val_loss": 0.32,
    "validations": 25,
    "trained_steps": 30000,
    "root_updates": 60,
    "note": "selected on held-out denoising loss; end-to-end HPWL decides the claim",
}

INFERENCE = {
    "corrected-seed0": {
        "checkpoint": "best-denoising.pt",
        "seed": 0,
        "movable_placed": 66116,
        "missing": 0,
        "duplicated": 0,
        "fixed_untouched": True,
    }
}

EVALUATION = {
    "baseline_hpwl": 9201567447,
    "by_tag": {
        "corrected": {
            "mean": 8100000000.0,
            "median": 8090000000.0,
            "stdev": 10000000.0,
            "best": 8080000000.0,
            "worst": 8120000000.0,
            "vs_baseline_ratio": 0.88,
        }
    },
    "best_tag": "corrected",
    "improved": True,
}

LEGAL = {
    "corrected-seed0": {
        "legalized_hpwl": 8100000000,
        "pre_legalization_hpwl": 8050000000,
        "legal": True,
        "mode": "strict",
        "site_checked": True,
        "core_checked": True,
        "site_misaligned": 0,
        "core_violations": 0,
        "packing": {},
        "verification": {
            "legal": True,
            "site_checked": True,
            "core_checked": True,
            "site_misaligned": 0,
            "core_violations": 0,
        },
    }
}


def test_report_uses_phase1_hierarchy_and_device(tmp_path, monkeypatch):
    module = load_pipeline()
    monkeypatch.setattr(module, "EXP", tmp_path)
    for name, payload in {
        "preflight.json": PREFLIGHT,
        "hierarchy-comparison.json": HIERARCHY,
        "dataset-audit.json": AUDIT,
        "checkpoint-selection.json": SELECTION,
        "inference-summary.json": INFERENCE,
    }.items():
        (tmp_path / name).write_text(json.dumps(payload))

    module.write_report(EVALUATION, LEGAL)
    text = (tmp_path / "REPORT.md").read_text()

    assert "phase1-1530" in text
    assert "| 2 | 631 |" in text
    assert "66116 unique, 0 duplicated, 0 missing movable" in text
    assert "CUDA_VISIBLE_DEVICES=2" in text
    assert "Requested `RKT_DEVICE=cuda:2`" in text
    assert "NVIDIA A800 80GB PCIe" in text
    assert "New optimizer updates: 30000" in text
    assert "root updates: 60" in text
    assert "9,201,567,447 dbu" in text
    assert "| corrected-seed0 | strict | True | True | True | 0 | 0 | 8,100,000,000 | 8,050,000,000 |" in text
    assert "| corrected-seed0 | 66116 | 0 | 0 | True |" in text

    # Obsolete L4/L6 hierarchy rows, the wrong warm-start step count and the
    # CPU-fallback narrative must not return.
    assert "L4" not in text
    assert "L6" not in text
    assert "6,000-step" not in text
    assert "CPU fallback" not in text
    assert "bbox/cell-area" not in text
    assert "oracle" not in text.lower()


def test_report_device_section_handles_cpu(monkeypatch, tmp_path):
    module = load_pipeline()
    monkeypatch.setattr(module, "EXP", tmp_path)
    preflight = json.loads(json.dumps(PREFLIGHT))
    preflight["device"] = "cpu"
    preflight["device_plan"] = {
        "requested": "cpu",
        "cli_device": "cpu",
        "cuda_visible_devices": None,
        "physical_index": None,
    }
    preflight["device_reason"] = "RKT_DEVICE=cpu; no GPU requested"
    for name, payload in {
        "preflight.json": preflight,
        "hierarchy-comparison.json": HIERARCHY,
        "dataset-audit.json": AUDIT,
        "checkpoint-selection.json": SELECTION,
        "inference-summary.json": INFERENCE,
    }.items():
        (tmp_path / name).write_text(json.dumps(payload))

    module.write_report(EVALUATION, LEGAL)
    text = (tmp_path / "REPORT.md").read_text()
    assert "CPU-only run; no GPU requested" in text
    assert "CUDA_VISIBLE_DEVICES" not in text


def test_pipeline_legalize_command_invokes_strict_mode(tmp_path):
    module = load_pipeline()
    argv = module.legalize_argv(tmp_path / "source.npz", tmp_path / "placed.npz")
    assert str(argv[0]) == str(module.AI)
    assert argv[1] == "legalize-rows"
    assert "--strict" in argv
    assert str(argv[argv.index("--output") + 1]) == str(tmp_path / "placed.npz")


def test_legalization_record_requires_real_strict_checks():
    module = load_pipeline()
    strict = {
        "mode": "strict",
        "verification": {
            "legal": True,
            "site_checked": True,
            "core_checked": True,
            "site_misaligned": 0,
            "core_violations": 0,
        },
    }
    assert module.legalization_record(strict)["legal"] is True

    # A structural-only run reports legal=True from verify_rows, but the strict
    # record must refuse the claim because site/core were never checked.
    structural = {
        "mode": "default",
        "verification": {
            "legal": True,
            "site_checked": False,
            "core_checked": False,
            "site_misaligned": None,
            "core_violations": None,
        },
    }
    record = module.legalization_record(structural)
    assert record["legal"] is False
    assert record["site_checked"] is False and record["core_checked"] is False
    assert any("strict required" in problem for problem in record["problems"])
    assert any("site alignment not checked" in problem for problem in record["problems"])
    assert any("core bounds not checked" in problem for problem in record["problems"])

    violated = {
        "mode": "strict",
        "verification": {
            "legal": False,
            "site_checked": True,
            "core_checked": True,
            "site_misaligned": 3,
            "core_violations": 1,
        },
    }
    record = module.legalization_record(violated)
    assert record["legal"] is False
    assert any("site_misaligned=3" in problem for problem in record["problems"])
    assert any("core_violations=1" in problem for problem in record["problems"])


def test_report_never_claims_legal_when_site_and_core_were_skipped(tmp_path, monkeypatch):
    module = load_pipeline()
    monkeypatch.setattr(module, "EXP", tmp_path)
    for name, payload in {
        "preflight.json": PREFLIGHT,
        "hierarchy-comparison.json": HIERARCHY,
        "dataset-audit.json": AUDIT,
        "checkpoint-selection.json": SELECTION,
        "inference-summary.json": INFERENCE,
    }.items():
        (tmp_path / name).write_text(json.dumps(payload))

    skipped = json.loads(json.dumps(LEGAL))
    skipped["corrected-seed0"].update(
        mode="default", site_checked=False, core_checked=False,
        site_misaligned=None, core_violations=None,
    )
    skipped["corrected-seed0"]["verification"] = {
        "legal": True, "site_checked": False, "core_checked": False,
        "site_misaligned": None, "core_violations": None,
    }
    module.write_report(EVALUATION, skipped)
    text = (tmp_path / "REPORT.md").read_text()
    assert "| corrected-seed0 | default | False | False | False | n/a | n/a |" in text
    assert "| corrected-seed0 | default | True |" not in text


class _NoRerun:
    def run(self, *args, **kwargs):
        raise AssertionError("an existing legalization artifact must never be re-legalized")


def _write_legalize_artifacts(root, mode, verification):
    placement = root / "placement"
    placement.mkdir()
    for tag in ("corrected", "warmstart"):
        for seed in range(3):
            stem = f"{tag}-seed{seed}"
            (placement / f"{stem}.npz").write_bytes(b"")
            (placement / f"{stem}.json").write_text(
                json.dumps(
                    {
                        "mode": mode,
                        "legalized_hpwl": 1,
                        "pre_legalization_hpwl": 2,
                        "verification": verification,
                        "packing": {},
                    }
                )
            )


def test_stage_legalize_accepts_only_strict_artifacts(tmp_path, monkeypatch):
    module = load_pipeline()
    monkeypatch.setattr(module, "EXP", tmp_path)
    _write_legalize_artifacts(
        tmp_path,
        "strict",
        {
            "legal": True,
            "site_checked": True,
            "core_checked": True,
            "site_misaligned": 0,
            "core_violations": 0,
        },
    )
    assert module.stage_legalize(_NoRerun()) == {"placements": 6, "mode": "strict"}
    summary = json.loads((tmp_path / "legalization-summary.json").read_text())
    assert all(entry["legal"] and entry["mode"] == "strict" for entry in summary.values())


def test_stage_legalize_fails_closed_on_structural_only_artifacts(tmp_path, monkeypatch):
    module = load_pipeline()
    monkeypatch.setattr(module, "EXP", tmp_path)
    _write_legalize_artifacts(
        tmp_path,
        "default",
        {
            "legal": True,
            "site_checked": False,
            "core_checked": False,
            "site_misaligned": None,
            "core_violations": None,
        },
    )
    with pytest.raises(RuntimeError, match="strict legalization failed"):
        module.stage_legalize(_NoRerun())
    summary = json.loads((tmp_path / "legalization-summary.json").read_text())
    assert all(not entry["legal"] for entry in summary.values())
    assert all(entry["site_checked"] is False for entry in summary.values())
