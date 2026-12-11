"""Focused contracts for periodic root-sample training."""

import pytest

from ai_placement.diffusion import _root_training_sample, _root_update, _training_samples


def test_root_update_counts_at_9500_and_30000_steps():
    assert sum(_root_update(step, 500) for step in range(1, 9_501)) == 19
    assert sum(_root_update(step, 500) for step in range(1, 30_001)) == 60
    assert sum(_root_update(step, 500) for step in range(9_501, 30_001)) == 41
    assert not any(_root_update(step, 0) for step in range(1, 100))


def test_training_pool_excludes_diagnostic_copies():
    samples = [
        {"path": "root-train", "split": "train", "root": True},
        {"path": "nonroot-train", "split": "train", "root": False},
        {"path": "root-diagnostic", "split": "val", "root": True, "diagnostic": True},
        {"path": "train-diagnostic", "split": "train", "root": False, "diagnostic": True},
    ]
    train = _training_samples(samples)
    assert [r["path"] for r in train] == ["root-train", "nonroot-train"]
    assert _root_training_sample(train)["path"] == "root-train"


def test_root_training_sample_is_optional_and_unique():
    assert _root_training_sample([{"path": "a", "root": False}]) is None
    with pytest.raises(ValueError, match="at most one root"):
        _root_training_sample(
            [{"path": "a", "root": True}, {"path": "b", "root": True}]
        )
