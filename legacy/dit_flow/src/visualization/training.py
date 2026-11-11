from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_training_curves(history: list[dict[str, float]], output_dir: str | Path) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    epochs = [row["epoch"] for row in history]
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="validation")
    axes[0].set_title("Flow matching loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("MSE")
    axes[0].legend()
    axes[1].plot(epochs, [row["sample_legality"] for row in history], label="legality")
    axes[1].plot(epochs, [row["sample_hpwl_ratio"] for row in history], label="HPWL ratio")
    axes[1].set_title("Fixed validation sample")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("metric value")
    axes[1].legend()
    figure.savefig(output / "training_curves.png", dpi=160)
    plt.close(figure)

