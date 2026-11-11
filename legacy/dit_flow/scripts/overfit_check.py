from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from scripts.train import model_call, move_batch
from src.data import PlacementDataset, collate_graphs
from src.flow import flow_matching_loss, make_flow_batch
from src.models import GraphDiT, GraphDiTConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic small-batch overfit check")
    parser.add_argument("--data-root", default="outputs/dataset")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--output", default="outputs/runs/overfit_check.json")
    args = parser.parse_args()
    torch.manual_seed(61)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = PlacementDataset(args.data_root, "train")
    batch = move_batch(collate_graphs([dataset[i] for i in range(args.samples)]), device)
    fixed_time = torch.linspace(0.05, 0.95, args.samples, device=device)
    generator = torch.Generator(device=device).manual_seed(62)
    fixed_noise = torch.randn(batch["pos"].shape, device=device, generator=generator)
    x_t, target_velocity, time = make_flow_batch(
        batch["pos"],
        batch["mask"],
        batch["is_port"],
        time=fixed_time,
        noise=fixed_noise,
    )
    model = GraphDiT(
        GraphDiTConfig(hidden_dim=128, depth=3, heads=4, graph_layers=2, fourier_dim=32)
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
    losses = []
    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        prediction = model_call(model, batch, x_t, time)
        loss = flow_matching_loss(
            prediction, target_velocity, batch["mask"], batch["is_port"]
        )
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    result = {
        "samples": args.samples,
        "steps": args.steps,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "reduction": losses[-1] / losses[0],
        "device": str(device),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))
    if result["reduction"] >= 0.1:
        raise RuntimeError("overfit check did not reduce loss by at least 90%")


if __name__ == "__main__":
    main()

