from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from scripts.train import model_call, move_batch
from src.data import PlacementDataset, collate_graphs
from src.flow import flow_matching_loss, make_flow_batch, sample_ode
from src.metrics import boundary_penalty, hpwl_proxy, legality, overlap_area
from src.models import GraphDiT, GraphDiTConfig


@torch.no_grad()
def evaluate_split(
    model: GraphDiT,
    loader: DataLoader,
    device: torch.device,
    steps: int,
    solver: str,
    seed: int,
) -> dict[str, float]:
    losses: list[float] = []
    rows: list[dict[str, float]] = []
    for batch_index, raw_batch in enumerate(loader):
        batch = move_batch(raw_batch, device)
        # Fixed noise and timesteps per batch index keep the comparison across splits paired.
        generator = torch.Generator(device=device).manual_seed(seed + batch_index)
        shape = batch["pos"].shape
        x_t, target_velocity, time = make_flow_batch(
            batch["pos"],
            batch["mask"],
            batch["is_port"],
            time=torch.rand(shape[0], generator=generator, device=device),
            noise=torch.randn(shape, generator=generator, device=device),
        )
        prediction = model_call(model, batch, x_t, time)
        losses.append(
            float(flow_matching_loss(prediction, target_velocity, batch["mask"], batch["is_port"]))
        )

        initial = torch.randn(shape, generator=generator, device=device)
        initial = torch.where(batch["is_port"][..., None], batch["pos"], initial)
        placements = sample_ode(
            lambda state, t: model_call(model, batch, state, t),
            initial,
            steps=steps,
            method=solver,
            fixed_values=batch["pos"],
            fixed_mask=batch["is_port"],
        )
        for index, graph in enumerate(raw_batch["graphs"]):
            predicted = placements[index, : graph.num_nodes].float().cpu()
            target_hpwl = hpwl_proxy(graph.pos, graph.edge_index, graph.edge_attr).clamp_min(1e-8)
            rows.append(
                {
                    "legality": float(legality(predicted, graph.node_size)),
                    "overlap": float(overlap_area(predicted, graph.node_size)),
                    "boundary": float(boundary_penalty(predicted, graph.node_size)),
                    "hpwl_ratio": float(
                        hpwl_proxy(predicted, graph.edge_index, graph.edge_attr) / target_hpwl
                    ),
                }
            )

    summary = {"samples": len(rows), "flow_loss": float(np.mean(losses))}
    for key in rows[0]:
        values = np.asarray([row[key] for row in rows])
        summary[f"{key}_mean"] = float(values.mean())
        summary[f"{key}_median"] = float(np.median(values))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on whole dataset splits")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="outputs/dataset_50k")
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--num-samples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--solver", choices=["euler", "heun"], default="heun")
    parser.add_argument("--seed", type=int, default=20_260_915)
    parser.add_argument("--output")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = GraphDiT(GraphDiTConfig(**checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["ema"])
    model.eval()

    report: dict[str, dict[str, float]] = {}
    for split in args.splits:
        dataset = PlacementDataset(args.data_root, split)
        dataset = Subset(dataset, range(min(args.num_samples, len(dataset))))
        loader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_graphs
        )
        report[split] = evaluate_split(
            model, loader, device, args.steps, args.solver, args.seed
        )
        print(f"{split}: {json.dumps(report[split])}")

    if "train" in report and "test" in report:
        report["train_test_gap"] = {
            key: report["test"][key] - report["train"][key]
            for key in report["train"]
            if key != "samples"
        }
        print(f"train_test_gap: {json.dumps(report['train_test_gap'])}")

    output = Path(args.output or Path(args.checkpoint).parent / "evaluation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote evaluation to {output}")


if __name__ == "__main__":
    main()
