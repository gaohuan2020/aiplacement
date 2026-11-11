from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from scripts.train import move_batch, model_call
from src.data import PlacementDataset, collate_graphs
from src.flow import sample_ode
from src.metrics import boundary_penalty, hpwl_proxy, legality, overlap_area
from src.models import GraphDiT, GraphDiTConfig
from src.visualization import plot_placement, plot_trajectory


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample and visualize a trained model")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="outputs/dataset")
    parser.add_argument("--split", default="test")
    parser.add_argument("--sample-id", type=int, default=0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--solver", choices=["euler", "heun"], default="heun")
    parser.add_argument("--output-dir", default="outputs/model_samples")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = GraphDiT(GraphDiTConfig(**checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["ema"])
    model.eval()
    dataset = PlacementDataset(args.data_root, args.split)
    graph = dataset[args.sample_id]
    raw_batch = collate_graphs([graph])
    batch = move_batch(raw_batch, device)
    initial = torch.randn_like(batch["pos"])

    def velocity(state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        return model_call(model, batch, state, time)

    prediction, trajectory = sample_ode(
        velocity,
        initial,
        steps=args.steps,
        method=args.solver,
        fixed_values=batch["pos"],
        fixed_mask=batch["is_port"],
        return_trajectory=True,
    )
    output = Path(args.output_dir)
    n = graph.num_nodes
    plot_placement(graph, output / "initial_noise.png", pos=initial[0, :n], title="Initial noise")
    plot_placement(graph, output / "prediction.png", pos=prediction[0, :n], title="Model prediction")
    plot_placement(graph, output / "target.png", title="Synthetic target")
    plot_trajectory(
        graph,
        [state[0, :n] for state in trajectory],
        graph.pos,
        output / "trajectory.png",
    )
    target_hpwl = hpwl_proxy(graph.pos, graph.edge_index, graph.edge_attr).clamp_min(1e-8)
    metrics = {}
    for name, coordinates in {
        "initial": initial[0, :n].cpu(),
        "prediction": prediction[0, :n].cpu(),
        "target": graph.pos,
    }.items():
        metrics[name] = {
            "legality": float(legality(coordinates, graph.node_size)),
            "overlap_area": float(overlap_area(coordinates, graph.node_size)),
            "boundary_penalty": float(boundary_penalty(coordinates, graph.node_size)),
            "hpwl_ratio": float(
                hpwl_proxy(coordinates, graph.edge_index, graph.edge_attr) / target_hpwl
            ),
        }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    torch.save(
        {"prediction": prediction[0, :n].cpu(), "trajectory": trajectory},
        output / "sample.pt",
    )
    print(f"Saved model output visualizations to {output}: {metrics}")


if __name__ == "__main__":
    main()

