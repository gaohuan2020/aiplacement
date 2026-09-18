from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from src.data import PlacementDataset, collate_graphs
from src.flow import flow_matching_loss, make_flow_batch, sample_ode
from src.metrics import boundary_penalty, hpwl_proxy, legality, overlap_area
from src.models import GraphDiT, GraphDiTConfig
from src.visualization import plot_trajectory, save_training_curves


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def model_call(model: GraphDiT, batch: dict, state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
    return model(
        state,
        time,
        batch["size"],
        batch["mask"],
        batch["is_port"],
        batch["adjacency"],
        batch["edge_features"],
    )


@torch.no_grad()
def validation_loss(model: GraphDiT, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    losses = []
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        x_t, target_velocity, time = make_flow_batch(
            batch["pos"], batch["mask"], batch["is_port"]
        )
        prediction = model_call(model, batch, x_t, time)
        losses.append(
            float(flow_matching_loss(prediction, target_velocity, batch["mask"], batch["is_port"]))
        )
    return float(np.mean(losses))


@torch.no_grad()
def sample_metrics(
    model: GraphDiT,
    raw_batch: dict,
    device: torch.device,
    steps: int,
    trajectory_path: Path | None = None,
) -> dict[str, float]:
    model.eval()
    batch = move_batch(raw_batch, device)
    generator = torch.Generator(device=device).manual_seed(1234)
    initial = torch.randn(batch["pos"].shape, generator=generator, device=device)
    initial = torch.where(batch["is_port"][..., None], batch["pos"], initial)

    def velocity(state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        return model_call(model, batch, state, time)

    prediction, trajectory = sample_ode(
        velocity,
        initial,
        steps=steps,
        method="heun",
        fixed_values=batch["pos"],
        fixed_mask=batch["is_port"],
        return_trajectory=True,
    )
    graph = raw_batch["graphs"][0]
    n = graph.num_nodes
    predicted = prediction[0, :n].cpu()
    if trajectory_path is not None:
        plot_trajectory(
            graph,
            [state[0, :n] for state in trajectory],
            graph.pos,
            trajectory_path,
        )
    predicted_hpwl = hpwl_proxy(predicted, graph.edge_index, graph.edge_attr)
    target_hpwl = hpwl_proxy(graph.pos, graph.edge_index, graph.edge_attr).clamp_min(1e-8)
    return {
        "sample_legality": float(legality(predicted, graph.node_size)),
        "sample_hpwl_ratio": float(predicted_hpwl / target_hpwl),
        "sample_overlap": float(overlap_area(predicted, graph.node_size)),
        "sample_boundary": float(boundary_penalty(predicted, graph.node_size)),
    }


def update_ema(ema: GraphDiT, model: GraphDiT, decay: float) -> None:
    with torch.no_grad():
        for ema_parameter, parameter in zip(ema.parameters(), model.parameters()):
            ema_parameter.lerp_(parameter.detach(), 1 - decay)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Graph DiT with Flow Matching")
    parser.add_argument("--config", default="configs/smoke.yaml")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
    parser.add_argument("--sample-steps", type=int)
    parser.add_argument("--ema-decay", type=float)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    seed = int(cfg.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = PlacementDataset(cfg.data.root, "train")
    if args.max_train_samples or cfg.train.max_train_samples:
        limit = args.max_train_samples or int(cfg.train.max_train_samples)
        train_dataset = Subset(train_dataset, range(min(limit, len(train_dataset))))
    validation_dataset = PlacementDataset(cfg.data.root, "val")
    if args.max_val_samples:
        validation_dataset = Subset(
            validation_dataset, range(min(args.max_val_samples, len(validation_dataset)))
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(cfg.train.batch_size),
        shuffle=True,
        num_workers=int(cfg.train.num_workers),
        collate_fn=collate_graphs,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(cfg.train.batch_size),
        shuffle=False,
        num_workers=int(cfg.train.num_workers),
        collate_fn=collate_graphs,
    )
    fixed_batch = collate_graphs([validation_dataset[0]])

    model_config = GraphDiTConfig(**OmegaConf.to_container(cfg.model, resolve=True))
    model = GraphDiT(model_config).to(device)
    ema = copy.deepcopy(model).eval()
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.train.learning_rate),
        weight_decay=float(cfg.train.weight_decay),
    )
    epochs = args.epochs or int(cfg.train.epochs)
    ema_decay = args.ema_decay or float(cfg.train.ema_decay)
    eval_every = args.eval_every or int(cfg.train.eval_every)
    output_dir = Path(args.output_dir or cfg.train.output_dir)
    cfg.train.epochs = epochs
    cfg.train.ema_decay = ema_decay
    cfg.train.eval_every = eval_every
    cfg.train.output_dir = str(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg), encoding="utf-8")
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = []
        for raw_batch in train_loader:
            batch = move_batch(raw_batch, device)
            x_t, target_velocity, time = make_flow_batch(
                batch["pos"], batch["mask"], batch["is_port"]
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                prediction = model_call(model, batch, x_t, time)
                loss = flow_matching_loss(
                    prediction, target_velocity, batch["mask"], batch["is_port"]
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            update_ema(ema, model, ema_decay)
            running_loss.append(float(loss.detach()))

        if epoch % eval_every != 0 and epoch != epochs:
            continue
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(running_loss)),
            "val_loss": validation_loss(ema, validation_loader, device),
        }
        row.update(
            sample_metrics(
                ema,
                fixed_batch,
                device,
                args.sample_steps or int(cfg.train.sample_steps),
                output_dir / "samples" / f"trajectory_epoch_{epoch:04d}.png",
            )
        )
        history.append(row)
        print(json.dumps(row))
        save_training_curves(history, output_dir)
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "model_config": model_config.__dict__,
                "history": history,
            },
            output_dir / "checkpoint.pt",
        )

    print(f"Training complete on {device}; outputs written to {output_dir}")


if __name__ == "__main__":
    main()

