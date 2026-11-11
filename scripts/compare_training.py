"""Paired GPU evaluation of untrained, before-training, and after-training weights."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from ai_placement.diffusion import Denoiser, Sampler, condition, cosine_schedule
from ai_placement.experiments import dump_json
from ai_placement.legalize import legalize
from ai_placement.metrics import evaluate
from ai_placement.netlist import Netlist


def summarize(rows):
    legal = [r for r in rows if r["final"]["legal"]]
    return {
        "samples": len(rows),
        "raw_legality_mean": float(np.mean([r["raw"]["legality"] for r in rows])),
        "raw_legal_count": sum(r["raw"]["legal"] for r in rows),
        "final_legal_count": len(legal),
        "final_legal_rate": len(legal) / len(rows),
        "all_hpwl_ratio_mean_includes_illegal": float(np.mean([r["hpwl_ratio"] for r in rows])),
        "legal_only_hpwl_ratio_mean": float(np.mean([r["hpwl_ratio"] for r in legal]))
        if legal
        else None,
        "sampling_seconds_mean": float(np.mean([r["sampling_seconds"] for r in rows])),
        "legalization_seconds_mean": float(np.mean([r["legalization_seconds"] for r in rows])),
    }


def paired_summary(rows, stages):
    indexed = {
        stage: {(r["graph"], r["seed"]): r for r in rows if r["stage"] == stage} for stage in stages
    }
    keys = set.intersection(*(set(v) for v in indexed.values()))
    common = sorted(k for k in keys if all(indexed[s][k]["final"]["legal"] for s in stages))
    return {
        "stages": stages,
        "common_legal_samples": len(common),
        "keys": common,
        "hpwl_ratio_mean": {
            s: float(np.mean([indexed[s][k]["hpwl_ratio"] for k in common])) if common else None
            for s in stages
        },
    }


def validation_loss(model, graphs, device):
    model.eval()
    alpha = cosine_schedule(device=device)
    with torch.no_grad(), torch.random.fork_rng(devices=[0]):
        torch.manual_seed(12345)
        losses = []
        for graph in graphs:
            c = condition(graph, device, model.config["conditioning_v2"])
            t = torch.tensor([500], device=device)
            eps = torch.randn((1, len(c.x), 2), device=device)
            a = alpha[t][:, None, None]
            noisy = a.sqrt() * c.reference[None] + (1 - a).sqrt() * eps
            noisy[:, c.fixed] = c.reference[c.fixed]
            pred = model(noisy, t, c)
            losses.append(float((pred[:, ~c.fixed] - eps[:, ~c.fixed]).square().mean()))
    return float(np.mean(losses))


def plot_comparison(report, history, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stages = list(report["stages"])
    labels = ["Untrained", "3,000 steps", "6,000 steps"]
    colors = ["#8b949e", "#4285f4", "#18864b"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].plot([r["step"] for r in history], [r["val_loss"] for r in history], lw=1)
    axes[0].set(xlabel="Training steps", ylabel="Denoising MSE", title="Validation loss")
    axes[0].set_yscale("log")
    axes[1].bar(
        labels, [100 * report["stages"][s]["final_legal_rate"] for s in stages], color=colors
    )
    axes[1].set(ylabel="Legal placements (%)", ylim=(0, 100), title="Same 9 graphs, 3 seeds each")
    pairs = report["common_legal_before_after"]
    means = [pairs["hpwl_ratio_mean"][s] for s in stages[1:]]
    if pairs["common_legal_samples"]:
        axes[2].bar(labels[1:], means, color=colors[1:])
        axes[2].axhline(1, color="gray", ls="--", lw=1)
    axes[2].set(
        ylabel="HPWL / reference (lower is better)",
        title=f"Common legal cases: {pairs['common_legal_samples']}",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU evaluation requires CUDA")
    if args.samples < 1:
        raise ValueError("At least one sampling seed required")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    root = Path(args.dataset)
    manifest = json.loads((root / "manifest.json").read_text())
    before = torch.load(args.before, map_location="cpu", weights_only=True)
    after = torch.load(args.after, map_location="cpu", weights_only=True)
    if before["model_config"] != after["model_config"]:
        raise ValueError("Architecture changed between checkpoints")
    if not before["dataset_manifest"] == after["dataset_manifest"] == manifest:
        raise ValueError("Dataset manifests differ")
    records = [r for r in manifest["samples"] if r["split"] == "test"]
    training = [r for r in manifest["samples"] if r["split"] == "train"]
    train_hashes = {r["fingerprint"] for r in training}
    train_parents = {r["parent_id"] for r in training}
    graphs = []
    for record in records:
        graph = Netlist.load(root / record["path"])
        if graph.fingerprint() != record["fingerprint"]:
            raise ValueError("Test dataset changed")
        if graph.fingerprint() in train_hashes or record["parent_id"] in train_parents:
            raise ValueError("Training/test leakage")
        reference = evaluate(graph, graph.positions)
        if not reference["legal"] or reference["hpwl"] <= 0:
            raise ValueError("Reference must be legal with positive HPWL")
        graphs.append((graph, reference))
    val_graphs = [
        Netlist.load(root / r["path"])
        for r in [r for r in manifest["samples"] if r["split"] == "val"][:8]
    ]
    stages = {"untrained": args.before, "step_3000": args.before, "step_6000": args.after}
    rows, stage_reports = [], {}
    for stage, checkpoint in stages.items():
        sampler = Sampler(checkpoint, args.steps, "joint", device="cuda")
        if stage == "untrained":
            # Explicit diagnostic baseline; never pass random weights as a trained checkpoint.
            torch.manual_seed(before["seed"])
            sampler.model = Denoiser(**before["model_config"], device="cuda").eval()
            sampler.trained_steps = 0
            torch.save(
                {
                    "format": "untrained-diagnostic",
                    "seed": before["seed"],
                    "model_config": before["model_config"],
                    "model": sampler.model.state_dict(),
                },
                out / "untrained-diagnostic.pt",
            )
        val_loss = validation_loss(sampler.model, val_graphs, "cuda")
        sampler(graphs[0][0], seed=0)  # Warm up CUDA; excluded from recorded latency.
        for graph, reference in graphs:
            for seed in range(args.samples):
                torch.cuda.synchronize()
                tick = time.perf_counter()
                raw = sampler(graph, seed)
                torch.cuda.synchronize()
                sampling_seconds = time.perf_counter() - tick
                tick = time.perf_counter()
                final, packing = legalize(graph, raw)
                legalization_seconds = time.perf_counter() - tick
                raw_metrics, final_metrics = evaluate(graph, raw), evaluate(graph, final)
                row = {
                    "stage": stage,
                    "graph": graph.name,
                    "nodes": len(graph.nodes),
                    "seed": seed,
                    "reference_hpwl": reference["hpwl"],
                    "raw": raw_metrics,
                    "final": final_metrics,
                    "packing": packing,
                    "hpwl_ratio": final_metrics["hpwl"] / reference["hpwl"],
                    "sampling_seconds": sampling_seconds,
                    "legalization_seconds": legalization_seconds,
                }
                rows.append(row)
                np.save(out / f"{stage}-{graph.name}-{seed}.npy", final)
                dump_json(out / "runs.json", rows)
            print(
                json.dumps({"stage": stage, "graph": graph.name, "completed": len(rows)}),
                flush=True,
            )
        subset = [r for r in rows if r["stage"] == stage]
        stage_reports[stage] = {
            "trained_steps": sampler.trained_steps,
            "validation_denoising_mse": val_loss,
            **summarize(subset),
            "by_nodes": {
                str(n): summarize([r for r in subset if r["nodes"] == n])
                for n in sorted({r["nodes"] for r in subset})
            },
        }
        del sampler
    report = {
        "config": vars(args),
        "device": "cuda",
        "gpu_name": torch.cuda.get_device_name(),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "checkpoint_sha256": {
            "before": hashlib.sha256(Path(args.before).read_bytes()).hexdigest(),
            "after": hashlib.sha256(Path(args.after).read_bytes()).hexdigest(),
        },
        "stages": stage_reports,
        "common_legal_all_stages": paired_summary(rows, list(stages)),
        "common_legal_before_after": paired_summary(rows, list(stages)[1:]),
        "limitations": [
            "9 synthetic test graphs; 3 sampling seeds are not independent training runs",
            "Untrained baseline reconstructed with training seed; original step-0 weights were not saved",
            "All-case HPWL includes illegal placements and cannot establish quality gains",
            "Legal-only averages have selection bias; compare common legal graph/seed pairs",
            "Sampling and legalization timings exclude scoring, plotting and initial warmup",
            "Real netlist and routed PPA improvement not evaluated here",
        ],
    }
    dump_json(out / "summary.json", report)
    plot_comparison(report, after["history"], out / "comparison.png")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
