"""Held-out flat-graph sampling, with separate raw and post-legalization metrics."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ai_placement.diffusion import Sampler
from ai_placement.experiments import dump_json, plot_placement
from ai_placement.legalize import legalize
from ai_placement.metrics import evaluate
from ai_placement.netlist import Netlist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("checkpoint")
    p.add_argument("--output", required=True)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--limit", type=int, default=6)
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", choices=["none", "legality", "joint"], default="joint")
    args = p.parse_args()
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    root = Path(args.dataset)
    manifest = json.loads((root / "manifest.json").read_text())
    records = [r for r in manifest["samples"] if r["split"] == args.split][: args.limit]
    if not records:
        raise ValueError("No held-out samples")
    sampler = Sampler(args.checkpoint, args.steps, args.guidance)
    import torch

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    training = {
        r["fingerprint"] for r in checkpoint["dataset_manifest"]["samples"] if r["split"] == "train"
    }
    rows = []
    for record in records:
        graph = Netlist.load(root / record["path"])
        if graph.fingerprint() in training:
            raise ValueError("Evaluation graph appears in training")
        ref = evaluate(graph, graph.positions)
        for seed in range(args.samples):
            tick = time.perf_counter()
            raw = sampler(graph, seed)
            final, packing = legalize(graph, raw)
            before, after = evaluate(graph, raw), evaluate(graph, final)
            row = {
                "graph": graph.name,
                "seed": seed,
                "reference_hpwl": ref["hpwl"],
                "raw": before,
                "post_legalization": after,
                "packing": packing,
                "hpwl_ratio": after["hpwl"] / ref["hpwl"] if ref["hpwl"] else None,
                "seconds": time.perf_counter() - tick,
            }
            rows.append(row)
            np.save(out / f"{graph.name}-{seed}.npy", final)
            if seed == 0:
                plot_placement(graph, final, out / f"{graph.name}.png")
            dump_json(out / "runs.json", rows)
            print(
                json.dumps(
                    {
                        "graph": graph.name,
                        "seed": seed,
                        "raw_legality": before["legality"],
                        "final_legal": after["legal"],
                        "hpwl_ratio": row["hpwl_ratio"],
                    }
                ),
                flush=True,
            )
    summary = {
        "samples": len(rows),
        "trained_steps": sampler.trained_steps,
        "raw_legality_mean": float(np.mean([r["raw"]["legality"] for r in rows])),
        "final_legal_rate": float(np.mean([r["post_legalization"]["legal"] for r in rows])),
        "hpwl_ratio_mean": float(np.mean([r["hpwl_ratio"] for r in rows])),
        "config": vars(args),
    }
    dump_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
