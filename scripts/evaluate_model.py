"""Held-out flat-graph sampling, with separate raw and post-legalization metrics."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from ai_placement.diffusion import Sampler
from ai_placement.experiments import dump_json, plot_placement
from ai_placement.legalize import legalize
from ai_placement.metrics import evaluate
from ai_placement.netlist import Netlist
from ai_placement.training_data import validation_records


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
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--balanced", action="store_true", help="Balance the limit across node counts")
    args = p.parse_args()
    if min(args.limit, args.samples, args.steps) < 1:
        p.error("Positive limits, samples and steps required")
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    root = Path(args.dataset)
    manifest = json.loads((root / "manifest.json").read_text())
    records = validation_records(
        [r for r in manifest["samples"] if r["split"] == args.split], args.limit, args.balanced
    )
    if not records:
        raise ValueError("No held-out samples")
    sampler = Sampler(args.checkpoint, args.steps, args.guidance, device=args.device)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    training = {
        r["fingerprint"] for r in checkpoint["dataset_manifest"]["samples"] if r["split"] == "train"
    }
    training_parents = {
        r["parent_id"] for r in checkpoint["dataset_manifest"]["samples"] if r["split"] == "train"
    }
    rows = []
    for record in records:
        graph = Netlist.load(root / record["path"])
        if graph.fingerprint() != record["fingerprint"]:
            raise ValueError("Evaluation graph changed since manifest was written")
        if graph.fingerprint() in training or record["parent_id"] in training_parents:
            raise ValueError("Evaluation graph appears in training")
        ref = evaluate(graph, graph.positions)
        for seed in range(args.samples):
            tick = time.perf_counter()
            raw = sampler(graph, seed)
            final, packing = legalize(graph, raw)
            before, after = evaluate(graph, raw), evaluate(graph, final)
            row = {
                "graph": graph.name,
                "nodes": len(graph.nodes),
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
            np.save(out / f"{graph.name}-{seed}-raw.npy", raw)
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
    legal_rows = [r for r in rows if r["post_legalization"]["legal"]]
    summary = {
        "samples": len(rows),
        "trained_steps": sampler.trained_steps,
        "raw_legality_mean": float(np.mean([r["raw"]["legality"] for r in rows])),
        "final_legal_rate": float(np.mean([r["post_legalization"]["legal"] for r in rows])),
        "final_legal_count": len(legal_rows),
        "legal_hpwl_ratio_mean": float(np.mean([r["hpwl_ratio"] for r in legal_rows]))
        if legal_rows
        else None,
        "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        "by_nodes": {
            str(n): {
                "samples": sum(r["nodes"] == n for r in rows),
                "final_legal_count": sum(
                    r["nodes"] == n and r["post_legalization"]["legal"] for r in rows
                ),
            }
            for n in sorted({r["nodes"] for r in rows})
        },
        "hpwl_ratio_mean": float(np.mean([r["hpwl_ratio"] for r in rows])),
        "config": vars(args),
    }
    dump_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
