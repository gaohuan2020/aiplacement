"""Dataset manifests and reproducible original-netlist experiment reporting."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import resource
import time
from pathlib import Path

import numpy as np
import yaml

from .hierarchy import HierarchicalPlacer
from .metrics import evaluate
from .netlist import Netlist
from .synthetic import generate


def dump_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def make_dataset(
    output,
    counts=(32, 64, 128),
    train_count=100,
    val_count=20,
    test_count=20,
    seed=0,
    generator="tiling",
):
    if min(train_count, val_count, test_count) < 0 or not all(2 <= n <= 128 for n in counts):
        raise ValueError("Invalid dataset counts or sizes")
    output = Path(output)
    if (output / "manifest.json").exists():
        raise FileExistsError("Dataset manifest exists; choose a new output directory")
    records = []
    counter = 0
    for split, count in [("train", train_count), ("val", val_count), ("test", test_count)]:
        for n in counts:
            for _ in range(count):
                if generator == "matched":
                    from .matched_data import generate_matched

                    graph = generate_matched(n, seed + counter)
                elif generator == "tiling":
                    graph = generate(n, seed + counter)
                else:
                    raise ValueError(f"Unknown generator {generator}")
                path = f"{split}/{graph.name}.json"
                graph.save(output / path)
                records.append(
                    {
                        "path": path,
                        "split": split,
                        "nodes": n,
                        "parent_id": graph.name,
                        "fingerprint": graph.fingerprint(),
                    }
                )
                counter += 1
    manifest = {
        "version": 1,
        "generator": "matched-v2"
        if generator == "matched"
        else "tiling-v1 (paper-inspired, not original v1/v2)",
        "seed": seed,
        "counts": list(counts),
        "samples": records,
    }
    dump_json(output / "manifest.json", manifest)
    return {"output": str(output), "samples": len(records)}


def plot_placement(graph, xy, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(8, 8))
    for n, p in zip(graph.nodes, xy, strict=True):
        if n.kind == "port":
            ax.plot(*p, ".", color="gray", ms=2)
        else:
            color = "#f4b942" if n.kind == "macro" else "#4089bd"
            ax.add_patch(
                Rectangle(
                    p - [n.width / 2, n.height / 2],
                    n.width,
                    n.height,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.25,
                    alpha=0.85,
                )
            )
    for b in graph.blockages:
        ax.add_patch(Rectangle(b[:2], b[2] - b[0], b[3] - b[1], facecolor="gray", hatch="//"))
    ax.set(xlim=(0, graph.width), ylim=(0, graph.height), aspect="equal", title=graph.name)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run(config_path):
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text())
    allowed = {
        "output",
        "datasets",
        "budgets",
        "seeds",
        "partition_methods",
        "initializers",
        "context_nodes",
        "checkpoint",
        "sampling_steps",
        "guidance",
        "device",
        "hmetis",
        "refinement_passes",
    }
    if extra := cfg.keys() - allowed:
        raise ValueError(f"Unknown configuration keys: {sorted(extra)}")
    output = Path(cfg["output"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "runs.json").exists():
        raise FileExistsError("Experiment output already exists; use a new output directory")
    samplers = {}
    initializers = cfg.get("initializers", ["spectral"])
    if "diffusion" in initializers:
        from .diffusion import Sampler

        for guidance in cfg.get("guidance", ["joint"]):
            samplers[guidance] = Sampler(
                cfg["checkpoint"], cfg.get("sampling_steps", 50), guidance, cfg.get("device")
            )
    records = []
    tick = time.perf_counter()
    for path in cfg["datasets"]:
        graph = Netlist.load(path)
        reference = evaluate(graph, graph.positions)
        for budget in cfg.get("budgets", [32, 64, 128]):
            for method in cfg.get("partition_methods", ["connectivity"]):
                for init in initializers:
                    for guidance in samplers if init == "diffusion" else ["none"]:
                        for seed in cfg.get("seeds", [0, 1, 2]):
                            run_id = f"{graph.name}-b{budget}-{method}-{init}-{guidance}-s{seed}"
                            placer = HierarchicalPlacer(
                                budget=budget,
                                partition_method=method,
                                initializer=init,
                                context_nodes=cfg.get("context_nodes", 8),
                                seed=seed,
                                sampler=samplers.get(guidance),
                                hmetis=cfg.get("hmetis"),
                                refinement_passes=cfg.get("refinement_passes", 0),
                            )
                            start = time.perf_counter()
                            import torch

                            if torch.cuda.is_available():
                                torch.cuda.reset_peak_memory_stats()
                            xy, details = placer.place(graph)
                            metrics = evaluate(graph, xy)
                            row = {
                                "run_id": run_id,
                                "dataset": graph.name,
                                "source": graph.metadata.get("source"),
                                "budget": budget,
                                "partition": method,
                                "initializer": init,
                                "guidance": guidance,
                                "seed": seed,
                                "nodes": len(graph.nodes),
                                "movable_nodes": int((~graph.fixed).sum()),
                                **metrics,
                                "reference_hpwl": reference["hpwl"],
                                "hpwl_ratio_to_reference": metrics["hpwl"] / reference["hpwl"]
                                if reference["hpwl"]
                                else None,
                                "max_input_nodes": details["max_input_nodes"],
                                "packing_success": details["packing_success"],
                                "packing_failed_count": len(details["packing_failed_nodes"]),
                                "seconds": time.perf_counter() - start,
                                "placement_seconds": details["placement_seconds"],
                                "legalization_seconds": details["legalization_seconds"],
                                "refinement_seconds": details["refinement_seconds"],
                                "process_peak_rss_mb": resource.getrusage(
                                    resource.RUSAGE_SELF
                                ).ru_maxrss
                                / 1024,
                                "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20
                                if torch.cuda.is_available()
                                else 0.0,
                            }
                            if init == "diffusion":
                                row["trained_steps"] = samplers[guidance].trained_steps
                            if row["max_input_nodes"] > budget:
                                raise AssertionError("Graph budget violated")
                            records.append(row)
                            dump_json(output / run_id / "metrics.json", row)
                            dump_json(output / run_id / "hierarchy.json", details)
                            np.save(output / run_id / "placement.npy", xy)
                            if seed == cfg.get("seeds", [0, 1, 2])[0]:
                                plot_placement(graph, xy, output / run_id / "placement.png")
                            dump_json(output / "runs.json", records)
                            print(
                                json.dumps(
                                    {
                                        "run_id": run_id,
                                        "legal": row["legal"],
                                        "hpwl": row["hpwl"],
                                        "seconds": row["seconds"],
                                    }
                                ),
                                flush=True,
                            )
    fields = list(dict.fromkeys(k for r in records for k in r))
    with (output / "runs.csv").open("w") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(records)
    summary = []
    keys = sorted(
        {
            (r["dataset"], r["budget"], r["partition"], r["initializer"], r["guidance"])
            for r in records
        }
    )
    for key in keys:
        rows = [
            r
            for r in records
            if (r["dataset"], r["budget"], r["partition"], r["initializer"], r["guidance"]) == key
        ]
        summary.append(
            dict(zip(["dataset", "budget", "partition", "initializer", "guidance"], key))
            | {
                "runs": len(rows),
                "legal_rate": float(np.mean([r["legal"] for r in rows])),
                "hpwl_mean": float(np.mean([r["hpwl"] for r in rows])),
                "hpwl_std": float(np.std([r["hpwl"] for r in rows])),
                "seconds_mean": float(np.mean([r["seconds"] for r in rows])),
            }
        )
    dump_json(output / "summary.json", summary)
    import torch

    dump_json(
        output / "provenance.json",
        {
            "config": cfg,
            "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "python": platform.python_version(),
            "machine": platform.machine(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            "dataset_fingerprints": {p: Netlist.load(p).fingerprint() for p in cfg["datasets"]},
            "checkpoint_sha256": hashlib.sha256(Path(cfg["checkpoint"]).read_bytes()).hexdigest()
            if "diffusion" in initializers
            else None,
            "seconds": time.perf_counter() - tick,
            "claim": "engineering smoke experiment, not paper reproduction",
        },
    )
    return {
        "output": str(output),
        "runs": len(records),
        "legal_runs": sum(r["legal"] for r in records),
    }
