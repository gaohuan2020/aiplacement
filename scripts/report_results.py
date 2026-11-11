"""Build an evidence report and exportable scientific figure from completed runs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ai_placement.experiments import dump_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/report")
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for name in ["smoke", "diffusion-smoke", "ariane"]:
        path = Path("results") / name / "runs.json"
        if path.exists():
            rows = json.loads(path.read_text())
            for row in rows:
                row["experiment"] = name
            runs += rows
    summary = {
        "runs": len(runs),
        "legal_runs": sum(r["legal"] for r in runs),
        "budget_violations": sum(r["max_input_nodes"] > r["budget"] for r in runs),
        "cases": sorted({r["dataset"] for r in runs}),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    comparison = []
    for ax, experiment, title in zip(
        axes, ["smoke", "ariane"], ["Synthetic 256 objects", "Ariane 932 movable objects"]
    ):
        for method, color in [("connectivity", "#2464aa"), ("random", "#c47a32")]:
            means, stds = [], []
            for budget in [32, 64, 128]:
                values = [
                    r["hpwl"]
                    for r in runs
                    if r["experiment"] == experiment
                    and r["budget"] == budget
                    and r["partition"] == method
                    and (experiment != "smoke" or r["dataset"].startswith("synth"))
                ]
                means.append(float(np.mean(values)) if values else float("nan"))
                stds.append(float(np.std(values)) if values else float("nan"))
                comparison.append(
                    {
                        "experiment": experiment,
                        "partition": method,
                        "budget": budget,
                        "runs": len(values),
                        "hpwl_mean": means[-1],
                        "hpwl_std": stds[-1],
                    }
                )
            ax.errorbar(
                [32, 64, 128], means, yerr=stds, label=method, marker="o", capsize=4, color=color
            )
        ax.set(
            title=title,
            xlabel="Input node budget (including context)",
            ylabel="Original-netlist HPWL",
            xticks=[32, 64, 128],
        )
        ax.grid(alpha=0.2)
        ax.legend()
    fig.savefig(out / "clustering-comparison.png", dpi=180)
    fig.savefig(out / "clustering-comparison.pdf")
    plt.close(fig)
    holdout = Path("results/author-holdout/summary.json")
    if holdout.exists():
        summary["author_generator_holdout"] = json.loads(holdout.read_text())
    summary["comparison"] = comparison
    summary["limitations"] = [
        "Smoke experiments; not a reproduction of published quality",
        "Some timings were measured during concurrent jobs and are not speed claims",
        "Ariane reference input is clustered; no raw standard-cell detailed placement",
        "No external PLC, hMETIS or DREAMPlace validation on this host",
        "RUDY metrics are custom proxies, not routed congestion",
    ]
    dump_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
