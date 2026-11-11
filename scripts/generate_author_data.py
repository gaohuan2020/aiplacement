"""Run the author's V2 rejection-sampling algorithm and export canonical hypernets.

Execute in its own process: the author project uses unqualified imports named utils.
Requires `uv sync --group upstream`. Default preserves v1 generator parameters
except max_instance, which is bounded for our 32--128-node training adaptation.
Use --max-nodes 400 --version v1 for original-size reference data (not our trainer).
"""

# ruff: noqa: E402

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/chipdiffusion/data-gen"))

import torch
import yaml
from algorithms import V2

from ai_placement.experiments import dump_json
from ai_placement.metrics import evaluate
from ai_placement.netlist import Net, Netlist, Node, Pin


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--version", choices=["v0", "v1", "v2"], default="v1")
    p.add_argument("--max-nodes", type=int, default=128)
    p.add_argument("--train", type=int, default=100)
    p.add_argument("--val", type=int, default=10)
    p.add_argument("--test", type=int, default=10)
    p.add_argument("--seed", type=int, default=61)
    args = p.parse_args()
    out = Path(args.output)
    if (out / "manifest.json").exists():
        raise FileExistsError("Dataset exists; use another output directory")
    config = yaml.safe_load(
        (ROOT / f"vendor/chipdiffusion/data-gen/configs/versions/{args.version}.yaml").read_text()
    )
    params = config["gen_params"]
    params["max_instance"] = args.max_nodes
    torch.set_num_threads(4)
    generator = V2(**params)
    records = []
    counter = 0
    for split, count in [("train", args.train), ("val", args.val), ("test", args.test)]:
        for _ in range(count):
            seed = args.seed + counter
            torch.manual_seed(seed)
            xy, data = generator.sample()
            # Author V2 produces center coordinates in [-1,1], dimensions in [0,2].
            nodes = [
                Node(
                    f"m{i}",
                    float(s[0] / 2),
                    float(s[1] / 2),
                    float((xy[i, 0] + 1) / 2),
                    float((xy[i, 1] + 1) / 2),
                    "macro",
                )
                for i, s in enumerate(data.x)
            ]
            # generate_edge_list stores forward edges first and reversed copies second.
            # Reconstruct each source-pin hypernet instead of counting reverse edges twice.
            forward = data.edge_index.shape[1] // 2
            grouped = defaultdict(list)
            for k in range(forward):
                src, dst = map(int, data.edge_index[:, k])
                attr = data.edge_attr[k].tolist()
                grouped[(src, float(attr[0] / 2), float(attr[1] / 2))].append(
                    Pin(dst, float(attr[2] / 2), float(attr[3] / 2))
                )
            nets = [
                Net([Pin(*key)] + list(dict.fromkeys(dest)), name=f"n{k}")
                for k, (key, dest) in enumerate(grouped.items())
            ]
            graph = Netlist(
                f"author-{args.version}-{seed}",
                1,
                1,
                nodes,
                nets,
                metadata={
                    "source": "author-generator",
                    "seed": seed,
                    "max_nodes": args.max_nodes,
                    "version": args.version,
                    "generator_parameters": params,
                    "adaptation": "max_instance changed; sizes/edges use original author algorithm",
                },
            ).validate()
            m = evaluate(graph, graph.positions)
            if not m["legal"]:
                raise ValueError(f"Author generator sample violates geometry: {json.dumps(m)}")
            path = f"{split}/{graph.name}.json"
            graph.save(out / path)
            records.append(
                {
                    "path": path,
                    "split": split,
                    "nodes": len(nodes),
                    "parent_id": graph.name,
                    "fingerprint": graph.fingerprint(),
                }
            )
            counter += 1
            if counter % 10 == 0:
                print(
                    json.dumps(
                        {"samples": counter, "last_nodes": len(nodes), "last_nets": len(nets)}
                    ),
                    flush=True,
                )
    dump_json(
        out / "manifest.json",
        {
            "version": 1,
            "generator": "author-V2",
            "seed": args.seed,
            "parameters": params,
            "samples": records,
        },
    )
    print(json.dumps({"output": str(out), "samples": len(records)}))


if __name__ == "__main__":
    main()
