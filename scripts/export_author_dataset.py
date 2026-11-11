"""Export canonical dataset for the untouched author training/evaluation scripts."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import yaml
from torch_geometric.data import Data

from ai_placement.netlist import Netlist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--name", default="budget128")
    args = p.parse_args()
    source = Path(args.dataset)
    target = Path("vendor/chipdiffusion/datasets/graph") / args.name
    if target.exists():
        raise FileExistsError(target)
    target.mkdir(parents=True)
    manifest = json.loads((source / "manifest.json").read_text())
    counts = {}
    i = 0
    for split in ["train", "val"]:
        records = [r for r in manifest["samples"] if r["split"] == split]
        counts[split] = len(records)
        for record in records:
            graph = Netlist.load(source / record["path"])
            if any(n.weight != 1 for n in graph.nets):
                raise ValueError("Author export does not support weighted hypernets")
            forward, attrs = [], []
            for net in graph.nets:
                a = net.pins[0]
                for b in net.pins[1:]:
                    forward.append((a.node, b.node))
                    attrs.append(
                        [
                            a.dx + graph.nodes[a.node].width / 2,
                            a.dy + graph.nodes[a.node].height / 2,
                            b.dx + graph.nodes[b.node].width / 2,
                            b.dy + graph.nodes[b.node].height / 2,
                        ]
                    )
            edges = forward + [(b, a) for a, b in forward]
            attrs = attrs + [a[2:] + a[:2] for a in attrs]
            data = Data(
                x=torch.tensor(graph.sizes, dtype=torch.float32),
                edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T,
                edge_attr=torch.tensor(attrs, dtype=torch.float32).reshape(-1, 4),
                chip_size=torch.tensor([0.0, 0.0, graph.width, graph.height]),
                is_ports=torch.tensor(graph.fixed),
                is_macros=torch.tensor([n.kind == "macro" for n in graph.nodes]),
            )
            with (target / f"graph{i}.pickle").open("wb") as f:
                pickle.dump(data, f)
            with (target / f"output{i}.pickle").open("wb") as f:
                pickle.dump(np.asarray(graph.positions - graph.sizes / 2), f)
            i += 1
    (target / "config.yaml").write_text(
        yaml.safe_dump({"train_samples": counts["train"], "val_samples": counts["val"], "scale": 1})
    )
    (target / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(target)


if __name__ == "__main__":
    main()
