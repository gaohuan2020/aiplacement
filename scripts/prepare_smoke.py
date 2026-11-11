"""Prepare real CT fixtures and a held-out larger synthetic graph for end-to-end tests."""

from pathlib import Path

from ai_placement.experiments import make_dataset
from ai_placement.io import read_ct
from ai_placement.synthetic import generate

root = Path(__file__).resolve().parents[1]
target = root / "data/processed"
target.mkdir(parents=True, exist_ok=True)
for name, output in [("toy_macro_stdcell", "toy"), ("ariane", "ariane")]:
    source = root / "vendor/circuit_training/circuit_training/environment/test_data" / name
    graph = read_ct(source / "netlist.pb.txt", source / "initial.plc")
    graph.save(target / f"{output}.json")
    print(output, len(graph.nodes), len(graph.nets), flush=True)
generate(256, 900_001, density=0.35).save(target / "synth256.json")
if not (target / "smoke-dataset/manifest.json").exists():
    print(make_dataset(target / "smoke-dataset", train_count=40, val_count=5, test_count=5))
