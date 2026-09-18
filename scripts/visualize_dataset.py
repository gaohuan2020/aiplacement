from __future__ import annotations

import argparse
from pathlib import Path

from src.data import PlacementDataset, split_consistency
from src.visualization import create_dataset_report, create_split_comparison, plot_placement


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize synthetic placement dataset")
    parser.add_argument("--data-root", default="outputs/dataset")
    parser.add_argument("--output-dir", default="outputs/data_preview")
    parser.add_argument("--split", default="train")
    parser.add_argument("--sample-id", type=int)
    parser.add_argument("--gallery-size", type=int, default=12)
    args = parser.parse_args()

    dataset = PlacementDataset(args.data_root, args.split)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if args.sample_id is not None:
        indices = [args.sample_id]
    else:
        indices = list(range(min(args.gallery_size, len(dataset))))
    for index in indices:
        plot_placement(
            dataset[index],
            output / f"{args.split}_{index:04d}.png",
            title=f"{args.split} sample {index}",
        )
    create_dataset_report(dataset.samples, output)

    split_map = {
        name: PlacementDataset(args.data_root, name).samples for name in ("train", "val", "test")
    }
    create_split_comparison(split_map, output)
    for pair, distances in split_consistency(split_map).items():
        print(f"{pair}: " + ", ".join(f"{key}={value:.4f}" for key, value in distances.items()))
    print(f"Wrote {len(indices)} placement plots and dataset report to {output}")


if __name__ == "__main__":
    main()

