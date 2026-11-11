from __future__ import annotations

import argparse
from dataclasses import fields

from omegaconf import OmegaConf

from src.data.generator import GeneratorConfig, generate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic chip-placement data")
    parser.add_argument("--config", default="configs/smoke.yaml")
    parser.add_argument("--num-samples", type=int)
    args = parser.parse_args()
    config = OmegaConf.load(args.config)
    values = {field.name: config.data[field.name] for field in fields(GeneratorConfig) if field.name in config.data}
    values["seed"] = int(config.seed)
    values["splits"] = tuple(values["splits"])
    if args.num_samples is not None:
        values["num_samples"] = args.num_samples
        train = int(args.num_samples * 0.8)
        val = int(args.num_samples * 0.1)
        values["splits"] = (train, val, args.num_samples - train - val)
    generator_config = GeneratorConfig(**values)
    stats = generate_dataset(generator_config, config.data.root)
    print(f"Generated dataset at {config.data.root}: {stats}")


if __name__ == "__main__":
    main()

