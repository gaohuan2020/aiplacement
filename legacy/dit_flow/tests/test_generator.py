import torch

from src.data.generator import (
    GeneratorConfig,
    _stratified_split,
    generate_sample,
    split_consistency,
)
from src.metrics import boundary_penalty, overlap_area


def test_generator_is_legal_and_reproducible() -> None:
    config = GeneratorConfig(num_samples=3, splits=(1, 1, 1), min_nodes=12, max_nodes=12)
    first = generate_sample(config, 2)
    second = generate_sample(config, 2)
    assert torch.equal(first.pos, second.pos)
    assert torch.equal(first.edge_index, second.edge_index)
    assert float(overlap_area(first.pos, first.node_size)) < 1e-5
    assert float(boundary_penalty(first.pos, first.node_size)) < 1e-5
    assert not torch.any(torch.isnan(first.edge_attr))
    degree = torch.bincount(first.edge_index[0], minlength=first.num_nodes)
    assert torch.all(degree > 0)


def test_splits_are_disjoint_and_distribution_matched() -> None:
    config = GeneratorConfig(num_samples=1000, splits=(800, 100, 100))
    samples = [generate_sample(config, index) for index in range(config.num_samples)]
    train, val, test = _stratified_split(samples, config.splits, config.seed)
    assert (len(train), len(val), len(test)) == config.splits
    ids = [{int(sample.sample_id) for sample in split} for split in (train, val, test)]
    assert len(ids[0] | ids[1] | ids[2]) == config.num_samples

    report = split_consistency({"train": train, "val": val, "test": test})
    # A plain random split of this size lands near 0.13; stratification must beat that clearly.
    assert max(row["max_ks"] for row in report.values()) < 0.1

