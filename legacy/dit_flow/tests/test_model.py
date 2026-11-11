import torch

from src.data import collate_graphs
from src.data.generator import GeneratorConfig, generate_sample
from src.models import GraphDiT, GraphDiTConfig


def _small_model() -> GraphDiT:
    return GraphDiT(
        GraphDiTConfig(hidden_dim=32, depth=2, heads=4, graph_layers=1, fourier_dim=8)
    ).eval()


def test_model_shape_and_masks() -> None:
    graph = generate_sample(
        GeneratorConfig(num_samples=3, splits=(1, 1, 1), min_nodes=8, max_nodes=8), 0
    )
    graph.is_port[0] = True
    batch = collate_graphs([graph])
    output = _small_model()(
        batch["pos"],
        torch.tensor([0.5]),
        batch["size"],
        batch["mask"],
        batch["is_port"],
        batch["adjacency"],
        batch["edge_features"],
    )
    assert output.shape == batch["pos"].shape
    assert torch.equal(output[:, 0], torch.zeros_like(output[:, 0]))


def test_node_permutation_equivariance() -> None:
    graph = generate_sample(
        GeneratorConfig(num_samples=3, splits=(1, 1, 1), min_nodes=8, max_nodes=8), 1
    )
    batch = collate_graphs([graph])
    permutation = torch.randperm(graph.num_nodes)
    inverse = torch.argsort(permutation)
    permuted = {
        "pos": batch["pos"][:, permutation],
        "size": batch["size"][:, permutation],
        "mask": batch["mask"][:, permutation],
        "is_port": batch["is_port"][:, permutation],
        "adjacency": batch["adjacency"][:, permutation][:, :, permutation],
        "edge_features": batch["edge_features"][:, permutation][:, :, permutation],
    }
    model = _small_model()
    time = torch.tensor([0.3])
    original = model(
        batch["pos"],
        time,
        batch["size"],
        batch["mask"],
        batch["is_port"],
        batch["adjacency"],
        batch["edge_features"],
    )
    shuffled = model(time=time, x_t=permuted["pos"], **{k: v for k, v in permuted.items() if k != "pos"})
    assert torch.allclose(original, shuffled[:, inverse], atol=1e-5)

