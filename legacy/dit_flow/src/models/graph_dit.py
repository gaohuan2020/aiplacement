from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class GraphDiTConfig:
    hidden_dim: int = 256
    depth: int = 6
    heads: int = 8
    graph_layers: int = 2
    fourier_dim: int = 32
    dropout: float = 0.0


def sinusoidal_embedding(value: torch.Tensor, dimension: int) -> torch.Tensor:
    half = dimension // 2
    frequencies = torch.exp(
        -math.log(10_000) * torch.arange(half, device=value.device) / max(half - 1, 1)
    )
    angles = value[..., None] * frequencies
    embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    return embedding[..., :dimension]


def coordinate_fourier(pos: torch.Tensor, dimension: int) -> torch.Tensor:
    if dimension % 4:
        raise ValueError("fourier_dim must be divisible by four")
    bands = dimension // 4
    frequencies = (2 ** torch.arange(bands, device=pos.device, dtype=pos.dtype)) * math.pi
    angles = pos[..., None] * frequencies
    encoded = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    return encoded.flatten(start_dim=-2)


class EdgeGraphLayer(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.self_projection = nn.Linear(hidden_dim, hidden_dim)
        self.neighbor_projection = nn.Linear(hidden_dim, hidden_dim)
        self.edge_projection = nn.Linear(4, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.activation = nn.SiLU()

    def forward(
        self,
        hidden: torch.Tensor,
        adjacency: torch.Tensor,
        edge_features: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        degree = adjacency.sum(dim=-1, keepdim=True).clamp_min(1)
        neighbor = torch.bmm(adjacency, self.neighbor_projection(hidden)) / degree
        edge_message = (self.edge_projection(edge_features) * adjacency[..., None]).sum(dim=2) / degree
        update = self.self_projection(hidden) + neighbor + edge_message
        hidden = self.norm(hidden + self.activation(update))
        return hidden * mask[..., None]


class DiTBlock(nn.Module):
    def __init__(self, hidden_dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.attention = nn.MultiheadAttention(
            hidden_dim, heads, dropout=dropout, batch_first=True
        )
        self.norm_mlp = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, hidden_dim * 6))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    @staticmethod
    def _modulate(
        hidden: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        return hidden * (1 + scale[:, None]) + shift[:, None]

    def forward(
        self, hidden: torch.Tensor, condition: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.modulation(condition).chunk(
            6, dim=-1
        )
        attention_input = self._modulate(self.norm_attention(hidden), shift_a, scale_a)
        attention_output = self.attention(
            attention_input,
            attention_input,
            attention_input,
            key_padding_mask=~mask,
            need_weights=False,
        )[0]
        hidden = hidden + gate_a[:, None] * attention_output
        mlp_input = self._modulate(self.norm_mlp(hidden), shift_m, scale_m)
        hidden = hidden + gate_m[:, None] * self.mlp(mlp_input)
        return hidden * mask[..., None]


class GraphDiT(nn.Module):
    def __init__(self, config: GraphDiTConfig) -> None:
        super().__init__()
        self.config = config
        hidden_dim = config.hidden_dim
        self.static_projection = nn.Linear(3, hidden_dim)
        self.graph_layers = nn.ModuleList(
            [EdgeGraphLayer(hidden_dim) for _ in range(config.graph_layers)]
        )
        self.dynamic_projection = nn.Linear(2 + config.fourier_dim, hidden_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [DiTBlock(hidden_dim, config.heads, config.dropout) for _ in range(config.depth)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.output = nn.Linear(hidden_dim, 2)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(
        self,
        x_t: torch.Tensor,
        time: torch.Tensor,
        size: torch.Tensor,
        mask: torch.Tensor,
        is_port: torch.Tensor,
        adjacency: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:
        static = torch.cat([size, is_port[..., None].to(size.dtype)], dim=-1)
        graph_condition = self.static_projection(static)
        for layer in self.graph_layers:
            graph_condition = layer(graph_condition, adjacency, edge_features, mask)

        dynamic = torch.cat([x_t, coordinate_fourier(x_t, self.config.fourier_dim)], dim=-1)
        hidden = self.dynamic_projection(dynamic) + graph_condition
        time_condition = self.time_mlp(
            sinusoidal_embedding(time, self.config.hidden_dim).to(hidden.dtype)
        )
        for block in self.blocks:
            hidden = block(hidden, time_condition, mask)
        velocity = self.output(self.final_norm(hidden))
        movable = mask & ~is_port
        return velocity * movable[..., None]

