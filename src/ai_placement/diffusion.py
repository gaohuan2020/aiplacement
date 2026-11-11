"""Official AttGNN backbone with a budgeted training / sampling adapter.

The backbone is imported unchanged from the pinned author checkout. The data
distribution, fixed-node clamping, DDIM acceleration, and guidance wrapper here
are explicit adaptations, not a claim of matching the paper's trained results.
"""

from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data

from .netlist import Netlist

UPSTREAM_SHA = "6973e90ee1afc345b56da486bbf7dc9772ada1a4"


def condition(graph: Netlist, device="cpu", conditioning_v2=False) -> Data:
    edges, attrs = [], []
    scale = np.array([graph.width, graph.height])
    for net in graph.nets:
        src = net.pins[0]
        for dst in net.pins[1:]:
            if src.node == dst.node:
                continue
            a = np.r_[
                np.array([src.dx, src.dy]) * 2 / scale, np.array([dst.dx, dst.dy]) * 2 / scale
            ]
            edges.extend([(src.node, dst.node), (dst.node, src.node)])
            reverse = np.r_[a[2:], a[:2]]
            if conditioning_v2:
                weight = np.log1p(net.weight)
                a = np.r_[a, weight]
                reverse = np.r_[reverse, weight]
            attrs.extend([a, reverse])
    if not edges:  # Upstream BatchWrapper cannot reshape a zero-length edge_attr.
        edges = [(0, 0)]
        attrs = [np.zeros(5 if conditioning_v2 else 4)]
    features = graph.sizes * 2 / scale
    if conditioning_v2:
        density = float(np.prod(graph.sizes, axis=1).sum() / scale.prod())
        features = np.c_[
            features,
            [n.kind == "macro" for n in graph.nodes],
            [n.kind in ("stdcell", "soft_macro") for n in graph.nodes],
            np.full(len(graph.nodes), np.log(graph.width / graph.height)),
            np.full(len(graph.nodes), density),
        ]
    return Data(
        x=torch.tensor(features, dtype=torch.float32, device=device),
        edge_index=torch.tensor(edges, dtype=torch.long, device=device).T.contiguous(),
        edge_attr=torch.tensor(np.array(attrs), dtype=torch.float32, device=device),
        fixed=torch.tensor(graph.fixed, device=device),
        reference=torch.tensor(graph.positions * 2 / scale - 1, dtype=torch.float32, device=device),
    )


class Denoiser(nn.Module):
    def __init__(
        self,
        size="small",
        device="cpu",
        upstream="vendor/chipdiffusion",
        attention=True,
        encodings=True,
        mlp=True,
        conditioning_v2=False,
    ):
        super().__init__()
        root = Path(upstream).resolve()
        if not (root / "diffusion/networks/gnn.py").is_file():
            raise FileNotFoundError(
                "Author code missing: run uv run python scripts/fetch_upstreams.py"
            )
        import subprocess

        revision = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
        if revision != UPSTREAM_SHA:
            raise ValueError(f"Unpinned author source {revision}; expected {UPSTREAM_SHA}")
        if str(root / "diffusion") not in sys.path:
            sys.path.insert(0, str(root / "diffusion"))
        AttGNN = importlib.import_module("networks.gnn").AttGNN
        widths = {
            "small": (64, [64, 64], [32, 32]),
            "medium": (128, [256, 256], [32, 32]),
            "large": (256, [256] * 3, [256] * 3),
        }
        hidden, res, att = widths[size]
        self.config = {
            "size": size,
            "attention": attention,
            "encodings": encodings,
            "mlp": mlp,
            "conditioning_v2": conditioning_v2,
        }
        self.net = AttGNN(
            in_node_features=2,
            out_node_features=2,
            hidden_size=hidden,
            hidden_node_features=res,
            attention_node_features=att if attention else [0] * len(att),
            cond_node_features=6 if conditioning_v2 else 2,
            edge_features=5 if conditioning_v2 else 4,
            layers_per_block=2,
            t_encoding_dim=32,
            input_encoding_dim=32 if encodings else 0,
            conv_params={"layer_type": "gat", "heads": 4, "concat": True},
            num_heads=4,
            mlp_num_layers=2 if mlp else 0,
            mlp_size_factor=4,
            ff_num_layers=2,
            ff_size_factor=1,
            att_implementation="default",
            dir_att_input=True,
            device=device,
            mask_key="fixed" if conditioning_v2 else None,
        ).to(device)

    def forward(self, x, t, cond):
        freq = torch.exp(-np.log(10000) * torch.arange(16, device=x.device) / 16)
        angle = t.float()[:, None] * freq
        return self.net(x, cond, torch.cat([angle.cos(), angle.sin()], dim=-1)).float()


def cosine_schedule(steps=1000, device="cpu"):
    t = torch.linspace(0, steps, steps + 1, device=device, dtype=torch.float64)
    alpha = torch.cos((t / steps + 0.008) / 1.008 * np.pi / 2) ** 2
    alpha = alpha / alpha[0]
    beta = (1 - alpha[1:] / alpha[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - beta, dim=0).float()


def potential_data(graph, device, dtype=torch.float32):
    ids, net_ids, offsets = [], [], []
    for k, net in enumerate(graph.nets):
        for p in net.pins:
            ids.append(p.node)
            net_ids.append(k)
            offsets.append([p.dx * 2 / graph.width, p.dy * 2 / graph.height])
    return {
        "ids": torch.tensor(ids, dtype=torch.long, device=device),
        "net_ids": torch.tensor(net_ids, dtype=torch.long, device=device),
        "offsets": torch.tensor(offsets, dtype=dtype, device=device).reshape(-1, 2),
        "weights": torch.tensor([n.weight for n in graph.nets], dtype=dtype, device=device),
    }


def potentials(x, graph, device, cached=None):
    """Differentiable normalized hypernet HPWL, rectangle overlap and boundary cost."""
    sizes = torch.tensor(
        graph.sizes * 2 / [graph.width, graph.height], device=device, dtype=x.dtype
    )
    half = sizes / 2
    diff = (x[:, None] - x[None, :]).abs()
    extent = torch.relu(half[:, None] + half[None, :] - diff)
    signed_penetration = extent.amin(dim=-1)
    mask = torch.triu(torch.ones(len(x), len(x), device=device, dtype=torch.bool), diagonal=1)
    positive = sizes.prod(dim=-1) > 0
    mask = mask & positive[:, None] & positive[None, :]
    overlap = (signed_penetration[mask] ** 2).sum()
    bound = (torch.relu(x + half - 1) ** 2 + torch.relu(-1 - x + half) ** 2)[positive].sum()
    wire = x.sum() * 0
    if graph.nets:
        cached = potential_data(graph, device, x.dtype) if cached is None else cached
        p = x[cached["ids"]] + cached["offsets"]
        index = cached["net_ids"][:, None].expand(-1, 2)
        low = torch.full((len(graph.nets), 2), float("inf"), device=device, dtype=x.dtype)
        high = torch.full_like(low, -float("inf"))
        low = low.scatter_reduce(0, index, p, reduce="amin", include_self=True)
        high = high.scatter_reduce(0, index, p, reduce="amax", include_self=True)
        # Physical HPWL up to one global scale, also for non-square child regions.
        axis_scale = torch.tensor([graph.width, graph.height], device=device, dtype=x.dtype)
        axis_scale = axis_scale / axis_scale.max()
        wire = (((high - low) * axis_scale).sum(dim=-1) * cached["weights"]).sum()
    return overlap + bound, wire


class Sampler:
    def __init__(
        self, checkpoint, steps=50, guidance="joint", device=None, upstream="vendor/chipdiffusion"
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        saved = torch.load(checkpoint, map_location=self.device, weights_only=True)
        if saved.get("format") != "ai-placement-v1" or saved.get("trained_steps", 0) < 1:
            raise ValueError(
                "Not a trained ai-placement checkpoint; weights will not fall back to random"
            )
        self.model = Denoiser(**saved["model_config"], device=self.device, upstream=upstream)
        self.model.load_state_dict(saved["model"], strict=True)
        self.model.eval()
        if guidance not in ("none", "legality", "joint") or not 1 <= steps <= 1000:
            raise ValueError("Invalid guidance or sampling step count")
        self.steps, self.guidance = steps, guidance
        self.checkpoint = str(Path(checkpoint).resolve())
        self.trained_steps = saved["trained_steps"]

    def __call__(self, graph: Netlist, seed=0):
        if len(graph.nodes) > 128:
            raise ValueError("Sampler graph exceeds 128-node budget")
        device = self.device
        torch.set_num_threads(4)
        cond = condition(graph, device, self.model.config["conditioning_v2"])
        cached = potential_data(graph, device)
        generator = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((1, len(graph.nodes), 2), generator=generator, device=device)
        x[:, cond.fixed] = cond.reference[cond.fixed]
        alpha = cosine_schedule(device=device)
        times = np.linspace(999, 0, self.steps, dtype=int)
        lagrange = 1.0
        for k, t in enumerate(times):
            with torch.no_grad():
                eps = self.model(x, torch.tensor([t], device=device), cond)
                a = alpha[t]
                x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1.5, 1.5)
                x0[:, cond.fixed] = cond.reference[cond.fixed]
            if self.guidance != "none" and t < 800:
                for _ in range(3):
                    with torch.enable_grad():
                        z = x0[0].detach().requires_grad_(True)
                        leg, wire = potentials(z, graph, device, cached)
                        cost = lagrange * leg
                        if self.guidance == "joint":
                            cost = cost + 0.001 * wire
                        grad = torch.autograd.grad(cost, z)[0].clamp(-1, 1)
                        grad[cond.fixed] = 0
                    with torch.no_grad():
                        x0 = (z - 0.02 * grad).unsqueeze(0)
                        x0[:, cond.fixed] = cond.reference[cond.fixed]
                        lagrange = min(100, lagrange + 0.05 * float(leg.detach()))
            with torch.no_grad():
                x0[:, cond.fixed] = cond.reference[cond.fixed]
                nxt = alpha[times[k + 1]] if k + 1 < len(times) else torch.ones((), device=device)
                x = nxt.sqrt() * x0 + (1 - nxt).sqrt() * eps
                x[:, cond.fixed] = cond.reference[cond.fixed]
        return (x[0].cpu().numpy() + 1) / 2 * [graph.width, graph.height]


def train(
    dataset,
    output,
    steps=500,
    batch_size=8,
    size="small",
    seed=0,
    lr=2e-4,
    device=None,
    resume=None,
    upstream="vendor/chipdiffusion",
    **ablations,
):
    if steps < 1 or batch_size < 1:
        raise ValueError("Positive training steps and batch size required")
    device = device or "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested but no CUDA device is available")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(seed)
    root = Path(dataset)
    manifest = json.loads((root / "manifest.json").read_text())
    train_records = [r for r in manifest["samples"] if r["split"] == "train"]
    val_records = [r for r in manifest["samples"] if r["split"] == "val"]
    if not train_records or not val_records:
        raise ValueError("Separate nonempty train and val splits required")
    if {r["fingerprint"] for r in train_records} & {r["fingerprint"] for r in val_records}:
        raise ValueError("Train/val structural leakage detected")
    if {r["parent_id"] for r in train_records} & {r["parent_id"] for r in val_records}:
        raise ValueError("Train/val parent circuit leakage detected")
    graphs = [Netlist.load(root / r["path"]) for r in train_records]
    for record, graph in zip(train_records, graphs, strict=True):
        if graph.fingerprint() != record["fingerprint"]:
            raise ValueError(f"Dataset changed since manifest was written: {record['path']}")
    if any(len(g.nodes) > 128 for g in graphs):
        raise ValueError("Training graph exceeds 128-node budget")
    if any(g.fixed.all() for g in graphs):
        raise ValueError("Training requires movable objects in every graph")
    conditioning_v2 = ablations.get("conditioning_v2", False)
    conds = [condition(g, device, conditioning_v2) for g in graphs]
    model = Denoiser(size, device, upstream, **ablations)
    if str(next(model.parameters()).device).split(":")[0] != device:
        raise RuntimeError("Model parameters are not on the requested training device")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    trained = 0
    if resume:
        state = torch.load(resume, map_location=device, weights_only=True)
        saved_config = {"conditioning_v2": False, **state["model_config"]}
        if saved_config != model.config:
            raise ValueError("Resume model configuration mismatch")
        if state["dataset_manifest"] != manifest:
            raise ValueError("Resume dataset manifest mismatch")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        trained = state["trained_steps"]
        torch.set_rng_state(state["torch_rng"].cpu())
        rng.bit_generator.state = json.loads(state["numpy_rng"])
        if device == "cuda" and "cuda_rng" in state:
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
    alpha = cosine_schedule(device=device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "latest.pt").exists() and not resume:
        raise FileExistsError("Checkpoint exists; use --resume or a new output directory")
    history = state["history"] if resume else []
    start = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        cond = conds[int(rng.integers(len(conds)))]
        x0 = cond.reference.unsqueeze(0).expand(batch_size, -1, -1)
        t = torch.randint(0, 1000, (batch_size,), device=device)
        noise = torch.randn_like(x0)
        a = alpha[t][:, None, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * noise
        xt[:, cond.fixed] = x0[:, cond.fixed]
        prediction = model(xt, t, cond)
        loss = (prediction[:, ~cond.fixed] - noise[:, ~cond.fixed]).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite denoising loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == steps:
            model.eval()
            # Independent validation noise and no gradient update on held-out graphs.
            with torch.no_grad(), torch.random.fork_rng(devices=[0] if device == "cuda" else []):
                torch.manual_seed(12345)
                val_losses = []
                for r in val_records[:8]:
                    c = condition(Netlist.load(root / r["path"]), device, conditioning_v2)
                    tval = torch.tensor([500], device=device)
                    eps = torch.randn((1, len(c.x), 2), device=device)
                    a = alpha[tval][:, None, None]
                    noisy = a.sqrt() * c.reference[None] + (1 - a).sqrt() * eps
                    noisy[:, c.fixed] = c.reference[c.fixed]
                    pred = model(noisy, tval, c)
                    val_losses.append(float((pred[:, ~c.fixed] - eps[:, ~c.fixed]).square().mean()))
            record = {
                "step": trained + step,
                "train_loss": float(loss.detach()),
                "val_loss": float(np.mean(val_losses)),
                "seconds": time.perf_counter() - start,
            }
            history.append(record)
            print(json.dumps(record), flush=True)
            payload = {
                "format": "ai-placement-v1",
                "model_config": model.config,
                "upstream_sha": UPSTREAM_SHA,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "trained_steps": trained + step,
                "dataset_manifest": manifest,
                "seed": seed,
                "training_device": device,
                "gpu_name": torch.cuda.get_device_name() if device == "cuda" else None,
                "torch_version": str(torch.__version__),
                "cuda_version": torch.version.cuda,
                "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20
                if device == "cuda"
                else 0,
                "torch_rng": torch.get_rng_state(),
                "numpy_rng": json.dumps(rng.bit_generator.state),
                "history": history,
                "adaptations": [
                    "tiling synthetic data",
                    "fixed-node clamping",
                    "DDIM evaluation",
                    "custom guidance",
                ],
            }
            if device == "cuda":
                payload["cuda_rng"] = torch.cuda.get_rng_state_all()
            temporary = output / "latest.tmp"
            torch.save(payload, temporary)
            temporary.replace(output / "latest.pt")
            (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    return {
        "checkpoint": str(output / "latest.pt"),
        "trained_steps": trained + steps,
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": device,
        "gpu_name": torch.cuda.get_device_name() if device == "cuda" else None,
        "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20
        if device == "cuda"
        else 0,
        "seconds": time.perf_counter() - start,
        "last": history[-1],
    }
