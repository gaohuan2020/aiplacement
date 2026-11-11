> 历史版本快照：来自原 main 提交 `695626d6720eb7d76e1f557b7b5d935b65bf4f08`。此目录保留 DiT + Flow Matching 实现及原始说明；当前 DDPM + AttGNN 版本见[项目 README](../../README.md)。旧版依赖、权重和路径独立，本次回归不覆盖此目录。

# DiT Flow Chip Placement

Standalone small-scale reproduction of *Chip Placement with Diffusion Models* using
a graph-conditioned Diffusion Transformer and conditional Flow Matching.

## Quick start

Run from this directory with the workspace environment:

```bash
PYTHONPATH=. ../.venv/bin/python scripts/generate_data.py
PYTHONPATH=. ../.venv/bin/python scripts/visualize_dataset.py
PYTHONPATH=. ../.venv/bin/python scripts/train.py
PYTHONPATH=. ../.venv/bin/python scripts/sample.py \
  --checkpoint outputs/runs/smoke/checkpoint.pt
```

For a fast overfit check:

```bash
PYTHONPATH=. ../.venv/bin/python scripts/overfit_check.py
```

Run tests:

```bash
PYTHONPATH=. ../.venv/bin/python -m pytest
```

## Larger dataset

`configs/large_50k.yaml` builds 50k graphs under `outputs/dataset_50k`:

```bash
PYTHONPATH=. ../.venv/bin/python scripts/generate_data.py --config configs/large_50k.yaml
PYTHONPATH=. ../.venv/bin/python scripts/visualize_dataset.py \
  --data-root outputs/dataset_50k --output-dir outputs/data_preview_50k
PYTHONPATH=. ../.venv/bin/python scripts/train.py --config configs/large_50k.yaml
```

Splits are matched in distribution by a k-d style stratification over node count,
edge count, density and edge scale at once, so train/val/test stay interchangeable.
`metadata.json` records the per-split Kolmogorov-Smirnov distances under
`split_consistency` (below 0.01 at 50k, versus ~0.02 for a random split), and
`split_distributions.png` overlays the per-split histograms.

Aggregate metrics for a checkpoint, including the train/test gap:

```bash
PYTHONPATH=. ../.venv/bin/python scripts/evaluate.py \
  --checkpoint outputs/runs/large_50k/checkpoint.pt --data-root outputs/dataset_50k
```

Generated data is saved as PyTorch Geometric `Data` objects. Data previews,
distribution plots, training curves, ODE trajectories, predictions and checkpoints
are all written below `outputs/`.
