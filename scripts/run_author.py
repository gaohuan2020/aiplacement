"""Run the author's full training/evaluation path with strict checkpoint loading.

This launcher preserves upstream files. Hydra overrides after -- are passed through.
Checkpoint loading explicitly fails on mismatches instead of upstream's silent random
weight fallback. Only state dictionaries and primitive values are deserialized.
"""

import argparse
import os
import runpy
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["generate", "train", "eval"])
    p.add_argument("--checkpoint")
    args, overrides = p.parse_known_args()
    if overrides and overrides[0] == "--":
        overrides = overrides[1:]
    if args.mode == "eval" and not args.checkpoint:
        p.error("eval requires --checkpoint; random-weight fallback is disabled")
    checkpoint = str(Path(args.checkpoint).resolve()) if args.checkpoint else None
    root = Path(__file__).resolve().parents[1] / "vendor/chipdiffusion"
    os.chdir(root)
    folder = "data-gen" if args.mode == "generate" else "diffusion"
    sys.path[:0] = [str(root / folder), str(root)]
    import common
    import torch

    torch.set_num_threads(4)

    def strict_load(self, path_override=None, filter_keys=None):
        path = path_override or self.ckpt_path
        if not path or not Path(path).exists():
            if args.mode == "eval" or path_override:
                raise FileNotFoundError(f"Checkpoint required: {path}")
            return False
        state = torch.load(path, map_location="cpu", weights_only=True)
        for key, obj in self.models.items():
            if filter_keys and key not in filter_keys:
                continue
            if key not in state:
                raise KeyError(f"Checkpoint has no {key}")
            if hasattr(obj, "load_state_dict"):
                if isinstance(obj, torch.nn.Module):
                    obj.load_state_dict(state[key], strict=True)
                else:
                    obj.load_state_dict(state[key])
            elif hasattr(obj, "load"):
                obj.load(state[key])
            else:
                raise TypeError(f"Cannot restore {key}")
        self.ckpt = state
        print(f"Strict checkpoint loaded: {path}", flush=True)
        return True

    common.Checkpointer.load = strict_load
    script = {
        "generate": "data-gen/generate.py",
        "train": "diffusion/train_graph.py",
        "eval": "diffusion/eval.py",
    }[args.mode]
    base = ["logger.wandb=False"]
    if args.mode != "generate":
        # Equivalent standard attention math, avoiding an old SM80/90-only kernel selector.
        base.append("model.backbone_params.att_implementation=default")
    if checkpoint:
        base.append(f"from_checkpoint={checkpoint}")
    sys.argv = [str(root / script)] + base + overrides
    runpy.run_path(str(root / script), run_name="__main__")


if __name__ == "__main__":
    main()
