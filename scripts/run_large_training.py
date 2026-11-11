"""Persistent GPU training with validation-only model selection and final test."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import yaml


def dump(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def rank(summary):
    ratio = summary["legal_hpwl_ratio_mean"]
    return (-summary["final_legal_count"], ratio if ratio is not None else float("inf"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/train-large-matched.yaml")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    out, dataset = Path(cfg["output"]), Path(cfg["dataset"])
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "status.json"
    lock = out / "runner.pid"
    if lock.exists():
        previous = int(lock.read_text())
        try:
            os.kill(previous, 0)
        except ProcessLookupError:
            pass
        else:
            raise RuntimeError(f"Training runner already active: PID {previous}")
    lock.write_text(str(os.getpid()))
    tick = time.perf_counter()
    state = {"pid": os.getpid(), "config": cfg, "phase": "preparing", "trained_steps": 0}

    def status(phase, **details):
        state.update(phase=phase, wall_seconds=time.perf_counter() - tick, **details)
        dump(status_path, state)
        print(json.dumps({"phase": phase, **details}), flush=True)

    try:
        saved = out / "job-config.json"
        if saved.exists() and json.loads(saved.read_text()) != cfg:
            raise ValueError("Job configuration changed; use a new output directory")
        if (out / "latest.pt").exists() and not args.resume:
            raise ValueError("Checkpoint exists; explicitly pass --resume")
        dump(saved, cfg)
        sources = {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                *sorted(Path("src/ai_placement").glob("*.py")),
                Path("scripts/run_large_training.py"),
                Path("scripts/evaluate_model.py"),
            ]
        }
        source_path = out / "source-hashes.json"
        if source_path.exists() and json.loads(source_path.read_text()) != sources:
            raise ValueError("Training source changed; use a new output directory")
        dump(source_path, sources)
        while not (dataset / "manifest.json").exists():
            status("waiting_for_dataset")
            generation_lock = dataset / ".generation.lock"
            if not generation_lock.exists():
                raise RuntimeError("Dataset is incomplete and no generator is running")
            os.kill(int(generation_lock.read_text()), 0)
            time.sleep(10)
        import torch

        from ai_placement.diffusion import train

        if cfg["device"] != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("This training job requires CUDA")
        state["gpu_name"] = torch.cuda.get_device_name()
        checkpoint = out / "latest.pt"
        current = (
            torch.load(checkpoint, map_location="cpu", weights_only=True)["trained_steps"]
            if checkpoint.exists()
            else 0
        )
        evaluations = (
            json.loads((out / "layout-validation.json").read_text())
            if (out / "layout-validation.json").exists()
            else []
        )
        best = min(evaluations, key=rank) if evaluations else None
        if best is not None:
            best_file = out / "best-layout.pt"
            if (
                not best_file.exists()
                or hashlib.sha256(best_file.read_bytes()).hexdigest() != best["checkpoint_sha256"]
            ):
                shutil.copyfile(out / f"step-{best['trained_steps']}.pt", best_file)

        def evaluate(checkpoint_path, split, directory, graphs, seeds):
            command = [
                sys.executable,
                "scripts/evaluate_model.py",
                str(dataset),
                str(checkpoint_path),
                "--output",
                str(directory),
                "--split",
                split,
                "--limit",
                str(graphs),
                "--samples",
                str(seeds),
                "--steps",
                str(cfg["sampling_steps"]),
                "--guidance",
                "joint",
                "--device",
                "cuda",
                "--balanced",
            ]
            log = directory.with_suffix(".log")
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("w") as stream:
                subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
            return json.loads((directory / "summary.json").read_text())

        for milestone in cfg["milestones"]:
            if milestone > cfg["target_steps"]:
                continue
            if milestone > current:
                status("training", trained_steps=current, target_milestone=milestone)
                result = train(
                    dataset,
                    out,
                    steps=milestone - current,
                    batch_size=cfg["batch_size"],
                    size=cfg["size"],
                    seed=cfg["seed"],
                    lr=cfg["lr"],
                    device="cuda",
                    resume=checkpoint if checkpoint.exists() else None,
                    conditioning_v2=cfg["conditioning_v2"],
                    cache_size=cfg["cache_size"],
                    validation_every=cfg["validation_every"],
                    validation_samples=cfg["validation_samples"],
                    validation_balanced=True,
                )
                current = result["trained_steps"]
                dump(out / "last-training-summary.json", result)
            if current != milestone or any(r["trained_steps"] == milestone for r in evaluations):
                continue
            snapshot = out / f"step-{milestone}.pt"
            shutil.copyfile(checkpoint, snapshot)
            torch.cuda.empty_cache()
            status("layout_validation", trained_steps=current)
            directory = out / f"validation-step-{milestone}"
            if directory.exists():
                if (directory / "summary.json").exists():
                    summary = json.loads((directory / "summary.json").read_text())
                else:
                    directory.rename(
                        out / f"validation-step-{milestone}-incomplete-{int(time.time())}"
                    )
                    summary = evaluate(
                        snapshot,
                        "val",
                        directory,
                        cfg["layout_validation_graphs"],
                        cfg["layout_validation_seeds"],
                    )
            else:
                summary = evaluate(
                    snapshot,
                    "val",
                    directory,
                    cfg["layout_validation_graphs"],
                    cfg["layout_validation_seeds"],
                )
            evaluations.append(summary)
            dump(out / "layout-validation.json", evaluations)
            if best is None or rank(summary) < rank(best):
                best = summary
                shutil.copyfile(snapshot, out / "best-layout.pt")
                dump(
                    out / "best-layout-selection.json",
                    {
                        "criterion": "validation legal count first, then legal-only HPWL ratio; test not used",
                        "validation": best,
                    },
                )
            status(
                "milestone_complete",
                trained_steps=current,
                best_layout_steps=best["trained_steps"],
                validation_legal_rate=summary["final_legal_rate"],
            )
        if current != cfg["target_steps"]:
            raise RuntimeError("Target steps must be included in milestones")
        status("final_test", trained_steps=current)
        directory = out / "test-best-layout"
        if not (directory / "summary.json").exists():
            if directory.exists():
                directory.rename(out / f"test-incomplete-{int(time.time())}")
            evaluate(
                out / "best-layout.pt", "test", directory, cfg["test_graphs"], cfg["test_seeds"]
            )
        status(
            "complete",
            trained_steps=current,
            best_layout_steps=best["trained_steps"],
            final_test_summary=str(directory / "summary.json"),
        )
    except BaseException as exc:
        status("failed", error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
