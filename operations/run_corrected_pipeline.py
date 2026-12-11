#!/usr/bin/env python3
"""Persistent, resumable, stage-gated RocketTile corrected pipeline.

Machine paths, experiment identity, integrity expectations and the run budget
live in a YAML/JSON profile (default:
``operations/configs/rockettile-phase1-1530.yaml``; override with
``--config``).  The code below is reusable pipeline logic; algorithm
hyperparameters (batch size, learning rate, sampling steps, validation
cadence) remain code constants.  Paths in a profile are resolved against
``root`` when relative; integrity expectations (graph/trace SHA-256, sample
counts, baseline HPWL) stay explicit and fail closed instead of being silently
relaxed.

Precedence: CLI options > ``RKT_*`` environment variables > profile > built-in
defaults.  ``--root`` relocates the whole layout (``experiments/``,
``checkpoints/``, ``datasets/``) without editing source.

Stages (each gated on the previous one's success; re-running resumes):
  1 hierarchy   validate the promoted 1,530-record Phase-1 trace
  2 dataset     validate the promoted Phase-1 dataset; emission is bypassed
  3 train       warm start from the 9,500-step RocketTile checkpoint
  4 select      best checkpoint by held-out denoising loss (best-denoising.pt)
  5 inference   full-design replay, paired seeds per candidate checkpoint
  6 legalize    row/site legalization + independent verification
  7 evaluate    HPWL statistics, comparison with 9.202B, handoff report

State lives in the experiment directory as JSON plus one marker file per stage,
so an interrupted run continues where it stopped and never redoes a finished
stage. A failed stage stops the pipeline (no invalid downstream stage runs).
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

_PIPELINE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PIPELINE_DIR.parent
# The default layout keeps experiments/, checkpoints/, datasets/ and envs/ two
# directories above the repository.  Any machine can override it with --root.
_DEFAULT_ROOT = _REPO_ROOT.parents[1] if len(_REPO_ROOT.parents) > 1 else _REPO_ROOT.parent
_DEFAULT_CONFIG = _PIPELINE_DIR / "configs" / "rockettile-phase1-1530.yaml"

PROFILE_KEYS = {
    "root", "repo", "experiment", "checkpoint", "graph", "graph_sha", "warm_start",
    "dataset", "hierarchy", "ai_placement", "python", "candidate", "trace_sha",
    "expected_records", "expected_samples", "expected_splits", "expected_unique_val",
    "expected_root_train", "baseline_hpwl", "seeds", "steps", "patience", "workers",
    "threads", "device",
}
REQUIRED_PROFILE_KEYS = (
    "experiment", "checkpoint", "graph", "graph_sha", "warm_start", "candidate",
    "hierarchy", "trace_sha", "expected_records", "expected_samples", "expected_splits",
    "expected_unique_val", "expected_root_train", "baseline_hpwl", "seeds",
    "ai_placement", "python",
)
ENV_OVERRIDES = {
    "root": "RKT_ROOT",
    "device": "RKT_DEVICE",
    "steps": "RKT_STEPS",
    "patience": "RKT_PATIENCE",
    "workers": "RKT_WORKERS",
    "threads": "RKT_THREADS",
}


class ConfigError(RuntimeError):
    """The pipeline configuration is missing, malformed or contradictory."""


def _blank(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _as_int(name: str, value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{name} must be an integer, got {value!r}") from None


def _read_profile(path: Path) -> dict:
    if not path.is_file():
        raise ConfigError(f"pipeline config not found: {path}")
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ConfigError(f"cannot parse pipeline config {path}: {error}") from error
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ConfigError(f"pipeline config {path} must contain a mapping")
    unknown = sorted(set(payload) - PROFILE_KEYS)
    if unknown:
        raise ConfigError(
            f"unknown pipeline config keys in {path}: {', '.join(unknown)}; "
            f"allowed keys: {', '.join(sorted(PROFILE_KEYS))}"
        )
    return payload


CONFIG_FIELDS = (
    "root", "repo", "experiment", "checkpoint", "graph", "graph_sha", "warm_start",
    "dataset", "hierarchy", "ai_placement", "python", "candidate", "trace_sha",
    "expected_records", "expected_samples", "expected_splits", "expected_unique_val",
    "expected_root_train", "baseline_hpwl", "seeds", "steps", "patience", "workers",
    "threads", "device",
)
_PATH_FIELDS = ("root", "repo", "experiment", "checkpoint", "graph", "warm_start",
                "dataset", "hierarchy", "ai_placement", "python")


class Config:
    """Resolved pipeline configuration (all paths absolute)."""

    def __init__(self, **values):
        for key in CONFIG_FIELDS:
            setattr(self, key, values[key])

    @classmethod
    def from_sources(cls, config_path=None, cli=None) -> "Config":
        cli = {key: value for key, value in (cli or {}).items() if value is not None}
        merged = {"root": None, "repo": None, "device": "cpu",
                  "steps": 30000, "patience": 8, "workers": 12, "threads": 8}
        merged.update(_read_profile(Path(config_path) if config_path else _DEFAULT_CONFIG))
        for key, name in ENV_OVERRIDES.items():
            value = os.environ.get(name)
            if not _blank(value):
                merged[key] = value
        merged.update(cli)

        missing = sorted(key for key in REQUIRED_PROFILE_KEYS if _blank(merged.get(key)))
        if missing:
            raise ConfigError(
                "missing required pipeline config values: "
                + ", ".join(missing)
                + f"; add them to {Path(config_path) if config_path else _DEFAULT_CONFIG}"
                + " or pass the matching CLI option"
            )

        root = (Path(str(merged["root"])).expanduser() if not _blank(merged.get("root"))
                else _DEFAULT_ROOT)
        repo = (Path(str(merged["repo"])).expanduser() if not _blank(merged.get("repo"))
                else _REPO_ROOT)
        root = root.resolve()
        if not repo.is_absolute():
            repo = root / repo

        def path_of(key: str) -> Path:
            value = Path(str(merged[key])).expanduser()
            return value if value.is_absolute() else (root / value)

        hierarchy = path_of("hierarchy")
        dataset = (path_of("dataset") if not _blank(merged.get("dataset"))
                   else hierarchy / "dataset")
        splits = merged["expected_splits"]
        if not isinstance(splits, dict) or set(splits) != {"train", "val", "test"}:
            raise ConfigError(
                "expected_splits must be a mapping with exactly train, val and test counts"
            )
        seeds = merged["seeds"]
        if not isinstance(seeds, (list, tuple)) or not seeds:
            raise ConfigError("seeds must be a non-empty list of integers")
        return cls(
            root=root,
            repo=repo.resolve(),
            experiment=path_of("experiment"),
            checkpoint=path_of("checkpoint"),
            graph=path_of("graph"),
            graph_sha=str(merged["graph_sha"]).strip(),
            warm_start=path_of("warm_start"),
            dataset=dataset,
            hierarchy=hierarchy,
            ai_placement=path_of("ai_placement"),
            python=path_of("python"),
            candidate=str(merged["candidate"]),
            trace_sha=str(merged["trace_sha"]).strip(),
            expected_records=_as_int("expected_records", merged["expected_records"]),
            expected_samples=_as_int("expected_samples", merged["expected_samples"]),
            expected_splits={key: _as_int(f"expected_splits.{key}", value)
                             for key, value in splits.items()},
            expected_unique_val=_as_int("expected_unique_val", merged["expected_unique_val"]),
            expected_root_train=_as_int("expected_root_train", merged["expected_root_train"]),
            baseline_hpwl=_as_int("baseline_hpwl", merged["baseline_hpwl"]),
            seeds=tuple(_as_int("seeds", value) for value in seeds),
            steps=_as_int("steps", merged["steps"]),
            patience=_as_int("patience", merged["patience"]),
            workers=_as_int("workers", merged["workers"]),
            threads=_as_int("threads", merged["threads"]),
            device=str(merged["device"]),
        )

    def to_dict(self) -> dict:
        payload = {key: getattr(self, key) for key in CONFIG_FIELDS}
        for key in _PATH_FIELDS:
            payload[key] = str(payload[key])
        payload["seeds"] = list(self.seeds)
        return payload


DEVICE_REQUEST = "cpu"
_DEVICE_PLAN = None


def _apply(config: Config) -> None:
    """Publish one resolved configuration to the stage functions."""
    global ROOT, REPO, EXP, CKPT, GRAPH, GRAPH_SHA, WARM, DATASET, HIER, CANDIDATE
    global TRACE_SHA, EXPECTED_RECORDS, EXPECTED_SAMPLES, EXPECTED_SPLITS
    global EXPECTED_UNIQUE_VAL, EXPECTED_ROOT_TRAIN, AI, PY, BASELINE_HPWL, SEEDS
    global TRAIN_STEPS, PATIENCE, WORKERS, THREADS, DEVICE_REQUEST, _DEVICE_PLAN
    ROOT, REPO = config.root, config.repo
    EXP, CKPT = config.experiment, config.checkpoint
    GRAPH, GRAPH_SHA = config.graph, config.graph_sha
    WARM, DATASET, HIER = config.warm_start, config.dataset, config.hierarchy
    CANDIDATE, TRACE_SHA = config.candidate, config.trace_sha
    EXPECTED_RECORDS, EXPECTED_SAMPLES = config.expected_records, config.expected_samples
    EXPECTED_SPLITS = dict(config.expected_splits)
    EXPECTED_UNIQUE_VAL = config.expected_unique_val
    EXPECTED_ROOT_TRAIN = config.expected_root_train
    AI, PY = config.ai_placement, config.python
    BASELINE_HPWL = config.baseline_hpwl
    SEEDS = tuple(config.seeds)
    TRAIN_STEPS, PATIENCE = config.steps, config.patience
    WORKERS, THREADS = config.workers, config.threads
    DEVICE_REQUEST = config.device
    _DEVICE_PLAN = None


_apply(Config.from_sources())

STARTED = time.strftime("%Y-%m-%dT%H:%M:%S%z")


def child_env(threads=1):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LD_", "PYTHON"))}
    env.update(
        PYTHONNOUSERSITE="1",
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS=str(threads),
        AI_PLACEMENT_THREADS=str(threads),
        PYTHONUNBUFFERED="1",
    )
    return env


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class Pipeline:
    def __init__(self) -> None:
        EXP.mkdir(parents=True, exist_ok=True)
        (EXP / "logs").mkdir(exist_ok=True)
        (EXP / "stage").mkdir(exist_ok=True)
        self.state = json.loads((EXP / "state.json").read_text()) if (EXP / "state.json").exists() else {}
        self.state.setdefault("pipeline", f"rockettile-{CANDIDATE}")
        self.state.setdefault("started", STARTED)
        self.state.setdefault("stages", {})
        self.state["pid"] = os.getpid()
        self.state["heartbeat"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.quiet = False

    def save(self, **extra) -> None:
        self.state.update(extra)
        self.state["heartbeat"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        write_json(EXP / "state.json", self.state)

    def log(self, message: str) -> None:
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] {message}\n"
        with (EXP / "logs/orchestrator.log").open("a", encoding="utf-8") as stream:
            stream.write(line)
        if not self.quiet:
            print(line, end="", flush=True)

    def run(self, name: str, args: list[str], threads: int = 1) -> None:
        log_path = EXP / f"logs/{name}.log"
        self.log(f"start {name}: {' '.join(str(a) for a in args)}")
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n===== {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {' '.join(map(str, args))}\n")
            log.flush()
            completed = subprocess.run(
                [str(a) for a in args],
                cwd=REPO,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=child_env(threads),
            )
        if completed.returncode != 0:
            raise RuntimeError(f"{name} failed with exit {completed.returncode}; see {log_path}")
        self.log(f"done {name}")

    def done(self, stage: str) -> bool:
        return (EXP / "stage" / f"{stage}.done").exists()

    def mark(self, stage: str, detail: dict | None = None) -> None:
        (EXP / "stage" / f"{stage}.done").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
        self.state["stages"][stage] = {"status": "done", "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **(detail or {})}
        self.save()

    def stage(self, stage: str, body) -> None:
        if self.done(stage):
            self.log(f"skip {stage} (already done)")
            return
        self.state["stages"][stage] = {"status": "running", "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        self.save(current_stage=stage)
        try:
            detail = body() or {}
        except Exception as error:  # fail closed: no downstream stage runs
            self.state["stages"][stage] = {
                "status": "failed",
                "error": str(error),
                "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            self.save(status="failed", failed_stage=stage)
            raise
        self.mark(stage, detail)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def device_plan() -> dict:
    """Resolve the requested device once and pin the physical GPU for every child stage.

    The training and replay CLIs accept only "cpu"/"cuda". An explicit index in
    RKT_DEVICE (cuda:N) is therefore applied by restricting CUDA_VISIBLE_DEVICES
    to that GPU, so both stages see one logical "cuda" device whose name, RNG and
    peak-memory accounting all refer to the intended physical card. No other
    GPU is ever substituted, and CPU is never used as a fallback.
    """
    global _DEVICE_PLAN
    if _DEVICE_PLAN is not None:
        return _DEVICE_PLAN
    requested = (DEVICE_REQUEST or os.environ.get("RKT_DEVICE", "cpu")).strip().lower()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if requested == "cpu":
        plan = {
            "requested": "cpu",
            "cli_device": "cpu",
            "cuda_visible_devices": visible or None,
            "physical_index": None,
        }
    elif requested == "cuda" or requested.startswith("cuda:"):
        index = requested.split(":", 1)[1].strip() if ":" in requested else None
        if index is None:
            listed = [part.strip() for part in visible.split(",") if part.strip()]
            if len(listed) != 1 or not listed[0].isdigit():
                raise RuntimeError(
                    "device request cuda requires one explicit GPU: use cuda:N "
                    f"(CUDA_VISIBLE_DEVICES={visible!r})"
                )
            index = listed[0]
        elif not index.isdigit():
            raise RuntimeError(f"device request {requested!r} does not carry an integer GPU index")
        elif visible and visible != index:
            raise RuntimeError(
                f"device request {requested!r} conflicts with CUDA_VISIBLE_DEVICES={visible!r}"
            )
        os.environ["CUDA_VISIBLE_DEVICES"] = index
        plan = {
            "requested": requested,
            "cli_device": "cuda",
            "cuda_visible_devices": index,
            "physical_index": int(index),
        }
    else:
        raise RuntimeError(
            f"unsupported device request {requested!r}; use cpu or cuda:N "
            "(--device or RKT_DEVICE)"
        )
    _DEVICE_PLAN = plan
    return plan


def query_gpus() -> dict:
    """Raw nvidia-smi evidence; never used to auto-select a device."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.used",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=60,
        )
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory,process_name",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=60,
        )
    except FileNotFoundError:
        return {"gpus": [], "compute_apps": []}
    return {
        "gpus": out.stdout.strip().splitlines() if out.returncode == 0 else [],
        "compute_apps": apps.stdout.strip().splitlines() if apps.returncode == 0 else [],
    }


def _uuid(value) -> str:
    return str(value).strip().lower().removeprefix("gpu-")


def check_target_gpu(plan: dict, evidence: dict) -> dict:
    """Fail closed when the explicitly requested GPU is not free."""
    if plan["cli_device"] == "cpu":
        return {"checked": False, "reason": "cpu requested; no GPU involved"}
    target = next(
        (row for row in evidence["gpus"]
         if int(row.split(",")[0].strip()) == plan["physical_index"]),
        None,
    )
    if target is None:
        raise RuntimeError(
            f"target GPU {plan['physical_index']} is not reported by nvidia-smi; refusing to run"
        )
    _, uuid, util, memory = [part.strip() for part in target.split(",")]
    apps = [
        app for app in evidence["compute_apps"]
        if _uuid(app.split(",")[0]) == _uuid(uuid)
    ]
    occupied = bool(apps) or int(util.split()[0]) >= 5 or int(memory.split()[0]) >= 512
    detail = {
        "checked": True,
        "index": plan["physical_index"],
        "uuid": uuid,
        "utilization": util,
        "memory_used": memory,
        "compute_apps": apps,
    }
    if occupied:
        raise RuntimeError(
            f"target GPU {plan['physical_index']} ({uuid}) is occupied: util {util}, "
            f"memory {memory}, compute apps {apps or 'none'}; refusing to fall back"
        )
    return {"available": True, **detail}


def probe_torch_device() -> dict:
    """What the stages will actually see, using the same environment they inherit."""
    code = (
        "import json, torch\n"
        "ok = torch.cuda.is_available()\n"
        "p = torch.cuda.get_device_properties(0) if ok else None\n"
        "print(json.dumps({'cuda_available': ok, 'count': torch.cuda.device_count(),\n"
        "  'name': p.name if p else None, 'uuid': str(p.uuid) if p else None,\n"
        "  'capability': list(torch.cuda.get_device_capability(0)) if p else None}))\n"
    )
    completed = subprocess.run(
        [str(PY), "-c", code], capture_output=True, text=True, timeout=180,
        env=child_env(1),
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"torch device probe failed: {completed.stderr.strip() or completed.stdout.strip()}"
        )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def device_check() -> dict:
    """Availability, target identity and torch visibility in one fail-closed check."""
    plan = device_plan()
    evidence = query_gpus()
    target = check_target_gpu(plan, evidence)
    probe = probe_torch_device()
    if plan["cli_device"] == "cuda":
        if not probe["cuda_available"] or probe["count"] != 1:
            raise RuntimeError(
                f"torch must see exactly one CUDA device, saw {probe}; refusing to run"
            )
        if _uuid(probe["uuid"]) != _uuid(target["uuid"]):
            raise RuntimeError(
                f"torch resolved {probe['uuid']} but target is GPU {target['index']} "
                f"({target['uuid']}); refusing to run"
            )
    return {
        "device_plan": plan,
        "target": target,
        "torch": probe,
        "gpu_evidence": evidence,
    }


def trace_digest(path: Path) -> str:
    """Structural digest: members, depth and region, independent of timing fields."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    canonical = [
        (r["index"], r["depth"], [tuple(g) for g in r["members"]],
         tuple(round(v, 6) for v in r["region"]))
        for r in payload["trace"]
    ]
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


def _require_file(path: Path, label: str, config_key: str) -> Path:
    if not path.is_file():
        raise RuntimeError(
            f"missing {label}: {path}; set '{config_key}' in the pipeline config (--config)"
        )
    return path


def _require_executable(path: Path, label: str, config_key: str) -> Path:
    _require_file(path, label, config_key)
    if not os.access(path, os.X_OK):
        raise RuntimeError(
            f"{label} is not executable: {path}; fix its permissions or point "
            f"'{config_key}' at a runnable path"
        )
    return path


def _require_sha(path: Path, expected: str, config_key: str) -> str:
    digest = sha256(path)
    if digest != expected:
        raise RuntimeError(
            f"{config_key} sha256 mismatch: got {digest}, expected {expected}; "
            f"update '{config_key}' in the pipeline config only for an intended artifact"
        )
    return digest


def _expect(actual, expected, config_key: str, label: str) -> None:
    if actual != expected:
        raise RuntimeError(
            f"{label}: found {actual!r}, expected {expected!r}; set '{config_key}' "
            "in the pipeline config for an intended artifact"
        )


def preflight() -> dict:
    """Verify inputs and record the device decision with evidence."""
    _require_file(GRAPH, "graph", "graph")
    digest = _require_sha(GRAPH, GRAPH_SHA, "graph_sha")
    _require_file(WARM, "warm-start checkpoint", "warm_start")
    _require_executable(AI, "ai-placement", "ai_placement")
    _require_executable(PY, "pipeline interpreter", "python")

    trace = HIER / "trace.json.gz"
    manifest_path = DATASET / "manifest.json"
    _require_file(trace, "selected trace", "hierarchy")
    trace_sha = _require_sha(trace, TRACE_SHA, "trace_sha")
    _require_file(manifest_path, "promoted dataset manifest", "dataset")
    manifest = load_json(manifest_path)
    samples = manifest["samples"]
    if manifest["hierarchy"] != str(trace):
        raise RuntimeError(
            f"dataset manifest references {manifest['hierarchy']!r}, not {str(trace)!r}; "
            "set 'dataset' and 'hierarchy' to a matching pair"
        )
    _expect(len(samples), EXPECTED_SAMPLES, "expected_samples", "sample count")
    counts = {split: sum(1 for r in samples if r["split"] == split) for split in EXPECTED_SPLITS}
    _expect(counts, EXPECTED_SPLITS, "expected_splits", "split counts")
    _expect(manifest["statistics"]["records"], EXPECTED_RECORDS, "expected_records",
            "dataset statistics.records")
    _expect(manifest["statistics"]["emitted"], EXPECTED_SAMPLES, "expected_samples",
            "dataset statistics.emitted")
    _expect(manifest["hierarchy_summary"]["local_graphs"], EXPECTED_RECORDS,
            "expected_records", "hierarchy_summary.local_graphs")
    unique_val = len(
        {
            r["record"]
            for r in samples
            if r["split"] == "val" and not r.get("diagnostic", False)
        }
    )
    _expect(unique_val, EXPECTED_UNIQUE_VAL, "expected_unique_val",
            "unique non-diagnostic validation records")
    root_train = [
        r
        for r in samples
        if r.get("root") and r["split"] == "train" and not r.get("diagnostic", False)
    ]
    _expect(len(root_train), EXPECTED_ROOT_TRAIN, "expected_root_train",
            "root training samples")
    if any(r.get("diagnostic", False) for r in samples if r["split"] == "train"):
        raise RuntimeError(
            "diagnostic samples leaked into the training split; "
            "set 'dataset' to an intended promoted dataset"
        )
    summary = manifest["hierarchy_summary"]
    devices = device_check()
    plan, target, probe = devices["device_plan"], devices["target"], devices["torch"]
    if plan["cli_device"] == "cuda":
        device_reason = (
            f"explicit {plan['requested']} -> CUDA_VISIBLE_DEVICES="
            f"{plan['cuda_visible_devices']}, logical cuda on GPU {target['index']} "
            f"({target['uuid']}, util {target['utilization']}, memory {target['memory_used']})"
        )
    else:
        device_reason = "device request cpu; no GPU requested"
    payload = {
        "graph_sha256": digest,
        "hierarchy_candidate": {
            "id": CANDIDATE,
            "trace": str(trace),
            "sha256": trace_sha,
            "structural_digest": trace_digest(trace),
            "records": summary["local_graphs"],
            "levels": summary["levels"],
            "budget": summary["budget"],
            "context_nodes": summary["context_nodes"],
            "max_groups": summary["max_groups"],
        },
        "dataset": {
            "path": str(DATASET),
            "samples": len(samples),
            "splits": counts,
            "unique_val": unique_val,
            "root_train": len(root_train),
        },
        "warm_start": {
            "path": str(WARM),
            "sha256": sha256(WARM),
            "role": "warm-start; optimizer and RNG start fresh",
        },
        "device": plan["cli_device"],
        "device_plan": {**plan, "torch": probe, "target": target},
        "device_reason": device_reason,
        "gpu_evidence": devices["gpu_evidence"],
        "cpu": {
            "cpus": os.cpu_count(),
            "threads_training": THREADS,
            "workers_inference": WORKERS,
        },
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    write_json(EXP / "preflight.json", payload)
    return payload


def stage_hierarchy(p: Pipeline) -> dict:
    """Validate the promoted Phase-1 hierarchy; never rebuild L4/L6."""
    trace = HIER / "trace.json.gz"
    _require_file(trace, "promoted candidate trace", "hierarchy")
    digest = _require_sha(trace, TRACE_SHA, "trace_sha")
    with gzip.open(trace, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    summary = payload["summary"]
    records = payload["trace"]
    if len(records) != EXPECTED_RECORDS or summary["local_graphs"] != EXPECTED_RECORDS:
        raise RuntimeError(
            f"candidate trace record count changed (found {len(records)} records, "
            f"summary {summary['local_graphs']}); set 'expected_records' for an "
            "intended hierarchy"
        )
    candidate = {
        "id": CANDIDATE,
        "trace": str(trace),
        "sha256": digest,
        "structural_digest": trace_digest(trace),
        "records": len(records),
        "levels": summary["levels"],
        "budget": summary["budget"],
        "context_nodes": summary["context_nodes"],
        "max_groups": summary["max_groups"],
        "max_group_cells": summary["max_group_cells"],
        "graphs_by_depth": summary["graphs_by_depth"],
        "mean_cut_net_weight_fraction": summary["mean_cut_net_weight_fraction"],
        "leaf_coverage": summary["leaf_coverage"],
    }
    write_json(
        EXP / "hierarchy-comparison.json",
        {"selected": CANDIDATE, "candidate": candidate, "l4_l6_generation": "bypassed"},
    )
    p.log(f"using prebuilt hierarchy {CANDIDATE}: {trace} sha256={digest}")
    return candidate


def stage_dataset(p: Pipeline) -> dict:
    """Validate the promoted dataset; never regenerate it."""
    manifest_path = DATASET / "manifest.json"
    _require_file(manifest_path, "promoted dataset manifest", "dataset")
    manifest = load_json(manifest_path)
    if manifest.get("hierarchy") != str(HIER / "trace.json.gz"):
        raise RuntimeError(
            "promoted dataset does not reference the promoted trace; set 'dataset' and "
            "'hierarchy' to a matching pair"
        )
    _expect(len(manifest["samples"]), EXPECTED_SAMPLES, "expected_samples",
            "promoted dataset sample count")
    counts = {
        split: sum(1 for r in manifest["samples"] if r["split"] == split)
        for split in EXPECTED_SPLITS
    }
    _expect(counts, EXPECTED_SPLITS, "expected_splits", "promoted dataset split counts")
    _expect(manifest["statistics"]["records"], EXPECTED_RECORDS, "expected_records",
            "promoted dataset record count")
    audit = audit_dataset()
    dataset_trace = manifest["hierarchy_summary"]
    if dataset_trace["local_graphs"] != audit["records"]:
        raise RuntimeError("dataset record count disagrees with its own hierarchy summary")
    write_json(EXP / "dataset-audit.json", audit)
    failures = [k for k in ("splits_disjoint", "loadable", "budget_ok", "coverage_ok") if not audit[k]]
    if failures:
        raise RuntimeError(
            f"dataset audit failed: {failures}; set 'dataset' to an intended promoted dataset"
        )
    p.log(f"using prebuilt dataset {DATASET}: {audit['samples']} samples")
    return {
        "candidate": CANDIDATE,
        "samples": audit["samples"],
        "splits": audit["splits"],
        "targets_out_of_frame_fraction": audit["targets_out_of_frame_fraction"],
        "max_target_deviation": audit["max_target_deviation"],
    }


def audit_dataset(sample_limit: int = 300) -> dict:
    manifest = load_json(DATASET / "manifest.json")
    samples = manifest["samples"]
    stats = manifest["statistics"]
    by_split = {}
    for record in samples:
        by_split.setdefault(record["split"], []).append(record)
    # Root diagnostics reuse the training root input by construction; they are
    # reported, never selected, so they are exempt from the leakage test.
    leakage = [r for r in samples if not r.get("diagnostic", False)]
    by_split_leak = {}
    for record in leakage:
        by_split_leak.setdefault(record["split"], []).append(record)
    parents = {s: {r["parent_id"] for r in v} for s, v in by_split_leak.items()}
    prints = {s: {r["fingerprint"] for r in v} for s, v in by_split_leak.items()}
    splits_disjoint = (
        not (parents.get("train", set()) & parents.get("val", set()))
        and not (parents.get("train", set()) & parents.get("test", set()))
        and not (parents.get("val", set()) & parents.get("test", set()))
        and not (prints.get("train", set()) & prints.get("val", set()))
        and not (prints.get("train", set()) & prints.get("test", set()))
    )
    sys.path.insert(0, str(REPO / "src"))
    from ai_placement.conditioning import condition_arrays
    from ai_placement.netlist import Netlist

    step = max(1, len(samples) // sample_limit)
    loadable = True
    budget_ok = True
    for record in samples[::step]:
        graph = Netlist.load(DATASET / record["path"])
        if graph.fingerprint() != record["fingerprint"]:
            loadable = False
            break
        arrays = condition_arrays(graph, True)
        if len(graph.nodes) > 128 or len(graph.nodes) != record["nodes"]:
            budget_ok = False
        if arrays["x"].shape[1] != 6 or not all(v.shape[0] > 0 for v in arrays.values()):
            loadable = False
    coverage_ok = bool(manifest["hierarchy_summary"]["leaf_coverage"]["missing_movable"] == 0)
    targets = stats["targets"]
    return {
        "samples": len(samples),
        "splits": {k: len(v) for k, v in by_split.items()},
        "records": stats["records"],
        "copies": manifest["copies"],
        "noise": manifest["noise"],
        "nodes_max": max(s["nodes"] for s in samples),
        "node_count_histogram": stats["node_count_histogram"],
        "targets": targets,
        "targets_out_of_frame": stats["targets_out_of_frame"],
        "targets_out_of_frame_fraction": stats["targets_out_of_frame"] / max(targets, 1),
        "targets_clipped": stats.get("targets_clipped", 0),
        "targets_clipped_fraction": stats.get("targets_clipped", 0) / max(targets, 1),
        "root_train_samples": stats.get("root_train_samples", 0),
        "root_diagnostic_samples": stats.get("root_diagnostic_samples", 0),
        "max_target_deviation": stats["max_target_deviation"],
        "cells": stats["cells"],
        "splits_disjoint": splits_disjoint,
        "loadable": loadable,
        "budget_ok": budget_ok,
        "coverage_ok": coverage_ok,
        "checked_samples": len(samples[::step]),
    }


def train_argv() -> list:
    args = [AI, "train", DATASET, "--output", CKPT, "--conditioning-v2", "--size", "small",
            "--seed", 0, "--device", device_plan()["cli_device"], "--steps", TRAIN_STEPS,
            "--batch-size", 8, "--lr", "2e-4", "--validation-every", "500",
            "--validation-samples", "16", "--validation-balanced", "--root-every", "500",
            "--patience", PATIENCE, "--cache-size", "512"]
    return args + ["--init-from", WARM]


def stage_train(p: Pipeline) -> dict:
    if (CKPT / "latest.pt").exists() or (CKPT / "history.json").exists():
        raise RuntimeError("fresh checkpoint directory required; found existing checkpoint state")
    plan = device_plan()
    args = train_argv()
    p.log(
        f"training with --init-from {WARM}; --resume is not used; "
        f"device {plan['cli_device']} (CUDA_VISIBLE_DEVICES={plan['cuda_visible_devices']})"
    )
    p.run("train", args, threads=THREADS)
    history = load_json(CKPT / "history.json")
    best = min(history, key=lambda r: r["val_loss"])
    return {
        "trained_steps": history[-1]["step"],
        "best_step": best["step"],
        "best_val_loss": best["val_loss"],
        "root_updates": history[-1].get("root_updates", 0),
    }


def stage_select(p: Pipeline) -> dict:
    history = load_json(CKPT / "history.json")
    best = min(history, key=lambda r: r["val_loss"])
    payload = {
        "checkpoint": str(CKPT / "best-denoising.pt"),
        "step": best["step"],
        "val_loss": best["val_loss"],
        "first_val_loss": history[0]["val_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "validations": len(history),
        "trained_steps": history[-1]["step"],
        "root_updates": history[-1].get("root_updates", 0),
        "note": "selected on held-out denoising loss; end-to-end HPWL decides the claim",
    }
    write_json(EXP / "checkpoint-selection.json", payload)
    assert (CKPT / "best-denoising.pt").is_file()
    return payload


def inference_argv(name: str, checkpoint, seed: int, root: Path | None = None) -> list:
    root = EXP if root is None else Path(root)
    return [AI, "replay-hierarchy", GRAPH, HIER / "trace.json.gz",
            "--checkpoint", checkpoint, "--output", root / "inference" / name,
            "--workers", WORKERS, "--threads", 1, "--device", device_plan()["cli_device"],
            "--sampling-steps", 50, "--guidance", "joint", "--seed", seed,
            "--region-rule", "box"]


def legalize_argv(source, output) -> list:
    """Strict row/site/core legalization command for one inference run."""
    return [
        AI,
        "legalize-rows",
        GRAPH,
        source,
        "--output",
        output,
        "--strict",
    ]


def stage_inference(p: Pipeline) -> dict:
    candidates = {
        "corrected": CKPT / "best-denoising.pt",
        "warmstart": WARM,
    }
    runs = {}
    for tag, checkpoint in candidates.items():
        for seed in SEEDS:
            name = f"{tag}-seed{seed}"
            out = EXP / "inference" / name
            if not (out / "placement.npz").exists():
                p.run(
                    f"inference-{name}",
                    inference_argv(name, checkpoint, seed),
                    threads=1,
                )
            report = load_json(out / "inference.json")
            runs[name] = {"checkpoint": str(checkpoint), "seed": seed, **report["assembly"]}
    write_json(EXP / "inference-summary.json", runs)
    return {"runs": len(runs)}


def legalization_record(data: dict) -> dict:
    """Actual strict-validation outcome for one run, never a structural-only claim.

    A run is legal only when it was produced in strict mode, site alignment and
    core bounds were actually checked, both produced zero violations, and the
    independent verifier passed.
    """
    verification = data.get("verification") or {}
    mode = data.get("mode")
    site_checked = bool(verification.get("site_checked", False))
    core_checked = bool(verification.get("core_checked", False))
    site_misaligned = verification.get("site_misaligned")
    core_violations = verification.get("core_violations")
    problems = []
    if mode != "strict":
        problems.append(f"mode={mode!r} (strict required)")
    if not site_checked:
        problems.append("site alignment not checked")
    elif site_misaligned != 0:
        problems.append(f"site_misaligned={site_misaligned}")
    if not core_checked:
        problems.append("core bounds not checked")
    elif core_violations != 0:
        problems.append(f"core_violations={core_violations}")
    if verification.get("legal") is not True:
        problems.append("independent verification reported illegal")
    return {
        "mode": mode,
        "site_checked": site_checked,
        "core_checked": core_checked,
        "site_misaligned": site_misaligned,
        "core_violations": core_violations,
        "legal": not problems,
        "problems": problems,
    }


def stage_legalize(p: Pipeline) -> dict:
    summary = {}
    for tag in ("corrected", "warmstart"):
        for seed in SEEDS:
            name = f"{tag}-seed{seed}"
            source = EXP / "inference" / name / "placement.npz"
            out = EXP / "placement" / f"{name}.npz"
            if not out.exists():
                p.run(
                    f"legalize-{name}",
                    legalize_argv(source, out),
                    threads=4,
                )
            data = load_json(out.with_suffix(".json"))
            record = legalization_record(data)
            summary[name] = {
                **record,
                "legalized_hpwl": data["legalized_hpwl"],
                "pre_legalization_hpwl": data["pre_legalization_hpwl"],
                "verification": data["verification"],
                "packing": data["packing"],
            }
    write_json(EXP / "legalization-summary.json", summary)
    illegal = {name: data["problems"] for name, data in summary.items() if not data["legal"]}
    if illegal:
        detail = "; ".join(f"{name}: {', '.join(problems)}" for name, problems in illegal.items())
        raise RuntimeError(f"strict legalization failed: {detail}")
    return {"placements": len(summary), "mode": "strict"}


def stage_evaluate(p: Pipeline) -> dict:
    legal = load_json(EXP / "legalization-summary.json")
    per_tag = {}
    for name, data in legal.items():
        per_tag.setdefault(name.split("-seed")[0], []).append(data["legalized_hpwl"])
    statistics_by_tag = {}
    for tag, values in per_tag.items():
        statistics_by_tag[tag] = {
            "runs": values,
            "mean": statistics.fmean(values),
            "median": statistics.median(values),
            "stdev": statistics.pstdev(values),
            "best": min(values),
            "worst": max(values),
            "vs_baseline_ratio": statistics.fmean(values) / BASELINE_HPWL,
        }
    best_tag = min(statistics_by_tag, key=lambda t: statistics_by_tag[t]["mean"])
    payload = {
        "baseline_hpwl": BASELINE_HPWL,
        "baseline_source": "prior Small v2 6,000-step model, 9,201,567,447 dbu (verified artifact)",
        "by_tag": statistics_by_tag,
        "best_tag": best_tag,
        "improved": statistics_by_tag[best_tag]["mean"] < BASELINE_HPWL,
    }
    write_json(EXP / "evaluation.json", payload)
    write_report(payload, legal)
    return payload


def write_report(evaluation: dict, legal: dict) -> None:
    """Render the experiment artifact from the Phase-1 payloads actually written."""
    preflight_data = load_json(EXP / "preflight.json")
    hierarchy = load_json(EXP / "hierarchy-comparison.json")
    audit = load_json(EXP / "dataset-audit.json")
    selection = load_json(EXP / "checkpoint-selection.json")
    inference = load_json(EXP / "inference-summary.json")
    candidate = hierarchy["candidate"]
    plan = preflight_data["device_plan"]
    coverage = candidate["leaf_coverage"]
    baseline = evaluation["baseline_hpwl"]
    lines = [
        "# RocketTile phase1-1530 — evaluation",
        "",
        f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')}",
        "",
        "## Device",
        "",
        f"- Requested device `{plan['requested']}` -> CLI `--device {plan['cli_device']}`",
    ]
    if plan["cli_device"] == "cuda":
        lines += [
            f"- CUDA_VISIBLE_DEVICES={plan['cuda_visible_devices']}; physical GPU "
            f"{plan['physical_index']} ({plan['torch']['name']}, uuid {plan['torch']['uuid']})",
        ]
    else:
        lines += ["- CPU-only run; no GPU requested"]
    lines += [
        f"- {preflight_data['device_reason']}",
        f"- Training threads {preflight_data['cpu']['threads_training']}; "
        f"inference workers {preflight_data['cpu']['workers_inference']}",
        "",
        "## Hierarchy",
        "",
        f"- Candidate: **{hierarchy['selected']}**",
        f"- Records: {candidate['records']}; levels {candidate['levels']}; node budget "
        f"{candidate['budget']} with {candidate['context_nodes']} context nodes",
        f"- Groups per record: at most {candidate['max_groups']}; largest group "
        f"{candidate['max_group_cells']} cells",
        "",
        "| Depth | Local graphs |",
        "|---|---:|",
    ]
    for depth, count in sorted(candidate["graphs_by_depth"].items(), key=lambda kv: int(kv[0])):
        lines.append(f"| {depth} | {count} |")
    lines += [
        "",
        f"- Mean cut-net weight fraction: {candidate['mean_cut_net_weight_fraction']:.4f}",
        f"- Leaf coverage: {coverage['unique_leaves']} unique, {coverage['duplicates']} duplicated, "
        f"{coverage['missing_movable']} missing movable",
        "",
        "## Dataset",
        "",
        f"- {audit['samples']} samples from {audit['records']} hierarchy records x "
        f"{audit['copies']} noise draws",
        "- Splits: "
        + ", ".join(f"{name} {audit['splits'][name]:,}" for name in ("train", "val", "test"))
        + f"; {preflight_data['dataset']['unique_val']} unique non-diagnostic validation records",
        f"- Splits disjoint: {audit['splits_disjoint']}; loadable: {audit['loadable']}; "
        f"budget: {audit['budget_ok']}; coverage: {audit['coverage_ok']}",
        f"- Targets outside [0,1]: {audit['targets_out_of_frame']} / {audit['targets']} "
        f"({100 * audit['targets_out_of_frame_fraction']:.3f}%); clipped: "
        f"{audit['targets_clipped']}; max deviation {audit['max_target_deviation']:.3f}",
        "",
        "## Training",
        "",
        f"- Warm start: weights only from `{Path(preflight_data['warm_start']['path']).name}` "
        f"(sha256 {preflight_data['warm_start']['sha256'][:12]}...), fresh Adam and RNG",
        f"- New optimizer updates: {selection.get('trained_steps')}; selected checkpoint "
        f"step {selection['step']}",
        f"- Validation points: {selection['validations']}; periodic root updates: "
        f"{selection.get('root_updates')}",
        f"- Held-out denoising loss: first {selection['first_val_loss']:.5f}, selected "
        f"{selection['val_loss']:.5f}, final {selection['final_val_loss']:.5f}",
        "",
        "## Legalized HPWL (dbu)",
        "",
        "| Candidate | Mean | Median | Std | Best | Worst | vs baseline |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, stat in evaluation["by_tag"].items():
        lines.append(
            f"| {tag} | {stat['mean']:,.0f} | {stat['median']:,.0f} | {stat['stdev']:,.0f} | "
            f"{stat['best']:,.0f} | {stat['worst']:,.0f} | {stat['vs_baseline_ratio']:.4f} |"
        )
    lines += [
        "",
        f"Baseline {baseline:,} dbu. Improved: **{evaluation['improved']}** "
        f"(best candidate `{evaluation['best_tag']}`).",
        "",
        "## Legalization",
        "",
        "| Run | Mode | Legal | Site checked | Core checked | Site misaligned | Core violations | Legalized HPWL | Pre-legal HPWL |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, data in legal.items():
        record = legalization_record(data)
        lines.append(
            f"| {name} | {record['mode']} | {record['legal']} | "
            f"{record['site_checked']} | {record['core_checked']} | "
            f"{'n/a' if record['site_misaligned'] is None else record['site_misaligned']} | "
            f"{'n/a' if record['core_violations'] is None else record['core_violations']} | "
            f"{data['legalized_hpwl']:,} | {data['pre_legalization_hpwl']:,} |"
        )
    lines += [
        "",
        "## Inference assembly",
        "",
        "| Run | Movable placed | Missing | Duplicated | Fixed untouched |",
        "|---|---:|---:|---:|---|",
    ]
    for name, data in inference.items():
        lines.append(
            f"| {name} | {data['movable_placed']} | {data['missing']} | {data['duplicated']} | "
            f"{data['fixed_untouched']} |"
        )
    (EXP / "REPORT.md").write_text("\n".join(lines) + "\n")


def freshness(exp: Path) -> dict:
    """Everything that would be silently reused by a relaunch."""
    stage_dir = exp / "stage"
    return {
        "experiment_dir": str(exp),
        "state_json": (exp / "state.json").exists(),
        "stage_markers": sorted(p.stem for p in stage_dir.glob("*.done"))
        if stage_dir.is_dir() else [],
        "pipeline_lock": (exp / "pipeline.lock").exists(),
        "checkpoint_dir": str(CKPT),
        "checkpoint_latest": (CKPT / "latest.pt").exists(),
        "checkpoint_history": (CKPT / "history.json").exists(),
        "inference_dir": (exp / "inference").exists(),
        "placement_dir": (exp / "placement").exists(),
        "report": (exp / "REPORT.md").exists(),
    }


def dry_run() -> dict:
    """Validate the promoted inputs and print the exact stage commands.

    Stages 1-3 run against a private temporary experiment directory, so nothing
    under the persistent experiment or checkpoint paths is created or rewritten.
    """
    global EXP
    real_exp = EXP
    temporary = Path(tempfile.mkdtemp(prefix="rkt-plan-"))
    EXP = temporary
    try:
        p = Pipeline()
        p.quiet = True
        payload = preflight()
        hierarchy = stage_hierarchy(p)
        dataset = stage_dataset(p)
        fresh = freshness(real_exp)
        if fresh["checkpoint_latest"] or fresh["checkpoint_history"]:
            raise RuntimeError(
                "fresh checkpoint directory required; found existing checkpoint state"
            )
        candidates = {"corrected": CKPT / "best-denoising.pt", "warmstart": WARM}
        commands = {
            "train": [str(arg) for arg in train_argv()],
            "inference": {
                f"{tag}-seed{seed}": [
                    str(arg)
                    for arg in inference_argv(f"{tag}-seed{seed}", checkpoint, seed, root=real_exp)
                ]
                for tag, checkpoint in candidates.items()
                for seed in SEEDS
            },
        }
        result = {
            "device": payload["device_plan"],
            "hierarchy": {
                key: hierarchy[key]
                for key in ("id", "records", "levels", "budget", "context_nodes",
                            "max_groups", "max_group_cells")
            },
            "dataset": dataset,
            "fresh": fresh,
            "commands": commands,
        }
    finally:
        EXP = real_exp
        shutil.rmtree(temporary, ignore_errors=True)
    print(json.dumps(result, indent=2))
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_corrected_pipeline.py",
        description="Persistent, resumable, stage-gated RocketTile corrected pipeline.",
    )
    parser.add_argument(
        "--config", type=Path, help=f"YAML/JSON pipeline profile (default: {_DEFAULT_CONFIG})"
    )
    parser.add_argument("--root", help="machine root holding experiments/, checkpoints/, datasets/")
    parser.add_argument("--repo", help="repository working directory for child stages")
    parser.add_argument("--experiment", help="experiment output directory")
    parser.add_argument("--checkpoint", help="training checkpoint directory")
    parser.add_argument("--graph", help="canonical netlist JSON/GZ")
    parser.add_argument("--warm-start", dest="warm_start", help="warm-start checkpoint")
    parser.add_argument("--dataset", help="promoted dataset directory")
    parser.add_argument("--hierarchy", help="hierarchy directory containing trace.json.gz")
    parser.add_argument("--candidate", help="hierarchy candidate id")
    parser.add_argument("--ai-placement", dest="ai_placement", help="ai-placement executable")
    parser.add_argument("--python", help="interpreter used for the torch device probe")
    parser.add_argument("--device", help="cpu or cuda:N (default: RKT_DEVICE or profile)")
    parser.add_argument("--steps", type=int, help="training updates (default: RKT_STEPS or profile)")
    parser.add_argument("--patience", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--threads", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="validate inputs and print stage commands")
    mode.add_argument("--check-device", action="store_true", help="check the requested device only")
    mode.add_argument("--print-config", action="store_true", help="print the resolved configuration")
    return parser


def _cli_overrides(args: argparse.Namespace) -> dict:
    return {
        "root": args.root,
        "repo": args.repo,
        "experiment": args.experiment,
        "checkpoint": args.checkpoint,
        "graph": args.graph,
        "warm_start": args.warm_start,
        "dataset": args.dataset,
        "hierarchy": args.hierarchy,
        "candidate": args.candidate,
        "ai_placement": args.ai_placement,
        "python": args.python,
        "device": args.device,
        "steps": args.steps,
        "patience": args.patience,
        "workers": args.workers,
        "threads": args.threads,
    }


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        config = Config.from_sources(args.config, _cli_overrides(args))
    except ConfigError as error:
        print(f"configuration error: {error}", file=sys.stderr)
        return 2
    _apply(config)
    if args.print_config:
        print(json.dumps(config.to_dict(), indent=2))
        return 0
    if args.check_device:
        try:
            print(json.dumps(device_check(), indent=2))
        except Exception as error:
            print(f"device check failed: {error}", file=sys.stderr)
            return 3
        return 0
    if args.plan:
        try:
            dry_run()
        except Exception as error:
            print(f"plan failed: {error}", file=sys.stderr)
            return 1
        return 0
    lock_path = EXP / "pipeline.lock"
    lock = lock_path.open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("pipeline already running (lock held); refusing duplicate launch", file=sys.stderr)
        return 3

    def terminate(signum, _frame):
        raise SystemExit(f"terminated by signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, terminate)

    p = Pipeline()
    p.log(f"pipeline start pid={os.getpid()} steps={TRAIN_STEPS} patience={PATIENCE}")
    p.save(status="running", started=STARTED)
    try:
        p.stage("preflight", lambda: preflight())
        p.stage("hierarchy", lambda: stage_hierarchy(p))
        p.stage("dataset", lambda: stage_dataset(p))
        p.stage("train", lambda: stage_train(p))
        p.stage("select", lambda: stage_select(p))
        p.stage("inference", lambda: stage_inference(p))
        p.stage("legalize", lambda: stage_legalize(p))
        p.stage("evaluate", lambda: stage_evaluate(p))
    except SystemExit as error:
        p.save(status="terminated", reason=str(error))
        p.log(f"terminated: {error}")
        return 130
    except Exception as error:
        p.log(f"FAILED: {error}")
        write_json(EXP / "failure.json", {"stage": p.state.get("current_stage"), "error": str(error)})
        return 1
    p.save(status="complete", finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    p.log("pipeline complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
