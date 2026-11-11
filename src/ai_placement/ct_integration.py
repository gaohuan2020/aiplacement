"""Circuit Training jobs run in an isolated, uv-managed TensorFlow runtime."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run_ct(action, output, *, runtime_python=None, timeout=300, **options):
    output = Path(output).resolve()
    if (output / "result.json").exists():
        raise FileExistsError(f"CT result exists: {output}; select a new output directory")
    # Preserve the venv symlink path: resolving it would execute the system Python.
    python = Path(runtime_python or ROOT / "runtimes/ct/.venv/bin/python").absolute()
    if not python.is_file():
        raise FileNotFoundError("Run uv sync --project runtimes/ct before CT jobs")
    output.mkdir(parents=True, exist_ok=True)
    job = {"action": action, "output": str(output), **options}
    request = output / "request.json"
    request.write_text(json.dumps(job, indent=2) + "\n")
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(ROOT / "src"),
        CUDA_VISIBLE_DEVICES="",
        TF_CPP_MIN_LOG_LEVEL="2",
        MPLBACKEND="Agg",
        OMP_NUM_THREADS="4",
        TF_NUM_INTRAOP_THREADS="4",
        TF_NUM_INTEROP_THREADS="2",
    )
    command = [str(python), str(ROOT / "scripts/ct_worker.py"), str(request)]
    start = time.perf_counter()
    with (output / "worker.log").open("w") as log:
        proc = subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=log, stderr=log, start_new_session=True
        )
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            raise TimeoutError(
                f"CT {action} exceeded {timeout}s; see {output / 'worker.log'}"
            ) from None
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            if proc.poll() is None:
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
    if code or not (output / "result.json").is_file():
        tail = (output / "worker.log").read_text()[-3000:]
        raise RuntimeError(f"CT {action} failed (exit {code}):\n{tail}")
    result = json.loads((output / "result.json").read_text())
    result["worker_seconds"] = time.perf_counter() - start
    return result


def group_ct(
    netlist,
    placement,
    output,
    *,
    soft_clusters=32,
    utilization=0.7,
    fixed_logic_levels=1,
    partition="connectivity",
    hmetis=None,
    breakup=False,
    square_soft_macros=True,
    runtime_python=None,
    timeout=300,
):
    if soft_clusters < 1 or not 0 < utilization <= 1 or fixed_logic_levels < 0:
        raise ValueError("Invalid CT grouping parameters")
    return run_ct(
        "group",
        output,
        runtime_python=runtime_python,
        timeout=timeout,
        netlist=str(Path(netlist).resolve()),
        placement=str(Path(placement).resolve()),
        soft_clusters=soft_clusters,
        utilization=utilization,
        fixed_logic_levels=fixed_logic_levels,
        partition=partition,
        hmetis=str(Path(hmetis).resolve()) if hmetis else None,
        breakup=breakup,
        square_soft_macros=square_soft_macros,
    )


def evaluate_ct(
    netlist, placement, output, *, backend="google", binary=None, runtime_python=None, timeout=300
):
    if backend not in ("google", "tilos"):
        raise ValueError("PLC backend must be google or tilos (never substituted silently)")
    return run_ct(
        "evaluate",
        output,
        runtime_python=runtime_python,
        timeout=timeout,
        netlist=str(Path(netlist).resolve()),
        placement=str(Path(placement).resolve()),
        backend=backend,
        binary=str(Path(binary).resolve()) if binary else None,
    )


def dreamplace_ct(
    netlist,
    placement,
    output,
    *,
    backend="google",
    binary=None,
    dreamplace_root,
    macro_placement=None,
    iterations=1000,
    target_density=0.8,
    bins=32,
    runtime_python=None,
    timeout=600,
):
    if iterations < 1 or not 0 < target_density <= 1 or bins < 2:
        raise ValueError("Invalid DREAMPlace parameters")
    return run_ct(
        "dreamplace",
        output,
        runtime_python=runtime_python,
        timeout=timeout,
        netlist=str(Path(netlist).resolve()),
        placement=str(Path(placement).resolve()),
        backend=backend,
        binary=str(Path(binary).resolve()) if binary else None,
        dreamplace_root=str(Path(dreamplace_root).resolve()),
        macro_placement=str(Path(macro_placement).resolve()) if macro_placement else None,
        iterations=iterations,
        target_density=target_density,
        bins=bins,
    )
