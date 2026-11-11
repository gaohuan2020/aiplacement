"""Resumable multiprocess matched data with compressed graphs and packed tensors."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ai_placement.conditioning import condition_arrays
from ai_placement.matched_data import generate_matched


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def generate_one(task):
    output, index, split, n, seed = task
    graph = generate_matched(n, seed)
    root = Path(output)
    path = f"{split}/{graph.name}.json.gz"
    packed_path = f"{split}/{graph.name}.npz"
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp.gz")
    graph.save(temporary)
    temporary.replace(target)
    fingerprint = graph.fingerprint()
    arrays = condition_arrays(graph, True)
    target = root / packed_path
    temporary = target.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, fingerprint=fingerprint, **arrays)
    temporary.replace(target)
    return {
        "index": index,
        "path": path,
        "split": split,
        "nodes": n,
        "parent_id": graph.name,
        "fingerprint": fingerprint,
        "conditioning_v2_path": packed_path,
        "conditioning_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--train", type=int, default=10000, help="Graphs per node count")
    p.add_argument("--val", type=int, default=300)
    p.add_argument("--test", type=int, default=300)
    p.add_argument("--seed", type=int, default=100000)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if min(args.train, args.val, args.test, args.workers) < 1:
        p.error("Positive split sizes and worker count required")
    root = Path(args.output).absolute()
    root.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(args).items() if k not in ("output", "workers")}
    config["generator"] = "matched-v2-packed"
    config["source_sha256"] = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in map(
            Path,
            [
                "src/ai_placement/matched_data.py",
                "src/ai_placement/synthetic.py",
                "src/ai_placement/conditioning.py",
                "src/ai_placement/netlist.py",
                "scripts/generate_large_dataset.py",
            ],
        )
    }
    plan = root / "generation-plan.json"
    if plan.exists() and json.loads(plan.read_text()) != config:
        raise ValueError("Existing generation plan differs; use a new output directory")
    write_json(plan, config)
    if (root / "manifest.json").exists():
        print("Dataset already complete:", root, flush=True)
        return
    # A second generator must not write concurrently to this dataset.
    lock = root / ".generation.lock"
    if lock.exists():
        previous = int(lock.read_text())
        try:
            os.kill(previous, 0)
        except ProcessLookupError:
            lock.unlink()
        else:
            raise RuntimeError(f"Dataset generator already active: PID {previous}")
    lock.write_text(str(os.getpid()))
    completed = {}
    journal = root / "generation.jsonl"
    if journal.exists():
        for line in journal.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (root / record["path"]).exists() and (
                root / record["conditioning_v2_path"]
            ).exists():
                completed[record["index"]] = record
    tasks, index = [], 0
    for split, count in [("train", args.train), ("val", args.val), ("test", args.test)]:
        for n in [32, 64, 128]:
            for _ in range(count):
                if index not in completed:
                    tasks.append((str(root), index, split, n, args.seed + index))
                index += 1
    start = time.perf_counter()
    print(
        json.dumps(
            {
                "total": index,
                "completed": len(completed),
                "pending": len(tasks),
                "workers": args.workers,
            }
        ),
        flush=True,
    )
    try:
        with journal.open("a") as stream, ProcessPoolExecutor(max_workers=args.workers) as pool:
            for record in pool.map(generate_one, tasks, chunksize=8):
                stream.write(json.dumps(record) + "\n")
                completed[record["index"]] = record
                if len(completed) % 100 == 0:
                    stream.flush()
                    status = {
                        "total": index,
                        "completed": len(completed),
                        "seconds": time.perf_counter() - start,
                    }
                    write_json(root / "generation-status.json", status)
                    print(json.dumps(status), flush=True)
        records = [{k: v for k, v in completed[i].items() if k != "index"} for i in range(index)]
        if len({r["fingerprint"] for r in records}) != index:
            raise ValueError("Duplicate structural fingerprints generated")
        manifest = {
            "version": 2,
            "generator": "matched-v2-packed",
            "seed": args.seed,
            "counts": [32, 64, 128],
            "samples": records,
            "generation_config": config,
            "source_sha256": config["source_sha256"],
        }
        write_json(root / "manifest.json", manifest)
        write_json(
            root / "generation-status.json",
            {
                "total": index,
                "completed": index,
                "complete": True,
                "seconds": time.perf_counter() - start,
            },
        )
        print(
            json.dumps({"complete": True, "graphs": index, "seconds": time.perf_counter() - start}),
            flush=True,
        )
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
