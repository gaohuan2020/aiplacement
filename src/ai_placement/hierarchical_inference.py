"""Resumable replay of a precomputed hierarchy with a trained diffusion sampler.

`tools/build_hierarchy.py` records the exact recursion of
`HierarchicalPlacer.place()`: one record per local graph with its movable groups,
its region and its graph statistics. This module re-executes that recursion with a
trained sampler, so the complete design is placed without recomputing the partition
and without ever handing more than `budget` nodes to the model.

Replay is exact in structure. Group membership, group count and the node budget are
hard-verified for every record; the sampler must clamp every fixed object to its
canonical position. The recorded `region`, `coarse_nodes` and `coarse_nets` are *not*
reproduced, because they were produced by the spectral initializer used when the
trace was built. A diffusion replay re-derives each child region from the parent's
own sampled layout - the same thing `HierarchicalPlacer.place()` does - so those
build-time values are reported as diagnostics instead of being treated as targets.

Seeds match `HierarchicalPlacer.place`: record `i` is sampled with `seed + i`.
Work is sharded by the depth-1 subtree (120 independent shards); each shard is
replayed depth-first so that boundary anchors see exactly the same exterior
estimates the sequential recursion produced.
"""

from __future__ import annotations

import gzip
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .clustering import coarse_graph
from .hierarchy import _regions
from .netlist import Netlist

_CTX: dict = {}


def load_hierarchy(path: str | Path) -> tuple[dict, list]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    return payload["summary"], payload["trace"]


def build_tree(trace: list) -> tuple[np.ndarray, np.ndarray, dict]:
    """Map every non-root record to its parent record and group slot.

    A record exists exactly for a multi-member group of its parent, so the mapping
    is recoverable from member identity alone. Every mapping is verified both ways.
    """
    by_ids: dict[tuple, int] = {}
    for record in trace[1:]:
        key = tuple(sorted(i for group in record["members"] for i in group))
        if key in by_ids:
            raise ValueError(f"duplicate member set at records {by_ids[key]} and {record['index']}")
        by_ids[key] = record["index"]
    parent = np.full(len(trace), -1, dtype=np.int64)
    slot = np.full(len(trace), -1, dtype=np.int64)
    children: dict[tuple[int, int], int] = {}
    for record in trace:
        for k, group in enumerate(record["members"]):
            if len(group) == 1:
                continue
            child = by_ids.pop(tuple(sorted(group)), None)
            if child is None:
                raise ValueError(f"record {record['index']} group {k} has no child record")
            if parent[child] != -1:
                raise ValueError(f"record {child} has two parents")
            if trace[child]["depth"] != record["depth"] + 1:
                raise ValueError(f"record {child} depth does not follow its parent")
            parent[child] = record["index"]
            slot[child] = k
            children[(record["index"], k)] = child
    if by_ids:
        raise ValueError(f"{len(by_ids)} records unreachable from the root")
    return parent, slot, children


def _extend_exterior(record: dict, regions: list, base: dict) -> dict:
    """Exterior estimates after a record's groups are assigned regions (as in place())."""
    estimates = dict(base)
    for group, region in zip(record["members"], regions, strict=True):
        center = ((region[0] + region[2]) / 2, (region[1] + region[3]) / 2)
        for i in group:
            estimates[i] = center
    return estimates


def _child_frames(record: dict, region, xy, graph: Netlist, region_rule: str) -> list:
    """Child frames for one record, using the pipeline's configured region rule.

    `graph` and `region_rule` are explicit: the parent process assembles the design
    without ever running a worker initializer, so no process-global context may be
    required here.
    """
    if region_rule == "box":
        from .consistent_hierarchy import box_regions

        return box_regions(record["members"], tuple(region), np.asarray(xy), graph)
    return _regions(record["members"], graph, tuple(region), xy)


def _init_worker(
    graph_path, trace_path, checkpoint, device, steps, guidance, seed, threads, upstream, anchor, budget,
    region_rule="slice",
):
    from .diffusion import Sampler

    graph = Netlist.load(graph_path)
    _, trace = load_hierarchy(trace_path)
    parent, slot, children = build_tree(trace)
    _CTX.update(
        graph=graph,
        trace=trace,
        parent=parent,
        slot=slot,
        children=children,
        sampler=Sampler(
            checkpoint,
            steps=steps,
            guidance=guidance,
            device=device,
            upstream=upstream,
            threads=threads,
        ),
        seed=seed,
        anchor=anchor,
        budget=budget,
        region_rule=region_rule,
    )


def _replay_root():
    """Sample the root local graph inside a worker; the parent never touches torch."""
    graph = _CTX["graph"]
    trace = _CTX["trace"]
    coarse = coarse_graph(
        graph, trace[0]["members"], tuple(trace[0]["region"]), _CTX["anchor"], {}
    )
    tick = time.perf_counter()
    xy = _CTX["sampler"](coarse, _CTX["seed"])
    tolerance = 1e-6 * max(coarse.width, coarse.height)
    if not np.allclose(np.asarray(xy)[coarse.fixed], coarse.positions[coarse.fixed],
                       rtol=0, atol=tolerance):
        raise ValueError("root sampler moved a fixed object")
    return np.asarray(xy, dtype=np.float64), len(coarse.nodes), time.perf_counter() - tick


def _replay_shard(shard_start: int, root_xy: np.ndarray, output: str) -> dict:
    graph = _CTX["graph"]
    trace = _CTX["trace"]
    slot = _CTX["slot"]
    children = _CTX["children"]
    sampler = _CTX["sampler"]
    seed = _CTX["seed"]
    anchor = _CTX["anchor"]

    root = trace[0]
    root_regions = _child_frames(
        root, tuple(root["region"]), np.asarray(root_xy), graph, _CTX["region_rule"]
    )
    region = tuple(root_regions[slot[shard_start]])

    leaves_ids: list[np.ndarray] = []
    leaves_xy: list[np.ndarray] = []
    stack = [(shard_start, region, _extend_exterior(root, root_regions, {}))]
    stats = {
        "records": 0,
        "nodes": 0,
        "sampler_seconds": 0.0,
        "max_coarse": 0,
        "region_changed": 0,
        "max_coarse_delta": 0,
        "max_nets_delta": 0,
    }
    while stack:
        index, current, exterior = stack.pop()
        record = trace[index]
        coarse = coarse_graph(graph, record["members"], current, anchor, exterior)
        anchors = len(coarse.nodes) - len(record["members"])
        if len(coarse.nodes) > _CTX["budget"]:
            raise ValueError(f"record {index} local graph exceeds the node budget")
        if anchors < 0 or anchors > anchor:
            raise ValueError(f"record {index} produced {anchors} anchors beyond the limit {anchor}")
        if not np.allclose(current, record["region"], rtol=0, atol=1e-6):
            stats["region_changed"] += 1
        stats["max_coarse_delta"] = max(
            stats["max_coarse_delta"], abs(len(coarse.nodes) - record["coarse_nodes"])
        )
        stats["max_nets_delta"] = max(
            stats["max_nets_delta"], abs(len(coarse.nets) - record["coarse_nets"])
        )
        tick = time.perf_counter()
        xy = sampler(coarse, seed + index)
        stats["sampler_seconds"] += time.perf_counter() - tick
        xy = np.asarray(xy, dtype=np.float64)
        if xy.shape != (len(coarse.nodes), 2) or not np.isfinite(xy).all():
            raise ValueError(f"record {index} produced an invalid local placement")
        # Conditioning round-trips fixed positions through float32, so allow sub-dbu drift;
        # the assembled placement restores the exact canonical coordinates.
        tolerance = 1e-6 * max(coarse.width, coarse.height)
        if not np.allclose(xy[coarse.fixed], coarse.positions[coarse.fixed],
                           rtol=0, atol=tolerance):
            raise ValueError(f"record {index} sampler moved a fixed object")
        stats["records"] += 1
        stats["nodes"] += len(record["members"])
        stats["max_coarse"] = max(stats["max_coarse"], len(coarse.nodes))

        groups = record["members"]
        if all(len(group) == 1 for group in groups):
            leaves_ids.append(np.fromiter((g[0] for g in groups), dtype=np.int64, count=len(groups)))
            leaves_xy.append(xy[: len(groups)] + np.asarray(current[:2]))
            continue
        # The sampler returns positions local to this record's frame. `_child_frames`
        # expects global coordinates (box_regions clamps them against the parent frame),
        # so lift once here; the slice rule is invariant to this translation.
        global_xy = xy + np.asarray(current[:2])
        regions = _child_frames(record, current, global_xy, graph, _CTX["region_rule"])
        estimates = _extend_exterior(record, regions, exterior)
        for k in range(len(groups) - 1, -1, -1):
            if len(groups[k]) == 1:
                # A singleton group in a mixed record is placed at its region center,
                # exactly as HierarchicalPlacer.place() does.
                r = regions[k]
                leaves_ids.append(np.array([groups[k][0]], dtype=np.int64))
                leaves_xy.append(np.array([[(r[0] + r[2]) / 2, (r[1] + r[3]) / 2]]))
                continue
            child = children[(index, k)]
            stack.append((child, tuple(regions[k]), estimates))

    ids = np.concatenate(leaves_ids) if leaves_ids else np.zeros(0, dtype=np.int64)
    xy = np.concatenate(leaves_xy) if leaves_xy else np.zeros((0, 2))
    np.savez_compressed(output, ids=ids, xy=xy, start=np.array(shard_start), stats=json.dumps(stats))
    return {"shard": shard_start, "records": stats["records"], "nodes": int(len(ids)), **stats}


def assemble(graph: Netlist, trace: list, shard_files: list[Path]) -> tuple[np.ndarray, dict]:
    """Lift every local placement into global coordinates and check coverage."""
    placement = graph.positions.copy()
    covered = np.zeros(len(graph.nodes), dtype=np.int64)
    for path in shard_files:
        with np.load(path) as data:
            ids, xy = data["ids"], data["xy"]
        if len(ids) != len(xy):
            raise ValueError(f"shard {path} id/coordinate length mismatch")
        if len(ids) and (int(ids.min()) < 0 or int(ids.max()) >= len(graph.nodes)):
            raise ValueError(f"shard {path} contains out-of-range node indices")
        if np.unique(ids).size != len(ids):
            raise ValueError(f"shard {path} repeats a node within the shard")
        if graph.fixed[ids].any():
            raise ValueError(f"shard {path} places a fixed node")
        if covered[ids].any():
            raise ValueError(f"shard {path} repeats an already placed node")
        covered[ids] += 1
        placement[ids] = xy
    movable = np.flatnonzero(~graph.fixed)
    duplicated = int((covered[movable] > 1).sum())
    missing = np.flatnonzero(covered[movable] == 0)
    if duplicated or len(missing):
        raise ValueError(f"assembly incomplete: {len(missing)} missing, {duplicated} duplicated")
    placement[graph.fixed] = graph.positions[graph.fixed]
    detail = {
        "movable_placed": int(len(movable)),
        "missing": int(len(missing)),
        "duplicated": duplicated,
        "fixed_untouched": bool(np.array_equal(placement[graph.fixed], graph.positions[graph.fixed])),
        "shards": len(shard_files),
    }
    return placement, detail


def root_singletons(
    graph: Netlist, trace: list, root_xy: np.ndarray, region_rule: str = "slice"
) -> tuple[np.ndarray, np.ndarray]:
    """Place the root record's singleton groups at their region centers (as place() does)."""
    regions = _child_frames(
        trace[0], tuple(trace[0]["region"]), np.asarray(root_xy), graph, region_rule
    )
    ids, xy = [], []
    for k, group in enumerate(trace[0]["members"]):
        if len(group) == 1:
            r = regions[k]
            ids.append(group[0])
            xy.append(((r[0] + r[2]) / 2, (r[1] + r[3]) / 2))
    return np.asarray(ids, dtype=np.int64), np.asarray(xy, dtype=np.float64).reshape(-1, 2)


def write_root_leaves(
    path: Path, graph: Netlist, trace: list, root_xy: np.ndarray, region_rule: str = "slice"
) -> dict:
    ids, xy = root_singletons(graph, trace, root_xy, region_rule)
    np.savez_compressed(path, ids=ids, xy=xy, start=np.array(-1))
    return {"root_leaves": int(len(ids))}


def _shard_costs(trace: list) -> dict[int, float]:
    """Estimated sampler cost of every depth-1 subtree, used to schedule the largest first."""
    costs = {r["index"]: 0.42 + 0.004 * r["coarse_nodes"] for r in trace}
    sizes: dict[int, float] = {}
    position = 0
    for record in trace[1:]:
        if record["depth"] == 1:
            position = record["index"]
            sizes[position] = costs[record["index"]]
        else:
            sizes[position] += costs[record["index"]]
    return sizes


def replay(
    graph_path,
    trace_path,
    checkpoint,
    output,
    workers=8,
    steps=50,
    guidance="joint",
    device="cpu",
    seed=0,
    threads=1,
    upstream="vendor/chipdiffusion",
    resume=True,
    region_rule="slice",
):
    graph_path, trace_path, output = Path(graph_path), Path(trace_path), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary, trace = load_hierarchy(trace_path)
    graph = Netlist.load(graph_path)
    anchor = int(summary["context_nodes"])

    config = {
        "graph": str(graph_path.resolve()),
        "trace": str(trace_path.resolve()),
        "checkpoint": str(Path(checkpoint).resolve()),
        "steps": steps,
        "guidance": guidance,
        "device": device,
        "seed": seed,
        "anchor_limit": anchor,
        "region_rule": region_rule,
        "sampler": "hierarchical-replay-v1",
    }
    config_path = output / "run.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        if previous.get("config") != config and resume:
            raise ValueError("output directory was produced with a different configuration")
    config_path.write_text(json.dumps({"config": config}, indent=2) + "\n")

    root_xy_path = output / "root_xy.npy"
    bins = _shard_costs(trace)
    pending = []
    for shard in sorted((r["index"] for r in trace if r["depth"] == 1), key=lambda s: (-bins[s], s)):
        path = output / f"shard_{shard:04d}.npz"
        if resume and path.exists():
            continue
        pending.append(shard)
    if root_xy_path.exists() and resume:
        root_xy = np.load(root_xy_path)
    else:
        root_xy = None
    events = (output / "events.jsonl").open("a", encoding="utf-8")
    completed = len(bins) - len(pending)
    tick = time.perf_counter()
    results = []
    if pending or root_xy is None:
        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(
            max_workers=max(1, min(workers, len(bins))),
            mp_context=context,
            initializer=_init_worker,
            initargs=(
                graph_path, trace_path, checkpoint, device, steps, guidance, seed, threads,
                upstream, anchor, int(summary["budget"]), region_rule,
            ),
        ) as pool:
            if root_xy is None:
                root_xy, root_nodes, root_seconds = pool.submit(_replay_root).result()
                np.save(root_xy_path, root_xy)
                print(
                    json.dumps({"root_sampled": True, "nodes": root_nodes,
                                "seconds": round(root_seconds, 2)}),
                    flush=True,
                )
            futures = {
                pool.submit(_replay_shard, shard, root_xy, str(output / f"shard_{shard:04d}.npz")): shard
                for shard in pending
            }
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                completed += 1
                line = json.dumps({"shards_done": completed,
                                   "elapsed_s": round(time.perf_counter() - tick, 1), **result})
                events.write(line + "\n")
                events.flush()
                print(line, flush=True)
    events.close()
    root_detail = write_root_leaves(
        output / "root_leaves.npz", graph, trace, root_xy, region_rule
    )

    shard_files = sorted(output.glob("shard_*.npz"))
    placement, detail = assemble(graph, trace, [output / "root_leaves.npz"] + shard_files)
    detail.update(root_detail)
    np.savez_compressed(
        output / "placement.npz",
        xy=placement,
        fixed=graph.fixed,
        nodes=np.array([n.name for n in graph.nodes]),
    )
    report = {
        "config": config,
        "shards": len(shard_files),
        "records_expected": len(trace),
        "sampler_seconds_this_run": round(sum(r["sampler_seconds"] for r in results), 1),
        "assembly": detail,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (output / "inference.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
