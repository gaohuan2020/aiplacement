import hashlib

import numpy as np
import pytest
from _fixtures import deterministic_sampler, grid_design, mini_trace

from ai_placement.clustering import coarse_graph
from ai_placement.consistent_hierarchy import box_regions
from ai_placement.hierarchy import _regions
from ai_placement.hierarchical_inference import (
    _CTX,
    _child_frames,
    _replay_shard,
    assemble,
    build_tree,
    write_root_leaves,
)


def setup_context(graph, trace, anchor):
    parent, slot, children = build_tree(trace)
    _CTX.update(
        graph=graph,
        trace=trace,
        parent=parent,
        slot=slot,
        children=children,
        sampler=deterministic_sampler,
        seed=0,
        anchor=anchor,
        budget=8,
        region_rule="slice",
    )
    return parent, slot, children


def test_tree_covers_every_group_exactly_once():
    graph = grid_design(cells=18)
    trace = mini_trace(graph, budget=8, context=2)
    parent, slot, children = build_tree(trace)
    assert len(children) == len(trace) - 1
    assert (parent[1:] >= 0).all()
    for (record, k), child in children.items():
        assert trace[child]["depth"] == trace[record]["depth"] + 1
        assert slot[child] == k
        assert sorted(trace[record]["members"][k]) == sorted(
            i for group in trace[child]["members"] for i in group
        )


def test_replay_lifts_every_movable_node_and_keeps_fixed(tmp_path):
    graph = grid_design(cells=18)
    trace = mini_trace(graph, budget=8, context=2)
    setup_context(graph, trace, anchor=2)
    root = coarse_graph(graph, trace[0]["members"], tuple(trace[0]["region"]), 2, {})
    root_xy = deterministic_sampler(root, 0)

    files = [tmp_path / "root_leaves.npz"]
    write_root_leaves(files[0], graph, trace, root_xy)
    for record in trace:
        if record["depth"] != 1:
            continue
        path = tmp_path / f"shard_{record['index']:04d}.npz"
        stats = _replay_shard(record["index"], root_xy, str(path))
        assert stats["records"] >= 1
        files.append(path)
    assert files, "fixture must produce at least one depth-1 shard"

    placement, detail = assemble(graph, trace, sorted(files))
    assert detail["movable_placed"] == int((~graph.fixed).sum())
    assert detail["missing"] == 0 and detail["duplicated"] == 0
    assert detail["fixed_untouched"]
    assert np.isfinite(placement).all()
    movable = placement[~graph.fixed]
    assert (movable >= 0).all() and (movable <= np.array([graph.width, graph.height])).all()


def test_sampler_that_moves_a_fixed_object_is_rejected(tmp_path):
    graph = grid_design(cells=12)
    trace = mini_trace(graph, budget=8, context=2)
    setup_context(graph, trace, anchor=2)

    def sloppy(coarse, seed):
        xy = deterministic_sampler(coarse, seed)
        xy[coarse.fixed] += 100.0
        return xy

    _CTX["sampler"] = sloppy
    root = coarse_graph(graph, trace[0]["members"], tuple(trace[0]["region"]), 2, {})
    root_xy = deterministic_sampler(root, 0)
    shard = next(r["index"] for r in trace if r["depth"] == 1)
    with pytest.raises(ValueError, match="moved a fixed object"):
        _replay_shard(shard, root_xy, str(tmp_path / "bad.npz"))


def test_missing_leaf_member_is_caught_by_assembly(tmp_path):
    graph = grid_design(cells=12)
    trace = mini_trace(graph, budget=8, context=2)
    setup_context(graph, trace, anchor=2)
    root = coarse_graph(graph, trace[0]["members"], tuple(trace[0]["region"]), 2, {})
    root_xy = deterministic_sampler(root, 0)
    leaf = next(r for r in trace if all(len(m) == 1 for m in r["members"]))
    dropped = leaf["members"].pop()
    files = [tmp_path / "root_leaves.npz"]
    write_root_leaves(files[0], graph, trace, root_xy)
    for record in trace:
        if record["depth"] == 1:
            path = tmp_path / f"shard_{record['index']:04d}.npz"
            _replay_shard(record["index"], root_xy, str(path))
            files.append(path)
    assert leaf["members"], "fixture leaf must keep at least one member"
    with pytest.raises(ValueError, match="missing"):
        assemble(graph, trace, files)
    assert dropped


def test_assembly_rejects_repeated_shards(tmp_path):
    graph = grid_design(cells=12)
    trace = mini_trace(graph, budget=8, context=2)
    setup_context(graph, trace, anchor=2)
    root = coarse_graph(graph, trace[0]["members"], tuple(trace[0]["region"]), 2, {})
    root_xy = deterministic_sampler(root, 0)
    files = [tmp_path / "root_leaves.npz"]
    write_root_leaves(files[0], graph, trace, root_xy)
    for record in trace:
        if record["depth"] == 1:
            path = tmp_path / f"shard_{record['index']:04d}.npz"
            _replay_shard(record["index"], root_xy, str(path))
            files.append(path)
    with pytest.raises(ValueError, match="repeats"):
        assemble(graph, trace, files + files[:1])


def test_parent_assembly_needs_no_worker_context(tmp_path):
    """The parent assembling root leaves must not depend on forked-worker state."""
    graph = grid_design(cells=6)
    region = (0.0, 0.0, graph.width, graph.height)
    trace = [{"index": 0, "depth": 0, "members": [[0], [1, 2]], "region": list(region)}]
    root_xy = np.array(
        [[0.25 * graph.width, 0.25 * graph.height], [0.75 * graph.width, 0.75 * graph.height]]
    )
    saved = dict(_CTX)
    _CTX.clear()  # parent process: _init_worker never ran here
    try:
        for rule in ("slice", "box"):
            frames = (
                box_regions(trace[0]["members"], region, root_xy, graph)
                if rule == "box"
                else _regions(trace[0]["members"], graph, region, root_xy)
            )
            path = tmp_path / f"root_{rule}.npz"
            assert write_root_leaves(path, graph, trace, root_xy, rule) == {"root_leaves": 1}
            with np.load(path) as data:
                ids, xy = data["ids"], data["xy"]
            frame = frames[0]
            expected = ((frame[0] + frame[2]) / 2, (frame[1] + frame[3]) / 2)
            assert ids.tolist() == [0]
            assert np.allclose(xy[0], expected)
    finally:
        _CTX.clear()
        _CTX.update(saved)


def test_repeated_assembly_is_deterministic_and_preserves_shards(tmp_path):
    graph = grid_design(cells=18)
    trace = mini_trace(graph, budget=8, context=2)
    setup_context(graph, trace, anchor=2)
    root = coarse_graph(graph, trace[0]["members"], tuple(trace[0]["region"]), 2, {})
    root_xy = deterministic_sampler(root, 0)
    files = [tmp_path / "root_leaves.npz"]
    write_root_leaves(files[0], graph, trace, root_xy)
    for record in trace:
        if record["depth"] == 1:
            path = tmp_path / f"shard_{record['index']:04d}.npz"
            _replay_shard(record["index"], root_xy, str(path))
            files.append(path)
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files[1:]}

    first, detail = assemble(graph, trace, sorted(files))
    second, repeated = assemble(graph, trace, sorted(files))
    assert np.array_equal(first, second)
    assert detail == repeated
    assert digests == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files[1:]}

    with np.load(files[0]) as data:
        ids, xy = data["ids"], data["xy"]
    write_root_leaves(files[0], graph, trace, root_xy)
    with np.load(files[0]) as data:
        assert np.array_equal(ids, data["ids"])
        assert np.array_equal(xy, data["xy"])


def test_replay_shard_passes_global_coordinates_to_box_regions(tmp_path, monkeypatch):
    """A nonzero-origin parent frame must see child centres lifted to global coordinates."""
    graph = grid_design(cells=30)
    trace = mini_trace(graph, budget=8, context=2)
    setup_context(graph, trace, anchor=2)
    _CTX["region_rule"] = "box"

    root = trace[0]
    root_xy = np.tile([0.75 * graph.width, 0.75 * graph.height], (len(root["members"]), 1))
    shard = next(
        record["index"]
        for record in trace
        if record["depth"] == 1 and any(len(group) > 1 for group in record["members"])
    )

    samples = []

    def recording_sampler(coarse, seed):
        xy = deterministic_sampler(coarse, seed)
        samples.append(xy.copy())
        return xy

    _CTX["sampler"] = recording_sampler

    from ai_placement import consistent_hierarchy

    real_box_regions = consistent_hierarchy.box_regions
    checked = []

    def spying_box_regions(members, region, xy, *args, **kwargs):
        xy = np.asarray(xy)
        if samples:
            np.testing.assert_allclose(xy, samples[-1] + np.asarray(region[:2]))
            checked.append((tuple(region), xy.copy(), samples[-1].copy()))
        return real_box_regions(members, region, xy, *args, **kwargs)

    monkeypatch.setattr(consistent_hierarchy, "box_regions", spying_box_regions)
    _replay_shard(shard, root_xy, str(tmp_path / "shard.npz"))

    assert checked, "box rule must build at least one child frame"
    region, global_xy, local_xy = next(
        item for item in checked if item[0][0] > 0 or item[0][1] > 0
    )
    assert region[0] > 0 or region[1] > 0
    assert not np.allclose(local_xy, global_xy)


def test_slice_region_rule_is_unchanged_by_the_translation():
    graph = grid_design(cells=30)
    members = [[0, 1, 2], [3, 4], [5]]
    region = (3627.0, 3264.3, 11373.0, 10235.7)
    local = np.array([[100.0, 200.0], [3000.0, 2500.0], [6000.0, 5000.0]])
    record = {"members": members}

    expected = _regions(members, graph, region, local)
    assert _child_frames(record, region, local, graph, "slice") == expected
    assert _child_frames(record, region, local + np.asarray(region[:2]), graph, "slice") == expected


def test_assembly_rejects_duplicate_ids_within_one_shard(tmp_path):
    graph = grid_design(cells=6)
    movable = np.flatnonzero(~graph.fixed)
    path = tmp_path / "duplicate.npz"
    np.savez_compressed(
        path,
        ids=np.array([movable[0], movable[0]], dtype=np.int64),
        xy=np.zeros((2, 2)),
    )
    with pytest.raises(ValueError, match="within the shard"):
        assemble(graph, [], [path])


def test_shard_lifts_local_coordinates_by_frame_origin(tmp_path):
    graph = grid_design(cells=30)
    trace = mini_trace(graph, budget=8, context=2)
    _parent, slot, _children = setup_context(graph, trace, anchor=2)
    _CTX["region_rule"] = "box"
    root = trace[0]
    root_xy = np.tile(
        [0.85 * graph.width, 0.85 * graph.height], (len(root["members"]), 1)
    )
    frames = _child_frames(root, tuple(root["region"]), root_xy, graph, "box")
    shard = max(
        (
            record["index"]
            for record in trace
            if record["depth"] == 1 and all(len(group) == 1 for group in record["members"])
        ),
        key=lambda index: frames[slot[index]][0] + frames[slot[index]][1],
    )
    frame = frames[slot[shard]]
    assert frame[0] > 0 and frame[1] > 0

    recorded = {}

    def sampler(coarse, seed):
        xy = deterministic_sampler(coarse, seed)
        recorded[seed] = xy.copy()
        return xy

    _CTX["sampler"] = sampler
    path = tmp_path / "shard.npz"
    _replay_shard(shard, root_xy, str(path))
    with np.load(path) as data:
        ids, xy = data["ids"], data["xy"]
    assert ids.tolist() == [group[0] for group in trace[shard]["members"]]
    local = recorded[shard][: len(ids)]
    np.testing.assert_allclose(xy, local + np.asarray(frame[:2]))


def test_overlapping_box_frames_keep_one_final_owner_per_cell(tmp_path):
    graph = grid_design(cells=30)
    trace = mini_trace(graph, budget=8, context=2)
    _parent, _slot, _children = setup_context(graph, trace, anchor=2)
    _CTX["region_rule"] = "box"
    root = trace[0]
    # Predicting every root group at one point deliberately overlaps the frames.
    root_xy = np.tile([0.6 * graph.width, 0.6 * graph.height], (len(root["members"]), 1))
    frames = _child_frames(root, tuple(root["region"]), root_xy, graph, "box")

    def overlap(a, b):
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    assert any(
        overlap(frames[i], frames[j])
        for i in range(len(frames))
        for j in range(i + 1, len(frames))
    )

    files = [tmp_path / "root_leaves.npz"]
    write_root_leaves(files[0], graph, trace, root_xy, "box")
    for record in trace:
        if record["depth"] != 1:
            continue
        path = tmp_path / f"shard_{record['index']:04d}.npz"
        _replay_shard(record["index"], root_xy, str(path))
        files.append(path)
    placement, detail = assemble(graph, trace, sorted(files))
    assert detail["missing"] == 0 and detail["duplicated"] == 0
    assert detail["movable_placed"] == int((~graph.fixed).sum())
    assert np.isfinite(placement).all()

    owners = []
    for path in files:
        with np.load(path) as data:
            owners.extend(data["ids"].tolist())
    assert sorted(owners) == sorted(np.flatnonzero(~graph.fixed).tolist())
