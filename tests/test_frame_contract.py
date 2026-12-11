"""Training/inference Frame, Anchor, Root and validation-selection contracts."""

import copy
import json

import numpy as np
import pytest
from _fixtures import grid_design

from ai_placement.clustering import coarse_graph
from ai_placement.consistent_hierarchy import (
    _frame_plan,
    _simulated_parent_error,
    build_hierarchy,
    emit_consistent_dataset,
    save_hierarchy,
)
from ai_placement.hierarchical_inference import _child_frames, build_tree
from ai_placement.netlist import Netlist
from ai_placement.training_data import validation_records

BUDGET = 16
CONTEXT = 2
ANCHOR = 2


@pytest.fixture(scope="module")
def rocket_like(tmp_path_factory):
    graph = grid_design(cells=200)
    trace, summary = build_hierarchy(
        graph,
        budget=BUDGET,
        context_nodes=CONTEXT,
        levels=0,
        max_groups=6,
        seed=0,
        refine_rounds=0,
    )
    root = tmp_path_factory.mktemp("frame-contract")
    trace_path = save_hierarchy(trace, summary, root / "trace.json.gz")
    summary = emit_consistent_dataset(
        graph, trace_path, root / "dataset", copies=2, noise=0.3, anchor_limit=ANCHOR, seed=0
    )
    manifest = json.loads((root / "dataset/manifest.json").read_text())
    return graph, trace, root / "dataset", summary, manifest


def _node_tuple(node):
    return (node.name, node.kind, round(node.width, 9), round(node.height, 9))


def _net_tuple(net):
    return (
        net.name,
        net.weight,
        tuple((pin.node, round(pin.dx, 9), round(pin.dy, 9)) for pin in net.pins),
    )


def test_parent_error_ignores_reference_targets_with_fixed_bounds():
    half = np.array([[0.12, 0.08], [0.05, 0.20], [0.30, 0.15]])
    target_a = np.array([[0.50, 0.50], [0.25, 0.75], [0.60, 0.40]])
    target_b = target_a + np.array([[0.40, -0.35], [-0.20, 0.15], [0.05, 0.30]])

    error_a = _simulated_parent_error(target_a, half, np.random.default_rng(17), 0.3) - target_a
    error_b = _simulated_parent_error(target_b, half, np.random.default_rng(17), 0.3) - target_b

    np.testing.assert_allclose(error_a, error_b)
    assert np.all(np.abs(error_a) <= 0.9 * half + 1e-12)
    repeat = _simulated_parent_error(target_a, half, np.random.default_rng(17), 0.3) - target_a
    np.testing.assert_array_equal(error_a, repeat)


def test_root_error_is_independent_of_reference_spread(rocket_like):
    graph, trace, *_ = rocket_like
    plan_a = _frame_plan(graph, trace, seed=0, copy=0, noise=0.3)

    scaled = copy.deepcopy(graph)
    cx, cy = graph.width / 2, graph.height / 2
    for node in scaled.nodes:
        node.x = cx + (node.x - cx) * 1.4
        node.y = cy + (node.y - cy) * 1.4
    plan_b = _frame_plan(scaled, trace, seed=0, copy=0, noise=0.3)

    frame = np.asarray(trace[0]["region"], dtype=float)
    w, h = frame[2] - frame[0], frame[3] - frame[1]
    target_a = np.array([graph.positions[g].mean(axis=0) for g in trace[0]["members"]])
    target_b = np.array([scaled.positions[g].mean(axis=0) for g in trace[0]["members"]])
    target_a = (target_a - frame[:2]) / [w, h]
    target_b = (target_b - frame[:2]) / [w, h]
    np.testing.assert_allclose(
        plan_a.predictions[0] - target_a, plan_b.predictions[0] - target_b
    )


def test_every_dataset_frame_is_the_inference_frame(rocket_like):
    graph, trace, _out, _summary, manifest = rocket_like
    parent, slot, _children = build_tree(trace)
    plans = {copy: _frame_plan(graph, trace, seed=0, copy=copy, noise=0.3) for copy in (0, 1)}

    for sample in manifest["samples"]:
        index = sample["record"]
        plan = plans[sample["copy"]]
        assert sample["frame"] == [float(v) for v in plan.frames[index]]
        if index == 0:
            continue
        parent_index = int(parent[index])
        parent_frame = plan.frames[parent_index]
        w = parent_frame[2] - parent_frame[0]
        h = parent_frame[3] - parent_frame[1]
        prediction = plan.predictions[parent_index] * [w, h] + np.asarray(parent_frame[:2])
        frames = _child_frames(trace[parent_index], parent_frame, prediction, graph, "box")
        assert frames[slot[index]] == plan.frames[index]


def test_targets_are_representable_and_clipping_is_reported(rocket_like):
    _graph, trace, out, summary, manifest = rocket_like
    clipped = 0
    for sample in manifest["samples"]:
        index = sample["record"]
        stored = Netlist.load(out / sample["path"])
        x0, y0, x1, y1 = stored.metadata["frame"]
        w, h = x1 - x0, y1 - y0
        groups = len(trace[index]["members"])
        target = np.array([[node.x / w, node.y / h] for node in stored.nodes[:groups]])
        assert ((target >= 0.0) & (target <= 1.0)).all()
        assert len(stored.nodes) <= 128
        clipped += int(stored.metadata["targets_clipped"])
    assert summary["targets_out_of_frame"] == 0
    assert summary["targets_clipped"] == 0
    assert clipped == 0
    assert summary["max_target_deviation"] == 0.0
    assert summary["candidate_samples"] == summary["samples"] + summary["skipped_clipped_samples"]
    assert summary["candidate_targets"] == summary["targets"] + summary["skipped_sample_targets"]
    assert summary["skipped_clipped_samples"] > 0


def test_anchors_match_inference_coarse_graph(rocket_like):
    graph, trace, out, _summary, manifest = rocket_like
    plans = {copy: _frame_plan(graph, trace, seed=0, copy=copy, noise=0.3) for copy in (0, 1)}
    for sample in manifest["samples"]:
        index = sample["record"]
        plan = plans[sample["copy"]]
        groups = trace[index]["members"]
        expected = coarse_graph(
            graph, groups, tuple(plan.frames[index]), ANCHOR, plan.exterior[index]
        )
        stored = Netlist.load(out / sample["path"])
        assert [_node_tuple(n) for n in stored.nodes] == [_node_tuple(n) for n in expected.nodes]
        assert len(stored.nodes) - len(groups) <= ANCHOR
        assert [_net_tuple(n) for n in stored.nets] == [_net_tuple(n) for n in expected.nets]
        # Group nodes carry clipped targets; anchors must be the exact inference positions.
        for k in range(len(groups), len(stored.nodes)):
            assert stored.nodes[k].x == pytest.approx(expected.nodes[k].x)
            assert stored.nodes[k].y == pytest.approx(expected.nodes[k].y)


def test_root_train_input_matches_replay_root_semantics(rocket_like):
    graph, trace, out, summary, manifest = rocket_like
    roots = [s for s in manifest["samples"] if s.get("root")]
    assert roots
    train_root = next(s for s in roots if s["split"] == "train")
    diagnostic = [s for s in roots if s["split"] == "val"]
    assert all(s["diagnostic"] for s in diagnostic)
    assert summary["root_train_samples"] == 1
    assert len(diagnostic) == summary["root_diagnostic_samples"]
    assert train_root["frame"] == [0.0, 0.0, graph.width, graph.height]

    stored = Netlist.load(out / train_root["path"])
    groups = trace[0]["members"]
    expected = coarse_graph(graph, groups, (0.0, 0.0, graph.width, graph.height), ANCHOR, {})
    assert [_node_tuple(n) for n in stored.nodes] == [_node_tuple(n) for n in expected.nodes]
    assert [_net_tuple(n) for n in stored.nets] == [_net_tuple(n) for n in expected.nets]


def test_validation_selection_covers_largest_graphs_deterministically():
    sizes = [2, 2, 3, 5, 5, 8, 8, 13, 21, 34]
    records = [{"path": f"p{i}", "nodes": n} for i, n in enumerate(sizes)]
    picks = validation_records(records, 5)
    assert len(picks) == 5
    assert picks[0]["nodes"] == 34
    assert len({p["path"] for p in picks}) == 5
    assert len({p["nodes"] for p in picks}) >= 4
    assert validation_records(records, 5) == picks
    assert {p["path"] for p in validation_records(records, 100)} == {p["path"] for p in records}
    assert validation_records(records, 0) == []


def test_root_diagnostics_do_not_enter_selection(rocket_like):
    _graph, _trace, _out, _summary, manifest = rocket_like
    val = [r for r in manifest["samples"] if r["split"] == "val" and not r.get("diagnostic", False)]
    diagnostics = [r for r in manifest["samples"] if r.get("diagnostic", False)]
    assert diagnostics and all(r.get("root") for r in diagnostics)
    assert not any(r.get("root") for r in val)
    selected = validation_records(val, 3)
    assert not ({r["path"] for r in diagnostics} & {r["path"] for r in selected})


def test_every_movable_cell_has_exactly_one_leaf_owner(rocket_like):
    graph, trace, *_ = rocket_like
    owners = {}
    for record in trace:
        for group in record["members"]:
            if len(group) == 1:
                owners[group[0]] = owners.get(group[0], 0) + 1
    movable = set(np.flatnonzero(~graph.fixed).tolist())
    assert owners
    assert set(owners) == movable
    assert set(owners.values()) == {1}
