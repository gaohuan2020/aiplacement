"""Focused contracts for deterministic validation-record selection."""

from collections import Counter

from ai_placement.training_data import validation_records


def record(record_id, copy=0, nodes=10, depth=1, parent="sub-1"):
    return {
        "record": record_id,
        "copy": copy,
        "nodes": nodes,
        "depth": depth,
        "parent_id": parent,
        "path": f"r{record_id:05d}-c{copy}.json",
    }


def test_copies_of_one_record_are_not_independent_examples():
    records = [
        record(0, 0),
        record(0, 1),
        record(1, 0),
        record(1, 1),
        record(2, 0),
    ]
    picks = validation_records(records, 3)
    assert [p["record"] for p in picks] == [0, 1, 2]
    assert all(p["copy"] == 0 for p in picks)


def test_count_beyond_unique_records_returns_each_record_once():
    records = [record(0, 0), record(0, 1), record(1, 0), record(2, 0)]
    picks = validation_records(records, 100)
    assert len(picks) == 3
    assert {p["record"] for p in picks} == {0, 1, 2}
    assert validation_records(records, 100) == picks


def test_default_selection_covers_available_subtrees_and_depths():
    records = []
    for index, subtree in enumerate(["sub-a", "sub-b", "sub-c"]):
        for depth, nodes in [(1, 10), (2, 20), (3, 30)]:
            records.append(record(index * 10 + depth, nodes=nodes, depth=depth, parent=subtree))

    picks = validation_records(records, 3, balanced=False)
    assert len(picks) == 3
    assert {p["parent_id"] for p in picks} == {"sub-a", "sub-b", "sub-c"}
    assert {p["depth"] for p in picks} == {1, 2, 3}


def test_balanced_selects_by_node_size_while_default_selects_by_subtree():
    records = [
        record(1, nodes=10, depth=1, parent="sub-a"),
        record(2, nodes=20, depth=1, parent="sub-b"),
        record(3, nodes=30, depth=1, parent="sub-c"),
        record(4, nodes=40, depth=1, parent="sub-d"),
    ]

    default = validation_records(records, 3, balanced=False)
    balanced = validation_records(records, 3, balanced=True)

    assert {p["parent_id"] for p in default} == {"sub-a", "sub-b", "sub-c"}
    assert [p["nodes"] for p in balanced] == [40, 30, 20]
    assert default != balanced


def test_balanced_deduplicates_copies_before_size_allocation():
    records = [
        record(size * 10 + index, copy, nodes=size, depth=1, parent="sub-1")
        for size in (8, 16, 32)
        for index in range(3)
        for copy in (0, 1)
    ]
    picks = validation_records(records, 6, balanced=True)
    assert len(picks) == 6
    assert len({p["record"] for p in picks}) == 6
    assert Counter(p["nodes"] for p in picks) == {8: 2, 16: 2, 32: 2}


def test_selection_is_independent_of_input_order():
    records = [
        record(0, 0, nodes=10, depth=1, parent="sub-a"),
        record(0, 1, nodes=10, depth=1, parent="sub-a"),
        record(1, 0, nodes=20, depth=2, parent="sub-b"),
        record(2, 0, nodes=30, depth=3, parent="sub-c"),
    ]
    forward = validation_records(records, 3, balanced=True)
    reverse = validation_records(list(reversed(records)), 3, balanced=True)
    assert forward == reverse
