"""Regression: `legalize-rows --strict` runs site/core validation and fails closed."""

import json

import numpy as np
import pytest
from _fixtures import strict_design

from ai_placement.cli import main
from ai_placement.netlist import Netlist, Node


def _run(tmp_path, graph, xy, *extra):
    netlist = tmp_path / "graph.json"
    source = tmp_path / "source.npz"
    output = tmp_path / "placed.npz"
    graph.save(netlist)
    np.savez(source, xy=xy, fixed=graph.fixed)
    main(
        [
            "legalize-rows",
            str(netlist),
            str(source),
            "--output",
            str(output),
            *extra,
        ]
    )
    return output, json.loads(output.with_suffix(".json").read_text())


def test_cli_strict_mode_records_checked_site_and_core(tmp_path):
    graph = strict_design()
    rng = np.random.default_rng(13)
    noisy = graph.positions + rng.normal(0, 250, graph.positions.shape)
    noisy[graph.fixed] = graph.positions[graph.fixed]
    output, data = _run(tmp_path, graph, noisy, "--strict")

    assert data["mode"] == "strict"
    assert data["verification"]["site_checked"] is True
    assert data["verification"]["core_checked"] is True
    assert data["verification"]["site_misaligned"] == 0
    assert data["verification"]["core_violations"] == 0
    assert data["legalization"] == {
        "mode": "strict",
        "site_checked": True,
        "core_checked": True,
        "site_misaligned": 0,
        "core_violations": 0,
        "legal": True,
    }
    assert output.exists()


def test_cli_strict_mode_rejects_a_placement_it_cannot_legalize(tmp_path):
    nodes = [
        Node(f"c{i}", 560, 1800, 300 + 560 * i, 900, "stdcell") for i in range(6)
    ]
    graph = Netlist("impossible", 3600.0, 1800.0, nodes, []).validate()
    with pytest.raises(SystemExit) as exit_info:
        _run(
            tmp_path,
            graph,
            graph.positions,
            "--strict",
            "--core",
            "0",
            "0",
            "600",
            "1800",
            "--site-pitch",
            "280",
            "--site-origin",
            "0",
        )
    assert exit_info.value.code not in (0, None)
    data = json.loads((tmp_path / "placed.json").read_text())
    assert data["mode"] == "strict"
    assert data["verification"]["site_checked"] is True
    assert data["verification"]["core_checked"] is True
    assert data["verification"]["core_violations"] >= 1
    assert data["legalization"]["legal"] is False


def test_cli_default_mode_rejects_strict_only_options(tmp_path):
    graph = strict_design()
    with pytest.raises(SystemExit, match="strict grid options require --strict"):
        _run(tmp_path, graph, graph.positions, "--no-net-aware")
    with pytest.raises(SystemExit, match="strict grid options require --strict"):
        _run(tmp_path, graph, graph.positions, "--row-penalty", "0.25")
