#!/usr/bin/env python
"""EXPERIMENTAL: run the global-assignment + Abacus candidate on one placement.

The candidate is not the production legalizer and makes no optimality claim.
Exit code 0 means the independent strict verifier and every capacity/packing
check passed; 2 means the candidate failed and no weaker mode was substituted.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ai_placement.global_abacus import legalize_global_abacus
from ai_placement.metrics import hpwl
from ai_placement.netlist import Netlist
from ai_placement.rowlegalize import strict_layout_grid


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("netlist")
    parser.add_argument("placement")
    parser.add_argument("--output", required=True, help="New experiment directory")
    parser.add_argument("--bands", type=int, default=4)
    parser.add_argument("--tie-tolerance-sites", type=float, default=1.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    graph = Netlist.load(args.netlist)
    with np.load(args.placement, allow_pickle=False) as data:
        source = data["xy"] if data.files and "xy" in data.files else data["arr_0"]
    grid = strict_layout_grid(graph)

    started = time.perf_counter()
    placed, report = legalize_global_abacus(
        graph,
        source,
        grid,
        bands=args.bands,
        tie_tolerance_sites=args.tie_tolerance_sites,
    )
    runtime = time.perf_counter() - started

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=args.overwrite)
    np.savez_compressed(output / "placement.npz", xy=placed, fixed=graph.fixed)

    raw_hpwl = hpwl(graph, source)
    candidate_hpwl = hpwl(graph, placed)
    capacity = np.asarray(report["assignment"]["row_capacity_sites"], dtype=np.float64)
    demand = np.asarray(report["packing"]["final_row_demand_sites"], dtype=np.float64)
    utilization = demand / np.maximum(capacity, 1.0)
    data = {
        "candidate": "global-abacus",
        "status": "experimental",
        "optimality_claim": "none; bounded greedy assignment plus Abacus packing",
        "netlist": str(Path(args.netlist).resolve()),
        "placement": str(Path(args.placement).resolve()),
        "bands": args.bands,
        "tie_tolerance_sites": args.tie_tolerance_sites,
        "runtime_seconds": runtime,
        "reference_hpwl": hpwl(graph, graph.positions),
        "raw_hpwl": raw_hpwl,
        "candidate_hpwl": candidate_hpwl,
        "hpwl_ratio_candidate_over_raw": (
            candidate_hpwl / raw_hpwl if raw_hpwl else None
        ),
        "row_capacity": {
            "rows": int(len(capacity)),
            "rows_over_100": int((demand > capacity).sum()),
            "rows_above_90": int((demand > 0.9 * capacity).sum()),
            "empty_rows": int((demand == 0).sum()),
            "max_utilization": float(utilization.max()) if len(utilization) else 0.0,
            "p95_utilization": float(np.percentile(utilization, 95)) if len(utilization) else 0.0,
        },
        "report": report,
    }
    (output / "metrics.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    summary = {
        "output": str(output),
        "legal": report["legal"],
        "runtime_seconds": runtime,
        "raw_hpwl": data["raw_hpwl"],
        "candidate_hpwl": data["candidate_hpwl"],
        "unplaced": len(report["packing"]["unplaced"]),
        "site_misaligned": report["verification"]["site_misaligned"],
        "core_violations": report["verification"]["core_violations"],
        "rows_over_100": data["row_capacity"]["rows_over_100"],
        "mean_row_move": report["packing"]["mean_row_move"],
        "max_row_move": report["packing"]["max_row_move"],
    }
    print(json.dumps(summary, indent=2))
    return 0 if report["legal"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
