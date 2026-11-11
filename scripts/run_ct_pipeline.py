"""CT grouping -> bounded graph placement -> raw-netlist cell reflow -> PLC scores."""

import argparse
import copy
from pathlib import Path

from ai_placement.ct_integration import dreamplace_ct, evaluate_ct, group_ct
from ai_placement.experiments import dump_json, plot_placement
from ai_placement.hierarchy import HierarchicalPlacer
from ai_placement.io import write_plc
from ai_placement.legalize import legalize
from ai_placement.metrics import evaluate
from ai_placement.netlist import Netlist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("netlist")
    p.add_argument("placement")
    p.add_argument("--output", required=True)
    p.add_argument("--backend", choices=["google", "tilos"], required=True)
    p.add_argument("--binary")
    p.add_argument("--dreamplace-root", required=True)
    p.add_argument("--budgets", type=int, nargs="+", default=[32, 64, 128])
    p.add_argument("--soft-clusters", type=int, default=32)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--checkpoint")
    p.add_argument("--sampling-steps", type=int, default=50)
    args = p.parse_args()
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    grouping = group_ct(
        args.netlist, args.placement, out / "grouping", soft_clusters=args.soft_clusters
    )
    graph = Netlist.load(grouping["canonical"])
    reference = evaluate_ct(
        args.netlist, args.placement, out / "reference", backend=args.backend, binary=args.binary
    )
    records = []
    sampler = None
    if args.checkpoint:
        from ai_placement.diffusion import Sampler

        sampler = Sampler(args.checkpoint, args.sampling_steps)
    for budget in args.budgets:
        run = out / f"budget{budget}"
        run.mkdir()
        xy, trace = HierarchicalPlacer(
            budget=budget,
            initializer="diffusion" if sampler else "spectral",
            sampler=sampler,
            refinement_passes=2,
        ).place(graph)
        # Protobuf stores dimensions as float32, whereas a PLC implementation may
        # parse their decimal rendering as float64. Keep a physical clearance well
        # above that roundoff so a touching packing survives the backend handoff.
        clearance = 1e-6 * max(graph.width, graph.height)
        padded = copy.deepcopy(graph)
        for n in padded.nodes:
            if n.kind != "port" and not n.fixed:
                n.width += 2 * clearance
                n.height += 2 * clearance
        xy, padding_result = legalize(padded, xy)
        if not padding_result["packing_success"]:
            raise ValueError("Could not pack coarse objects with backend conversion clearance")
        metrics = evaluate(graph, xy)
        proposed = Netlist.load(grouping["canonical"])
        for n, pos in zip(proposed.nodes, xy, strict=True):
            n.x, n.y = map(float, pos)
        proposed.save(run / "macro-placement.json")
        write_plc(proposed, xy, run / "macro-placement.plc")
        plot_placement(proposed, xy, run / "coarse-placement.png")
        dump_json(run / "hierarchy.json", trace)
        if not metrics["legal"]:
            raise ValueError(f"Coarse placement at budget {budget} is not legal")
        reflow = dreamplace_ct(
            args.netlist,
            args.placement,
            run / "reflow",
            backend=args.backend,
            binary=args.binary,
            dreamplace_root=args.dreamplace_root,
            macro_placement=run / "macro-placement.json",
            iterations=args.iterations,
        )
        records.append(
            {
                "budget": budget,
                "max_input_nodes": trace["max_input_nodes"],
                "physical_handoff_clearance": clearance,
                "coarse_geometry": metrics,
                "reflow": reflow,
            }
        )
        dump_json(
            out / "summary.json", {"grouping": grouping, "reference": reference, "runs": records}
        )
    print(out / "summary.json")


if __name__ == "__main__":
    main()
