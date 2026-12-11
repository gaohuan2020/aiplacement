"""All commands run inside the uv-managed environment."""

import argparse
import json
import platform
import shutil
from pathlib import Path

import numpy as np

from .experiments import dump_json, make_dataset, plot_placement
from .hierarchy import HierarchicalPlacer
from .io import read_bookshelf, read_ct, write_plc
from .metrics import evaluate
from .netlist import Netlist
from .synthetic import generate


def main(argv=None):
    p = argparse.ArgumentParser(prog="ai-placement")
    sub = p.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor")
    doctor.add_argument("--output", default="results/environment.json")
    ct = sub.add_parser("import-ct")
    ct.add_argument("netlist")
    ct.add_argument("--plc")
    ct.add_argument("--width", type=float)
    ct.add_argument("--height", type=float)
    ct.add_argument("--output", required=True)
    book = sub.add_parser("import-bookshelf")
    book.add_argument("aux")
    book.add_argument("--unfix-macros", action="store_true")
    book.add_argument("--output", required=True)
    plc = sub.add_parser("evaluate-plc")
    plc.add_argument("netlist")
    plc.add_argument("placement")
    plc.add_argument("--binary", required=True)
    plc.add_argument("--output")
    for action in ["group-ct", "evaluate-ct", "dreamplace-ct"]:
        parser = sub.add_parser(action)
        parser.add_argument("netlist")
        parser.add_argument("placement")
        parser.add_argument("--output", required=True)
        parser.add_argument("--runtime-python")
        parser.add_argument("--timeout", type=float, default=600)
        if action == "group-ct":
            parser.add_argument("--soft-clusters", type=int, default=32)
            parser.add_argument("--utilization", type=float, default=0.7)
            parser.add_argument("--fixed-logic-levels", type=int, default=1)
            parser.add_argument(
                "--partition", choices=["connectivity", "random", "hmetis"], default="connectivity"
            )
            parser.add_argument("--hmetis")
            parser.add_argument("--breakup", action="store_true")
        else:
            parser.add_argument("--backend", choices=["google", "tilos"], default="google")
            parser.add_argument("--binary")
            if action == "dreamplace-ct":
                parser.add_argument("--dreamplace-root", required=True)
                parser.add_argument(
                    "--macro-placement", help="Canonical JSON with proposed hard-macro positions"
                )
                parser.add_argument("--iterations", type=int, default=1000)
                parser.add_argument("--target-density", type=float, default=0.8)
                parser.add_argument("--bins", type=int, default=32)
    syn = sub.add_parser("generate")
    syn.add_argument("--nodes", type=int, default=64)
    syn.add_argument("--seed", type=int, default=0)
    syn.add_argument("--density", type=float, default=0.45)
    syn.add_argument("--output", required=True)
    ds = sub.add_parser("dataset")
    ds.add_argument("--counts", type=int, nargs="+", default=[32, 64, 128])
    ds.add_argument("--train", type=int, default=100)
    ds.add_argument("--val", type=int, default=20)
    ds.add_argument("--test", type=int, default=20)
    ds.add_argument("--seed", type=int, default=0)
    ds.add_argument("--output", required=True)
    ds.add_argument("--generator", choices=["tiling", "matched"], default="tiling")
    place = sub.add_parser("place")
    place.add_argument("netlist")
    place.add_argument("--budget", type=int, choices=[32, 64, 128], default=128)
    place.add_argument("--context-nodes", type=int, default=8)
    place.add_argument(
        "--partition", choices=["connectivity", "random", "hmetis"], default="connectivity"
    )
    place.add_argument("--hmetis")
    place.add_argument(
        "--initializer", choices=["random", "spectral", "diffusion"], default="spectral"
    )
    place.add_argument("--checkpoint")
    place.add_argument("--sampling-steps", type=int, default=50)
    place.add_argument("--guidance", choices=["none", "legality", "joint"], default="joint")
    place.add_argument("--device", choices=["cpu", "cuda"])
    place.add_argument("--seed", type=int, default=0)
    place.add_argument("--output", required=True)
    place.add_argument("--refinement-passes", type=int, default=0)
    ev = sub.add_parser("evaluate")
    ev.add_argument("netlist")
    ev.add_argument("placement")
    ev.add_argument("--output")
    train = sub.add_parser("train")
    train.add_argument("dataset")
    train.add_argument("--output", required=True)
    train.add_argument("--steps", type=int, default=500)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--size", choices=["small", "medium", "large"], default="small")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--lr", type=float, default=2e-4)
    train.add_argument("--resume")
    train.add_argument("--init-from", help="Warm start: load model weights strictly, fresh optimizer")
    train.add_argument("--patience", type=int, default=0, help="Stop after N validations without improvement")
    train.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="Keep an independent step-NNNNNN.pt every N steps; 0 keeps only latest/best",
    )
    train.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda",
        help="Training defaults to CUDA; unavailable CUDA is an error",
    )
    train.add_argument("--conditioning-v2", action="store_true")
    train.add_argument("--cache-size", type=int, default=128)
    train.add_argument("--validation-every", type=int, default=50)
    train.add_argument("--validation-samples", type=int, default=8)
    train.add_argument("--validation-balanced", action="store_true")
    train.add_argument(
        "--root-every",
        type=int,
        default=500,
        help="Force the real root training graph every N global steps; 0 disables",
    )
    replay = sub.add_parser("replay-hierarchy")
    replay.add_argument("netlist")
    replay.add_argument("trace")
    replay.add_argument("--checkpoint", required=True)
    replay.add_argument("--output", required=True)
    replay.add_argument("--workers", type=int, default=8)
    replay.add_argument("--sampling-steps", type=int, default=50)
    replay.add_argument("--guidance", choices=["none", "legality", "joint"], default="joint")
    replay.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    replay.add_argument("--seed", type=int, default=0)
    replay.add_argument("--threads", type=int, default=1)
    replay.add_argument("--upstream", default="vendor/chipdiffusion")
    replay.add_argument("--no-resume", action="store_true")
    replay.add_argument("--region-rule", choices=["slice", "box"], default="slice")
    rows = sub.add_parser("legalize-rows")
    rows.add_argument("netlist")
    rows.add_argument("placement")
    rows.add_argument("--output", required=True)
    rows.add_argument("--max-row-search", type=int, default=64)
    rows.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Enforce site alignment, core containment, row/fixed-object overlap and "
            "packing success, then fail closed if the independent verifier disagrees. "
            "Not a foundry DRC or LEF/DEF signoff."
        ),
    )
    rows.add_argument("--site-pitch", type=float, help="Site pitch in DBU (default: infer)")
    rows.add_argument("--site-origin", type=float, help="Site origin in DBU (default: infer)")
    rows.add_argument(
        "--core",
        type=float,
        nargs=4,
        metavar=("X0", "Y0", "X1", "Y1"),
        help="Core rectangle in netlist coordinates (default: metadata)",
    )
    rows.add_argument(
        "--row-penalty",
        type=float,
        default=None,
        help="Strict mode cost per spilled row, in row pitches (default: 0.5)",
    )
    rows.add_argument(
        "--no-net-aware",
        action="store_true",
        help="Strict mode: place at the input position instead of net-median targets",
    )
    spatial = sub.add_parser("spatial-dataset")
    spatial.add_argument("netlist")
    spatial.add_argument("--output", required=True)
    spatial.add_argument("--capacity", type=int, default=120)
    spatial.add_argument("--anchor-limit", type=int, default=8)
    spatial.add_argument("--seed", type=int, default=0)
    spatial.add_argument("--val-fraction", type=float, default=0.125)
    spatial.add_argument("--test-fraction", type=float, default=0.125)
    for ablation in ["attention", "encodings", "mlp"]:
        train.add_argument(f"--no-{ablation}", action="store_true")
    hier = sub.add_parser("consistent-hierarchy")
    hier.add_argument("netlist")
    hier.add_argument("--output", required=True, help="Directory for trace.json.gz and audit")
    hier.add_argument("--budget", type=int, default=128)
    hier.add_argument("--context-nodes", type=int, default=8)
    hier.add_argument("--levels", type=int, default=4)
    hier.add_argument("--max-groups", type=int, default=120)
    hier.add_argument("--seed", type=int, default=0)
    hier.add_argument("--refine-rounds", type=int, default=2)
    hier.add_argument("--gate", type=float, default=0.12)
    hier.add_argument("--max-imbalance", type=float, default=1.35)
    ds = sub.add_parser("consistent-dataset")
    ds.add_argument("netlist")
    ds.add_argument("--trace", required=True)
    ds.add_argument("--output", required=True)
    ds.add_argument("--copies", type=int, default=4)
    ds.add_argument("--noise", type=float, default=0.03)
    ds.add_argument("--anchor-limit", type=int, default=8)
    ds.add_argument("--seed", type=int, default=0)
    ds.add_argument("--val-fraction", type=float, default=0.125)
    ds.add_argument("--test-fraction", type=float, default=0.125)
    run = sub.add_parser("experiment")
    run.add_argument("config")
    args = p.parse_args(argv)
    if args.command == "doctor":
        import torch

        data = {
            "python": platform.python_version(),
            "architecture": platform.machine(),
            "uv": shutil.which("uv"),
            "torch": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "external_tools": {
                x: shutil.which(x) for x in ["hmetis", "shmetis", "plc_wrapper_main", "docker"]
            },
        }
        if torch.cuda.is_available():
            x = torch.ones(16, 16, device="cuda", requires_grad=True)
            loss = (x @ x).sum()
            loss.backward()
            torch.cuda.synchronize()
            data.update(
                device=torch.cuda.get_device_name(),
                capability=list(torch.cuda.get_device_capability()),
                cuda_matmul=float(loss.detach()),
                cuda_backward=bool(x.grad.isfinite().all()),
            )
        dump_json(args.output, data)
    elif args.command in ("import-ct", "import-bookshelf", "generate"):
        if args.command == "import-ct":
            g = read_ct(args.netlist, args.plc, args.width, args.height)
        elif args.command == "import-bookshelf":
            g = read_bookshelf(args.aux)
            if args.unfix_macros:
                for n in g.nodes:
                    if n.kind == "macro":
                        n.fixed = False
        else:
            g = generate(args.nodes, args.seed, density=args.density)
        g.save(args.output)
        data = {
            "output": args.output,
            "nodes": len(g.nodes),
            "nets": len(g.nets),
            "reference_metrics": evaluate(g, g.positions),
        }
    elif args.command == "dataset":
        data = make_dataset(
            args.output, args.counts, args.train, args.val, args.test, args.seed, args.generator
        )
    elif args.command in ("group-ct", "evaluate-ct", "dreamplace-ct"):
        from .ct_integration import dreamplace_ct, evaluate_ct, group_ct

        options = {"runtime_python": args.runtime_python, "timeout": args.timeout}
        if args.command == "group-ct":
            data = group_ct(
                args.netlist,
                args.placement,
                args.output,
                **options,
                soft_clusters=args.soft_clusters,
                utilization=args.utilization,
                fixed_logic_levels=args.fixed_logic_levels,
                partition=args.partition,
                hmetis=args.hmetis,
                breakup=args.breakup,
            )
        elif args.command == "evaluate-ct":
            data = evaluate_ct(
                args.netlist,
                args.placement,
                args.output,
                **options,
                backend=args.backend,
                binary=args.binary,
            )
        else:
            data = dreamplace_ct(
                args.netlist,
                args.placement,
                args.output,
                **options,
                backend=args.backend,
                binary=args.binary,
                dreamplace_root=args.dreamplace_root,
                macro_placement=args.macro_placement,
                iterations=args.iterations,
                target_density=args.target_density,
                bins=args.bins,
            )
    elif args.command == "place":
        g = Netlist.load(args.netlist)
        sampler = None
        if args.initializer == "diffusion":
            if not args.checkpoint:
                p.error("diffusion initializer requires --checkpoint")
            from .diffusion import Sampler

            sampler = Sampler(args.checkpoint, args.sampling_steps, args.guidance, args.device)
        xy, details = HierarchicalPlacer(
            args.budget,
            args.partition,
            args.initializer,
            args.context_nodes,
            args.seed,
            sampler,
            args.hmetis,
            refinement_passes=args.refinement_passes,
        ).place(g)
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "placement.npy", xy)
        dump_json(out / "hierarchy.json", details)
        data = evaluate(g, xy) | {
            "max_input_nodes": details["max_input_nodes"],
            "packing_success": details["packing_success"],
        }
        dump_json(out / "metrics.json", data)
        plot_placement(g, xy, out / "placement.png")
        if g.metadata.get("source") == "circuit_training":
            write_plc(g, xy, out / "placement.plc")
        for n, predicted in zip(g.nodes, xy, strict=True):
            n.x, n.y = map(float, predicted)
        g.save(out / "placed-netlist.json")
    elif args.command == "evaluate-plc":
        from .ct_bridge import evaluate_plc

        data = evaluate_plc(args.netlist, args.placement, args.binary)
        if args.output:
            dump_json(args.output, data)
    elif args.command == "evaluate":
        data = evaluate(Netlist.load(args.netlist), np.load(args.placement, allow_pickle=False))
        if args.output:
            dump_json(args.output, data)
    elif args.command == "replay-hierarchy":
        from .hierarchical_inference import replay

        g = Netlist.load(args.netlist)
        data = replay(
            args.netlist,
            args.trace,
            args.checkpoint,
            args.output,
            workers=args.workers,
            steps=args.sampling_steps,
            guidance=args.guidance,
            device=args.device,
            seed=args.seed,
            threads=args.threads,
            upstream=args.upstream,
            resume=not args.no_resume,
            region_rule=args.region_rule,
        )
        from .metrics import hpwl

        placement = np.load(Path(args.output) / "placement.npz", allow_pickle=False)["xy"]
        data["reference_hpwl"] = hpwl(g, g.positions)
        data["placement_hpwl"] = hpwl(g, placement)
        dump_json(Path(args.output) / "metrics.json", data)
    elif args.command == "legalize-rows":
        from . import rowlegalize

        g = Netlist.load(args.netlist)
        with np.load(args.placement, allow_pickle=False) as data:
            source = data["xy"] if data.files and "xy" in data.files else data["arr_0"]
        from .metrics import hpwl

        if not args.strict and (
            args.core is not None
            or args.site_pitch is not None
            or args.site_origin is not None
            or args.row_penalty is not None
            or args.no_net_aware
        ):
            raise SystemExit("strict grid options require --strict")
        if args.strict:
            grid = rowlegalize.strict_layout_grid(
                g,
                core=args.core,
                site_pitch=args.site_pitch,
                site_origin=args.site_origin,
            )
            mode = "strict"
            options = {
                "row_penalty": 0.5 if args.row_penalty is None else args.row_penalty,
                "net_aware": not args.no_net_aware,
            }
        else:
            grid = rowlegalize.infer_row_grid(g)
            mode = "default"
            options = {}
        xy, packing = rowlegalize.legalize_rows(
            g,
            source,
            grid,
            max_row_search=args.max_row_search,
            mode=mode,
            **options,
        )
        verification = rowlegalize.verify_rows(g, xy, grid, strict=args.strict)
        site_checked = bool(verification["site_checked"])
        core_checked = bool(verification["core_checked"])
        overall_legal = bool(
            mode == "strict"
            and verification["legal"]
            and site_checked
            and core_checked
            and verification["site_misaligned"] == 0
            and verification["core_violations"] == 0
        )
        legalization = {
            "mode": mode,
            "site_checked": site_checked,
            "core_checked": core_checked,
            "site_misaligned": verification["site_misaligned"],
            "core_violations": verification["core_violations"],
            "legal": overall_legal,
        }
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, xy=xy, fixed=g.fixed)
        data = {
            "mode": mode,
            "scope": {
                "implemented": list(
                    rowlegalize.STRICT_IMPLEMENTED_CHECKS if mode == "strict"
                    else rowlegalize.DEFAULT_IMPLEMENTED_CHECKS
                ),
                "not_established": list(rowlegalize.STRICT_NOT_ESTABLISHED),
                "note": "passing strict legalization is not a foundry signoff",
            },
            "grid": grid,
            "packing": packing,
            "verification": verification,
            "legalization": legalization,
            "reference_hpwl": hpwl(g, g.positions),
            "pre_legalization_hpwl": hpwl(g, source),
            "legalized_hpwl": hpwl(g, xy),
        }
        dump_json(out.with_suffix(".json"), data)
        if not overall_legal and mode == "strict":
            raise SystemExit(f"strict legalization failed for {out}: {legalization}")
    elif args.command == "spatial-dataset":
        from .spatial_data import build_spatial_reference_dataset

        data = build_spatial_reference_dataset(
            Netlist.load(args.netlist),
            args.output,
            capacity=args.capacity,
            anchor_limit=args.anchor_limit,
            seed=args.seed,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
        )
    elif args.command == "consistent-hierarchy":
        from .consistent_hierarchy import audit_compactness, build_hierarchy, save_hierarchy

        g = Netlist.load(args.netlist)
        trace, summary = build_hierarchy(
            g,
            budget=args.budget,
            context_nodes=args.context_nodes,
            levels=args.levels,
            max_groups=args.max_groups,
            seed=args.seed,
            refine_rounds=args.refine_rounds,
            gate=args.gate,
            max_imbalance=args.max_imbalance,
        )
        summary["compactness"] = audit_compactness(g, trace, rule=summary.get("region_rule", "box"))
        data = save_hierarchy(trace, summary, Path(args.output) / "trace.json.gz")
        print(json.dumps({"trace": str(data), **summary}, indent=2, allow_nan=False))
        return
    elif args.command == "consistent-dataset":
        from .consistent_hierarchy import emit_consistent_dataset

        data = emit_consistent_dataset(
            Netlist.load(args.netlist),
            args.trace,
            args.output,
            copies=args.copies,
            noise=args.noise,
            anchor_limit=args.anchor_limit,
            seed=args.seed,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
        )
    elif args.command == "train":
        from .diffusion import train

        data = train(
            args.dataset,
            args.output,
            args.steps,
            args.batch_size,
            args.size,
            args.seed,
            args.lr,
            args.device,
            args.resume,
            attention=not args.no_attention,
            encodings=not args.no_encodings,
            mlp=not args.no_mlp,
            conditioning_v2=args.conditioning_v2,
            cache_size=args.cache_size,
            validation_every=args.validation_every,
            validation_samples=args.validation_samples,
            validation_balanced=args.validation_balanced,
            root_every=args.root_every,
            init_from=args.init_from,
            patience=args.patience,
            checkpoint_every=args.checkpoint_every,
        )
    else:
        from .experiments import run

        data = run(args.config)
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
