"""Execute original CT algorithms; backend selection and provenance are explicit."""

from __future__ import annotations

import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor/circuit_training")]


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def prepare_netlist(job):
    """Materialize optional CT fields needed by the original converter and TILOS parser."""
    from google.protobuf import text_format

    from ai_placement.io import _attr, _graph_message, orient_offset, read_ct

    graph = read_ct(job["netlist"], job["placement"])
    by_name = {n.name: n for n in graph.nodes}
    message = _graph_message()
    text_format.Parse(Path(job["netlist"]).read_text(), message, allow_unknown_field=True)
    for record in message.node:
        if record.name in by_name:
            n = by_name[record.name]
            record.attr["type"].placeholder = {
                "macro": "MACRO",
                "soft_macro": "macro",
                "stdcell": "STDCELL",
                "port": "PORT",
            }[n.kind]
            record.attr["x"].f = n.x
            record.attr["y"].f = n.y
            if n.kind in ("macro", "soft_macro"):
                record.attr["orientation"].placeholder = n.orientation
            elif n.kind == "port" and not _attr(record, "side"):
                distances = [n.y, graph.width - n.x, graph.height - n.y, n.x]
                record.attr["side"].placeholder = ["BOTTOM", "RIGHT", "TOP", "LEFT"][
                    min(range(4), key=lambda k: distances[k])
                ]
        elif str(_attr(record, "type", "")).lower() == "macro_pin":
            owner = by_name[_attr(record, "macro_name")]
            dx, dy = orient_offset(
                float(_attr(record, "x_offset", 0)),
                float(_attr(record, "y_offset", 0)),
                owner.orientation,
            )
            record.attr["x"].f = owner.x + dx
            record.attr["y"].f = owner.y + dy
    if job.get("backend") == "tilos":
        stdcells = {n.name: n for n in graph.nodes if n.kind == "stdcell"}
        existing = {r.name for r in message.node}
        for record in list(message.node):
            for k, target in enumerate(record.input):
                if target in stdcells:
                    record.input[k] = target + "/__ct_input"
            if record.name not in stdcells:
                continue
            node = stdcells[record.name]
            record.attr["type"].placeholder = "macro"
            record.attr["orientation"].placeholder = "N"
            for suffix in ["__ct_input", "__ct_output"]:
                name = node.name + "/" + suffix
                if name in existing:
                    raise ValueError(f"Adapter pin name collision: {name}")
                pin = message.node.add()
                pin.name = name
                pin.attr["type"].placeholder = "macro_pin"
                pin.attr["macro_name"].placeholder = node.name
                pin.attr["x"].f = node.x
                pin.attr["y"].f = node.y
                pin.attr["x_offset"].f = 0
                pin.attr["y_offset"].f = 0
                if suffix == "__ct_output":
                    pin.input.extend(record.input)
                    if "weight" in record.attr and record.attr["weight"].HasField("f"):
                        pin.attr["weight"].f = record.attr["weight"].f
            del record.input[:]
        job["singleton_standard_cells"] = sorted(stdcells)
    prepared = Path(job["output"]) / "input.pb.txt"
    prepared.write_text(text_format.MessageToString(message))
    # Some public fixtures contain only PLC headers; materialize their embedded coordinates.
    from ai_placement.io import write_plc

    normalized = Path(job["output"]) / "input.plc"
    write_plc(graph, graph.positions, normalized)
    job["original_placement"] = job["placement"]
    job["placement"] = str(normalized)
    return str(prepared)


def _load_plc(job):
    from absl import flags
    from circuit_training.environment import placement_util, plc_client

    flags.FLAGS(["ct-worker"])
    backend = job.get("backend", "google")
    if backend == "tilos":
        # A public reimplementation of the PLC API. These are NOT Google binary scores.
        folder = ROOT / "vendor/macroplacement/CodeElements/Plc_client"
        if not (folder / "plc_client_os.py").exists():
            raise FileNotFoundError("Fetch the pinned MacroPlacement checkout first")
        sys.path.insert(0, str(folder))
        module = importlib.import_module("plc_client_os")
        singletons = set(job.get("singleton_standard_cells", []))

        class TilosCompatibility(module.PlacementCost):
            def num_nodes(self):
                return len(self.modules_w_pins)

            def get_node_weight(self, index):
                mod = self.modules_w_pins[index]
                return mod.get_weight() if hasattr(mod, "get_weight") else 1.0

            def get_fan_outs_of_node(self, index):
                mod = self.modules_w_pins[index]
                name = mod.get_name()
                if mod.get_type() == "MACRO":
                    return [
                        self.mod_name_to_indices[p]
                        for p in self.nets
                        if p.rsplit("/", 1)[0] == name
                    ]
                return [self.mod_name_to_indices[n] for n in self.nets.get(name, [])]

            def set_congestion_grid(self, cols, rows):
                if (cols, rows) != self.get_grid_num_columns_rows():
                    raise ValueError("TILOS requires placement and congestion grids to coincide")

            def get_congestion_grid_num_columns_rows(self):
                return self.get_grid_num_columns_rows()

            def update_node_coords(self, index, x, y):
                super().update_node_coords(index, x, y)
                self.FLAG_UPDATE_WIRELENGTH = True
                self.FLAG_UPDATE_DENSITY = True
                self.FLAG_UPDATE_CONGESTION = True

            def make_soft_macros_square(self):
                import math

                for index in self.soft_macro_indices:
                    if self.get_node_name(index) not in singletons:
                        mod = self.modules_w_pins[index]
                        side = math.sqrt(mod.get_width() * mod.get_height())
                        mod.set_width(side)
                        mod.set_height(side)

            def is_node_fixed(self, index):
                if self.modules_w_pins[index].get_type() == "MACRO_PIN":
                    return False
                return super().is_node_fixed(index)

            def get_node_location(self, index):
                if self.modules_w_pins[index].get_type() == "MACRO_PIN":
                    return self._PlacementCost__get_pin_position(index)
                return super().get_node_location(index)

        plc_client.PlacementCost = TilosCompatibility
    else:
        binary = job.get("binary")
        if not binary:
            raise ValueError("Google PLC requires --binary; no fallback to another backend")
        import platform

        from ai_placement.ct_bridge import binary_architecture

        if binary_architecture(binary) != platform.machine():
            raise ValueError("Google PLC executable architecture does not match this runtime")
        plc_client.FLAGS.plc_wrapper_main = binary
    text = Path(job["placement"]).read_text()

    def numbers(pattern, default):
        match = re.search(pattern, text)
        return [float(v) for v in match.groups()] if match else default

    routes = numbers(
        r"# Routes per micron, hor\s*:\s*([\d.eE+-]+)\s+ver\s*:\s*([\d.eE+-]+)", [70.33, 74.51]
    )
    allocations = numbers(
        r"# Routes used by macros, hor\s*:\s*([\d.eE+-]+)\s+ver\s*:\s*([\d.eE+-]+)", [51.79, 51.79]
    )
    smoothing = numbers(r"# Smoothing factor\s*:\s*([\d.eE+-]+)", [2])[0]
    overlap = numbers(r"# Overlap threshold\s*:\s*([\d.eE+-]+)", [0.004])[0]
    plc = placement_util.create_placement_cost(
        netlist_file=job["netlist"],
        init_placement=job["placement"],
        horizontal_routes_per_micron=routes[0],
        vertical_routes_per_micron=routes[1],
        macro_horizontal_routing_allocation=allocations[0],
        macro_vertical_routing_allocation=allocations[1],
        congestion_smooth_range=int(smoothing),
        overlap_threshold=overlap,
        legacy_congestion_grid=True,
    )
    return plc


def _scores(plc, backend):
    return {
        "backend": backend,
        "wirelength": float(plc.get_wirelength()),
        "wirelength_cost": float(plc.get_cost()),
        "density_cost": float(plc.get_density_cost()),
        "congestion_cost": float(plc.get_congestion_cost()),
    }


def _canonical(plc, job, output):
    import numpy as np

    from ai_placement.io import read_ct

    graph = read_ct(job.get("original_netlist", job["netlist"]), job["placement"])
    # CT makes soft macros square. Evaluate the actual PLC geometry, not stale input dimensions.
    for node, index in zip(graph.nodes, graph.metadata["ct_node_indices"], strict=True):
        position = tuple(map(float, plc.get_node_location(index)))
        if node.fixed and not np.allclose(position, (node.x, node.y), rtol=0, atol=1e-7):
            raise AssertionError(f"PLC backend moved fixed node {node.name}")
        node.x, node.y = position
        if node.kind != "port":
            node.width, node.height = map(float, plc.get_node_width_height(index))
    graph.name += "-ct"
    graph.metadata["plc_backend"] = job.get("backend")
    graph.save(Path(output) / "netlist.json")
    np.save(Path(output) / "placement.npy", graph.positions)
    # Pin offsets retain the original fixed macro orientations; this worker never flips macros.
    return graph


def group(job):
    import numpy as np
    from circuit_training.grouping import grouping
    from circuit_training.grouping import meta_netlist_convertor as convert
    from circuit_training.grouping import meta_netlist_data_structure as mnds
    from circuit_training.grouping import meta_netlist_util as util
    from google.protobuf import text_format

    from ai_placement.clustering import partition
    from ai_placement.io import _graph_message, read_ct, write_plc

    out = Path(job["output"])
    original = read_ct(job["netlist"], job["placement"])
    meta = convert.read_netlist(job["netlist"])
    util.set_canvas_width_height(meta, original.width, original.height)
    text = Path(job["placement"]).read_text()
    grid = re.search(r"# Columns\s*:\s*(\d+)\s+Rows\s*:\s*(\d+)", text)
    cols, rows = (int(grid[1]), int(grid[2])) if grid else (10, 10)
    util.set_canvas_columns_rows(meta, cols, rows)
    locations = {n.name: n for n in original.nodes}
    for node in meta.node:
        if node.name in locations:
            n = locations[node.name]
            node.coord = mnds.Coord(n.x, n.y)
    grp = grouping.Grouping(meta, cell_area_utilization=job["utilization"])
    grp.setup_fixed_groups(job["fixed_logic_levels"])
    fixed_cells = {
        i: grp.get_node_group(i)
        for i, n in enumerate(meta.node)
        if n.type == mnds.Type.STDCELL and grp.get_node_group(i) >= 0
    }
    # Fixed physical standard cells must remain individual obstacles.
    fixed_names = {n.name for n in original.nodes if n.fixed}
    for i, n in enumerate(meta.node):
        if n.type == mnds.Type.STDCELL and n.name in fixed_names:
            grp.ungroup_node(i)
            fixed_cells.pop(i, None)
    fixed_group_ids = sorted(set(fixed_cells.values()))
    eligible = [
        i
        for i, n in enumerate(meta.node)
        if n.type == mnds.Type.STDCELL and n.name not in fixed_names
    ]
    leftovers = [i for i in eligible if i not in fixed_cells]
    target = min(job["soft_clusters"], len(eligible))
    minimum = len(fixed_group_ids) + (1 if leftovers else 0)
    if target < minimum:
        raise ValueError(
            f"CT fixed groups require at least {minimum} soft clusters; requested {target}"
        )
    grp.write_metis_file(str(out / "metis_input"))
    grp.write_metis_fix_file(str(out / "metis_input.fix"))
    if leftovers:
        index_by_name = {n.name: i for i, n in enumerate(original.nodes)}
        canonical_ids = [index_by_name[meta.node[i].name] for i in leftovers]
        parts = partition(
            original,
            canonical_ids,
            min(target - len(fixed_group_ids), len(leftovers)),
            job["partition"],
            hmetis=job.get("hmetis"),
        )
        meta_by_name = {n.name: i for i, n in enumerate(meta.node)}
        next_id = max(grp.group_ids(), default=-1) + 1
        for k, members in enumerate(parts):
            for i in members:
                grp.set_node_group(meta_by_name[original.nodes[i].name], next_id + k)
    if job.get("breakup"):
        from circuit_training.grouping import grouper

        class Canvas:
            def get_canvas_width_height(self):
                return original.width, original.height

        threshold = grouper.get_break_up_threshold(Canvas())
        grouper.break_up_and_merge(
            grp, threshold, max(1, len(eligible) // max(target, 1) // 4), threshold / 2
        )
    pb = out / "netlist.pb.txt"
    grp.write_grouped_netlist(str(pb))
    if job.get("square_soft_macros"):
        message = _graph_message()
        text_format.Parse(pb.read_text(), message)
        for n in message.node:
            if n.name.startswith("Grp_") and n.attr["type"].placeholder.lower() == "macro":
                side = float(np.sqrt(n.attr["width"].f * n.attr["height"].f))
                n.attr["width"].f = side
                n.attr["height"].f = side
        pb.write_text(text_format.MessageToString(message))
    grouped = read_ct(pb, width=original.width, height=original.height)
    grouped.metadata["plc_path"] = original.metadata["plc_path"]
    # Carry fixed status by name. CT's standard-cell groups are movable soft macros.
    for n in grouped.nodes:
        if n.name in locations:
            n.fixed = locations[n.name].fixed
    write_plc(grouped, grouped.positions, out / "initial.plc")
    grouped.metadata["plc_path"] = str(out / "initial.plc")
    members = {}
    for i in eligible:
        members.setdefault(f"Grp_{grp.get_node_group(i)}", []).append(meta.node[i].name)
    if sorted(n for v in members.values() for n in v) != sorted(
        meta.node[i].name for i in eligible
    ):
        raise AssertionError("CT grouping lost original standard cells")
    actual = sum(n.kind == "soft_macro" for n in grouped.nodes)
    result = {
        "backend": "circuit_training.Grouping",
        "partition_backend": job["partition"],
        "upstream_sha": revision(ROOT / "vendor/circuit_training"),
        "original_nodes": len(original.nodes),
        "grouped_nodes": len(grouped.nodes),
        "original_stdcells": len(eligible),
        "soft_macros": actual,
        "fixed_standard_cell_groups": len(fixed_group_ids),
        "cell_area_utilization": job["utilization"],
        "original_standard_cell_area": sum(
            n.width * n.height for n in original.nodes if n.kind == "stdcell" and not n.fixed
        ),
        "grouped_soft_macro_area": sum(
            n.width * n.height for n in grouped.nodes if n.kind == "soft_macro"
        ),
        "model_budget_enforced_by": "HierarchicalPlacer (grouped graph can exceed budget)",
        "reused": [
            "read_netlist",
            "Grouping.setup_fixed_groups",
            "Grouping.write_metis_file",
            "Grouping.write_metis_fix_file",
            "Grouping.write_grouped_netlist",
        ],
        "netlist": str(pb),
        "placement": str(out / "initial.plc"),
        "canonical": str(out / "netlist.json"),
    }
    grouped.metadata["ct_grouping"] = result
    grouped.save(out / "netlist.json")
    save(out / "groups.json", members)
    return result


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    out = Path(job["output"])
    original_netlist = job["netlist"]
    job["original_netlist"] = original_netlist
    job["netlist"] = prepare_netlist(job)
    plc = None
    try:
        if job["action"] == "group":
            result = group(job)
        else:
            plc = _load_plc(job)
            backend = job["backend"]
            before = _scores(plc, backend)
            if job["action"] == "evaluate":
                result = {"scores": before}
            elif job["action"] == "dreamplace":
                result = place_dreamplace(plc, job, before)
            else:
                raise ValueError(f"Unknown CT action: {job['action']}")
            graph = _canonical(plc, job, out)
            from ai_placement.metrics import evaluate

            result.update(
                geometry=evaluate(graph, graph.positions),
                canonical=str(out / "netlist.json"),
                upstream_sha=revision(ROOT / "vendor/circuit_training"),
                backend=backend,
            )
            if backend == "tilos":
                result["plc_implementation_sha"] = revision(ROOT / "vendor/macroplacement")
                result["backend_adaptations"] = [
                    "shared placement/congestion grid",
                    "stdcells represented as dimension-preserving singleton soft macros",
                    "pin locations and fanout exposed through original PLC API",
                ]
        result["source_netlist"] = original_netlist
        result["prepared_netlist"] = job["netlist"]
        save(out / "result.json", result)
        print(json.dumps(result), flush=True)
    finally:
        if plc is not None and hasattr(plc, "process"):
            plc.__del__()
            # The upstream binary client has a non-idempotent destructor.
            import os

            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0 if (out / "result.json").exists() else 1)


def place_dreamplace(plc, job, before):
    import numpy as np

    root = Path(job["dreamplace_root"])
    sys.path[:0] = [str(root), str(root / "dreamplace")]
    from circuit_training.dreamplace import dreamplace_core, dreamplace_util
    from circuit_training.environment import placement_util

    hard = [i for i in plc.get_macro_indices() if not plc.is_node_soft_macro(i)]
    if job.get("macro_placement"):
        # Map by macro name, never reuse indices from a clustered graph on the raw graph.
        from ai_placement.netlist import Netlist

        proposed = Netlist.load(job["macro_placement"])
        by_name = {n.name: n for n in proposed.nodes}
        for i in hard:
            name = plc.get_node_name(i)
            if name not in by_name:
                raise ValueError(f"Macro missing from coarse placement: {name}")
            n = by_name[name]
            if plc.is_node_fixed(i) and tuple(plc.get_node_location(i)) != (n.x, n.y):
                raise ValueError(f"Proposed layout moves fixed macro {name}")
            plc.update_node_coords(i, n.x, n.y)
        # Existing soft macros can also use the generated coarse placement as their
        # initialization. Raw standard cells retain their own names and are not guessed.
        for i in plc.get_macro_indices():
            if plc.is_node_soft_macro(i) and not plc.is_node_fixed(i):
                name = plc.get_node_name(i)
                if name in by_name:
                    n = by_name[name]
                    plc.update_node_coords(i, n.x, n.y)
    baseline_graph = _canonical(plc, job, job["output"])
    from ai_placement.metrics import evaluate
    from ai_placement.netlist import Netlist

    hard_nodes = [n for n in baseline_graph.nodes if n.kind == "macro"]
    if hard_nodes:
        hard_geometry = evaluate(
            Netlist(
                "hard-only",
                baseline_graph.width,
                baseline_graph.height,
                hard_nodes,
                [],
                baseline_graph.blockages,
            ),
            np.asarray([[n.x, n.y] for n in hard_nodes]),
        )
        if not hard_geometry["legal"]:
            raise ValueError(
                "Hard macro initialization is infeasible; provide a legal --macro-placement first: "
                + json.dumps(hard_geometry)
            )
    baseline_positions = baseline_graph.positions.copy()
    baseline_geometry = evaluate(baseline_graph, baseline_positions)
    hard_locations = {i: plc.get_node_location(i) for i in hard}
    reference_before = before
    before = _scores(plc, job["backend"])
    width, height = plc.get_canvas_width_height()
    params = dreamplace_util.get_dreamplace_params(
        iteration=job["iterations"],
        target_density=job["target_density"],
        canvas_width=width,
        canvas_height=height,
        num_bins_x=job["bins"],
        num_bins_y=job["bins"],
        num_threads=4,
        gpu=False,
        deterministic_flag=True,
        legalize_flag=False,
        result_dir=job["output"],
    )
    dreamplace_core.optimize_using_dreamplace(plc, params, hard_macro_movable=False)

    roundoff = 0.0
    for i, p in hard_locations.items():
        actual = np.asarray(plc.get_node_location(i))
        tolerance = 8 * np.finfo(np.float32).eps * max(1, *map(abs, p))
        error = float(np.abs(actual - p).max())
        if error > tolerance:
            raise AssertionError("DREAMPlace changed a hard macro beyond float32 roundoff")
        roundoff = max(roundoff, error)
        plc.update_node_coords(i, *p)
    global_scores = _scores(plc, job["backend"])
    graph = _canonical(plc, job, job["output"])
    from ai_placement.legalize import legalize
    from ai_placement.metrics import evaluate

    global_geometry = evaluate(graph, graph.positions)
    np.save(Path(job["output"]) / "global-placement.npy", graph.positions)
    # CT's DREAMPlace integration performs global placement. Finish with an explicit
    # rectangle legalization while locking every hard macro at the generated location.
    for n in graph.nodes:
        if n.kind == "macro":
            n.fixed = True
    final, packing = legalize(graph, graph.positions)
    for n, position in zip(graph.nodes, final, strict=True):
        if not n.fixed:
            plc.update_node_coords(plc.get_node_index(n.name), *map(float, position))
    final_graph = _canonical(plc, job, job["output"])
    fallback = False
    if not evaluate(final_graph, final_graph.positions)["legal"] and baseline_geometry["legal"]:
        # Retain a known feasible generated layout rather than accept failed postprocessing.
        for n, position in zip(baseline_graph.nodes, baseline_positions, strict=True):
            if not n.fixed:
                plc.update_node_coords(plc.get_node_index(n.name), *map(float, position))
        fallback = True
    placement_util.save_placement(plc, str(Path(job["output"]) / "placement.plc"))
    return {
        "reference_before": reference_before,
        "before": before,
        "global_scores": global_scores,
        "global_geometry": global_geometry,
        "scores": _scores(plc, job["backend"]),
        "final_legalization": packing,
        "baseline_geometry": baseline_geometry,
        "fallback_to_feasible_initialization": fallback,
        "hard_macro_locations_preserved": True,
        "restored_float32_roundoff_max": roundoff,
        "hard_macros": len(hard),
        "movable_stdcells": len(job.get("singleton_standard_cells", []))
        if job["backend"] == "tilos"
        else sum(plc.get_node_type(i) == "STDCELL" for i in range(plc.num_nodes())),
        "implementation": "circuit_training.dreamplace.dreamplace_core.optimize_using_dreamplace",
        "note": "Original CT/DREAMPlace global placement followed by local MaxRects legalization; no site/row detailed-placement guarantee",
    }


if __name__ == "__main__":
    main()
