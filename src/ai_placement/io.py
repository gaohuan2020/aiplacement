"""Circuit Training text protobuf / PLC and Bookshelf adapters without TensorFlow."""

from __future__ import annotations

import re
from pathlib import Path

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory, text_format

from .netlist import Net, Netlist, Node, Pin


def _graph_message():
    # Only fields used by the public CT exchange format. Unknown TF fields are ignored.
    fd = descriptor_pb2.FileDescriptorProto(name="ct_exchange.proto", package="ct")
    attr = fd.message_type.add(name="AttrValue")
    for name, number, kind in [
        ("s", 2, 12),
        ("i", 3, 3),
        ("f", 4, 2),
        ("b", 5, 8),
        ("placeholder", 9, 9),
    ]:
        attr.field.add(name=name, number=number, type=kind, label=1)
    node = fd.message_type.add(name="NodeDef")
    node.field.add(name="name", number=1, type=9, label=1)
    node.field.add(name="input", number=3, type=9, label=3)
    entry = node.nested_type.add(name="AttrEntry")
    entry.options.map_entry = True
    entry.field.add(name="key", number=1, type=9, label=1)
    entry.field.add(name="value", number=2, type=11, type_name=".ct.AttrValue", label=1)
    node.field.add(name="attr", number=5, type=11, type_name=".ct.NodeDef.AttrEntry", label=3)
    graph = fd.message_type.add(name="GraphDef")
    graph.field.add(name="node", number=1, type=11, type_name=".ct.NodeDef", label=3)
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fd)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("ct.GraphDef"))()


def _attr(n, key, default=None):
    if key not in n.attr:
        return default
    v = n.attr[key]
    for field in ("placeholder", "s", "f", "i", "b"):
        if v.HasField(field):
            value = getattr(v, field)
            return value.decode() if isinstance(value, bytes) else value
    return default


def orient_offset(dx, dy, orientation):
    return {
        "N": (dx, dy),
        "S": (-dx, -dy),
        "FN": (-dx, dy),
        "FS": (dx, -dy),
        "E": (dy, -dx),
        "W": (-dy, dx),
        "FE": (-dy, -dx),
        "FW": (dy, dx),
    }[orientation]


def read_ct(
    path: str | Path,
    plc: str | Path | None = None,
    width: float | None = None,
    height: float | None = None,
) -> Netlist:
    path = Path(path)
    message = _graph_message()
    text_format.Parse(path.read_text(), message, allow_unknown_field=True)
    placement = {}
    blockages = []
    if plc:
        contents = Path(plc).read_text()
        match = re.search(r"# Width\s*:\s*([\d.eE+-]+)\s+Height\s*:\s*([\d.eE+-]+)", contents)
        if match:
            width = width or float(match[1])
            height = height or float(match[2])
        for line in contents.splitlines():
            f = line.split()
            if line.startswith("# Blockage :"):
                values = [float(v) for v in line.split(":", 1)[1].split()]
                if len(values) not in (4, 5):
                    raise ValueError("Invalid PLC blockage comment")
                if len(values) == 4 or values[4] >= 1:
                    blockages.append(values[:4])
            if f and not f[0].startswith("#") and len(f) >= 5:
                placement[int(f[0])] = (float(f[1]), float(f[2]), f[3], bool(int(f[4])))
    if not width or not height:
        raise ValueError("CT canvas requires a PLC file with Width/Height, or explicit dimensions")
    nodes, ids, source_ids = [], {}, {}
    # CT excludes __metadata__ from PLC indices; pin nodes still consume an index.
    physical_records = [item for item in message.node if item.name != "__metadata__"]
    for source_id, item in enumerate(physical_records):
        kind_raw = str(_attr(item, "type", "")).lower()
        if kind_raw not in ("macro", "stdcell", "port"):
            continue
        kind = (
            "soft_macro"
            if kind_raw == "macro" and str(_attr(item, "type")) == "macro"
            else kind_raw
        )
        # CT lowercase macro = soft; uppercase MACRO = hard, as used by plc_client.
        if item.name.startswith("Grp"):
            kind = "soft_macro"
        x, y = float(_attr(item, "x", 0)), float(_attr(item, "y", 0))
        orientation = str(_attr(item, "orientation", "N"))
        fixed = kind == "port"
        if source_id in placement:
            x, y, o, is_fixed = placement[source_id]
            orientation = o if o != "-" else orientation
            fixed = fixed or is_fixed
        w, h = float(_attr(item, "width", 0)), float(_attr(item, "height", 0))
        if orientation in ("E", "W", "FE", "FW"):
            w, h = h, w
        ids[item.name] = len(nodes)
        source_ids[item.name] = source_id
        nodes.append(Node(item.name, w, h, x, y, kind, fixed, orientation))
    endpoints = {}
    for item in message.node:
        if item.name in ids:
            endpoints[item.name] = Pin(ids[item.name])
        elif str(_attr(item, "type", "")).lower() == "macro_pin":
            owner = str(_attr(item, "macro_name", ""))
            if owner not in ids:
                raise ValueError(f"Pin {item.name} references unknown macro {owner}")
            i = ids[owner]
            dx, dy = orient_offset(
                float(_attr(item, "x_offset", 0)),
                float(_attr(item, "y_offset", 0)),
                nodes[i].orientation,
            )
            endpoints[item.name] = Pin(i, dx, dy)
    nets = []
    for item in message.node:
        if not item.input:
            continue
        if item.name not in endpoints:
            raise ValueError(f"Unknown driving pin: {item.name}")
        pins = [endpoints[item.name]]
        for target in item.input:
            if target not in endpoints:
                raise ValueError(f"Unknown destination pin: {target}")
            pins.append(endpoints[target])
        nets.append(Net(pins, float(_attr(item, "weight", 1)), item.name))
    return Netlist(
        path.parent.name,
        width,
        height,
        nodes,
        nets,
        blockages=blockages,
        metadata={
            "source": "circuit_training",
            "netlist_path": str(path.resolve()),
            "plc_path": str(Path(plc).resolve()) if plc else None,
            "ct_node_indices": [source_ids[n.name] for n in nodes],
        },
    ).validate()


def write_plc(graph: Netlist, xy, path: str | Path):
    from .netlist import placement_array

    xy = placement_array(graph, xy)
    ids = graph.metadata.get("ct_node_indices")
    if ids is None:
        raise ValueError("PLC export requires original CT node indices")
    lines = [
        "# Placement file for Circuit Training",
        "# Generated by ai-placement",
        f"# Width : {graph.width}  Height : {graph.height}",
        "# node_index x y orientation fixed",
    ]
    reference = graph.metadata.get("plc_path")
    if reference and Path(reference).is_file():
        keys = (
            "# Columns :",
            "# Routes per micron,",
            "# Routes used by macros,",
            "# Smoothing factor :",
            "# Overlap threshold :",
        )
        lines += [
            line for line in Path(reference).read_text().splitlines() if line.startswith(keys)
        ]
    lines += ["# Blockage : " + " ".join(map(str, b)) + " 1.0" for b in graph.blockages]
    lines += [
        f"{i} {p[0]:.10g} {p[1]:.10g} {n.orientation if n.kind == 'macro' else '-'} {int(n.fixed)}"
        for i, n, p in zip(ids, graph.nodes, xy, strict=True)
    ]
    Path(path).write_text("\n".join(lines) + "\n")


def read_bookshelf(aux: str | Path) -> Netlist:
    aux = Path(aux)
    files = aux.read_text().split(":", 1)[1].split()

    def file(suffix):
        return aux.parent / next(f for f in files if f.endswith(suffix))

    def lines(path):
        return [
            s
            for line in path.read_text().splitlines()
            if (s := line.split("#", 1)[0].strip()) and not s.startswith("UCLA")
        ]

    nodes, ids = [], {}
    for s in lines(file(".nodes")):
        f = s.split()
        if len(f) < 3 or f[0].startswith("Num"):
            continue
        ids[f[0]] = len(nodes)
        terminal = len(f) > 3 and "terminal" in f[3]
        w, h = float(f[1]), float(f[2])
        nodes.append(
            Node(
                f[0],
                w,
                h,
                kind="port" if w * h == 0 else ("macro" if terminal else "stdcell"),
                fixed=terminal,
            )
        )
    for s in lines(file(".pl")):
        f = s.replace(":", " ").split()
        if f[0] not in ids:
            continue
        n = nodes[ids[f[0]]]
        n.orientation = f[3] if len(f) > 3 else "N"
        if n.orientation in ("E", "W", "FE", "FW"):
            n.width, n.height = n.height, n.width
        n.x, n.y = float(f[1]) + n.width / 2, float(f[2]) + n.height / 2
        n.fixed = n.fixed or any("FIXED" in x for x in f)
    nets, pins, expected, name = [], [], 0, ""
    for s in lines(file(".nets")):
        f = s.replace(":", " ").split()
        if f[0] == "NetDegree":
            if pins:
                if len(pins) != expected:
                    raise ValueError("Bookshelf net degree mismatch")
                if expected >= 2:
                    nets.append(Net(pins, name=name))
            expected = int(f[1])
            name = f[2] if len(f) > 2 else f"n{len(nets)}"
            pins = []
        elif f[0] in ids:
            dx, dy = (float(f[2]), float(f[3])) if len(f) >= 4 else (0, 0)
            i = ids[f[0]]
            dx, dy = orient_offset(dx, dy, nodes[i].orientation)
            pins.append(Pin(i, dx, dy))
    if pins:
        if len(pins) != expected:
            raise ValueError("Bookshelf net degree mismatch")
        if expected >= 2:
            nets.append(Net(pins, name=name))
    # Rows define the legal core; a nonzero origin is translated to (0,0).
    rows = []
    current = {}
    for s in lines(file(".scl")):
        f = s.replace(":", " ").split()
        if f[0] == "CoreRow":
            current = {}
        elif f[0] == "SubrowOrigin":
            rows.append(
                (
                    float(f[1]),
                    current["Coordinate"],
                    float(f[1]) + int(f[3]) * current["Sitewidth"],
                    current["Coordinate"] + current["Height"],
                )
            )
        elif f[0] in ("Coordinate", "Height", "Sitewidth"):
            current[f[0]] = float(f[1])
    if not rows:
        raise ValueError("Bookshelf SCL file has no rows")
    x0, y0 = min(r[0] for r in rows), min(r[1] for r in rows)
    w, h = max(r[2] for r in rows) - x0, max(r[3] for r in rows) - y0
    for n in nodes:
        n.x -= x0
        n.y -= y0
    return Netlist(
        aux.stem,
        w,
        h,
        nodes,
        nets,
        metadata={"source": "bookshelf", "origin": [x0, y0], "aux_path": str(aux.resolve())},
    ).validate()
