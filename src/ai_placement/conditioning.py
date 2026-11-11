"""NumPy-only conditioning preparation shared by workers and the GPU trainer."""

import numpy as np


def condition_arrays(graph, conditioning_v2=False):
    edges, attrs = [], []
    scale = np.array([graph.width, graph.height])
    for net in graph.nets:
        src = net.pins[0]
        weight = float(np.log1p(net.weight))
        for dst in net.pins[1:]:
            if src.node == dst.node:
                continue
            a = [src.dx, src.dy, dst.dx, dst.dy]
            edges.extend([(src.node, dst.node), (dst.node, src.node)])
            reverse = a[2:] + a[:2]
            if conditioning_v2:
                a = a + [weight]
                reverse = reverse + [weight]
            attrs.extend([a, reverse])
    if not edges:
        edges = [(0, 0)]
        attrs = [np.zeros(5 if conditioning_v2 else 4)]
    features = graph.sizes * 2 / scale
    if conditioning_v2:
        features = np.c_[
            features,
            [n.kind == "macro" for n in graph.nodes],
            [n.kind in ("stdcell", "soft_macro") for n in graph.nodes],
            np.full(len(graph.nodes), np.log(graph.width / graph.height)),
            np.full(len(graph.nodes), np.prod(graph.sizes, axis=1).sum() / scale.prod()),
        ]
    attributes = np.asarray(attrs, dtype=np.float64)
    attributes[:, :4] *= 2
    attributes[:, :4] /= np.tile(scale, 2)
    return {
        "x": features.astype(np.float32),
        "edge_index": np.asarray(edges, dtype=np.int64).T.copy(),
        "edge_attr": attributes.astype(np.float32),
        "fixed": graph.fixed,
        "reference": (graph.positions * 2 / scale - 1).astype(np.float32),
    }
