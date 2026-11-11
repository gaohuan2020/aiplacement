"""Canonical physical netlist. Coordinates and dimensions use the same physical units."""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Node:
    name: str
    width: float
    height: float
    x: float = 0.0
    y: float = 0.0
    kind: str = "macro"
    fixed: bool = False
    orientation: str = "N"


@dataclass(frozen=True)
class Pin:
    node: int
    dx: float = 0.0
    dy: float = 0.0


@dataclass
class Net:
    pins: list[Pin]
    weight: float = 1.0
    name: str = ""


@dataclass
class Netlist:
    name: str
    width: float
    height: float
    nodes: list[Node]
    nets: list[Net]
    blockages: list[list[float]] = field(default_factory=list)  # x0,y0,x1,y1
    metadata: dict = field(default_factory=dict)

    def validate(self) -> Netlist:
        if not np.isfinite([self.width, self.height]).all() or min(self.width, self.height) <= 0:
            raise ValueError("Canvas dimensions must be finite and positive")
        if not self.nodes or len({n.name for n in self.nodes}) != len(self.nodes):
            raise ValueError("Node names must be unique and the graph must be nonempty")
        for n in self.nodes:
            if not np.isfinite([n.width, n.height, n.x, n.y]).all():
                raise ValueError(f"Nonfinite node: {n.name}")
            if min(n.width, n.height) < 0 or (n.kind != "port" and min(n.width, n.height) <= 0):
                raise ValueError(f"Invalid dimensions: {n.name}")
            if n.kind == "port" and not n.fixed:
                raise ValueError("Ports must be fixed")
        for net in self.nets:
            if len(net.pins) < 2 or not np.isfinite(net.weight) or net.weight <= 0:
                raise ValueError("Nets require >=2 pins and a finite positive weight")
            for p in net.pins:
                if not 0 <= p.node < len(self.nodes) or not np.isfinite([p.dx, p.dy]).all():
                    raise ValueError("Invalid pin endpoint")
        for b in self.blockages:
            if len(b) != 4 or not np.isfinite(b).all() or b[2] <= b[0] or b[3] <= b[1]:
                raise ValueError("Invalid blockage")
        return self

    @property
    def positions(self) -> np.ndarray:
        return np.asarray([[n.x, n.y] for n in self.nodes], dtype=np.float64)

    @property
    def sizes(self) -> np.ndarray:
        return np.asarray([[n.width, n.height] for n in self.nodes], dtype=np.float64)

    @property
    def fixed(self) -> np.ndarray:
        return np.asarray([n.fixed for n in self.nodes], dtype=bool)

    def save(self, path: str | Path) -> None:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(asdict(self), indent=2, allow_nan=False) + "\n"
        if path.suffix == ".gz":
            with gzip.open(path, "wt", encoding="utf-8", compresslevel=1) as stream:
                stream.write(text)
        else:
            path.write_text(text)

    @classmethod
    def load(cls, path: str | Path) -> Netlist:
        path = Path(path)
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                d = json.load(stream)
        else:
            d = json.loads(path.read_text())
        d["nodes"] = [Node(**n) for n in d["nodes"]]
        d["nets"] = [
            Net(
                pins=[Pin(**p) for p in n["pins"]],
                weight=n.get("weight", 1),
                name=n.get("name", ""),
            )
            for n in d["nets"]
        ]
        return cls(**d).validate()

    def fingerprint(self) -> str:
        """Structural identity, independent of reference placement and sample augmentation."""
        d = asdict(self)
        d.pop("metadata")
        d.pop("name")
        for n in d["nodes"]:
            if not n["fixed"]:
                n.pop("x")
                n.pop("y")
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def placement_array(graph: Netlist, xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float64)
    if xy.shape != (len(graph.nodes), 2) or not np.isfinite(xy).all():
        raise ValueError("Placement must have finite shape (number_of_nodes, 2)")
    return xy
