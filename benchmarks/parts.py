"""Fifteen mechanical parts with ground-truth feature manifests.

Each modelling operation records the feature it creates from its own arguments. The manifest
never reads the recogniser output.

Conventions shared by the manifests and the recogniser:

* One fillet or chamfer per blended edge. Rounded vertical pocket corners count as fillets.
* Hole depth is the full axial extent of the cylindrical and conical walls, without the drill
  point. The axis is defined up to sign.
* Shaft sections narrower than the stock diameter are bosses.
* A step has two interchangeable legs. ``depth`` is the shorter and ``width`` the longer one.
* An internal cone at the mouth of a bore is a countersink, not a chamfer.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import Any

import build123d as bd
import numpy as np

from brepgraph import FeatureType

Vec = tuple[float, float, float]
_UP: Vec = (0, 0, 1)


@dataclass(frozen=True)
class TrueFeature:
    kind: FeatureType
    center: np.ndarray
    axis: np.ndarray | None
    parameters: dict[str, float]

    def transformed(self, rotation: np.ndarray, translation: np.ndarray) -> TrueFeature:
        axis = None if self.axis is None else rotation @ self.axis
        return replace(self, center=rotation @ self.center + translation, axis=axis)


@dataclass
class Part:
    name: str
    solid: Any
    truth: list[TrueFeature] = field(default_factory=list)

    def _record(self, kind: FeatureType, center: Iterable[float], axis: Any, **parameters: float) -> None:
        a = None if axis is None else np.asarray(axis, dtype=float) / np.linalg.norm(axis)
        self.truth.append(TrueFeature(kind, np.asarray(tuple(center), dtype=float), a, parameters))

    # ---- subtractive -------------------------------------------------------------------------

    def hole(self, mouth: Vec, d: float, depth: float, *, out: Vec = _UP, through: bool = True,
             tip_deg: float | None = None) -> None:
        """Drill from ``mouth`` against ``out``. ``depth`` excludes the drill point."""
        overrun = 5.0 if through else 0.0
        self.solid -= _cylinder(mouth, out, d / 2, -(depth + overrun), 5.0)
        if tip_deg is not None:
            height = d / 2 / math.tan(math.radians(tip_deg / 2))
            tip = np.array(mouth) - np.array(out) * (depth + height)
            self.solid -= bd.Plane(tuple(tip), z_dir=out) * bd.Cone(0, d / 2, height, align=_BOTTOM)
        kind = FeatureType.THROUGH_HOLE if through else FeatureType.BLIND_HOLE
        self._record(kind, _along(mouth, out, -depth / 2), out, diameter=d, depth=depth)

    def counterbore(self, mouth: Vec, d: float, depth: float, bore_d: float, bore_depth: float, *,
                    out: Vec = _UP, through: bool = True) -> None:
        self.solid -= _cylinder(mouth, out, d / 2, -(depth + (5.0 if through else 0.0)), 5.0)
        self.solid -= _cylinder(mouth, out, bore_d / 2, -bore_depth, 5.0)
        self._record(FeatureType.COUNTERBORE, _along(mouth, out, -depth / 2), out, diameter=d, depth=depth,
                     counterbore_diameter=bore_d, counterbore_depth=bore_depth)

    def countersink(self, mouth: Vec, d: float, depth: float, sink_d: float, angle_deg: float = 90.0, *,
                    out: Vec = _UP) -> None:
        self.solid -= _cylinder(mouth, out, d / 2, -(depth + 5.0), 5.0)
        height = (sink_d - d) / 2 / math.tan(math.radians(angle_deg / 2))
        base = tuple(_along(mouth, out, -height))
        self.solid -= bd.Plane(base, z_dir=out) * bd.Cone(d / 2, sink_d / 2, height, align=_BOTTOM)
        self._record(FeatureType.COUNTERSINK, _along(mouth, out, -depth / 2), out, diameter=d, depth=depth,
                     countersink_diameter=sink_d, countersink_angle_deg=angle_deg)

    def box_cut(self, kind: FeatureType, center: Vec, size: Vec, *, out: Vec = _UP,
                overrun: Vec = (0, 0, 0), top: float = 5.0) -> None:
        """Remove a box of ``size`` (length, width, depth) centred at ``center``.

        ``size`` is given in the global frame with depth along ``out``. ``overrun`` extends the
        tool beyond the stock without changing the recorded feature.
        """
        o = np.array(out, dtype=float)
        tool = np.array(size) + 2 * np.array(overrun) + top * np.abs(o)
        self.solid -= bd.Pos(*(np.array(center) + 0.5 * top * o)) * bd.Box(*tool)
        k = int(np.argmax(np.abs(o)))
        plan = [size[i] for i in range(3) if i != k]
        extra = {"length": max(plan), "width": min(plan)} if kind == FeatureType.POCKET else {}
        self._record(kind, center, out, depth=size[k], **extra)

    def step(self, center: Vec, legs: tuple[float, float], length: float) -> None:
        """Remove a corner strip along x with ``legs`` in y and z, open towards +y and +z."""
        tool = bd.Pos(center[0], center[1] + 2.5, center[2] + 2.5)
        self.solid -= tool * bd.Box(length + 10, legs[0] + 5, legs[1] + 5)
        self._record(FeatureType.STEP, center, None, depth=min(legs), width=max(legs))

    def obround(self, mouth: Vec, length: float, width: float, depth: float, along: Vec, *,
                out: Vec = _UP, through: bool = False) -> None:
        """Slot with half-round ends. ``length`` is the overall length."""
        plane = bd.Plane(mouth, x_dir=along, z_dir=out)
        height = depth + 5.0 + (5.0 if through else 0.0)
        shift = 0.5 * height - depth - (5.0 if through else 0.0)
        straight = length - width
        tool = bd.Pos(0, 0, shift) * bd.Box(straight, width, height)
        for s in (-0.5, 0.5):
            tool += bd.Pos(s * straight, 0, shift) * bd.Cylinder(width / 2, height)
        self.solid -= plane * tool
        self._record(FeatureType.SLOT, _along(mouth, out, -depth / 2), out, depth=depth, length=length, width=width)

    # ---- additive ----------------------------------------------------------------------------

    def boss(self, base: Vec, d: float, height: float, *, out: Vec = _UP) -> None:
        self.solid += _cylinder(base, out, d / 2, 0.0, height)
        self._record(FeatureType.BOSS, _along(base, out, height / 2), out, diameter=d, height=height)

    # ---- edge treatments ---------------------------------------------------------------------

    def fillet(self, r: float, *points: Vec) -> None:
        """Round the edges that pass through ``points``."""
        self._blend(FeatureType.FILLET, points, r)

    def chamfer(self, c: float, *points: Vec) -> None:
        self._blend(FeatureType.CHAMFER, points, c)

    def _blend(self, kind: FeatureType, points: Iterable[Vec], size: float) -> None:
        edges = []
        for p in points:
            hits = [e for e in self.solid.edges() if e.distance_to(bd.Vertex(*p)) < 1e-6]
            # A point on a circle may coincide with the seam vertex. The circle is meant.
            hits.sort(key=lambda e: e.geom_type != bd.GeomType.CIRCLE)
            assert hits, f"{self.name}: no edge at {p}"
            edge = hits[0]
            edges.append(edge)
            circular = edge.geom_type == bd.GeomType.CIRCLE
            center = edge.arc_center if circular else edge.position_at(0.5)
            axis = edge.normal() if circular else edge.tangent_at(0.5)
            name = "radius" if kind == FeatureType.FILLET else "setback"
            self._record(kind, tuple(center), tuple(axis), **{name: size})
        operation = bd.fillet if kind == FeatureType.FILLET else bd.chamfer
        self.solid = operation(edges, size)


_BOTTOM = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


def _along(p: Iterable[float], direction: Iterable[float], t: float) -> np.ndarray:
    return np.array(tuple(p), dtype=float) + t * np.array(tuple(direction), dtype=float)


def _cylinder(origin: Vec, direction: Vec, r: float, start: float, end: float) -> Any:
    base = tuple(_along(origin, direction, start))
    return bd.Plane(base, z_dir=direction) * bd.Cylinder(r, end - start, align=_BOTTOM)


def _corners(x: float, y: float) -> list[tuple[float, float]]:
    return [(-x, -y), (-x, y), (x, -y), (x, y)]


# ------------------------------------------------------------------------------------------------
# Parts. Dimensions in millimetres.


def multi_hole_plate() -> Part:
    p = Part("multi_hole_plate", bd.Box(100, 60, 10))
    for x, y in _corners(40, 20):
        p.hole((x, y, 5), 6.0, 10)
    p.hole((0, 0, 5), 20.0, 10)
    p.hole((20, 0, 5), 8.5, 10)
    p.hole((-20, 0, 5), 8.5, 10)
    return p


def blind_hole_block() -> Part:
    p = Part("blind_hole_block", bd.Box(80, 40, 30))
    for x, depth in ((-28, 12.0), (-10, 15.0), (8, 18.0)):
        p.hole((x, 8, 15), 8.0, depth, through=False)
    p.hole((25, 8, 15), 10.0, 16.0, through=False, tip_deg=118.0)
    p.hole((-20, -20, 0), 6.8, 14.0, out=(0, -1, 0), through=False, tip_deg=118.0)
    p.hole((20, -20, 0), 5.0, 10.0, out=(0, -1, 0), through=False)
    return p


def counterbored_plate() -> Part:
    p = Part("counterbored_plate", bd.Box(90, 60, 15))
    for x, y in _corners(34, 20):
        p.counterbore((x, y, 7.5), 6.6, 15, 11.0, 6.5)
    p.hole((0, 0, 7.5), 25.0, 15)
    return p


def countersunk_plate() -> Part:
    p = Part("countersunk_plate", bd.Box(90, 50, 8))
    for x, y in _corners(35, 16):
        p.countersink((x, y, 4), 5.5, 8, 11.0)
    p.countersink((0, 0, 4), 8.0, 8, 14.0, angle_deg=82.0)
    p.hole((18, 0, 4), 6.0, 8)
    return p


def filleted_l_bracket() -> Part:
    p = Part("filleted_l_bracket", bd.Pos(0, 0, 25) * bd.Box(60, 40, 50))
    p.solid -= bd.Box(45, 50, 45, align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.MIN)).moved(
        bd.Location((-15, 0, 10))
    )
    p._record(FeatureType.STEP, (7.5, 0, 30), None, depth=40, width=45)
    p.fillet(6.0, (-15, 0, 10))
    p.fillet(8.0, (30, -20, 5), (30, 20, 5))
    for y in (-10, 10):
        p.hole((17, y, 10), 6.5, 10)
        p.hole((-15, y, 35), 6.5, 15, out=(1, 0, 0))
    return p


def chamfered_bearing_housing() -> Part:
    p = Part("chamfered_bearing_housing", bd.Box(90, 40, 60))
    p.chamfer(3.0, (0, -20, 30), (0, 20, 30), (-45, 0, 30), (45, 0, 30))
    p.counterbore((0, -20, 0), 30.0, 40, 42.0, 14.0, out=(0, -1, 0))
    for x in (-35, 35):
        p.hole((x, 0, 30), 9.0, 60)
    return p


def stepped_shaft() -> Part:
    sections = [(8.0, 20.0), (12.0, 32.0), (16.0, 25.0), (12.0, 30.0), (9.0, 18.0)]
    p = Part("stepped_shaft", None)
    x = 0.0
    for r, length in sections:
        section = _cylinder((x, 0, 0), (1, 0, 0), r, 0, length)
        p.solid = section if p.solid is None else p.solid + section
        if r < 16.0:
            p._record(FeatureType.BOSS, (x + length / 2, 0, 0), (1, 0, 0), diameter=2 * r, height=length)
        x += length
    p.obround((36, 0, 12), 20.0, 6.0, 4.0, (1, 0, 0))
    p.chamfer(1.5, (0, 0, 8), (x, 0, 9))
    return p


def pocketed_enclosure() -> Part:
    p = Part("pocketed_enclosure", bd.Box(100, 70, 30))
    p.box_cut(FeatureType.POCKET, (0, 0, 3), (84, 54, 24))
    p.fillet(6.0, *((x, y, 3) for x, y in _corners(42, 27)))
    for x, y in _corners(28, 15):
        p.boss((x, y, -9), 9.0, 12.0)
        p.hole((x, y, 3), 3.3, 9.0, through=False)
    p.obround((0, -35, 4), 24.0, 8.0, 8.0, (1, 0, 0), out=(0, -1, 0), through=True)
    return p


def bossed_flange() -> Part:
    p = Part("bossed_flange", bd.Cylinder(50, 12))
    p.boss((0, 0, 6), 44.0, 28.0)
    p.fillet(4.0, (22, 0, 6))
    p.chamfer(2.0, (22, 0, 34))
    p.hole((0, 0, 34), 24.0, 40)
    for k in range(6):
        a = math.radians(60 * k + 30)
        p.hole((38 * math.cos(a), 38 * math.sin(a), 6), 9.0, 12)
    return p


def dual_axis_manifold() -> Part:
    p = Part("dual_axis_manifold", bd.Box(90, 60, 50))
    p.fillet(5.0, *((x, y, 0) for x, y in _corners(45, 30)))
    p.hole((45, 0, 0), 20.0, 90, out=(1, 0, 0))
    p.hole((0, 30, 0), 12.0, 60, out=(0, 1, 0))
    # Ports end on the wall of the main bore. Their deepest wall point lies at |y| = r_port.
    reach = 25 - math.sqrt(10.0**2 - 4.0**2)
    for x in (-24, 24):
        p.solid -= _cylinder((x, 0, 25), _UP, 4.0, -25, 5)
        p._record(FeatureType.THROUGH_HOLE, (x, 0, 25 - reach / 2), _UP, diameter=8.0, depth=reach)
    return p


def slotted_guide_block() -> Part:
    p = Part("slotted_guide_block", bd.Box(90, 50, 30))
    p.box_cut(FeatureType.SLOT, (0, 2, 10), (90, 12, 10), overrun=(5, 0, 0))
    p.step((0, 20, 9), (10, 12), 90)
    p.obround((0, -25, -3), 34.0, 8.0, 6.0, (1, 0, 0), out=(0, -1, 0))
    for x in (-30, 30):
        p.counterbore((x, -14, 15), 5.5, 30, 9.5, 5.5)
    return p


def motor_mount_plate() -> Part:
    p = Part("motor_mount_plate", bd.Box(84, 84, 8))
    p.fillet(8.0, *((x, y, 0) for x, y in _corners(42, 42)))
    p.hole((0, 0, 4), 38.0, 8)
    for x, y in _corners(30, 30):
        p.countersink((x, y, 4), 5.0, 8, 10.0)
    for x in (-31, 31):
        p.obround((x, 0, 4), 18.0, 6.0, 8.0, (0, 1, 0), through=True)
        p.obround((0, x, 4), 18.0, 6.0, 8.0, (1, 0, 0), through=True)
    return p


def clevis() -> Part:
    p = Part("clevis", bd.Pos(0, 0, 25) * bd.Box(60, 40, 50))
    p.box_cut(FeatureType.SLOT, (0, 0, 32), (22, 40, 36), overrun=(0, 5, 0))
    p.fillet(9.0, (-30, 0, 50), (30, 0, 50))
    for side in (-1, 1):
        p.hole((30 * side, 0, 32), 12.0, 19, out=(side, 0, 0))
    p.hole((0, 0, 14), 10.0, 14)
    return p


def multi_pocket_plate() -> Part:
    p = Part("multi_pocket_plate", bd.Box(120, 80, 20))
    p.chamfer(4.0, *((x, y, 0) for x, y in _corners(60, 40)))
    for x, y in _corners(29, 18):
        p.box_cut(FeatureType.POCKET, (x, y, 4), (40, 24, 12))
    p.box_cut(FeatureType.POCKET, (0, 0, 0), (10, 9, 20), overrun=(0, 0, 5))
    for x in (-54, 54):
        p.hole((x, 0, 10), 5.0, 9.0, through=False)
    return p


def fixture_base() -> Part:
    """Part shown in the figure. Contains every feature category."""
    p = Part("fixture_base", bd.Box(130, 80, 18))
    p.fillet(10.0, (-65, -40, 0), (-65, 40, 0))
    p.chamfer(6.0, (65, -40, 0), (65, 40, 0))
    p.boss((-32, 0, 9), 40.0, 22.0)
    p.fillet(4.0, (-12, 0, 9))
    p.chamfer(1.5, (-12, 0, 31))
    p.counterbore((-32, 0, 31), 16.0, 40, 26.0, 9.0)
    p.box_cut(FeatureType.POCKET, (28, 12, 4), (44, 32, 10))
    p.fillet(5.0, *((28 + x, 12 + y, 4) for x, y in _corners(22, 16)))
    p.obround((28, -22, 9), 40.0, 10.0, 7.0, (1, 0, 0))
    for y in (-29, 29):
        p.countersink((-54, y, 9), 6.0, 18, 12.0)
    for y in (-28, 0, 28):
        p.hole((58, y, 9), 6.0, 12.0 if y == 0 else 18.0, through=y != 0)
    return p


ALL_PARTS: tuple[Callable[[], Part], ...] = (
    multi_hole_plate,
    blind_hole_block,
    counterbored_plate,
    countersunk_plate,
    filleted_l_bracket,
    chamfered_bearing_housing,
    stepped_shaft,
    pocketed_enclosure,
    bossed_flange,
    dual_axis_manifold,
    slotted_guide_block,
    motor_mount_plate,
    clevis,
    multi_pocket_plate,
    fixture_base,
)
