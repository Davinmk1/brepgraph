"""Machining feature recognition on the attributed adjacency graph.

Every rule reads only node attributes, edge convexity and loop membership. No kernel queries and
no axis-aligned bounding-box tests are made, so the result is invariant under rigid motion.

Order of evaluation:

1. Faces that lie on one analytic surface and share an edge are merged into logical faces.
2. Edge blends (fillets, chamfers) are recognised and *suppressed*: the supports on both sides of
   a blend are treated as adjacent with the convexity of the blend.
3. Closed internal cylinders and cones are chained along their axis into holes.
4. External cylinders with a concave end are bosses.
5. Remaining concave links between planar walls and floors form pockets, slots and steps.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import IntEnum
from itertools import combinations
from typing import Any

import numpy as np

from .extractor import AdjacencyEdge, BRepGraph, CurveType, FaceNode, SurfaceType


class FeatureType(IntEnum):
    THROUGH_HOLE = 1
    BLIND_HOLE = 2
    COUNTERBORE = 3
    COUNTERSINK = 4
    BOSS = 5
    FILLET = 6
    CHAMFER = 7
    POCKET = 8
    SLOT = 9
    STEP = 10


@dataclass
class MachiningFeature:
    """A recognised feature.

    ``face_ids`` are the faces that constitute the feature. ``parameters`` holds the dimensions
    in model units and angles in degrees; the keys depend on the feature type and are listed in
    the README.
    """

    kind: FeatureType
    face_ids: tuple[int, ...]
    center: np.ndarray
    axis: np.ndarray | None = None
    parameters: dict[str, Any] = field(default_factory=dict)

    @property
    def diameter(self) -> float | None:
        return self.parameters.get("diameter")

    @property
    def radius(self) -> float | None:
        return self.parameters.get("radius")

    @property
    def depth(self) -> float | None:
        return self.parameters.get("depth")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.name,
            "face_ids": list(self.face_ids),
            "center": self.center.tolist(),
            "axis": None if self.axis is None else self.axis.tolist(),
            "parameters": dict(self.parameters),
        }


_REVOLVED = (SurfaceType.CYLINDER, SurfaceType.CONE, SurfaceType.TORUS)
_ANGLE_TOL = math.radians(0.5)


class _UnionFind:
    def __init__(self, items: Iterable[int]):
        self.parent = {i: i for i in items}

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)

    def groups(self) -> list[list[int]]:
        out: dict[int, list[int]] = {}
        for i in self.parent:
            out.setdefault(self.find(i), []).append(i)
        return [sorted(g) for g in out.values()]


@dataclass
class _Patch:
    """Maximal set of adjacent faces on one cylinder, cone or torus."""

    faces: frozenset[int]
    ref: FaceNode
    lo: float
    hi: float
    span: float
    """Angular extent about the axis in radians, at most 2 pi."""

    @property
    def origin(self) -> np.ndarray:
        return self.ref.axis_origin

    @property
    def axis(self) -> np.ndarray:
        return self.ref.axis_direction

    @property
    def kind(self) -> SurfaceType:
        return self.ref.surface_type

    @property
    def is_full(self) -> bool:
        return self.span > 2 * math.pi - 1e-3

    def radius_at(self, axial: float) -> float:
        if self.kind == SurfaceType.CONE:
            return abs(axial) * math.tan(self.ref.semi_angle)
        return self.ref.radius


@dataclass
class _Blend:
    """Fillet or chamfer between two supports."""

    kind: FeatureType
    faces: set[int]
    supports: tuple[frozenset[int], frozenset[int]]
    sign: int
    feature: MachiningFeature


@dataclass
class _Link:
    """Crossing from a patch or face over one boundary edge, with any blend suppressed."""

    edge: AdjacencyEdge
    sign: int
    targets: frozenset[int]
    via: _Blend | None


def _perpendicular_frame(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    helper = np.eye(3)[int(np.argmin(np.abs(axis)))]
    x = np.cross(axis, helper)
    x /= np.linalg.norm(x)
    return x, np.cross(axis, x)


def _interval_union(intervals: list[tuple[float, float]]) -> float:
    """Measure of a union of arcs ``(start, length)`` on the unit circle."""
    full = 2 * math.pi
    pieces = []
    for start, length in intervals:
        if length >= full - 1e-9:
            return full
        start %= full
        end = start + length
        pieces.append((start, min(end, full)))
        if end > full:
            pieces.append((0.0, end - full))
    total, reach = 0.0, 0.0
    for a, b in sorted(pieces):
        total += max(0.0, b - max(a, reach))
        reach = max(reach, b)
    return total


class _Recognizer:
    def __init__(self, graph: BRepGraph, max_blend_ratio: float):
        if min(graph.uv_grids.shape[1:3]) < 4:
            raise ValueError("feature recognition needs a uv_grid_size of at least 4")
        self.g = graph
        self.diagonal = graph.diagonal
        self.tol = 1e-5 * self.diagonal
        self.max_blend = max_blend_ratio * self.diagonal
        self.patches = self._merge_patches()
        self.patch_of = {f: p for p in self.patches for f in p.faces}
        self.blend_of: dict[int, _Blend] = {}
        self.features: list[MachiningFeature] = []

    # ---- logical faces -------------------------------------------------------------------------

    def _coaxial(self, a: FaceNode, b: FaceNode) -> bool:
        if np.linalg.norm(np.cross(a.axis_direction, b.axis_direction)) > _ANGLE_TOL:
            return False
        offset = b.axis_origin - a.axis_origin
        return bool(np.linalg.norm(np.cross(offset, a.axis_direction)) < self.tol)

    def _same_surface(self, a: FaceNode, b: FaceNode) -> bool:
        if a.surface_type != b.surface_type or a.radial_sign != b.radial_sign or not self._coaxial(a, b):
            return False
        if a.surface_type == SurfaceType.CYLINDER:
            return abs(a.radius - b.radius) < self.tol
        if np.linalg.norm(a.axis_origin - b.axis_origin) > self.tol:
            return False
        if a.surface_type == SurfaceType.CONE:
            return a.axis_direction @ b.axis_direction > 0 and abs(a.semi_angle - b.semi_angle) < _ANGLE_TOL
        return abs(a.radius - b.radius) < self.tol and abs(a.minor_radius - b.minor_radius) < self.tol

    def _merge_patches(self) -> list[_Patch]:
        faces = self.g.faces
        revolved = [f.index for f in faces if f.surface_type in _REVOLVED]
        uf = _UnionFind(revolved)
        for e in self.g.edges:
            if (
                e.source in uf.parent
                and e.target in uf.parent
                and self._same_surface(faces[e.source], faces[e.target])
            ):
                uf.union(e.source, e.target)
        # A bore interrupted by a crossing bore leaves coaxial pieces that border the same bore.
        # The crossing bore may itself consist of several faces, so whole groups are compared.
        bores = {
            i for i in revolved if faces[i].surface_type == SurfaceType.CYLINDER and faces[i].radial_sign < 0
        }
        for group in uf.groups():
            if group[0] not in bores:
                continue
            axis = faces[group[0]].axis_direction
            pieces = {
                j
                for i in group
                for j in self.g.neighbors(i)
                if j in bores and np.linalg.norm(np.cross(axis, faces[j].axis_direction)) > _ANGLE_TOL
            }
            for a, b in combinations(sorted(pieces), 2):
                if self._same_surface(faces[a], faces[b]):
                    uf.union(a, b)
        return [self._make_patch(group) for group in uf.groups()]

    def _make_patch(self, group: list[int]) -> _Patch:
        ref = self.g.faces[group[0]]
        x, y = _perpendicular_frame(ref.axis_direction)
        axial, arcs = [], []
        for i in group:
            rel = self.g.uv_grids[i, :, :, :3] - ref.axis_origin
            axial.append(rel @ ref.axis_direction)
            angles = np.arctan2(rel @ y, rel @ x)
            # Use the iso-v row farthest from the axis so that a cone apex is never sampled.
            row = int(np.argmax(np.hypot(rel @ x, rel @ y).min(axis=0)))
            first, second = angles[0, row], angles[1, row]
            u0, u1 = self.g.faces[i].uv_bounds[:2]
            length = u1 - u0
            forward = math.remainder(second - first, 2 * math.pi) > 0
            arcs.append((first if forward else first - length, length))
        values = np.concatenate([a.ravel() for a in axial])
        return _Patch(frozenset(group), ref, float(values.min()), float(values.max()), _interval_union(arcs))

    def _group(self, face: int) -> frozenset[int]:
        patch = self.patch_of.get(face)
        return patch.faces if patch else frozenset((face,))

    def _boundary(self, faces: Iterable[int]) -> list[tuple[AdjacencyEdge, int]]:
        """Edges leaving a face set, with the face on the inner side."""
        faces = set(faces)
        return [(e, i) for i in sorted(faces) for e in self.g.incident(i) if e.other(i) not in faces]

    def _axial(self, points: np.ndarray, patch: _Patch) -> np.ndarray:
        return (points - patch.origin) @ patch.axis

    def _is_circle_about(self, e: AdjacencyEdge, patch: _Patch) -> bool:
        rel = e.points - patch.origin
        axial = rel @ patch.axis
        radial = np.linalg.norm(rel - np.outer(axial, patch.axis), axis=1)
        return bool(np.ptp(axial) < self.tol and np.ptp(radial) < self.tol)

    # ---- blends --------------------------------------------------------------------------------

    def find_fillets(self) -> None:
        for patch in self.patches:
            if patch.kind in (SurfaceType.CYLINDER, SurfaceType.TORUS):
                self._analytic_fillet(patch)
        spline = [f.index for f in self.g.faces if f.surface_type in (SurfaceType.BSPLINE, SurfaceType.OTHER)]
        for i in spline:
            self._freeform_fillet(i)
        for f in self.g.faces:
            if f.index not in self.blend_of and f.surface_type in (
                SurfaceType.SPHERE,
                SurfaceType.BSPLINE,
                SurfaceType.OTHER,
            ):
                self._vertex_blend(f.index)

    def _analytic_fillet(self, patch: _Patch) -> None:
        ref = patch.ref
        is_torus = patch.kind == SurfaceType.TORUS
        radius = ref.minor_radius if is_torus else ref.radius
        if radius > self.max_blend:
            return
        x, y = _perpendicular_frame(patch.axis)
        rails = []
        for e, i in self._boundary(patch.faces):
            if not e.convexity.is_smooth:
                continue
            mid = e.midpoint - patch.origin
            if is_torus:
                if not self._is_circle_about(e, patch):
                    continue
                axial = mid @ patch.axis
                radial = np.linalg.norm(mid - axial * patch.axis)
                angle = math.atan2(axial, radial - ref.radius)
            else:
                chord = e.points[-1] - e.points[0]
                length = np.linalg.norm(chord)
                if e.curve_type != CurveType.LINE or np.linalg.norm(np.cross(chord, patch.axis)) > 1e-3 * length:
                    continue
                angle = math.atan2(mid @ y, mid @ x)
            rails.append((angle, e, e.other(i)))
        sides = self._split_rails(rails)
        if sides is None:
            return
        (angle_a, edges_a, support_a), (angle_b, edges_b, support_b) = sides
        if is_torus:
            v0, v1 = (min(self.g.faces[i].uv_bounds[2] for i in patch.faces),
                      max(self.g.faces[i].uv_bounds[3] for i in patch.faces))
            arc = v1 - v0
        else:
            arc = patch.span
        if arc > math.pi - 0.05 or abs(math.remainder(angle_a - angle_b, 2 * math.pi)) < 1e-3:
            return
        if is_torus:
            middle = 0.5 * (patch.lo + patch.hi)
            center = patch.origin + middle * patch.axis
        else:
            center = 0.5 * (self._mean_midpoint(edges_a) + self._mean_midpoint(edges_b))
        self._add_blend(
            FeatureType.FILLET, set(patch.faces), (support_a, support_b), ref.radial_sign, center, patch.axis,
            {
                "radius": float(radius),
                "arc_deg": math.degrees(arc),
                "length": 0.5 * (sum(e.length for e in edges_a) + sum(e.length for e in edges_b)),
            },
        )

    def _split_rails(self, rails: list[tuple[float, AdjacencyEdge, int]]) -> Any:
        """Group rail edges by their position on the blend section. Needs exactly two sides."""
        sides: list[tuple[float, list[AdjacencyEdge], set[int]]] = []
        for angle, e, face in rails:
            for a, edges, faces in sides:
                if abs(math.remainder(angle - a, 2 * math.pi)) < 1e-3:
                    edges.append(e)
                    faces.update(self._group(face))
                    break
            else:
                sides.append((angle, [e], set(self._group(face))))
        if len(sides) != 2 or sides[0][2] & sides[1][2]:
            return None
        return [(a, edges, frozenset(faces)) for a, edges, faces in sides]

    @staticmethod
    def _mean_midpoint(edges: list[AdjacencyEdge]) -> np.ndarray:
        weights = np.array([e.length for e in edges])
        return weights @ np.array([e.midpoint for e in edges]) / weights.sum()

    def _freeform_fillet(self, face: int) -> None:
        """Blend with a non-analytic surface, for example where a boss meets a cylinder."""
        analytic = (SurfaceType.PLANE, SurfaceType.CYLINDER, SurfaceType.CONE, SurfaceType.SPHERE)
        rails: dict[frozenset[int], list[AdjacencyEdge]] = {}
        for e in self.g.incident(face):
            other = e.other(face)
            curved = abs(e.curvature_in(face)) * self.max_blend > 1.0
            supported = self.g.faces[other].surface_type in analytic and other not in self.blend_of
            if e.convexity.is_smooth and curved and supported:
                rails.setdefault(self._group(other), []).append(e)
        if len(rails) != 2:
            return
        (support_a, edges_a), (support_b, edges_b) = rails.items()
        curvature = [e.curvature_in(face) for e in edges_a + edges_b]
        if min(curvature) * max(curvature) <= 0:
            return
        center = 0.5 * (self._mean_midpoint(edges_a) + self._mean_midpoint(edges_b))
        self._add_blend(
            FeatureType.FILLET, {face}, (support_a, support_b), 1 if curvature[0] > 0 else -1, center, None,
            {
                "radius": float(1.0 / np.mean(np.abs(curvature))),
                "length": 0.5 * (sum(e.length for e in edges_a) + sum(e.length for e in edges_b)),
            },
        )

    def _vertex_blend(self, face: int) -> None:
        """Assign the patch where several edge blends meet to one of those blends."""
        node = self.g.faces[face]
        if node.surface_type == SurfaceType.SPHERE and node.radius > self.max_blend:
            return
        blends = [
            self.blend_of[e.other(face)]
            for e in self.g.incident(face)
            if e.convexity.is_smooth and e.other(face) in self.blend_of
        ]
        if len({id(b) for b in blends}) >= 2:
            owner = min(blends, key=lambda b: min(b.faces))
            owner.feature.face_ids = tuple(sorted({*owner.feature.face_ids, face}))
            owner.feature.parameters.setdefault("vertex_blend_faces", []).append(face)

    def _add_blend(
        self,
        kind: FeatureType,
        faces: set[int],
        supports: tuple[frozenset[int], frozenset[int]],
        sign: int,
        center: np.ndarray,
        axis: np.ndarray | None,
        parameters: dict[str, Any],
    ) -> None:
        parameters["convex"] = sign > 0
        parameters["support_faces"] = sorted(supports[0] | supports[1])
        feature = MachiningFeature(kind, tuple(sorted(faces)), center, axis, parameters)
        blend = _Blend(kind, faces, supports, sign, feature)
        self.features.append(feature)
        for i in faces:
            self.blend_of[i] = blend

    def find_chamfers(self, angle_range_deg: tuple[float, float]) -> None:
        lo, hi = (math.radians(a) for a in angle_range_deg)

        def in_range(e: AdjacencyEdge) -> bool:
            return not e.convexity.is_smooth and lo <= abs(e.dihedral_rad) <= hi

        for f in self.g.faces:
            if f.surface_type == SurfaceType.PLANE:
                self._planar_chamfer(f, [e for e in self.g.incident(f.index) if in_range(e)])
        for patch in self.patches:
            # A closed internal cone at a hole mouth is a countersink, not a chamfer.
            if patch.kind == SurfaceType.CONE and not (patch.is_full and patch.ref.radial_sign < 0):
                self._conical_chamfer(patch, [(e, i) for e, i in self._boundary(patch.faces) if in_range(e)])

    def _planar_chamfer(self, face: FaceNode, candidates: list[AdjacencyEdge]) -> None:
        best = None
        lines = [e for e in candidates if e.curve_type == CurveType.LINE]
        for a, b in combinations(lines, 2):
            da, db = a.points[-1] - a.points[0], b.points[-1] - b.points[0]
            la, lb = np.linalg.norm(da), np.linalg.norm(db)
            parallel = np.linalg.norm(np.cross(da, db)) < 1e-3 * la * lb
            sa, sb = a.other(face.index), b.other(face.index)
            if not parallel or a.convexity != b.convexity or sa == sb:
                continue
            direction = da / la
            offset = b.midpoint - a.midpoint
            width = float(np.linalg.norm(offset - (offset @ direction) * direction))
            if width < self.tol or width > max(la, lb):
                continue
            extents = [self._extent_across(s, direction) for s in (sa, sb)]
            if width > 0.75 * min(extents):
                continue
            if best is None or min(la, lb) > best[0]:
                best = (min(la, lb), a, b, direction, width, sa, sb)
        if best is None:
            return
        _, a, b, direction, width, sa, sb = best
        ta, tb = abs(a.dihedral_rad), abs(b.dihedral_rad)
        # Law of sines in the triangle formed by the chamfer and the extended supports.
        legs = sorted(width * math.sin(t) / math.sin(ta + tb) for t in (ta, tb))
        self._add_blend(
            FeatureType.CHAMFER, {face.index}, (self._group(sa), self._group(sb)), a.convexity.sign,
            0.5 * (a.midpoint + b.midpoint), direction,
            {
                "width": width,
                "setback": legs[0],
                "setback_2": legs[1],
                "angle_deg": math.degrees(min(ta, tb)),
                "length": 0.5 * (a.length + b.length),
            },
        )

    def _extent_across(self, face: int, direction: np.ndarray) -> float:
        node = self.g.faces[face]
        if node.surface_type != SurfaceType.PLANE:
            return math.inf
        across = np.cross(node.normal, direction)
        points = np.concatenate([e.points for e in self.g.incident(face)])
        return float(np.ptp(points @ across))

    def _conical_chamfer(self, patch: _Patch, candidates: list[tuple[AdjacencyEdge, int]]) -> None:
        middle = 0.5 * (patch.lo + patch.hi)
        ends: dict[bool, list[tuple[AdjacencyEdge, int]]] = {False: [], True: []}
        for e, i in candidates:
            if self._is_circle_about(e, patch):
                ends[bool(self._axial(e.midpoint, patch) > middle)].append((e, e.other(i)))
        if not ends[False] or not ends[True]:
            return
        signs = {e.convexity.sign for side in ends.values() for e, _ in side}
        height = patch.hi - patch.lo
        slant = height / math.cos(patch.ref.semi_angle)
        if len(signs) != 1 or slant > 0.5 * patch.radius_at(patch.hi):
            return
        supports = tuple(
            frozenset().union(*(self._group(o) for _, o in ends[side])) for side in (False, True)
        )
        if supports[0] & supports[1]:
            return
        setbacks = sorted((height, height * math.tan(patch.ref.semi_angle)))
        self._add_blend(
            FeatureType.CHAMFER, set(patch.faces), supports, signs.pop(),
            patch.origin + middle * patch.axis, patch.axis,
            {
                "width": slant,
                "setback": setbacks[0],
                "setback_2": setbacks[1],
                "angle_deg": min(abs(e.dihedral_deg) for side in ends.values() for e, _ in side),
                "length": 0.5 * sum(e.length for side in ends.values() for e, _ in side),
            },
        )

    # ---- links across suppressed blends --------------------------------------------------------

    def _link(self, e: AdjacencyEdge, inner: int) -> _Link:
        outer = e.other(inner)
        blend = self.blend_of.get(outer)
        if blend is None or inner in blend.faces:
            return _Link(e, e.convexity.sign, self._group(outer), None)
        own = self._group(inner)
        a, b = blend.supports
        targets = b if own & a else a if own & b else frozenset()
        return _Link(e, blend.sign, targets, blend)

    def _patch_ends(self, patch: _Patch) -> tuple[list[_Link], list[_Link]]:
        """Links over the two end loops of a closed patch, at low and high axial position.

        End loops wind once around the axis. Loops with zero winding are side openings, for
        example where another bore breaks in, and are ignored.
        """
        boundary = self._boundary(patch.faces)
        if not boundary:
            return [], []
        uf = _UnionFind(range(len(boundary)))
        tips = np.array([[e.points[0], e.points[-1]] for e, _ in boundary])
        for a, b in combinations(range(len(boundary)), 2):
            gaps = np.linalg.norm(tips[a][:, None] - tips[b][None], axis=2)
            if gaps.min() < self.tol:
                uf.union(a, b)
        x, y = _perpendicular_frame(patch.axis)
        middle = 0.5 * (patch.lo + patch.hi)
        found: dict[bool, tuple[float, list[_Link]]] = {}
        for loop in uf.groups():
            winding, axial = 0.0, []
            for k in loop:
                e, i = boundary[k]
                rel = e.points_along(i) - patch.origin
                steps = np.diff(np.arctan2(rel @ y, rel @ x))
                winding += float(np.sum((steps + math.pi) % (2 * math.pi) - math.pi))
                axial.append(float(np.mean(rel @ patch.axis)))
            if abs(winding) < math.pi:
                continue
            position = float(np.mean(axial))
            side = position > middle
            reach = abs(position - middle)
            if side not in found or reach > found[side][0]:
                found[side] = (reach, [self._link(*boundary[k]) for k in loop])
        ends = []
        for side, limit in ((False, patch.lo), (True, patch.hi)):
            if side in found:
                ends.append(found[side][1])
                continue
            # No separate end loop: take the edges that touch the axial limit.
            touching = [
                (e, i) for e, i in boundary if np.abs(self._axial(e.points, patch) - limit).min() < self.tol
            ]
            ends.append([self._link(e, i) for e, i in touching])
        return ends[0], ends[1]

    @staticmethod
    def _end_sign(links: list[_Link]) -> int:
        """+1 if the end opens over convex edges, -1 if it is capped over concave edges."""
        total = sum(link.sign * link.edge.length for link in links)
        return 1 if total > 0 else -1 if total < 0 else 0

    # ---- holes ---------------------------------------------------------------------------------

    def find_holes(self) -> None:
        segments = [
            p
            for p in self.patches
            if p.kind in (SurfaceType.CYLINDER, SurfaceType.CONE)
            and p.is_full
            and p.ref.radial_sign < 0
            and not (p.faces & self.blend_of.keys())
        ]
        ends = [self._patch_ends(p) for p in segments]
        owner = {f: k for k, p in enumerate(segments) for f in p.faces}
        on_plane: dict[int, list[tuple[int, int]]] = {}
        uf = _UnionFind(range(len(segments)))
        ledges: dict[tuple[int, int], set[int]] = {}
        for k, pair in enumerate(ends):
            for links in pair:
                for link in links:
                    for face in link.targets:
                        other = owner.get(face)
                        if other is not None:
                            if other != k and self._coaxial(segments[k].ref, segments[other].ref):
                                uf.union(k, other)
                        elif self._is_ledge(face, segments[k]):
                            on_plane.setdefault(face, []).append((k, link.sign))
        for face, users in on_plane.items():
            for (a, sign_a), (b, sign_b) in combinations(sorted(set(users)), 2):
                if a != b and sign_a * sign_b < 0 and self._coaxial(segments[a].ref, segments[b].ref):
                    uf.union(a, b)
                    ledges.setdefault((a, b), set()).add(face)
        for chain in uf.groups():
            chain_ledges = {f for key, faces in ledges.items() if key[0] in chain for f in faces}
            self._classify_hole([segments[k] for k in chain], [ends[k] for k in chain], chain_ledges)

    def _is_ledge(self, face: int, patch: _Patch) -> bool:
        node = self.g.faces[face]
        return (
            node.surface_type == SurfaceType.PLANE
            and np.linalg.norm(np.cross(node.normal, patch.axis)) < _ANGLE_TOL
        )

    def _classify_hole(
        self, chain: list[_Patch], ends: list[tuple[list[_Link], list[_Link]]], ledges: set[int]
    ) -> None:
        cylinders = [p for p in chain if p.kind == SurfaceType.CYLINDER]
        if not cylinders:
            return  # a tapered bore without a cylindrical section is outside the taxonomy
        axis, origin = cylinders[0].axis, cylinders[0].origin

        def along(p: _Patch, value: float) -> float:
            return float((p.origin + value * p.axis - origin) @ axis)

        def oriented(p: _Patch, pair: tuple[list[_Link], list[_Link]]) -> dict[str, Any]:
            lo, hi, low, high = along(p, p.lo), along(p, p.hi), pair[0], pair[1]
            r_lo, r_hi = p.radius_at(p.lo), p.radius_at(p.hi)
            if lo > hi:
                lo, hi, low, high, r_lo, r_hi = hi, lo, high, low, r_hi, r_lo
            return {"patch": p, "lo": lo, "hi": hi, "ends": (low, high), "radii": (r_lo, r_hi)}

        parts = sorted((oriented(p, e) for p, e in zip(chain, ends, strict=True)), key=lambda s: s["lo"] + s["hi"])
        faces = {f for p in chain for f in p.faces} | ledges

        # Conical drill points close the bore and do not count towards its depth.
        tip_angle = None
        closed = [False, False]
        for side in (0, 1):
            tail = parts[-1] if side else parts[0]
            if (
                len(parts) > 1
                and tail["patch"].kind == SurfaceType.CONE
                and tail["radii"][side] < 10 * self.tol
            ):
                closed[side] = True
                tip_angle = math.degrees(2 * tail["patch"].ref.semi_angle)
                parts.remove(tail)
        for side in (0, 1):
            tail = parts[-1] if side else parts[0]
            closed[side] = closed[side] or self._end_sign(tail["ends"][side]) < 0

        limits = [parts[0]["lo"], parts[-1]["hi"]]
        for side in (0, 1):
            tail = parts[-1] if side else parts[0]
            for link in tail["ends"][side]:
                if link.via is not None:
                    reach = self._reach(link.via.faces, origin, axis)
                    limits[side] = max(limits[1], reach[1]) if side else min(limits[0], reach[0])
                if closed[side]:
                    caps = {f for f in link.targets if self._is_cap(f, cylinders[0])}
                    faces |= caps

        pilot = min(p.ref.radius for p in cylinders)
        depth = limits[1] - limits[0]
        parameters: dict[str, Any] = {
            "diameter": 2 * pilot,
            "depth": depth,
            "through": not any(closed),
        }
        if tip_angle is not None:
            parameters["tip_angle_deg"] = tip_angle

        # Enlargements count only at an open end. An internal groove does not make a counterbore.
        cone_parts, bore_parts = [], []
        for side in (0, 1):
            if closed[side]:
                continue
            tail = parts[-1] if side else parts[0]
            wide, narrow = tail["radii"][side], tail["radii"][1 - side]
            if tail["patch"].kind == SurfaceType.CONE and wide > narrow + self.tol:
                cone_parts.append((wide, tail))
                inner = parts[-2] if side else parts[1]
            else:
                inner = tail
            if inner["patch"].kind == SurfaceType.CYLINDER and inner["radii"][0] > pilot + self.tol:
                bore_parts.append((inner["radii"][0], inner))
        if cone_parts:
            wide, part = max(cone_parts, key=lambda c: c[0])
            parameters["countersink_diameter"] = 2 * wide
            parameters["countersink_angle_deg"] = math.degrees(2 * part["patch"].ref.semi_angle)
        if bore_parts:
            wide, part = max(bore_parts, key=lambda c: c[0])
            parameters["counterbore_diameter"] = 2 * wide
            parameters["counterbore_depth"] = part["hi"] - part["lo"]

        if bore_parts:
            kind = FeatureType.COUNTERBORE
        elif cone_parts:
            kind = FeatureType.COUNTERSINK
        else:
            kind = FeatureType.BLIND_HOLE if any(closed) else FeatureType.THROUGH_HOLE

        # The axis points out of the opening; for stepped through holes, out of the wider one.
        first, last = parts[0]["radii"][0], parts[-1]["radii"][1]
        outward = -1.0 if closed[1] or (not closed[0] and first > last + self.tol) else 1.0
        self.features.append(
            MachiningFeature(
                kind, tuple(sorted(faces)), origin + 0.5 * (limits[0] + limits[1]) * axis, outward * axis, parameters
            )
        )

    def _is_cap(self, face: int, patch: _Patch) -> bool:
        return self.g.faces[face].surface_type == SurfaceType.SPHERE or self._is_ledge(face, patch)

    def _reach(self, faces: Iterable[int], origin: np.ndarray, axis: np.ndarray) -> tuple[float, float]:
        values = (self.g.uv_grids[sorted(faces), :, :, :3] - origin) @ axis
        return float(values.min()), float(values.max())

    # ---- bosses --------------------------------------------------------------------------------

    def find_bosses(self) -> None:
        for p in self.patches:
            if (
                p.kind != SurfaceType.CYLINDER
                or not p.is_full
                or p.ref.radial_sign < 0
                or p.faces & self.blend_of.keys()
            ):
                continue
            ends = self._patch_ends(p)
            signs = [self._end_sign(links) for links in ends]
            if -1 not in signs:
                continue
            limits = [p.lo, p.hi]
            for side, links in enumerate(ends):
                for link in links:
                    if link.via is not None:
                        reach = self._reach(link.via.faces, p.origin, p.axis)
                        limits[side] = max(limits[1], reach[1]) if side else min(limits[0], reach[0])
            base = {f for sign, links in zip(signs, ends, strict=True) if sign < 0 for k in links for f in k.targets}
            self.features.append(
                MachiningFeature(
                    FeatureType.BOSS,
                    tuple(sorted(p.faces)),
                    p.origin + 0.5 * (limits[0] + limits[1]) * p.axis,
                    p.axis if signs[0] < 0 else -p.axis,
                    {
                        "diameter": 2 * p.ref.radius,
                        "height": limits[1] - limits[0],
                        "attached_ends": signs.count(-1),
                        "base_faces": sorted(base),
                    },
                )
            )

    # ---- pockets, slots, steps -----------------------------------------------------------------

    def find_pockets(self) -> None:
        faces = self.g.faces
        nodes = {f.index for f in faces if f.surface_type == SurfaceType.PLANE and f.index not in self.blend_of}
        for p in self.patches:
            if (
                p.kind == SurfaceType.CYLINDER
                and p.ref.radial_sign < 0
                and not p.is_full
                and not (p.faces & self.blend_of.keys())
            ):
                nodes |= p.faces
        uf = _UnionFind(nodes)
        links: dict[int, set[int]] = {i: set() for i in nodes}
        # A concave edge on an inner loop surrounds a protrusion and is not a pocket border.
        rims: dict[int, list[_Link]] = {}
        for i in nodes:
            rims[i] = [self._link(e, i) for e in self.g.incident(i) if e.loop_in(i) == 0]
        reachable = {
            i: {t for link in rims[i] if link.sign < 0 for t in link.targets if t in nodes} for i in nodes
        }
        for i, targets in reachable.items():
            for j in targets:
                if i in reachable[j]:
                    uf.union(i, j)
                    links[i].add(j)
                    links[j].add(i)
        for component in uf.groups():
            if len(component) > 1:
                self._classify_pocket(component, links, rims)

    def _wall_normals(self, face: int) -> np.ndarray:
        """Outward normals of a wall: one for a plane, the sampled set for a cylinder."""
        node = self.g.faces[face]
        if node.normal is not None:
            return node.normal[None]
        return self.g.uv_grids[face, :, 0, 3:6]

    def _classify_pocket(
        self, component: list[int], links: dict[int, set[int]], rims: dict[int, list[_Link]]
    ) -> None:
        faces = self.g.faces
        planes = [i for i in component if faces[i].surface_type == SurfaceType.PLANE]
        if not planes:
            return
        half_rounds = [
            i for i in component if i not in planes and self.patch_of[i].span > math.pi - 0.05
        ]
        enclosed = [i for i in planes if rims[i] and all(link.sign < 0 for link in rims[i])]
        normals = np.concatenate([self._wall_normals(i) for i in component])
        _, singular, basis = np.linalg.svd(normals, full_matrices=False)
        ring = (
            not enclosed
            and len(component) >= 3
            and all(len(links[i]) == 2 for i in component)
            and singular[2] < 1e-3 * singular[0]
        )
        points = np.concatenate([e.points for i in component for e in self.g.incident(i)])
        wall_like = [i for i in planes if len(links[i]) >= 1]

        if ring:
            up = basis[2]
            kind = FeatureType.SLOT if len(planes) == 2 and half_rounds else FeatureType.POCKET
            through, floor = True, None
        else:
            through = False
            if enclosed:
                floor = max(enclosed, key=lambda i: faces[i].area)
                obround = len(planes) == 3 and bool(half_rounds)
                kind = FeatureType.SLOT if obround else FeatureType.POCKET
            else:
                floor = max(wall_like, key=lambda i: (len(links[i]), faces[i].area))
                sides = [faces[j].normal for j in links[floor] if faces[j].normal is not None]
                opposed = any(a @ b < -1 + 1e-3 for a, b in combinations(sides, 2))
                kind = FeatureType.SLOT if opposed else FeatureType.STEP
            up = faces[floor].normal

        # In-plane directions: along the longest straight wall, and across it.
        walls = [i for i in planes if i != floor and np.linalg.norm(np.cross(faces[i].normal, up)) > _ANGLE_TOL]
        if kind == FeatureType.SLOT:
            paired = [
                i for i in walls if any(faces[i].normal @ faces[j].normal < -1 + 1e-3 for j in walls if j != i)
            ]
            walls = paired or walls
        across = np.cross(up, basis[0]) if not walls else faces[max(walls, key=lambda i: faces[i].area)].normal
        across = across - (across @ up) * up
        across /= np.linalg.norm(across)
        frame = np.stack([np.cross(up, across), across, up])
        local = points @ frame.T
        low, high = local.min(axis=0), local.max(axis=0)
        size = high - low
        if floor is not None:
            low[2] = float(faces[floor].axis_origin @ up)
            size[2] = high[2] - low[2]
        length, width = float(size[0]), float(size[1])
        if kind == FeatureType.POCKET and width > length:
            length, width = width, length
        self.features.append(
            MachiningFeature(
                kind,
                tuple(component),
                0.5 * (low + high) @ frame,
                up,
                {
                    "depth": float(size[2]),
                    "length": length,
                    "width": width,
                    "through": through,
                    "floor_face": floor,
                },
            )
        )


def recognize_features(
    graph: BRepGraph,
    *,
    max_blend_ratio: float = 0.25,
    chamfer_angle_range_deg: tuple[float, float] = (29.0, 61.0),
) -> list[MachiningFeature]:
    """Recognise machining features in an attributed adjacency graph.

    Parameters
    ----------
    graph
        Output of :func:`brepgraph.extract_brep_graph` with a grid of at least 4 x 4.
    max_blend_ratio
        Largest fillet radius as a fraction of the bounding-box diagonal.
    chamfer_angle_range_deg
        Admissible deflection between a chamfer and each of its two supports.
    """
    r = _Recognizer(graph, max_blend_ratio)
    r.find_fillets()
    r.find_chamfers(chamfer_angle_range_deg)
    r.find_holes()
    r.find_bosses()
    r.find_pockets()
    return sorted(r.features, key=lambda f: (f.kind, f.face_ids))


def label_faces(graph: BRepGraph, features: list[MachiningFeature]) -> tuple[np.ndarray, np.ndarray]:
    """Per-face labels ``(feature_type, feature_index)``.

    Unassigned faces receive type 0 and index -1. Where a face belongs to several features, the
    order of precedence is blend, hole, boss, pocket.
    """
    kinds = np.zeros(graph.num_faces, dtype=np.int64)
    index = np.full(graph.num_faces, -1, dtype=np.int64)
    blends = (FeatureType.FILLET, FeatureType.CHAMFER)

    def precedence(k: int) -> int:
        kind = features[k].kind
        return 0 if kind in blends else 1 if kind < FeatureType.BOSS else 2 if kind == FeatureType.BOSS else 3

    for k in sorted(range(len(features)), key=precedence, reverse=True):
        for i in features[k].face_ids:
            kinds[i], index[i] = features[k].kind, k
    return kinds, index
