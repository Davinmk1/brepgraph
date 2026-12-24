"""Attributed adjacency graph (AAG) extraction from OpenCASCADE boundary representations.

Conventions
-----------
* Face normals are *outward*: they point away from the material.
* A coedge is an edge as traversed by one of its faces, with the face interior on the left when
  viewed against the outward normal.
* The dihedral value is the signed *deflection* of the outward normal across an edge, in
  ``(-pi, pi]``. With ``n1, n2`` the outward normals and ``t`` the unit coedge tangent in face 1::

      sin(theta) = (n1 x n2) . t        cos(theta) = n1 . n2

  ``theta > 0`` is convex, ``theta < 0`` concave and ``theta = 0`` tangent continuous. The
  interior (material) angle is ``pi - theta``. Exchanging the two faces reverses both the cross
  product and the coedge tangent, so the value is symmetric.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import IntEnum
from os import PathLike
from pathlib import Path
from typing import Any

import build123d as bd
import numpy as np
from nanocct.Bnd import Bnd_Box
from nanocct.BRep import BRep_Tool
from nanocct.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from nanocct.BRepBndLib import BRepBndLib
from nanocct.BRepGProp import BRepGProp
from nanocct.BRepTools import BRepTools
from nanocct.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from nanocct.GCPnts import GCPnts_AbscissaPoint
from nanocct.GeomAbs import GeomAbs_CurveType, GeomAbs_SurfaceType
from nanocct.gp import gp_Pnt, gp_Pnt2d, gp_Vec
from nanocct.GProp import GProp_GProps
from nanocct.TopAbs import TopAbs_Orientation, TopAbs_ShapeEnum, TopAbs_State
from nanocct.TopExp import TopExp_Explorer
from nanocct.TopoDS import Edge as _as_edge
from nanocct.TopoDS import Face as _as_face
from nanocct.TopoDS import Wire as _as_wire

EDGE_SAMPLES = 9
"""Points stored per B-Rep edge, uniform in curve parameter and including both end points."""


class SurfaceType(IntEnum):
    PLANE = 0
    CYLINDER = 1
    CONE = 2
    SPHERE = 3
    TORUS = 4
    BSPLINE = 5
    OTHER = 6


class CurveType(IntEnum):
    LINE = 0
    CIRCLE = 1
    ELLIPSE = 2
    BSPLINE = 3
    OTHER = 4


class Convexity(IntEnum):
    """Convexity of a face-face adjacency.

    ``CONVEX`` and ``CONCAVE`` are sharp edges. The remaining classes are tangent continuous
    within the angular tolerance and are separated by the sign of the normal curvature
    transverse to the edge: ``SMOOTH_CONVEX`` if the surface bends towards the material (a
    rounded outer edge), ``SMOOTH_CONCAVE`` if it bends away from it (a fillet in an inner
    corner), ``TANGENT`` if both sides are flat or the curvature changes sign.
    """

    CONVEX = 0
    CONCAVE = 1
    TANGENT = 2
    SMOOTH_CONVEX = 3
    SMOOTH_CONCAVE = 4

    @property
    def is_smooth(self) -> bool:
        return self >= Convexity.TANGENT

    @property
    def sign(self) -> int:
        """+1 convex, -1 concave, 0 neither."""
        return (1, -1, 0, 1, -1)[self]


_SURFACE_TYPES = {
    GeomAbs_SurfaceType.GeomAbs_Plane: SurfaceType.PLANE,
    GeomAbs_SurfaceType.GeomAbs_Cylinder: SurfaceType.CYLINDER,
    GeomAbs_SurfaceType.GeomAbs_Cone: SurfaceType.CONE,
    GeomAbs_SurfaceType.GeomAbs_Sphere: SurfaceType.SPHERE,
    GeomAbs_SurfaceType.GeomAbs_Torus: SurfaceType.TORUS,
    GeomAbs_SurfaceType.GeomAbs_BSplineSurface: SurfaceType.BSPLINE,
    GeomAbs_SurfaceType.GeomAbs_BezierSurface: SurfaceType.BSPLINE,
}
_CURVE_TYPES = {
    GeomAbs_CurveType.GeomAbs_Line: CurveType.LINE,
    GeomAbs_CurveType.GeomAbs_Circle: CurveType.CIRCLE,
    GeomAbs_CurveType.GeomAbs_Ellipse: CurveType.ELLIPSE,
    GeomAbs_CurveType.GeomAbs_BSplineCurve: CurveType.BSPLINE,
    GeomAbs_CurveType.GeomAbs_BezierCurve: CurveType.BSPLINE,
}


@dataclass(slots=True)
class FaceNode:
    """A B-Rep face. Analytic fields are ``None`` where the surface type does not define them."""

    index: int
    surface_type: SurfaceType
    area: float
    centroid: np.ndarray
    bbox: np.ndarray
    """``[[xmin, ymin, zmin], [xmax, ymax, zmax]]``."""
    uv_bounds: tuple[float, float, float, float]
    """``(u_min, u_max, v_min, v_max)`` of the trimmed face."""
    solid_index: int
    normal: np.ndarray | None = None
    """Outward normal (planes)."""
    axis_origin: np.ndarray | None = None
    """Point on the axis (cylinder), apex (cone) or centre (sphere, torus)."""
    axis_direction: np.ndarray | None = None
    """Unit axis. For cones it points from the apex towards increasing radius."""
    radius: float | None = None
    """Cylinder or sphere radius, torus major radius."""
    minor_radius: float | None = None
    semi_angle: float | None = None
    """Cone semi-angle in radians, in ``(0, pi/2)``."""
    radial_sign: int = 0
    """+1 if the outward normal points away from the axis (sphere: centre, torus: tube centre),
    -1 if it points towards it (holes, internal fillets), 0 if not applicable."""


@dataclass(slots=True)
class AdjacencyEdge:
    """One shared B-Rep edge between two distinct faces, stored once with ``source < target``."""

    index: int
    source: int
    target: int
    curve_type: CurveType
    length: float
    midpoint: np.ndarray
    """Point at half the arc length."""
    dihedral_rad: float
    """Signed normal deflection at the midpoint. See the module documentation."""
    dihedral_range_rad: tuple[float, float]
    """Minimum and maximum over the interior samples. Equal for edges of constant angle."""
    convexity: Convexity
    points: np.ndarray
    """``(EDGE_SAMPLES, 3)`` samples, ordered along the coedge of ``source``."""
    loops: tuple[int, int]
    """Loop index of the edge in ``source`` and ``target``. 0 is the outer loop."""
    curvature: tuple[float, float]
    """Normal curvature of ``source`` and ``target`` transverse to the edge at the midpoint,
    positive where the surface bends towards the material."""

    @property
    def dihedral_deg(self) -> float:
        return math.degrees(self.dihedral_rad)

    @property
    def interior_angle_deg(self) -> float:
        """Angle through the material: 90 on a box edge, 270 in a sharp inner corner."""
        return 180.0 - self.dihedral_deg

    def other(self, face: int) -> int:
        return self.target if face == self.source else self.source

    def loop_in(self, face: int) -> int:
        return self.loops[0] if face == self.source else self.loops[1]

    def curvature_in(self, face: int) -> float:
        return self.curvature[0] if face == self.source else self.curvature[1]

    def points_along(self, face: int) -> np.ndarray:
        """Samples ordered along the coedge of ``face``."""
        return self.points if face == self.source else self.points[::-1]


@dataclass
class BRepGraph:
    """Attributed adjacency graph of one shape."""

    faces: list[FaceNode]
    edges: list[AdjacencyEdge]
    uv_grids: np.ndarray
    """``(F, U, V, 7)`` float64: position (3), outward unit normal (3), trim mask (1)."""
    num_solids: int
    volume: float
    num_seam_edges: int = 0
    num_degenerate_edges: int = 0
    num_boundary_edges: int = 0
    """Edges used by a single face once. Zero for closed solids."""
    num_nonmanifold_edges: int = 0
    name: str = ""
    topods_faces: list[Any] = field(default_factory=list, repr=False)
    """Kernel face handles in node order, used for tessellation. Not serialised."""
    _incident: list[list[AdjacencyEdge]] | None = field(default=None, repr=False)

    @property
    def num_faces(self) -> int:
        return len(self.faces)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    @property
    def diagonal(self) -> float:
        """Diagonal of the axis-aligned bounding box of the shape."""
        boxes = np.array([f.bbox for f in self.faces])
        return float(np.linalg.norm(boxes[:, 1].max(axis=0) - boxes[:, 0].min(axis=0)))

    def incident(self, face: int) -> list[AdjacencyEdge]:
        """Adjacency edges bounding ``face``."""
        if self._incident is None:
            table: list[list[AdjacencyEdge]] = [[] for _ in self.faces]
            for e in self.edges:
                table[e.source].append(e)
                table[e.target].append(e)
            self._incident = table
        return self._incident[face]

    def neighbors(self, face: int) -> list[int]:
        return sorted({e.other(face) for e in self.incident(face)})

    def edges_between(self, a: int, b: int) -> list[AdjacencyEdge]:
        return [e for e in self.incident(a) if e.other(a) == b]

    def adjacency_matrix(self) -> np.ndarray:
        """Symmetric ``(F, F)`` matrix counting shared B-Rep edges."""
        a = np.zeros((self.num_faces, self.num_faces), dtype=np.int64)
        for e in self.edges:
            a[e.source, e.target] += 1
            a[e.target, e.source] += 1
        return a

    def edge_index(self) -> np.ndarray:
        """``(2, 2E)`` directed index. Columns ``k`` and ``k + E`` are the two directions."""
        pairs = np.array([(e.source, e.target) for e in self.edges], dtype=np.int64).reshape(-1, 2)
        return np.concatenate([pairs, pairs[:, ::-1]]).T

    def convexity_counts(self) -> dict[str, int]:
        counts = Counter(e.convexity for e in self.edges)
        return {c.name: counts.get(c, 0) for c in Convexity}

    def surface_counts(self) -> dict[str, int]:
        counts = Counter(f.surface_type for f in self.faces)
        return {s.name: counts.get(s, 0) for s in SurfaceType}


# ------------------------------------------------------------------------------------------------
# Kernel helpers


def _xyz(p: Any) -> np.ndarray:
    return np.array((p.X(), p.Y(), p.Z()))


def _explore(shape: Any, kind: TopAbs_ShapeEnum, avoid: TopAbs_ShapeEnum | None = None) -> Iterator[Any]:
    args = (shape, kind) if avoid is None else (shape, kind, avoid)
    explorer = TopExp_Explorer(*args)
    while explorer.More():
        yield explorer.Current()
        explorer.Next()


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


class _Surface:
    """Evaluator for one oriented face."""

    def __init__(self, topods: Any, flip: bool):
        self.topods = topods
        self.adaptor = BRepAdaptor_Surface(topods, True)
        reversed_ = topods.Orientation() == TopAbs_Orientation.TopAbs_REVERSED
        self.sign = -1.0 if reversed_ != flip else 1.0
        self.bounds = BRepTools.UVBounds_s(topods)
        self.type = _SURFACE_TYPES.get(self.adaptor.GetType(), SurfaceType.OTHER)
        self._p, self._du, self._dv = gp_Pnt(), gp_Vec(), gp_Vec()
        self._duu, self._dvv, self._duv = gp_Vec(), gp_Vec(), gp_Vec()

    def _raw(self, u: float, v: float) -> tuple[tuple[float, ...], tuple[float, ...], float]:
        p, a, b = self._p, self._du, self._dv
        self.adaptor.D1(u, v, p, a, b)
        ax, ay, az, bx, by, bz = a.X(), a.Y(), a.Z(), b.X(), b.Y(), b.Z()
        cx, cy, cz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
        norm = math.sqrt(cx * cx + cy * cy + cz * cz)
        scale = math.sqrt((ax * ax + ay * ay + az * az) * (bx * bx + by * by + bz * bz))
        quality = norm / scale if scale > 0 else 0.0
        if quality > 0:
            s = self.sign / norm
            return (p.X(), p.Y(), p.Z()), (cx * s, cy * s, cz * s), norm
        return (p.X(), p.Y(), p.Z()), (0.0, 0.0, 0.0), 0.0

    def evaluate(self, u: float, v: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Position and outward unit normal.

        At parametric singularities the cross product vanishes. A sphere pole uses the exact
        radial direction. Elsewhere (cone apex) the normal is the limit towards the centre of the
        parameter domain, which is exact on a cone because the normal is constant along a ruling.
        """
        point, normal, norm = self._raw(u, v)
        if norm > 1e-9:
            return point, normal
        if self.type == SurfaceType.SPHERE:
            sphere = self.adaptor.Sphere()
            radial = (np.array(point) - _xyz(sphere.Location())) / sphere.Radius()
            u_mid, v_mid = 0.5 * (self.bounds[0] + self.bounds[1]), 0.5 * (self.bounds[2] + self.bounds[3])
            p_mid, n_mid, _ = self._raw(u_mid, v_mid)
            side = np.dot(n_mid, np.array(p_mid) - _xyz(sphere.Location()))
            return point, tuple(radial if side > 0 else -radial)
        # Step along one parameter at a time. The other one identifies the ruling.
        u0, u1, v0, v1 = self.bounds
        for step in (1e-6, 1e-4, 1e-2):
            du, dv = step * (0.5 * (u0 + u1) - u), step * (0.5 * (v0 + v1) - v)
            for uu, vv in ((u, v + dv), (u + du, v), (u + du, v + dv)):
                _, normal, norm = self._raw(uu, vv)
                if norm > 1e-9:
                    return point, normal
        return point, normal

    def normal_curvature(self, u: float, v: float, direction: np.ndarray) -> float:
        """Normal curvature along a tangent direction, positive if bending towards the material."""
        self.adaptor.D2(u, v, self._p, self._du, self._dv, self._duu, self._dvv, self._duv)
        su, sv = _xyz(self._du), _xyz(self._dv)
        n = np.cross(su, sv)
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            return 0.0
        n *= self.sign / norm
        first = np.array([[su @ su, su @ sv], [su @ sv, sv @ sv]])
        a, b = np.linalg.solve(first, np.array([su @ direction, sv @ direction]))
        metric = first[0, 0] * a * a + 2 * first[0, 1] * a * b + first[1, 1] * b * b
        if metric < 1e-12:
            return 0.0
        second = (
            (_xyz(self._duu) @ n) * a * a
            + 2 * (_xyz(self._duv) @ n) * a * b
            + (_xyz(self._dvv) @ n) * b * b
        )
        return float(-second / metric)


def _uv_grid(surface: _Surface, size_u: int, size_v: int) -> np.ndarray:
    u0, u1, v0, v1 = surface.bounds
    classifier = BRepTopAdaptor_FClass2d(surface.topods, 1e-7)
    outside = TopAbs_State.TopAbs_OUT
    query = gp_Pnt2d()
    out = np.empty((size_u, size_v, 7))
    vs = np.linspace(v0, v1, size_v).tolist()
    for i, u in enumerate(np.linspace(u0, u1, size_u).tolist()):
        for j, v in enumerate(vs):
            point, normal = surface.evaluate(u, v)
            query.SetCoord(u, v)
            inside = classifier.Perform(query, True) != outside
            out[i, j] = (*point, *normal, 1.0 if inside else 0.0)
    return out


def _face_node(index: int, solid_index: int, surface: _Surface) -> FaceNode:
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(surface.topods, props)
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(surface.topods, box, False, False)
    box.SetGap(0.0)
    node = FaceNode(
        index=index,
        surface_type=surface.type,
        area=abs(props.Mass()),
        centroid=_xyz(props.CentreOfMass()),
        bbox=np.array([_xyz(box.CornerMin()), _xyz(box.CornerMax())]),
        uv_bounds=tuple(surface.bounds),
        solid_index=solid_index,
    )
    u0, u1, v0, v1 = surface.bounds
    point, normal = (np.array(x) for x in surface.evaluate(0.5 * (u0 + u1), 0.5 * (v0 + v1)))
    adaptor = surface.adaptor
    if surface.type == SurfaceType.PLANE:
        node.normal = normal
        node.axis_origin = _xyz(adaptor.Plane().Location())
    elif surface.type == SurfaceType.CYLINDER:
        cylinder = adaptor.Cylinder()
        node.axis_origin = _xyz(cylinder.Location())
        node.axis_direction = _xyz(cylinder.Axis().Direction())
        node.radius = cylinder.Radius()
    elif surface.type == SurfaceType.CONE:
        cone = adaptor.Cone()
        apex = _xyz(cone.Apex())
        axis = _xyz(cone.Axis().Direction())
        # Orient the axis from the apex into the nappe that carries the face.
        node.axis_direction = axis if (point - apex) @ axis >= 0 else -axis
        node.axis_origin = apex
        node.semi_angle = abs(cone.SemiAngle())
    elif surface.type == SurfaceType.SPHERE:
        sphere = adaptor.Sphere()
        node.axis_origin = _xyz(sphere.Location())
        node.radius = sphere.Radius()
        node.radial_sign = 1 if normal @ (point - node.axis_origin) > 0 else -1
    elif surface.type == SurfaceType.TORUS:
        torus = adaptor.Torus()
        node.axis_origin = _xyz(torus.Location())
        node.axis_direction = _xyz(torus.Axis().Direction())
        node.radius = torus.MajorRadius()
        node.minor_radius = torus.MinorRadius()
        offset = point - node.axis_origin
        radial = offset - (offset @ node.axis_direction) * node.axis_direction
        tube_centre = node.axis_origin + node.radius * _unit(radial)
        node.radial_sign = 1 if normal @ (point - tube_centre) > 0 else -1
    if surface.type in (SurfaceType.CYLINDER, SurfaceType.CONE):
        offset = point - node.axis_origin
        radial = offset - (offset @ node.axis_direction) * node.axis_direction
        node.radial_sign = 1 if normal @ radial > 0 else -1
    return node


@dataclass(slots=True)
class _Coedge:
    edge: Any
    face: int
    loop: int
    sign: float


def _pair_coedges(coedges: list[_Coedge], surfaces: list[_Surface]) -> list[tuple[_Coedge, _Coedge]]:
    """Pair coedges that bound the same wedge of material.

    A manifold edge has two coedges. Where more meet (solids touching along an edge), each
    forward coedge is paired with the reversed coedge reached first when rotating through the
    material.
    """
    if len(coedges) == 2:
        return [(coedges[0], coedges[1])]
    curve = BRepAdaptor_Curve(coedges[0].edge)
    t = 0.5 * (curve.FirstParameter() + curve.LastParameter())
    p, d = gp_Pnt(), gp_Vec()
    curve.D1(t, p, d)
    tangent = _unit(_xyz(d))
    into = []
    for c in coedges:
        uv = BRepAdaptor_Curve2d(c.edge, surfaces[c.face].topods).Value(t)
        normal = np.array(surfaces[c.face].evaluate(uv.X(), uv.Y())[1])
        into.append(np.cross(normal, c.sign * tangent))
    x, y = into[0], np.cross(tangent, into[0])
    phi = [math.atan2(b @ y, b @ x) for b in into]
    pairs = []
    free = [i for i, c in enumerate(coedges) if c.sign < 0]
    for i, c in enumerate(coedges):
        if c.sign > 0 and free:
            j = min(free, key=lambda k: (phi[i] - phi[k]) % (2 * math.pi))
            free.remove(j)
            pairs.append((c, coedges[j]))
    return pairs


def _adjacency(
    index: int, a: _Coedge, b: _Coedge, surfaces: list[_Surface], angular_tol: float, curvature_tol: float
) -> AdjacencyEdge:
    if a.face > b.face:
        a, b = b, a
    curve = BRepAdaptor_Curve(a.edge)
    t0, t1 = curve.FirstParameter(), curve.LastParameter()
    curve_type = _CURVE_TYPES.get(curve.GetType(), CurveType.OTHER)
    length = GCPnts_AbscissaPoint.Length_s(curve)
    if curve_type in (CurveType.LINE, CurveType.CIRCLE):
        t_mid = 0.5 * (t0 + t1)
    else:
        t_mid = GCPnts_AbscissaPoint(curve, 0.5 * length, t0).Parameter()

    sides = [(surfaces[c.face], BRepAdaptor_Curve2d(c.edge, surfaces[c.face].topods)) for c in (a, b)]
    p, d = gp_Pnt(), gp_Vec()

    def deflection(t: float) -> float:
        curve.D1(t, p, d)
        uv1, uv2 = (c2d.Value(t) for _, c2d in sides)
        ax, ay, az = sides[0][0].evaluate(uv1.X(), uv1.Y())[1]
        bx, by, bz = sides[1][0].evaluate(uv2.X(), uv2.Y())[1]
        sine = (ay * bz - az * by) * d.X() + (az * bx - ax * bz) * d.Y() + (ax * by - ay * bx) * d.Z()
        return math.atan2(a.sign * sine / d.Magnitude(), ax * bx + ay * by + az * bz)

    ts = np.linspace(t0, t1, EDGE_SAMPLES).tolist()
    points = np.array([_xyz(curve.Value(t)) for t in ts])
    midpoint = _xyz(curve.Value(t_mid))
    theta = deflection(t_mid)
    samples = [theta, *(deflection(t) for t in ts[1:-1])]

    curve.D1(t_mid, p, d)
    tangent = _unit(_xyz(d))
    curvature = []
    for surface, c2d in sides:
        uv = c2d.Value(t_mid)
        normal = np.array(surface.evaluate(uv.X(), uv.Y())[1])
        curvature.append(surface.normal_curvature(uv.X(), uv.Y(), np.cross(normal, tangent)))
    if max(abs(x) for x in samples) <= angular_tol:
        bend = sum((k > curvature_tol) - (k < -curvature_tol) for k in curvature)
        convexity = (
            Convexity.SMOOTH_CONVEX if bend > 0 else Convexity.SMOOTH_CONCAVE if bend < 0 else Convexity.TANGENT
        )
    else:
        convexity = Convexity.CONVEX if sum(samples) > 0 else Convexity.CONCAVE
    return AdjacencyEdge(
        index=index,
        source=a.face,
        target=b.face,
        curve_type=curve_type,
        length=length,
        midpoint=midpoint,
        dihedral_rad=theta,
        dihedral_range_rad=(min(samples), max(samples)),
        convexity=convexity,
        points=points if a.sign > 0 else points[::-1],
        loops=(a.loop, b.loop),
        curvature=(curvature[0], curvature[1]),
    )


def _load(shape_or_step_path: Any) -> tuple[Any, str]:
    if isinstance(shape_or_step_path, (str, PathLike)):
        path = Path(shape_or_step_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        return bd.import_step(path).wrapped, path.stem
    wrapped = getattr(shape_or_step_path, "wrapped", shape_or_step_path)
    if wrapped is None or not hasattr(wrapped, "ShapeType"):
        raise TypeError(f"expected a build123d Shape or a STEP path, got {type(shape_or_step_path).__name__}")
    return wrapped, getattr(shape_or_step_path, "label", "") or ""


def extract_brep_graph(
    shape_or_step_path: Any,
    uv_grid_size: int | tuple[int, int] = 8,
    *,
    angular_tol_deg: float = 0.5,
) -> BRepGraph:
    """Build the attributed adjacency graph of a shape or STEP file.

    Parameters
    ----------
    shape_or_step_path
        A ``build123d`` shape, a raw ``TopoDS_Shape`` or the path of a STEP file.
    uv_grid_size
        Samples per parametric direction, an integer or ``(U, V)``. Samples include the
        parameter bounds of the trimmed face.
    angular_tol_deg
        Largest normal deflection for which an edge counts as tangent continuous.
    """
    size_u, size_v = (uv_grid_size, uv_grid_size) if isinstance(uv_grid_size, int) else uv_grid_size
    if min(size_u, size_v) < 2:
        raise ValueError("uv_grid_size must be at least 2")
    shape, name = _load(shape_or_step_path)

    kinds = TopAbs_ShapeEnum
    bodies = list(_explore(shape, kinds.TopAbs_SOLID))
    num_solids = len(bodies)
    bodies += list(_explore(shape, kinds.TopAbs_SHELL, kinds.TopAbs_SOLID))
    bodies += list(_explore(shape, kinds.TopAbs_FACE, kinds.TopAbs_SHELL))

    surfaces: list[_Surface] = []
    nodes: list[FaceNode] = []
    grids: list[np.ndarray] = []
    pairs: list[tuple[_Coedge, _Coedge]] = []
    volume = 0.0
    seams = degenerate = boundary = nonmanifold = 0
    for body_index, body in enumerate(bodies):
        flip = False
        if body_index < num_solids:
            props = GProp_GProps()
            BRepGProp.VolumeProperties_s(body, props)
            flip = props.Mass() < 0  # inside-out solid
            volume += abs(props.Mass())
        table: dict[Any, list[_Coedge]] = {}
        for raw_face in _explore(body, kinds.TopAbs_FACE):
            surface = _Surface(_as_face(raw_face), flip)
            face_index = len(nodes)
            surfaces.append(surface)
            nodes.append(_face_node(face_index, body_index, surface))
            grids.append(_uv_grid(surface, size_u, size_v))
            outer = BRepTools.OuterWire_s(surface.topods)
            inner_count = 0
            for raw_wire in _explore(raw_face, kinds.TopAbs_WIRE):
                loop = 0
                if not raw_wire.IsSame(outer):
                    inner_count += 1
                    loop = inner_count
                for raw_edge in _explore(_as_wire(raw_wire), kinds.TopAbs_EDGE):
                    edge = _as_edge(raw_edge)
                    if BRep_Tool.Degenerated_s(edge):
                        degenerate += 1
                        continue
                    orientation = edge.Orientation()
                    if orientation == TopAbs_Orientation.TopAbs_FORWARD:
                        sign = 1.0
                    elif orientation == TopAbs_Orientation.TopAbs_REVERSED:
                        sign = -1.0
                    else:
                        continue
                    # Handle equality includes the orientation, so the key is normalised.
                    key = edge.Oriented(TopAbs_Orientation.TopAbs_FORWARD)
                    table.setdefault(key, []).append(_Coedge(edge, face_index, loop, -sign if flip else sign))
        for coedges in table.values():
            if len(coedges) == 1:
                boundary += 1
                continue
            nonmanifold += len(coedges) > 2
            for a, b in _pair_coedges(coedges, surfaces):
                if a.face == b.face:
                    seams += 1
                else:
                    pairs.append((a, b))
    if not nodes:
        raise ValueError("shape contains no faces")

    boxes = np.array([n.bbox for n in nodes])
    diagonal = float(np.linalg.norm(boxes[:, 1].max(axis=0) - boxes[:, 0].min(axis=0)))
    angular_tol = math.radians(angular_tol_deg)
    edges = [
        _adjacency(k, a, b, surfaces, angular_tol, 1e-3 / diagonal) for k, (a, b) in enumerate(pairs)
    ]
    return BRepGraph(
        faces=nodes,
        edges=edges,
        uv_grids=np.stack(grids),
        num_solids=num_solids,
        volume=volume,
        num_seam_edges=seams,
        num_degenerate_edges=degenerate,
        num_boundary_edges=boundary,
        num_nonmanifold_edges=nonmanifold,
        name=name,
        topods_faces=[s.topods for s in surfaces],
    )
