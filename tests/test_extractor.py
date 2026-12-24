import math

import build123d as bd
import numpy as np
import pytest

from brepgraph import Convexity, CurveType, SurfaceType, extract_brep_graph

EXACT = 1e-9


def box():
    return bd.Box(40, 30, 20)


def l_bracket():
    return bd.Box(40, 20, 5) + bd.Pos(-17.5, 0, 10) * bd.Box(5, 20, 25)


def vertical_edge(solid):
    return solid.edges().filter_by(bd.Axis.Z)[0]


def drilled():
    return box() - bd.Pos(3, 2, 0) * bd.Cylinder(5, 40)


SHAPES = {
    "box": box,
    "l_bracket": l_bracket,
    "drilled": drilled,
    "filleted": lambda: bd.fillet(box().edges(), 3),
    "crossing_bores": lambda: box() - bd.Cylinder(4, 40) - bd.Rot(90, 0, 0) * bd.Cylinder(6, 60),
    "cone": lambda: bd.Cone(5, 2, 10),
}


# ---- dihedral angle and convexity ----------------------------------------------------------------


def test_box_has_twelve_convex_right_angles():
    g = extract_brep_graph(box())
    assert (g.num_faces, g.num_edges, g.num_solids) == (6, 12, 1)
    assert g.convexity_counts()["CONVEX"] == 12
    for e in g.edges:
        assert e.dihedral_deg == pytest.approx(90.0, abs=EXACT)
        assert e.interior_angle_deg == pytest.approx(90.0, abs=EXACT)
        assert e.curve_type == CurveType.LINE


def test_l_bracket_inner_corner_is_concave_right_angle():
    g = extract_brep_graph(l_bracket())
    concave = [e for e in g.edges if e.convexity == Convexity.CONCAVE]
    assert len(concave) == 1
    assert concave[0].dihedral_deg == pytest.approx(-90.0, abs=EXACT)
    assert concave[0].interior_angle_deg == pytest.approx(270.0, abs=EXACT)
    assert concave[0].length == pytest.approx(20.0)
    assert np.allclose(concave[0].midpoint, [-15, 0, 2.5])
    assert all(e.dihedral_deg == pytest.approx(90.0, abs=EXACT) for e in g.edges if e is not concave[0])


def test_pocket_floor_and_corner_edges_are_concave():
    g = extract_brep_graph(box() - bd.Pos(0, 0, 6) * bd.Box(20, 10, 8))
    concave = [e for e in g.edges if e.convexity == Convexity.CONCAVE]
    assert len(concave) == 8
    assert all(e.dihedral_deg == pytest.approx(-90.0, abs=EXACT) for e in concave)


def test_hole_mouths_are_convex_right_angles():
    g = extract_brep_graph(drilled())
    circles = [e for e in g.edges if e.curve_type == CurveType.CIRCLE]
    assert len(circles) == 2
    for e in circles:
        assert e.convexity == Convexity.CONVEX
        assert np.allclose(np.degrees(e.dihedral_range_rad), 90.0, atol=EXACT)
        assert e.length == pytest.approx(10 * math.pi)
        plane = e.source if g.faces[e.source].surface_type == SurfaceType.PLANE else e.target
        assert e.loop_in(plane) == 1
    assert g.num_seam_edges == 1


def test_blind_hole_floor_is_concave():
    g = extract_brep_graph(box() - bd.Pos(0, 0, 5) * bd.Cylinder(4, 10.0))
    circles = {e.convexity: e for e in g.edges if e.curve_type == CurveType.CIRCLE}
    assert circles[Convexity.CONCAVE].dihedral_deg == pytest.approx(-90.0, abs=EXACT)
    assert circles[Convexity.CONVEX].dihedral_deg == pytest.approx(90.0, abs=EXACT)


def test_external_fillet_is_smooth_convex():
    solid = box()
    g = extract_brep_graph(bd.fillet(vertical_edge(solid), 3))
    smooth = [e for e in g.edges if e.convexity.is_smooth]
    assert len(smooth) == 2
    for e in smooth:
        assert e.convexity == Convexity.SMOOTH_CONVEX
        assert e.dihedral_deg == pytest.approx(0.0, abs=1e-6)
        assert sorted(e.curvature) == pytest.approx([0.0, 1 / 3], abs=1e-9)


def test_internal_fillet_is_smooth_concave():
    solid = l_bracket()
    inner = min(solid.edges(), key=lambda e: (e.center() - bd.Vector(-15, 0, 2.5)).length)
    g = extract_brep_graph(bd.fillet(inner, 4))
    smooth = [e for e in g.edges if e.convexity.is_smooth]
    assert [e.convexity for e in smooth] == [Convexity.SMOOTH_CONCAVE] * 2
    assert all(e.dihedral_deg == pytest.approx(0.0, abs=1e-6) for e in smooth)
    assert not any(e.convexity == Convexity.CONCAVE for e in g.edges)


def test_curvature_sign_change_is_tangent():
    """Two arcs of opposite curvature joined with a common tangent."""
    with bd.BuildPart() as part:
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                a = bd.CenterArc((0, 0), 10, 90, -45)
                m = a @ 1
                bd.CenterArc((2 * m.X, 2 * m.Y), 10, 225, 45)
                bd.Polyline((2 * m.X, 2 * m.Y - 10), (2 * m.X, -5), (0, -5), (0, 10))
            bd.make_face()
        bd.extrude(amount=8)
    g = extract_brep_graph(part.part)
    smooth = [e for e in g.edges if e.convexity.is_smooth and e.curve_type == CurveType.LINE and e.length < 8.1]
    inflection = [e for e in smooth if min(e.curvature) < -0.05 and max(e.curvature) > 0.05]
    assert len(inflection) == 1
    assert inflection[0].convexity == Convexity.TANGENT


def test_chamfer_edges_are_convex_45_degrees():
    solid = box()
    g = extract_brep_graph(bd.chamfer(vertical_edge(solid), 3))
    oblique = [e for e in g.edges if abs(e.dihedral_deg - 90) > 1]
    assert len(oblique) == 2
    for e in oblique:
        assert e.dihedral_deg == pytest.approx(45.0, abs=1e-6)
        assert e.convexity == Convexity.CONVEX


@pytest.mark.parametrize("sides", [3, 5, 6, 8])
def test_regular_prism_exterior_angles(sides):
    g = extract_brep_graph(bd.extrude(bd.RegularPolygon(10, sides), 20))
    walls = [e for e in g.edges if abs(e.points[0, 2] - e.points[-1, 2]) > 1]
    assert len(walls) == sides
    assert all(e.dihedral_deg == pytest.approx(360 / sides, abs=1e-6) for e in walls)


def test_varying_dihedral_range_against_closed_form():
    """Radial bore of radius r through a shaft of radius R: the angle varies along the edge.

    On the intersection curve the cosine of the deflection is ``-y^2 / (R r)``.
    """
    big, small = 10.0, 4.0
    g = extract_brep_graph(bd.Cylinder(big, 40) - bd.Rot(0, 90, 0) * bd.Cylinder(small, 40))
    curved = [e for e in g.edges if e.curve_type != CurveType.CIRCLE]
    assert curved
    for e in curved:
        cosine = -(e.points[1:-1, 1] ** 2) / (big * small)
        expected = np.append(np.arccos(cosine), np.arccos(-(e.midpoint[1] ** 2) / (big * small)))
        assert e.convexity == Convexity.CONVEX
        assert e.dihedral_range_rad == pytest.approx((expected.min(), expected.max()), abs=1e-4)


@pytest.mark.parametrize("name", SHAPES)
def test_rigid_motion_and_mirror_preserve_dihedrals(name, pose):
    solid = SHAPES[name]()
    reference = sorted(e.dihedral_deg for e in extract_brep_graph(solid).edges)
    for other in (solid.moved(pose[2]), bd.mirror(solid, about=bd.Plane.XY)):
        assert sorted(e.dihedral_deg for e in extract_brep_graph(other).edges) == pytest.approx(reference, abs=1e-5)


# ---- topology ------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", SHAPES)
def test_adjacency_is_symmetric(name):
    g = extract_brep_graph(SHAPES[name]())
    a = g.adjacency_matrix()
    assert np.array_equal(a, a.T)
    assert np.all(np.diag(a) == 0)
    assert a.sum() == 2 * g.num_edges
    index = g.edge_index()
    assert index.shape == (2, 2 * g.num_edges)
    assert {tuple(c) for c in index.T} == {tuple(c[::-1]) for c in index.T}
    assert g.num_boundary_edges == g.num_nonmanifold_edges == 0
    for e in g.edges:
        assert e.source < e.target
        assert e.other(e.source) == e.target


def test_disjoint_solids_are_not_connected():
    g = extract_brep_graph(bd.Compound(children=[box(), bd.Pos(100, 0, 0) * box()]))
    assert (g.num_solids, g.num_faces, g.num_edges) == (2, 12, 24)
    assert all(g.faces[e.source].solid_index == g.faces[e.target].solid_index for e in g.edges)


def test_nonmanifold_edge_pairs_faces_through_material():
    solid = bd.Box(20, 20, 20) - bd.Pos(5, 5, 5) * bd.Box(10, 10, 10) - bd.Pos(-5, -5, 5) * bd.Box(10, 10, 10)
    g = extract_brep_graph(solid)
    assert g.num_nonmanifold_edges == 1
    on_axis = [e for e in g.edges if np.allclose(e.midpoint, [0, 0, 5])]
    assert len(on_axis) == 2
    assert all(e.dihedral_deg == pytest.approx(90.0, abs=EXACT) for e in on_axis)


def test_open_shell_reports_boundary_edges():
    g = extract_brep_graph(bd.Shell(box().faces()[:5]))
    assert (g.num_solids, g.num_faces, g.num_edges, g.num_boundary_edges) == (0, 5, 8, 4)


# ---- face attributes -----------------------------------------------------------------------------


def test_analytic_parameters():
    g = extract_brep_graph(bd.Pos(1, 2, 3) * bd.Cone(8, 3, 10))
    cone = next(f for f in g.faces if f.surface_type == SurfaceType.CONE)
    assert cone.semi_angle == pytest.approx(math.atan2(5, 10))
    assert np.allclose(cone.axis_direction, [0, 0, -1])
    assert np.allclose(cone.axis_origin, [1, 2, 3 + 5 + 3 / 0.5])
    assert cone.radial_sign == 1

    sphere = extract_brep_graph(bd.Pos(1, 2, 3) * bd.Sphere(5)).faces[0]
    assert (sphere.surface_type, sphere.radial_sign) == (SurfaceType.SPHERE, 1)
    assert sphere.radius == pytest.approx(5)
    assert sphere.area == pytest.approx(100 * math.pi)
    assert np.allclose(sphere.bbox, [[-4, -3, -2], [6, 7, 8]], atol=1e-6)

    torus = extract_brep_graph(bd.Torus(10, 2)).faces[0]
    assert (torus.surface_type, torus.radial_sign) == (SurfaceType.TORUS, 1)
    assert (torus.radius, torus.minor_radius) == pytest.approx((10, 2))

    hole = next(f for f in extract_brep_graph(drilled()).faces if f.surface_type == SurfaceType.CYLINDER)
    assert (hole.radius, hole.radial_sign) == (pytest.approx(5), -1)
    assert np.allclose(np.cross(hole.axis_direction, [0, 0, 1]), 0)
    assert hole.area == pytest.approx(2 * math.pi * 5 * 20)
    assert np.allclose(hole.centroid, [3, 2, 0], atol=1e-9)


def test_plane_normals_point_outwards():
    g = extract_brep_graph(box())
    for f in g.faces:
        assert f.normal @ f.centroid > 0
        assert np.linalg.norm(f.normal) == pytest.approx(1)


# ---- UV grids ------------------------------------------------------------------------------------


@pytest.mark.parametrize("size", [2, 8, (5, 9)])
def test_uv_grid_shape(size):
    g = extract_brep_graph(drilled(), size)
    u, v = (size, size) if isinstance(size, int) else size
    assert g.uv_grids.shape == (7, u, v, 7)


@pytest.mark.parametrize(
    "shape",
    [drilled, SHAPES["filleted"], lambda: bd.Cone(5, 0, 10), lambda: bd.Sphere(5), lambda: bd.Torus(10, 2)],
)
def test_uv_normals_are_unit_length(shape):
    grids = extract_brep_graph(shape()).uv_grids
    assert np.allclose(np.linalg.norm(grids[..., 3:6], axis=-1), 1.0, atol=1e-12)
    assert set(np.unique(grids[..., 6])) <= {0.0, 1.0}


def test_sphere_grid_matches_closed_form_including_poles():
    grid = extract_brep_graph(bd.Pos(1, 2, 3) * bd.Sphere(5), 9).uv_grids[0]
    radial = (grid[..., :3] - [1, 2, 3]) / 5
    assert np.allclose(np.linalg.norm(radial, axis=-1), 1)
    assert np.allclose(grid[..., 3:6], radial, atol=1e-12)


def test_cone_apex_normal_is_the_ruling_limit():
    g = extract_brep_graph(bd.Cone(5, 0, 10), 8)
    k = next(f.index for f in g.faces if f.surface_type == SurfaceType.CONE)
    assert np.allclose(np.ptp(g.uv_grids[k, :, :, 3:6], axis=1), 0, atol=1e-9)


def test_hole_wall_normals_point_to_the_axis():
    g = extract_brep_graph(drilled())
    k = next(f.index for f in g.faces if f.surface_type == SurfaceType.CYLINDER)
    points, normals = g.uv_grids[k, ..., :3], g.uv_grids[k, ..., 3:6]
    expected = np.stack([3 - points[..., 0], 2 - points[..., 1], np.zeros(points.shape[:2])], axis=-1) / 5
    assert np.allclose(normals, expected, atol=1e-12)


def test_trim_mask_matches_hole_geometry():
    """The mask on a perforated plane equals the analytic point-in-hole test at every sample."""
    holes = [(-10.0, 5.0, 4.0), (9.0, -6.0, 6.0)]
    solid = box()
    for x, y, r in holes:
        solid -= bd.Pos(x, y, 0) * bd.Cylinder(r, 40)
    g = extract_brep_graph(solid, 41)
    top = next(f.index for f in g.faces if f.normal is not None and f.normal[2] > 0.5)
    points, mask = g.uv_grids[top, ..., :3], g.uv_grids[top, ..., 6]
    clearance = np.min([np.hypot(points[..., 0] - x, points[..., 1] - y) - r for x, y, r in holes], axis=0)
    decided = np.abs(clearance) > 1e-6
    assert np.array_equal(mask[decided] == 1, clearance[decided] > 0)
    assert (mask == 0).sum() > 50
    assert (mask == 1).sum() > 1000
    solid_faces = [f.index for f in g.faces if f.index != top and f.normal is not None and abs(f.normal[2]) < 0.5]
    assert np.all(g.uv_grids[solid_faces, ..., 6] == 1)


def test_trim_mask_on_nonrectangular_outer_loop():
    g = extract_brep_graph(bd.Cylinder(10, 5), 33)
    top = next(f.index for f in g.faces if f.normal is not None and f.normal[2] > 0.5)
    radius = np.hypot(*np.moveaxis(g.uv_grids[top, ..., :2], -1, 0))
    decided = np.abs(radius - 10) > 1e-6
    assert np.array_equal(g.uv_grids[top, ..., 6][decided] == 1, radius[decided] < 10)


# ---- input handling ------------------------------------------------------------------------------


def test_step_round_trip_preserves_graph(tmp_path):
    solid = SHAPES["filleted"]() - bd.Cylinder(4, 40)
    path = tmp_path / "part.step"
    bd.export_step(solid, path)
    a, b = extract_brep_graph(solid), extract_brep_graph(path)
    assert b.name == "part"
    assert (a.num_faces, a.num_edges) == (b.num_faces, b.num_edges)
    assert a.convexity_counts() == b.convexity_counts()
    assert a.surface_counts() == b.surface_counts()
    assert b.volume == pytest.approx(a.volume, rel=1e-9)
    assert sum(f.area for f in b.faces) == pytest.approx(sum(f.area for f in a.faces), rel=1e-9)


def test_invalid_inputs(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_brep_graph(tmp_path / "missing.step")
    with pytest.raises(TypeError):
        extract_brep_graph(42)
    with pytest.raises(ValueError, match="uv_grid_size"):
        extract_brep_graph(box(), 1)
    with pytest.raises(ValueError, match="no faces"):
        extract_brep_graph(bd.Edge.make_line((0, 0, 0), (1, 0, 0)))
