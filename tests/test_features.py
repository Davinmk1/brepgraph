import math

import build123d as bd
import numpy as np
import pytest
from parts import ALL_PARTS
from run_benchmarks import match, split_closed

from brepgraph import FeatureType, SurfaceType, extract_brep_graph, label_faces, recognize_features

F = FeatureType
BOTTOM = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


def block():
    return bd.Box(60, 40, 20)


def recognise(solid, **kwargs):
    return recognize_features(extract_brep_graph(solid), **kwargs)


def only(solid):
    features = recognise(solid)
    assert len(features) == 1, [f.kind.name for f in features]
    return features[0]


# ---- individual features -------------------------------------------------------------------------


def test_through_hole():
    f = only(block() - bd.Pos(5, 3, 0) * bd.Cylinder(4, 40))
    assert f.kind == F.THROUGH_HOLE
    assert (f.diameter, f.depth) == pytest.approx((8, 20))
    assert np.allclose(f.center, [5, 3, 0])
    assert np.allclose(np.abs(f.axis), [0, 0, 1])
    assert len(f.face_ids) == 1


def test_flat_blind_hole_axis_points_out_of_the_opening():
    f = only(block() - bd.Pos(0, 0, -10) * bd.Cylinder(4, 12, align=BOTTOM))
    assert f.kind == F.BLIND_HOLE
    assert (f.diameter, f.depth) == pytest.approx((8, 12))
    assert np.allclose(f.axis, [0, 0, -1])
    assert len(f.face_ids) == 2


def test_drill_point_is_excluded_from_depth():
    height = 4 / math.tan(math.radians(59))
    tool = bd.Cylinder(4, 20, align=BOTTOM) + bd.Pos(0, 0, -height) * bd.Cone(0, 4, height, align=BOTTOM)
    f = only(block() - bd.Pos(0, 0, -2) * tool)
    assert f.kind == F.BLIND_HOLE
    assert f.depth == pytest.approx(12)
    assert f.parameters["tip_angle_deg"] == pytest.approx(118)


def test_ball_end_hole_is_blind():
    f = only(block() - bd.Pos(0, 0, 0) * bd.Cylinder(4, 20, align=BOTTOM) - bd.Sphere(4))
    assert f.kind == F.BLIND_HOLE
    assert f.depth == pytest.approx(10)


@pytest.mark.parametrize("through", [True, False])
def test_counterbore(through):
    pilot = bd.Cylinder(3, 60) if through else bd.Pos(0, 0, -5) * bd.Cylinder(3, 30, align=BOTTOM)
    f = only(block() - pilot - bd.Pos(0, 0, 4) * bd.Cylinder(6, 10, align=BOTTOM))
    assert f.kind == F.COUNTERBORE
    assert f.parameters["through"] is through
    assert (f.diameter, f.depth) == pytest.approx((6, 20 if through else 15))
    assert f.parameters["counterbore_diameter"] == pytest.approx(12)
    assert f.parameters["counterbore_depth"] == pytest.approx(6)
    assert np.allclose(f.axis, [0, 0, 1])


@pytest.mark.parametrize("angle", [82, 90, 120])
def test_countersink(angle):
    height = 3 / math.tan(math.radians(angle / 2))
    f = only(block() - bd.Cylinder(3, 60) - bd.Pos(0, 0, 10 - height) * bd.Cone(3, 6, height, align=BOTTOM))
    assert f.kind == F.COUNTERSINK
    assert f.parameters["countersink_angle_deg"] == pytest.approx(angle)
    assert f.parameters["countersink_diameter"] == pytest.approx(12)
    assert f.depth == pytest.approx(20)


def test_internal_groove_is_not_a_counterbore():
    f = only(block() - bd.Cylinder(4, 60) - bd.Cylinder(7, 4))
    assert f.kind == F.THROUGH_HOLE
    assert f.diameter == pytest.approx(8)


def test_boss_with_and_without_base_fillet():
    solid = block() + bd.Pos(0, 0, 10) * bd.Cylinder(8, 15, align=BOTTOM)
    f = only(solid)
    assert f.kind == F.BOSS
    assert (f.diameter, f.parameters["height"]) == pytest.approx((16, 15))
    assert np.allclose(f.axis, [0, 0, 1])

    foot = [e for e in solid.edges().filter_by(bd.GeomType.CIRCLE) if abs(e.center().Z - 10) < 1e-6]
    features = {x.kind: x for x in recognise(bd.fillet(foot, 2))}
    assert set(features) == {F.BOSS, F.FILLET}
    assert features[F.BOSS].parameters["height"] == pytest.approx(15)
    assert features[F.FILLET].radius == pytest.approx(2)
    assert features[F.FILLET].parameters["convex"] is False


def test_boss_on_curved_base():
    f = only(bd.Cylinder(15, 60) + bd.Rot(0, 90, 0) * bd.Cylinder(6, 30, align=BOTTOM))
    assert f.kind == F.BOSS
    assert f.diameter == pytest.approx(12)


def test_all_edges_filleted():
    graph = extract_brep_graph(bd.fillet(block().edges(), 3))
    features = recognize_features(graph)
    assert [f.kind for f in features] == [F.FILLET] * 12
    assert all(f.radius == pytest.approx(3) and f.parameters["convex"] for f in features)
    kinds, _ = label_faces(graph, features)
    spheres = [f.index for f in graph.faces if f.surface_type == SurfaceType.SPHERE]
    assert len(spheres) == 8
    assert np.all(kinds[spheres] == F.FILLET)


def test_chamfers():
    solid = block()
    features = recognise(bd.chamfer(solid.faces().sort_by(bd.Axis.Z)[-1].edges(), 2))
    assert [f.kind for f in features] == [F.CHAMFER] * 4
    for f in features:
        assert f.parameters["setback"] == pytest.approx(2)
        assert f.parameters["angle_deg"] == pytest.approx(45)
        assert f.parameters["width"] == pytest.approx(2 * math.sqrt(2))


def test_asymmetric_and_conical_chamfers():
    solid = block()
    f = only(bd.chamfer(solid.edges().filter_by(bd.Axis.Z)[0], 3, 4))
    assert (f.parameters["setback"], f.parameters["setback_2"]) == pytest.approx((3, 4))

    f = only(bd.chamfer(bd.Cylinder(10, 30).edges().filter_by(bd.GeomType.CIRCLE)[0], 1.5))
    assert f.kind == F.CHAMFER
    assert f.parameters["setback"] == pytest.approx(1.5)


def test_pocket_slot_step():
    f = only(block() - bd.Pos(0, 0, 4) * bd.Box(30, 16, 10, align=BOTTOM))
    assert f.kind == F.POCKET
    assert [f.parameters[k] for k in ("length", "width", "depth")] == pytest.approx([30, 16, 6])
    assert np.allclose(f.center, [0, 0, 7])

    f = only(block() - bd.Pos(0, 0, 4) * bd.Box(80, 16, 10, align=BOTTOM))
    assert f.kind == F.SLOT
    assert [f.parameters[k] for k in ("length", "width", "depth")] == pytest.approx([60, 16, 6])

    f = only(block() - bd.Pos(30, 0, 4) * bd.Box(20, 80, 10, align=BOTTOM))
    assert f.kind == F.STEP
    assert [f.parameters[k] for k in ("width", "depth")] == pytest.approx([10, 6])


def test_through_window_and_obround_slots():
    f = only(block() - bd.Box(20, 10, 60))
    assert (f.kind, f.parameters["through"], f.depth) == (F.POCKET, True, pytest.approx(20))

    tool = bd.Box(20, 10, 60) + bd.Pos(10, 0, 0) * bd.Cylinder(5, 60) + bd.Pos(-10, 0, 0) * bd.Cylinder(5, 60)
    f = only(block() - tool)
    assert (f.kind, f.parameters["through"]) == (F.SLOT, True)
    assert [f.parameters[k] for k in ("length", "width", "depth")] == pytest.approx([30, 10, 20])

    f = only(block() - bd.Pos(0, 0, 34) * tool)
    assert (f.kind, f.parameters["through"], f.depth) == (F.SLOT, False, pytest.approx(6))


def test_pocket_with_filleted_corners_and_floor():
    """Suppressed blends must not disconnect the pocket or change its size."""
    solid = block() - bd.Pos(0, 0, 0) * bd.Box(30, 20, 20, align=BOTTOM)
    solid = bd.fillet([e for e in solid.edges().filter_by(bd.Axis.Z) if abs(e.center().X) < 20], 4)
    solid = bd.fillet([e for e in solid.edges() if abs(e.center().Z) < 1e-6 and abs(e.center().X) < 20], 2)
    features = recognise(solid)
    pocket = [f for f in features if f.kind == F.POCKET]
    assert len(pocket) == 1
    assert [pocket[0].parameters[k] for k in ("length", "width", "depth")] == pytest.approx([30, 20, 10])
    radii = sorted(f.radius for f in features if f.kind == F.FILLET)
    assert radii == pytest.approx([2.0] * 8 + [4.0] * 4)


@pytest.mark.parametrize(
    "solid",
    [
        lambda: block(),
        lambda: bd.Cylinder(10, 30),
        lambda: bd.Sphere(5),
        lambda: bd.Torus(10, 2),
        lambda: bd.extrude(bd.RegularPolygon(10, 6), 20),
        lambda: bd.extrude(bd.RegularPolygon(10, 8), 20),
        lambda: bd.Cone(10, 4, 20),
    ],
    ids=["block", "cylinder", "sphere", "torus", "hexagon", "octagon", "frustum"],
)
def test_plain_stock_has_no_features(solid):
    assert recognise(solid()) == []


# ---- split faces and invariance ------------------------------------------------------------------


def test_split_cylinder_is_one_hole():
    solid = split_closed(block() - bd.Cylinder(3, 60) - bd.Pos(0, 0, 4) * bd.Cylinder(6, 10, align=BOTTOM))
    graph = extract_brep_graph(solid)
    assert sum(f.surface_type == SurfaceType.CYLINDER for f in graph.faces) == 4
    features = recognize_features(graph)
    assert [f.kind for f in features] == [F.COUNTERBORE]
    assert len(features[0].face_ids) == 5


@pytest.mark.parametrize("split", [False, True])
def test_bore_interrupted_by_larger_bore_is_one_hole(split):
    solid = block() - bd.Rot(0, 90, 0) * bd.Cylinder(6, 80) - bd.Cylinder(3, 60)
    features = recognise(split_closed(solid) if split else solid)
    assert [f.kind for f in features] == [F.THROUGH_HOLE] * 2
    assert sorted((f.diameter, f.depth) for f in features) == [pytest.approx((6, 20)), pytest.approx((12, 60))]


def test_aligned_holes_in_separate_lugs_stay_separate():
    solid = block() - bd.Pos(0, 0, 0) * bd.Box(20, 60, 20, align=BOTTOM)
    solid -= bd.Pos(0, 0, 5) * bd.Rot(0, 90, 0) * bd.Cylinder(3, 80)
    kinds = [f.kind for f in recognise(solid)]
    assert kinds.count(F.THROUGH_HOLE) == 2


@pytest.fixture(scope="module", params=ALL_PARTS, ids=lambda p: p.__name__)
def part(request):
    return request.param()


@pytest.mark.parametrize("condition", ["identity", "rigid", "split"])
def test_benchmark_part_precision_and_recall(part, condition, pose):
    solid, truth = part.solid, part.truth
    if condition == "rigid":
        solid, truth = solid.moved(pose[2]), [t.transformed(*pose[:2]) for t in truth]
    elif condition == "split":
        solid = split_closed(solid)
    found = recognise(solid)
    pairs = match(truth, found)
    assert len(pairs) == len(truth), "recall"
    assert len(pairs) == len(found), "precision"
    for i, j in pairs:
        for key, value in truth[i].parameters.items():
            assert found[j].parameters[key] == pytest.approx(value, abs=1e-5), (found[j].kind.name, key)


# ---- interface -----------------------------------------------------------------------------------


def test_label_faces_partition():
    graph = extract_brep_graph(ALL_PARTS[-1]().solid)
    features = recognize_features(graph)
    kinds, index = label_faces(graph, features)
    assert np.array_equal(kinds == 0, index == -1)
    for face, k in enumerate(index):
        if k >= 0:
            assert face in features[k].face_ids
            assert kinds[face] == features[k].kind


def test_options_and_validation():
    solid = bd.fillet(block().edges().filter_by(bd.Axis.Z)[0], 5)
    assert recognise(solid, max_blend_ratio=0.01) == []
    with pytest.raises(ValueError, match="uv_grid_size"):
        recognize_features(extract_brep_graph(solid, 3))
