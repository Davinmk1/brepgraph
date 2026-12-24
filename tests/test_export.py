import json

import build123d as bd
import numpy as np
import pytest
import trimesh

from brepgraph import (
    FeatureType,
    extract_brep_graph,
    load_npz,
    load_parquet,
    recognize_features,
    save_npz,
    save_parquet,
    save_webgl_json,
    tessellate,
)
from brepgraph.export import EDGE_FEATURE_NAMES, NODE_FEATURE_NAMES, edge_segments, to_arrays


@pytest.fixture(scope="module")
def sample():
    solid = bd.Box(40, 30, 20) - bd.Cylinder(5, 40)
    graph = extract_brep_graph(bd.chamfer(solid.edges().filter_by(bd.Axis.Z).sort_by(bd.Axis.X)[0], 3))
    return graph, recognize_features(graph)


def assert_same(a, b, keys):
    for k in keys:
        assert a[k].dtype == b[k].dtype, k
        assert np.array_equal(a[k], b[k]), k


def test_npz_round_trip(sample, tmp_path):
    graph, features = sample
    path = save_npz(graph, tmp_path / "part", features)
    assert path.name == "part.npz"
    data, expected = load_npz(path), to_arrays(graph, features)
    assert set(data) == set(expected)
    assert_same(data, expected, expected)

    n, e = graph.num_faces, graph.num_edges
    assert data["node_feat"].shape == (n, len(NODE_FEATURE_NAMES))
    assert data["uv_grids"].shape == (n, 8, 8, 7)
    assert data["edge_index"].shape == (2, 2 * e)
    assert data["edge_feat"].shape == (2 * e, len(EDGE_FEATURE_NAMES))
    assert data["edge_convexity"].shape == (2 * e,)
    assert all(np.isfinite(v).all() for v in data.values() if v.dtype.kind == "f")


def test_directed_edges_are_consistent(sample):
    graph, _ = sample
    a, e = to_arrays(graph), graph.num_edges
    names = list(EDGE_FEATURE_NAMES)
    assert np.array_equal(a["edge_index"][:, :e], a["edge_index"][::-1, e:])
    assert np.array_equal(a["edge_points"][:e], a["edge_points"][e:, ::-1])
    s, t = names.index("curvature_source"), names.index("curvature_target")
    assert np.array_equal(a["edge_feat"][:e, s], a["edge_feat"][e:, t])
    theta = a["edge_feat"][:, names.index("dihedral_rad")]
    assert np.allclose(np.sin(theta), a["edge_feat"][:, names.index("sin_dihedral")], atol=1e-6)


def test_node_features_match_graph(sample):
    graph, _ = sample
    feat, names = to_arrays(graph)["node_feat"], list(NODE_FEATURE_NAMES)
    assert np.array_equal(feat[:, :7].argmax(axis=1), [f.surface_type for f in graph.faces])
    assert np.allclose(feat[:, names.index("area")], [f.area for f in graph.faces])
    assert np.allclose(feat[:, names.index("radius")].max(), 5)


def test_parquet_round_trip_with_several_graphs(sample, tmp_path):
    graph, features = sample
    other = extract_brep_graph(bd.Cylinder(5, 10))
    save_parquet([graph, other], tmp_path, [features, recognize_features(other)])
    for k, (g, f) in enumerate([(graph, features), (other, [])]):
        data, expected = load_parquet(tmp_path, k), to_arrays(g, f)
        assert_same(data, expected, data)
        assert set(expected) - set(data) == {"node_feat_names", "edge_feat_names"}
    with pytest.raises(KeyError):
        load_parquet(tmp_path, 7)


def test_graph_without_edges_exports(tmp_path):
    graph = extract_brep_graph(bd.Sphere(5))
    data = load_npz(save_npz(graph, tmp_path / "sphere.npz"))
    assert data["edge_index"].shape == (2, 0)
    assert data["edge_feat"].shape == (0, len(EDGE_FEATURE_NAMES))
    save_parquet(graph, tmp_path)
    assert load_parquet(tmp_path)["edge_points"].shape == (0, 9, 3)


def test_tessellation_is_closed_and_oriented(sample):
    graph, _ = sample
    vertices, triangles, owner = tessellate(graph)
    assert set(owner) == set(range(graph.num_faces))
    mesh = trimesh.Trimesh(vertices, triangles, process=True)
    mesh.merge_vertices()
    assert mesh.is_watertight
    assert mesh.volume == pytest.approx(graph.volume, rel=5e-3)


def test_edge_segments_cover_edge_lengths(sample):
    graph, _ = sample
    vertices, triangles, owner = tessellate(graph)
    for e, seg in zip(graph.edges, edge_segments(graph, vertices, triangles, owner), strict=True):
        length = np.linalg.norm(vertices[seg[:, 0]] - vertices[seg[:, 1]], axis=1).sum()
        assert length == pytest.approx(e.length, rel=5e-3)


@pytest.mark.parametrize("scalar", ["feature_type", "feature_id", "surface_type"])
def test_webgl_json(sample, tmp_path, scalar):
    graph, features = sample
    path = save_webgl_json(graph, tmp_path / "part.json", features, scalar, meta={"source": "test"})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert {"vertices", "faces", "face_scalar", "meta"} <= set(data)
    assert len(data["face_scalar"]) == len(data["faces"]) == data["meta"]["num_triangles"]
    assert np.max(data["faces"]) < len(data["vertices"])
    assert {str(v) for v in data["face_scalar"]} <= set(data["meta"]["scalar_legend"])
    assert data["meta"]["source"] == "test"
    if scalar == "feature_type":
        assert {FeatureType.THROUGH_HOLE, FeatureType.CHAMFER} <= set(data["face_scalar"])


def test_webgl_argument_errors(sample, tmp_path):
    graph, features = sample
    with pytest.raises(ValueError, match="needs features"):
        save_webgl_json(graph, tmp_path / "x.json")
    with pytest.raises(ValueError, match="unknown scalar"):
        save_webgl_json(graph, tmp_path / "x.json", features, "nope")
