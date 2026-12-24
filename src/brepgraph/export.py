"""Export of graphs to NumPy, Parquet and WebGL JSON."""

from __future__ import annotations

import json
from collections.abc import Sequence
from itertools import combinations
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from nanocct.BRep import BRep_Builder, BRep_Tool
from nanocct.BRepMesh import BRepMesh_IncrementalMesh
from nanocct.TopAbs import TopAbs_Orientation
from nanocct.TopLoc import TopLoc_Location
from nanocct.TopoDS import TopoDS_Compound
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .extractor import EDGE_SAMPLES, BRepGraph, Convexity, CurveType, SurfaceType
from .features import FeatureType, MachiningFeature, label_faces

NODE_FEATURE_NAMES: tuple[str, ...] = (
    *(f"is_{s.name.lower()}" for s in SurfaceType),
    "area",
    *(f"centroid_{c}" for c in "xyz"),
    *(f"bbox_min_{c}" for c in "xyz"),
    *(f"bbox_max_{c}" for c in "xyz"),
    *(f"normal_{c}" for c in "xyz"),
    *(f"axis_{c}" for c in "xyz"),
    "radius",
    "minor_radius",
    "semi_angle",
    "radial_sign",
)
"""Columns of ``node_feat``. Undefined analytic parameters are zero."""

EDGE_FEATURE_NAMES: tuple[str, ...] = (
    *(f"is_{c.name.lower()}" for c in CurveType),
    "length",
    *(f"midpoint_{c}" for c in "xyz"),
    "dihedral_rad",
    "sin_dihedral",
    "cos_dihedral",
    "curvature_source",
    "curvature_target",
)
"""Columns of ``edge_feat``."""


def node_features(graph: BRepGraph) -> np.ndarray:
    """``(F, len(NODE_FEATURE_NAMES))`` float32 matrix."""
    zero = np.zeros(3)
    rows = []
    for f in graph.faces:
        rows.append(
            np.concatenate(
                [
                    np.eye(len(SurfaceType))[f.surface_type],
                    [f.area],
                    f.centroid,
                    f.bbox.ravel(),
                    zero if f.normal is None else f.normal,
                    zero if f.axis_direction is None else f.axis_direction,
                    [f.radius or 0.0, f.minor_radius or 0.0, f.semi_angle or 0.0, f.radial_sign],
                ]
            )
        )
    return np.array(rows, dtype=np.float32)


def edge_features(graph: BRepGraph) -> np.ndarray:
    """``(2E, len(EDGE_FEATURE_NAMES))`` float32 matrix aligned with ``graph.edge_index()``."""
    forward, backward = [], []
    for e in graph.edges:
        common = np.concatenate(
            [
                np.eye(len(CurveType))[e.curve_type],
                [e.length],
                e.midpoint,
                [e.dihedral_rad, np.sin(e.dihedral_rad), np.cos(e.dihedral_rad)],
            ]
        )
        forward.append(np.concatenate([common, e.curvature]))
        backward.append(np.concatenate([common, e.curvature[::-1]]))
    return np.array(forward + backward, dtype=np.float32).reshape(-1, len(EDGE_FEATURE_NAMES))


def to_arrays(graph: BRepGraph, features: list[MachiningFeature] | None = None) -> dict[str, np.ndarray]:
    """Arrays written by :func:`save_npz`."""
    convexity = np.array([e.convexity for e in graph.edges], dtype=np.int64)
    points = np.array([e.points for e in graph.edges], dtype=np.float32)
    if not graph.edges:
        points = np.zeros((0, EDGE_SAMPLES, 3), dtype=np.float32)
    arrays = {
        "node_feat": node_features(graph),
        "uv_grids": graph.uv_grids.astype(np.float32),
        "edge_index": graph.edge_index(),
        "edge_feat": edge_features(graph),
        "edge_convexity": np.concatenate([convexity, convexity]),
        "edge_points": np.concatenate([points, points[:, ::-1]]),
        "node_feat_names": np.array(NODE_FEATURE_NAMES),
        "edge_feat_names": np.array(EDGE_FEATURE_NAMES),
    }
    if features is not None:
        arrays["face_feature_type"], arrays["face_feature_index"] = label_faces(graph, features)
    return arrays


def save_npz(
    graph: BRepGraph, path: str | PathLike[str], features: list[MachiningFeature] | None = None
) -> Path:
    """Write a compressed ``.npz``. Per-face labels are added if ``features`` is given."""
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_name(path.name + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **to_arrays(graph, features))
    return path


def load_npz(path: str | PathLike[str]) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def _fixed_list(values: np.ndarray) -> pa.Array:
    flat = values.reshape(len(values), -1) if len(values) else values.reshape(0, int(np.prod(values.shape[1:])))
    return pa.FixedSizeListArray.from_arrays(pa.array(flat.ravel()), flat.shape[1])


def save_parquet(
    graphs: BRepGraph | Sequence[BRepGraph],
    directory: str | PathLike[str],
    features: Sequence[list[MachiningFeature]] | None = None,
) -> tuple[Path, Path]:
    """Write ``faces.parquet`` and ``edges.parquet`` for one or more graphs.

    Rows carry a ``graph_id``. Face and edge indices are local to their graph. ``edges`` holds
    both directions of every adjacency. All graphs must share one UV-grid size.
    """
    if isinstance(graphs, BRepGraph):
        graphs = [graphs]
        features = None if features is None else [features]  # type: ignore[list-item]
    if len({g.uv_grids.shape[1:] for g in graphs}) != 1:
        raise ValueError("all graphs must share one uv_grid_size")
    face_tables, edge_tables = [], []
    for k, graph in enumerate(graphs):
        a = to_arrays(graph, None if features is None else features[k])
        faces: dict[str, Any] = {
            "graph_id": np.full(graph.num_faces, k, dtype=np.int64),
            "graph_name": [graph.name] * graph.num_faces,
            "face_id": np.arange(graph.num_faces, dtype=np.int64),
            "surface_type": [f.surface_type.name for f in graph.faces],
            "node_feat": _fixed_list(a["node_feat"]),
            "uv_grid": _fixed_list(a["uv_grids"]),
        }
        if features is not None:
            faces["feature_type"] = a["face_feature_type"]
            faces["feature_index"] = a["face_feature_index"]
        face_tables.append(pa.table(faces))
        edge_tables.append(
            pa.table(
                {
                    "graph_id": np.full(2 * graph.num_edges, k, dtype=np.int64),
                    "source": a["edge_index"][0],
                    "target": a["edge_index"][1],
                    "curve_type": pa.array([e.curve_type.name for e in graph.edges] * 2, pa.string()),
                    "convexity": pa.array([e.convexity.name for e in graph.edges] * 2, pa.string()),
                    "edge_feat": _fixed_list(a["edge_feat"]),
                    "edge_points": _fixed_list(a["edge_points"]),
                }
            )
        )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    grid_shape = json.dumps(list(graphs[0].uv_grids.shape[1:]))
    face_meta = {"uv_grid_shape": grid_shape, "node_feat_names": json.dumps(NODE_FEATURE_NAMES)}
    edge_meta = {"edge_feat_names": json.dumps(EDGE_FEATURE_NAMES)}
    paths = directory / "faces.parquet", directory / "edges.parquet"
    pq.write_table(pa.concat_tables(face_tables).replace_schema_metadata(face_meta), paths[0], compression="zstd")
    pq.write_table(pa.concat_tables(edge_tables).replace_schema_metadata(edge_meta), paths[1], compression="zstd")
    return paths


def load_parquet(directory: str | PathLike[str], graph_id: int = 0) -> dict[str, np.ndarray]:
    """Read one graph back into the array layout of :func:`load_npz`."""
    directory = Path(directory)
    selection = [("graph_id", "==", graph_id)]
    faces = pq.read_table(directory / "faces.parquet", filters=selection)
    edges = pq.read_table(directory / "edges.parquet", filters=selection)
    if faces.num_rows == 0:
        raise KeyError(f"graph_id {graph_id} not found")

    def matrix(table: pa.Table, column: str) -> np.ndarray:
        width = table.schema.field(column).type.list_size
        values = table[column].combine_chunks().flatten().to_numpy(zero_copy_only=False)
        return values.reshape(-1, width)

    shape = json.loads(faces.schema.metadata[b"uv_grid_shape"])
    arrays = {
        "node_feat": matrix(faces, "node_feat"),
        "uv_grids": matrix(faces, "uv_grid").reshape(-1, *shape),
        "edge_index": np.stack([edges["source"].to_numpy(), edges["target"].to_numpy()]),
        "edge_feat": matrix(edges, "edge_feat"),
        "edge_convexity": np.array([Convexity[c] for c in edges["convexity"].to_pylist()], dtype=np.int64),
        "edge_points": matrix(edges, "edge_points").reshape(edges.num_rows, EDGE_SAMPLES, 3),
    }
    if "feature_type" in faces.column_names:
        arrays["face_feature_type"] = faces["feature_type"].to_numpy()
        arrays["face_feature_index"] = faces["feature_index"].to_numpy()
    return arrays


def tessellate(
    graph: BRepGraph, linear_deflection: float | None = None, angular_deflection: float = 0.2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangulate the shape as ``(vertices, triangles, face_id_per_triangle)``.

    Triangles are wound counter-clockwise seen from outside. Vertices are not shared between
    B-Rep faces, which keeps shading discontinuous across sharp edges.
    """
    if not graph.topods_faces:
        raise ValueError("graph holds no kernel geometry")
    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for face in graph.topods_faces:
        builder.Add(compound, face)
    BRepMesh_IncrementalMesh(compound, linear_deflection or 1e-3 * graph.diagonal, False, angular_deflection)
    vertices, triangles, owner = [], [], []
    offset = 0
    for index, face in enumerate(graph.topods_faces):
        location = TopLoc_Location()
        mesh = BRep_Tool.Triangulation_s(face, location)
        if mesh is None:
            raise RuntimeError(f"face {index} could not be triangulated")
        transform = location.Transformation()
        for k in range(1, mesh.NbNodes() + 1):
            p = mesh.Node(k).Transformed(transform)
            vertices.append((p.X(), p.Y(), p.Z()))
        reverse = face.Orientation() == TopAbs_Orientation.TopAbs_REVERSED
        for k in range(1, mesh.NbTriangles() + 1):
            t = mesh.Triangle(k)
            a, b, c = (t.Value(i) - 1 + offset for i in (1, 2, 3))
            triangles.append((a, c, b) if reverse else (a, b, c))
            owner.append(index)
        offset += mesh.NbNodes()
    return np.array(vertices), np.array(triangles, dtype=np.int64), np.array(owner, dtype=np.int64)


def edge_segments(
    graph: BRepGraph, vertices: np.ndarray, triangles: np.ndarray, owner: np.ndarray
) -> list[np.ndarray]:
    """Mesh segments ``(S, 2)`` of vertex indices along each adjacency edge of ``graph``.

    A triangle side used once within its B-Rep face lies on the face boundary. Two faces share a
    B-Rep edge where such sides coincide in space.
    """
    pairs = cKDTree(vertices).query_pairs(1e-7 * graph.diagonal, output_type="ndarray")
    links = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(vertices),) * 2)
    weld = connected_components(links, directed=False)[1]
    sides = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    unique, first, count = np.unique(sides, axis=0, return_index=True, return_counts=True)
    boundary = unique[count == 1]
    faces = np.tile(owner, 3)[first[count == 1]]
    shared: dict[tuple[int, int], list[int]] = {}
    for k, (a, b) in enumerate(np.sort(weld[boundary], axis=1).tolist()):
        shared.setdefault((a, b), []).append(k)
    out: list[list[np.ndarray]] = [[] for _ in graph.edges]
    for members in shared.values():
        for i, j in combinations(members, 2):
            if faces[i] == faces[j]:
                continue
            candidates = graph.edges_between(int(faces[i]), int(faces[j]))
            if not candidates:
                continue
            middle = vertices[boundary[i]].mean(axis=0)
            best = min(candidates, key=lambda e: _polyline_distance(middle, e.points))
            out[best.index].append(boundary[i])
    return [np.array(s, dtype=np.int64).reshape(-1, 2) for s in out]


def _polyline_distance(p: np.ndarray, line: np.ndarray) -> float:
    a, d = line[:-1], np.diff(line, axis=0)
    t = np.clip(np.einsum("ij,ij->i", p - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-30), 0, 1)
    return float(np.linalg.norm(a + t[:, None] * d - p, axis=1).min())


def webgl_payload(
    graph: BRepGraph,
    features: list[MachiningFeature] | None = None,
    scalar: str = "feature_type",
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dictionary written by :func:`save_webgl_json`.

    ``edges[k].segments`` holds index pairs into ``vertices``.

    ``scalar`` selects the per-triangle value: ``feature_type`` (0 = unassigned, otherwise
    :class:`FeatureType`), ``feature_id`` (-1 = unassigned) or ``surface_type``.
    """
    vertices, triangles, owner = tessellate(graph)
    segments = edge_segments(graph, vertices, triangles, owner)
    if scalar == "surface_type":
        per_face = np.array([f.surface_type for f in graph.faces], dtype=np.int64)
        legend = {str(int(s)): s.name for s in SurfaceType}
    elif scalar in ("feature_type", "feature_id"):
        if features is None:
            raise ValueError(f"scalar={scalar!r} needs features")
        kinds, index = label_faces(graph, features)
        if scalar == "feature_type":
            per_face = kinds
            legend = {"0": "UNASSIGNED"} | {str(int(k)): k.name for k in FeatureType}
        else:
            per_face = index
            legend = {"-1": "UNASSIGNED"} | {str(k): f.kind.name for k, f in enumerate(features)}
    else:
        raise ValueError(f"unknown scalar {scalar!r}")
    return {
        "vertices": np.round(vertices, 4).tolist(),
        "faces": triangles.tolist(),
        "face_scalar": per_face[owner].tolist(),
        "scalar_name": scalar,
        "face_id": owner.tolist(),
        "edges": [
            {
                "segments": s.tolist(),
                "convexity": e.convexity.name,
                "dihedral_deg": round(e.dihedral_deg, 4),
                "faces": [e.source, e.target],
            }
            for e, s in zip(graph.edges, segments, strict=True)
        ],
        "features": [f.to_dict() for f in features or []],
        "meta": {
            "name": graph.name,
            "num_brep_faces": graph.num_faces,
            "num_brep_edges": graph.num_edges,
            "num_vertices": len(vertices),
            "num_triangles": len(triangles),
            "surface_types": graph.surface_counts(),
            "convexity": graph.convexity_counts(),
            "scalar_legend": legend,
            **(meta or {}),
        },
    }


def save_webgl_json(
    graph: BRepGraph,
    path: str | PathLike[str],
    features: list[MachiningFeature] | None = None,
    scalar: str = "feature_type",
    meta: dict[str, Any] | None = None,
) -> Path:
    """Write a JSON mesh with ``vertices``, ``faces``, ``face_scalar`` and ``meta``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = webgl_payload(graph, features, scalar, meta)
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return path
