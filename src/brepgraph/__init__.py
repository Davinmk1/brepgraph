"""Attributed adjacency graphs, UV-grids and machining features from OpenCASCADE B-Reps."""

from .export import load_npz, load_parquet, save_npz, save_parquet, save_webgl_json, tessellate
from .extractor import (
    AdjacencyEdge,
    BRepGraph,
    Convexity,
    CurveType,
    FaceNode,
    SurfaceType,
    extract_brep_graph,
)
from .features import FeatureType, MachiningFeature, label_faces, recognize_features

__version__ = "0.1.0"

__all__ = [
    "AdjacencyEdge",
    "BRepGraph",
    "Convexity",
    "CurveType",
    "FaceNode",
    "FeatureType",
    "MachiningFeature",
    "SurfaceType",
    "extract_brep_graph",
    "label_faces",
    "load_npz",
    "load_parquet",
    "recognize_features",
    "save_npz",
    "save_parquet",
    "save_webgl_json",
    "tessellate",
]
