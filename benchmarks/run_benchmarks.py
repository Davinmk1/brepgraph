"""Feature recognition and extraction benchmark on fifteen parts with known features.

Each part is written to STEP and read back before extraction. Three conditions are scored:

``step``      the STEP round trip as is
``rigid``     the part under a random rotation and translation before export
``split``     every closed face divided in two before export, as many CAD systems write them

Usage::

    python benchmarks/run_benchmarks.py [--copy-to DIR]
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import build123d as bd
import numpy as np
from nanocct.ShapeUpgrade import ShapeUpgrade_ShapeDivideClosed
from parts import ALL_PARTS, Part, TrueFeature
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from brepgraph import (
    BRepGraph,
    Convexity,
    FeatureType,
    MachiningFeature,
    extract_brep_graph,
    recognize_features,
    save_webgl_json,
)

ROOT = Path(__file__).resolve().parent.parent
CATEGORIES: dict[str, tuple[FeatureType, ...]] = {
    "holes": (FeatureType.THROUGH_HOLE, FeatureType.BLIND_HOLE),
    "counterbores_countersinks": (FeatureType.COUNTERBORE, FeatureType.COUNTERSINK),
    "bosses": (FeatureType.BOSS,),
    "fillets": (FeatureType.FILLET,),
    "chamfers": (FeatureType.CHAMFER,),
    "pockets": (FeatureType.POCKET, FeatureType.SLOT, FeatureType.STEP),
}
CATEGORY_OF = {kind: name for name, kinds in CATEGORIES.items() for kind in kinds}
SHOWCASE = "fixture_base"
POSITION_TOL = 0.1
AXIS_TOL_DEG = 0.5


def match_cost(true: TrueFeature, found: MachiningFeature) -> float:
    """Centre distance if the pair is an admissible match, else infinity.

    The kinds must be equal, not only the categories. The centre of a blend lies on its face
    while the manifest stores the original edge, so the admissible distance grows with the size
    of the blend.
    """
    if true.kind != found.kind:
        return np.inf
    size = true.parameters.get("radius", true.parameters.get("setback"))
    distance = float(np.linalg.norm(true.center - found.center))
    if distance > (POSITION_TOL if size is None else 1.5 * size):
        return np.inf
    if true.axis is not None and found.axis is not None:
        sine = np.linalg.norm(np.cross(true.axis, found.axis))
        if sine > np.sin(np.radians(AXIS_TOL_DEG)):
            return np.inf
    return distance


def match(truth: list[TrueFeature], found: list[MachiningFeature]) -> list[tuple[int, int]]:
    """Optimal one-to-one assignment of admissible pairs."""
    if not truth or not found:
        return []
    cost = np.array([[match_cost(t, f) for f in found] for t in truth])
    big = 1e6
    rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, big))
    return [(int(i), int(j)) for i, j in zip(rows, cols, strict=True) if np.isfinite(cost[i, j])]


def scores(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def split_closed(shape: Any) -> Any:
    tool = ShapeUpgrade_ShapeDivideClosed(shape.wrapped)
    tool.Perform()
    return bd.Solid(next(iter(bd.Compound(tool.Result()).solids())).wrapped)


def random_pose(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, bd.Location]:
    rotation = Rotation.random(rng=rng)
    translation = rng.uniform(-200, 200, 3)
    x, y, z = rotation.as_matrix().T
    location = bd.Location(bd.Plane(origin=tuple(translation), x_dir=tuple(x), z_dir=tuple(z)))
    return np.column_stack([x, y, z]), translation, location


def evaluate(parts: list[Part], condition: str, work: Path) -> tuple[dict[str, Any], dict[str, BRepGraph], Any]:
    rng = np.random.default_rng(20261224)
    counts = {name: Counter() for name in CATEGORIES}
    errors: dict[str, list[float]] = defaultdict(list)
    graphs, features, per_part = {}, {}, []
    for part in parts:
        solid, truth = part.solid, part.truth
        if condition == "rigid":
            rotation, translation, location = random_pose(rng)
            solid = solid.moved(location)
            truth = [t.transformed(rotation, translation) for t in truth]
        elif condition == "split":
            solid = split_closed(solid)
        path = work / f"{part.name}_{condition}.step"
        bd.export_step(solid, path)
        graph = extract_brep_graph(path)
        found = recognize_features(graph)
        graph.name = part.name
        graphs[part.name], features[part.name] = graph, found
        pairs = match(truth, found)
        for i, j in pairs:
            counts[CATEGORY_OF[truth[i].kind]]["tp"] += 1
            for key, value in truth[i].parameters.items():
                errors[key].append(abs(found[j].parameters[key] - value))
        hit_true, hit_found = {i for i, _ in pairs}, {j for _, j in pairs}
        missed = [t.kind for i, t in enumerate(truth) if i not in hit_true]
        spurious = [f.kind for j, f in enumerate(found) if j not in hit_found]
        for kind in missed:
            counts[CATEGORY_OF[kind]]["fn"] += 1
        for kind in spurious:
            counts[CATEGORY_OF[kind]]["fp"] += 1
        per_part.append(
            {
                "part": part.name,
                "faces": graph.num_faces,
                "edges": graph.num_edges,
                "seam_edges": graph.num_seam_edges,
                "surface_types": graph.surface_counts(),
                "convexity": graph.convexity_counts(),
                "true_features": len(truth),
                "matched": len(pairs),
                "missed": [k.name for k in missed],
                "spurious": [k.name for k in spurious],
            }
        )
    total = sum(counts.values(), Counter())
    summary = {
        "categories": {n: scores(c["tp"], c["fp"], c["fn"]) for n, c in counts.items()},
        "overall": scores(total["tp"], total["fp"], total["fn"]),
        "parameter_abs_error": {
            k: {"n": len(v), "mean": float(np.mean(v)), "max": float(np.max(v))} for k, v in sorted(errors.items())
        },
        "parts": per_part,
    }
    return summary, graphs, features


def timed(function: Any, repeats: int) -> float:
    """Median wall time in seconds."""
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def throughput(parts: list[Part], work: Path) -> dict[str, Any]:
    shapes = [bd.import_step(work / f"{p.name}_step.step") for p in parts]
    graphs = [extract_brep_graph(s) for s in shapes]
    grids = {}
    for size in (4, 8, 16, 32):
        seconds = sum(timed(lambda s=s, n=size: extract_brep_graph(s, n), 3) for s in shapes)
        faces = sum(g.num_faces for g in graphs)
        grids[str(size)] = {
            "parts_per_second": len(shapes) / seconds,
            "faces_per_second": faces / seconds,
            "uv_samples_per_second": faces * size * size / seconds,
        }
    paths = [work / f"{p.name}_step.step" for p in parts]
    from_file = sum(timed(lambda p=p: extract_brep_graph(p), 3) for p in paths)
    recognition = sum(timed(lambda g=g: recognize_features(g), 5) for g in graphs)
    return {
        "extraction_by_uv_grid_size": grids,
        "extraction_including_step_read_parts_per_second": len(paths) / from_file,
        "recognition_parts_per_second": len(graphs) / recognition,
    }


def perforated_plate(n: int) -> Any:
    pitch = 10.0
    offsets = [(i - (n - 1) / 2) * pitch for i in range(n)]
    tools = [bd.Pos(x, y) * bd.Cylinder(3, 20) for x in offsets for y in offsets]
    return bd.Box(n * pitch + 10, n * pitch + 10, 8) - tools


def scaling() -> list[dict[str, Any]]:
    rows = []
    for n in (1, 2, 4, 8, 16):
        plate = perforated_plate(n)
        for size in (4, 8, 16, 32):
            graph = extract_brep_graph(plate, size)
            seconds = timed(lambda s=plate, k=size: extract_brep_graph(s, k), 3)
            rows.append({"faces": graph.num_faces, "edges": graph.num_edges, "uv_grid_size": size, "seconds": seconds})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--copy-to", type=Path, metavar="DIR", help="also copy brepgraph_aag.json into DIR")
    args = parser.parse_args()

    work = ROOT / "benchmarks" / "step"
    work.mkdir(exist_ok=True)
    parts = [build() for build in ALL_PARTS]
    conditions, graphs, features = {}, {}, {}
    for condition in ("step", "rigid", "split"):
        summary, g, f = evaluate(parts, condition, work)
        conditions[condition] = summary
        if condition == "step":
            graphs, features = g, f
        o = summary["overall"]
        print(f"{condition:6s} tp={o['tp']} fp={o['fp']} fn={o['fn']} P={o['precision']:.4f} R={o['recall']:.4f}")
        for name, c in summary["categories"].items():
            print(f"    {name:26s} tp={c['tp']:3d} fp={c['fp']:2d} fn={c['fn']:2d} F1={c['f1']:.4f}")
    for key, e in conditions["step"]["parameter_abs_error"].items():
        print(f"    |error| {key:24s} n={e['n']:3d} mean={e['mean']:.2e} max={e['max']:.2e}")

    edges = [e for g in graphs.values() for e in g.edges]
    convexity = Counter(e.convexity for e in edges)
    totals = {
        "parts": len(graphs),
        "faces": sum(g.num_faces for g in graphs.values()),
        "edges": len(edges),
        "convexity": {c.name: convexity.get(c, 0) for c in Convexity},
    }
    results = {
        "environment": {
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.machine()}",
            "build123d": bd.__version__,
            "numpy": np.__version__,
        },
        "matching": {"position_tol_mm": POSITION_TOL, "axis_tol_deg": AXIS_TOL_DEG, "blend_tol": "1.5 x size"},
        "graph_totals": totals,
        "conditions": conditions,
        "throughput": throughput(parts, work),
        "scaling": scaling(),
    }
    (ROOT / "benchmarks" / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"graph_totals": totals, "throughput": results["throughput"]}, indent=2))

    showcase = save_webgl_json(
        graphs[SHOWCASE],
        ROOT / "benchmarks" / "brepgraph_aag.json",
        features[SHOWCASE],
        meta={"num_features": len(features[SHOWCASE])},
    )
    if args.copy_to:
        if not args.copy_to.is_dir():
            parser.error(f"--copy-to: {args.copy_to} is not a directory")
        print("copied to", shutil.copy2(showcase, args.copy_to))

    from figure import draw_figure

    draw_figure(results, graphs, graphs[SHOWCASE], features[SHOWCASE], ROOT / "figures" / "brepgraph_aag_benchmark.png")
    perfect = all(c["overall"]["fp"] == c["overall"]["fn"] == 0 for c in conditions.values())
    return 0 if perfect else 1


if __name__ == "__main__":
    sys.exit(main())
