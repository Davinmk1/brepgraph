"""Four-panel benchmark figure."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from brepgraph import BRepGraph, Convexity, FeatureType, MachiningFeature, label_faces, tessellate
from brepgraph.export import edge_segments

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CATEGORY_STYLE = {
    "holes": ("Holes", "#257de0"),
    "counterbores_countersinks": ("Counterbores, countersinks", "#f47230"),
    "bosses": ("Bosses", "#00b894"),
    "fillets": ("Fillets", "#f2a600"),
    "chamfers": ("Chamfers", "#ee7fac"),
    "pockets": ("Pockets, slots, steps", "#008a17"),
}
KIND_CATEGORY = {
    FeatureType.THROUGH_HOLE: "holes",
    FeatureType.BLIND_HOLE: "holes",
    FeatureType.COUNTERBORE: "counterbores_countersinks",
    FeatureType.COUNTERSINK: "counterbores_countersinks",
    FeatureType.BOSS: "bosses",
    FeatureType.FILLET: "fillets",
    FeatureType.CHAMFER: "chamfers",
    FeatureType.POCKET: "pockets",
    FeatureType.SLOT: "pockets",
    FeatureType.STEP: "pockets",
}
CONVEX, CONCAVE, SMOOTH = "#257de0", "#dc3c3d", "#9c9c9c"
UNASSIGNED = "#d9dce0"


def _rgb(color: str) -> np.ndarray:
    return np.array(matplotlib.colors.to_rgb(color))


def _view(direction: tuple[float, float, float]) -> np.ndarray:
    """Rows: image right, image up, towards the viewer."""
    toward = np.array(direction) / np.linalg.norm(direction)
    right = np.cross((0, 0, 1), toward)
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(toward, right), toward])


def _rasterize(
    vertices: np.ndarray, triangles: np.ndarray, colors: np.ndarray, scale: float, origin: np.ndarray, shape: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Orthographic z-buffer rendering of flat-coloured triangles."""
    height, width = shape
    depth = np.full(shape, -np.inf)
    image = np.ones((height, width, 3))
    pixels = (vertices[:, :2] - origin) * scale
    for tri, color in zip(triangles, colors, strict=True):
        (x0, y0), (x1, y1), (x2, y2) = pixels[tri]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if area <= 1e-9:  # facing away
            continue
        i0, i1 = max(int(min(x0, x1, x2)), 0), min(int(max(x0, x1, x2)) + 2, width)
        j0, j1 = max(int(min(y0, y1, y2)), 0), min(int(max(y0, y1, y2)) + 2, height)
        xs, ys = np.arange(i0, i1) + 0.5, (np.arange(j0, j1) + 0.5)[:, None]
        w0 = ((x1 - xs) * (y2 - ys) - (x2 - xs) * (y1 - ys)) / area
        w1 = ((x2 - xs) * (y0 - ys) - (x0 - xs) * (y2 - ys)) / area
        w2 = 1 - w0 - w1
        z = w0 * vertices[tri[0], 2] + w1 * vertices[tri[1], 2] + w2 * vertices[tri[2], 2]
        window = depth[j0:j1, i0:i1]
        hit = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (z > window)
        window[hit] = z[hit]
        image[j0:j1, i0:i1][hit] = color
    return image, depth


def _panel_part(ax: Any, graph: BRepGraph, features: list[MachiningFeature]) -> None:
    vertices, triangles, owner = tessellate(graph, angular_deflection=0.08)
    segments = edge_segments(graph, vertices, triangles, owner)
    kinds, _ = label_faces(graph, features)
    view = _view((0.42, -0.72, 0.8))
    local = vertices @ view.T
    normals = np.cross(vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
                       vertices[triangles[:, 2]] - vertices[triangles[:, 0]])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
    light = np.array([0.15, -0.45, 0.88])
    shade = 0.72 + 0.28 * np.clip(normals @ (light / np.linalg.norm(light)), 0, 1)
    base = np.array(
        [_rgb(CATEGORY_STYLE[KIND_CATEGORY[FeatureType(k)]][1] if k else UNASSIGNED) for k in kinds]
    )
    colors = np.clip(base[owner] * shade[:, None], 0, 1)

    margin = 0.02 * graph.diagonal
    low, high = local[:, :2].min(axis=0) - margin, local[:, :2].max(axis=0) + margin
    scale = 1800 / (high[0] - low[0])
    shape = (int((high[1] - low[1]) * scale), 1800)
    image, depth = _rasterize(local, triangles, colors, scale, low, shape)
    ax.imshow(image, origin="lower", extent=(low[0], high[0], low[1], high[1]), interpolation="antialiased")

    def visible(points: np.ndarray) -> np.ndarray:
        """A point is visible if the surface nearby is not clearly in front of it."""
        i = np.clip(((points[:, 0] - low[0]) * scale).astype(int), 2, shape[1] - 3)
        j = np.clip(((points[:, 1] - low[1]) * scale).astype(int), 2, shape[0] - 3)
        around = [depth[j + dj, i + di] for di in (-2, 0, 2) for dj in (-2, 0, 2)]
        return np.min(around, axis=0) < points[:, 2] + 0.004 * graph.diagonal

    layers = {"smooth": [], "convex": [], "concave": []}
    for e, seg in zip(graph.edges, segments, strict=True):
        name = "smooth" if e.convexity.is_smooth else e.convexity.name.lower()
        for a, b in local[seg]:
            n = max(int(np.linalg.norm(b - a) / (0.003 * graph.diagonal)), 1)
            line = a + np.linspace(0, 1, n + 1)[:, None] * (b - a)
            keep = np.concatenate([[False], visible(0.5 * (line[:-1] + line[1:])), [False]])
            starts, stops = np.flatnonzero(~keep[:-1] & keep[1:]), np.flatnonzero(keep[:-1] & ~keep[1:])
            for i, j in zip(starts, stops, strict=True):
                if j - i >= min(n, 5):  # shorter runs are leaks of the depth test at occluding rims
                    layers[name].append((line[i, :2], line[j, :2]))
    for name, color, width in (("smooth", "#8a8a8a", 0.5), ("convex", INK, 0.9), ("concave", CONCAVE, 2.0)):
        ax.add_collection(LineCollection(layers[name], colors=color, linewidths=width, capstyle="round"))
    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.set_aspect("equal")
    ax.axis("off")
    handles = [Patch(color=c, label=label) for label, c in CATEGORY_STYLE.values()]
    handles += [
        Patch(color=UNASSIGNED, label="Unassigned"),
        Line2D([], [], color=INK, lw=0.9, label="Convex edge"),
        Line2D([], [], color=CONCAVE, lw=2.0, label="Concave edge"),
        Line2D([], [], color="#8a8a8a", lw=0.5, label="Tangent edge"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False,
              fontsize=7.5, labelcolor=INK, handlelength=1.4, columnspacing=1.2)


def _clean(ax: Any, grid: str) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.grid(axis=grid, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, length=0, labelsize=8)


def _panel_scores(ax: Any, results: dict[str, Any]) -> None:
    data = results["conditions"]["step"]["categories"]
    y = np.arange(len(data))[::-1].astype(float)
    for offset, metric, color in ((0.19, "precision", "#257de0"), (-0.19, "recall", "#f47230")):
        values = [c[metric] or 0.0 for c in data.values()]
        ax.barh(y + offset, values, height=0.33, color=color, label=metric.capitalize())
        for yy, v in zip(y + offset, values, strict=True):
            ax.text(v + 0.012, yy, f"{v:.2f}", va="center", fontsize=7.5, color=INK_2)
    ax.set_yticks(y, [f"{CATEGORY_STYLE[n][0]} ({c['tp'] + c['fn']})" for n, c in data.items()])
    ax.set_xlim(0, 1.1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    _clean(ax, "x")
    ax.tick_params(axis="y", colors=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.08), ncol=2, frameon=False, fontsize=8, labelcolor=INK)


def _panel_dihedral(ax: Any, graphs: dict[str, BRepGraph]) -> None:
    edges = [e for g in graphs.values() for e in g.edges]
    groups = (
        ("Concave", CONCAVE, [e.dihedral_deg for e in edges if e.convexity == Convexity.CONCAVE]),
        ("Tangent continuous", SMOOTH, [e.dihedral_deg for e in edges if e.convexity.is_smooth]),
        ("Convex", CONVEX, [e.dihedral_deg for e in edges if e.convexity == Convexity.CONVEX]),
    )
    limit = 5 * np.ceil(max(abs(e.dihedral_deg) for e in edges) / 5) + 2.5
    bins = np.arange(-limit, limit + 1, 5)
    for name, color, values in groups:
        counts, _ = np.histogram(values, bins)
        filled = counts > 0
        centers = 0.5 * (bins[:-1] + bins[1:])
        ax.bar(centers[filled], counts[filled], width=4.2, color=color, label=f"{name} ({len(values)})")
        for x, n in zip(centers[filled], counts[filled], strict=True):
            ax.text(x, n * 1.08, str(n), ha="center", va="bottom", fontsize=7, color=INK_2)
    ax.set_yscale("log")
    ax.set_ylim(0.7, 1500)
    ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.minorticks_off()
    ax.set_xticks(range(-90, 91, 45))
    ax.set_xlim(-limit - 4, limit + 4)
    ax.set_xlabel("Signed dihedral deflection (degrees, 5 degree bins)", fontsize=8.5, color=INK_2)
    ax.set_ylabel("B-Rep edges (log scale)", fontsize=8.5, color=INK_2)
    _clean(ax, "y")
    ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK)


def _panel_scaling(ax: Any, results: dict[str, Any]) -> None:
    ramp = {4: "#84b9f3", 8: "#519ced", 16: "#2370cd", 32: "#0e3d7e"}
    for size, color in ramp.items():
        rows = [r for r in results["scaling"] if r["uv_grid_size"] == size]
        x = [r["faces"] for r in rows]
        y = [1 / r["seconds"] for r in rows]
        ax.plot(x, y, color=color, lw=2, marker="o", ms=5.5, mec="white", mew=1, label=f"{size} x {size}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    ax.set_xlabel("Faces per part (perforated plates)", fontsize=8.5, color=INK_2)
    ax.set_ylabel("Parts per second, one process", fontsize=8.5, color=INK_2)
    _clean(ax, "both")
    ax.minorticks_off()
    ax.legend(title="UV grid", loc="lower left", frameon=False, fontsize=8, title_fontsize=8, labelcolor=INK)


def draw_figure(
    results: dict[str, Any], graphs: dict[str, BRepGraph], part: BRepGraph, features: list[MachiningFeature], path: Path
) -> None:
    plt.rcParams["font.family"] = "Segoe UI" if _has_font("Segoe UI") else "DejaVu Sans"
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2), facecolor="white")
    _panel_part(axes[0, 0], part, features)
    _panel_scores(axes[0, 1], results)
    _panel_dihedral(axes[1, 0], graphs)
    _panel_scaling(axes[1, 1], results)
    totals = results["graph_totals"]
    titles = (
        f"a  Recognised features on one part ({part.num_faces} faces, {len(features)} features)",
        "b  Precision and recall after STEP round trip (n true features)",
        f"c  Dihedral angles, {totals['parts']} parts, {totals['edges']} edges",
        "d  Extraction throughput",
    )
    for ax, title in zip(axes.flat, titles, strict=True):
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, fontweight="bold", pad=10)
    fig.tight_layout(h_pad=2.5, w_pad=2.5)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _has_font(name: str) -> bool:
    return any(f.name == name for f in matplotlib.font_manager.fontManager.ttflist)
