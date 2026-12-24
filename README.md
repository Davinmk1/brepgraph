# brepgraph

Attributed adjacency graphs (AAG), UV-grid surface samples and rule-based machining feature
recognition from OpenCASCADE boundary representations. Input is a `build123d` shape or a STEP
file. Output is a face-adjacency graph in the style of UV-Net and BRepNet, a list of features with
dimensions, and files for training pipelines.

![benchmark](figures/brepgraph_aag_benchmark.png)

## Install and use

Python 3.12 or newer. The kernel is provided by `build123d` 0.15.

```bash
pip install -e ".[dev]"
```

```python
from brepgraph import extract_brep_graph, recognize_features, save_npz, save_parquet, save_webgl_json

graph = extract_brep_graph("part.step", uv_grid_size=8)
print(graph.num_faces, graph.num_edges, graph.convexity_counts())

features = recognize_features(graph)
for f in features:
    print(f.kind.name, f.face_ids, f.center, f.axis, f.parameters)

save_npz(graph, "part.npz", features)
save_parquet([graph], "dataset/", [features])
save_webgl_json(graph, "part.json", features)
```

## Graph

**Nodes** are B-Rep faces: surface type, area, centroid, bounding box, and the analytic parameters
of the surface (plane normal; cylinder axis and radius; cone apex, axis and semi-angle; sphere
centre and radius; torus axis and radii). `radial_sign` is +1 where the outward normal points away
from the axis (shafts) and -1 where it points towards it (bores).

**UV-grids** have shape `(F, U, V, 7)`: position, outward unit normal, trim mask. Samples are
uniform over the parameter bounds of the trimmed face, bounds included. The mask is 1 inside or on
the boundary of the trimmed region.

**Edges** are B-Rep edges shared by two distinct faces: curve type, length, midpoint, sample
points, loop membership, dihedral angle and convexity. Seam edges, which bound one face twice, are
counted but are not adjacencies.

### Dihedral angle

With outward unit normals `n1`, `n2` and `t` the unit tangent of the edge as traversed by face 1
(interior on the left, seen against `n1`):

    sin(theta) = (n1 x n2) . t
    cos(theta) = n1 . n2
    theta      = atan2(sin(theta), cos(theta))

`theta` is the deflection of the normal: +90 degrees on a box edge, -90 in an inner corner, 0 across
a fillet boundary, +45 on each side of a symmetric chamfer. The interior material angle is
`180 - theta`. Exchanging the faces reverses both `n1 x n2` and `t`, so the value is symmetric.
Normals are evaluated at the parameter-space curves of the edge on both faces, not on a mesh.

| Class | Condition |
|---|---|
| `CONVEX`, `CONCAVE` | deflection above the angular tolerance (0.5 degrees), by sign |
| `SMOOTH_CONVEX` | tangent continuous, surface bends towards the material |
| `SMOOTH_CONCAVE` | tangent continuous, surface bends away from the material |
| `TANGENT` | tangent continuous, both sides flat or curvature changes sign |

The smooth classes are separated by the normal curvature transverse to the edge on both faces.
Where the angle varies along an edge, `dihedral_rad` refers to the midpoint and
`dihedral_range_rad` to the interior samples; the class follows the mean.

## Feature recognition

The rules use node attributes, edge convexity and loop membership only.

1. Adjacent faces on the same cylinder, cone or torus are merged, so a bore exported as two half
   cylinders is one bore. Coaxial pieces separated by a crossing bore are also merged.
2. Fillets and chamfers are recognised and suppressed: their supports are treated as adjacent with
   the convexity of the blend. A boss with a filleted foot is still a boss.
3. Closed internal cylinders and cones are chained along a common axis, directly or over annular
   ledges. End loops are identified by their winding number about the axis, which separates them
   from side openings.
4. Closed external cylinders with a concave end are bosses.
5. Remaining concave links between planar faces, and partial internal cylinders, form pockets,
   slots and steps. Concave edges on inner loops surround protrusions and are excluded.

| Kind | Parameters |
|---|---|
| `THROUGH_HOLE`, `BLIND_HOLE` | `diameter`, `depth`, `through`, `tip_angle_deg` |
| `COUNTERBORE` | as above, `counterbore_diameter`, `counterbore_depth` |
| `COUNTERSINK` | as above, `countersink_diameter`, `countersink_angle_deg` |
| `BOSS` | `diameter`, `height`, `attached_ends`, `base_faces` |
| `FILLET` | `radius`, `arc_deg`, `length`, `convex`, `support_faces` |
| `CHAMFER` | `setback`, `setback_2`, `width`, `angle_deg`, `length`, `convex`, `support_faces` |
| `POCKET`, `SLOT`, `STEP` | `length`, `width`, `depth`, `through`, `floor_face` |

Conventions: hole depth excludes a conical drill point. An internal cone at the mouth of a bore is
a countersink. Rounded vertical pocket corners are reported as fillets in addition to the pocket. A
step has no distinguished floor, so `depth` is the shorter leg.

## Export

`save_npz` writes `node_feat`, `uv_grids`, `edge_index` (both directions), `edge_feat`,
`edge_convexity`, `edge_points`, column names, and per-face labels if features are given.
`save_parquet` writes the same content for many graphs as `faces.parquet` and `edges.parquet`.
`save_webgl_json` writes a triangle mesh with `vertices`, `faces`, `face_scalar` and `meta`, plus
B-Rep edges as vertex index pairs with their convexity.

## Evaluation

`benchmarks/parts.py` defines 15 parts with 132 features. Each modelling operation records its
feature from its own arguments. Every part is written to STEP and read back. A match requires the
same kind, a centre within 0.1 mm (1.5 times the size for blends, whose reference is the original
edge) and an axis within 0.5 degrees.

| Category | Features | Precision | Recall | F1 |
|---|---|---|---|---|
| Holes | 45 | 1.00 | 1.00 | 1.00 |
| Counterbores, countersinks | 19 | 1.00 | 1.00 | 1.00 |
| Bosses | 10 | 1.00 | 1.00 | 1.00 |
| Fillets | 25 | 1.00 | 1.00 | 1.00 |
| Chamfers | 14 | 1.00 | 1.00 | 1.00 |
| Pockets, slots, steps | 19 | 1.00 | 1.00 | 1.00 |

The scores are the same with each part in a random pose and with every closed face split in two.
The largest dimension error is below 1e-9 (mm or degrees), because dimensions are read from
analytic surfaces rather than fitted.

These numbers are a correctness check, not an estimate of accuracy on industrial models. The parts
and the rules have the same author, the rules were debugged on these parts, and all features lie
within the taxonomy above.

The 15 parts have 329 faces and 658 adjacencies: 478 convex, 98 concave, 82 tangent continuous.

| UV-grid | Parts per second |
|---|---|
| 4 x 4 | 62 |
| 8 x 8 | 41 |
| 16 x 16 | 22 |
| 32 x 32 | 11 |

Throughput is for a single process on a Windows desktop that was running other work, so repeated
runs vary by tens of percent. It excludes reading the STEP file; with it, an 8 x 8 grid gives
31 parts per second.

```bash
python benchmarks/run_benchmarks.py [--copy-to DIR]
```

## Limitations

- Interacting features are not decomposed. Two crossing slots are reported as one slot, and a hole
  that breaks through a pocket wall can turn the pocket into a slot.
- Recognition is geometric. A gusset between two plates encloses a concave region and is reported
  as a slot; an additive and a subtractive history with the same result are indistinguishable.
- Bores need a closed cylindrical section. Holes open to the side and purely conical bores are not
  reported. Threads and helical surfaces are not handled.
- Blends between freeform surfaces, variable-radius fillets and full-round fillets are not
  recognised reliably. Fillets with a non-analytic surface are not covered by the benchmark.
- Analytic surfaces stored as B-splines are not converted back, so a cylinder exported as a
  B-spline is not a bore.

## References

- S. Joshi, T. C. Chang. Graph-based heuristics for recognition of machined features from a 3D
  solid model. Computer-Aided Design 20(2), 1988.
- P. K. Jayaraman et al. UV-Net: Learning from Boundary Representations. CVPR 2021.
- J. G. Lambourne et al. BRepNet: A Topological Message Passing System for Solid Models. CVPR 2021.

## License

MIT
