# digitopo Python API

Status: specification, agreed on 2026-11-26. Lot 1 is implemented in version 0.0.1 and gives the same results as pink26 point by point.

## Principles

1. **Same public API as pink26.** Same submodules, function names, parameter names and return types. A recipe of the guide must run with `from digitopo import skeleton` or `from pink26 import skeleton` without any other change, and pink26 serves as the oracle of the tests without an adapter. The names inherited from Pink are kept (for example `inhibit`, not `keep`).
2. **Measurements are part of digitopo** (module `measure`), with no dependency on skan.
3. **The needs of the guide decide the order of the work** (lots 1 to 3 below).

## Conventions

- **Input:** any `array_like`; every nonzero value is an object point. Points outside the array belong to the background.
- **Output:** `bool` for masks, `uint8` for codes, `int32` for labels. No function modifies its input.
- **`connectivity` is mandatory**, as in pink26: 4 or 8 in 2D, 6 or 26 in 3D (8 or 80 in 4D, where available). The background uses the complementary connectivity. 18 is refused. The documentation gives the scikit-image equivalents: `connectivity=1` is 4 (2D) or 6 (3D), and `connectivity=ndim` is 8 (2D) or 26 (3D).
- **Small connectivities by duality:** a point is (4, 8)-simple (resp. (6, 26)-simple) in X if and only if it is (8, 4)-simple (resp. (26, 6)-simple) in the complement of X plus the point. The (8, 4) and (26, 6) test of Couprie and Bertrand (2009, Theorem 15) is therefore enough.
- **`spacing`** (physical step per axis) is used by the measurements only, never by the topology.
- **Errors:** `DigitopoError`, a subclass of `ValueError`, for a wrong dimension, dtype, shape or connectivity.

## Types

| Type | Role |
| :--- | :--- |
| `Connectivity = Literal[4, 8, 6, 26, 80]` | Connectivity of the object |
| `PointType(IntEnum)` | BACKGROUND, SIMPLE, MULTIPLE, SEPARATING, ISOLATED, INTERIOR, OTHER: same codes as pink26 |
| `PointClass3D(IntEnum)` | Types A to I of Malandain, Bertrand and Ayache (1993), same codes as pink26 |
| `Topology(NamedTuple)` | `objects`, `holes` (holes in 2D, tunnels in 3D), `cavities` (0 in 2D), `euler` |
| `SkeletonShape = Literal["ultimate", "curve", "surface"]` | Shape of a parallel skeleton |
| `DigitopoError(ValueError)` | Rejected input |

## Lot 1: recipes already in the guide

Recipe ids are stable; printed numbers are those of the 2026-11-26 build.

| Function | Returns | Recipe |
| :--- | :--- | :--- |
| `topology.topological_numbers(image, connectivity)` | `(T, T_bar)`, two `uint8` arrays | recipe-157 (Fiche 103) |
| `topology.simple_points(image, connectivity)` | `bool` mask | recipe-157 (Fiche 103) |
| `topology.point_types(image, connectivity)` | `uint8` array of `PointType` | recipe-157 (Fiche 103) |
| `topology.point_classes_3d(image, connectivity)` | `uint8` array of `PointClass3D` | 3D skeletons |
| `topology.end_points(image, connectivity)` | `bool` mask | recipe-70, recipe-76 (Fiches 104, 105) |
| `topology.curve_points(image, connectivity)` | `bool` mask | recipe-70 (Fiche 104) |
| `topology.junction_points(image, connectivity)` | `bool` mask | recipe-70, recipe-76 (Fiches 104, 105) |
| `topology.topology(image, connectivity)` | `Topology` | recipe-158 (Fiche 107) |
| `topology.euler_characteristic(image, connectivity)` | `int` | recipe-158 (Fiche 107) |
| `skeleton.ultimate_skeleton(image, connectivity, priority=None, inhibit=None)` | `bool` mask | recipe-70 (Fiche 104) |
| `skeleton.curvilinear_skeleton(image, connectivity, priority=None, inhibit=None)` | `bool` mask | recipe-70, recipe-83 (Fiches 104, 106) |

`priority` defaults to the squared Euclidean distance to the background, which gives a centred skeleton comparable to the medial axis of recipe-76 (Fiche 105), without changing the topology.

## Lot 2: topology section to be written (implemented)

| Function | Returns | Use |
| :--- | :--- | :--- |
| `skeleton.parallel_skeleton(image, connectivity, shape="ultimate", symmetric=True, max_steps=None, inhibit=None)` | `bool` mask | Critical kernels: symmetric skeletons, curves or surfaces in 3D |
| `watershed.topological_watershed(image, connectivity)` | `uint8` array | Compared with recipe-38 and recipe-39 (Fiches 101, 102) |
| `watershed.watershed_lines(image, markers, connectivity)` | `bool` mask | Watershed lines from markers |
| `evaluation.topology_errors(prediction, reference, connectivity)` | `Topology` of the differences | Evaluating a segmentation, including one produced by a neural network |
| `evaluation.cl_dice(prediction, reference, connectivity)` | `float` | Overlap of networks (vessels, roots, roads) |

Notes on lot 2:

- `parallel_skeleton` gives pink26's results: Pink's lskelMK2, lskelNK2b and lskelCK2 in 2D, and pink26's corrected lskelMK3, lskelAMK3, lskelCK3a, lskelACK3a and lskelSK3 in 3D. Connectivity 8 or 26 only; the combinations that pink26 does not provide raise `DigitopoError`.
- `topological_watershed` and `watershed_lines` give pink26's results (Pink's lwshedtopo with pink26's second pass), with connectivity 4 or 8 in 2D and 6, 18 or 26 in 3D. The image has no frame, unlike the topology and skeleton functions.
- `evaluation` has no equivalent in pink26. `topology_errors` returns signed differences (prediction minus reference) of global counts. `cl_dice` follows Shit et al. (CVPR 2021) with digitopo's curvilinear skeletons: the symmetric parallel one for connectivity 8 or 26, the sequential one for 4 or 6.

## Lot 3: from topology to measurement

| Function | Returns | Use |
| :--- | :--- | :--- |
| `measure.branches(skeleton, connectivity, spacing=None)` | table: end points, length, kind (terminal, internal, cycle) | Physical lengths with diagonal steps and the `spacing` of volumes (chapter 12) |
| `grayscale.homotopic_thinning(image, connectivity, condition=None, max_steps=None)` | `uint8` array | Simplifying a grey-level image without changing its topology |
| `grayscale.lambda_kernel(...)` | `uint8` array | Same signature as pink26 |

## Provenance

The order in which the skeletons examine the points was read in pink26's copy of Pink (lskeletons.c, mcrbt.c, mccodimage.c, CeCILL v2.0): Pink's red-black tree with its reallocations, its direction codes and its neighbour order. digitopo reproduces them so that the results are identical; this part is therefore derived from Pink, which CeCILL v2.1 allows (article 12.3 of CeCILL v2.0). The simplicity test, the topological numbers, the Euler characteristic and the distance map are written from the articles.

## Open points

- `measure.branches`: return type (NumPy structured array, dict of arrays, or a small dataclass) and treatment of cycles without end points.
- The sequential skeletons use one core; the parallel skeletons (critical kernels, lot 2) will use all of them.
