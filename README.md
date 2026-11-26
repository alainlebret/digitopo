# digitopo

Digital topology operators for binary images in 2D, 3D and 4D, written in Rust with a NumPy interface.

Status: 0.0.1, lot 1 of `docs/API.md` (the operators used by the recipes already in the guide).

## What it does

The public API is the one of pink26 (same modules, functions, parameters and codes), and the results are identical point by point. See `docs/API.md`.

| Module | Functions |
| :--- | :--- |
| `digitopo.topology` | `topological_numbers`, `simple_points` (2D to 4D), `point_types`, `point_classes_3d`, `end_points`, `curve_points`, `junction_points`, `euler_characteristic`, `topology` |
| `digitopo.skeleton` | `ultimate_skeleton`, `curvilinear_skeleton` (with `priority` and `inhibit`) |

The connectivity of the object is mandatory: 4 or 8 in 2D, 6 or 26 in 3D (8 or 80 in 4D for `simple_points`); the background uses the complementary one. 18 is refused.

```python
import numpy as np
from digitopo import skeleton, topology

y, x = np.ogrid[-12:13, -12:13]
ring = (x**2 + y**2 <= 100) & (x**2 + y**2 >= 25)
curve = skeleton.ultimate_skeleton(ring, 8)       # a closed curve
print(topology.topology(curve, 8))                # Topology(objects=1, holes=1, cavities=0, euler=0)
```

## Method

- **Simple points:** Theorem 15 of Couprie and Bertrand (2009). A pixel is a closed unit square (a voxel, a unit cube). Its *attachment* is the set of faces of its boundary that it shares with the rest of the object. For d = 2, 3, 4, the point is simple if and only if the attachment is connected, the rest of the boundary is connected, and the Euler characteristic of the attachment equals 1. The small connectivities (4, 6) follow by duality.
- **Topological numbers and point classes:** Bertrand (1994), Malandain, Bertrand and Ayache (1993).
- **Skeletons:** the points are examined in the order of Pink's `lskelubp2`, `lskelubp3d2`, `lskelcurv` and `lskelcurv3d`, including Pink's red-black tree and its reallocations (`src/pink_rbt.rs`), so that equal priorities are resolved as in Pink.

## Verification

- All 256 2D and all $2^{26}$ 3D configurations: the simplicity test of Couprie and Bertrand agrees with the topological numbers, for both connectivities (`cargo test --release -- --ignored all_3d`, about 4 s).
- Python tests against independent references: the NumPy test of recipe-157 of the guide, SciPy labelling, `skimage.measure.euler_number`.
- `tests/python/test_oracle_pink26.py`: every function of the API compared point by point with pink26, in 2D and 3D, for the four connectivities, on smooth and noisy random images, with the default, integer and float priorities, with and without `inhibit` (skipped when pink26 is not installed).

Speed on an Apple M-series laptop, one thread (same results as pink26):

| Image | Function | pink26 | digitopo |
| :--- | :--- | ---: | ---: |
| 2D 1024 x 1024 | `simple_points` | 0.009 s | 0.012 s |
| 2D 1024 x 1024 | `ultimate_skeleton` | 0.19 s | 0.26 s |
| 3D 128^3 | `simple_points` | 1.12 s | 0.17 s |
| 3D 128^3 | `ultimate_skeleton` | 1.61 s | 1.22 s |
| 3D 128^3 | `curvilinear_skeleton` | 12.5 s | 2.9 s |

## Development

```
cargo test --release              # Rust tests
pip install -e ".[test]"          # build the extension (maturin) and install
pytest                            # Python tests
```

## Licence

CeCILL v2.1 (`LICENSE`, French version in `LICENCE-fr`), a free software licence compatible with the GNU GPL.

## Credits

Based on the work of Gilles Bertrand and Michel Couprie (ESIEE Paris, LIGM) on digital topology, and on Pink, their image processing library. pink26, the C11 and Python update of Pink, serves as the reference for the tests.

## References

- M. Couprie and G. Bertrand, "New characterizations of simple points in 2D, 3D and 4D discrete spaces", *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 31(4):637-648, 2009. [hal-00622393](https://hal.science/hal-00622393)
- G. Bertrand, "Simple points, topological numbers and geodesic neighborhoods in cubic grids", *Pattern Recognition Letters*, 15:1003-1011, 1994.
