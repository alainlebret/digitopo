# digitopo

Digital topology operators for binary images in 2D, 3D and 4D, written in Rust with a NumPy interface.

Status: early prototype (0.0.1). The API may change.

## What it does

| Function | Result |
| :--- | :--- |
| `simple_points(mask)` | Boolean mask of the simple points: the points whose removal changes neither the number of objects nor the number of holes, tunnels or cavities |
| `thin(mask, keep=None)` | Sequential homotopic thinning: simple points are removed one at a time until none is left; points in `keep` are never removed |
| `euler_characteristic(mask)` | Euler characteristic of the union of the closed pixels or voxels |

The object uses the largest adjacency (8 in 2D, 26 in 3D, 80 in 4D) and the background the smallest one (4, 6, 8).

```python
import numpy as np
import digitopo

mask = np.zeros((20, 30), dtype=bool)
mask[2:18, 2:28] = True
mask[5:15, 5:25] = False              # a ring: one object, one hole
thin = digitopo.thin(mask)            # a closed curve
assert digitopo.euler_characteristic(thin) == 0
```

## Method

The simplicity test is Theorem 15 of Couprie and Bertrand (2009). A pixel is a closed unit square (a voxel, a unit cube). Its *attachment* is the set of faces of its boundary that it shares with the rest of the object. For d = 2, 3, 4, the point is simple if and only if the attachment is connected, the rest of the boundary is connected, and the Euler characteristic of the attachment equals 1. The same code therefore serves the three dimensions. The characterization does not hold beyond dimension 4 (Theorem 19 of the same article).

## Verification

- In 2D, all 256 configurations agree with Bertrand's topological numbers $T_8$, $\bar{T}_4$ (1994).
- In 3D, all $2^{26}$ configurations agree with $T_{26}$, $\bar{T}_6$: run `cargo test --release -- --ignored all_3d`, which takes about 80 s.
- The Python tests check simple points, thinning and the Euler characteristic against SciPy references on random masks (Hypothesis).
- `tests/python/test_oracle_pink26.py` compares the results with pink26, the C reference, when it is installed.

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
