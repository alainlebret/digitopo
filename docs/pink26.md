# Correspondence with pink26

pink26 is the C11 and Python update of Pink, the image processing library
of Michel Couprie and Gilles Bertrand. digitopo is a rewrite in Rust of its
digital topology part, with the same public API and the same results.

## Same API

digitopo has the same submodules, function names, parameter names,
defaults, return types, dtypes, errors and messages as pink26. Code
written for one runs with the other by changing the import only:

```python
from digitopo import skeleton, topology     # or: from pink26 import skeleton, topology
```

The correspondences:

| pink26 | digitopo |
| :--- | :--- |
| `pink26.topology`, `pink26.skeleton`, `pink26.watershed`, `pink26.grayscale`, `pink26.distance`, `pink26.io` | the modules of the same names |
| `Pink26Error` | `DigitopoError` (a subclass of `ValueError`) |
| no equivalent | `digitopo.evaluation` (`topology_errors`, `cl_dice`) |
| no equivalent | `digitopo.measure` (`branches`, `prune`) |
| no equivalent | `digitopo.interop` (`connectivity`, `skimage_connectivity`, `as_uint8`), `digitopo.watershed.watershed_labels` |
| no equivalent | `convert=True` of the grey-level functions (the default `False` keeps pink26's rule: `uint8` only) |
| `topology.euler_characteristic`, `topology.topology` | additions of digitopo in `digitopo.topology` |

The names inherited from Pink are kept (for example `inhibit`, not
`keep`). The connectivity is mandatory, as in pink26. One difference in
the messages: a Guo-Hall `variant` outside the C `int` raises a
`TypeError` in both libraries, but pink26's message is that of its
binding library (nanobind).

## Same results

The results are identical to pink26 point by point, and for files byte by
byte. This is not an approximation of Pink's algorithms: digitopo examines
the points in the same order as Pink.

- The sequential skeletons follow the order of Pink's `lskelubp2`,
  `lskelubp3d2`, `lskelcurv` and `lskelcurv3d`, including Pink's
  red-black tree and its reallocations (`src/pink_rbt.rs`), so that equal
  priorities are resolved as in Pink.
- `parallel_skeleton` gives Pink's lskelMK2, lskelNK2b and lskelCK2 in 2D,
  and pink26's corrected lskelMK3, lskelAMK3, lskelCK3a, lskelACK3a and
  lskelSK3 in 3D.
- The watershed functions give Pink's lwshedtopo with pink26's second
  pass.
- The grey-level operators port the Pink code that pink26 calls
  (lhtkern.c, lhtkern3d.c and llambdakern.c, with pink26's fix of the
  lambda-kernel), with its scan orders, queues and neighbour orders.
- `distance_map` uses the neighbourhoods and weights of Pink's `ldist`
  and `lchamfrein`; `io.read` follows the C parsing rules of pink26's
  reader, and `io.write` writes the bytes of pink26.

The simplicity test, the topological numbers, the Euler characteristic and
the distance map are written from the articles. See
[Design of the API](API.md) for the provenance of each part.

## How this is tested

- All 256 2D and all $2^{26}$ 3D configurations: the simplicity test of
  Couprie and Bertrand agrees with the topological numbers, for both
  connectivities (`cargo test --release -- --ignored all_3d`).
- Python tests against independent references: a NumPy computation of
  the topological numbers, SciPy labelling,
  `skimage.measure.euler_number`.
- `tests/python/test_oracle_pink26.py` and the other `test_oracle_*.py`
  files: every function of the API is compared point by point with
  pink26, in 2D and 3D, for the four connectivities, on smooth and noisy
  random images, with the default, integer and float priorities, with and
  without `inhibit`. These tests are skipped when pink26 is not installed.
- In continuous integration, the `oracle` job builds pink26 and runs the
  whole suite, the comparisons included, on Linux and macOS (see
  [Releasing](RELEASING.md)).

## Speed

These timings are copied from `README.md`. They were measured on a laptop
with 11 cores (Apple silicon), best of 5 runs, with
`benches/compare_pink26.py`. The results are identical to pink26 in every
case.

| Image | Function | pink26 | digitopo, 1 thread | digitopo, 11 threads |
| :--- | :--- | ---: | ---: | ---: |
| 2D 1024 x 1024 | `simple_points` | 0.009 s | 0.005 s | 0.001 s |
| 2D 1024 x 1024 | `point_types` | 0.009 s | 0.007 s | 0.001 s |
| 2D 1024 x 1024 | `ultimate_skeleton` | 0.19 s | 0.19 s | 0.18 s |
| 2D 1024 x 1024 | `curvilinear_skeleton` | 0.21 s | 0.22 s | 0.20 s |
| 3D 128^3 | `simple_points` | 1.10 s | 0.047 s | 0.006 s |
| 3D 128^3 | `point_types` | 1.10 s | 0.12 s | 0.014 s |
| 3D 128^3 | `ultimate_skeleton` | 1.57 s | 0.71 s | 0.64 s |
| 3D 128^3 | `curvilinear_skeleton` | 12.5 s | 2.1 s | 2.0 s |
| 2D 1024 x 1024 | `parallel_skeleton` (ultimate, symmetric) | 1.89 s | | 0.38 s |
| 3D 128^3 | `parallel_skeleton` (ultimate, symmetric) | 4.29 s | | 0.90 s |
| 2D 1024 x 1024 | `topological_watershed` | 0.65 s | | 0.38 s |
| 3D 128^3 | `topological_watershed` | 6.23 s | | 3.56 s |
| 3D 128^3 | `watershed_lines` | 5.14 s | | 3.15 s |
| 2D 1024 x 1024 | `homotopic_kernel` (4) | 0.10 s | 0.12 s | |
| 2D 1024 x 1024 | `lambda_kernel` (4, lambda 10) | 0.36 s | 0.21 s | |
| 3D 128^3 | `homotopic_kernel` (26) | 20.8 s | 2.6 s | |
| 3D 128^3 | `homotopic_thinning` (26) | 131 s | 17.1 s | |

The point-by-point functions, the Euler characteristic and the distance
map run on all cores (rayon); set `RAYON_NUM_THREADS` to limit them. The
sequential skeletons follow Pink's order point after point and use one
core, apart from their distance map.

In 3D, the simplicity test uses Bertrand's topological numbers with early
exits, which is faster than the cube test of Couprie and Bertrand and
equal to it on all $2^{26}$ configurations (exhaustive test); the cube
test remains the reference, and serves in 4D.
