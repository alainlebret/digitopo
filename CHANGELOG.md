# Changelog

All notable changes to digitopo are listed in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the version
numbers follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Python 3.11 or later is required (Python 3.10 is no longer maintained). The abi3 wheels target Python 3.11; the tests run on Python 3.11 and 3.14.
- `watershed.watershed_labels` runs in the core: the contacts between labels, the label of each basin and the joining of the lines of one label (same results). On a 8000 x 8000 cell image: 8.3 s instead of 48.8 s, and 34 instead of 75 bytes per point.
- The component tree of the watersheds stores its indices in `u32` and uses union by rank: about twice as fast on noisy images (427 instead of 899 ns per point at 4000 x 4000) and half the memory (same results).
- `distance.distance_map` keeps the squared distances in `u32`: 11 instead of 23 bytes per point (same results).
- The size of an image is checked before it is converted, so an image too large for the core is refused before it is copied.

### Added (conventions of scikit-image)

- `digitopo.interop`: `connectivity(ndim, c)` and `skimage_connectivity(ndim, n)` convert between the connectivity of scikit-image (1 to `ndim`) and the number of neighbours; `as_uint8` converts a float image in [0, 1] (as `skimage.util.img_as_ubyte`), a `bool` or an integer image, and refuses what it would clip. `digitopo.connectivity` and `digitopo.skimage_connectivity` are also at the top level.
- `convert=True` (keyword-only) in `grayscale.homotopic_thinning`, `homotopic_thickening`, `homotopic_kernel`, `lambda_kernel`, `watershed.topological_watershed` and `watershed_lines`: the image (and the condition) go through `as_uint8`. The default `False` keeps pink26's rule.
- `watershed.watershed_labels(image, markers, connectivity)`: labelled markers and labelled basins, 0 on the lines, as `skimage.segmentation.watershed(..., watershed_line=True)`, with the lines of the topological watershed. Rust: `watershed::watershed_basins`.
- Documentation page "digitopo with NumPy, SciPy and scikit-image".

### Fixed

- `skeleton::curvilinear_skeleton` (Rust API): a priority outside pink26's safe range overflowed the int32 keys; such priorities are now replaced by their dense rank, as pink26 and the Python package do (results unchanged from Python).
- `error::check_image`: an axis close to `usize::MAX` overflowed in the size check.
- `cube::Cube::is_simple_for`: a 2D configuration with bits above the 8 neighbours indexed outside the table.
- `measure.branches`: a hole surrounded by junction points only (a one-pixel hole in a noisy skeleton) was lost, so the branches had fewer cycles than the skeleton. Each such hole now gives an INTERNAL loop on its junction, and the branch graph has one independent cycle per hole (per tunnel in 3D). A component made of junction points only and without hole (a block, or the surface left round a cavity) gives no branch, as before, but a `UserWarning` now says so (`Branches::bare_junctions` in Rust).
- Zero-size arrays were accepted by the `topology` functions, `point_classes_3d`, `ultimate_skeleton`, `curvilinear_skeleton`, `parallel_skeleton` and `topological_watershed` (and `cl_dice` of two empty images gave 1.0): they now raise `ValueError: shape[k] = 0 must be positive`, as pink26 does.
- `parallel_skeleton`: `max_steps` is checked to fit in int32 (a huge negative value ran until stability, a huge positive one raised `OverflowError`), as for the other thinnings.
- The extension copies every input array (C order) before releasing the GIL. Another Python thread could change an array during a call (a data race), and the private `_core` functions read a Fortran-ordered array in memory order.
- `watershed_labels`: an internal invariant used `assert`, removed by `python -O`; it raises `RuntimeError`.
- `Error::TooLarge` reports the number of points of the framed image, the one compared with the limit (the message gave the unframed count).
- `io.read` on macOS: a NaN payload above 64 bits wraps modulo 2^64, as macOS's strtod does (it gave 0).
- `curvilinear_skeleton` with the default priority (the squared distance): for an object of inradius above about 14 650 points, `priority * 10` (`* 30` in 3D) overflowed the int32 key and silently changed the order of the thinning. As for a given priority, values outside pink26's safe range are now replaced by their dense rank, which keeps the order (results unchanged below that size).

### Added

- Robustness tests (`tests/robustness.rs`, proptest): every public Rust function on arbitrary arguments, never a panic, and invariants on valid ones. Fuzz targets (`fuzz/`, cargo-fuzz) for Pink files and the binary and grey-level operators; a fuzz job in the CI.
- `verify/`: Pink's C topology functions compared with digitopo on all 2D and 3D configurations.

### Changed

- The Rust API returns `Result` everywhere (`digitopo::Error`): bad arguments no longer panic. From Python, an error of the core raises `digitopo.DigitopoError`.
- pink26's size limits (2^24 points for the grey-level operators, 2^25 for the watershed, 2^31 pixels for the 2D thinnings) are lifted: digitopo handles images up to about 4 x 10^9 points.
- The parallel thinnings run their order-independent passes on all cores (same results): `parallel_skeleton` is 5.7 times faster for MK2 (2D 1024^2), 1.6 to 2.3 times for the 3D variants (128^3).

Version 0.0.1 has not been published yet. It holds everything below.

### Added

- `digitopo.topology`: `topological_numbers`, `simple_points` (2D, 3D and
  4D), `point_types`, `point_classes_3d`, `end_points`, `curve_points`,
  `junction_points`, with the API and the codes of pink26; additions:
  `euler_characteristic` and `topology` (objects, holes or tunnels,
  cavities, Euler characteristic).
- `digitopo.skeleton`: `ultimate_skeleton` and `curvilinear_skeleton`, with
  `priority` and `inhibit`, in Pink's order (red-black tree included), so
  that equal priorities are resolved as in Pink.
- `digitopo.skeleton.parallel_skeleton`: critical kernels, shapes
  `"ultimate"`, `"curvilinear"` and `"surface"` (3D), symmetric or not,
  with `max_steps` and `inhibit` (Pink's lskelMK2, lskelNK2b, lskelCK2 in
  2D; pink26's corrected lskelMK3, lskelAMK3, lskelCK3a, lskelACK3a,
  lskelSK3 in 3D).
- `digitopo.skeleton.zhang_wang_thinning` and `guo_hall_thinning`
  (variants 1 to 3): Pink's classic 2D parallel thinnings, for comparison.
- `digitopo.watershed`: `topological_watershed` and `watershed_lines`
  (Pink's lwshedtopo with pink26's second pass), connectivity 4 or 8 in
  2D, 6, 18 or 26 in 3D.
- `digitopo.grayscale`: `homotopic_thinning`, `homotopic_thickening`,
  `homotopic_kernel` and `lambda_kernel`, identical to pink26 point by
  point.
- `digitopo.distance.distance_map`: squared Euclidean, 5-7 chamfer, d4,
  d8, d6, d18 and d26 distances.
- `digitopo.io.read` and `write`: Pink's PGM format, 2D and 3D, `uint8`,
  `int32`, `float32` and `float64`, parsed in Rust; `write` writes the
  bytes of pink26.
- `digitopo.evaluation` (no equivalent in pink26): `topology_errors`
  (signed differences of objects, holes, cavities and Euler
  characteristic) and `cl_dice` (Shit et al., 2021).
- `digitopo.measure` (no equivalent in pink26): `branches` cuts a skeleton
  into branches (kinds, paths, labels) and measures their lengths in the
  units of `spacing`.
- `digitopo.measure.prune`: removes the terminal branches (spurs) shorter
  than a given length, without changing the topology of the skeleton.
- Parallel execution with rayon for the point-by-point functions, the
  Euler characteristic and the distance map (`RAYON_NUM_THREADS` limits
  the threads).
- `DigitopoError`, a subclass of `ValueError`, for the arguments that
  digitopo refuses (for example connectivity 18 for a binary image).
- Tests: Rust tests, including all 2D configurations and all $2^{26}$ 3D
  configurations of the simplicity test; Python tests against
  independent references; point-by-point comparisons with pink26 when it
  is installed.
- Continuous integration (Rust and Python tests on Linux, macOS and
  Windows, comparison with pink26 on Linux and macOS), abi3 wheels and
  PyPI releases on `v*` tags (`docs/RELEASING.md`).
- Online documentation with MkDocs: concepts, illustrated examples,
  reference of every module, built with `mkdocs build --strict` and
  published on GitHub Pages by `.github/workflows/docs.yml`.
