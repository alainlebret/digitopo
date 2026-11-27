# digitopo-verify

An unpublished package that compares digitopo's topology primitives with
the Pink C functions they replace (Pink by Michel Couprie and Gilles
Bertrand, in pink26's copy: `src/legacy/mctopo.c`, `src/legacy/mctopo3d.c`).
It is its own Cargo workspace, so it does not change how `digitopo` builds.

## Run

```
cd verify
cargo test --release -- --nocapture       # pink26 in ../../pink26
PINK26_DIR=/path/to/pink26 cargo test --release -- --nocapture
```

`build.rs` compiles `mctopo.c`, `mctopo3d.c`, `mclifo.c` and `mccodimage.c`
from `PINK26_DIR` (default `../../pink26`, relative to this directory: the
layout `pink_project/{digitopo,pink26}`) with the `cc` crate, and
`c/legacy_abort.c`, which stands in for pink26's abort hook
(`P26_LEGACY_ABORT`). Each test thread calls `mctopo3d_init_topo3d()` (its
cubes and Lifos are thread-local). `--nocapture` prints the counts and times.

## What is compared

Pink's input is a 3 x 3 x 3 (3 x 3) image whose centre is the tested point,
filled from a digitopo configuration with `cube_bit` (the bit order of
digitopo's configurations). Every mismatch is counted; the first ones are
printed with the configuration in hexadecimal.

| Test | Cases | Pink | digitopo |
|------|-------|------|----------|
| 3D, all configurations | 2^26 | `mctopo3d_simple26`, `mctopo3d_simple6`, `mctopo3d_top26` (T26, T6 bar), `mctopo3d_top6` (T6, T26 bar) | `Neighbourhood::numbers32`, `is_simple`, `t_above_one`, `t_bar_above_one`, `Cube::is_simple_for` |
| 3D, all binary configurations | 2^26 | `mctopo3d_pdestr26`, `mctopo3d_pdestr6` (centre 1), `mctopo3d_pconstr26`, `mctopo3d_pconstr6` (centre 0) | `is_simple` of the section, small adjacency for minima 26, large for minima 6 |
| 3D, random grey levels | 2^24, fixed seed | the same four predicates | `is_simple` of the sections {>= v} and {>= v + 1}, v the centre |
| 2D, all configurations | 2^8 | `top8`, `top4`, `simple8`, `simple4` (hence TopoTab), `mask` | `Neighbourhood::new(2)`, `Cube::new(2)`, `pink_masks()` |
| 2D, grey levels | 5^9 (levels 0, 1, 2, 254, 255) | `pdestr4`, `pdestr8`, `pconstr4`, `pconstr8` | `pink_masks().simple` and `is_simple` of the sections |

Pink's grey-level predicates threshold the neighbourhood at the value v of
the centre (`pdestr`) or at v + 1 (`pconstr`) and test the simplicity of
the centre for that section, with the adjacency complementary to that of
the minima: on a binary image, `pdestr26` is the 6-simplicity of the
object and `pdestr6` its 26-simplicity. digitopo's grey-level operators
test the same sections.

About a minute on 11 cores (3D configurations 26 s, 3D binary pdestr and
pconstr 18 s, 3D grey levels 8 s, 2D under 0.1 s). digitopo exposes the
compared items, normally private, in `digitopo::verification` (hidden from
the documentation).
