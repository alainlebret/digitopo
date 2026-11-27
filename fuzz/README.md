# Fuzzing digitopo

cargo-fuzz targets of the Rust API (libFuzzer, nightly toolchain). They
check that no input makes a public function panic, and a few cheap
invariants of the results. This directory is a separate package: it is not
part of the published crate nor of the Python source distribution.

| Target | Input |
| :--- | :--- |
| `read_pink` | raw bytes for `io::read_pink`; an image read must be written and read back unchanged |
| `write_read_pink` | any shape and values for `io::write_pink`, then `io::read_pink` |
| `binary_operators` | a small 2D or 3D binary image: simple points, point types, topology, sequential and parallel skeletons, branches, distance maps |
| `grey_operators` | a small 2D or 3D `u8` image: watershed, watershed lines, homotopic thinning, thickening and kernel, lambda-kernel |

## Run a target locally

```
cargo install cargo-fuzz                                # once
cargo +nightly fuzz list                                # the targets
cargo +nightly fuzz run binary_operators -- -max_total_time=60
```

With `RAYON_NUM_THREADS=1` (as in the CI) the operator targets run about
4 times more inputs per second: on such small images the thread pool costs
more than it brings.

Run the commands from the root of the repository (or from `fuzz/`). The
corpus grows in `fuzz/corpus/<target>/`; a crash writes its input to
`fuzz/artifacts/<target>/` (both are ignored by git). To replay, shrink
and print a crash:

```
cargo +nightly fuzz run binary_operators fuzz/artifacts/binary_operators/crash-<hash>
cargo +nightly fuzz tmin binary_operators fuzz/artifacts/binary_operators/crash-<hash>
cargo +nightly fuzz fmt binary_operators fuzz/artifacts/binary_operators/crash-<hash>
```

The targets are built with debug assertions and overflow checks: an
integer overflow is a crash. The CI runs every target for 60 s (the `fuzz`
job of `.github/workflows/ci.yml`).

The property tests of `tests/robustness.rs` (stable Rust, proptest) cover
the same functions: `cargo test --release --test robustness`.
