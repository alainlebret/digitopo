# Continuous integration and releases

## What the workflows do

- `.github/workflows/ci.yml` (every push to `main` and every pull request):
  - Rust: `cargo fmt --check`, `cargo clippy` with and without the `python` feature (warnings are errors, except `needless_range_loop`), `cargo test --release` on Linux, macOS and Windows, and the exhaustive 3D tests on Linux;
  - Python 3.11 and 3.14 on Linux, macOS arm64, macOS x86_64 and Windows: build, test suite, doctests (the pink26 oracle tests are skipped);
  - oracle: pink26 is built from `alainlebret/pink26`, then the whole suite runs, the point-by-point comparisons included, on Linux and macOS. It is the only place where the Linux (glibc) parsing rules of `digitopo.io` are compared with pink26.
  - fuzz: on Linux with the nightly toolchain, each cargo-fuzz target of `fuzz/` (`read_pink`, `write_read_pink`, `binary_operators`, `grey_operators`, see `fuzz/README.md`) runs for 60 s; the crash inputs are uploaded as an artifact of the run when a target fails.
  - verify: on Linux, `cargo fmt --check`, `cargo clippy` and `cargo test --release` in `verify/` (see `verify/README.md`), which compares digitopo's topology primitives with Pink's C functions from pink26 (`mctopo.c`, `mctopo3d.c`) on all 2^26 configurations in 3D, all 2^8 in 2D, and grey-level neighbourhoods (about a minute).
- `.github/workflows/wheels.yml` (a tag `v*`, or by hand from the Actions tab):
  - one abi3 wheel per platform (any Python >= 3.11): manylinux and musllinux on x86_64 and aarch64, macOS x86_64 and arm64, Windows x64, and the source distribution;
  - each wheel is installed (never built from source) and tested on its platform with Python 3.11 and 3.14;
  - on a tag, everything is published to PyPI.

## To switch them on

1. Create the GitHub repository (for example `alainlebret/digitopo`) and push `main`.
2. If `alainlebret/pink26` is private, create a fine-grained token with read access to its contents and store it as the repository secret `PINK26_TOKEN`; otherwise nothing is needed.
3. PyPI trusted publishing (no password stored on GitHub): on pypi.org, add a pending publisher for the project `digitopo`, with the repository, the workflow file `wheels.yml` and the environment `pypi`; on GitHub, create the environment `pypi` (Settings, Environments), ideally with a required reviewer.
4. The runner labels (`macos-13` for Intel, `ubuntu-24.04-arm`) follow GitHub's current offer; update them if GitHub retires one.

## To release a version

1. Update `version` in `Cargo.toml` (the Python package takes its version from it) and run `cargo check` to update `Cargo.lock`.
2. Commit, then tag: `git tag v0.1.0 && git push origin main v0.1.0`.
3. The `Wheels` workflow builds, tests and publishes. Check the result on PyPI with `pip install digitopo` in a fresh environment.

## Locally

```
cargo test --release                       # Rust tests
cargo test --release --lib -- --ignored    # exhaustive 3D tests (a few seconds)
pip install -e ".[test]" && pytest         # Python tests (with pink26 installed: the oracle too)
maturin build --release && maturin sdist   # a wheel for this machine and the source distribution
```
