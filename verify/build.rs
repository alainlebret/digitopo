// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Builds the Pink C files that define the compared functions, taken from
//! pink26: the directory `PINK26_DIR` (relative paths are relative to this
//! package), by default `../../pink26`, the layout `pink_project/{digitopo,pink26}`.

use std::path::PathBuf;

/// mctopo.c and mctopo3d.c, and what they call: the Lifo of mctopo3d.c
/// (mclifo.c) and the neighbour functions of mccodimage.c.
const SOURCES: [&str; 4] = ["mctopo.c", "mctopo3d.c", "mclifo.c", "mccodimage.c"];

fn main() {
    println!("cargo:rerun-if-env-changed=PINK26_DIR");
    println!("cargo:rerun-if-changed=c/legacy_abort.c");
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let pink26 = match std::env::var_os("PINK26_DIR") {
        Some(dir) => manifest.join(dir),
        None => manifest.join("../../pink26"),
    };
    let legacy = pink26.join("src/legacy");
    assert!(
        legacy.join("mctopo3d.c").is_file(),
        "pink26 not found at {} (set PINK26_DIR to its directory)",
        pink26.display()
    );
    let mut build = cc::Build::new();
    for source in SOURCES {
        let path = legacy.join(source);
        println!("cargo:rerun-if-changed={}", path.display());
        build.file(path);
    }
    build
        .file(manifest.join("c/legacy_abort.c"))
        .include(pink26.join("include"))
        .include(pink26.join("src/include"))
        .include(legacy.join("include"))
        // As pink26's CMakeLists.txt (64-bit index_t).
        .define("MC_64_BITS", None)
        .define("UNIXIO", None)
        .define("PC", None)
        .warnings(false)
        .opt_level(2)
        .compile("pink_topology");
}
