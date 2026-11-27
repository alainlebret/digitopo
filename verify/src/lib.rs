// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Comparison of digitopo's topology primitives with the Pink C functions
//! they replace (pink26's copy of Pink: `src/legacy/mctopo.c`,
//! `src/legacy/mctopo3d.c`, built by `build.rs`).
//!
//! * [`pink`]: the C functions, and safe wrappers that call them on the
//!   centre of a 3 x 3 (x 3) image.
//! * [`Layout`]: where each bit of a digitopo configuration goes in that
//!   image (digitopo's `cube_bit`), so that both libraries see the same
//!   neighbourhood.
//! * [`run`]: runs a comparison on every case of a range, on all cores,
//!   and counts the mismatches.

use std::time::{Duration, Instant};

use digitopo::verification::cube_bit;

/// Pink's `index_t` (pink26 compiles Pink with `MC_64_BITS`).
type Index = i64;

/// Pink's C functions.
pub mod pink {
    use super::Index;

    unsafe extern "C" {
        pub fn mctopo3d_init_topo3d();
        pub fn mctopo3d_termine_topo3d();
        pub fn mctopo3d_simple26(img: *mut u8, p: Index, rs: Index, ps: Index, n: Index) -> i32;
        pub fn mctopo3d_simple6(img: *mut u8, p: Index, rs: Index, ps: Index, n: Index) -> i32;
        pub fn mctopo3d_top26(
            img: *mut u8,
            p: Index,
            rs: Index,
            ps: Index,
            n: Index,
            t: *mut i32,
            tb: *mut i32,
        );
        pub fn mctopo3d_top6(
            img: *mut u8,
            p: Index,
            rs: Index,
            ps: Index,
            n: Index,
            t: *mut i32,
            tb: *mut i32,
        );
        pub fn mctopo3d_pdestr26(img: *mut u8, p: Index, rs: Index, ps: Index, n: Index) -> i32;
        pub fn mctopo3d_pdestr6(img: *mut u8, p: Index, rs: Index, ps: Index, n: Index) -> i32;
        pub fn mctopo3d_pconstr26(img: *mut u8, p: Index, rs: Index, ps: Index, n: Index) -> i32;
        pub fn mctopo3d_pconstr6(img: *mut u8, p: Index, rs: Index, ps: Index, n: Index) -> i32;

        pub fn top8(img: *mut u8, p: Index, rs: Index, n: Index, t: *mut i32, tb: *mut i32);
        pub fn top4(img: *mut u8, p: Index, rs: Index, n: Index, t: *mut i32, tb: *mut i32);
        pub fn simple8(img: *mut u8, p: Index, rs: Index, n: Index) -> i32;
        pub fn simple4(img: *mut u8, p: Index, rs: Index, n: Index) -> i32;
        pub fn mask(img: *mut u8, p: Index, rs: Index, n: Index) -> u8;
        pub fn pdestr4(img: *mut u8, p: Index, rs: Index, n: Index) -> i32;
        pub fn pdestr8(img: *mut u8, p: Index, rs: Index, n: Index) -> i32;
        pub fn pconstr4(img: *mut u8, p: Index, rs: Index, n: Index) -> i32;
        pub fn pconstr8(img: *mut u8, p: Index, rs: Index, n: Index) -> i32;
    }

    /// A 3 x 3 x 3 image (planes, rows, columns; columns contiguous), its centre at 13.
    pub type Image3d = [u8; 27];
    /// A 3 x 3 image (rows, columns; columns contiguous), its centre at 4.
    pub type Image2d = [u8; 9];

    // The functions below read the image only (Pink's signatures are not
    // const). The 3D ones use the thread-local cubes and Lifos of
    // mctopo3d.c: call them inside [`super::run`], which initialises them.

    macro_rules! predicate3d {
        ($name:ident, $c:ident) => {
            #[doc = concat!("Pink's `", stringify!($c), "` at the centre.")]
            pub fn $name(img: &mut Image3d) -> bool {
                // SAFETY: a 27-point image; the centre is off its frame.
                unsafe { $c(img.as_mut_ptr(), 13, 3, 9, 27) != 0 }
            }
        };
    }
    macro_rules! predicate2d {
        ($name:ident, $c:ident) => {
            #[doc = concat!("Pink's `", stringify!($c), "` at the centre.")]
            pub fn $name(img: &mut Image2d) -> bool {
                // SAFETY: a 9-point image; the centre is off its frame.
                unsafe { $c(img.as_mut_ptr(), 4, 3, 9) != 0 }
            }
        };
    }
    predicate3d!(simple3d_26, mctopo3d_simple26);
    predicate3d!(simple3d_6, mctopo3d_simple6);
    predicate3d!(pdestr3d_26, mctopo3d_pdestr26);
    predicate3d!(pdestr3d_6, mctopo3d_pdestr6);
    predicate3d!(pconstr3d_26, mctopo3d_pconstr26);
    predicate3d!(pconstr3d_6, mctopo3d_pconstr6);
    predicate2d!(simple2d_8, simple8);
    predicate2d!(simple2d_4, simple4);
    predicate2d!(pdestr2d_4, pdestr4);
    predicate2d!(pdestr2d_8, pdestr8);
    predicate2d!(pconstr2d_4, pconstr4);
    predicate2d!(pconstr2d_8, pconstr8);

    /// (T, T bar) of the centre: `mctopo3d_top26` (T26, T6 bar) or `mctopo3d_top6` (T6, T26 bar).
    pub fn top3d(img: &mut Image3d, connectivity: u32) -> (i32, i32) {
        let (mut t, mut tb) = (-1, -1);
        let f = match connectivity {
            26 => mctopo3d_top26,
            6 => mctopo3d_top6,
            _ => panic!("connectivity {connectivity}"),
        };
        // SAFETY: as above; t and tb are valid for writes.
        unsafe { f(img.as_mut_ptr(), 13, 3, 9, 27, &mut t, &mut tb) };
        (t, tb)
    }

    /// (T, T bar) of the centre: `top8` (T8, T4 bar, read in TopoTab) or `top4` (T4, T8 bar).
    pub fn top2d(img: &mut Image2d, connectivity: u32) -> (i32, i32) {
        let (mut t, mut tb) = (-1, -1);
        let f = match connectivity {
            8 => top8,
            4 => top4,
            _ => panic!("connectivity {connectivity}"),
        };
        // SAFETY: as above.
        unsafe { f(img.as_mut_ptr(), 4, 3, 9, &mut t, &mut tb) };
        (t, tb)
    }

    /// Pink's 8-bit mask of the neighbourhood of the centre (`mask`), the index of TopoTab.
    pub fn mask2d(img: &mut Image2d) -> u8 {
        // SAFETY: as above.
        unsafe { mask(img.as_mut_ptr(), 4, 3, 9) }
    }
}

/// Indices in Pink's 3 x 3 (x 3) image of the neighbours of the centre:
/// `index[bit]` holds the neighbour of bit `bit` of a digitopo
/// configuration, placed by digitopo's `cube_bit`.
pub struct Layout {
    pub index: Vec<usize>,
}

impl Layout {
    /// Direction (dplane, drow, dcolumn) to bit, for every neighbour of a
    /// 3 x 3 (x 3) image in raster order; the bits must be 0 .. 3^d - 2,
    /// each once.
    pub fn new(dim: usize) -> Self {
        let planes = if dim == 3 { -1..=1 } else { 0..=0 };
        let count = 3usize.pow(dim as u32) - 1;
        let mut index = vec![usize::MAX; count];
        for p in planes {
            for r in -1..=1isize {
                for c in -1..=1isize {
                    if [p, r, c] == [0, 0, 0] {
                        continue;
                    }
                    let bit = cube_bit(dim, [p, r, c]) as usize;
                    let centre = count / 2;
                    let i = (centre as isize + 9 * p + 3 * r + c) as usize;
                    assert_eq!(index[bit], usize::MAX, "bit {bit} given twice");
                    index[bit] = i;
                }
            }
        }
        assert!(index.iter().all(|&i| i != usize::MAX));
        Layout { index }
    }

    /// The binary image of a configuration (1 for each neighbour in it), with the centre `centre`.
    pub fn image<const N: usize>(&self, configuration: u32, centre: u8) -> [u8; N] {
        let mut image = [0u8; N];
        image[N / 2] = centre;
        for (bit, &i) in self.index.iter().enumerate() {
            image[i] = (configuration >> bit & 1) as u8;
        }
        image
    }

    /// The configuration of the neighbours at least `level` (a section of a grey-level image).
    pub fn section<const N: usize>(&self, image: &[u8; N], level: u16) -> u32 {
        self.index.iter().enumerate().fold(0, |c, (bit, &i)| {
            c | ((image[i] as u16 >= level) as u32) << bit
        })
    }
}

/// Indices in a 3 x 3 image of the neighbours of the centre in the bit
/// order of Pink's 2D masks (mctopo.c, `mask`, `top8`): E, NE, N, NW, W,
/// SW, S, SE (north is row - 1).
pub const PINK_MASK_ORDER: [usize; 8] = [5, 2, 1, 0, 3, 6, 7, 8];

/// Pink's 8-bit mask of the neighbours at least `level` of the centre of a 3 x 3 image.
pub fn pink_mask_section(image: &[u8; 9], level: u16) -> usize {
    PINK_MASK_ORDER.iter().enumerate().fold(0, |m, (j, &i)| {
        m | ((image[i] as u16 >= level) as usize) << j
    })
}

/// SplitMix64: the random numbers of case `i` depend on the seed and `i`
/// only, not on the threads.
pub struct Random(u64);

impl Random {
    pub fn new(seed: u64, case: u64) -> Self {
        Random(seed ^ case.wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in 0 .. n (n small: the bias is negligible).
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// Mismatches and counters of one thread.
pub struct Checker {
    pub mismatches: u64,
    pub examples: Vec<String>,
    /// Counters of the test (how many cases are simple, destructible...).
    pub tally: [u64; 8],
}

impl Checker {
    /// Counts a mismatch if `same` is false; keeps the description of the first ones.
    #[inline]
    pub fn check(&mut self, same: bool, describe: impl FnOnce() -> String) {
        if !same {
            self.mismatches += 1;
            if self.examples.len() < 20 {
                self.examples.push(describe());
            }
        }
    }
}

/// Result of [`run`].
pub struct Report {
    pub cases: u64,
    pub threads: usize,
    pub elapsed: Duration,
    pub mismatches: u64,
    pub examples: Vec<String>,
    pub tally: [u64; 8],
}

impl Report {
    /// Prints the counts and time (`cargo test --release -- --nocapture`),
    /// then fails with the first mismatches, if any.
    pub fn finish(&self, name: &str, labels: &[&str]) {
        let tallies: Vec<String> = labels
            .iter()
            .zip(self.tally)
            .map(|(label, n)| format!("{label} {n}"))
            .collect();
        println!(
            "{name}: {} cases in {:.2?} on {} threads ({}); {} mismatches",
            self.cases,
            self.elapsed,
            self.threads,
            tallies.join(", "),
            self.mismatches
        );
        assert!(
            self.mismatches == 0,
            "{name}: {} mismatches, the first ones:\n{}",
            self.mismatches,
            self.examples.join("\n")
        );
    }
}

/// Runs `compare(case, checker)` for every case of 0 .. cases, on all cores.
/// Each thread initialises (and frees) its own state of mctopo3d.c.
pub fn run(cases: u64, compare: impl Fn(u64, &mut Checker) + Sync) -> Report {
    use std::sync::atomic::{AtomicU64, Ordering};
    const CHUNK: u64 = 1 << 14;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let next = AtomicU64::new(0);
    let start = Instant::now();
    let checkers: Vec<Checker> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    // SAFETY: allocates this thread's Lifos and cubes.
                    unsafe { pink::mctopo3d_init_topo3d() };
                    let mut checker = Checker {
                        mismatches: 0,
                        examples: Vec::new(),
                        tally: [0; 8],
                    };
                    loop {
                        let first = next.fetch_add(CHUNK, Ordering::Relaxed);
                        if first >= cases {
                            break;
                        }
                        for case in first..(first + CHUNK).min(cases) {
                            compare(case, &mut checker);
                        }
                    }
                    // SAFETY: frees them; no Pink call follows on this thread.
                    unsafe { pink::mctopo3d_termine_topo3d() };
                    checker
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    });
    let mut report = Report {
        cases,
        threads,
        elapsed: start.elapsed(),
        mismatches: 0,
        examples: Vec::new(),
        tally: [0; 8],
    };
    for checker in checkers {
        report.mismatches += checker.mismatches;
        report.examples.extend(checker.examples);
        for (total, n) in report.tally.iter_mut().zip(checker.tally) {
            *total += n;
        }
    }
    report.examples.truncate(20);
    report
}
