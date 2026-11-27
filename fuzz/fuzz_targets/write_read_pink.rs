// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! `io::write_pink` on any shape and values, then `io::read_pink`. Checks:
//! no panic; the shapes and lengths that pink26 cannot write are refused,
//! the others round-trip (bit for bit for the floats).

#![no_main]

use arbitrary::Arbitrary;
use digitopo::io::{self, Pixels};
use libfuzzer_sys::fuzz_target;

#[derive(Arbitrary, Debug)]
enum Values {
    U8(Vec<u8>),
    I32(Vec<i32>),
    F32(Vec<u32>),
    F64(Vec<u64>),
}

#[derive(Arbitrary, Debug)]
struct Input {
    /// Any dimension; axes 0 to 15, or any size when `huge`.
    shape: Vec<u8>,
    huge: Option<(u8, usize)>,
    values: Values,
}

fuzz_target!(|input: Input| {
    let mut shape: Vec<usize> = input
        .shape
        .iter()
        .take(5)
        .map(|&a| (a % 16) as usize)
        .collect();
    if let Some((axis, size)) = input.huge
        && !shape.is_empty()
    {
        let k = axis as usize % shape.len();
        shape[k] = size;
    }
    let valid = |len: usize| {
        (shape.len() == 2 || shape.len() == 3)
            && shape.iter().all(|&n| n > 0)
            && shape.iter().try_fold(1usize, |a, &n| a.checked_mul(n)) == Some(len)
    };
    let (written, len) = match &input.values {
        Values::U8(v) => (io::write_pink(&shape, v), v.len()),
        Values::I32(v) => (io::write_pink(&shape, v), v.len()),
        Values::F32(v) => {
            let f: Vec<f32> = v.iter().map(|&b| f32::from_bits(b)).collect();
            (io::write_pink(&shape, &f), v.len())
        }
        Values::F64(v) => {
            let f: Vec<f64> = v.iter().map(|&b| f64::from_bits(b)).collect();
            (io::write_pink(&shape, &f), v.len())
        }
    };
    assert_eq!(
        written.is_ok(),
        valid(len),
        "write_pink({shape:?}, {len} values)"
    );
    let Ok(bytes) = written else { return };
    let image = io::read_pink(&bytes).expect("a written image can be read");
    assert_eq!(image.shape, shape);
    let same = match (&input.values, &image.pixels) {
        (Values::U8(a), Pixels::U8(b)) => a == b,
        (Values::I32(a), Pixels::I32(b)) => a == b,
        (Values::F32(a), Pixels::F32(b)) => b.iter().map(|x| x.to_bits()).eq(a.iter().copied()),
        (Values::F64(a), Pixels::F64(b)) => b.iter().map(|x| x.to_bits()).eq(a.iter().copied()),
        _ => false,
    };
    assert!(same, "round trip of the pixels");
});
