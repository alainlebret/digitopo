// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! `io::read_pink` on any bytes. Checks: no panic; an image read has a 2D
//! or 3D shape with one value per pixel, and writing it then reading it
//! again gives the same image (bit for bit for the floats).

#![no_main]

use digitopo::io::{self, Pixels};
use libfuzzer_sys::fuzz_target;

fn same(a: &Pixels, b: &Pixels) -> bool {
    match (a, b) {
        (Pixels::U8(a), Pixels::U8(b)) => a == b,
        (Pixels::I32(a), Pixels::I32(b)) => a == b,
        (Pixels::F32(a), Pixels::F32(b)) => a
            .iter()
            .map(|x| x.to_bits())
            .eq(b.iter().map(|x| x.to_bits())),
        (Pixels::F64(a), Pixels::F64(b)) => a
            .iter()
            .map(|x| x.to_bits())
            .eq(b.iter().map(|x| x.to_bits())),
        _ => false,
    }
}

fuzz_target!(|data: &[u8]| {
    let Ok(image) = io::read_pink(data) else {
        return;
    };
    let s = &image.shape;
    assert!(s.len() == 2 || s.len() == 3, "shape {s:?}");
    let n: usize = s.iter().product();
    let written = match &image.pixels {
        Pixels::U8(v) => {
            assert_eq!(v.len(), n);
            io::write_pink(s, v)
        }
        Pixels::I32(v) => {
            assert_eq!(v.len(), n);
            io::write_pink(s, v)
        }
        Pixels::F32(v) => {
            assert_eq!(v.len(), n);
            io::write_pink(s, v)
        }
        Pixels::F64(v) => {
            assert_eq!(v.len(), n);
            io::write_pink(s, v)
        }
    }
    .expect("an image read can be written");
    let again = io::read_pink(&written).expect("a written image can be read");
    assert_eq!(&again.shape, s);
    assert!(
        same(&again.pixels, &image.pixels),
        "round trip of the pixels"
    );
});
