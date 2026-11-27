// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Operators on a small 2D or 3D uint8 image: topological watershed,
//! watershed lines, homotopic thinning, thickening and kernel, lambda-kernel.
//! Checks: no panic, lengths, the watershed and the thinnings lower the
//! image (within the condition), the thickening raises it, the border is
//! not modified, the watershed lines avoid the markers, and on a binary
//! 0/255 image the homotopic operators keep the topology of the object.

#![no_main]

mod common;

use arbitrary::Arbitrary;
use common::{bits, cycle, on_border, shape, topology};
use digitopo::{Adjacency, grayscale, watershed};
use libfuzzer_sys::fuzz_target;

#[derive(Arbitrary, Debug)]
struct Input {
    three_d: bool,
    axes: [u8; 3],
    image: Vec<u8>,
    /// Values mapped to 0 or 255 (the binary checks apply).
    binary: bool,
    /// An index in [4, 8, 6, 18, 26], or any value above.
    connectivity: u32,
    condition: Option<Vec<u8>>,
    bad_condition_length: bool,
    markers: Vec<u8>,
    max_steps: Option<u8>,
    lambda: u8,
}

fuzz_target!(|input: Input| {
    let s = shape(input.three_d, input.axes);
    let n: usize = s.iter().product();
    let binarise = |v: Vec<u8>| -> Vec<u8> {
        if input.binary {
            v.into_iter()
                .map(|x| if x >= 128 { 255 } else { 0 })
                .collect()
        } else {
            v
        }
    };
    let img = binarise(cycle(&input.image, n, 0));
    let connectivity = match input.connectivity {
        c @ 0..=4 => [4, 8, 6, 18, 26][c as usize],
        c => c,
    };
    let condition = input.condition.map(|c| {
        if input.bad_condition_length {
            c
        } else {
            binarise(cycle(&c, n, 0))
        }
    });
    let cond = condition.as_deref();
    let markers = bits(&input.markers, n);
    let max_steps = input.max_steps.map(u64::from);

    if let Ok(w) = watershed::topological_watershed(&img, &s, connectivity) {
        assert_eq!(w.len(), n);
        assert!(
            w.iter().zip(&img).all(|(a, b)| a <= b),
            "watershed: at most the input"
        );
    }
    if let Ok(basins) = watershed::watershed_basins(&img, &markers, &s, connectivity) {
        assert_eq!(basins.len(), n);
        assert!(
            (0..n).all(|i| !markers[i] || basins[i] > 0),
            "a marker outside the basins"
        );
    }
    if let Ok(lines) = watershed::watershed_lines(&img, &markers, &s, connectivity) {
        assert_eq!(lines.len(), n);
        assert!(
            (0..n).all(|i| !(lines[i] && markers[i])),
            "watershed lines on a marker"
        );
    }

    let low = |i: usize| cond.map_or(0, |c| c[i]);
    let high = |i: usize| cond.map_or(255, |c| c[i]);
    let section_adjacency = match connectivity {
        4 | 6 => Adjacency::Large,
        _ => Adjacency::Small,
    };
    let object: Vec<bool> = img.iter().map(|&v| v == 255).collect();
    let binary = input.binary && cond.is_none_or(|c| c.iter().all(|&v| v == 0 || v == 255));
    let results = [
        (
            "thinning",
            true,
            grayscale::homotopic_thinning(&img, &s, connectivity, cond, max_steps),
        ),
        (
            "thickening",
            false,
            grayscale::homotopic_thickening(&img, &s, connectivity, cond, max_steps),
        ),
        (
            "kernel",
            true,
            grayscale::homotopic_kernel(&img, &s, connectivity, cond),
        ),
    ];
    for (name, lowers, out) in results {
        let Ok(out) = out else { continue };
        assert_eq!(out.len(), n);
        for i in 0..n {
            if lowers {
                assert!(
                    out[i] <= img[i] && out[i] >= img[i].min(low(i)),
                    "{name}: value at {i}"
                );
            } else {
                assert!(
                    out[i] >= img[i] && out[i] <= img[i].max(high(i)),
                    "{name}: value at {i}"
                );
            }
            if on_border(i, &s) {
                assert_eq!(out[i], img[i], "{name}: border point {i} modified");
            }
        }
        if binary {
            assert!(out.iter().all(|&v| v == 0 || v == 255), "{name}: binary");
            let after: Vec<bool> = out.iter().map(|&v| v == 255).collect();
            assert_eq!(
                topology(&after, &s, section_adjacency),
                topology(&object, &s, section_adjacency),
                "{name} (connectivity {connectivity}): topology"
            );
        }
    }

    if let Ok(out) = grayscale::lambda_kernel(&img, &s, input.lambda, cond) {
        assert_eq!(out.len(), n);
        for i in 0..n {
            assert!(out[i] <= img[i], "lambda_kernel: value at {i}");
            if on_border(i, &s) {
                assert_eq!(out[i], img[i], "lambda_kernel: border point {i} modified");
            }
        }
    }
});
