// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Decoding of the fuzz inputs shared by the targets.

#![allow(dead_code)]

use digitopo::Adjacency;
use digitopo::euler;

/// A small 2D (axes 0 to 12) or 3D (axes 0 to 7) shape.
pub fn shape(three_d: bool, axes: [u8; 3]) -> Vec<usize> {
    if three_d {
        axes.iter().map(|&a| (a % 8) as usize).collect()
    } else {
        axes[..2].iter().map(|&a| (a % 13) as usize).collect()
    }
}

/// `n` values taken from `bytes` in a cycle (`default` if `bytes` is empty).
pub fn cycle<T: Copy>(bytes: &[T], n: usize, default: T) -> Vec<T> {
    if bytes.is_empty() {
        vec![default; n]
    } else {
        (0..n).map(|i| bytes[i % bytes.len()]).collect()
    }
}

/// `n` bits taken from `bytes` in a cycle (false if `bytes` is empty).
pub fn bits(bytes: &[u8], n: usize) -> Vec<bool> {
    if bytes.is_empty() {
        return vec![false; n];
    }
    (0..n)
        .map(|i| (bytes[(i / 8) % bytes.len()] >> (i % 8)) & 1 == 1)
        .collect()
}

pub fn is_subset(a: &[bool], b: &[bool]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| !x || y)
}

pub fn topology(image: &[bool], shape: &[usize], adjacency: Adjacency) -> (i64, i64, i64, i64) {
    euler::topology(image, shape, adjacency).expect("topology of a valid image")
}

/// True if point `i` lies on the border of the image.
pub fn on_border(mut i: usize, shape: &[usize]) -> bool {
    let mut border = false;
    for &n in shape.iter().rev() {
        let c = i % n;
        i /= n;
        border |= c == 0 || c + 1 == n;
    }
    border
}
