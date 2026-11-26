// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Images surrounded by one layer of background, and their neighbour offsets.
//!
//! Every operator works on a padded copy: the outside of the image belongs to
//! the background, and every point of the original image has its full
//! neighbourhood inside the copy, so no bound test is needed.

use crate::cube::neighbour_bit;

/// Binary image padded by one layer of background on every side.
pub(crate) struct Padded {
    pub data: Vec<bool>,
    /// Shape of the padded image.
    pub shape: Vec<usize>,
    /// Strides of the padded image, in points (row-major).
    pub strides: Vec<isize>,
}

impl Padded {
    pub fn new(image: &[bool], shape: &[usize]) -> Self {
        let padded_shape: Vec<usize> = shape.iter().map(|&n| n + 2).collect();
        let strides = strides(&padded_shape);
        let mut data = vec![false; padded_shape.iter().product()];
        for (original, padded) in interior(shape.to_vec(), &strides).enumerate() {
            data[padded] = image[original];
        }
        Padded {
            data,
            shape: padded_shape,
            strides,
        }
    }

    /// Padded indices of the original points, in raster order.
    pub fn interior(&self) -> impl Iterator<Item = usize> + '_ {
        let original: Vec<usize> = self.shape.iter().map(|&n| n - 2).collect();
        interior(original, &self.strides)
    }

    /// Values of `values` (indexed like the padded image) on the original points.
    pub fn crop<T: Copy>(&self, values: &[T]) -> Vec<T> {
        self.interior().map(|i| values[i]).collect()
    }

    /// Index offsets of the 3^d - 1 neighbours, in the bit order of the cube.
    pub fn offsets(&self) -> Vec<isize> {
        let dim = self.shape.len();
        let count = 3usize.pow(dim as u32);
        let centre = (count - 1) / 2;
        let mut offsets = vec![0isize; count - 1];
        for k in (0..count).filter(|&k| k != centre) {
            offsets[neighbour_bit(k, centre)] = (0..dim)
                .map(|axis| ((k / 3usize.pow(axis as u32) % 3) as isize - 1) * self.strides[axis])
                .sum();
        }
        offsets
    }
}

/// Neighbourhood of the padded point `x`, one bit per neighbour.
#[inline]
pub(crate) fn configuration(data: &[bool], x: usize, offsets: &[isize]) -> u128 {
    let mut bits = 0u128;
    for (bit, &offset) in offsets.iter().enumerate() {
        if data[(x as isize + offset) as usize] {
            bits |= 1u128 << bit;
        }
    }
    bits
}

/// Row-major strides of an array of shape `shape`.
pub(crate) fn strides(shape: &[usize]) -> Vec<isize> {
    let mut strides = vec![1isize; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1] as isize;
    }
    strides
}

/// Padded indices (strides `strides`) of the points of an image of shape `shape`.
fn interior(shape: Vec<usize>, strides: &[isize]) -> impl Iterator<Item = usize> + '_ {
    let total: usize = shape.iter().product();
    (0..total).map(move |mut index| {
        let mut padded = 0isize;
        for axis in (0..shape.len()).rev() {
            padded += (index % shape[axis] + 1) as isize * strides[axis];
            index /= shape[axis];
        }
        padded as usize
    })
}
