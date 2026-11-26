// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Images surrounded by one layer of background, and their neighbour offsets.
//!
//! Every operator works on a padded copy: the outside of the image belongs to
//! the background, and every point of the original image has its full
//! neighbourhood inside the copy, so no bound test is needed. Copies and
//! traversals go row by row (the last axis is contiguous in both arrays).

use rayon::prelude::*;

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
        let mut padded = Padded {
            data: vec![false; padded_shape.iter().product()],
            shape: padded_shape,
            strides,
        };
        let width = padded.width();
        let starts: Vec<usize> = padded.row_starts().collect();
        for (row, start) in starts.into_iter().enumerate() {
            padded.data[start..start + width]
                .copy_from_slice(&image[row * width..(row + 1) * width]);
        }
        padded
    }

    /// Length of a row of the original image (its last axis).
    pub fn width(&self) -> usize {
        self.shape[self.shape.len() - 1] - 2
    }

    /// Number of points of the original image.
    pub fn original_size(&self) -> usize {
        self.shape.iter().map(|&n| n - 2).product()
    }

    /// Padded index of the first point of each row of the original image.
    pub fn row_starts(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.original_size() / self.width().max(1)).map(|row| self.row_start(row))
    }

    /// Padded index of the first point of row `row` of the original image.
    pub fn row_start(&self, mut row: usize) -> usize {
        let dim = self.shape.len();
        let mut start = self.strides[dim - 1]; // column 1
        for axis in (0..dim - 1).rev() {
            let n = self.shape[axis] - 2;
            start += (row % n + 1) as isize * self.strides[axis];
            row /= n;
        }
        start as usize
    }

    /// Padded indices of the original points, in raster order.
    pub fn interior(&self) -> impl Iterator<Item = usize> + '_ {
        let width = self.width();
        self.row_starts()
            .flat_map(move |start| start..start + width)
    }

    /// Values of `values` (indexed like the padded image) on the original points.
    pub fn crop<T: Copy + Default + Send + Sync>(&self, values: &[T]) -> Vec<T> {
        let width = self.width();
        let mut out = vec![T::default(); self.original_size()];
        if width > 0 {
            out.par_chunks_mut(width)
                .enumerate()
                .for_each(|(row, chunk)| {
                    let start = self.row_start(row);
                    chunk.copy_from_slice(&values[start..start + width]);
                });
        }
        out
    }

    /// `f(padded index)` for every original point, in raster order, in parallel.
    pub fn map<T: Copy + Default + Send>(&self, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
        let width = self.width();
        let mut out = vec![T::default(); self.original_size()];
        if width > 0 {
            out.par_chunks_mut(width)
                .enumerate()
                .for_each(|(row, chunk)| {
                    let start = self.row_start(row);
                    for (column, value) in chunk.iter_mut().enumerate() {
                        *value = f(start + column);
                    }
                });
        }
        out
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

/// Neighbourhood of the padded point `x`, one bit per neighbour (any dimension).
#[inline]
pub(crate) fn configuration(data: &[bool], x: usize, offsets: &[isize]) -> u128 {
    let mut bits = 0u128;
    for (bit, &offset) in offsets.iter().enumerate() {
        bits |= (data[(x as isize + offset) as usize] as u128) << bit;
    }
    bits
}

/// Neighbourhood of the padded point `x` in 2D or 3D (at most 26 bits).
#[inline]
pub(crate) fn configuration32(data: &[bool], x: usize, offsets: &[isize]) -> u32 {
    let mut bits = 0u32;
    for (bit, &offset) in offsets.iter().enumerate() {
        bits |= (data[(x as isize + offset) as usize] as u32) << bit;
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
