// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Exact squared Euclidean distance to the background.
//!
//! A. Meijster, J. B. T. M. Roerdink, W. H. Hesselink, "A general algorithm
//! for computing distance transforms in linear time", Mathematical
//! Morphology and its Applications to Image and Signal Processing, 2000
//! (the algorithm used by pink26), in integers, one axis after the other.
//! The lines of an axis are independent and run in parallel.

use rayon::prelude::*;

use crate::grid::Padded;

/// Squared Euclidean distance of every point to the nearest background point.
///
/// The outside of the image is background: a point on the border of the
/// array is at distance 1. Background points get 0.
pub fn squared_distance(image: &[bool], shape: &[usize]) -> Vec<i64> {
    let padded = Padded::new(image, shape);
    let values = squared_distance_padded(&padded);
    padded.crop(&values).into_iter().map(i64::from).collect()
}

/// Squared distance on the padded grid (0 on the padding).
pub(crate) fn squared_distance_padded(padded: &Padded) -> Vec<i32> {
    let dim = padded.shape.len();
    let last = padded.shape[dim - 1];
    // Last axis: two sweeps give the distance along the row. Every row of the
    // padded image starts and ends with background, so the values are finite.
    let mut values: Vec<i64> = vec![0; padded.data.len()];
    values
        .par_chunks_mut(last)
        .zip(padded.data.par_chunks(last))
        .for_each(|(row, object)| {
            let mut d = 0i64;
            for (v, &o) in row.iter_mut().zip(object) {
                d = if o { d + 1 } else { 0 };
                *v = d;
            }
            let mut d = 0i64;
            for (v, &o) in row.iter_mut().zip(object).rev() {
                d = if o { d + 1 } else { 0 };
                *v = (*v).min(d);
                *v *= *v;
            }
        });
    // Other axes: lower envelope of the parabolas (x - i)^2 + f(i).
    for axis in (0..dim - 1).rev() {
        let n = padded.shape[axis];
        let stride = padded.strides[axis] as usize;
        let block = n * stride; // one block holds the `stride` lines of an outer index
        let lines: Vec<(usize, usize)> = (0..values.len() / block)
            .flat_map(|outer| (0..stride).map(move |inner| (outer, inner)))
            .collect();
        let shared = SharedValues(values.as_mut_ptr());
        lines.par_chunks(64).for_each_init(
            || {
                (
                    vec![0i64; n],
                    vec![0i64; n],
                    vec![0usize; n],
                    vec![0usize; n],
                )
            },
            |(f, out, s, t), chunk| {
                for &(outer, inner) in chunk {
                    let start = outer * block + inner;
                    // SAFETY: the lines of one axis are disjoint sets of indices.
                    unsafe {
                        for k in 0..n {
                            f[k] = *shared.get(start + k * stride);
                        }
                        envelope(f, out, s, t);
                        for k in 0..n {
                            *shared.get(start + k * stride) = out[k];
                        }
                    }
                }
            },
        );
    }
    values.into_iter().map(|v| v as i32).collect()
}

/// Raw pointer to the values, shared by the threads that write disjoint lines.
#[derive(Clone, Copy)]
struct SharedValues(*mut i64);
unsafe impl Send for SharedValues {}
unsafe impl Sync for SharedValues {}

impl SharedValues {
    /// # Safety
    /// `i` must be in bounds and written by one thread only.
    #[allow(clippy::mut_from_ref)]
    unsafe fn get(&self, i: usize) -> &mut i64 {
        unsafe { &mut *self.0.add(i) }
    }
}

/// Meijster's second phase on one line: out[x] = min_i (x - i)^2 + f[i].
fn envelope(f: &[i64], out: &mut [i64], s: &mut [usize], t: &mut [usize]) {
    let n = f.len();
    let value = |x: usize, i: usize| (x as i64 - i as i64).pow(2) + f[i];
    // First abscissa where the parabola of u is below the one of i (i < u).
    let separation = |i: usize, u: usize| {
        let (i64_, u64_) = (i as i64, u as i64);
        (u64_ * u64_ - i64_ * i64_ + f[u] - f[i]).div_euclid(2 * (u64_ - i64_))
    };
    let mut q = 0usize;
    s[0] = 0;
    t[0] = 0;
    for u in 1..n {
        while value(t[q], s[q]) > value(t[q], u) {
            if q == 0 {
                break;
            }
            q -= 1;
        }
        if value(t[q], s[q]) > value(t[q], u) {
            // q == 0 and u is better from the start of the line.
            s[0] = u;
            continue;
        }
        let w = 1 + separation(s[q], u);
        if w < n as i64 {
            q += 1;
            s[q] = u;
            t[q] = w as usize;
        }
    }
    for x in (0..n).rev() {
        out[x] = value(x, s[q]);
        if x == t[q] && q > 0 {
            q -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_force(image: &[bool], shape: &[usize]) -> Vec<i64> {
        let padded = Padded::new(image, shape);
        let coords = |mut i: usize| {
            let mut c = vec![0i64; padded.shape.len()];
            for a in (0..padded.shape.len()).rev() {
                c[a] = (i % padded.shape[a]) as i64;
                i /= padded.shape[a];
            }
            c
        };
        let background: Vec<Vec<i64>> = (0..padded.data.len())
            .filter(|&i| !padded.data[i])
            .map(coords)
            .collect();
        let values: Vec<i64> = (0..padded.data.len())
            .map(|i| {
                let p = coords(i);
                background
                    .iter()
                    .map(|b| {
                        b.iter()
                            .zip(&p)
                            .map(|(x, y)| (x - y) * (x - y))
                            .sum::<i64>()
                    })
                    .min()
                    .unwrap()
            })
            .collect();
        padded.crop(&values)
    }

    #[test]
    fn matches_brute_force_on_random_images() {
        let mut state = 0x9E37_79B9u64;
        for (trial, shape) in [vec![9, 13], vec![1, 7], vec![6, 5, 7]]
            .iter()
            .cycle()
            .take(30)
            .enumerate()
        {
            let size: usize = shape.iter().product();
            let image: Vec<bool> = (0..size)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state % 10 < 7 + (trial % 3) as u64
                })
                .collect();
            assert_eq!(
                squared_distance(&image, shape),
                brute_force(&image, shape),
                "{shape:?}"
            );
        }
    }
}
