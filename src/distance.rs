// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Exact squared Euclidean distance to the background.
//!
//! Separable lower envelope of parabolas (P. F. Felzenszwalb and
//! D. P. Huttenlocher, "Distance transforms of sampled functions", Theory of
//! Computing 8, 2012), which gives the same exact values as Meijster et al.
//! (2000), used by pink26.

use crate::grid::Padded;

/// Squared Euclidean distance of every point to the nearest background point.
///
/// The outside of the image is background: a point on the border of the
/// array is at distance 1. Background points get 0.
pub fn squared_distance(image: &[bool], shape: &[usize]) -> Vec<i64> {
    let padded = Padded::new(image, shape);
    const FAR: f64 = 1e30;
    let mut values: Vec<f64> = padded
        .data
        .iter()
        .map(|&p| if p { FAR } else { 0.0 })
        .collect();
    let dim = padded.shape.len();
    let total = values.len();
    let mut line = Vec::new();
    let mut result = Vec::new();
    for axis in 0..dim {
        let n = padded.shape[axis];
        let stride = padded.strides[axis] as usize;
        // Every line along `axis` starts at an index whose coordinate on `axis` is 0.
        for start in (0..total).filter(|&i| (i / stride) % n == 0) {
            line.clear();
            line.extend((0..n).map(|k| values[start + k * stride]));
            lower_envelope(&line, &mut result);
            for (k, &v) in result.iter().enumerate() {
                values[start + k * stride] = v;
            }
        }
    }
    padded.crop(&values).into_iter().map(|v| v as i64).collect()
}

/// One-dimensional squared distance transform of the sampled function `f`.
fn lower_envelope(f: &[f64], d: &mut Vec<f64>) {
    let n = f.len();
    let mut v = vec![0usize; n]; // abscissas of the parabolas of the envelope
    let mut z = vec![0f64; n + 1]; // limits between them
    let mut k = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        let intersection = |p: usize| {
            ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * (q as f64 - p as f64))
        };
        let mut s = intersection(v[k]);
        while s <= z[k] {
            k -= 1; // z[0] is minus infinity: the loop stops at k = 0
            s = intersection(v[k]);
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }
    d.clear();
    let mut k = 0;
    for q in 0..n {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let p = v[k];
        d.push((q as f64 - p as f64).powi(2) + f[p]);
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
