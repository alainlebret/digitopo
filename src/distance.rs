// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Distance maps: distance of every object point to the background.
//!
//! * Exact squared Euclidean distance: A. Meijster, J. B. T. M. Roerdink,
//!   W. H. Hesselink, "A general algorithm for computing distance transforms
//!   in linear time", Mathematical Morphology and its Applications to Image
//!   and Signal Processing, 2000 (the algorithm used by pink26), in
//!   integers, one axis after the other. The lines of an axis are
//!   independent and run in parallel.
//! * [`distance_map`]: the seven distances of pink26's `distance_map`. The
//!   path distances (5-7 chamfer, d4, d8, d6, d18, d26) are shortest paths
//!   in the grid of the image framed by one point of background, with Pink's
//!   neighbourhoods and weights (lchamfrein, ldist): two raster sweeps
//!   relax every object point from its neighbours (Rosenfeld and Pfaltz),
//!   repeated until nothing changes, as lchamfrein does. The fixed point of
//!   the relaxation is the shortest-path distance, so the values are those of
//!   Pink's breadth-first ldist as well.

use crate::error::{Error, Result, check_image};
use rayon::prelude::*;

use crate::grid::{Direction, Padded, order};

/// The distances of pink26's `distance_map`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistanceKind {
    /// Exact squared Euclidean distance (2D, 3D).
    SquaredEuclidean,
    /// 5-7 chamfer distance: 5 per face step, 7 per diagonal step (2D).
    Chamfer,
    /// Steps between face neighbours (2D).
    D4,
    /// Steps between the 8 neighbours (2D).
    D8,
    /// Steps between face neighbours (3D).
    D6,
    /// Steps between face and edge neighbours (3D).
    D18,
    /// Steps between the 26 neighbours (3D).
    D26,
}

impl DistanceKind {
    /// The kind of a pink26 code (`p26_distance_kind`: 0, 1, 4, 8, 6, 18, 26).
    pub fn from_code(code: u32) -> Option<Self> {
        Some(match code {
            0 => DistanceKind::SquaredEuclidean,
            1 => DistanceKind::Chamfer,
            4 => DistanceKind::D4,
            8 => DistanceKind::D8,
            6 => DistanceKind::D6,
            18 => DistanceKind::D18,
            26 => DistanceKind::D26,
            _ => return None,
        })
    }

    /// Whether the kind is defined in dimension `dim` (pink26's rule).
    pub fn accepts(self, dim: usize) -> bool {
        match self {
            DistanceKind::SquaredEuclidean => dim == 2 || dim == 3,
            DistanceKind::Chamfer | DistanceKind::D4 | DistanceKind::D8 => dim == 2,
            DistanceKind::D6 | DistanceKind::D18 | DistanceKind::D26 => dim == 3,
        }
    }

    /// Neighbours and weights of a path distance (Pink's neighbourhoods).
    fn steps(self) -> Vec<(Direction, u32)> {
        let unit = |connectivity| {
            order::pink(connectivity)
                .into_iter()
                .map(|d| (d, 1))
                .collect()
        };
        match self {
            DistanceKind::SquaredEuclidean => unreachable!("not a path distance"),
            // CHAM_4 = 5 for a face step, CHAM_8 = 7 for a diagonal step.
            DistanceKind::Chamfer => order::PLANE
                .iter()
                .map(|&d| (d, if d[1] == 0 || d[2] == 0 { 5 } else { 7 }))
                .collect(),
            DistanceKind::D4 => unit(4),
            DistanceKind::D8 => unit(8),
            DistanceKind::D6 => unit(6),
            DistanceKind::D18 => unit(18),
            DistanceKind::D26 => unit(26),
        }
    }
}

/// pink26's distance map of a 2D or 3D image (`kind` must accept its
/// dimension): 0 on the background, the distance on the object; the outside
/// of the image is background. `None` if a distance does not fit in `i32`
/// (pink26 refuses it).
pub fn distance_map(image: &[bool], shape: &[usize], kind: DistanceKind) -> Result<Vec<i32>> {
    check_image(image.len(), shape, 2..=3, "2D or 3D")?;
    if !kind.accepts(shape.len()) {
        return Err(Error::Argument(format!(
            "{kind:?} is not defined in {}D",
            shape.len()
        )));
    }
    let padded = Padded::new(image, shape);
    // Distances in u32 (4 bytes per point): a value above i32::MAX, or the
    // saturated u32::MAX, does not fit in pink26's int32.
    let values: Vec<u32> = match kind {
        DistanceKind::SquaredEuclidean => padded.crop(&squared_distance_padded_u32(&padded)?),
        _ => padded.crop(&path_distance_padded(&padded, &kind.steps())),
    };
    if values.iter().any(|&v| v > i32::MAX as u32) {
        return Err(Error::Overflow("a distance does not fit in int32".into()));
    }
    // Same size and alignment: the allocation is reused.
    Ok(values.into_iter().map(|v| v as i32).collect())
}

/// Shortest-path distance to the background on the padded grid, with the
/// weighted neighbours `steps`: raster sweeps until stability (0 on the
/// background and the padding).
fn path_distance_padded(padded: &Padded, steps: &[(Direction, u32)]) -> Vec<u32> {
    // The object never touches the padding, so the neighbours of an object
    // point are always in the grid. A forward sweep reads the neighbours
    // already visited (negative offsets), a backward sweep the others.
    let weighted: Vec<(isize, u32)> = steps.iter().map(|&(d, w)| (padded.offset(d), w)).collect();
    let forward: Vec<(isize, u32)> = weighted.iter().copied().filter(|&(o, _)| o < 0).collect();
    let backward: Vec<(isize, u32)> = weighted.iter().copied().filter(|&(o, _)| o > 0).collect();
    const INFINITE: u32 = u32::MAX / 2;
    let object = &padded.data;
    let mut d: Vec<u32> = object
        .iter()
        .map(|&o| if o { INFINITE } else { 0 })
        .collect();
    let relax = |d: &mut [u32], x: usize, around: &[(isize, u32)]| -> bool {
        let mut best = d[x];
        for &(o, w) in around {
            best = best.min(d[(x as isize + o) as usize].saturating_add(w));
        }
        let changed = best < d[x];
        d[x] = best;
        changed
    };
    let mut unstable = true;
    while unstable {
        unstable = false;
        for x in 0..d.len() {
            if object[x] {
                unstable |= relax(&mut d, x, &forward);
            }
        }
        for x in (0..d.len()).rev() {
            if object[x] {
                unstable |= relax(&mut d, x, &backward);
            }
        }
    }
    d
}

/// Squared Euclidean distance of every point to the nearest background point.
///
/// The outside of the image is background: a point on the border of the
/// array is at distance 1. Background points get 0.
pub fn squared_distance(image: &[bool], shape: &[usize]) -> Result<Vec<i64>> {
    check_image(image.len(), shape, 2..=3, "2D or 3D")?;
    let padded = Padded::new(image, shape);
    Ok(padded.crop(&squared_distance_padded_typed::<i64>(&padded)?))
}

/// Squared distance on the padded grid (0 on the padding), in `i32`,
/// saturated at `i32::MAX` (the default priority of the skeletons).
pub(crate) fn squared_distance_padded(padded: &Padded) -> Result<Vec<i32>> {
    Ok(squared_distance_padded_u32(padded)?
        .into_iter()
        .map(|v| v.min(i32::MAX as u32) as i32)
        .collect())
}

/// Squared distance on the padded grid (0 on the padding), in `u32`
/// saturated at `u32::MAX`: 4 bytes per point instead of 8.
fn squared_distance_padded_u32(padded: &Padded) -> Result<Vec<u32>> {
    squared_distance_padded_typed::<u32>(padded)
}

/// Storage of the squared distances: the computation is in `i64`, the
/// values are kept in `Self`.
trait Squared: Copy + Default + Send + Sync {
    /// The stored value of a squared distance (saturated if it does not fit).
    fn store(value: i64) -> Self;
    fn load(self) -> i64;
}

impl Squared for i64 {
    #[inline]
    fn store(value: i64) -> Self {
        value
    }
    #[inline]
    fn load(self) -> i64 {
        self
    }
}

impl Squared for u32 {
    #[inline]
    fn store(value: i64) -> Self {
        u32::try_from(value).unwrap_or(u32::MAX)
    }
    #[inline]
    fn load(self) -> i64 {
        i64::from(self)
    }
}

/// Squared distance on the padded grid (0 on the padding).
///
/// An axis is at most 2^31 points long, so that `(x - i)^2 + f(i)` fits in
/// `i64` in the lower envelope (`f` is at most `u32::MAX`, or the squared
/// half length of a row for `i64`).
fn squared_distance_padded_typed<T: Squared>(padded: &Padded) -> Result<Vec<T>> {
    if padded.shape.iter().any(|&n| n > 1 << 31) {
        return Err(Error::Overflow(
            "an axis longer than 2^31 points: the squared distances do not fit in i64".into(),
        ));
    }
    let dim = padded.shape.len();
    let last = padded.shape[dim - 1];
    // Last axis: two sweeps give the distance along the row. Every row of the
    // padded image starts and ends with background, so the values are finite.
    let mut values: Vec<T> = vec![T::default(); padded.data.len()];
    values
        .par_chunks_mut(last)
        .zip(padded.data.par_chunks(last))
        .for_each_init(
            || vec![0i64; last],
            |forward, (row, object)| {
                let mut d = 0i64;
                for (v, &o) in forward.iter_mut().zip(object) {
                    d = if o { d + 1 } else { 0 };
                    *v = d;
                }
                let mut d = 0i64;
                for ((v, &f), &o) in row.iter_mut().zip(forward.iter()).zip(object).rev() {
                    d = if o { d + 1 } else { 0 };
                    let m = f.min(d);
                    *v = T::store(m * m);
                }
            },
        );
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
                    // SAFETY: `start + k * stride` (k < n) stays inside the
                    // block of `outer`, so inside `values`; the lines of one
                    // axis are disjoint sets of indices, each given to one
                    // thread, so no index is read or written by two threads.
                    #[allow(unsafe_code)]
                    unsafe {
                        for k in 0..n {
                            f[k] = shared.get(start + k * stride).load();
                        }
                        envelope(f, out, s, t);
                        for k in 0..n {
                            *shared.get(start + k * stride) = T::store(out[k]);
                        }
                    }
                }
            },
        );
    }
    Ok(values)
}

/// Raw pointer to the values, shared by the threads that write disjoint lines.
#[derive(Clone, Copy)]
struct SharedValues<T>(*mut T);
// SAFETY: the pointer is only used through `get`, whose callers write
// disjoint indices from different threads (one line of the axis each), and
// the vector it points to outlives the parallel loop that uses it.
#[allow(unsafe_code)]
unsafe impl<T: Send> Send for SharedValues<T> {}
// SAFETY: as above; no index is accessed by two threads.
#[allow(unsafe_code)]
unsafe impl<T: Send> Sync for SharedValues<T> {}

impl<T> SharedValues<T> {
    /// # Safety
    /// `i` must be in bounds and written by one thread only.
    #[allow(clippy::mut_from_ref, unsafe_code)]
    unsafe fn get(&self, i: usize) -> &mut T {
        unsafe { &mut *self.0.add(i) }
    }
}

/// Meijster's second phase on one line: `out[x] = min_i (x - i)^2 + f[i]`.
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

    /// Smallest `metric(point - background point)` over the padded background.
    fn brute_force_metric(
        image: &[bool],
        shape: &[usize],
        metric: impl Fn(&[i64]) -> i64,
    ) -> Vec<i64> {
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
                        let delta: Vec<i64> =
                            b.iter().zip(&p).map(|(x, y)| (x - y).abs()).collect();
                        metric(&delta)
                    })
                    .min()
                    .unwrap()
            })
            .collect();
        padded.crop(&values)
    }

    fn brute_force(image: &[bool], shape: &[usize]) -> Vec<i64> {
        brute_force_metric(image, shape, |d| d.iter().map(|x| x * x).sum())
    }

    fn random_images() -> Vec<(Vec<bool>, Vec<usize>)> {
        let mut state = 0x2545_F491u64;
        let mut images = Vec::new();
        for (trial, shape) in [vec![9, 13], vec![1, 7], vec![6, 5, 7], vec![1, 1, 4]]
            .iter()
            .cycle()
            .take(24)
            .enumerate()
        {
            let size: usize = shape.iter().product();
            let image = (0..size)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state % 10 < 6 + (trial % 4) as u64
                })
                .collect();
            images.push((image, shape.clone()));
        }
        images
    }

    type Metric = Box<dyn Fn(&[i64]) -> i64>;

    #[test]
    fn path_distances_match_their_formulas() {
        let max = |d: &[i64]| *d.iter().max().unwrap();
        let min = |d: &[i64]| *d.iter().min().unwrap();
        let sum = |d: &[i64]| d.iter().sum::<i64>();
        for (image, shape) in random_images() {
            let kinds: Vec<(DistanceKind, Metric)> = if shape.len() == 2 {
                vec![
                    (DistanceKind::D4, Box::new(sum)),
                    (DistanceKind::D8, Box::new(max)),
                    (
                        DistanceKind::Chamfer,
                        Box::new(move |d| 5 * max(d) + 2 * min(d)),
                    ),
                ]
            } else {
                vec![
                    (DistanceKind::D6, Box::new(sum)),
                    (DistanceKind::D26, Box::new(max)),
                    (
                        DistanceKind::D18,
                        Box::new(move |d| max(d).max((sum(d) + 1) / 2)),
                    ),
                ]
            };
            for (kind, metric) in kinds {
                let expected: Vec<i32> = brute_force_metric(&image, &shape, metric)
                    .into_iter()
                    .zip(&image)
                    .map(|(v, &o)| if o { v as i32 } else { 0 })
                    .collect();
                assert_eq!(
                    distance_map(&image, &shape, kind).unwrap(),
                    expected,
                    "{kind:?} {shape:?}"
                );
            }
            let squared: Vec<i32> = brute_force(&image, &shape)
                .into_iter()
                .map(|v| v as i32)
                .collect();
            assert_eq!(
                distance_map(&image, &shape, DistanceKind::SquaredEuclidean).unwrap(),
                squared
            );
        }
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
                squared_distance(&image, shape).unwrap(),
                brute_force(&image, shape),
                "{shape:?}"
            );
        }
    }
}
