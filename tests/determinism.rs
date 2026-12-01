// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! The results do not depend on the number of threads: every operator with a
//! parallel pass gives the same output in a pool of 1, 3 and 7 threads.

use digitopo::distance::{self, DistanceKind};
use digitopo::skeleton::{self, ParallelShape};
use digitopo::{Adjacency, euler, grayscale, numbers, watershed};

/// A smooth random binary image (noise blurred by a box of 5 points along
/// each axis, then a threshold), from a seed: objects with holes, tunnels
/// and thick parts.
fn blobs(shape: &[usize], seed: u64) -> Vec<bool> {
    let n: usize = shape.iter().product();
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut values: Vec<f64> = (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        })
        .collect();
    for axis in 0..shape.len() {
        let stride: usize = shape[axis + 1..].iter().product();
        let length = shape[axis];
        values = (0..n)
            .map(|i| {
                let c = i / stride % length;
                let (low, high) = (c.saturating_sub(2), (c + 2).min(length - 1));
                let sum: f64 = (low..=high)
                    .map(|k| values[i - c * stride + k * stride])
                    .sum();
                sum / (high - low + 1) as f64
            })
            .collect();
    }
    values.into_iter().map(|v| v > 0.5).collect()
}

/// `f` run in pools of 1, 3 and 7 threads: the three results are equal.
fn same_in_every_pool<T: PartialEq + std::fmt::Debug + Send>(name: &str, f: impl Fn() -> T + Sync) {
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a thread pool")
            .install(&f)
    };
    let one = run(1);
    for threads in [3, 7] {
        assert!(
            run(threads) == one,
            "{name}: the result depends on the number of threads"
        );
    }
}

#[test]
fn the_results_do_not_depend_on_the_number_of_threads() {
    for seed in 1..=3 {
        for shape in [vec![48usize, 64], vec![14, 16, 18]] {
            let image = blobs(&shape, seed);
            let dim = shape.len();
            for adjacency in [Adjacency::Large, Adjacency::Small] {
                same_in_every_pool("simple_points", || {
                    digitopo::simple_points(&image, &shape, adjacency).unwrap()
                });
                same_in_every_pool("point_types", || {
                    numbers::point_types(&image, &shape, adjacency).unwrap()
                });
                same_in_every_pool("euler_characteristic", || {
                    euler::euler_characteristic(&image, &shape, adjacency).unwrap()
                });
                same_in_every_pool("topology", || {
                    euler::topology(&image, &shape, adjacency).unwrap()
                });
                same_in_every_pool("curvilinear_skeleton", || {
                    skeleton::curvilinear_skeleton(&image, &shape, adjacency, None, None).unwrap()
                });
            }
            same_in_every_pool("squared_distance", || {
                distance::squared_distance(&image, &shape).unwrap()
            });
            let path = if dim == 2 {
                DistanceKind::D8
            } else {
                DistanceKind::D26
            };
            for kind in [DistanceKind::SquaredEuclidean, path] {
                same_in_every_pool("distance_map", || {
                    distance::distance_map(&image, &shape, kind).unwrap()
                });
            }
            for kind in [
                ParallelShape::Ultimate,
                ParallelShape::Curvilinear,
                ParallelShape::Surface,
            ] {
                for symmetric in [true, false] {
                    // Some combinations are not provided (an error, the same in every pool).
                    same_in_every_pool("parallel_skeleton", || {
                        skeleton::parallel_skeleton(&image, &shape, kind, symmetric, None, None)
                            .ok()
                    });
                }
            }
            let grey: Vec<u8> = image.iter().map(|&o| if o { 200 } else { 30 }).collect();
            let connectivity = if dim == 2 { 8 } else { 26 };
            same_in_every_pool("topological_watershed", || {
                watershed::topological_watershed(&grey, &shape, connectivity).unwrap()
            });
            same_in_every_pool("homotopic_kernel", || {
                grayscale::homotopic_kernel(&grey, &shape, connectivity, None).unwrap()
            });
        }
    }
}
