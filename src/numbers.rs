// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Topological numbers and point classes (2D and 3D).
//!
//! G. Bertrand, "Simple points, topological numbers and geodesic
//! neighborhoods in cubic grids", Pattern Recognition Letters 15, 1994.
//! G. Malandain, G. Bertrand, N. Ayache, "Topological segmentation of
//! discrete surfaces", IJCV 10(2), 1993 (classes of 3D points).
//!
//! For an object with the large adjacency (8 or 26):
//!   T     = number of large-components of the object in N*(x);
//!   T bar = number of face-components of the background in the geodesic
//!           neighbourhood (N8* in 2D, N18* in 3D) that touch x by a face.
//! For the small adjacency (4 or 6) the roles are swapped.

use crate::Adjacency;
use crate::grid::{Padded, configuration};

/// Neighbour graph of the 3^d - 1 neighbours of a point (d = 2 or 3).
pub(crate) struct Neighbourhood {
    /// All neighbours.
    all: u32,
    /// Neighbours sharing a face with the centre (4 or 6).
    faces: u32,
    /// Neighbours sharing a face or an edge with the centre (8 in 2D, 18 in 3D).
    geodesic: u32,
    /// For each neighbour, the neighbours sharing a face with it.
    face_adjacent: Vec<u32>,
    /// For each neighbour, the neighbours touching it.
    adjacent: Vec<u32>,
}

impl Neighbourhood {
    pub fn new(dim: usize) -> Self {
        assert!(
            dim == 2 || dim == 3,
            "topological numbers are defined in 2D and 3D"
        );
        let count = 3usize.pow(dim as u32);
        let centre = (count - 1) / 2;
        let offsets: Vec<Vec<i32>> = (0..count)
            .filter(|&k| k != centre)
            .map(|k| {
                (0..dim)
                    .map(|a| (k / 3usize.pow(a as u32) % 3) as i32 - 1)
                    .collect()
            })
            .collect();
        let nonzero = |p: &[i32]| p.iter().filter(|&&c| c != 0).count();
        let mut neighbourhood = Neighbourhood {
            all: (1u32 << offsets.len()) - 1,
            faces: 0,
            geodesic: 0,
            face_adjacent: vec![0; offsets.len()],
            adjacent: vec![0; offsets.len()],
        };
        for (b, p) in offsets.iter().enumerate() {
            if nonzero(p) == 1 {
                neighbourhood.faces |= 1 << b;
            }
            if nonzero(p) <= 2 {
                neighbourhood.geodesic |= 1 << b;
            }
            for (c, q) in offsets.iter().enumerate().filter(|&(c, _)| c != b) {
                let diff: Vec<i32> = p.iter().zip(q).map(|(a, b)| (a - b).abs()).collect();
                if diff.iter().all(|&d| d <= 1) {
                    neighbourhood.adjacent[b] |= 1 << c;
                    if diff.iter().sum::<i32>() == 1 {
                        neighbourhood.face_adjacent[b] |= 1 << c;
                    }
                }
            }
        }
        neighbourhood
    }

    /// Number of components of `set` that contain a point of `touching`.
    fn components(set: u32, adjacency: &[u32], touching: u32) -> u8 {
        let (mut remaining, mut count) = (set, 0);
        while remaining != 0 {
            let seed = remaining & remaining.wrapping_neg();
            let (mut component, mut frontier) = (seed, seed);
            while frontier != 0 {
                let bit = frontier.trailing_zeros() as usize;
                frontier &= frontier - 1;
                let new = adjacency[bit] & set & !component;
                component |= new;
                frontier |= new;
            }
            remaining &= !component;
            if component & touching != 0 {
                count += 1;
            }
        }
        count
    }

    /// Topological numbers (T, T bar) of a point whose neighbours are `configuration`.
    pub fn numbers(&self, configuration: u128, adjacency: Adjacency) -> (u8, u8) {
        let object = configuration as u32 & self.all;
        let background = !object & self.all;
        let large = |set| Self::components(set, &self.adjacent, self.all);
        let small = |set| Self::components(set & self.geodesic, &self.face_adjacent, self.faces);
        match adjacency {
            Adjacency::Large => (large(object), small(background)),
            Adjacency::Small => (small(object), large(background)),
        }
    }

    /// Number of object neighbours for the adjacency of the object.
    pub fn neighbour_count(&self, configuration: u128, adjacency: Adjacency) -> u32 {
        let object = configuration as u32 & self.all;
        match adjacency {
            Adjacency::Large => object.count_ones(),
            Adjacency::Small => (object & self.faces).count_ones(),
        }
    }
}

/// Applies `f(is_object, configuration)` to every point of a 2D or 3D image.
fn map_points<T>(image: &[bool], shape: &[usize], mut f: impl FnMut(bool, u128) -> T) -> Vec<T> {
    let padded = Padded::new(image, shape);
    let offsets = padded.offsets();
    padded
        .interior()
        .map(|x| f(padded.data[x], configuration(&padded.data, x, &offsets)))
        .collect()
}

/// T and T bar of every point, object or background.
pub fn topological_numbers(
    image: &[bool],
    shape: &[usize],
    adjacency: Adjacency,
) -> (Vec<u8>, Vec<u8>) {
    let neighbourhood = Neighbourhood::new(shape.len());
    map_points(image, shape, |_, c| neighbourhood.numbers(c, adjacency))
        .into_iter()
        .unzip()
}

/// Codes of `PointType` (pink26): 0 background, 1 simple, 2 multiple,
/// 3 separating, 4 isolated, 5 interior, 6 other. Rules applied in this order.
pub fn point_types(image: &[bool], shape: &[usize], adjacency: Adjacency) -> Vec<u8> {
    let neighbourhood = Neighbourhood::new(shape.len());
    map_points(image, shape, |object, c| {
        if !object {
            return 0;
        }
        match neighbourhood.numbers(c, adjacency) {
            (1, 1) => 1,
            (t, _) if t > 2 => 2,
            (2, _) => 3,
            (0, _) => 4,
            (_, 0) => 5,
            _ => 6,
        }
    })
}

/// Codes of `PointClass3D` (pink26), for a 26-connected 3D object:
/// types A to I of Malandain, Bertrand and Ayache (1993), Table 1.
pub fn point_classes_3d(image: &[bool], shape: &[usize]) -> Vec<u8> {
    assert_eq!(shape.len(), 3);
    let neighbourhood = Neighbourhood::new(3);
    map_points(image, shape, |object, c| {
        if !object {
            return 0;
        }
        match neighbourhood.numbers(c, Adjacency::Large) {
            (_, 0) => 1, // A interior
            (0, _) => 2, // B isolated
            (1, 1) => 3, // C border
            (2, 1) => 4, // D curve
            (_, 1) => 5, // E curves junction
            (1, 2) => 6, // F surface
            (_, 2) => 7, // G surface-curve junction
            (1, _) => 8, // H surfaces junction
            _ => 9,      // I surfaces-curves junction
        }
    })
}

/// Object points with exactly one object neighbour.
pub fn end_points(image: &[bool], shape: &[usize], adjacency: Adjacency) -> Vec<bool> {
    let neighbourhood = Neighbourhood::new(shape.len());
    map_points(image, shape, |object, c| {
        object && neighbourhood.neighbour_count(c, adjacency) == 1
    })
}

/// Object points with T = 2 and exactly two object neighbours.
pub fn curve_points(image: &[bool], shape: &[usize], adjacency: Adjacency) -> Vec<bool> {
    let neighbourhood = Neighbourhood::new(shape.len());
    map_points(image, shape, |object, c| {
        object
            && neighbourhood.neighbour_count(c, adjacency) == 2
            && neighbourhood.numbers(c, adjacency).0 == 2
    })
}

/// Object points with at least three object neighbours.
pub fn junction_points(image: &[bool], shape: &[usize], adjacency: Adjacency) -> Vec<bool> {
    let neighbourhood = Neighbourhood::new(shape.len());
    map_points(image, shape, |object, c| {
        object && neighbourhood.neighbour_count(c, adjacency) >= 3
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cube::Cube;

    #[test]
    fn simple_iff_both_numbers_equal_one_in_2d() {
        let cube = Cube::new(2);
        let neighbourhood = Neighbourhood::new(2);
        for adjacency in [Adjacency::Large, Adjacency::Small] {
            for c in 0..256u128 {
                let simple = neighbourhood.numbers(c, adjacency) == (1, 1);
                assert_eq!(
                    cube.is_simple_for(c, adjacency),
                    simple,
                    "{c} {adjacency:?}"
                );
            }
        }
    }

    #[test]
    fn simple_iff_both_numbers_equal_one_in_3d_random() {
        let cube = Cube::new(3);
        let neighbourhood = Neighbourhood::new(3);
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        for trial in 0..300_000u32 {
            let density = (trial % 7) as u64 + 1;
            let mut c = 0u128;
            for bit in 0..26 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                if state % 8 < density {
                    c |= 1 << bit;
                }
            }
            for adjacency in [Adjacency::Large, Adjacency::Small] {
                let simple = neighbourhood.numbers(c, adjacency) == (1, 1);
                assert_eq!(
                    cube.is_simple_for(c, adjacency),
                    simple,
                    "{c:#x} {adjacency:?}"
                );
            }
        }
    }

    /// All 2^26 configurations, both adjacencies. Run with:
    /// cargo test --release -- --ignored all_3d
    #[test]
    #[ignore]
    fn all_3d_configurations_numbers_agree_with_cube() {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        std::thread::scope(|scope| {
            for t in 0..threads as u128 {
                scope.spawn(move || {
                    let cube = Cube::new(3);
                    let neighbourhood = Neighbourhood::new(3);
                    let mut c = t;
                    while c < 1 << 26 {
                        for adjacency in [Adjacency::Large, Adjacency::Small] {
                            let simple = neighbourhood.numbers(c, adjacency) == (1, 1);
                            assert_eq!(cube.is_simple_for(c, adjacency), simple, "{c:#x}");
                        }
                        c += threads as u128;
                    }
                });
            }
        });
    }

    #[test]
    fn y_shape_has_three_ends_one_junction_six_curve_points() {
        let mut y = vec![false; 121];
        y[5 * 11 + 5] = true;
        for k in 1..=3 {
            y[(5 + k) * 11 + 5] = true;
            y[(5 - k) * 11 + 5 - k] = true;
            y[(5 - k) * 11 + 5 + k] = true;
        }
        let shape = [11, 11];
        let ends: Vec<usize> = (0..121)
            .filter(|&i| end_points(&y, &shape, Adjacency::Large)[i])
            .collect();
        assert_eq!(ends, vec![2 * 11 + 2, 2 * 11 + 8, 8 * 11 + 5]);
        assert_eq!(
            curve_points(&y, &shape, Adjacency::Large)
                .iter()
                .filter(|&&p| p)
                .count(),
            6
        );
        let junctions = junction_points(&y, &shape, Adjacency::Large);
        assert_eq!(
            (0..121).filter(|&i| junctions[i]).collect::<Vec<_>>(),
            vec![5 * 11 + 5]
        );
    }
}
