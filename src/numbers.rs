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
use crate::error::{Result, check_image};
use crate::grid::{Padded, configuration32};

/// Neighbour graph of the 3^d - 1 neighbours of a point (d = 2 or 3).
/// Public only for the verification package (`verify/`, see `verification`).
#[doc(hidden)]
pub struct Neighbourhood {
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
    /// In 2D, (T, T bar) of the 256 configurations, large then small adjacency.
    table: Vec<[(u8, u8); 2]>,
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
            table: Vec::new(),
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
        if dim == 2 {
            neighbourhood.table = (0..256u32)
                .map(|c| {
                    [
                        neighbourhood.count(c, Adjacency::Large),
                        neighbourhood.count(c, Adjacency::Small),
                    ]
                })
                .collect();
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
    #[cfg(test)]
    pub fn numbers(&self, configuration: u128, adjacency: Adjacency) -> (u8, u8) {
        self.numbers32(configuration as u32, adjacency)
    }

    /// Same as [`Self::numbers`], for a configuration of at most 26 bits.
    #[inline]
    pub fn numbers32(&self, configuration: u32, adjacency: Adjacency) -> (u8, u8) {
        if self.table.is_empty() {
            self.count(configuration, adjacency)
        } else {
            self.table[(configuration & 0xff) as usize][adjacency as usize]
        }
    }

    fn count(&self, configuration: u32, adjacency: Adjacency) -> (u8, u8) {
        let object = configuration & self.all;
        let background = !object & self.all;
        let large = |set| Self::components(set, &self.adjacent, self.all);
        let small = |set| Self::components(set & self.geodesic, &self.face_adjacent, self.faces);
        match adjacency {
            Adjacency::Large => (large(object), small(background)),
            Adjacency::Small => (small(object), large(background)),
        }
    }

    /// Simplicity for either adjacency, the small one by duality. In 3D this
    /// is faster than the cube test, and equal to it on all 2^26
    /// configurations (test `all_3d_configurations_numbers_agree_with_cube`).
    #[inline]
    pub fn is_simple(&self, configuration: u32, adjacency: Adjacency) -> bool {
        match adjacency {
            Adjacency::Large => self.is_simple_large(configuration),
            Adjacency::Small => self.is_simple_large(!configuration & self.all),
        }
    }

    /// Simplicity for the large adjacency: T = 1, then T bar = 1 (stops at the first failure).
    #[inline]
    pub fn is_simple_large(&self, configuration: u32) -> bool {
        let object = configuration & self.all;
        let background = !object & self.all;
        object != 0
            && background & self.faces != 0
            && Self::components_up_to_two(object, &self.adjacent, self.all) == 1
            && Self::components_up_to_two(
                background & self.geodesic,
                &self.face_adjacent,
                self.faces,
            ) == 1
    }

    /// T > 1, without counting all the components.
    #[inline]
    pub fn t_above_one(&self, configuration: u32, adjacency: Adjacency) -> bool {
        let object = configuration & self.all;
        match adjacency {
            Adjacency::Large => Self::components_up_to_two(object, &self.adjacent, self.all) > 1,
            Adjacency::Small => {
                Self::components_up_to_two(object & self.geodesic, &self.face_adjacent, self.faces)
                    > 1
            }
        }
    }

    /// T bar > 1, without counting all the components.
    #[inline]
    pub fn t_bar_above_one(&self, configuration: u32, adjacency: Adjacency) -> bool {
        self.t_above_one(!configuration & self.all, adjacency.complement())
    }

    /// Like `components`, but stops counting at 2.
    #[inline]
    fn components_up_to_two(set: u32, adjacency: &[u32], touching: u32) -> u8 {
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
                if count == 2 {
                    return 2;
                }
            }
        }
        count
    }

    /// Number of object neighbours for the adjacency of the object.
    #[inline]
    pub fn neighbour_count(&self, configuration: u32, adjacency: Adjacency) -> u32 {
        let object = configuration & self.all;
        match adjacency {
            Adjacency::Large => object.count_ones(),
            Adjacency::Small => (object & self.faces).count_ones(),
        }
    }
}

/// Applies `f(is_object, configuration)` to every point of a 2D or 3D image, in parallel.
fn map_points<T: Copy + Default + Send>(
    image: &[bool],
    shape: &[usize],
    f: impl Fn(bool, u32) -> T + Sync,
) -> Result<Vec<T>> {
    let padded = Padded::new(image, shape);
    let offsets = padded.offsets();
    Ok(padded.map(|x| f(padded.data[x], configuration32(&padded.data, x, &offsets))))
}

/// The point functions handle 2D and 3D images.
fn check(image: &[bool], shape: &[usize]) -> Result<()> {
    check_image(image.len(), shape, 2..=3, "2D or 3D")
}

/// T and T bar of every point, object or background.
pub fn topological_numbers(
    image: &[bool],
    shape: &[usize],
    adjacency: Adjacency,
) -> Result<(Vec<u8>, Vec<u8>)> {
    check(image, shape)?;
    let neighbourhood = Neighbourhood::new(shape.len());
    Ok(
        map_points(image, shape, |_, c| neighbourhood.numbers32(c, adjacency))?
            .into_iter()
            .unzip(),
    )
}

/// Codes of `PointType` (pink26): 0 background, 1 simple, 2 multiple,
/// 3 separating, 4 isolated, 5 interior, 6 other. Rules applied in this order.
pub fn point_types(image: &[bool], shape: &[usize], adjacency: Adjacency) -> Result<Vec<u8>> {
    check(image, shape)?;
    let neighbourhood = Neighbourhood::new(shape.len());
    map_points(image, shape, |object, c| {
        if !object {
            return 0;
        }
        match neighbourhood.numbers32(c, adjacency) {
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
pub fn point_classes_3d(image: &[bool], shape: &[usize]) -> Result<Vec<u8>> {
    check_image(image.len(), shape, 3..=3, "3D")?;
    let neighbourhood = Neighbourhood::new(3);
    map_points(image, shape, |object, c| {
        if !object {
            return 0;
        }
        match neighbourhood.numbers32(c, Adjacency::Large) {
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
pub fn end_points(image: &[bool], shape: &[usize], adjacency: Adjacency) -> Result<Vec<bool>> {
    check(image, shape)?;
    let neighbourhood = Neighbourhood::new(shape.len());
    map_points(image, shape, |object, c| {
        object && neighbourhood.neighbour_count(c, adjacency) == 1
    })
}

/// Object points with T = 2 and exactly two object neighbours.
pub fn curve_points(image: &[bool], shape: &[usize], adjacency: Adjacency) -> Result<Vec<bool>> {
    check(image, shape)?;
    let neighbourhood = Neighbourhood::new(shape.len());
    map_points(image, shape, |object, c| {
        object
            && neighbourhood.neighbour_count(c, adjacency) == 2
            && neighbourhood.numbers32(c, adjacency).0 == 2
    })
}

/// Object points with at least three object neighbours.
pub fn junction_points(image: &[bool], shape: &[usize], adjacency: Adjacency) -> Result<Vec<bool>> {
    check(image, shape)?;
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
                            let (t, t_bar) = neighbourhood.numbers(c, adjacency);
                            let simple = (t, t_bar) == (1, 1);
                            assert_eq!(cube.is_simple_for(c, adjacency), simple, "{c:#x}");
                            assert_eq!(
                                neighbourhood.is_simple(c as u32, adjacency),
                                simple,
                                "{c:#x}"
                            );
                            assert_eq!(
                                neighbourhood.t_above_one(c as u32, adjacency),
                                t > 1,
                                "{c:#x}"
                            );
                            assert_eq!(
                                neighbourhood.t_bar_above_one(c as u32, adjacency),
                                t_bar > 1,
                                "{c:#x}"
                            );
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
            .filter(|&i| end_points(&y, &shape, Adjacency::Large).unwrap()[i])
            .collect();
        assert_eq!(ends, vec![2 * 11 + 2, 2 * 11 + 8, 8 * 11 + 5]);
        assert_eq!(
            curve_points(&y, &shape, Adjacency::Large)
                .unwrap()
                .iter()
                .filter(|&&p| p)
                .count(),
            6
        );
        let junctions = junction_points(&y, &shape, Adjacency::Large).unwrap();
        assert_eq!(
            (0..121).filter(|&i| junctions[i]).collect::<Vec<_>>(),
            vec![5 * 11 + 5]
        );
    }
}

#[cfg(test)]
mod timing {
    use super::*;
    use crate::cube::Cube;

    /// cargo test --release -- --ignored --nocapture time_3d_tests
    #[test]
    #[ignore]
    fn time_3d_tests() {
        let cube = Cube::new(3);
        let neighbourhood = Neighbourhood::new(3);
        let configs: Vec<u32> = (0..2_000_000u64)
            .map(|i| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 38) as u32 & ((1 << 26) - 1))
            .collect();
        let start = std::time::Instant::now();
        let a = configs
            .iter()
            .filter(|&&c| cube.is_simple(c as u128))
            .count();
        let cube_time = start.elapsed();
        let start = std::time::Instant::now();
        let b = configs
            .iter()
            .filter(|&&c| neighbourhood.count(c, Adjacency::Large) == (1, 1))
            .count();
        let numbers_time = start.elapsed();
        let start = std::time::Instant::now();
        let c = configs
            .iter()
            .filter(|&&c| neighbourhood.is_simple_large(c))
            .count();
        let early_time = start.elapsed();
        assert!(a == b && b == c);
        println!(
            "cube {cube_time:?}, numbers {numbers_time:?}, numbers with early exit {early_time:?} for 2e6"
        );
    }
}

/// Tables of Pink's 8-bit masks of a 2D neighbourhood (bit j: neighbour j
/// of Pink's `voisin` order, E, NE, N, NW, W, SW, S, SE): simplicity for
/// each adjacency of the object, and (T8, T4 bar) as in Pink's TopoTab.
/// Built once from [`Neighbourhood`], shared by the operators ported from
/// Pink (grey-level operators, parallel 2D thinnings, masks of the 3D ones).
#[doc(hidden)]
pub struct PinkMasks {
    /// `simple[adjacency as usize][mask]`.
    pub simple: [[bool; 256]; 2],
    /// (T8, T4 bar) of the 8-connected object of each mask.
    pub numbers: [(u8, u8); 256],
}

/// The tables of [`PinkMasks`], built on first use.
#[doc(hidden)]
pub fn pink_masks() -> &'static PinkMasks {
    static TABLES: std::sync::OnceLock<PinkMasks> = std::sync::OnceLock::new();
    TABLES.get_or_init(|| {
        let neighbourhood = Neighbourhood::new(2);
        let bits: Vec<u32> = crate::grid::order::PLANE
            .iter()
            .map(|&d| crate::grid::cube_bit(2, d))
            .collect();
        let config = |mask: usize| {
            (0..8)
                .filter(|&j| mask >> j & 1 == 1)
                .fold(0u32, |c, j| c | 1 << bits[j])
        };
        let mut tables = PinkMasks {
            simple: [[false; 256]; 2],
            numbers: [(0, 0); 256],
        };
        for mask in 0..256 {
            let c = config(mask);
            tables.simple[Adjacency::Large as usize][mask] =
                neighbourhood.is_simple(c, Adjacency::Large);
            tables.simple[Adjacency::Small as usize][mask] =
                neighbourhood.is_simple(c, Adjacency::Small);
            tables.numbers[mask] = neighbourhood.numbers32(c, Adjacency::Large);
        }
        tables
    })
}

#[cfg(test)]
mod pink_mask_tests {
    use super::*;

    #[test]
    fn mask_numbers_give_the_simplicity_of_the_8_connected_object() {
        let tables = pink_masks();
        for mask in 0..256 {
            let (t8, t4b) = tables.numbers[mask];
            assert_eq!(
                tables.simple[Adjacency::Large as usize][mask],
                t8 == 1 && t4b == 1
            );
        }
    }
}
