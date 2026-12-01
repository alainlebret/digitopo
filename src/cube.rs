// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Simplicity test of Couprie and Bertrand (IEEE TPAMI 31(4), 2009, Theorem 15).
//!
//! A pixel (voxel, 4D voxel) is a closed unit d-cube f. Its *attachment* A is
//! the set of faces of the boundary of f that also belong to another cube of
//! the object. For d in {2, 3, 4}, f is simple if and only if
//!   i)   A has exactly one connected component,
//!   ii)  the rest of the boundary of f has exactly one connected component,
//!   iii) the Euler characteristic of A is 1.
//! This is the (8, 4), (26, 6) or (80, 8) simplicity; the small adjacencies
//! follow by duality (see [`Cube::is_simple_for`]).

use crate::Adjacency;

/// Faces of the closed unit d-cube, with what the simplicity test needs.
///
/// A face is coded by d digits in {0, 1, 2}: digit 1 means "the whole unit
/// interval" along that axis, digits 0 and 2 mean "the lower or upper end".
/// The dimension of a face is its number of digits equal to 1, so the cube
/// itself is the face whose digits are all 1.
pub struct Cube {
    dim: usize,
    centre: usize,
    /// Dimension of each face.
    face_dim: Vec<u8>,
    /// For each face, the neighbours whose cube contains it (one bit each).
    owners: Vec<u128>,
    /// Pairs (g, h) of boundary faces such that g is a facet of h.
    covers: Vec<(u8, u8)>,
    /// In 2D, the answer for the 256 configurations (large adjacency).
    table: Vec<bool>,
}

impl Cube {
    /// Builds the tables of the unit cube of dimension `dim` (2, 3 or 4).
    ///
    /// # Panics
    ///
    /// If `dim` is not 2, 3 or 4: the characterization of Couprie and
    /// Bertrand does not hold beyond dimension 4 (their Theorem 19).
    pub fn new(dim: usize) -> Self {
        assert!(
            (2..=4).contains(&dim),
            "the characterization holds for d = 2, 3, 4"
        );
        let count = 3usize.pow(dim as u32);
        let centre = (count - 1) / 2;
        let digits = |code: usize| -> Vec<usize> {
            (0..dim)
                .map(|axis| code / 3usize.pow(axis as u32) % 3)
                .collect()
        };

        let face_dim = (0..count)
            .map(|g| digits(g).iter().filter(|&&c| c == 1).count() as u8)
            .collect();

        // The neighbour at offset o (digits o_i + 1) contains the face g when,
        // on every axis, the interval or end of g lies inside [o_i, o_i + 1].
        let mut owners = vec![0u128; count];
        for (g, owner) in owners.iter_mut().enumerate() {
            let face = digits(g);
            for k in (0..count).filter(|&k| k != centre) {
                let offset = digits(k);
                let inside = face.iter().zip(&offset).all(|(&c, &o)| match c {
                    0 => o <= 1,
                    1 => o == 1,
                    _ => o >= 1,
                });
                if inside {
                    *owner |= 1u128 << neighbour_bit(k, centre);
                }
            }
        }

        let mut covers = Vec::new();
        for h in (0..count).filter(|&h| h != centre) {
            let face = digits(h);
            for axis in (0..dim).filter(|&axis| face[axis] == 1) {
                let step = 3usize.pow(axis as u32);
                covers.push(((h - step) as u8, h as u8)); // lower end on this axis
                covers.push(((h + step) as u8, h as u8)); // upper end on this axis
            }
        }

        let mut cube = Cube {
            dim,
            centre,
            face_dim,
            owners,
            covers,
            table: Vec::new(),
        };
        if dim == 2 {
            cube.table = (0..256u128).map(|c| cube.is_simple(c)).collect();
        }
        cube
    }

    /// Dimension of the space.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of neighbours of a point: 8, 26 or 80.
    pub fn neighbour_count(&self) -> usize {
        self.face_dim.len() - 1
    }

    /// True if the point whose neighbours are given by `configuration` is simple.
    ///
    /// Bit b of `configuration` is set when the neighbour b belongs to the
    /// object; see `grid::configuration` for the order of the neighbours.
    pub fn is_simple(&self, configuration: u128) -> bool {
        let count = self.face_dim.len();
        let mut in_attachment = [false; 81];
        let mut euler = 0i32;
        for g in (0..count).filter(|&g| g != self.centre) {
            if self.owners[g] & configuration != 0 {
                in_attachment[g] = true;
                euler += if self.face_dim[g].is_multiple_of(2) {
                    1
                } else {
                    -1
                };
            }
        }
        if euler != 1 {
            return false; // condition iii)
        }

        // Connected components of A and of its complement in the boundary.
        // A face path can always be split into facet steps: A is closed and its
        // complement is open in the boundary.
        let mut parent: [u8; 81] = core::array::from_fn(|i| i as u8);
        for &(g, h) in &self.covers {
            if in_attachment[g as usize] == in_attachment[h as usize] {
                let (a, b) = (find(&mut parent, g), find(&mut parent, h));
                parent[a as usize] = b;
            }
        }
        let (mut inside, mut outside) = (0, 0);
        for g in (0..count).filter(|&g| g != self.centre) {
            if find(&mut parent, g as u8) == g as u8 {
                if in_attachment[g] {
                    inside += 1;
                } else {
                    outside += 1;
                }
            }
        }
        inside == 1 && outside == 1 // conditions i) and ii)
    }

    /// Configuration where every neighbour belongs to the object.
    pub fn full(&self) -> u128 {
        (1u128 << self.neighbour_count()) - 1
    }

    /// Simplicity for the large (8, 26, 80) or small (4, 6, 8) adjacency of the object.
    ///
    /// A point is simple for the small adjacency in X if and only if it is
    /// simple for the large adjacency in the complement of X plus the point:
    /// the topological numbers of the two situations are the same, swapped.
    pub fn is_simple_for(&self, configuration: u128, adjacency: Adjacency) -> bool {
        let configuration = match adjacency {
            Adjacency::Large => configuration,
            Adjacency::Small => !configuration & self.full(),
        };
        if self.table.is_empty() {
            self.is_simple(configuration)
        } else {
            // 2D: 8 neighbours; bits above them mean nothing.
            self.table[(configuration & 0xff) as usize]
        }
    }
}

/// Bit of the neighbour of code `k` (the centre has no bit).
pub(crate) fn neighbour_bit(k: usize, centre: usize) -> usize {
    if k < centre { k } else { k - 1 }
}

fn find(parent: &mut [u8; 81], mut x: u8) -> u8 {
    while parent[x as usize] != x {
        parent[x as usize] = parent[parent[x as usize] as usize];
        x = parent[x as usize];
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extreme_points_are_not_simple() {
        for dim in 2..=4 {
            let cube = Cube::new(dim);
            for adjacency in [Adjacency::Large, Adjacency::Small] {
                assert!(
                    !cube.is_simple_for(0, adjacency),
                    "isolated point, d = {dim}"
                );
                assert!(
                    !cube.is_simple_for(cube.full(), adjacency),
                    "interior point, d = {dim}"
                );
            }
            // The end of a line along the first axis (offset -1, 0, ..., 0).
            let end = 1u128
                << neighbour_bit(
                    (3usize.pow(dim as u32) - 1) / 2 - 1,
                    (3usize.pow(dim as u32) - 1) / 2,
                );
            assert!(cube.is_simple(end), "end of a line, d = {dim}");
        }
    }
}
