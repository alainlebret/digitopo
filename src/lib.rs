// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! digitopo: digital topology operators for binary images in 2D, 3D and 4D.
//!
//! Simple points
//! -------------
//!
//! The test follows the cubical-complex characterization of
//! M. Couprie and G. Bertrand, "New characterizations of simple points in 2D,
//! 3D and 4D discrete spaces", IEEE TPAMI 31(4):637-648, 2009 (Theorem 15).
//!
//! A pixel (voxel, 4D voxel) is a closed unit d-cube f. Its *attachment* A is
//! the set of faces of the boundary of f that also belong to another cube of
//! the object. For d in {2, 3, 4}, f is simple if and only if
//!   i)   A has exactly one connected component,
//!   ii)  the rest of the boundary of f has exactly one connected component,
//!   iii) the Euler characteristic of A is 1.
//! In 2D and 3D this is the classical (8, 4) and (26, 6) simplicity.
//!
//! Images are row-major (C order, as NumPy), with the last axis varying fastest.
//! Points outside the image belong to the background.

#[cfg(feature = "python")]
mod python;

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
}

impl Cube {
    /// Builds the tables of the unit cube of dimension `dim` (2, 3 or 4).
    pub fn new(dim: usize) -> Self {
        assert!((2..=4).contains(&dim), "the characterization holds for d = 2, 3, 4");
        let count = 3usize.pow(dim as u32);
        let centre = (count - 1) / 2;
        let digits = |code: usize| -> Vec<usize> {
            (0..dim).map(|axis| code / 3usize.pow(axis as u32) % 3).collect()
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

        Cube { dim, centre, face_dim, owners, covers }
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
    /// object; see [`configuration`] for the order of the neighbours.
    pub fn is_simple(&self, configuration: u128) -> bool {
        let count = self.face_dim.len();
        let mut in_attachment = [false; 81];
        let mut euler = 0i32;
        for g in (0..count).filter(|&g| g != self.centre) {
            if self.owners[g] & configuration != 0 {
                in_attachment[g] = true;
                euler += if self.face_dim[g] % 2 == 0 { 1 } else { -1 };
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
}

/// Bit of the neighbour of code `k` (the centre has no bit).
fn neighbour_bit(k: usize, centre: usize) -> usize {
    if k < centre { k } else { k - 1 }
}

fn find(parent: &mut [u8; 81], mut x: u8) -> u8 {
    while parent[x as usize] != x {
        parent[x as usize] = parent[parent[x as usize] as usize];
        x = parent[x as usize];
    }
    x
}

/// Number of points of an image of shape `shape`.
fn size(shape: &[usize]) -> usize {
    shape.iter().product()
}

fn unravel(mut index: usize, shape: &[usize], point: &mut [usize]) {
    for axis in (0..shape.len()).rev() {
        point[axis] = index % shape[axis];
        index /= shape[axis];
    }
}

/// Neighbourhood of `point`, one bit per neighbour.
///
/// The neighbour of offset (o_0, ..., o_{d-1}), each o_i in {-1, 0, 1}, has
/// code k = sum_i (o_i + 1) 3^i, and bit k (or k - 1 after the centre).
/// Axis 0 is the first axis of the array.
pub fn configuration(image: &[bool], shape: &[usize], point: &[usize]) -> u128 {
    let dim = shape.len();
    let count = 3usize.pow(dim as u32);
    let centre = (count - 1) / 2;
    let mut bits = 0u128;
    'neighbours: for k in (0..count).filter(|&k| k != centre) {
        let mut index = 0;
        for axis in 0..dim {
            let offset = (k / 3usize.pow(axis as u32) % 3) as isize - 1;
            let coordinate = point[axis] as isize + offset;
            if coordinate < 0 || coordinate >= shape[axis] as isize {
                continue 'neighbours; // outside: background
            }
            index = index * shape[axis] + coordinate as usize;
        }
        if image[index] {
            bits |= 1u128 << neighbour_bit(k, centre);
        }
    }
    bits
}

/// Mask of the simple points of a binary image of dimension 2, 3 or 4.
pub fn simple_points(image: &[bool], shape: &[usize]) -> Vec<bool> {
    assert_eq!(image.len(), size(shape));
    let cube = Cube::new(shape.len());
    let mut point = vec![0; shape.len()];
    (0..image.len())
        .map(|index| {
            image[index] && {
                unravel(index, shape, &mut point);
                cube.is_simple(configuration(image, shape, &point))
            }
        })
        .collect()
}

/// Sequential homotopic thinning.
///
/// Removes simple points one at a time, in raster order, until no removable
/// simple point is left. Each removal preserves topology, so the result has
/// the topology of the input. Points set in `keep` are never removed.
/// Without `keep`, an object without holes shrinks to a single point.
pub fn thin(image: &[bool], shape: &[usize], keep: Option<&[bool]>) -> Vec<bool> {
    assert_eq!(image.len(), size(shape));
    if let Some(keep) = keep {
        assert_eq!(keep.len(), image.len());
    }
    let cube = Cube::new(shape.len());
    let mut result = image.to_vec();
    let mut point = vec![0; shape.len()];
    loop {
        let mut changed = false;
        for index in 0..result.len() {
            if !result[index] || keep.is_some_and(|keep| keep[index]) {
                continue;
            }
            unravel(index, shape, &mut point);
            if cube.is_simple(configuration(&result, shape, &point)) {
                result[index] = false;
                changed = true;
            }
        }
        if !changed {
            return result;
        }
    }
}

/// Euler characteristic of the union of the closed unit cubes of the object.
///
/// In 2D it equals (8-connected objects) - (4-connected holes); in 3D,
/// objects - tunnels + cavities, with (26, 6) connectivity.
pub fn euler_characteristic(image: &[bool], shape: &[usize]) -> i64 {
    assert_eq!(image.len(), size(shape));
    let dim = shape.len();
    // Faces live on the doubled grid: odd coordinate = interval of a pixel,
    // even coordinate = end shared by two pixels.
    let grid: Vec<usize> = shape.iter().map(|&n| 2 * n + 1).collect();
    let mut face = vec![0; dim];
    let mut euler = 0i64;
    for code in 0..size(&grid) {
        unravel(code, &grid, &mut face);
        let odd = face.iter().filter(|&&c| c % 2 == 1).count();
        if touches_object(image, shape, &face, 0, 0) {
            euler += if odd % 2 == 0 { 1 } else { -1 };
        }
    }
    euler
}

/// True if a pixel of the object contains the face (recursive over the axes).
fn touches_object(image: &[bool], shape: &[usize], face: &[usize], axis: usize, index: usize) -> bool {
    if axis == shape.len() {
        return image[index];
    }
    let c = face[axis];
    let candidates: &[isize] = if c % 2 == 1 { &[0] } else { &[-1, 0] };
    candidates.iter().any(|&shift| {
        let p = (c / 2) as isize + shift;
        p >= 0
            && p < shape[axis] as isize
            && touches_object(image, shape, face, axis + 1, index * shape[axis] + p as usize)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Offsets of the neighbours of a 2D or 3D point, in bit order.
    fn offsets(dim: usize) -> Vec<Vec<isize>> {
        let count = 3usize.pow(dim as u32);
        (0..count)
            .filter(|&k| k != (count - 1) / 2)
            .map(|k| (0..dim).map(|a| (k / 3usize.pow(a as u32) % 3) as isize - 1).collect())
            .collect()
    }

    /// Number of components of the selected neighbours, under an adjacency
    /// given by a maximal number of non-zero coordinate differences.
    fn components(points: &[Vec<isize>], adjacency: usize) -> Vec<usize> {
        let mut label = vec![usize::MAX; points.len()];
        let mut next = 0;
        for start in 0..points.len() {
            if label[start] != usize::MAX {
                continue;
            }
            label[start] = next;
            let mut stack = vec![start];
            while let Some(p) = stack.pop() {
                for q in 0..points.len() {
                    let diff: Vec<isize> =
                        points[p].iter().zip(&points[q]).map(|(a, b)| (a - b).abs()).collect();
                    let adjacent = diff.iter().all(|&d| d <= 1)
                        && diff.iter().filter(|&&d| d == 1).count() <= adjacency;
                    if label[q] == usize::MAX && adjacent {
                        label[q] = next;
                        stack.push(q);
                    }
                }
            }
            next += 1;
        }
        label
    }

    /// Bertrand's topological numbers (PRL 15, 1994): T_n = number of
    /// n-components of X in N*, and T_m(bar) = number of m-components of the
    /// background in the geodesic neighbourhood that are m-adjacent to x.
    fn simple_by_topological_numbers(dim: usize, configuration: u128) -> bool {
        let all = offsets(dim);
        let object: Vec<Vec<isize>> = all
            .iter()
            .enumerate()
            .filter(|(b, _)| configuration >> b & 1 == 1)
            .map(|(_, p)| p.clone())
            .collect();
        // Background restricted to N8* in 2D, N18* in 3D.
        let background: Vec<Vec<isize>> = all
            .iter()
            .enumerate()
            .filter(|(b, p)| {
                configuration >> b & 1 == 0 && p.iter().filter(|&&c| c != 0).count() <= 2
            })
            .map(|(_, p)| p.clone())
            .collect();
        let object_labels = components(&object, dim); // 8 or 26
        let t_object = object_labels.iter().max().map_or(0, |m| m + 1);
        let background_labels = components(&background, 1); // 4 or 6
        let mut touching: Vec<usize> = background
            .iter()
            .zip(&background_labels)
            .filter(|(p, _)| p.iter().filter(|&&c| c != 0).count() == 1)
            .map(|(_, &l)| l)
            .collect();
        touching.sort();
        touching.dedup();
        t_object == 1 && touching.len() == 1
    }

    #[test]
    fn all_2d_configurations_match_topological_numbers() {
        let cube = Cube::new(2);
        for c in 0..256u128 {
            assert_eq!(cube.is_simple(c), simple_by_topological_numbers(2, c), "configuration {c}");
        }
    }

    /// Pseudo-random 3D configurations with varied densities.
    #[test]
    fn random_3d_configurations_match_topological_numbers() {
        let cube = Cube::new(3);
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for trial in 0..200_000u32 {
            let density = trial % 7; // 1/8 to 7/8 of the neighbours set
            let mut c = 0u128;
            for bit in 0..26 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                if state % 8 < density as u64 + 1 {
                    c |= 1 << bit;
                }
            }
            assert_eq!(cube.is_simple(c), simple_by_topological_numbers(3, c), "configuration {c:#x}");
        }
    }

    /// All 2^26 configurations. Run with:
    /// cargo test --release -- --ignored all_3d
    #[test]
    #[ignore]
    fn all_3d_configurations_match_topological_numbers() {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let total = 1u128 << 26;
        std::thread::scope(|scope| {
            for t in 0..threads as u128 {
                scope.spawn(move || {
                    let cube = Cube::new(3);
                    let mut c = t;
                    while c < total {
                        assert_eq!(cube.is_simple(c), simple_by_topological_numbers(3, c), "{c:#x}");
                        c += threads as u128;
                    }
                });
            }
        });
    }

    #[test]
    fn extreme_points_are_not_simple() {
        for dim in 2..=4 {
            let cube = Cube::new(dim);
            let full = (1u128 << cube.neighbour_count()) - 1;
            assert!(!cube.is_simple(0), "isolated point, d = {dim}");
            assert!(!cube.is_simple(full), "interior point, d = {dim}");
            assert!(cube.is_simple(1), "end of a line, d = {dim}");
        }
    }

    fn ring(rows: usize, columns: usize) -> Vec<bool> {
        let mut image = vec![false; rows * columns];
        for r in 2..rows - 2 {
            for c in 2..columns - 2 {
                let border = r < 5 || r >= rows - 5 || c < 5 || c >= columns - 5;
                image[r * columns + c] = border;
            }
        }
        image
    }

    #[test]
    fn thinning_keeps_one_object_and_one_hole() {
        let shape = [20, 30];
        let image = ring(20, 30);
        let thin_ring = thin(&image, &shape, None);
        assert_eq!(euler_characteristic(&image, &shape), 0);
        assert_eq!(euler_characteristic(&thin_ring, &shape), 0);
        assert!(thin_ring.iter().filter(|&&p| p).count() < image.iter().filter(|&&p| p).count());
        assert!(simple_points(&thin_ring, &shape).iter().all(|&s| !s));
    }

    #[test]
    fn thinning_a_square_leaves_one_point_unless_kept() {
        let shape = [9, 9];
        let mut image = vec![false; 81];
        for r in 2..7 {
            for c in 2..7 {
                image[r * 9 + c] = true;
            }
        }
        assert_eq!(thin(&image, &shape, None).iter().filter(|&&p| p).count(), 1);
        let mut keep = vec![false; 81];
        keep[2 * 9 + 2] = true;
        keep[6 * 9 + 6] = true;
        let kept = thin(&image, &shape, Some(&keep));
        assert!(kept[2 * 9 + 2] && kept[6 * 9 + 6]);
        assert_eq!(euler_characteristic(&kept, &shape), 1);
    }

    #[test]
    fn thinning_a_tube_keeps_its_tunnel() {
        let shape = [6, 12, 12];
        let mut volume = vec![false; size(&shape)];
        for z in 0..6 {
            for y in 2..10 {
                for x in 2..10 {
                    let wall = y < 4 || y >= 8 || x < 4 || x >= 8;
                    volume[(z * 12 + y) * 12 + x] = wall;
                }
            }
        }
        // A tube open at both ends: one object, one tunnel, no cavity.
        assert_eq!(euler_characteristic(&volume, &shape), 0);
        let thin_tube = thin(&volume, &shape, None);
        assert_eq!(euler_characteristic(&thin_tube, &shape), 0);
        assert!(thin_tube.iter().filter(|&&p| p).count() < 40);
    }
}
