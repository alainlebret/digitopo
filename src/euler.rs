// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Euler characteristic, connected components and Betti numbers.

use rayon::prelude::*;

use crate::Adjacency;
use crate::error::{Result, check_image};
use crate::grid::Padded;

/// Euler characteristic of the object for the adjacency of the object.
///
/// Large adjacency (8, 26, 80): union of the closed unit cubes of the points.
/// Small adjacency (4, 6, 8): cubical complex built on the points themselves.
/// In 2D both give objects - holes; in 3D, objects - tunnels + cavities.
///
/// Every face (cell) of the complex is counted once, in the window of
/// 2^d points whose first corner is its origin: a table gives the
/// contribution of each of the 2^(2^d) windows.
pub fn euler_characteristic(image: &[bool], shape: &[usize], adjacency: Adjacency) -> Result<i64> {
    check_image(image.len(), shape, 2..=4, "2D, 3D or 4D")?;
    Ok(euler_padded(&Padded::new(image, shape), adjacency))
}

pub(crate) fn euler_padded(padded: &Padded, adjacency: Adjacency) -> i64 {
    let dim = padded.shape.len();
    let table = window_table(dim, adjacency);
    let corners: Vec<isize> = (0..1usize << dim)
        .map(|e| {
            (0..dim)
                .filter(|&i| e >> i & 1 == 1)
                .map(|i| padded.strides[i])
                .sum()
        })
        .collect();
    let last = padded.shape[dim - 1];
    let rows = padded.data.len() / last;
    (0..rows)
        .into_par_iter()
        .map(|row| {
            // A window starts at a point whose coordinates are all below n - 1.
            let mut r = row;
            for axis in (0..dim - 1).rev() {
                if r % padded.shape[axis] == padded.shape[axis] - 1 {
                    return 0;
                }
                r /= padded.shape[axis];
            }
            let start = row * last;
            (start..start + last - 1)
                .map(|origin| {
                    let mut window = 0usize;
                    for (e, &o) in corners.iter().enumerate() {
                        window |= (padded.data[(origin as isize + o) as usize] as usize) << e;
                    }
                    table[window]
                })
                .sum::<i64>()
        })
        .sum()
}

/// Contribution of each window of 2^d points to the Euler characteristic,
/// built once per dimension (2 to 4) and adjacency: the 4D table has 65 536
/// entries and took about 4 ms to build on every call.
fn window_table(dim: usize, adjacency: Adjacency) -> &'static [i64] {
    static TABLES: [std::sync::OnceLock<Vec<i64>>; 6] = [const { std::sync::OnceLock::new() }; 6];
    let k = (dim - 2) * 2 + usize::from(adjacency == Adjacency::Small);
    TABLES[k].get_or_init(|| build_window_table(dim, adjacency))
}

/// Contribution of each window of 2^d points (bit e: corner e, whose bit i
/// says +1 along axis i) to the Euler characteristic.
fn build_window_table(dim: usize, adjacency: Adjacency) -> Vec<i64> {
    let corners = 1usize << dim;
    (0..1usize << corners)
        .map(|window| {
            let inside = |e: usize| window >> e & 1 == 1;
            (0..corners)
                .filter(|&axes| match adjacency {
                    // Face spanning `axes`: in the closure if a pixel around it is in the object.
                    Adjacency::Large => (0..corners).filter(|&e| e & axes == 0).any(inside),
                    // Cell spanning `axes`: all its corners are in the object.
                    Adjacency::Small => (0..corners).filter(|&e| e & !axes == 0).all(inside),
                })
                .map(|axes| if axes.count_ones() % 2 == 0 { 1 } else { -1 })
                .sum()
        })
        .collect()
}

/// Components of the interior points equal to `value`, with the given
/// adjacency: (number of components, number of them that touch the padding).
fn components(
    padded: &Padded,
    frame: &[bool],
    value: bool,
    adjacency: Adjacency,
) -> (usize, usize) {
    let offsets: Vec<isize> = match adjacency {
        Adjacency::Large => padded.offsets(),
        Adjacency::Small => padded.strides.iter().flat_map(|&s| [s, -s]).collect(),
    };
    let mut seen = vec![false; padded.data.len()];
    let (mut count, mut outer) = (0, 0);
    let mut stack = Vec::new();
    for start in padded.interior() {
        if seen[start] || padded.data[start] != value {
            continue;
        }
        count += 1;
        let mut touches = false;
        seen[start] = true;
        stack.push(start);
        while let Some(x) = stack.pop() {
            for &o in &offsets {
                let y = (x as isize + o) as usize; // x is interior: y is in the array
                if frame[y] {
                    touches = true;
                } else if !seen[y] && padded.data[y] == value {
                    seen[y] = true;
                    stack.push(y);
                }
            }
        }
        outer += touches as usize;
    }
    (count, outer)
}

/// Topology of a 2D or 3D object: (objects, holes, cavities, Euler).
///
/// `holes` is the number of holes in 2D and of tunnels in 3D (first Betti
/// number); `cavities` is 0 in 2D and the number of cavities in 3D.
pub fn topology(
    image: &[bool],
    shape: &[usize],
    adjacency: Adjacency,
) -> Result<(i64, i64, i64, i64)> {
    check_image(image.len(), shape, 2..=3, "2D or 3D")?;
    let padded = Padded::new(image, shape);
    let frame: Vec<bool> = Padded::new(&vec![true; image.len()], shape)
        .data
        .iter()
        .map(|&p| !p)
        .collect();
    let (objects, _) = components(&padded, &frame, true, adjacency);
    // The background uses the other adjacency; the components that reach the
    // outside are not holes.
    let (background, outer) = components(&padded, &frame, false, adjacency.complement());
    let (objects, enclosed) = (objects as i64, (background - outer) as i64);
    let euler = euler_padded(&padded, adjacency);
    Ok(match shape.len() {
        2 => (objects, enclosed, 0, euler),
        _ => (objects, objects + enclosed - euler, enclosed, euler),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Euler characteristic of the object for the adjacency of the object.
    ///
    /// Large adjacency (8, 26, 80): union of the closed unit cubes of the points.
    /// Small adjacency (4, 6, 8): cubical complex built on the points themselves,
    /// sum over the subsets S of the axes of (-1)^|S| times the number of unit
    /// cells spanned by S whose 2^|S| corners all belong to the object.
    /// In 2D both give objects - holes; in 3D, objects - tunnels + cavities.
    pub(super) fn reference_euler(image: &[bool], shape: &[usize], adjacency: Adjacency) -> i64 {
        match adjacency {
            Adjacency::Large => closed_cubes(image, shape),
            Adjacency::Small => point_cells(image, shape),
        }
    }

    fn closed_cubes(image: &[bool], shape: &[usize]) -> i64 {
        let dim = shape.len();
        // Faces live on the doubled grid: odd coordinate = interval of a pixel,
        // even coordinate = end shared by two pixels.
        let grid: Vec<usize> = shape.iter().map(|&n| 2 * n + 1).collect();
        let mut face = vec![0; dim];
        let mut euler = 0i64;
        for code in 0..grid.iter().product() {
            unravel(code, &grid, &mut face);
            let odd = face.iter().filter(|&&c| c % 2 == 1).count();
            if touches_object(image, shape, &face, 0, 0) {
                euler += if odd % 2 == 0 { 1 } else { -1 };
            }
        }
        euler
    }

    /// True if a pixel of the object contains the face (recursive over the axes).
    fn touches_object(
        image: &[bool],
        shape: &[usize],
        face: &[usize],
        axis: usize,
        index: usize,
    ) -> bool {
        if axis == shape.len() {
            return image[index];
        }
        let c = face[axis];
        let candidates: &[isize] = if c % 2 == 1 { &[0] } else { &[-1, 0] };
        candidates.iter().any(|&shift| {
            let p = (c / 2) as isize + shift;
            p >= 0
                && p < shape[axis] as isize
                && touches_object(
                    image,
                    shape,
                    face,
                    axis + 1,
                    index * shape[axis] + p as usize,
                )
        })
    }

    fn point_cells(image: &[bool], shape: &[usize]) -> i64 {
        let padded = Padded::new(image, shape);
        let dim = shape.len();
        let mut euler = 0i64;
        for subset in 0usize..1 << dim {
            let axes: Vec<usize> = (0..dim).filter(|&a| subset >> a & 1 == 1).collect();
            // Offsets of the 2^|S| corners of a cell spanned by the axes of S.
            let corners: Vec<isize> = (0usize..1 << axes.len())
                .map(|m| {
                    axes.iter()
                        .enumerate()
                        .filter(|&(j, _)| m >> j & 1 == 1)
                        .map(|(_, &a)| padded.strides[a])
                        .sum()
                })
                .collect();
            let cells = padded
                .interior()
                .filter(|&x| {
                    corners
                        .iter()
                        .all(|&o| padded.data[(x as isize + o) as usize])
                })
                .count() as i64;
            euler += if axes.len().is_multiple_of(2) {
                cells
            } else {
                -cells
            };
        }
        euler
    }

    fn unravel(mut index: usize, shape: &[usize], point: &mut [usize]) {
        for axis in (0..shape.len()).rev() {
            point[axis] = index % shape[axis];
            index /= shape[axis];
        }
    }

    #[test]
    fn window_tables_match_the_reference_on_random_images() {
        let mut state = 0x1234_5678u64;
        for shape in [vec![7, 9], vec![1, 6], vec![5, 6, 7], vec![3, 3, 3, 4]] {
            for trial in 0..20 {
                let size: usize = shape.iter().product();
                let image: Vec<bool> = (0..size)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        state % 10 < 3 + trial % 5
                    })
                    .collect();
                for adjacency in [Adjacency::Large, Adjacency::Small] {
                    assert_eq!(
                        euler_characteristic(&image, &shape, adjacency).unwrap(),
                        reference_euler(&image, &shape, adjacency),
                        "{shape:?} {adjacency:?}"
                    );
                }
            }
        }
    }

    fn ring() -> (Vec<bool>, [usize; 2]) {
        let (rows, columns) = (12, 14);
        let mut image = vec![false; rows * columns];
        for r in 2..10 {
            for c in 2..12 {
                image[r * columns + c] = !(4..8).contains(&r) || !(4..10).contains(&c);
            }
        }
        (image, [rows, columns])
    }

    #[test]
    fn ring_has_one_object_and_one_hole() {
        let (image, shape) = ring();
        for adjacency in [Adjacency::Large, Adjacency::Small] {
            assert_eq!(topology(&image, &shape, adjacency).unwrap(), (1, 1, 0, 0));
        }
    }

    #[test]
    fn diagonal_pixels_depend_on_the_adjacency() {
        // Two pixels touching by a corner: one object (8) or two (4).
        let image = [true, false, false, true];
        assert_eq!(
            topology(&image, &[2, 2], Adjacency::Large).unwrap(),
            (1, 0, 0, 1)
        );
        assert_eq!(
            topology(&image, &[2, 2], Adjacency::Small).unwrap(),
            (2, 0, 0, 2)
        );
    }

    #[test]
    fn hollow_cube_has_a_cavity_and_a_tube_a_tunnel() {
        let shape = [5, 5, 5];
        let mut hollow = vec![true; 125];
        hollow[2 * 25 + 2 * 5 + 2] = false;
        for adjacency in [Adjacency::Large, Adjacency::Small] {
            assert_eq!(topology(&hollow, &shape, adjacency).unwrap(), (1, 0, 1, 2));
        }
        let mut tube = vec![true; 125];
        for z in 0..5 {
            tube[z * 25 + 2 * 5 + 2] = false;
        }
        for adjacency in [Adjacency::Large, Adjacency::Small] {
            assert_eq!(topology(&tube, &shape, adjacency).unwrap(), (1, 1, 0, 0));
        }
    }
}
