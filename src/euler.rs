// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Euler characteristic, connected components and Betti numbers.

use crate::Adjacency;
use crate::grid::Padded;

/// Euler characteristic of the object for the adjacency of the object.
///
/// Large adjacency (8, 26, 80): union of the closed unit cubes of the points.
/// Small adjacency (4, 6, 8): cubical complex built on the points themselves,
/// sum over the subsets S of the axes of (-1)^|S| times the number of unit
/// cells spanned by S whose 2^|S| corners all belong to the object.
/// In 2D both give objects - holes; in 3D, objects - tunnels + cavities.
pub fn euler_characteristic(image: &[bool], shape: &[usize], adjacency: Adjacency) -> i64 {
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
        euler += if axes.len() % 2 == 0 { cells } else { -cells };
    }
    euler
}

/// Number of connected components of the points equal to `value` in the
/// padded image, with the given adjacency; the padding counts as background.
fn components(padded: &Padded, value: bool, adjacency: Adjacency) -> usize {
    let offsets: Vec<isize> = match adjacency {
        Adjacency::Large => padded.offsets(),
        Adjacency::Small => padded.strides.iter().flat_map(|&s| [s, -s]).collect(),
    };
    let size = padded.data.len();
    let mut seen = vec![false; size];
    let mut count = 0;
    let mut stack = Vec::new();
    for start in 0..size {
        if seen[start] || padded.data[start] != value {
            continue;
        }
        count += 1;
        seen[start] = true;
        stack.push(start);
        while let Some(x) = stack.pop() {
            for &o in &offsets {
                let y = x as isize + o;
                if y < 0 || y >= size as isize {
                    continue;
                }
                let y = y as usize;
                // Offsets wrap around rows at the border of the padded image:
                // only follow neighbours whose coordinates differ by at most 1.
                if !seen[y] && padded.data[y] == value && close(x, y, &padded.shape) {
                    seen[y] = true;
                    stack.push(y);
                }
            }
        }
    }
    count
}

fn close(x: usize, y: usize, shape: &[usize]) -> bool {
    let (mut x, mut y) = (x, y);
    for &n in shape.iter().rev() {
        if (x % n).abs_diff(y % n) > 1 {
            return false;
        }
        x /= n;
        y /= n;
    }
    true
}

/// Topology of a 2D or 3D object: (objects, holes, cavities, Euler).
///
/// `holes` is the number of holes in 2D and of tunnels in 3D (first Betti
/// number); `cavities` is 0 in 2D and the number of cavities in 3D.
pub fn topology(image: &[bool], shape: &[usize], adjacency: Adjacency) -> (i64, i64, i64, i64) {
    let padded = Padded::new(image, shape);
    let objects = components(&padded, true, adjacency) as i64;
    // The background uses the other adjacency; its outer component is not a hole.
    let enclosed = components(&padded, false, adjacency.complement()) as i64 - 1;
    let euler = euler_characteristic(image, shape, adjacency);
    match shape.len() {
        2 => (objects, enclosed, 0, euler),
        _ => (objects, objects + enclosed - euler, enclosed, euler),
    }
}

fn unravel(mut index: usize, shape: &[usize], point: &mut [usize]) {
    for axis in (0..shape.len()).rev() {
        point[axis] = index % shape[axis];
        index /= shape[axis];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            assert_eq!(topology(&image, &shape, adjacency), (1, 1, 0, 0));
        }
    }

    #[test]
    fn diagonal_pixels_depend_on_the_adjacency() {
        // Two pixels touching by a corner: one object (8) or two (4).
        let image = [true, false, false, true];
        assert_eq!(topology(&image, &[2, 2], Adjacency::Large), (1, 0, 0, 1));
        assert_eq!(topology(&image, &[2, 2], Adjacency::Small), (2, 0, 0, 2));
    }

    #[test]
    fn hollow_cube_has_a_cavity_and_a_tube_a_tunnel() {
        let shape = [5, 5, 5];
        let mut hollow = vec![true; 125];
        hollow[2 * 25 + 2 * 5 + 2] = false;
        for adjacency in [Adjacency::Large, Adjacency::Small] {
            assert_eq!(topology(&hollow, &shape, adjacency), (1, 0, 1, 2));
        }
        let mut tube = vec![true; 125];
        for z in 0..5 {
            tube[z * 25 + 2 * 5 + 2] = false;
        }
        for adjacency in [Adjacency::Large, Adjacency::Small] {
            assert_eq!(topology(&tube, &shape, adjacency), (1, 1, 0, 0));
        }
    }
}
