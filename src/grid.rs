// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! The geometry shared by every operator: grids, frames, neighbour orders.
//!
//! * [`Grid`]: the shape of an image surrounded by a frame of `frame`
//!   points on every side (0, 1 or 2), and nothing else. It converts
//!   directions into index offsets, copies an image into the frame and
//!   back, and visits the points of the original image in raster order
//!   (in parallel when asked). The last axis is contiguous.
//! * [`Direction`]: a step `(dplane, drow, dcolumn)` (`dplane = 0` in 2D).
//!   Every order of neighbours is a list of directions ([`order`]): the bit
//!   order of the configurations ([`order::cube`]), and Pink's orders
//!   ([`order::pink`]), which decide the results of the operators ported
//!   from Pink. One list, many uses: index offsets ([`Grid::offsets`]),
//!   bits of a configuration ([`cube_bit`]), bounded neighbours of a grid
//!   without frame ([`Grid::neighbour`]).
//! * [`Padded`]: a binary image on a grid with a frame of one point of
//!   background: every point of the original image has its full
//!   neighbourhood, so no bound test is needed.

use rayon::prelude::*;

/// A step to a neighbour: (dplane, drow, dcolumn); dplane is 0 in 2D.
pub(crate) type Direction = [isize; 3];

/// Orders of neighbours.
pub(crate) mod order {
    use super::Direction;

    /// Pink's `voisin`: E, NE, N, NW, W, SW, S, SE (north is row - 1).
    pub const PLANE: [Direction; 8] = [
        [0, 0, 1],
        [0, -1, 1],
        [0, -1, 0],
        [0, -1, -1],
        [0, 0, -1],
        [0, 1, -1],
        [0, 1, 0],
        [0, 1, 1],
    ];
    /// Pink's face neighbours in a plane (`voisin` with k even): E, N, W, S.
    pub const FACES: [Direction; 4] = [[0, 0, 1], [0, -1, 0], [0, 0, -1], [0, 1, 0]];

    fn shifted(plane: isize, list: &[Direction]) -> impl Iterator<Item = Direction> + '_ {
        list.iter().map(move |&[_, r, c]| [plane, r, c])
    }

    /// Pink's order for a connectivity: `voisin` (4, 8), `voisin6` (E, N, W,
    /// S, front = plane - 1, back = plane + 1), `voisin18` and `voisin26`
    /// (plane + 1, the plane, plane - 1; the point across last in each plane).
    pub fn pink(connectivity: u32) -> Vec<Direction> {
        match connectivity {
            4 => FACES.to_vec(),
            8 => PLANE.to_vec(),
            6 => FACES
                .iter()
                .copied()
                .chain([[-1, 0, 0], [1, 0, 0]])
                .collect(),
            18 => shifted(1, &FACES)
                .chain([[1, 0, 0]])
                .chain(PLANE)
                .chain(shifted(-1, &FACES))
                .chain([[-1, 0, 0]])
                .collect(),
            26 => shifted(1, &PLANE)
                .chain([[1, 0, 0]])
                .chain(PLANE)
                .chain(shifted(-1, &PLANE))
                .chain([[-1, 0, 0]])
                .collect(),
            _ => panic!("connectivity {connectivity} has no neighbour order"),
        }
    }

    /// The 3^d - 1 neighbours in the bit order of the configurations:
    /// neighbour k (centre skipped) has the base-3 digits of k, the least
    /// significant one for the first array axis.
    pub fn cube(dim: usize) -> Vec<Direction> {
        let count = 3usize.pow(dim as u32);
        (0..count)
            .filter(|&k| k != (count - 1) / 2)
            .map(|k| {
                let digit = |axis: usize| (k / 3usize.pow(axis as u32) % 3) as isize - 1;
                if dim == 2 {
                    [0, digit(0), digit(1)]
                } else {
                    [digit(0), digit(1), digit(2)]
                }
            })
            .collect()
    }
}

/// Bit of direction `d` in a configuration of dimension `dim` (see [`order::cube`]).
pub(crate) fn cube_bit(dim: usize, d: Direction) -> u32 {
    let [p, r, c] = d;
    let (code, centre) = if dim == 2 {
        ((r + 1) + 3 * (c + 1), 4)
    } else {
        ((p + 1) + 3 * (r + 1) + 9 * (c + 1), 13)
    };
    crate::cube::neighbour_bit(code as usize, centre) as u32
}

/// Shape of an image surrounded by a frame of `frame` points on every side.
#[derive(Clone, Debug)]
pub(crate) struct Grid {
    pub dim: usize,
    /// Shape of the original image.
    pub original: Vec<usize>,
    /// Shape of the framed image.
    pub shape: Vec<usize>,
    /// Strides of the framed image, in points (row-major).
    pub strides: Vec<isize>,
    pub frame: usize,
    /// (planes, rows, columns) of the framed image; one plane in 2D.
    extent: [usize; 3],
}

impl Grid {
    pub fn new(original: &[usize], frame: usize) -> Self {
        let dim = original.len();
        let shape: Vec<usize> = original.iter().map(|&n| n + 2 * frame).collect();
        let strides = strides(&shape);
        let extent = match shape[..] {
            [rows, columns] => [1, rows, columns],
            [planes, rows, columns] => [planes, rows, columns],
            // 4D: only the stride-based methods (cube_offsets, rows) apply.
            _ => [1, 1, shape.iter().product()],
        };
        Grid {
            dim,
            original: original.to_vec(),
            shape,
            strides,
            frame,
            extent,
        }
    }

    /// Number of points of the framed image.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    /// Number of points of the original image.
    pub fn original_size(&self) -> usize {
        self.original.iter().product()
    }

    /// Length of a row of the original image (its last axis).
    pub fn width(&self) -> usize {
        self.original[self.dim - 1]
    }

    /// Framed index of the first point of row `row` of the original image.
    pub fn row_start(&self, mut row: usize) -> usize {
        let mut start = self.frame as isize * self.strides[self.dim - 1];
        for axis in (0..self.dim - 1).rev() {
            let n = self.original[axis];
            start += (row % n + self.frame) as isize * self.strides[axis];
            row /= n;
        }
        start as usize
    }

    /// Framed index of the first point of each row of the original image.
    pub fn row_starts(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.original_size() / self.width().max(1)).map(|row| self.row_start(row))
    }

    /// Framed indices of the original points, in raster order.
    pub fn interior(&self) -> impl Iterator<Item = usize> + '_ {
        let width = self.width();
        self.row_starts()
            .flat_map(move |start| start..start + width)
    }

    /// The original image copied into the frame; the frame is `fill`.
    pub fn frame_copy<T: Copy>(&self, image: &[T], fill: T) -> Vec<T> {
        assert_eq!(image.len(), self.original_size());
        if self.frame == 0 {
            return image.to_vec();
        }
        let width = self.width();
        let mut out = vec![fill; self.len()];
        for (row, start) in self.row_starts().enumerate() {
            out[start..start + width].copy_from_slice(&image[row * width..(row + 1) * width]);
        }
        out
    }

    /// Values of `values` (indexed like the framed image) on the original
    /// points: one copy per row, on the calling thread.
    pub fn crop<T: Copy>(&self, values: &[T]) -> Vec<T> {
        let width = self.width();
        let mut out = Vec::with_capacity(self.original_size());
        for start in self.row_starts() {
            out.extend_from_slice(&values[start..start + width]);
        }
        out
    }

    /// `f(framed index)` for every original point, in raster order, on the
    /// calling thread. The sequential operators (skeletons, thinnings) use
    /// it for their result: on a machine with performance and efficiency
    /// cores, a parallel call just before or after a long sequential loop
    /// slows that loop down (measured: +10 to +20 %).
    pub fn gather<T>(&self, f: impl Fn(usize) -> T) -> Vec<T> {
        self.interior().map(f).collect()
    }

    /// `f(framed index)` for every original point, in raster order, in
    /// parallel: for heavy work per point (configurations, tables).
    pub fn map<T: Copy + Default + Send>(&self, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
        let width = self.width();
        let mut out = vec![T::default(); self.original_size()];
        if width > 0 {
            out.par_chunks_mut(width)
                .enumerate()
                .for_each(|(row, chunk)| {
                    let start = self.row_start(row);
                    for (column, value) in chunk.iter_mut().enumerate() {
                        *value = f(start + column);
                    }
                });
        }
        out
    }

    /// Index offset of a direction.
    #[inline]
    pub fn offset(&self, [p, r, c]: Direction) -> isize {
        let row = self.extent[2] as isize;
        let plane = (self.extent[1] * self.extent[2]) as isize;
        p * plane + r * row + c
    }

    /// Index offsets of a list of directions, in the same order.
    pub fn offsets(&self, directions: &[Direction]) -> Vec<isize> {
        directions.iter().map(|&d| self.offset(d)).collect()
    }

    /// Index offsets of the 3^d - 1 neighbours, in the bit order of the
    /// configurations (any dimension: computed from the strides).
    pub fn cube_offsets(&self) -> Vec<isize> {
        let count = 3usize.pow(self.dim as u32);
        (0..count)
            .filter(|&k| k != (count - 1) / 2)
            .map(|k| {
                (0..self.dim)
                    .map(|axis| {
                        ((k / 3usize.pow(axis as u32) % 3) as isize - 1) * self.strides[axis]
                    })
                    .sum()
            })
            .collect()
    }

    /// (plane, row, column) of a framed index.
    #[inline]
    pub fn coordinates(&self, x: usize) -> [usize; 3] {
        let [_, rows, columns] = self.extent;
        [x / (rows * columns), x / columns % rows, x % columns]
    }

    /// Index in the original image of a framed index of an original point.
    pub fn original_index(&self, x: usize) -> usize {
        let [p, r, c] = self.coordinates(x);
        let point = if self.dim == 2 { [r, c, 0] } else { [p, r, c] };
        (0..self.dim).fold(0, |index, axis| {
            index * self.original[axis] + point[axis] - self.frame
        })
    }
}

/// Neighbours of the points of a grid without frame, in a given order: the
/// directions and their index offsets, computed once. A neighbour outside
/// the image does not exist (the image is the whole space).
pub(crate) struct Neighbours {
    directions: Vec<Direction>,
    offsets: Vec<isize>,
    extent: [usize; 3],
}

impl Neighbours {
    pub fn new(grid: &Grid, directions: Vec<Direction>) -> Self {
        let offsets = grid.offsets(&directions);
        Neighbours {
            directions,
            offsets,
            extent: grid.extent,
        }
    }

    /// Calls `f(y)` for each neighbour y of x inside the image, in order.
    #[inline]
    pub fn for_each(&self, x: usize, mut f: impl FnMut(usize)) {
        let [_, rows, columns] = self.extent;
        let point = [
            (x / (rows * columns)) as isize,
            (x / columns % rows) as isize,
            (x % columns) as isize,
        ];
        let limit = self.extent.map(|n| n as isize);
        for (d, &o) in self.directions.iter().zip(&self.offsets) {
            let (p, r, c) = (point[0] + d[0], point[1] + d[1], point[2] + d[2]);
            if p >= 0 && r >= 0 && c >= 0 && p < limit[0] && r < limit[1] && c < limit[2] {
                f((x as isize + o) as usize);
            }
        }
    }
}

/// Binary image on a grid with a frame of one point of background.
pub(crate) struct Padded {
    pub grid: Grid,
    pub data: Vec<bool>,
}

impl Padded {
    pub fn new(image: &[bool], shape: &[usize]) -> Self {
        let grid = Grid::new(shape, 1);
        let data = grid.frame_copy(image, false);
        Padded { grid, data }
    }

    /// Index offsets of the 3^d - 1 neighbours, in the bit order of the configurations.
    pub fn offsets(&self) -> Vec<isize> {
        self.grid.cube_offsets()
    }
}

impl std::ops::Deref for Padded {
    type Target = Grid;
    fn deref(&self) -> &Grid {
        &self.grid
    }
}

/// Neighbourhood of the point `x`, one bit per neighbour (any dimension).
#[inline]
pub(crate) fn configuration(data: &[bool], x: usize, offsets: &[isize]) -> u128 {
    let mut bits = 0u128;
    for (bit, &offset) in offsets.iter().enumerate() {
        bits |= (data[(x as isize + offset) as usize] as u128) << bit;
    }
    bits
}

/// Neighbourhood of the point `x` in 2D or 3D (at most 26 bits).
#[inline]
pub(crate) fn configuration32(data: &[bool], x: usize, offsets: &[isize]) -> u32 {
    let mut bits = 0u32;
    for (bit, &offset) in offsets.iter().enumerate() {
        bits |= (data[(x as isize + offset) as usize] as u32) << bit;
    }
    bits
}

/// Row-major strides of an array of shape `shape`.
pub(crate) fn strides(shape: &[usize]) -> Vec<isize> {
    let mut strides = vec![1isize; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1] as isize;
    }
    strides
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pink_orders_have_the_right_size_and_no_repeat() {
        for (connectivity, size) in [(4, 4), (8, 8), (6, 6), (18, 18), (26, 26)] {
            let list = order::pink(connectivity);
            assert_eq!(list.len(), size);
            let mut sorted = list.clone();
            sorted.sort();
            sorted.dedup();
            assert_eq!(sorted.len(), size);
        }
    }

    #[test]
    fn cube_bits_follow_the_cube_order() {
        for dim in [2, 3] {
            for (bit, d) in order::cube(dim).into_iter().enumerate() {
                assert_eq!(cube_bit(dim, d), bit as u32);
            }
        }
    }

    #[test]
    fn frame_copy_crop_and_original_index() {
        for (shape, frame) in [
            (vec![3, 4], 0),
            (vec![3, 4], 2),
            (vec![2, 3, 4], 1),
            (vec![2, 3, 4], 2),
        ] {
            let grid = Grid::new(&shape, frame);
            let image: Vec<u32> = (0..grid.original_size() as u32).collect();
            let framed = grid.frame_copy(&image, u32::MAX);
            assert_eq!(grid.crop(&framed), image);
            for (i, x) in grid.interior().enumerate() {
                assert_eq!(grid.original_index(x), i);
            }
        }
    }

    #[test]
    fn bounded_neighbours_without_frame() {
        let grid = Grid::new(&[3, 4], 0);
        let mut inside = Vec::new();
        Neighbours::new(&grid, order::PLANE.to_vec()).for_each(0, |y| inside.push(y));
        assert_eq!(inside, vec![1, 4, 5]); // E, S, SE of the corner
    }
}
