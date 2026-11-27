// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Homotopic operators on grayscale images (2D and 3D).
//!
//! M. Couprie, F. N. Bezerra, G. Bertrand, "Topological operators for
//! grayscale image processing", Journal of Electronic Imaging 10(4), 2001.
//!
//! Port of Pink's `lhthindelta`, `lhthickdelta`, `lhtkern` (lhtkern.c),
//! their 3D versions `lhthindelta3d`, `lhthickdelta3d`, `mctopo3d_lhtkern3d`
//! (lhtkern3d.c) and `llambdakern` (llambdakern.c), as pink26 calls them:
//! always with a condition image (a constant one when the caller gives
//! none), and with pink26's fix of the lambda-kernel's seeds. Ported from
//! pink26's copy of Pink (CeCILL v2.0).
//!
//! `connectivity` is the connectivity of the *minima*: 4 or 8 in 2D, 6 or 26
//! in 3D. A section (the points at least some level) uses the other one.
//! The points on the border of the image are never modified (Pink's
//! destructibility tests refuse them).
//!
//! # Data structures
//!
//! Pink writes each operator once per dimension and per connectivity (and
//! the thinning once more for the thickening), on global tables. Here:
//!
//! * `Grid`: what depends on the shape only, shared by 2D and 3D. The
//!   image is one contiguous `u8` array in raster order; the 8 or 26
//!   neighbours of a point are index offsets, precomputed once **in Pink's
//!   order** (`voisin`, `voisin26`), because the order in which neighbours
//!   are pushed decides the results. Each neighbour also has its bit in the
//!   3 x 3 (x 3) configuration, so a section around a point is a `u32`: in
//!   2D it is Pink's 8-bit mask and its simplicity (and Pink's TopoTab) a
//!   lookup in a 256-entry table built from [`crate::numbers`]; in 3D it is
//!   a configuration of `Neighbourhood::is_simple` (a 2^26 table would not
//!   pay).
//! * `Relief`: the image being transformed and **one byte of flags per
//!   point** (off the border; in a queue; regional minimum), instead of
//!   Pink's global `Indics` bit table and separate masks.
//! * `HierarchicalQueue`: a bucket queue for the 256 grey levels, FIFO
//!   within a level, with Pink's two disciplines for a point pushed below
//!   the level being served (`Fah` and `Fahp`); buckets are `VecDeque`s
//!   that keep their capacity, instead of Pink's linked cells.
//! * The thinning uses two `Vec` stacks reserved for every point, Pink's
//!   LIFO1 and LIFO2; Pink packs the bound of a point in the 8 high bits of
//!   its index (ENCODE), here it is a `(u32, u8)` pair.
//!
//! The hot loops allocate nothing but the amortized growth of the buckets:
//! the neighbour values are read into a stack array, and every queue or
//! stack holds a point at most once (the in-queue flag), so the stacks are
//! reserved once for the number of points.
//! The operators are sequential, as in Pink: the order is the algorithm.

use std::borrow::Cow;
use std::collections::VecDeque;

use crate::Adjacency;
use crate::cube::neighbour_bit;
use crate::numbers::Neighbourhood;

const MAX_NEIGHBOURS: usize = 26;
const LEVELS: usize = 256;

/// Flag: the point is off the border of the image (it may be modified).
const INTERIOR: u8 = 1;
/// Flag: the point is in the queue or stack being filled (Pink's `EN_FAH`,
/// `EN_LIFO`, `EN_FAHP` bits of `Indics`).
const QUEUED: u8 = 2;
/// Flag: the point belongs to a 4-connected regional minimum (lambda-kernel).
const MINIMUM: u8 = 4;

/// The 8 neighbours of a pixel as (drow, dcolumn), in the order of Pink's
/// `voisin()` and of its 8-bit masks: E, NE, N, NW, W, SW, S, SE. In 3D,
/// Pink's `voisin26()` takes them plane by plane (+1, 0, -1), each time in
/// this order, followed by the point straight across in planes +1 and -1.
const PINK_DIRECTIONS: [(isize, isize); 8] = [
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
];

/// Adjacency of the sections for a connectivity of the minima: the
/// complementary one (minima 4 or 6: sections 8 or 26).
fn section_adjacency(dim: usize, connectivity: u32) -> Adjacency {
    match (dim, connectivity) {
        (2, 4) | (3, 6) => Adjacency::Large,
        (2, 8) | (3, 26) => Adjacency::Small,
        _ => panic!("connectivity of the minima {connectivity} is not accepted in {dim}D"),
    }
}

/// Neighbour values of a point, in Pink's order (8 or 26 used).
type Values = [u8; MAX_NEIGHBOURS];

/// Largest neighbour value below `value` (Pink's `alpha8m`, `mctopo3d_alpha26m`).
fn highest_below(values: &[u8], value: u8) -> Option<u8> {
    values.iter().copied().filter(|&v| v < value).max()
}

/// Smallest neighbour value above `value` (Pink's `alpha8p`, `mctopo3d_alpha26p`).
fn lowest_above(values: &[u8], value: u8) -> Option<u8> {
    values.iter().copied().filter(|&v| v > value).min()
}

/// What depends on the shape only: neighbours, border, simplicity test.
struct Grid {
    /// (planes, rows, columns); one plane in 2D.
    extent: (usize, usize, usize),
    dim: usize,
    /// Index offsets of the 8 or 26 neighbours, in Pink's order.
    offsets: Vec<isize>,
    /// Bit of each neighbour (same order) in a configuration: its index in
    /// 2D (Pink's 8-bit masks, so the tables below are indexed like Pink's
    /// TopoTab), its bit in the configurations of `numbers` in 3D.
    bits: Vec<u32>,
    neighbourhood: Neighbourhood,
    /// Adjacency of the sections.
    adjacency: Adjacency,
    /// In 2D, the simplicity of the 256 masks; empty in 3D.
    simple: Vec<bool>,
    /// In 2D, (T8, T4 bar) of the 256 masks, Pink's TopoTab (lambda-kernel).
    numbers: Vec<(u8, u8)>,
}

impl Grid {
    fn new(shape: &[usize], adjacency: Adjacency) -> Self {
        let dim = shape.len();
        let extent = match *shape {
            [rows, columns] => (1, rows, columns),
            [planes, rows, columns] => (planes, rows, columns),
            _ => panic!("grayscale operators are 2D or 3D"),
        };
        // Pink's order of the neighbours, as (dplane, drow, dcolumn).
        let directions: Vec<(isize, isize, isize)> = if dim == 2 {
            PINK_DIRECTIONS.iter().map(|&(r, c)| (0, r, c)).collect()
        } else {
            [1, 0, -1]
                .iter()
                .flat_map(|&z| {
                    let across = (z != 0).then_some((z, 0, 0));
                    PINK_DIRECTIONS
                        .iter()
                        .map(move |&(r, c)| (z, r, c))
                        .chain(across)
                })
                .collect()
        };
        let (_, rows, columns) = extent;
        let (row_size, plane_size) = (columns as isize, (rows * columns) as isize);
        let offsets = directions
            .iter()
            .map(|&(z, r, c)| z * plane_size + r * row_size + c)
            .collect();
        // Cube code of an offset: one base-3 digit per array axis.
        let centre = if dim == 2 { 4 } else { 13 };
        let cube_bits: Vec<u32> = directions
            .iter()
            .map(|&(z, r, c)| {
                let code = if dim == 2 {
                    (r + 1) + 3 * (c + 1)
                } else {
                    (z + 1) + 3 * (r + 1) + 9 * (c + 1)
                };
                neighbour_bit(code as usize, centre) as u32
            })
            .collect();
        let neighbourhood = Neighbourhood::new(dim);
        let (bits, simple, numbers) = if dim == 2 {
            let cube = |mask: u32| {
                (0..8)
                    .filter(|&k| mask >> k & 1 != 0)
                    .fold(0, |c, k| c | 1 << cube_bits[k])
            };
            let simple = (0..256)
                .map(|m| neighbourhood.is_simple(cube(m), adjacency))
                .collect();
            let numbers = (0..256)
                .map(|m| neighbourhood.numbers32(cube(m), Adjacency::Large))
                .collect();
            ((0..8).collect(), simple, numbers)
        } else {
            (cube_bits, Vec::new(), Vec::new())
        };
        Grid {
            extent,
            dim,
            offsets,
            bits,
            neighbourhood,
            adjacency,
            simple,
            numbers,
        }
    }

    fn len(&self) -> usize {
        self.extent.0 * self.extent.1 * self.extent.2
    }

    /// Flags of a new image: [`INTERIOR`] off the first and last row, column
    /// (and plane in 3D).
    fn initial_flags(&self) -> Vec<u8> {
        let (planes, rows, columns) = self.extent;
        let inside = |i: usize, n: usize| i >= 1 && i + 1 < n;
        let mut flags = vec![0u8; self.len()];
        if columns >= 3 {
            for z in (0..planes).filter(|&z| self.dim == 2 || inside(z, planes)) {
                for r in (0..rows).filter(|&r| inside(r, rows)) {
                    let start = (z * rows + r) * columns;
                    flags[start + 1..start + columns - 1].fill(INTERIOR);
                }
            }
        }
        flags
    }

    /// Configuration of the neighbours at least `level` (the section of that level).
    #[inline]
    fn section(&self, values: &Values, level: u16) -> u32 {
        let mut configuration = 0;
        for (&bit, &value) in self.bits.iter().zip(values) {
            configuration |= ((value as u16 >= level) as u32) << bit;
        }
        configuration
    }

    #[inline]
    fn is_simple(&self, configuration: u32) -> bool {
        if self.simple.is_empty() {
            self.neighbourhood.is_simple(configuration, self.adjacency)
        } else {
            self.simple[configuration as usize]
        }
    }

    /// The centre may leave the section of level `value` without changing its topology.
    #[inline]
    fn destructible_at(&self, values: &Values, value: u8) -> bool {
        self.is_simple(self.section(values, value as u16))
    }

    /// The centre may join the section of level `value + 1` without changing
    /// its topology (Pink's `pconstr4`, `pconstr8`, `mctopo3d_pconstr6`,
    /// `mctopo3d_pconstr26`, the border test aside).
    #[inline]
    fn constructible_at(&self, values: &Values, value: u8) -> bool {
        self.is_simple(self.section(values, value as u16 + 1))
    }

    /// Lowest value reached by lowering to the highest lower neighbour while
    /// destructible (the loop of Pink's `delta4m`, `delta8m`,
    /// `mctopo3d_delta6m`, `mctopo3d_delta26m` and `testabaisse` functions).
    fn lowest_value(&self, values: &Values, mut value: u8) -> u8 {
        while self.destructible_at(values, value) {
            // A destructible point has a lower neighbour (its section has a
            // background neighbour), so this always finds one.
            match highest_below(&values[..self.offsets.len()], value) {
                Some(lower) => value = lower,
                None => break,
            }
        }
        value
    }

    /// The dual of [`Self::lowest_value`] (Pink's `delta4p`, `delta8p`,
    /// `mctopo3d_delta6p`, `mctopo3d_delta26p`, `testeleve` loops).
    fn highest_value(&self, values: &Values, mut value: u8) -> u8 {
        while self.constructible_at(values, value) {
            match lowest_above(&values[..self.offsets.len()], value) {
                Some(upper) => value = upper,
                None => break,
            }
        }
        value
    }
}

/// The image being transformed, with one byte of flags per point.
struct Relief<'g> {
    grid: &'g Grid,
    value: Vec<u8>,
    flags: Vec<u8>,
}

impl<'g> Relief<'g> {
    fn new(grid: &'g Grid, image: &[u8]) -> Self {
        assert_eq!(image.len(), grid.len(), "image and shape disagree");
        Relief {
            grid,
            value: image.to_vec(),
            flags: grid.initial_flags(),
        }
    }

    #[inline]
    fn has(&self, p: usize, flag: u8) -> bool {
        self.flags[p] & flag != 0
    }

    #[inline]
    fn set(&mut self, p: usize, flag: u8) {
        self.flags[p] |= flag;
    }

    #[inline]
    fn clear(&mut self, p: usize, flag: u8) {
        self.flags[p] &= !flag;
    }

    /// Neighbours of the interior point `p`, in Pink's order (all exist).
    #[inline]
    fn neighbours(&self, p: usize) -> impl Iterator<Item = usize> + '_ {
        self.grid
            .offsets
            .iter()
            .map(move |&offset| (p as isize + offset) as usize)
    }

    /// The interior neighbours of any point `p`, in Pink's order. From a
    /// border point an offset either leaves the index range or lands on a
    /// border point (a wrapped column is the first or the last one, a
    /// wrapped row the last or first row of the next plane), so "in range
    /// and interior" is Pink's "the neighbour exists and is not on the border".
    fn interior_neighbours(&self, p: usize) -> impl Iterator<Item = usize> + '_ {
        self.grid.offsets.iter().filter_map(move |&offset| {
            let q = p as isize + offset;
            (q >= 0 && (q as usize) < self.flags.len() && self.has(q as usize, INTERIOR))
                .then_some(q as usize)
        })
    }

    /// Neighbour values of the interior point `p`.
    #[inline]
    fn values(&self, p: usize) -> Values {
        let mut values = [0u8; MAX_NEIGHBOURS];
        for (value, q) in values.iter_mut().zip(self.neighbours(p)) {
            *value = self.value[q];
        }
        values
    }

    /// Pink's `pdestr4`, `pdestr8`, `mctopo3d_pdestr6`, `mctopo3d_pdestr26`.
    #[inline]
    fn destructible(&self, p: usize) -> bool {
        self.has(p, INTERIOR) && self.grid.destructible_at(&self.values(p), self.value[p])
    }
}

/// Pink's hierarchical FIFO queue: the point of lowest level first, first in
/// first out within a level. Two variants differ when a point is pushed
/// below the level being served:
/// * `Fah` (mcfah.c, F. Meyer's variant): it goes to a separate FIFO of late
///   points, served before every level;
/// * `Fahp` (mcfahpure.c, "pure"): its level becomes the one served.
///
/// The served order decides the results, so both are kept as they are.
struct HierarchicalQueue {
    levels: Vec<VecDeque<u32>>,
    /// Level being served (the lowest nonempty level of `levels`).
    current: usize,
    /// Number of points in `levels`.
    count: usize,
    /// Late points (`Fah`), or `None` (`Fahp`).
    late: Option<VecDeque<u32>>,
}

impl HierarchicalQueue {
    fn new(late_points: bool) -> Self {
        HierarchicalQueue {
            levels: vec![VecDeque::new(); LEVELS],
            current: 0,
            count: 0,
            late: late_points.then(VecDeque::new),
        }
    }

    fn push(&mut self, point: usize, level: u8) {
        let level = level as usize;
        if self.count == 0 {
            // Pink: insertion in an empty queue (the late points aside).
            self.current = level;
        } else if level < self.current {
            match &mut self.late {
                Some(late) => {
                    late.push_back(point as u32);
                    return;
                }
                None => self.current = level,
            }
        }
        self.levels[level].push_back(point as u32);
        self.count += 1;
    }

    fn pop(&mut self) -> Option<usize> {
        if let Some(point) = self.late.as_mut().and_then(VecDeque::pop_front) {
            return Some(point as usize);
        }
        if self.count == 0 {
            return None;
        }
        let point = self.levels[self.current].pop_front()?;
        self.count -= 1;
        while self.current < LEVELS && self.levels[self.current].is_empty() {
            self.current += 1;
        }
        Some(point as usize)
    }
}

/// The condition image, or the constant that constrains nothing (pink26
/// gives Pink a constant image when the caller gives none).
fn condition_or<'a>(condition: Option<&'a [u8]>, len: usize, constant: u8) -> Cow<'a, [u8]> {
    match condition {
        Some(c) => {
            assert_eq!(c.len(), len, "condition must have the shape of the image");
            Cow::Borrowed(c)
        }
        None => Cow::Owned(vec![constant; len]),
    }
}

/// Lowering (thinning) or raising (thickening): Pink duplicates the
/// thinning for the thickening, with the comparisons reversed.
#[derive(Clone, Copy)]
enum Direction {
    Lower,
    Raise,
}

impl Direction {
    /// The farthest value the point `p` reaches alone if it can move
    /// (Pink's delta- or delta+ of a destructible or constructible point),
    /// `None` if it cannot. A point that can move always changes value, so
    /// one reading of its neighbours answers both of Pink's questions.
    #[inline]
    fn reach(self, relief: &Relief, p: usize) -> Option<u8> {
        if !relief.has(p, INTERIOR) {
            return None;
        }
        let (values, value) = (relief.values(p), relief.value[p]);
        let reached = match self {
            Direction::Lower => relief.grid.lowest_value(&values, value),
            Direction::Raise => relief.grid.highest_value(&values, value),
        };
        (reached != value).then_some(reached)
    }

    /// The condition leaves room to move: condition < value (lower bound),
    /// condition > value (upper bound).
    #[inline]
    fn free(self, condition: u8, value: u8) -> bool {
        match self {
            Direction::Lower => condition < value,
            Direction::Raise => condition > value,
        }
    }

    /// The nearer of two targets: max when lowering, min when raising.
    #[inline]
    fn nearer(self, a: u8, b: u8) -> u8 {
        match self {
            Direction::Lower => a.max(b),
            Direction::Raise => a.min(b),
        }
    }
}

/// Pink's `lhthindelta` / `lhthickdelta` and their 3D versions.
///
/// Each step has two halves, on two stacks (Pink's LIFO1 and LIFO2):
/// 1. pop every pending point with the bound it could reach when it was
///    pushed; if it can still move, move it as far as it can now, but not
///    past that bound nor its condition;
/// 2. pop every moved point and push again it and its neighbours that can
///    move, with their bound.
///
/// The stacks (last in, first out), the raster scan that fills the first
/// one and the neighbour order decide which point moves first, hence the
/// result: they are Pink's. The first step therefore takes the points in
/// reverse raster order.
fn homotopic_steps(
    image: &[u8],
    shape: &[usize],
    connectivity: u32,
    condition: &[u8],
    max_steps: Option<u64>,
    direction: Direction,
) -> Vec<u8> {
    if max_steps == Some(0) {
        return image.to_vec(); // pink26 answers 0 steps itself
    }
    let grid = Grid::new(shape, section_adjacency(shape.len(), connectivity));
    let mut relief = Relief::new(&grid, image);
    let g = condition;
    // The bound of a point that the condition leaves free and that can move.
    let free_reach = |relief: &Relief, p: usize| {
        if direction.free(g[p], relief.value[p]) {
            direction.reach(relief, p)
        } else {
            None
        }
    };

    let n = grid.len();
    let mut pending: Vec<(u32, u8)> = Vec::with_capacity(n);
    let mut moved: Vec<u32> = Vec::with_capacity(n);
    for p in 0..n {
        if let Some(bound) = free_reach(&relief, p) {
            pending.push((p as u32, bound));
        }
    }
    // Pink does not flag the first points as queued; the flag only matters
    // in the second half of a step, when every pending point was popped.
    let mut steps = 0;
    while !pending.is_empty() && max_steps.is_none_or(|m| steps < m) {
        steps += 1;
        while let Some((p, bound)) = pending.pop() {
            let p = p as usize;
            relief.clear(p, QUEUED);
            if let Some(reached) = direction.reach(&relief, p) {
                let target = direction.nearer(reached, bound);
                relief.value[p] = direction.nearer(target, g[p]);
                moved.push(p as u32);
            }
        }
        while let Some(p) = moved.pop() {
            let p = p as usize;
            // Pink tests the point itself, then its neighbours in order. A
            // moved point is interior, so all its neighbours exist.
            for k in 0..=grid.offsets.len() {
                let q = if k == 0 {
                    p
                } else {
                    (p as isize + grid.offsets[k - 1]) as usize
                };
                if !relief.has(q, QUEUED)
                    && let Some(bound) = free_reach(&relief, q)
                {
                    pending.push((q as u32, bound));
                    relief.set(q, QUEUED);
                }
            }
        }
    }
    relief.value
}

/// Grayscale homotopic thinning of a 2D or 3D image (pink26's
/// `homotopic_thinning`): at most `max_steps` steps, until stability for
/// `None`. `condition` is a lower bound (0 everywhere for `None`).
pub fn homotopic_thinning(
    image: &[u8],
    shape: &[usize],
    connectivity: u32,
    condition: Option<&[u8]>,
    max_steps: Option<u64>,
) -> Vec<u8> {
    let g = condition_or(condition, image.len(), 0);
    homotopic_steps(image, shape, connectivity, &g, max_steps, Direction::Lower)
}

/// Grayscale homotopic thickening, the dual of [`homotopic_thinning`]:
/// `condition` is an upper bound (255 everywhere for `None`).
pub fn homotopic_thickening(
    image: &[u8],
    shape: &[usize],
    connectivity: u32,
    condition: Option<&[u8]>,
    max_steps: Option<u64>,
) -> Vec<u8> {
    let g = condition_or(condition, image.len(), 255);
    homotopic_steps(image, shape, connectivity, &g, max_steps, Direction::Raise)
}

/// Grayscale homotopic kernel (Pink's `lhtkern`, `mctopo3d_lhtkern3d`):
/// lowers the destructible points above their condition, lowest level
/// first, until none is left. `condition` is a lower bound (0 for `None`).
///
/// The queue is Pink's `Fah`, with its separate FIFO for the points pushed
/// below the level being served; the raster scan of the first points and
/// the neighbour order are Pink's: together they decide the result.
pub fn homotopic_kernel(
    image: &[u8],
    shape: &[usize],
    connectivity: u32,
    condition: Option<&[u8]>,
) -> Vec<u8> {
    let g = condition_or(condition, image.len(), 0);
    let grid = Grid::new(shape, section_adjacency(shape.len(), connectivity));
    let mut relief = Relief::new(&grid, image);
    let free = |relief: &Relief, p: usize| g[p] < relief.value[p] && relief.destructible(p);

    let mut queue = HierarchicalQueue::new(true);
    for p in 0..grid.len() {
        if free(&relief, p) {
            queue.push(p, relief.value[p]);
            relief.set(p, QUEUED);
        }
    }
    while let Some(p) = queue.pop() {
        relief.clear(p, QUEUED);
        // Queued points are destructible when pushed, hence interior.
        let lowest = grid.lowest_value(&relief.values(p), relief.value[p]);
        if lowest < relief.value[p] {
            relief.value[p] = lowest.max(g[p]);
            for k in 0..grid.offsets.len() {
                let q = (p as isize + grid.offsets[k]) as usize;
                if !relief.has(q, QUEUED) && free(&relief, q) {
                    queue.push(q, relief.value[q]);
                    relief.set(q, QUEUED);
                }
            }
        }
    }
    relief.value
}

/// The 4-connected components of the neighbours in `mask` (Pink's 8-bit
/// order) that touch the centre by a side: Pink's table `Comp4Tab`
/// (mctopo.c). Two neighbours are 4-adjacent when they are consecutive in
/// the circular order, so a component is a circular run of set bits that
/// holds a side (an even bit).
fn side_components(mask: u8) -> ([u8; 4], usize) {
    let mut components = [0u8; 4];
    if mask == 0xff {
        components[0] = 0xff;
        return (components, 1);
    }
    // Start just after a cleared bit, so that no run wraps around.
    let start = (0..8).find(|&i| mask >> i & 1 == 0).unwrap_or(0);
    let (mut count, mut run) = (0, 0u8);
    for j in 1..=8 {
        let i = (start + j) % 8;
        if mask >> i & 1 != 0 {
            run |= 1 << i;
        } else {
            if run & 0x55 != 0 {
                components[count] = run;
                count += 1;
            }
            run = 0;
        }
    }
    (components, count)
}

/// Pink's `lambdadestr4` at an interior point with neighbour `values` and
/// value `value` (4-connected minima): destructible, or a peak at most
/// `lambda` above its highest lower neighbour, or a pass between `k >= 2`
/// lower components of which at least `k - 1` lie entirely at most
/// `lambda` below it.
fn lambda_destructible(grid: &Grid, values: &Values, value: u8, lambda: u8) -> bool {
    let (t8, t4_bar) = grid.numbers[grid.section(values, value as u16) as usize];
    if t4_bar == 1 && t8 == 1 {
        return true;
    }
    if t4_bar == 1 && t8 == 0 {
        let lower = highest_below(&values[..8], value).unwrap_or(value);
        return value - lower <= lambda;
    }
    if t4_bar >= 2 {
        let below = (0..8)
            .filter(|&k| values[k] < value)
            .fold(0u8, |m, k| m | 1 << k);
        let (components, count) = side_components(below);
        let near = components[..count]
            .iter()
            .filter(|&&c| (0..8).all(|k| c >> k & 1 == 0 || value - values[k] <= lambda))
            .count();
        return near + 1 >= t4_bar as usize;
    }
    false
}

/// Flags the 4-connected regional minima of a 2D image with [`MINIMUM`]
/// (what Pink's `llabelextrema` labels with `LABMIN`): the flat zones with
/// no lower 4-neighbour.
fn flag_regional_minima(relief: &mut Relief) {
    let (_, rows, columns) = relief.grid.extent;
    let n = relief.value.len();
    let f = &relief.value;
    let mut visited = vec![false; n];
    let mut zone = Vec::new();
    let mut stack = Vec::new();
    for seed in 0..n {
        if visited[seed] {
            continue;
        }
        visited[seed] = true;
        stack.push(seed);
        zone.clear();
        let mut is_minimum = true;
        while let Some(p) = stack.pop() {
            zone.push(p);
            let (r, c) = (p / columns, p % columns);
            let sides = [
                (c + 1 < columns).then(|| p + 1),
                (r > 0).then(|| p - columns),
                (c > 0).then(|| p - 1),
                (r + 1 < rows).then(|| p + columns),
            ];
            for q in sides.into_iter().flatten() {
                if f[q] < f[p] {
                    is_minimum = false;
                } else if f[q] == f[p] && !visited[q] {
                    visited[q] = true;
                    stack.push(q);
                }
            }
        }
        if is_minimum {
            for &p in &zone {
                relief.flags[p] |= MINIMUM;
            }
        }
    }
}

/// Lambda-kernel of a 2D image with 4-connected minima (Pink's
/// `llambdakern`, with pink26's fix): lowers the lambda-destructible points
/// above their condition, lowest level first, until none is left.
/// `condition` only selects the points (0 everywhere for `None`): a selected
/// point is lowered while it stays lambda-destructible, even below it.
///
/// Seeds, in this order (Pink's, which decides the result): the
/// neighbours of the regional minima above their condition, then (pink26's
/// fix) every lambda-destructible point above its condition. The queue is
/// Pink's `Fahp`; a lowered point pushes all its neighbours.
pub fn lambda_kernel(
    image: &[u8],
    shape: &[usize],
    lambda: u8,
    condition: Option<&[u8]>,
) -> Vec<u8> {
    assert_eq!(shape.len(), 2, "the lambda-kernel is 2D only");
    let g = condition_or(condition, image.len(), 0);
    let grid = Grid::new(shape, Adjacency::Large);
    let mut relief = Relief::new(&grid, image);
    let n = grid.len();
    flag_regional_minima(&mut relief);

    let mut queue = HierarchicalQueue::new(false);
    let mut seeds = Vec::with_capacity(MAX_NEIGHBOURS);
    for p in 0..n {
        if relief.value[p] > g[p] && relief.has(p, MINIMUM) {
            seeds.clear();
            seeds.extend(relief.interior_neighbours(p));
            for &q in &seeds {
                if !relief.has(q, MINIMUM | QUEUED) {
                    queue.push(q, relief.value[q]);
                    relief.set(q, QUEUED);
                }
            }
        }
    }
    for p in 0..n {
        if relief.value[p] > g[p]
            && relief.has(p, INTERIOR)
            && !relief.has(p, QUEUED)
            && lambda_destructible(&grid, &relief.values(p), relief.value[p], lambda)
        {
            queue.push(p, relief.value[p]);
            relief.set(p, QUEUED);
        }
    }
    while let Some(p) = queue.pop() {
        relief.clear(p, QUEUED);
        // Queued points are interior; a point at or below its condition stays.
        if relief.value[p] <= g[p] {
            continue;
        }
        let values = relief.values(p);
        let mut value = relief.value[p];
        while lambda_destructible(&grid, &values, value, lambda) {
            match highest_below(&values[..8], value) {
                Some(lower) => value = lower,
                None => break,
            }
        }
        if value < relief.value[p] {
            relief.value[p] = value;
            for k in 0..8 {
                let q = (p as isize + grid.offsets[k]) as usize;
                if relief.has(q, INTERIOR) && !relief.has(q, QUEUED) {
                    queue.push(q, relief.value[q]);
                    relief.set(q, QUEUED);
                }
            }
        }
    }
    relief.value
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pink's TopoTab (mctopo.c): (t4b, t8) of the 256 masks.
    #[rustfmt::skip]
    const PINK_TOPO: [(u8, u8); 256] = [
        (1, 0), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1),
        (1, 1), (2, 2), (2, 2), (2, 2), (1, 1), (1, 1), (1, 1), (1, 1),
        (1, 1), (2, 2), (2, 2), (2, 2), (1, 1), (1, 1), (1, 1), (1, 1),
        (1, 1), (2, 2), (2, 2), (2, 2), (1, 1), (1, 1), (1, 1), (1, 1),
        (1, 1), (2, 2), (2, 2), (2, 2), (2, 2), (2, 2), (2, 2), (2, 2),
        (2, 2), (3, 3), (3, 3), (3, 3), (2, 2), (2, 2), (2, 2), (2, 2),
        (1, 1), (2, 2), (2, 2), (2, 2), (1, 1), (1, 1), (1, 1), (1, 1),
        (1, 1), (2, 2), (2, 2), (2, 2), (1, 1), (1, 1), (1, 1), (1, 1),
        (1, 1), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1),
        (2, 2), (2, 2), (3, 3), (2, 2), (2, 2), (1, 1), (2, 2), (1, 1),
        (1, 1), (1, 1), (2, 2), (1, 1), (1, 1), (0, 1), (1, 1), (0, 1),
        (1, 1), (1, 1), (2, 2), (1, 1), (1, 1), (0, 1), (1, 1), (0, 1),
        (1, 1), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1),
        (2, 2), (2, 2), (3, 3), (2, 2), (2, 2), (1, 1), (2, 2), (1, 1),
        (1, 1), (1, 1), (2, 2), (1, 1), (1, 1), (0, 1), (1, 1), (0, 1),
        (1, 1), (1, 1), (2, 2), (1, 1), (1, 1), (0, 1), (1, 1), (0, 1),
        (1, 1), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1),
        (2, 2), (2, 2), (3, 3), (2, 2), (2, 2), (1, 1), (2, 2), (1, 1),
        (2, 2), (2, 2), (3, 3), (2, 2), (2, 2), (1, 1), (2, 2), (1, 1),
        (2, 2), (2, 2), (3, 3), (2, 2), (2, 2), (1, 1), (2, 2), (1, 1),
        (2, 2), (2, 2), (3, 3), (2, 2), (3, 3), (2, 2), (3, 3), (2, 2),
        (3, 3), (3, 3), (4, 4), (3, 3), (3, 3), (2, 2), (3, 3), (2, 2),
        (2, 2), (2, 2), (3, 3), (2, 2), (2, 2), (1, 1), (2, 2), (1, 1),
        (2, 2), (2, 2), (3, 3), (2, 2), (2, 2), (1, 1), (2, 2), (1, 1),
        (1, 1), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1),
        (2, 2), (2, 2), (3, 3), (2, 2), (2, 2), (1, 1), (2, 2), (1, 1),
        (1, 1), (1, 1), (2, 2), (1, 1), (1, 1), (0, 1), (1, 1), (0, 1),
        (1, 1), (1, 1), (2, 2), (1, 1), (1, 1), (0, 1), (1, 1), (0, 1),
        (1, 1), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1),
        (2, 2), (2, 2), (3, 3), (2, 2), (2, 2), (1, 1), (2, 2), (1, 1),
        (1, 1), (1, 1), (2, 2), (1, 1), (1, 1), (0, 1), (1, 1), (0, 1),
        (1, 1), (1, 1), (2, 2), (1, 1), (1, 1), (0, 1), (1, 1), (0, 1),
    ];

    /// Pink's Comp4Tab (mctopo.c), the nonzero entries of each row.
    #[rustfmt::skip]
    const PINK_COMP4: [[u8; 4]; 256] = [
        [0x0,0x0,0x0,0x0], [0x1,0x0,0x0,0x0], [0x0,0x0,0x0,0x0], [0x3,0x0,0x0,0x0],
        [0x4,0x0,0x0,0x0], [0x4,0x1,0x0,0x0], [0x6,0x0,0x0,0x0], [0x7,0x0,0x0,0x0],
        [0x0,0x0,0x0,0x0], [0x1,0x0,0x0,0x0], [0x0,0x0,0x0,0x0], [0x3,0x0,0x0,0x0],
        [0xc,0x0,0x0,0x0], [0xc,0x1,0x0,0x0], [0xe,0x0,0x0,0x0], [0xf,0x0,0x0,0x0],
        [0x10,0x0,0x0,0x0], [0x10,0x1,0x0,0x0], [0x10,0x0,0x0,0x0], [0x3,0x10,0x0,0x0],
        [0x4,0x10,0x0,0x0], [0x4,0x10,0x1,0x0], [0x6,0x10,0x0,0x0], [0x7,0x10,0x0,0x0],
        [0x18,0x0,0x0,0x0], [0x18,0x1,0x0,0x0], [0x18,0x0,0x0,0x0], [0x18,0x3,0x0,0x0],
        [0x1c,0x0,0x0,0x0], [0x1c,0x1,0x0,0x0], [0x1e,0x0,0x0,0x0], [0x1f,0x0,0x0,0x0],
        [0x0,0x0,0x0,0x0], [0x1,0x0,0x0,0x0], [0x0,0x0,0x0,0x0], [0x3,0x0,0x0,0x0],
        [0x4,0x0,0x0,0x0], [0x4,0x1,0x0,0x0], [0x6,0x0,0x0,0x0], [0x7,0x0,0x0,0x0],
        [0x0,0x0,0x0,0x0], [0x1,0x0,0x0,0x0], [0x0,0x0,0x0,0x0], [0x3,0x0,0x0,0x0],
        [0xc,0x0,0x0,0x0], [0xc,0x1,0x0,0x0], [0xe,0x0,0x0,0x0], [0xf,0x0,0x0,0x0],
        [0x30,0x0,0x0,0x0], [0x30,0x1,0x0,0x0], [0x30,0x0,0x0,0x0], [0x3,0x30,0x0,0x0],
        [0x4,0x30,0x0,0x0], [0x4,0x30,0x1,0x0], [0x6,0x30,0x0,0x0], [0x7,0x30,0x0,0x0],
        [0x38,0x0,0x0,0x0], [0x38,0x1,0x0,0x0], [0x38,0x0,0x0,0x0], [0x38,0x3,0x0,0x0],
        [0x3c,0x0,0x0,0x0], [0x3c,0x1,0x0,0x0], [0x3e,0x0,0x0,0x0], [0x3f,0x0,0x0,0x0],
        [0x40,0x0,0x0,0x0], [0x1,0x40,0x0,0x0], [0x40,0x0,0x0,0x0], [0x3,0x40,0x0,0x0],
        [0x4,0x40,0x0,0x0], [0x4,0x1,0x40,0x0], [0x6,0x40,0x0,0x0], [0x7,0x40,0x0,0x0],
        [0x40,0x0,0x0,0x0], [0x1,0x40,0x0,0x0], [0x40,0x0,0x0,0x0], [0x3,0x40,0x0,0x0],
        [0xc,0x40,0x0,0x0], [0xc,0x1,0x40,0x0], [0xe,0x40,0x0,0x0], [0xf,0x40,0x0,0x0],
        [0x10,0x40,0x0,0x0], [0x10,0x1,0x40,0x0], [0x10,0x40,0x0,0x0], [0x3,0x10,0x40,0x0],
        [0x4,0x10,0x40,0x0], [0x4,0x10,0x1,0x40], [0x6,0x10,0x40,0x0], [0x7,0x10,0x40,0x0],
        [0x18,0x40,0x0,0x0], [0x18,0x1,0x40,0x0], [0x18,0x40,0x0,0x0], [0x18,0x3,0x40,0x0],
        [0x1c,0x40,0x0,0x0], [0x1c,0x1,0x40,0x0], [0x1e,0x40,0x0,0x0], [0x1f,0x40,0x0,0x0],
        [0x60,0x0,0x0,0x0], [0x1,0x60,0x0,0x0], [0x60,0x0,0x0,0x0], [0x3,0x60,0x0,0x0],
        [0x4,0x60,0x0,0x0], [0x4,0x1,0x60,0x0], [0x6,0x60,0x0,0x0], [0x7,0x60,0x0,0x0],
        [0x60,0x0,0x0,0x0], [0x1,0x60,0x0,0x0], [0x60,0x0,0x0,0x0], [0x3,0x60,0x0,0x0],
        [0xc,0x60,0x0,0x0], [0xc,0x1,0x60,0x0], [0xe,0x60,0x0,0x0], [0xf,0x60,0x0,0x0],
        [0x70,0x0,0x0,0x0], [0x70,0x1,0x0,0x0], [0x70,0x0,0x0,0x0], [0x3,0x70,0x0,0x0],
        [0x4,0x70,0x0,0x0], [0x4,0x70,0x1,0x0], [0x6,0x70,0x0,0x0], [0x7,0x70,0x0,0x0],
        [0x78,0x0,0x0,0x0], [0x78,0x1,0x0,0x0], [0x78,0x0,0x0,0x0], [0x78,0x3,0x0,0x0],
        [0x7c,0x0,0x0,0x0], [0x7c,0x1,0x0,0x0], [0x7e,0x0,0x0,0x0], [0x7f,0x0,0x0,0x0],
        [0x0,0x0,0x0,0x0], [0x81,0x0,0x0,0x0], [0x0,0x0,0x0,0x0], [0x83,0x0,0x0,0x0],
        [0x4,0x0,0x0,0x0], [0x4,0x81,0x0,0x0], [0x6,0x0,0x0,0x0], [0x87,0x0,0x0,0x0],
        [0x0,0x0,0x0,0x0], [0x81,0x0,0x0,0x0], [0x0,0x0,0x0,0x0], [0x83,0x0,0x0,0x0],
        [0xc,0x0,0x0,0x0], [0xc,0x81,0x0,0x0], [0xe,0x0,0x0,0x0], [0x8f,0x0,0x0,0x0],
        [0x10,0x0,0x0,0x0], [0x10,0x81,0x0,0x0], [0x10,0x0,0x0,0x0], [0x83,0x10,0x0,0x0],
        [0x4,0x10,0x0,0x0], [0x4,0x10,0x81,0x0], [0x6,0x10,0x0,0x0], [0x87,0x10,0x0,0x0],
        [0x18,0x0,0x0,0x0], [0x18,0x81,0x0,0x0], [0x18,0x0,0x0,0x0], [0x18,0x83,0x0,0x0],
        [0x1c,0x0,0x0,0x0], [0x1c,0x81,0x0,0x0], [0x1e,0x0,0x0,0x0], [0x9f,0x0,0x0,0x0],
        [0x0,0x0,0x0,0x0], [0x81,0x0,0x0,0x0], [0x0,0x0,0x0,0x0], [0x83,0x0,0x0,0x0],
        [0x4,0x0,0x0,0x0], [0x4,0x81,0x0,0x0], [0x6,0x0,0x0,0x0], [0x87,0x0,0x0,0x0],
        [0x0,0x0,0x0,0x0], [0x81,0x0,0x0,0x0], [0x0,0x0,0x0,0x0], [0x83,0x0,0x0,0x0],
        [0xc,0x0,0x0,0x0], [0xc,0x81,0x0,0x0], [0xe,0x0,0x0,0x0], [0x8f,0x0,0x0,0x0],
        [0x30,0x0,0x0,0x0], [0x30,0x81,0x0,0x0], [0x30,0x0,0x0,0x0], [0x83,0x30,0x0,0x0],
        [0x4,0x30,0x0,0x0], [0x4,0x30,0x81,0x0], [0x6,0x30,0x0,0x0], [0x87,0x30,0x0,0x0],
        [0x38,0x0,0x0,0x0], [0x38,0x81,0x0,0x0], [0x38,0x0,0x0,0x0], [0x38,0x83,0x0,0x0],
        [0x3c,0x0,0x0,0x0], [0x3c,0x81,0x0,0x0], [0x3e,0x0,0x0,0x0], [0xbf,0x0,0x0,0x0],
        [0xc0,0x0,0x0,0x0], [0xc1,0x0,0x0,0x0], [0xc0,0x0,0x0,0x0], [0xc3,0x0,0x0,0x0],
        [0x4,0xc0,0x0,0x0], [0x4,0xc1,0x0,0x0], [0x6,0xc0,0x0,0x0], [0xc7,0x0,0x0,0x0],
        [0xc0,0x0,0x0,0x0], [0xc1,0x0,0x0,0x0], [0xc0,0x0,0x0,0x0], [0xc3,0x0,0x0,0x0],
        [0xc,0xc0,0x0,0x0], [0xc,0xc1,0x0,0x0], [0xe,0xc0,0x0,0x0], [0xcf,0x0,0x0,0x0],
        [0x10,0xc0,0x0,0x0], [0x10,0xc1,0x0,0x0], [0x10,0xc0,0x0,0x0], [0xc3,0x10,0x0,0x0],
        [0x4,0x10,0xc0,0x0], [0x4,0x10,0xc1,0x0], [0x6,0x10,0xc0,0x0], [0xc7,0x10,0x0,0x0],
        [0x18,0xc0,0x0,0x0], [0x18,0xc1,0x0,0x0], [0x18,0xc0,0x0,0x0], [0x18,0xc3,0x0,0x0],
        [0x1c,0xc0,0x0,0x0], [0x1c,0xc1,0x0,0x0], [0x1e,0xc0,0x0,0x0], [0xdf,0x0,0x0,0x0],
        [0xe0,0x0,0x0,0x0], [0xe1,0x0,0x0,0x0], [0xe0,0x0,0x0,0x0], [0xe3,0x0,0x0,0x0],
        [0x4,0xe0,0x0,0x0], [0x4,0xe1,0x0,0x0], [0x6,0xe0,0x0,0x0], [0xe7,0x0,0x0,0x0],
        [0xe0,0x0,0x0,0x0], [0xe1,0x0,0x0,0x0], [0xe0,0x0,0x0,0x0], [0xe3,0x0,0x0,0x0],
        [0xc,0xe0,0x0,0x0], [0xc,0xe1,0x0,0x0], [0xe,0xe0,0x0,0x0], [0xef,0x0,0x0,0x0],
        [0xf0,0x0,0x0,0x0], [0xf1,0x0,0x0,0x0], [0xf0,0x0,0x0,0x0], [0xf3,0x0,0x0,0x0],
        [0x4,0xf0,0x0,0x0], [0x4,0xf1,0x0,0x0], [0x6,0xf0,0x0,0x0], [0xf7,0x0,0x0,0x0],
        [0xf8,0x0,0x0,0x0], [0xf9,0x0,0x0,0x0], [0xf8,0x0,0x0,0x0], [0xfb,0x0,0x0,0x0],
        [0xfc,0x0,0x0,0x0], [0xfd,0x0,0x0,0x0], [0xfe,0x0,0x0,0x0], [0xff,0x0,0x0,0x0],
    ];

    #[test]
    fn neighbours_follow_pink_order() {
        // voisin() and voisin26() on a 5 x 5 (x 5) image, centre point.
        let grid = Grid::new(&[5, 5], Adjacency::Large);
        assert_eq!(grid.offsets, [1, -4, -5, -6, -1, 4, 5, 6]);
        let grid = Grid::new(&[5, 5, 5], Adjacency::Large);
        let (ps, rs) = (25, 5);
        let plane =
            |z: isize| [1, 1 - rs, -rs, -rs - 1, -1, -1 + rs, rs, rs + 1].map(|o| z * ps + o);
        let mut expected: Vec<isize> = plane(1).to_vec();
        expected.push(ps);
        expected.extend(plane(0));
        expected.extend(plane(-1));
        expected.push(-ps);
        assert_eq!(grid.offsets, expected);
        let seen = grid.bits.iter().fold(0u32, |s, &b| s | 1 << b);
        assert_eq!(seen, (1 << 26) - 1);
    }

    #[test]
    fn simplicity_matches_pink_topotab() {
        // pdestr4/pconstr4: TopoTab of the section = (1, 1), 8-connected section.
        // pdestr8/pconstr8: TopoTab of the complement = (1, 1), 4-connected section.
        let large = Grid::new(&[3, 3], Adjacency::Large);
        let small = Grid::new(&[3, 3], Adjacency::Small);
        for mask in 0..256usize {
            assert_eq!(large.bits, [0, 1, 2, 3, 4, 5, 6, 7]);
            let c = mask as u32;
            assert_eq!(
                large.is_simple(c),
                PINK_TOPO[mask] == (1, 1),
                "4: {mask:#x}"
            );
            let complement = !mask & 0xff;
            assert_eq!(
                small.is_simple(c),
                PINK_TOPO[complement] == (1, 1),
                "8: {mask:#x}"
            );
            let (t8, t4_bar) = large.numbers[mask];
            assert_eq!((t4_bar, t8), PINK_TOPO[mask], "numbers: {mask:#x}");
        }
    }

    #[test]
    fn side_components_match_pink_comp4tab() {
        for mask in 0..256usize {
            let (components, count) = side_components(mask as u8);
            let mut ours: Vec<u8> = components[..count].to_vec();
            let mut pink: Vec<u8> = PINK_COMP4[mask]
                .iter()
                .copied()
                .filter(|&c| c != 0)
                .collect();
            ours.sort();
            pink.sort();
            assert_eq!(ours, pink, "mask {mask:#x}");
            // Pink's lambdadestr4 counts t4mm of the complement of `mask`.
            assert_eq!(count, PINK_TOPO[!mask & 0xff].0 as usize, "count {mask:#x}");
        }
    }

    #[test]
    fn queues_follow_pink() {
        // Fah: a point pushed below the served level is late, served first.
        let mut fah = HierarchicalQueue::new(true);
        fah.push(1, 5);
        fah.push(2, 7);
        fah.push(3, 5);
        assert_eq!(fah.pop(), Some(1));
        fah.push(4, 2);
        fah.push(5, 6);
        let order: Vec<_> = std::iter::from_fn(|| fah.pop()).collect();
        assert_eq!(order, [4, 3, 5, 2]);
        // Fahp: the lower level becomes the served one.
        let mut fahp = HierarchicalQueue::new(false);
        fahp.push(1, 5);
        fahp.push(3, 5);
        assert_eq!(fahp.pop(), Some(1));
        fahp.push(4, 2);
        fahp.push(6, 2);
        fahp.push(5, 9);
        let order: Vec<_> = std::iter::from_fn(|| fahp.pop()).collect();
        assert_eq!(order, [4, 6, 3, 5]);
    }

    #[test]
    fn bump_examples() {
        // The docstring examples of pink26.
        let mut image = vec![0u8; 49];
        for r in 1..6 {
            for c in 1..6 {
                image[r * 7 + c] = 40;
            }
        }
        image[24] = 90;
        let mut peak = vec![0u8; 49];
        peak[24] = 90;
        assert_eq!(homotopic_kernel(&image, &[7, 7], 4, None), peak);
        assert_eq!(homotopic_thinning(&image, &[7, 7], 4, None, None), peak);
        let one = homotopic_thinning(&image, &[7, 7], 4, None, Some(1));
        for r in 0..7 {
            for c in 0..7 {
                let inner = (2..5).contains(&r) && (2..5).contains(&c);
                let expected = if r == 3 && c == 3 {
                    90
                } else if inner {
                    40
                } else {
                    0
                };
                assert_eq!(one[r * 7 + c], expected);
            }
        }
        let dual: Vec<u8> = image.iter().map(|&v| 255 - v).collect();
        let raised = homotopic_thickening(&dual, &[7, 7], 8, None, None);
        assert_eq!(raised, peak.iter().map(|&v| 255 - v).collect::<Vec<_>>());
    }

    #[test]
    fn lambda_kernel_erases_low_bumps() {
        let (rows, columns) = (5, 11);
        let mut image = vec![0u8; rows * columns];
        for r in 1..4 {
            for c in 1..4 {
                image[r * columns + c] = 90;
                image[r * columns + c + 6] = 30;
            }
        }
        let zero = lambda_kernel(&image, &[rows, columns], 0, None);
        assert_eq!(zero[2 * columns + 2], 90);
        assert_eq!(zero[2 * columns + 8], 30);
        assert_eq!(zero.iter().filter(|&&v| v != 0).count(), 2);
        let thirty = lambda_kernel(&image, &[rows, columns], 30, None);
        assert_eq!(thirty[2 * columns + 2], 90);
        assert_eq!(thirty.iter().filter(|&&v| v != 0).count(), 1);
    }
}
