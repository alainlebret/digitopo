// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
// Portions Copyright ESIEE (2009): from Pink (Michel Couprie, Gilles Bertrand), through pink26.

//! Sequential homotopic skeletons guided by a priority (2D and 3D).
//!
//! The order in which the points are examined follows Pink's `lskelubp2`,
//! `lskelubp3d2`, `lskelcurv` and `lskelcurv3d` (lskeletons.c, as wrapped by
//! pink26), so that the results are identical point by point:
//!
//! * the points wait in a copy of Pink's red-black tree (see
//!   `pink_rbt`), with the same initial capacity, so that points of
//!   equal key leave in the same order as in Pink;
//! * the neighbours are visited in Pink's direction order (`voisin`,
//!   `voisin6`, `voisin26` in mccodimage.c);
//! * the curvilinear skeleton uses Pink's keys `10 * priority + d` (2D) and
//!   `30 * priority + d` (3D), where d codes the background face neighbours
//!   (`typedir2d`, `typedir3d`), and Pink's batches of equal `key / 10`.
//!
//! These details were read in pink26's copy of Pink (CeCILL v2.0). The
//! simplicity test itself is the one of Couprie and Bertrand (2009).

use crate::error::{Error, Result, check_image, check_same};
use std::collections::VecDeque;

use crate::Adjacency;
use crate::cube::Cube;
use crate::grid::{Grid, Padded, order};
use crate::numbers::Neighbourhood;
use crate::pink_rbt::PinkTree;
use rayon::prelude::*;

/// Pink's neighbour offsets, in Pink's direction order.
struct PinkOrder {
    /// All neighbours (voisin: 8 in 2D; voisin26: 26 in 3D).
    all: Vec<isize>,
    /// Face neighbours (voisin with k even in 2D, voisin6 in 3D): E, N, W, S
    /// in 2D, then front (-plane) and back (+plane) in 3D.
    faces: Vec<isize>,
    /// Background tests of typedir: north, south, east, west, front, back.
    north: isize,
    south: isize,
    east: isize,
    west: isize,
    front: isize,
    back: isize,
}

impl PinkOrder {
    fn new(grid: &Grid) -> Self {
        let three_d = grid.dim == 3;
        let offset = |d| grid.offset(d);
        PinkOrder {
            all: grid.offsets(&order::pink(if three_d { 26 } else { 8 })),
            faces: grid.offsets(&order::pink(if three_d { 6 } else { 4 })),
            north: offset([0, -1, 0]),
            south: offset([0, 1, 0]),
            east: offset([0, 0, 1]),
            west: offset([0, 0, -1]),
            front: if three_d { offset([-1, 0, 0]) } else { 0 },
            back: if three_d { offset([1, 0, 0]) } else { 0 },
        }
    }

    /// Pink's typedir2d: code (0..=9) of the background face neighbours.
    fn direction_2d(background: &dyn Fn(usize) -> bool) -> i64 {
        let (n, s, e, o) = (background(0), background(1), background(2), background(3));
        match (n as u8) + (s as u8) + (e as u8) + (o as u8) {
            0 => 9,
            1 if n => 8,
            1 if s => 7,
            1 if e => 6,
            1 => 5,
            _ if n && e => 4,
            _ if s && o => 3,
            _ if n && o => 2,
            _ => 1,
        }
    }

    /// Pink's typedir3d (NBDIR44): code (0..=44) of the background face neighbours.
    fn direction_3d(background: &dyn Fn(usize) -> bool) -> i64 {
        let (n, s, e, o) = (background(0), background(1), background(2), background(3));
        let (a, d) = (background(4), background(5));
        let sum = [n, s, e, o, a, d].iter().filter(|&&v| v).count();
        let code = match sum {
            0 => return 0,
            1 => [n, s, e, o, a].iter().position(|&v| v).map_or(6, |i| i + 1),
            2 => {
                let pairs = [
                    (n, e),
                    (s, o),
                    (e, a),
                    (o, d),
                    (a, n),
                    (d, s),
                    (n, o),
                    (s, e),
                    (e, d),
                    (o, a),
                    (a, s),
                ];
                pairs
                    .iter()
                    .position(|&(p, q)| p && q)
                    .map_or(18, |i| i + 7)
            }
            3 => {
                let triples = [
                    (n, e, a),
                    (s, o, d),
                    (n, e, d),
                    (s, o, a),
                    (n, o, a),
                    (s, e, d),
                    (n, o, d),
                ];
                triples
                    .iter()
                    .position(|&(p, q, r)| p && q && r)
                    .map_or(26, |i| i + 19)
            }
            4 => {
                let missing = [
                    (n, e),
                    (s, o),
                    (e, a),
                    (o, d),
                    (a, n),
                    (d, s),
                    (n, o),
                    (s, e),
                    (e, d),
                    (o, a),
                    (a, s),
                ];
                missing
                    .iter()
                    .position(|&(p, q)| !p && !q)
                    .map_or(38, |i| i + 27)
            }
            5 => [n, s, e, o, a]
                .iter()
                .position(|&v| !v)
                .map_or(44, |i| i + 39),
            _ => return 0, // six background faces: an isolated point, never queued as simple
        };
        45 - code as i64
    }

    /// Pink's code for the background face neighbours given by `background`
    /// (north, south, east, west, then front and back in 3D).
    fn direction_from(&self, background: &dyn Fn(usize) -> bool) -> i64 {
        if self.front == 0 {
            Self::direction_2d(background)
        } else {
            Self::direction_3d(background)
        }
    }
}

// Flags of a point of the padded image.
const OBJECT: u8 = 1;
const QUEUED: u8 = 2;
const CONSTRAINT: u8 = 4;
const INHIBIT: u8 = 8;
const SECOND: u8 = 16;

/// Inputs shared by the two skeletons, on the padded grid.
struct Thinning {
    shape: Vec<usize>,
    /// Geometry of the padded image (its data is dropped after the flags are built).
    padded: Padded,
    /// One byte of flags per point of the padded image.
    flags: Vec<u8>,
    priority: Vec<i32>,
    /// Neighbour offsets in the bit order of the cube.
    offsets: Vec<isize>,
    cube: Cube,
    neighbourhood: Neighbourhood,
    order: PinkOrder,
    /// Pink's direction code for each pattern of background face neighbours
    /// (bit i of the pattern: face `direction_bits[i]` of the configuration).
    directions: Vec<i32>,
    direction_bits: Vec<u32>,
    adjacency: Adjacency,
}

impl Thinning {
    fn new(
        image: &[bool],
        shape: &[usize],
        adjacency: Adjacency,
        priority: Option<&[i32]>,
        inhibit: Option<&[bool]>,
    ) -> Result<Self> {
        // The public functions checked the arguments (see `check_thinning`).
        let padded = Padded::new(image, shape);
        let mut flags: Vec<u8> = padded.data.iter().map(|&p| p as u8).collect();
        let priority = match priority {
            Some(p) => {
                let mut padded_priority = vec![0i32; padded.data.len()];
                let width = padded.width();
                for (row, start) in padded.row_starts().enumerate() {
                    padded_priority[start..start + width]
                        .copy_from_slice(&p[row * width..(row + 1) * width]);
                }
                padded_priority
            }
            None => crate::distance::squared_distance_padded(&padded)?,
        };
        if let Some(inhibit) = inhibit {
            for (i, x) in padded.interior().enumerate() {
                if inhibit[i] {
                    flags[x] |= INHIBIT;
                }
            }
        }
        let offsets = padded.offsets();
        let order = PinkOrder::new(&padded.grid);
        // Bits of the configuration that hold the six (four) face neighbours,
        // in typedir's order: north, south, east, west, front, back.
        let mut face_offsets = vec![order.north, order.south, order.east, order.west];
        if shape.len() == 3 {
            face_offsets.extend([order.front, order.back]);
        }
        let direction_bits: Vec<u32> = face_offsets
            .iter()
            .map(|o| offsets.iter().position(|q| q == o).unwrap() as u32)
            .collect();
        let directions = (0..1usize << face_offsets.len())
            .map(|pattern| {
                let background = |i: usize| pattern >> i & 1 == 1;
                order.direction_from(&background) as i32
            })
            .collect();
        let mut padded = padded;
        padded.data = Vec::new();
        Ok(Thinning {
            shape: padded.shape.clone(),
            padded,
            cube: Cube::new(shape.len()),
            neighbourhood: Neighbourhood::new(shape.len()),
            flags,
            priority,
            offsets,
            order,
            directions,
            direction_bits,
            adjacency,
        })
    }

    #[inline]
    fn object(&self, x: usize) -> bool {
        self.flags[x] & OBJECT != 0
    }

    #[inline]
    fn config(&self, x: usize) -> u32 {
        let mut bits = 0u32;
        for (bit, &offset) in self.offsets.iter().enumerate() {
            bits |= ((self.flags[(x as isize + offset) as usize] & OBJECT) as u32) << bit;
        }
        bits
    }

    #[inline]
    fn is_simple(&self, config: u32) -> bool {
        if self.shape.len() == 3 {
            self.neighbourhood.is_simple(config, self.adjacency)
        } else {
            self.cube.is_simple_for(config as u128, self.adjacency) // table of 256
        }
    }

    #[inline]
    fn t_above_one(&self, config: u32) -> bool {
        if self.shape.len() == 2 {
            self.neighbourhood.numbers32(config, self.adjacency).0 > 1 // table of 256
        } else {
            self.neighbourhood.t_above_one(config, self.adjacency)
        }
    }

    #[inline]
    fn t_bar_above_one(&self, config: u32) -> bool {
        if self.shape.len() == 2 {
            self.neighbourhood.numbers32(config, self.adjacency).1 > 1
        } else {
            self.neighbourhood.t_bar_above_one(config, self.adjacency)
        }
    }

    /// Pink's typedir, read on the configuration.
    #[inline]
    fn direction(&self, config: u32) -> i32 {
        let mut pattern = 0usize;
        for (i, &bit) in self.direction_bits.iter().enumerate() {
            pattern |= ((((config >> bit) & 1) ^ 1) as usize) << i;
        }
        self.directions[pattern]
    }

    fn has_background_neighbour(&self, x: usize, offsets: &[isize]) -> bool {
        offsets
            .iter()
            .any(|&o| self.flags[(x as isize + o) as usize] & OBJECT == 0)
    }

    /// Initial capacity of Pink's tree: 2 rs + 2 cs (+ 2 ds), or the faces
    /// of the image in 3D for the ultimate skeleton.
    fn capacity(&self, ultimate: bool) -> usize {
        let shape = &self.shape;
        let (rs, cs) = (shape[shape.len() - 1], shape[shape.len() - 2]);
        match (shape.len(), ultimate) {
            (2, _) => 2 * rs + 2 * cs,
            (_, true) => 2 * rs * cs + 2 * rs * shape[0] + 2 * shape[0] * cs,
            (_, false) => 2 * rs + 2 * cs + 2 * shape[0],
        }
    }

    fn result(&self) -> Vec<bool> {
        self.padded.gather(|x| self.flags[x] & OBJECT != 0)
    }
}

/// Ultimate homotopic skeleton (Pink's lskelubp2 and lskelubp3d2).
pub fn ultimate_skeleton(
    image: &[bool],
    shape: &[usize],
    adjacency: Adjacency,
    priority: Option<&[i32]>,
    inhibit: Option<&[bool]>,
) -> Result<Vec<bool>> {
    check_thinning(image, shape, priority, inhibit)?;
    let mut t = Thinning::new(image, shape, adjacency, priority, inhibit)?;
    let size = t.flags.len();
    let mut queue = PinkTree::new(t.capacity(true));
    // The border test uses all the neighbours (bordext8, bordext26), whatever the adjacency.
    let all = t.order.all.clone();
    for x in 0..size {
        if t.flags[x] & (OBJECT | INHIBIT) == OBJECT && t.has_background_neighbour(x, &all) {
            queue.insert(t.priority[x], x);
            t.flags[x] |= QUEUED;
        }
    }
    while !queue.is_empty() {
        let x = queue.pop_min();
        t.flags[x] &= !QUEUED;
        if t.is_simple(t.config(x)) {
            t.flags[x] &= !OBJECT;
            for &o in &all {
                let y = (x as isize + o) as usize;
                if t.flags[y] & (OBJECT | INHIBIT | QUEUED) == OBJECT {
                    queue.insert(t.priority[y], y);
                    t.flags[y] |= QUEUED;
                }
            }
        }
    }
    Ok(t.result())
}

/// Curvilinear homotopic skeleton (Pink's lskelcurv and lskelcurv3d).
///
/// Points where the object is locally a curve (T > 1) become constraints
/// and are kept, together with the points of `inhibit`.
pub fn curvilinear_skeleton(
    image: &[bool],
    shape: &[usize],
    adjacency: Adjacency,
    priority: Option<&[i32]>,
    inhibit: Option<&[bool]>,
) -> Result<Vec<bool>> {
    check_thinning(image, shape, priority, inhibit)?;
    let default_priority = priority.is_none();
    let priority = priority.map(safe_priority).transpose()?;
    let mut t = Thinning::new(image, shape, adjacency, priority.as_deref(), inhibit)?;
    // The default priority (squared distance) follows the same rule: above
    // about 7 * 10^7 (an inradius of about 8 500 points), `priority * factor`
    // would overflow the int32 key; the dense rank keeps the order.
    if default_priority
        && t.priority
            .iter()
            .any(|v| !(PASS_THROUGH_MIN..=PASS_THROUGH_MAX).contains(v))
    {
        t.priority = safe_priority(&t.priority)?.into_owned();
    }
    let size = t.flags.len();
    let three_d = shape.len() == 3;
    let factor: i32 = if three_d { 30 } else { 10 };
    // The initial constraints only read the object points (independent of
    // the scan order). In 3D, where T costs most, they are computed in
    // parallel: 4 % faster on 128^3; in 2D the parallel pass slowed the
    // sequential loop that follows (6 % on 1024^2), so it stays sequential.
    let constrained_at =
        |x: usize| t.flags[x] & INHIBIT != 0 || (t.object(x) && t.t_above_one(t.config(x)));
    let constrained: Vec<bool> = if three_d {
        (0..size).into_par_iter().map(constrained_at).collect()
    } else {
        (0..size).map(constrained_at).collect()
    };
    for (flag, &c) in t.flags.iter_mut().zip(&constrained) {
        if c {
            *flag |= CONSTRAINT;
        }
    }
    // Neighbours visited after a removal, and the border test: face
    // neighbours for the small adjacency, all neighbours for the large one.
    let visited = match t.adjacency {
        Adjacency::Large => t.order.all.clone(),
        Adjacency::Small => t.order.faces.clone(),
    };
    // Pink computes the key in int32 (and stores it as a double).
    let key = |t: &Thinning, x: usize, config: u32| t.priority[x] * factor + t.direction(config);
    let mut queue = PinkTree::new(t.capacity(false));
    for x in 0..size {
        if t.object(x) && t.has_background_neighbour(x, &visited) {
            queue.insert(key(&t, x, t.config(x)), x);
            t.flags[x] |= QUEUED;
        }
    }

    if three_d && t.adjacency == Adjacency::Large {
        // lskelcurv3d, 26-connectivity: one point at a time.
        while !queue.is_empty() {
            let x = queue.pop_min();
            t.flags[x] &= !QUEUED;
            if t.flags[x] & CONSTRAINT != 0 || !t.is_simple(t.config(x)) {
                continue;
            }
            t.flags[x] &= !OBJECT;
            for &o in &visited {
                let y = (x as isize + o) as usize;
                if !t.object(y) {
                    continue;
                }
                let config = t.config(y);
                if t.flags[y] & CONSTRAINT == 0 && t.t_above_one(config) {
                    t.flags[y] |= CONSTRAINT;
                }
                if t.flags[y] & (CONSTRAINT | QUEUED) == 0 {
                    queue.insert(key(&t, y, config), y);
                    t.flags[y] |= QUEUED;
                }
            }
        }
        return Ok(t.result());
    }

    // lskelcurv (2D) and lskelcurv3d with 6-connectivity: batches of equal key / 10.
    // In 2D the new constraints are read on T bar, in 3D on T (as in Pink).
    let mut first = VecDeque::new();
    let mut second = VecDeque::new();
    while !queue.is_empty() {
        let level = queue.min_key() / 10;
        while !queue.is_empty() && queue.min_key() / 10 == level {
            first.push_back(queue.pop_min());
        }
        while let Some(x) = first.pop_front() {
            t.flags[x] &= !QUEUED;
            if t.flags[x] & CONSTRAINT != 0 || !t.is_simple(t.config(x)) {
                continue;
            }
            t.flags[x] &= !OBJECT;
            for &o in &visited {
                let y = (x as isize + o) as usize;
                if !t.object(y) {
                    continue;
                }
                if t.flags[y] & SECOND == 0 {
                    second.push_back(y);
                    t.flags[y] |= SECOND;
                }
                if t.flags[y] & (CONSTRAINT | QUEUED) == 0 {
                    queue.insert(key(&t, y, t.config(y)), y);
                    t.flags[y] |= QUEUED;
                }
            }
        }
        while let Some(x) = second.pop_front() {
            t.flags[x] &= !SECOND;
            if t.flags[x] & CONSTRAINT == 0 {
                let config = t.config(x);
                let above = if three_d {
                    t.t_above_one(config)
                } else {
                    t.t_bar_above_one(config)
                };
                if above {
                    t.flags[x] |= CONSTRAINT;
                }
            }
        }
    }
    Ok(t.result())
}

/// Shape kept by [`parallel_skeleton`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParallelShape {
    Ultimate,
    Curvilinear,
    Surface,
}

/// Parallel thinning with critical kernels, for an 8-connected (2D) or
/// 26-connected (3D) object. `None` when the combination is not provided
/// (as in pink26: 2D curvilinear asymmetric, 2D surface, 3D surface asymmetric).
pub fn parallel_skeleton(
    image: &[bool],
    shape: &[usize],
    kind: ParallelShape,
    symmetric: bool,
    max_steps: Option<usize>,
    inhibit: Option<&[bool]>,
) -> Result<Vec<bool>> {
    check_thinning(image, shape, None, inhibit)?;
    if max_steps == Some(0) {
        return Ok(image.to_vec());
    }
    let result = match (shape.len(), kind, symmetric) {
        (2, ParallelShape::Ultimate, true) => {
            Some(crate::parallel2d::mk2(image, shape, max_steps, inhibit))
        }
        (2, ParallelShape::Ultimate, false) => {
            Some(crate::parallel2d::nk2b(image, shape, max_steps, inhibit))
        }
        (2, ParallelShape::Curvilinear, true) => {
            Some(crate::parallel2d::ck2(image, shape, max_steps, inhibit))
        }
        (3, ParallelShape::Ultimate, true) => {
            Some(crate::parallel3d::mk3(image, shape, max_steps, inhibit))
        }
        (3, ParallelShape::Ultimate, false) => {
            Some(crate::parallel3d::amk3(image, shape, max_steps, inhibit))
        }
        (3, ParallelShape::Curvilinear, true) => {
            Some(crate::parallel3d::ck3a(image, shape, max_steps, inhibit))
        }
        (3, ParallelShape::Curvilinear, false) => {
            Some(crate::parallel3d::ack3a(image, shape, max_steps, inhibit))
        }
        (3, ParallelShape::Surface, true) => {
            Some(crate::parallel3d::sk3(image, shape, max_steps, inhibit))
        }
        _ => None,
    };
    match result {
        Some(r) => r,
        None => Err(Error::NotProvided(format!(
            "parallel_skeleton does not provide {kind:?} with symmetric = {symmetric} in {}D",
            shape.len()
        ))),
    }
}

// Pink computes the keys of the curvilinear skeleton, `30 * priority + d`
// (d <= 44; `10 * priority + d` in 2D), in int32: these priorities cannot
// overflow (C division truncates toward zero, as Rust's).
const PASS_THROUGH_MIN: i32 = i32::MIN / 30;
const PASS_THROUGH_MAX: i32 = (i32::MAX - 44) / 30;

/// pink26's rule for the priorities of the curvilinear skeleton: kept when
/// they all lie in the safe range, otherwise replaced by their dense rank
/// (0 for the smallest, equal values get equal ranks), which keeps their
/// order. (The Python package applies the same rule before the call.)
fn safe_priority(priority: &[i32]) -> Result<std::borrow::Cow<'_, [i32]>> {
    let safe = PASS_THROUGH_MIN..=PASS_THROUGH_MAX;
    if priority.iter().all(|v| safe.contains(v)) {
        return Ok(std::borrow::Cow::Borrowed(priority));
    }
    let mut distinct = priority.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() > PASS_THROUGH_MAX as usize + 1 {
        return Err(Error::Argument(format!(
            "priority has {} distinct values, at most {} are supported",
            distinct.len(),
            PASS_THROUGH_MAX as usize + 1
        )));
    }
    Ok(std::borrow::Cow::Owned(
        priority
            .iter()
            .map(|v| distinct.binary_search(v).expect("a value of the priority") as i32)
            .collect(),
    ))
}

/// Arguments of the skeletons: a 2D or 3D image, and a priority and an
/// inhibit image of the same size.
fn check_thinning(
    image: &[bool],
    shape: &[usize],
    priority: Option<&[i32]>,
    inhibit: Option<&[bool]>,
) -> Result<()> {
    check_image(image.len(), shape, 2..=3, "2D or 3D")?;
    check_same("priority", priority, image.len())?;
    check_same("inhibit", inhibit, image.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::euler::topology;

    fn disk(radius: i64) -> (Vec<bool>, [usize; 2]) {
        let n = (2 * radius + 3) as usize;
        let c = (n / 2) as i64;
        let image = (0..n * n)
            .map(|i| {
                let (y, x) = ((i / n) as i64 - c, (i % n) as i64 - c);
                x * x + y * y <= radius * radius
            })
            .collect();
        (image, [n, n])
    }

    #[test]
    fn a_disk_shrinks_to_one_point() {
        let (image, shape) = disk(5);
        for adjacency in [Adjacency::Large, Adjacency::Small] {
            let skeleton = ultimate_skeleton(&image, &shape, adjacency, None, None).unwrap();
            assert_eq!(skeleton.iter().filter(|&&p| p).count(), 1);
        }
    }

    #[test]
    fn skeletons_keep_the_topology_of_a_ring() {
        let (mut image, shape) = disk(6);
        let (hole, _) = disk(2);
        let offset = (shape[0] - 7) / 2;
        for (i, &h) in hole.iter().enumerate() {
            if h {
                image[(i / 7 + offset) * shape[1] + i % 7 + offset] = false;
            }
        }
        for adjacency in [Adjacency::Large, Adjacency::Small] {
            let before = topology(&image, &shape, adjacency).unwrap();
            for skeleton in [
                ultimate_skeleton(&image, &shape, adjacency, None, None).unwrap(),
                curvilinear_skeleton(&image, &shape, adjacency, None, None).unwrap(),
            ] {
                assert_eq!(topology(&skeleton, &shape, adjacency).unwrap(), before);
                assert!(skeleton.iter().zip(&image).all(|(&s, &i)| !s || i));
            }
        }
    }

    #[test]
    fn a_thin_bar_loses_its_two_ends() {
        // pink26's docstring example of curvilinear_skeleton.
        let mut bar = vec![false; 27];
        for c in 1..8 {
            bar[9 + c] = true;
        }
        let skeleton = curvilinear_skeleton(&bar, &[3, 9], Adjacency::Large, None, None).unwrap();
        let row: Vec<bool> = skeleton[9..18].to_vec();
        assert_eq!(
            row,
            [false, false, true, true, true, true, true, false, false]
        );
    }
}
