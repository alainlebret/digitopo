// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Sequential homotopic skeletons guided by a priority (2D and 3D).
//!
//! The order in which the points are examined follows Pink's `lskelubp2`,
//! `lskelubp3d2`, `lskelcurv` and `lskelcurv3d` (lskeletons.c, as wrapped by
//! pink26), so that the results are identical point by point:
//!
//! * the points wait in a copy of Pink's red-black tree (see
//!   [`crate::pink_rbt`]), with the same initial capacity, so that points of
//!   equal key leave in the same order as in Pink;
//! * the neighbours are visited in Pink's direction order (`voisin`,
//!   `voisin6`, `voisin26` in mccodimage.c);
//! * the curvilinear skeleton uses Pink's keys `10 * priority + d` (2D) and
//!   `30 * priority + d` (3D), where d codes the background face neighbours
//!   (`typedir2d`, `typedir3d`), and Pink's batches of equal `key / 10`.
//!
//! These details were read in pink26's copy of Pink (CeCILL v2.0). The
//! simplicity test itself is the one of Couprie and Bertrand (2009).

use std::collections::VecDeque;

use crate::Adjacency;
use crate::cube::Cube;
use crate::grid::{Padded, configuration};
use crate::numbers::Neighbourhood;
use crate::pink_rbt::PinkTree;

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
    fn new(strides: &[isize]) -> Self {
        let dim = strides.len();
        let rs = strides[dim - 2]; // one row
        let plane = [1, 1 - rs, -rs, -rs - 1, -1, -1 + rs, rs, rs + 1];
        if dim == 2 {
            return PinkOrder {
                all: plane.to_vec(),
                faces: vec![1, -rs, -1, rs],
                north: -rs,
                south: rs,
                east: 1,
                west: -1,
                front: 0,
                back: 0,
            };
        }
        let ps = strides[0]; // one plane
        let mut all: Vec<isize> = plane.iter().map(|&o| ps + o).collect();
        all.push(ps);
        all.extend(plane);
        all.extend(plane.iter().map(|&o| -ps + o));
        all.push(-ps);
        PinkOrder {
            all,
            faces: vec![1, -rs, -1, rs, -ps, ps],
            north: -rs,
            south: rs,
            east: 1,
            west: -1,
            front: -ps,
            back: ps,
        }
    }

    /// Pink's typedir2d: code (0..=9) of the background face neighbours.
    fn direction_2d(&self, f: &[bool], x: usize) -> i64 {
        let bg = |o: isize| !f[(x as isize + o) as usize];
        let (n, s, e, o) = (bg(self.north), bg(self.south), bg(self.east), bg(self.west));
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
    fn direction_3d(&self, f: &[bool], x: usize) -> i64 {
        let bg = |o: isize| !f[(x as isize + o) as usize];
        let (n, s, e, o) = (bg(self.north), bg(self.south), bg(self.east), bg(self.west));
        let (a, d) = (bg(self.front), bg(self.back));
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

    fn direction(&self, f: &[bool], x: usize) -> i64 {
        if self.front == 0 {
            self.direction_2d(f, x)
        } else {
            self.direction_3d(f, x)
        }
    }
}

/// Inputs shared by the two skeletons, on the padded grid.
struct Thinning {
    padded: Padded,
    priority: Vec<i64>,
    inhibit: Vec<bool>,
    offsets: Vec<isize>,
    cube: Cube,
    neighbourhood: Neighbourhood,
    order: PinkOrder,
    adjacency: Adjacency,
}

impl Thinning {
    fn new(
        image: &[bool],
        shape: &[usize],
        adjacency: Adjacency,
        priority: Option<&[i32]>,
        inhibit: Option<&[bool]>,
    ) -> Self {
        assert!(
            shape.len() == 2 || shape.len() == 3,
            "skeletons are defined in 2D and 3D"
        );
        let padded = Padded::new(image, shape);
        let mut padded_priority = vec![0i64; padded.data.len()];
        let mut padded_inhibit = vec![false; padded.data.len()];
        let default;
        let priority: Vec<i64> = match priority {
            Some(p) => p.iter().map(|&v| v as i64).collect(),
            None => {
                default = crate::distance::squared_distance(image, shape);
                default
            }
        };
        for (i, x) in padded.interior().enumerate() {
            padded_priority[x] = priority[i];
            padded_inhibit[x] = inhibit.is_some_and(|inhibit| inhibit[i]);
        }
        let offsets = padded.offsets();
        let order = PinkOrder::new(&padded.strides);
        Thinning {
            cube: Cube::new(shape.len()),
            neighbourhood: Neighbourhood::new(shape.len()),
            padded,
            priority: padded_priority,
            inhibit: padded_inhibit,
            offsets,
            order,
            adjacency,
        }
    }

    fn config(&self, x: usize) -> u128 {
        configuration(&self.padded.data, x, &self.offsets)
    }

    fn is_simple(&self, x: usize) -> bool {
        self.cube.is_simple_for(self.config(x), self.adjacency)
    }

    fn numbers(&self, x: usize) -> (u8, u8) {
        self.neighbourhood.numbers(self.config(x), self.adjacency)
    }

    fn has_background_neighbour(&self, x: usize, offsets: &[isize]) -> bool {
        offsets
            .iter()
            .any(|&o| !self.padded.data[(x as isize + o) as usize])
    }

    /// Initial capacity of Pink's tree: 2 rs + 2 cs (+ 2 ds), or the faces
    /// of the image in 3D for the ultimate skeleton.
    fn capacity(&self, ultimate: bool) -> usize {
        let shape = &self.padded.shape;
        let (rs, cs) = (shape[shape.len() - 1], shape[shape.len() - 2]);
        match (shape.len(), ultimate) {
            (2, _) => 2 * rs + 2 * cs,
            (_, true) => 2 * rs * cs + 2 * rs * shape[0] + 2 * shape[0] * cs,
            (_, false) => 2 * rs + 2 * cs + 2 * shape[0],
        }
    }

    fn result(&self) -> Vec<bool> {
        self.padded.crop(&self.padded.data)
    }
}

/// Ultimate homotopic skeleton (Pink's lskelubp2 and lskelubp3d2).
pub fn ultimate_skeleton(
    image: &[bool],
    shape: &[usize],
    adjacency: Adjacency,
    priority: Option<&[i32]>,
    inhibit: Option<&[bool]>,
) -> Vec<bool> {
    let mut t = Thinning::new(image, shape, adjacency, priority, inhibit);
    let size = t.padded.data.len();
    let mut queued = vec![false; size];
    let mut queue = PinkTree::new(t.capacity(true));
    // The border test uses all the neighbours (bordext8, bordext26), whatever the adjacency.
    let all = t.order.all.clone();
    for x in 0..size {
        if t.padded.data[x] && !t.inhibit[x] && t.has_background_neighbour(x, &all) {
            queue.insert(t.priority[x] as f64, x);
            queued[x] = true;
        }
    }
    while !queue.is_empty() {
        let x = queue.pop_min();
        queued[x] = false;
        if t.is_simple(x) {
            t.padded.data[x] = false;
            for &o in &all {
                let y = (x as isize + o) as usize;
                if t.padded.data[y] && !t.inhibit[y] && !queued[y] {
                    queue.insert(t.priority[y] as f64, y);
                    queued[y] = true;
                }
            }
        }
    }
    t.result()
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
) -> Vec<bool> {
    let mut t = Thinning::new(image, shape, adjacency, priority, inhibit);
    let size = t.padded.data.len();
    let three_d = shape.len() == 3;
    let factor: i32 = if three_d { 30 } else { 10 };
    let mut constraint = t.inhibit.clone();
    for x in 0..size {
        if t.padded.data[x] && t.numbers(x).0 > 1 {
            constraint[x] = true;
        }
    }
    // Neighbours visited after a removal, and the border test: face
    // neighbours for the small adjacency, all neighbours for the large one.
    let visited = match t.adjacency {
        Adjacency::Large => t.order.all.clone(),
        Adjacency::Small => t.order.faces.clone(),
    };
    // Pink computes the key in int32 and stores it as a double.
    let key = |t: &Thinning, x: usize| {
        (t.priority[x] as i32 * factor + t.order.direction(&t.padded.data, x) as i32) as f64
    };
    let mut queued = vec![false; size];
    let mut queue = PinkTree::new(t.capacity(false));
    for x in 0..size {
        if t.padded.data[x] && t.has_background_neighbour(x, &visited) {
            queue.insert(key(&t, x), x);
            queued[x] = true;
        }
    }

    if three_d && t.adjacency == Adjacency::Large {
        // lskelcurv3d, 26-connectivity: one point at a time.
        while !queue.is_empty() {
            let x = queue.pop_min();
            queued[x] = false;
            if constraint[x] || !t.is_simple(x) {
                continue;
            }
            t.padded.data[x] = false;
            for &o in &visited {
                let y = (x as isize + o) as usize;
                if !t.padded.data[y] {
                    continue;
                }
                if !constraint[y] && t.numbers(y).0 > 1 {
                    constraint[y] = true;
                }
                if !constraint[y] && !queued[y] {
                    queue.insert(key(&t, y), y);
                    queued[y] = true;
                }
            }
        }
        return t.result();
    }

    // lskelcurv (2D) and lskelcurv3d with 6-connectivity: batches of equal key / 10.
    // In 2D the new constraints are read on T bar, in 3D on T (as in Pink).
    let mut in_second = vec![false; size];
    let mut first = VecDeque::new();
    let mut second = VecDeque::new();
    while !queue.is_empty() {
        let level = (queue.min_key() as i32) / 10;
        while !queue.is_empty() && (queue.min_key() as i32) / 10 == level {
            first.push_back(queue.pop_min());
        }
        while let Some(x) = first.pop_front() {
            queued[x] = false;
            if constraint[x] || !t.is_simple(x) {
                continue;
            }
            t.padded.data[x] = false;
            for &o in &visited {
                let y = (x as isize + o) as usize;
                if !t.padded.data[y] {
                    continue;
                }
                if !in_second[y] {
                    second.push_back(y);
                    in_second[y] = true;
                }
                if !constraint[y] && !queued[y] {
                    queue.insert(key(&t, y), y);
                    queued[y] = true;
                }
            }
        }
        while let Some(x) = second.pop_front() {
            in_second[x] = false;
            if !constraint[x] {
                let (number, number_bar) = t.numbers(x);
                if (if three_d { number } else { number_bar }) > 1 {
                    constraint[x] = true;
                }
            }
        }
    }
    t.result()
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
            let skeleton = ultimate_skeleton(&image, &shape, adjacency, None, None);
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
            let before = topology(&image, &shape, adjacency);
            for skeleton in [
                ultimate_skeleton(&image, &shape, adjacency, None, None),
                curvilinear_skeleton(&image, &shape, adjacency, None, None),
            ] {
                assert_eq!(topology(&skeleton, &shape, adjacency), before);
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
        let skeleton = curvilinear_skeleton(&bar, &[3, 9], Adjacency::Large, None, None);
        let row: Vec<bool> = skeleton[9..18].to_vec();
        assert_eq!(
            row,
            [false, false, true, true, true, true, true, false, false]
        );
    }
}
