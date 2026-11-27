// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Branches of a thin skeleton and their lengths (2D and 3D).
//!
//! The skeleton is cut into branches at its nodes:
//! * an end point has exactly one skeleton neighbour;
//! * a junction is a connected group of points with three neighbours or
//!   more (two branches that leave a junction through two sides of a pixel
//!   sharing a corner give several such points: they form one junction).
//!
//! A branch is the chain of points between two nodes, nodes included. Its
//! kind is TERMINAL (an end point and a junction), INTERNAL (two
//! junctions, possibly the same one: a loop on a junction), ISOLATED (two
//! end points, or a single point) or CYCLE (a closed curve with no end
//! point and no junction). Its length is the sum of the Euclidean distances
//! between the centres of its successive points, in the units of `spacing`.
//!
//! Data structures:
//! * the skeleton on the padded grid ([`Padded`]), so that every point has
//!   its full neighbourhood and no bound test is needed;
//! * the directions as parallel tables (index offset, physical length, and
//!   the other points of the box the step spans), so that a step taken
//!   during the tracing knows its length, and the links follow the
//!   m-adjacency (see [`linked`]);
//! * one byte per point of the padded grid: its degree (number of skeleton
//!   neighbours, at most 26) in the low bits and two state bits (skeleton,
//!   already in a branch);
//! * a junction identifier only for the points of degree >= 3, in a sorted
//!   list searched by bisection (junction points are few);
//! * the result in one block (compressed sparse rows): the points of all the
//!   branches one after the other, and the offset where each branch starts.

use crate::Adjacency;
use crate::grid::Padded;

/// Kind of a branch (the codes of `digitopo.measure.BranchKind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BranchKind {
    Terminal = 1,
    Internal = 2,
    Isolated = 3,
    Cycle = 4,
}

/// Branches of a skeleton. Branch `k` has the points
/// `points[offsets[k]..offsets[k + 1]]` (indices in the original image, in
/// order along the branch; a cycle lists each point once).
#[derive(Clone, Debug, Default)]
pub struct Branches {
    pub points: Vec<u32>,
    pub offsets: Vec<u32>,
    pub kinds: Vec<BranchKind>,
    pub lengths: Vec<f64>,
    /// 0 outside the skeleton, k on the points of branch k - 1, -1 on the junctions.
    pub labels: Vec<i32>,
}

impl Branches {
    pub fn len(&self) -> usize {
        self.kinds.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kinds.is_empty()
    }

    pub fn path(&self, k: usize) -> &[u32] {
        &self.points[self.offsets[k] as usize..self.offsets[k + 1] as usize]
    }
}

const SKELETON: u8 = 0x40;
const VISITED: u8 = 0x80;
const DEGREE: u8 = 0x3f;

struct Graph {
    padded: Padded,
    /// Index offset and length of each direction.
    offsets: Vec<isize>,
    lengths: Vec<f64>,
    /// For each direction, the offsets of the other points of the box it
    /// spans (empty for a face direction): see `linked`.
    between: Vec<Vec<isize>>,
    /// Degree and state of each point of the padded grid.
    state: Vec<u8>,
    /// Points of degree >= 3 (sorted) and their junction identifiers.
    junction_points: Vec<usize>,
    junction_ids: Vec<u32>,
}

impl Graph {
    fn new(skeleton: &[bool], shape: &[usize], adjacency: Adjacency, spacing: &[f64]) -> Self {
        let padded = Padded::new(skeleton, shape);
        let dim = shape.len();
        let count = 3usize.pow(dim as u32);
        let (mut offsets, mut lengths): (Vec<isize>, Vec<f64>) = (Vec::new(), Vec::new());
        let mut between: Vec<Vec<isize>> = Vec::new();
        for k in (0..count).filter(|&k| k != (count - 1) / 2) {
            let d: Vec<isize> = (0..dim)
                .map(|a| (k / 3usize.pow(a as u32) % 3) as isize - 1)
                .collect();
            if adjacency == Adjacency::Small && d.iter().filter(|&&v| v != 0).count() != 1 {
                continue;
            }
            offsets.push(d.iter().zip(&padded.strides).map(|(v, s)| v * s).sum());
            // Points p + e of the box, e taking d's value or 0 on each axis, e != 0, e != d.
            let axes: Vec<usize> = (0..dim).filter(|&a| d[a] != 0).collect();
            between.push(
                (1..(1usize << axes.len()) - 1)
                    .map(|mask| {
                        axes.iter()
                            .enumerate()
                            .filter(|&(j, _)| mask >> j & 1 == 1)
                            .map(|(_, &a)| d[a] * padded.strides[a])
                            .sum::<isize>()
                    })
                    .collect::<Vec<isize>>(),
            );
            lengths.push(
                d.iter()
                    .zip(spacing)
                    .map(|(&v, s)| (v as f64 * s).powi(2))
                    .sum::<f64>()
                    .sqrt(),
            );
        }
        let mut state = vec![0u8; padded.data.len()];
        let points: Vec<usize> = padded.interior().filter(|&x| padded.data[x]).collect();
        for &x in &points {
            let degree = (0..offsets.len())
                .filter(|&d| linked(&padded.data, x, offsets[d], &between[d]))
                .count();
            state[x] = SKELETON | degree as u8;
        }
        let junction_points = points
            .into_iter()
            .filter(|&x| state[x] & DEGREE >= 3)
            .collect();
        let mut graph = Graph {
            padded,
            offsets,
            lengths,
            between,
            state,
            junction_points,
            junction_ids: Vec::new(),
        };
        graph.label_junctions();
        graph
    }

    #[inline]
    fn degree(&self, x: usize) -> u8 {
        self.state[x] & DEGREE
    }

    #[inline]
    fn on_skeleton(&self, x: usize) -> bool {
        self.state[x] & SKELETON != 0
    }

    #[inline]
    fn is_node(&self, x: usize) -> bool {
        self.degree(x) != 2
    }

    /// Connected groups of the points of degree >= 3.
    fn label_junctions(&mut self) {
        const NONE: u32 = u32::MAX;
        self.junction_ids = vec![NONE; self.junction_points.len()];
        let mut next = 0;
        for i in 0..self.junction_points.len() {
            if self.junction_ids[i] != NONE {
                continue;
            }
            self.junction_ids[i] = next;
            let mut stack = vec![self.junction_points[i]];
            while let Some(x) = stack.pop() {
                let next_points: Vec<usize> = self.neighbours(x).map(|(y, _)| y).collect();
                for y in next_points {
                    if let Ok(j) = self.junction_points.binary_search(&y) {
                        if self.junction_ids[j] == NONE {
                            self.junction_ids[j] = next;
                            stack.push(y);
                        }
                    }
                }
            }
            next += 1;
        }
    }

    /// The skeleton neighbours of x linked to it, with the index of their direction.
    #[inline]
    fn neighbours(&self, x: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..self.offsets.len())
            .filter(move |&d| linked(&self.padded.data, x, self.offsets[d], &self.between[d]))
            .map(move |d| ((x as isize + self.offsets[d]) as usize, d))
    }

    /// Follows a chain of degree-2 points from `node` through `first` (reached
    /// in direction `d`) until a node, or until `stop` for a closed curve.
    fn trace(
        &mut self,
        node: usize,
        first: usize,
        d: usize,
        stop: Option<usize>,
    ) -> (Vec<usize>, f64) {
        let (mut path, mut length) = (vec![node, first], self.lengths[d]);
        self.state[first] |= VISITED;
        let (mut previous, mut current) = (node, first);
        while !self.is_node(current) {
            let (next, d) = self
                .neighbours(current)
                .find(|&(y, _)| y != previous)
                .expect("a point of degree 2 has two neighbours");
            length += self.lengths[d];
            if Some(next) == stop {
                break; // the closed curve is back at its start
            }
            path.push(next);
            if !self.is_node(next) {
                self.state[next] |= VISITED;
            }
            previous = current;
            current = next;
        }
        (path, length)
    }
}

/// m-adjacency (Gonzalez and Woods), in 2D and 3D: x is linked to its
/// skeleton neighbour x + offset when no other skeleton point lies in the box
/// that they span. A diagonal step is dropped when the skeleton already goes
/// round it through a face neighbour: the staircases of an 8- or
/// 26-connected skeleton become chains of points of degree 2, and the
/// connectivity does not change (the points of the box are linked to both).
#[inline]
fn linked(data: &[bool], x: usize, offset: isize, between: &[isize]) -> bool {
    data[(x as isize + offset) as usize]
        && between.iter().all(|&o| !data[(x as isize + o) as usize])
}

fn kind_of(a: u8, b: u8) -> BranchKind {
    match (a >= 3, b >= 3) {
        (true, true) => BranchKind::Internal,
        (false, false) => BranchKind::Isolated,
        _ => BranchKind::Terminal,
    }
}

/// Cuts `skeleton` into branches and measures them.
pub fn branches(
    skeleton: &[bool],
    shape: &[usize],
    adjacency: Adjacency,
    spacing: &[f64],
) -> Branches {
    assert!(
        shape.len() == 2 || shape.len() == 3,
        "branches are defined in 2D and 3D"
    );
    assert_eq!(spacing.len(), shape.len());
    assert!(skeleton.len() < u32::MAX as usize, "image too large");
    let mut g = Graph::new(skeleton, shape, adjacency, spacing);
    let mut found: Vec<(Vec<usize>, f64, BranchKind)> = Vec::new();
    let points: Vec<usize> = g.padded.interior().filter(|&x| g.on_skeleton(x)).collect();

    // End points (and single points) first, so that a TERMINAL branch starts
    // at its end point; then the junctions.
    let ends = points.iter().copied().filter(|&x| g.degree(x) <= 1);
    let junctions = points.iter().copied().filter(|&x| g.degree(x) >= 3);
    let nodes: Vec<usize> = ends.chain(junctions).collect();
    for n in nodes {
        if g.degree(n) == 0 {
            found.push((vec![n], 0.0, BranchKind::Isolated));
            continue;
        }
        let firsts: Vec<(usize, usize)> = g.neighbours(n).collect();
        for (q, d) in firsts {
            if g.is_node(q) {
                // Two nodes side by side. From an end point the link is
                // taken once (end-junction from the end, end-end from the
                // lower index); the points of one junction are not a branch.
                let take = g.degree(n) == 1 && (g.degree(q) >= 3 || n < q);
                if take {
                    found.push((vec![n, q], g.lengths[d], kind_of(g.degree(n), g.degree(q))));
                }
                continue;
            }
            if g.state[q] & VISITED != 0 {
                continue;
            }
            let (path, length) = g.trace(n, q, d, None);
            let last = *path.last().unwrap();
            found.push((path, length, kind_of(g.degree(n), g.degree(last))));
        }
    }
    // Closed curves: chains of degree-2 points that no node reached.
    for &start in &points {
        if g.degree(start) == 2 && g.state[start] & VISITED == 0 {
            g.state[start] |= VISITED;
            let (first, d) = g.neighbours(start).next().unwrap();
            let (path, length) = g.trace(start, first, d, Some(start));
            found.push((path, length, BranchKind::Cycle));
        }
    }

    // Original indices, labels, compressed rows.
    let dim = shape.len();
    let original = |x: usize| -> u32 {
        let mut rest = x;
        let mut coordinates = [0usize; 3];
        for axis in (0..dim).rev() {
            coordinates[axis] = rest % g.padded.shape[axis] - 1;
            rest /= g.padded.shape[axis];
        }
        (0..dim).fold(0usize, |index, axis| {
            index * shape[axis] + coordinates[axis]
        }) as u32
    };
    let mut result = Branches {
        labels: vec![0; skeleton.len()],
        offsets: vec![0],
        ..Default::default()
    };
    for &x in &g.junction_points {
        result.labels[original(x) as usize] = -1;
    }
    for (k, (path, length, kind)) in found.into_iter().enumerate() {
        for &x in &path {
            let p = original(x);
            result.points.push(p);
            result.labels[p as usize] = if g.degree(x) >= 3 { -1 } else { k as i32 + 1 };
        }
        result.offsets.push(result.points.len() as u32);
        result.kinds.push(kind);
        result.lengths.push(length);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(rows: usize, columns: usize, points: &[(usize, usize)]) -> Vec<bool> {
        let mut out = vec![false; rows * columns];
        for &(r, c) in points {
            out[r * columns + c] = true;
        }
        out
    }

    #[test]
    fn a_segment_is_one_isolated_branch() {
        let skeleton = image(3, 8, &[(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6)]);
        let b = branches(&skeleton, &[3, 8], Adjacency::Large, &[1.0, 1.0]);
        assert_eq!(b.len(), 1);
        assert_eq!(b.kinds[0], BranchKind::Isolated);
        assert!((b.lengths[0] - 5.0).abs() < 1e-12);
        assert_eq!(b.labels.iter().filter(|&&l| l == 1).count(), 6);
    }

    #[test]
    fn a_diagonal_uses_the_spacing() {
        let skeleton = image(5, 5, &[(0, 0), (1, 1), (2, 2), (3, 3)]);
        let b = branches(&skeleton, &[5, 5], Adjacency::Large, &[2.0, 1.0]);
        assert!((b.lengths[0] - 3.0 * 5f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn a_y_has_three_terminal_branches() {
        let mut points = vec![(5, 5)];
        for k in 1..=3 {
            points.extend([(5 + k, 5), (5 - k, 5 - k), (5 - k, 5 + k)]);
        }
        let b = branches(
            &image(11, 11, &points),
            &[11, 11],
            Adjacency::Large,
            &[1.0, 1.0],
        );
        assert_eq!(b.len(), 3);
        assert!(b.kinds.iter().all(|&k| k == BranchKind::Terminal));
        assert_eq!(b.labels[5 * 11 + 5], -1);
        let mut lengths = b.lengths.clone();
        lengths.sort_by(f64::total_cmp);
        assert!((lengths[0] - 3.0).abs() < 1e-12);
        assert!((lengths[2] - 3.0 * 2f64.sqrt()).abs() < 1e-12);
        assert!((0..3).all(|k| *b.path(k).last().unwrap() == 5 * 11 + 5));
    }

    #[test]
    fn a_ring_is_one_cycle_and_a_point_is_isolated() {
        let mut points = Vec::new();
        for k in 0..5 {
            points.extend([(1, 1 + k), (5, 1 + k), (1 + k, 1), (1 + k, 5)]);
        }
        points.sort();
        points.dedup();
        points.push((7, 7));
        let b = branches(
            &image(9, 9, &points),
            &[9, 9],
            Adjacency::Small,
            &[1.0, 1.0],
        );
        assert_eq!(b.len(), 2);
        let cycle = (0..2).find(|&k| b.kinds[k] == BranchKind::Cycle).unwrap();
        assert_eq!(b.path(cycle).len(), 16);
        assert!((b.lengths[cycle] - 16.0).abs() < 1e-12);
        assert!((0..2).any(|k| b.kinds[k] == BranchKind::Isolated && b.path(k).len() == 1));
    }

    #[test]
    fn an_h_has_one_internal_branch() {
        let mut points = Vec::new();
        for r in 1..8 {
            points.extend([(r, 1), (r, 7)]);
        }
        for c in 2..7 {
            points.push((4, c));
        }
        let b = branches(
            &image(9, 9, &points),
            &[9, 9],
            Adjacency::Small,
            &[1.0, 1.0],
        );
        assert_eq!(
            b.kinds
                .iter()
                .filter(|&&k| k == BranchKind::Terminal)
                .count(),
            4
        );
        let internal: Vec<usize> = (0..b.len())
            .filter(|&k| b.kinds[k] == BranchKind::Internal)
            .collect();
        assert_eq!(internal.len(), 1);
        assert!((b.lengths[internal[0]] - 6.0).abs() < 1e-12);
    }

    #[test]
    fn adjacent_end_points_and_end_next_to_junction() {
        // Two points: one ISOLATED branch of one step, taken once.
        let b = branches(
            &image(3, 4, &[(1, 1), (1, 2)]),
            &[3, 4],
            Adjacency::Large,
            &[1.0, 1.0],
        );
        assert_eq!((b.len(), b.kinds[0]), (1, BranchKind::Isolated));
        // A plus sign: four TERMINAL branches of one step each.
        let plus = image(5, 5, &[(2, 2), (1, 2), (3, 2), (2, 1), (2, 3)]);
        let b = branches(&plus, &[5, 5], Adjacency::Small, &[1.0, 1.0]);
        assert_eq!(b.len(), 4);
        assert!(b.kinds.iter().all(|&k| k == BranchKind::Terminal));
    }

    #[test]
    fn a_staircase_is_one_branch_with_m_adjacency() {
        // 4-connected staircase seen with 8-adjacency: every corner has 3
        // 8-neighbours, but only 2 m-neighbours.
        let points = [(1, 1), (1, 2), (2, 2), (2, 3), (3, 3), (3, 4), (4, 4)];
        let b = branches(
            &image(6, 6, &points),
            &[6, 6],
            Adjacency::Large,
            &[1.0, 1.0],
        );
        assert_eq!((b.len(), b.kinds[0]), (1, BranchKind::Isolated));
        assert_eq!(b.path(0).len(), 7);
        assert!((b.lengths[0] - 6.0).abs() < 1e-12);
    }
}
