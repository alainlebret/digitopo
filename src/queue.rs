// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
// Portions Copyright ESIEE (2009): from Pink (Michel Couprie, Gilles Bertrand), through pink26.

//! The hierarchical queue of the grey-level operators (watershed, homotopic
//! thinning and kernels): 256 buckets, one per grey level, each a FIFO that
//! keeps its capacity, allocated once and reused.

use std::collections::VecDeque;

const LEVELS: usize = 256;

/// Pink's hierarchical FIFO queue: the point of lowest level first, first in
/// first out within a level. Two variants differ when a point is pushed
/// below the level being served:
/// * `Fah` (mcfah.c, F. Meyer's variant): it goes to a separate FIFO of late
///   points, served before every level;
/// * `Fahp` (mcfahpure.c, "pure"): its level becomes the one served.
///
/// The served order decides the results, so both are kept as they are.
/// The watershed uses `Fahp` (Pink's mcfahsalembier.c behaves the same way).
pub(crate) struct BucketQueue {
    levels: Vec<VecDeque<u32>>,
    /// Level being served (the lowest nonempty level of `levels`).
    current: usize,
    /// Number of points in `levels`.
    count: usize,
    /// Late points (`Fah`), or `None` (`Fahp`).
    late: Option<VecDeque<u32>>,
}

impl BucketQueue {
    pub fn new(late_points: bool) -> Self {
        BucketQueue {
            levels: vec![VecDeque::new(); LEVELS],
            current: 0,
            count: 0,
            late: late_points.then(VecDeque::new),
        }
    }

    pub fn push(&mut self, point: usize, level: u8) {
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

    pub fn pop(&mut self) -> Option<usize> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_disciplines() {
        // Fahp: a point pushed below the served level is served next.
        let mut pure = BucketQueue::new(false);
        for (p, l) in [(0, 5), (1, 5), (2, 7)] {
            pure.push(p, l);
        }
        assert_eq!(pure.pop(), Some(0));
        pure.push(3, 2);
        let rest: Vec<usize> = std::iter::from_fn(|| pure.pop()).collect();
        assert_eq!(rest, vec![3, 1, 2]);
        // Fah: it goes to the late points, served before every level.
        let mut meyer = BucketQueue::new(true);
        for (p, l) in [(0, 5), (1, 5)] {
            meyer.push(p, l);
        }
        assert_eq!(meyer.pop(), Some(0));
        meyer.push(3, 2);
        meyer.push(4, 9);
        let rest: Vec<usize> = std::iter::from_fn(|| meyer.pop()).collect();
        assert_eq!(rest, vec![3, 1, 4]);
    }
}
