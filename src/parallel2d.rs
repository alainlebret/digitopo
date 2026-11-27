// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Parallel 2D thinning based on critical kernels (8-connected objects).
//!
//! G. Bertrand, M. Couprie, "Two-dimensional parallel thinning algorithms
//! based on critical kernels", JMIV 31(1), 2008.
//!
//! Port of Pink's `lskelMK2` (ultimate, symmetric), `lskelNK2b` (ultimate,
//! asymmetric) and `lskelCK2` (curvilinear, symmetric) from lskelpar.c, as
//! pink26 calls them: on a copy framed by 2 pixels of background, with an
//! inhibit image restricted to the object. The values (1 object, 2 or 3
//! simple), the raster order of the scans and the masks are Pink's, so the
//! results are the same point by point. Ported from pink26's copy of Pink
//! (CeCILL v2.0).

use crate::Adjacency;
use crate::grid::{Grid, order};
use crate::numbers::pink_masks;

const S_OBJECT: u8 = 1;
const S_SIMPLE: u8 = 2;
const I_INHIBIT: u8 = 1;
const FRAME: usize = 2;

#[inline]
fn is_simple_flag(v: u8) -> bool {
    v & S_SIMPLE != 0
}

/// Framed image and the tools shared by the three thinnings.
struct Framed {
    grid: Grid,
    f: Vec<u8>,
    rs: usize,
    cs: usize,
    /// Offsets of the 8 neighbours in `extract_vois` order (Pink's `voisin`).
    around: [isize; 8],
    /// Pink's mask tables: simplicity of the 8-connected object, (T8, T4 bar).
    simple: &'static [bool; 256],
    numbers: &'static [(u8, u8); 256],
}

impl Framed {
    fn new(image: &[bool], shape: &[usize]) -> Self {
        let grid = Grid::new(shape, FRAME);
        let object: Vec<u8> = image.iter().map(|&p| p as u8 * S_OBJECT).collect();
        let f = grid.frame_copy(&object, 0);
        let (rs, cs) = (grid.shape[1], grid.shape[0]);
        let mut around = [0isize; 8];
        for (j, &d) in order::PLANE.iter().enumerate() {
            around[j] = grid.offset(d);
        }
        let masks = pink_masks();
        Framed {
            grid,
            f,
            rs,
            cs,
            around,
            simple: &masks.simple[Adjacency::Large as usize],
            numbers: &masks.numbers,
        }
    }

    /// The caller's inhibit image, restricted to the object (as pink26 does).
    fn framed_mask(&self, mask: Option<&[bool]>) -> Vec<u8> {
        match mask {
            Some(mask) => {
                let mask: Vec<u8> = mask.iter().map(|&m| m as u8).collect();
                let mut out = self.grid.frame_copy(&mask, 0);
                for (o, &v) in out.iter_mut().zip(&self.f) {
                    *o &= (v != 0) as u8;
                }
                out
            }
            None => vec![0u8; self.f.len()],
        }
    }

    fn result(&self) -> Vec<bool> {
        self.grid.gather(|x| self.f[x] != 0)
    }

    /// extract_vois: E, NE, N, NW, W, SW, S, SE.
    #[inline]
    fn vois(&self, x: usize) -> [u8; 8] {
        // Explicit indices: this is the hot path of every scan (the offsets
        // are those of `around`, Pink's `voisin` order).
        let (f, rs) = (&self.f, self.rs);
        [
            f[x + 1],
            f[x + 1 - rs],
            f[x - rs],
            f[x - rs - 1],
            f[x - 1],
            f[x - 1 + rs],
            f[x + rs],
            f[x + rs + 1],
        ]
    }

    /// extract_vois2: the 16 points at distance 2 (see lskelpar.c).
    #[inline]
    fn vois2(&self, x: usize) -> [u8; 16] {
        let f = &self.f;
        let (rs, rs2) = (self.rs, 2 * self.rs);
        [
            f[x + 2],
            f[x + 2 - rs],
            f[x + 2 - rs2],
            f[x + 1 - rs2],
            f[x - rs2],
            f[x - 1 - rs2],
            f[x - 2 - rs2],
            f[x - 2 - rs],
            f[x - 2],
            f[x - 2 + rs],
            f[x - 2 + rs2],
            f[x - 1 + rs2],
            f[x + rs2],
            f[x + 1 + rs2],
            f[x + 2 + rs2],
            f[x + 2 + rs],
        ]
    }

    /// Pink's 8-bit mask of the object around x (bit j: neighbour j of `vois`).
    #[inline]
    fn mask(&self, x: usize) -> usize {
        self.vois(x)
            .iter()
            .enumerate()
            .fold(0, |m, (j, &v)| m | ((v != 0) as usize) << j)
    }

    /// simple8 (points of the outer row or column of the framed image are
    /// never simple; the object never reaches them).
    #[inline]
    fn simple8(&self, x: usize) -> bool {
        let (column, row) = (x % self.rs, x / self.rs);
        if column == 0 || column == self.rs - 1 || row == 0 || row == self.cs - 1 {
            return false;
        }
        self.simple[self.mask(x)]
    }

    /// t8(mask(F, x)): number of 8-components of the object around x.
    #[inline]
    fn t8(&self, x: usize) -> u8 {
        self.numbers[self.mask(x)].0
    }
}

fn rotate90(v: &mut [u8; 8]) {
    let t = v[0];
    v[0] = v[6];
    v[6] = v[4];
    v[4] = v[2];
    v[2] = t;
    let t = v[7];
    v[7] = v[5];
    v[5] = v[3];
    v[3] = v[1];
    v[1] = t;
}

fn rotate90_2(v: &mut [u8; 16]) {
    for k in 0..4 {
        let t = v[k];
        v[k] = v[12 + k];
        v[12 + k] = v[8 + k];
        v[8 + k] = v[4 + k];
        v[4 + k] = t;
    }
}

fn bertrand_match1(v: &[u8; 8]) -> bool {
    is_simple_flag(v[0]) && !(v[1] == 0 && v[2] == 0) && !(v[6] == 0 && v[7] == 0)
}

fn bertrand_match2(v: &[u8; 8]) -> bool {
    is_simple_flag(v[2]) && !(v[0] == 0 && v[1] == 0) && !(v[3] == 0 && v[4] == 0)
}

fn bertrand_match3(mut v: [u8; 8]) -> bool {
    for _ in 0..4 {
        if is_simple_flag(v[0]) && !(v[1] == 0 && v[2] == 0) && !(v[6] == 0 && v[7] == 0) {
            return true;
        }
        rotate90(&mut v);
    }
    false
}

fn mc_match1(mut v: [u8; 8]) -> bool {
    for _ in 0..4 {
        if is_simple_flag(v[0]) {
            if v[1] == 0 && v[2] == 0 && v[6] == 0 && v[7] == 0 {
                return true;
            }
            if !(v[1] == 0 && v[2] == 0) && !(v[6] == 0 && v[7] == 0) {
                return true;
            }
        }
        rotate90(&mut v);
    }
    false
}

fn mc_match1b(mut v: [u8; 8]) -> bool {
    for _ in 0..4 {
        if is_simple_flag(v[0]) && v[1] == 0 && v[2] == 0 && v[6] == 0 && v[7] == 0 {
            return true;
        }
        rotate90(&mut v);
    }
    false
}

fn mc_match2(mut v: [u8; 8], mut w: [u8; 16]) -> bool {
    for _ in 0..4 {
        if is_simple_flag(v[0])
            && is_simple_flag(v[1])
            && is_simple_flag(v[2])
            && w[0] == 0
            && w[1] == 0
            && w[3] == 0
            && w[4] == 0
            && v[3] == 0
            && v[4] == 0
            && v[6] == 0
            && v[7] == 0
        {
            return true;
        }
        rotate90(&mut v);
        rotate90_2(&mut w);
    }
    false
}

fn mc_match3(mut v: [u8; 8], mut w: [u8; 16]) -> bool {
    for _ in 0..4 {
        if v[0] == 0
            && is_simple_flag(v[1])
            && is_simple_flag(v[2])
            && w[3] == 0
            && w[4] == 0
            && v[3] == 0
            && v[4] == 0
        {
            return true;
        }
        rotate90(&mut v);
        rotate90_2(&mut w);
    }
    false
}

fn mc_match4(mut v: [u8; 8], mut w: [u8; 16]) -> bool {
    for _ in 0..4 {
        if is_simple_flag(v[0])
            && is_simple_flag(v[1])
            && v[2] == 0
            && w[0] == 0
            && w[1] == 0
            && v[6] == 0
            && v[7] == 0
        {
            return true;
        }
        rotate90(&mut v);
        rotate90_2(&mut w);
    }
    false
}

fn mc_match5(mut v: [u8; 8]) -> bool {
    for _ in 0..4 {
        if is_simple_flag(v[0])
            && v[1] == 0
            && is_simple_flag(v[2])
            && v[3] == 0
            && v[4] == 0
            && v[6] == 0
            && v[7] == 0
        {
            return true;
        }
        rotate90(&mut v);
    }
    false
}

fn mc_match6(mut v: [u8; 8]) -> bool {
    for _ in 0..4 {
        if is_simple_flag(v[3]) && v[2] == 0 && v[4] == 0 {
            return true;
        }
        rotate90(&mut v);
    }
    false
}

/// The four masks of distance 2 (mc_match2 to mc_match4) need the 5 x 5
/// neighbourhood; extract_vois2 refuses the points near the frame.
fn has_vois2(fr: &Framed, x: usize) -> bool {
    let (column, row) = (x % fr.rs, x / fr.rs);
    column >= 2 && column < fr.rs - 2 && row >= 2 && row < fr.cs - 2
}

fn steps(max_steps: Option<usize>) -> usize {
    max_steps.unwrap_or(1_000_000_000)
}

/// lskelMK2: ultimate symmetric thinning.
pub fn mk2(
    image: &[bool],
    shape: &[usize],
    max_steps: Option<usize>,
    inhibit: Option<&[bool]>,
) -> Vec<bool> {
    let mut fr = Framed::new(image, shape);
    let inhibit = fr.framed_mask(inhibit);
    let n = fr.f.len();
    let mut r = vec![0u8; n];
    let mut t = vec![0u8; n];
    let around = fr.around;
    let (mut step, mut nonstab) = (0, true);
    while nonstab && step < steps(max_steps) {
        nonstab = false;
        step += 1;
        for i in 0..n {
            if fr.f[i] == 1 && fr.simple8(i) {
                fr.f[i] = 2;
            }
        }
        r.fill(0);
        for i in 0..n {
            if fr.f[i] == 2 && bertrand_match3(fr.vois(i)) {
                r[i] = 1;
            }
        }
        for i in 0..n {
            t[i] = (fr.f[i] == 1 || r[i] != 0 || inhibit[i] != 0) as u8;
        }
        // R := dilation of T by the 8 neighbours (nbvois8 >= 1). T is empty
        // near the frame (the object is 2 pixels away), so the border is 0.
        for i in 0..n {
            let (column, row) = (i % fr.rs, i / fr.rs);
            r[i] = (column >= 1
                && column + 1 < fr.rs
                && row >= 1
                && row + 1 < fr.cs
                && around.iter().any(|&o| t[(i as isize + o) as usize] != 0))
                as u8;
        }
        for i in 0..n {
            t[i] = (t[i] != 0 || (fr.f[i] != 0 && r[i] == 0)) as u8;
        }
        for i in 0..n {
            if fr.f[i] != 0 && t[i] == 0 {
                fr.f[i] = 0;
                nonstab = true;
            }
        }
        for v in fr.f.iter_mut() {
            if *v != 0 {
                *v = 1;
            }
        }
    }
    fr.result()
}

/// lskelNK2b: ultimate asymmetric thinning.
pub fn nk2b(
    image: &[bool],
    shape: &[usize],
    max_steps: Option<usize>,
    inhibit: Option<&[bool]>,
) -> Vec<bool> {
    let mut fr = Framed::new(image, shape);
    let inhibit = fr.framed_mask(inhibit);
    let n = fr.f.len();
    let mut t = vec![0u8; n];
    let (mut step, mut nonstab) = (0, true);
    while nonstab && step < steps(max_steps) {
        nonstab = false;
        step += 1;
        t.fill(0);
        for i in 0..n {
            if fr.f[i] == 1 && fr.simple8(i) && inhibit[i] == 0 {
                fr.f[i] = 2;
            }
        }
        for i in 0..n {
            if fr.f[i] == 2 {
                let v = fr.vois(i);
                let w = if has_vois2(&fr, i) {
                    Some(fr.vois2(i))
                } else {
                    None
                };
                let m = bertrand_match1(&v) || bertrand_match2(&v);
                let mc = mc_match1b(v)
                    || w.is_some_and(|w| mc_match2(v, w) || mc_match3(v, w) || mc_match4(v, w))
                    || mc_match5(v)
                    || mc_match6(v);
                if m {
                    t[i] = 1;
                }
                if mc {
                    fr.f[i] = 1;
                    t[i] = 1;
                }
            }
        }
        for i in 0..n {
            if fr.f[i] == 2 && t[i] == 0 {
                fr.f[i] = 0;
                nonstab = true;
            }
        }
        for v in fr.f.iter_mut() {
            if *v != 0 {
                *v = 1;
            }
        }
    }
    fr.result()
}

/// lskelCK2: curvilinear symmetric thinning based on 1D isthmuses.
pub fn ck2(
    image: &[bool],
    shape: &[usize],
    max_steps: Option<usize>,
    inhibit: Option<&[bool]>,
) -> Vec<bool> {
    let mut fr = Framed::new(image, shape);
    let mut inhibit = fr.framed_mask(inhibit);
    let n = fr.f.len();
    let mut t = vec![0u8; n];
    let (mut step, mut nonstab) = (0, true);
    while nonstab && step < steps(max_steps) {
        nonstab = false;
        step += 1;
        t.fill(0);
        for i in 0..n {
            if fr.f[i] != 0 && fr.simple8(i) {
                fr.f[i] |= S_SIMPLE;
            }
        }
        for i in 0..n {
            if fr.f[i] != 0 {
                if is_simple_flag(fr.f[i]) && mc_match1(fr.vois(i)) {
                    inhibit[i] = I_INHIBIT;
                } else if fr.t8(i) > 1 {
                    inhibit[i] = I_INHIBIT;
                }
            }
        }
        for i in 0..n {
            if inhibit[i] == I_INHIBIT {
                fr.f[i] &= !S_SIMPLE;
            }
        }
        for i in 0..n {
            if is_simple_flag(fr.f[i]) {
                let v = fr.vois(i);
                let w = if has_vois2(&fr, i) {
                    Some(fr.vois2(i))
                } else {
                    None
                };
                if mc_match1(v)
                    || w.is_some_and(|w| mc_match2(v, w) || mc_match3(v, w) || mc_match4(v, w))
                    || mc_match5(v)
                    || mc_match6(v)
                {
                    t[i] = 1;
                }
            }
        }
        for i in 0..n {
            if is_simple_flag(fr.f[i]) && t[i] == 0 {
                fr.f[i] = 0;
                nonstab = true;
            }
        }
        for v in fr.f.iter_mut() {
            if *v != 0 {
                *v = S_OBJECT;
            }
        }
    }
    fr.result()
}
