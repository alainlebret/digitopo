// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
// Portions Copyright ESIEE (2009): from Pink (Michel Couprie, Gilles Bertrand), through pink26.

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
//!
//! Also Pink's two classic parallel thinnings of lskelpar.c, `lskelzhangwang`
//! and `lskelguohall` (no topology proof), on the same framed copy. Each
//! step decides every point from the image of the previous step and removes
//! the chosen points at once, so the order of the scan does not matter.
//! Their tests read the 5 x 5 neighbourhood of a point: after the first step
//! only the object points near a removed point are tested again (the others
//! keep their answer, no), which gives Pink's result with less work.

use crate::Adjacency;
use crate::error::{Error, Result, check_image, check_same};
use crate::grid::{Grid, order};
use crate::numbers::pink_masks;
use rayon::prelude::*;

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

    /// The framed indices of the object points, in raster order.
    fn object_points(&self) -> Vec<usize> {
        (0..self.f.len()).filter(|&x| self.f[x] != 0).collect()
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

/// `out[i] = value(i)` for every point, in parallel. Used only for passes
/// that are independent of the scan order: `value` reads data that the
/// pass does not change.
fn par_fill(out: &mut [u8], value: impl Fn(usize) -> u8 + Sync) {
    const CHUNK: usize = 1 << 12;
    out.par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(c, chunk)| {
            for (k, v) in chunk.iter_mut().enumerate() {
                *v = value(c * CHUNK + k);
            }
        });
}

/// Ends a step: `keep(value, i)` decides whether an object point stays; the
/// kept points get `object`, the others 0. Returns whether a point went.
fn par_settle(f: &mut [u8], object: u8, keep: impl Fn(u8, usize) -> bool + Sync) -> bool {
    f.par_iter_mut()
        .enumerate()
        .map(|(i, v)| {
            if *v == 0 {
                return false;
            }
            let stays = keep(*v, i);
            *v = if stays { object } else { 0 };
            !stays
        })
        .reduce(|| false, |a, b| a || b)
}

/// Marks with `flag` the points where `marked` is nonzero.
fn par_mark(f: &mut [u8], marked: &[u8], flag: u8, replace: bool) {
    f.par_iter_mut().zip(marked.par_iter()).for_each(|(v, &m)| {
        if m != 0 {
            *v = if replace { flag } else { *v | flag };
        }
    });
}

/// lskelMK2: ultimate symmetric thinning.
pub fn mk2(
    image: &[bool],
    shape: &[usize],
    max_steps: Option<usize>,
    inhibit: Option<&[bool]>,
) -> Result<Vec<bool>> {
    check(image, shape, inhibit)?;
    let mut fr = Framed::new(image, shape);
    let inhibit = fr.framed_mask(inhibit);
    let n = fr.f.len();
    let mut r = vec![0u8; n];
    let mut t = vec![0u8; n];
    let mut m = vec![0u8; n];
    let around = fr.around;
    let (mut step, mut nonstab) = (0, true);
    while nonstab && step < steps(max_steps) {
        step += 1;
        // Every pass of a step is independent of the scan order (simple8 only
        // reads whether the neighbours are object points; the other passes
        // read arrays they do not write): they run in parallel.
        par_fill(&mut m, |i| (fr.f[i] == 1 && fr.simple8(i)) as u8);
        par_mark(&mut fr.f, &m, 2, true);
        par_fill(&mut r, |i| {
            (fr.f[i] == 2 && bertrand_match3(fr.vois(i))) as u8
        });
        par_fill(&mut t, |i| {
            (fr.f[i] == 1 || r[i] != 0 || inhibit[i] != 0) as u8
        });
        // R := dilation of T by the 8 neighbours (nbvois8 >= 1). T is empty
        // near the frame (the object is 2 pixels away), so the border is 0.
        let (rs, cs) = (fr.rs, fr.cs);
        par_fill(&mut r, |i| {
            let (column, row) = (i % rs, i / rs);
            (column >= 1
                && column + 1 < rs
                && row >= 1
                && row + 1 < cs
                && around.iter().any(|&o| t[(i as isize + o) as usize] != 0)) as u8
        });
        // T := T + [S \ R]; S := S \ (points not in T); normalise.
        nonstab = par_settle(&mut fr.f, 1, |_, i| t[i] != 0 || r[i] == 0);
    }
    Ok(fr.result())
}

/// lskelNK2b: ultimate asymmetric thinning.
pub fn nk2b(
    image: &[bool],
    shape: &[usize],
    max_steps: Option<usize>,
    inhibit: Option<&[bool]>,
) -> Result<Vec<bool>> {
    check(image, shape, inhibit)?;
    let mut fr = Framed::new(image, shape);
    let inhibit = fr.framed_mask(inhibit);
    let n = fr.f.len();
    let mut t = vec![0u8; n];
    let mut m = vec![0u8; n];
    let (mut step, mut nonstab) = (0, true);
    while nonstab && step < steps(max_steps) {
        step += 1;
        t.fill(0);
        par_fill(&mut m, |i| {
            (fr.f[i] == 1 && inhibit[i] == 0 && fr.simple8(i)) as u8
        });
        par_mark(&mut fr.f, &m, 2, true);
        // The matching scan stays sequential: a matched point is unmarked
        // (F[i] = 1) during the scan, and the next points see it.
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
        nonstab = par_settle(&mut fr.f, 1, |v, i| v != 2 || t[i] != 0);
    }
    Ok(fr.result())
}

/// lskelCK2: curvilinear symmetric thinning based on 1D isthmuses.
pub fn ck2(
    image: &[bool],
    shape: &[usize],
    max_steps: Option<usize>,
    inhibit: Option<&[bool]>,
) -> Result<Vec<bool>> {
    check(image, shape, inhibit)?;
    let mut fr = Framed::new(image, shape);
    let mut inhibit = fr.framed_mask(inhibit);
    let n = fr.f.len();
    let mut t = vec![0u8; n];
    let mut m = vec![0u8; n];
    let (mut step, mut nonstab) = (0, true);
    while nonstab && step < steps(max_steps) {
        step += 1;
        // Every pass is independent of the scan order: in parallel.
        par_fill(&mut m, |i| (fr.f[i] != 0 && fr.simple8(i)) as u8);
        par_mark(&mut fr.f, &m, S_SIMPLE, false);
        // Pink: a simple point matching mc_match1, else a point with t8 > 1.
        par_fill(&mut m, |i| {
            (fr.f[i] != 0 && ((is_simple_flag(fr.f[i]) && mc_match1(fr.vois(i))) || fr.t8(i) > 1))
                as u8
        });
        par_mark(&mut inhibit, &m, I_INHIBIT, true);
        fr.f.par_iter_mut()
            .zip(inhibit.par_iter())
            .for_each(|(v, &h)| {
                if h == I_INHIBIT {
                    *v &= !S_SIMPLE;
                }
            });
        par_fill(&mut t, |i| {
            if !is_simple_flag(fr.f[i]) {
                return 0;
            }
            let v = fr.vois(i);
            let w = if has_vois2(&fr, i) {
                Some(fr.vois2(i))
            } else {
                None
            };
            (mc_match1(v)
                || w.is_some_and(|w| mc_match2(v, w) || mc_match3(v, w) || mc_match4(v, w))
                || mc_match5(v)
                || mc_match6(v)) as u8
        });
        nonstab = par_settle(&mut fr.f, S_OBJECT, |v, i| !is_simple_flag(v) || t[i] != 0);
    }
    Ok(fr.result())
}

/// Pink's crossing_nb on an 8-bit mask: the transitions object -> background
/// in the cyclic order E, NE, N, NW, W, SW, S, SE.
#[inline]
fn crossing_number(mask: usize) -> u32 {
    let next = (mask >> 1) | ((mask & 1) << 7);
    (mask & !next & 0xff).count_ones()
}

/// The parallel steps shared by the classic thinnings: `remove(fr, x)` says
/// whether the object point x goes in this step (it reads the 5 x 5
/// neighbourhood of x at most).
fn classic_thinning(
    image: &[bool],
    shape: &[usize],
    max_steps: Option<usize>,
    remove: impl Fn(&Framed, usize) -> bool,
) -> Vec<bool> {
    let mut fr = Framed::new(image, shape);
    let rs = fr.rs as isize;
    let window: Vec<isize> = (-2..=2)
        .flat_map(|r| (-2..=2).map(move |c| r * rs + c))
        .collect();
    let mut candidates = fr.object_points();
    let mut queued = vec![false; fr.f.len()];
    let mut removed = Vec::new();
    let mut step = 0;
    while step < steps(max_steps) {
        step += 1;
        removed.clear();
        removed.extend(candidates.iter().copied().filter(|&x| remove(&fr, x)));
        if removed.is_empty() {
            break;
        }
        for &x in &removed {
            fr.f[x] = 0;
        }
        // The next candidates: the object points whose window lost a point.
        candidates.clear();
        for &x in &removed {
            for &o in &window {
                let y = (x as isize + o) as usize;
                if fr.f[y] != 0 && !queued[y] {
                    queued[y] = true;
                    candidates.push(y);
                }
            }
        }
        for &y in &candidates {
            queued[y] = false;
        }
    }
    fr.result()
}

/// lskelzhangwang: Zhang and Wang's parallel thinning (ICPR 1988).
pub fn zhang_wang(image: &[bool], shape: &[usize], max_steps: Option<usize>) -> Result<Vec<bool>> {
    check(image, shape, None)?;
    Ok(classic_thinning(image, shape, max_steps, |fr, x| {
        // zhangwang_match
        let mask = fr.mask(x);
        let n = mask.count_ones();
        if !(2..=6).contains(&n) || crossing_number(mask) != 1 {
            return false;
        }
        let v = fr.vois(x);
        let keep_north = fr.f[x - 2 * fr.rs] == 0 && v[2] != 0 && v[0] != 0 && v[4] != 0;
        let keep_east = fr.f[x + 2] == 0 && v[2] != 0 && v[0] != 0 && v[6] != 0;
        !(keep_north || keep_east)
    }))
}

/// Guo and Hall's tests of lskelguohall on the neighbours `v` of x, with
/// `q1` = F[x - 2] and `q2` = F[x + 2 rs].
fn guo_hall_l(v: &[bool; 8], q1: bool, q2: bool) -> bool {
    (!v[2] && v[6] && !q2 && (v[1] || v[0] || v[7]) && (v[3] || v[4] || v[5]))
        || (!v[0] && v[4] && !q1)
}

fn guo_hall_d1(v: &[bool; 8], q2: bool) -> bool {
    !v[2] && v[4] && v[5] && v[6] && v[7] && v[0] && !q2
}

fn guo_hall_d2(v: &[bool; 8], q1: bool) -> bool {
    !v[0] && v[2] && v[3] && v[4] && v[5] && v[6] && !q1
}

fn guo_hall_d3(v: &[bool; 8], q1: bool, q2: bool) -> bool {
    !v[0] && !v[1] && !v[2] && !v[3] && v[4] && v[5] && v[6] && !v[7] && !q1 && !q2
}

fn guo_hall_b1(v: &[bool; 8]) -> bool {
    !v[0] && !v[1] && !v[2] && v[4] && !v[5] && v[6]
}

fn guo_hall_b2(v: &[bool; 8]) -> bool {
    !v[2] && !v[3] && !v[4] && v[6] && !v[7] && v[0]
}

/// lskelguohall: Guo and Hall's parallel thinnings (CVGIP: IU 1992),
/// variants 1, 2 and 3 of Pink.
pub fn guo_hall(
    image: &[bool],
    shape: &[usize],
    variant: u8,
    max_steps: Option<usize>,
) -> Result<Vec<bool>> {
    check(image, shape, None)?;
    if !(1..=3).contains(&variant) {
        return Err(Error::Argument(format!(
            "Guo-Hall variant must be 1, 2 or 3, got {variant}"
        )));
    }
    Ok(classic_thinning(image, shape, max_steps, |fr, x| {
        let mask = fr.mask(x);
        let v: [bool; 8] = std::array::from_fn(|j| mask >> j & 1 != 0);
        let (q1, q2) = (fr.f[x - 2] != 0, fr.f[x + 2 * fr.rs] != 0);
        // bordext4: a face neighbour in the background.
        let border = !(v[0] && v[2] && v[4] && v[6]);
        let thinnable = border && mask.count_ones() > 2 && crossing_number(mask) == 1;
        match variant {
            1 => thinnable && !guo_hall_l(&v, q1, q2),
            2 => {
                thinnable
                    && !guo_hall_d1(&v, q2)
                    && !guo_hall_d2(&v, q1)
                    && !guo_hall_d3(&v, q1, q2)
            }
            _ => {
                (thinnable
                    && !guo_hall_d1(&v, q2)
                    && !guo_hall_d2(&v, q1)
                    && !guo_hall_d3(&v, q1, q2))
                    || guo_hall_b1(&v)
                    || guo_hall_b2(&v)
            }
        }
    }))
}

/// Arguments of the thinnings of this module: a 2D image and an inhibit
/// image of the same size.
fn check(image: &[bool], shape: &[usize], inhibit: Option<&[bool]>) -> Result<()> {
    check_image(image.len(), shape, 2..=2, "2D")?;
    check_same("inhibit", inhibit, image.len())
}
