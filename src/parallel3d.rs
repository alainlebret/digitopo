// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Parallel 3D thinning based on critical kernels (26-connected objects).
//!
//! G. Bertrand, M. Couprie, "Powerful parallel and symmetric 3D thinning
//! schemes based on critical kernels", JMIV 48(1), 2014.
//!
//! Port of Pink's `lskelMK3` (ultimate, symmetric), `lskelAMK3` (ultimate,
//! asymmetric), `lskelCK3a` (curvilinear, symmetric), `lskelACK3a`
//! (curvilinear, asymmetric) and `lskelSK3` (surface, symmetric) from
//! lskelpar3d.c, in pink26's corrected version (the marks of a pass are
//! published to the next passes only, and the 0-cliques are detected in the
//! 8 blocks of each voxel), as pink26 calls them: on a copy framed by 2
//! voxels of background, with an inhibit image restricted to the object.
//! The flag values, the order of the 27 neighbours, the isometries and the
//! raster order of the scans are Pink's, so the results are the same point
//! by point. Ported from pink26's copy of Pink (CeCILL v2.0).

use crate::Adjacency;
use crate::cube::neighbour_bit;
use crate::numbers::Neighbourhood;

const S_OBJECT: u8 = 1;
const S_SIMPLE: u8 = 2;
const S_DCRUCIAL: u8 = 4;
const S_PRIOR: u8 = 8;
const S_CURVE: u8 = 32;
const S_SURF: u8 = 64;
const S_SELECTED: u8 = 128;
const I_INHIBIT: u8 = 1;
const FRAME: usize = 2;

/// extract_vois order of the 27 points, as (dplane, drow, dcolumn):
///
/// ```text
///   plane -1        plane 0         plane +1
///  12 11 10         3  2  1        21 20 19
///  13  8  9         4 26  0        22 17 18
///  14 15 16         5  6  7        23 24 25
/// ```
const VOIS: [(i32, i32, i32); 27] = [
    (0, 0, 1),
    (0, -1, 1),
    (0, -1, 0),
    (0, -1, -1),
    (0, 0, -1),
    (0, 1, -1),
    (0, 1, 0),
    (0, 1, 1),
    (-1, 0, 0),
    (-1, 0, 1),
    (-1, -1, 1),
    (-1, -1, 0),
    (-1, -1, -1),
    (-1, 0, -1),
    (-1, 1, -1),
    (-1, 1, 0),
    (-1, 1, 1),
    (1, 0, 0),
    (1, 0, 1),
    (1, -1, 1),
    (1, -1, 0),
    (1, -1, -1),
    (1, 0, -1),
    (1, 1, -1),
    (1, 1, 0),
    (1, 1, 1),
    (0, 0, 0),
];

/// isometrieXZ_vois: exchange of the axes X and Z (an involution).
const ISO_XZ: [usize; 26] = [
    17, 20, 2, 11, 8, 15, 6, 24, 4, 22, 21, 3, 12, 13, 14, 5, 23, 0, 18, 19, 1, 10, 9, 16, 7, 25,
];

/// isometrieYZ_vois: exchange of the axes Y and Z (an involution).
const ISO_YZ: [usize; 26] = [
    0, 18, 17, 22, 4, 13, 8, 9, 6, 7, 25, 24, 23, 5, 14, 15, 16, 2, 1, 19, 20, 21, 3, 12, 11, 10,
];

type Vois = [u8; 27];

#[inline]
fn is_object(v: u8) -> bool {
    v & S_OBJECT != 0
}
#[inline]
fn is_simple(v: u8) -> bool {
    v & S_SIMPLE != 0
}
#[inline]
fn is_dcrucial(v: u8) -> bool {
    v & S_DCRUCIAL != 0
}
#[inline]
fn is_selected(v: u8) -> bool {
    v & S_SELECTED != 0
}

/// (t8, t4b) of Pink's 8-bit masks (bit 0 E, 1 NE, 2 N, 3 NW, 4 W, 5 SW,
/// 6 S, 7 SE): number of 8-components of the object and of 4-components of
/// the background, as Pink's TopoTab (checked by a test).
struct Tables {
    topo2d: [(u8, u8); 256],
    /// The 8 blocks of pink26_match0_all_blocks, in Pink's order.
    blocks: [Block; 8],
}

impl Tables {
    fn new() -> Self {
        let neighbourhood = Neighbourhood::new(2);
        // Pink's mask order as (drow, dcolumn).
        let offsets: [(i32, i32); 8] = [
            (0, 1),
            (-1, 1),
            (-1, 0),
            (-1, -1),
            (0, -1),
            (1, -1),
            (1, 0),
            (1, 1),
        ];
        let mut topo2d = [(0u8, 0u8); 256];
        for (t, entry) in topo2d.iter_mut().enumerate() {
            let mut config = 0u32;
            for (j, &(dr, dc)) in offsets.iter().enumerate() {
                if t >> j & 1 != 0 {
                    // Cube code: digit of axis 0 (rows) + 3 * digit of axis 1 (columns).
                    config |= 1 << neighbour_bit((dr + 1) as usize + 3 * (dc + 1) as usize, 4);
                }
            }
            *entry = neighbourhood.numbers32(config, Adjacency::Large);
        }
        Tables {
            topo2d,
            blocks: blocks(),
        }
    }

    /// The 2D mask of match_vois2: w[i] = v[i] || v[i + 9], i = 0..7.
    #[inline]
    fn mask(&self, v: &Vois) -> (u8, u8) {
        let mut t = 0usize;
        for i in 0..8 {
            if v[i] != 0 || v[i + 9] != 0 {
                t |= 1 << i;
            }
        }
        self.topo2d[t]
    }
}

fn isometry(v: &mut Vois, perm: &[usize; 26]) {
    let mut w = [0u8; 26];
    for i in 0..26 {
        w[i] = v[perm[i]];
    }
    v[..26].copy_from_slice(&w);
}

// ---------------------------------------------------------------------
// Symmetric masks
// ---------------------------------------------------------------------

/// match_vois2: 8 and 26 simple, and the projected 2D configuration not simple.
fn match_vois2(v: &mut Vois, tb: &Tables) -> bool {
    if !is_simple(v[8]) || !is_simple(v[26]) {
        return false;
    }
    let (t8, t4b) = tb.mask(v);
    if t4b == 1 && t8 == 1 {
        return false;
    }
    v[8] |= S_DCRUCIAL;
    v[26] |= S_DCRUCIAL;
    true
}

/// match_vois2s: match_vois2 that also marks the surface and curve isthmuses.
fn match_vois2s(v: &mut Vois, tb: &Tables) -> bool {
    if !is_simple(v[8]) || !is_simple(v[26]) {
        return false;
    }
    let (t8, t4b) = tb.mask(v);
    if t4b == 1 && t8 == 1 {
        return false;
    }
    v[8] |= S_DCRUCIAL;
    v[26] |= S_DCRUCIAL;
    if t4b == 0 {
        v[8] |= S_SURF;
        v[26] |= S_SURF;
    } else if t8 == 2 {
        // NEW_ISTHMUS
        v[8] |= S_CURVE;
        v[26] |= S_CURVE;
    }
    true
}

/// The two configurations of the 1-cliques: (P1, P2, P3, P4, A, B).
const CLIQUES1: [([usize; 4], [usize; 4], [usize; 4]); 2] = [
    ([2, 3, 4, 26], [12, 11, 13, 8], [21, 20, 22, 17]),
    ([2, 1, 0, 26], [10, 11, 9, 8], [19, 20, 18, 17]),
];

/// match_vois1_blocked (pink26: a mark of `blocking` blocks the clique).
fn match_vois1_blocked(v: &mut Vois, blocking: u8) -> bool {
    let mut ret = false;
    for &(p, a, b) in &CLIQUES1 {
        // p = [P1/P2 shared, other, other, 26]: (v[2] && v[4]) || (v[3] && v[26])
        // or (v[2] && v[0]) || (v[1] && v[26]).
        if !((v[p[0]] != 0 && v[p[2]] != 0) || (v[p[1]] != 0 && v[p[3]] != 0)) {
            continue;
        }
        if p.iter()
            .any(|&k| is_object(v[k]) && (!is_simple(v[k]) || v[k] & blocking != 0))
        {
            continue;
        }
        let any_a = a.iter().any(|&k| v[k] != 0);
        let any_b = b.iter().any(|&k| v[k] != 0);
        if (any_a || any_b) && (!any_a || !any_b) {
            continue;
        }
        for &k in &p {
            if v[k] != 0 {
                v[k] |= S_DCRUCIAL;
            }
        }
        ret = true;
    }
    ret
}

/// match_vois1s: the curve condition (at least one A and one B), marks CURVE.
fn match_vois1s(v: &mut Vois) -> bool {
    let mut ret = false;
    for &(p, a, b) in &CLIQUES1 {
        if !((v[p[0]] != 0 && v[p[2]] != 0) || (v[p[1]] != 0 && v[p[3]] != 0)) {
            continue;
        }
        if p.iter()
            .any(|&k| is_object(v[k]) && (!is_simple(v[k]) || is_dcrucial(v[k])))
        {
            continue;
        }
        let any_a = a.iter().any(|&k| v[k] != 0);
        let any_b = b.iter().any(|&k| v[k] != 0);
        if !any_a || !any_b {
            continue;
        }
        for &k in &p {
            if v[k] != 0 {
                v[k] |= S_CURVE;
            }
        }
        ret = true;
    }
    ret
}

/// Pink's match2, match2s, match1... : the mask, then its two isometries.
fn with_isometries(v: &mut Vois, mut m: impl FnMut(&mut Vois) -> bool) -> bool {
    let mut ret = false;
    if m(v) {
        ret = true;
    }
    isometry(v, &ISO_XZ);
    if m(v) {
        ret = true;
    }
    isometry(v, &ISO_XZ);
    isometry(v, &ISO_YZ);
    if m(v) {
        ret = true;
    }
    isometry(v, &ISO_YZ);
    ret
}

fn match2(v: &mut Vois, tb: &Tables) -> bool {
    with_isometries(v, |v| match_vois2(v, tb))
}

fn match2s(v: &mut Vois, tb: &Tables) -> bool {
    with_isometries(v, |v| match_vois2s(v, tb))
}

fn match1s(v: &mut Vois, _: &Tables) -> bool {
    with_isometries(v, match_vois1s)
}

/// pink26_match1_prior: only the marks of the previous passes block a 1-clique.
fn match1_prior(v: &mut Vois, _: &Tables) -> bool {
    with_isometries(v, |v| match_vois1_blocked(v, S_PRIOR))
}

/// pink26_vois_index: index in extract_vois order of the offset (dx, dy, dz).
fn vois_index(dx: i32, dy: i32, dz: i32) -> usize {
    const SAME_PLANE: [[usize; 3]; 3] = [[3, 2, 1], [4, 26, 0], [5, 6, 7]];
    const OTHER_PLANE: [[usize; 3]; 3] = [[12, 11, 10], [13, 8, 9], [14, 15, 16]];
    let (y, x) = ((dy + 1) as usize, (dx + 1) as usize);
    if dz == 0 {
        SAME_PLANE[y][x]
    } else {
        OTHER_PLANE[y][x] + if dz > 0 { 9 } else { 0 }
    }
}

/// The 8 indices of the 2 x 2 x 2 block towards (sx, sy, sz), in
/// pink26_block_is_crucial0 order, with their side bits.
type Block = [(usize, u8); 8];

fn blocks() -> [Block; 8] {
    let mut out = [[(0usize, 0u8); 8]; 8];
    let mut b = 0;
    for sz in [-1, 1] {
        for sy in [-1, 1] {
            for sx in [-1, 1] {
                let mut n = 0;
                for c in 0..2 {
                    for bb in 0..2 {
                        for a in 0..2 {
                            let k = vois_index(a * sx, bb * sy, c * sz);
                            out[b][n] = (k, (1u8 << a) | (4u8 << bb) | (16u8 << c));
                            n += 1;
                        }
                    }
                }
                b += 1;
            }
        }
    }
    out
}

/// pink26_block_is_crucial0: the voxels of the block form an essential
/// 0-clique (on both sides of the centre of the block along each axis), all
/// simple and none blocked.
#[inline]
fn block_is_crucial0(v: &Vois, block: &Block, blocking: u8) -> bool {
    let mut sides = 0u8;
    for &(k, bits) in block {
        if v[k] == 0 {
            continue;
        }
        if !is_simple(v[k]) || v[k] & blocking != 0 {
            return false;
        }
        sides |= bits;
    }
    sides == 63
}

/// pink26_match0_all_blocks: symmetric 0-crucial detection.
fn match0_all_blocks(v: &mut Vois, tb: &Tables) -> bool {
    let mut ret = false;
    for block in &tb.blocks {
        if block_is_crucial0(v, block, S_PRIOR) {
            for &(k, _) in block {
                if v[k] != 0 {
                    v[k] |= S_DCRUCIAL;
                }
            }
            ret = true;
        }
    }
    ret
}

// ---------------------------------------------------------------------
// Asymmetric masks
// ---------------------------------------------------------------------

/// asym_match_vois2: marks 8 SELECTED.
fn asym_match_vois2(v: &mut Vois, tb: &Tables) -> bool {
    if !is_simple(v[8]) || !is_simple(v[26]) || is_selected(v[8]) || is_selected(v[26]) {
        return false;
    }
    let (t8, t4b) = tb.mask(v);
    if t4b == 1 && t8 == 1 {
        return false;
    }
    v[8] |= S_SELECTED;
    true
}

/// asym_match_vois1: marks the first nonzero of P1..P4 SELECTED.
fn asym_match_vois1(v: &mut Vois) -> bool {
    let mut ret = false;
    for &(p, a, b) in &CLIQUES1 {
        if !((v[p[0]] != 0 && v[p[2]] != 0) || (v[p[1]] != 0 && v[p[3]] != 0)) {
            continue;
        }
        if p.iter()
            .any(|&k| is_object(v[k]) && (!is_simple(v[k]) || is_selected(v[k])))
        {
            continue;
        }
        let any_a = a.iter().any(|&k| v[k] != 0);
        let any_b = b.iter().any(|&k| v[k] != 0);
        if (any_a || any_b) && (!any_a || !any_b) {
            continue;
        }
        // p is (2, 3, 4, 26) or (2, 1, 0, 26), Pink's order of the else-if chain.
        if let Some(&k) = p.iter().find(|&&k| v[k] != 0) {
            v[k] |= S_SELECTED;
        }
        ret = true;
    }
    ret
}

fn asym_match2(v: &mut Vois, tb: &Tables) -> bool {
    with_isometries(v, |v| asym_match_vois2(v, tb))
}

fn asym_match1(v: &mut Vois, _: &Tables) -> bool {
    with_isometries(v, asym_match_vois1)
}

/// pink26_asym_match0_all_blocks: selects the centre if one of its 8 blocks
/// holds a crucial 0-clique with no voxel selected.
fn asym_match0_all_blocks(v: &mut Vois, tb: &Tables) -> bool {
    for block in &tb.blocks {
        if block_is_crucial0(v, block, S_SELECTED) {
            v[26] |= S_SELECTED;
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------
// Framed image
// ---------------------------------------------------------------------

struct Framed {
    f: Vec<u8>,
    rs: usize,
    ps: usize,
    n: usize,
    /// Offsets of the 27 points of extract_vois.
    vois: [isize; 27],
    /// Bit of the 3D configuration (see `cube`) of each of the 26 neighbours.
    bits: [u32; 26],
    neighbourhood: Neighbourhood,
    tables: Tables,
}

impl Framed {
    fn new(image: &[bool], shape: &[usize]) -> Self {
        let (depth, rows, columns) = (shape[0], shape[1], shape[2]);
        assert_eq!(image.len(), depth * rows * columns);
        let rs = columns + 2 * FRAME;
        let ps = rs * (rows + 2 * FRAME);
        let n = ps * (depth + 2 * FRAME);
        let mut f = vec![0u8; n];
        for z in 0..depth {
            for r in 0..rows {
                for c in 0..columns {
                    if image[(z * rows + r) * columns + c] {
                        f[(z + FRAME) * ps + (r + FRAME) * rs + c + FRAME] = S_OBJECT;
                    }
                }
            }
        }
        let (rsi, psi) = (rs as isize, ps as isize);
        let mut vois = [0isize; 27];
        let mut bits = [0u32; 26];
        for (j, &(dz, dr, dc)) in VOIS.iter().enumerate() {
            vois[j] = dz as isize * psi + dr as isize * rsi + dc as isize;
            if j < 26 {
                // Cube code: digit of axis 0 (planes) + 3 * axis 1 (rows) + 9 * axis 2 (columns).
                let k = (dz + 1) as usize + 3 * (dr + 1) as usize + 9 * (dc + 1) as usize;
                bits[j] = neighbour_bit(k, 13) as u32;
            }
        }
        Framed {
            f,
            rs,
            ps,
            n,
            vois,
            bits,
            neighbourhood: Neighbourhood::new(3),
            tables: Tables::new(),
        }
    }

    fn framed_mask(&self, mask: Option<&[bool]>, shape: &[usize]) -> Vec<u8> {
        let mut out = vec![0u8; self.n];
        if let Some(mask) = mask {
            let (depth, rows, columns) = (shape[0], shape[1], shape[2]);
            for z in 0..depth {
                for r in 0..rows {
                    for c in 0..columns {
                        let x = (z + FRAME) * self.ps + (r + FRAME) * self.rs + c + FRAME;
                        // pink26: the inhibit image is restricted to the object.
                        if mask[(z * rows + r) * columns + c] && self.f[x] != 0 {
                            out[x] = 1;
                        }
                    }
                }
            }
        }
        out
    }

    fn result(&self, shape: &[usize]) -> Vec<bool> {
        let (depth, rows, columns) = (shape[0], shape[1], shape[2]);
        let mut out = vec![false; depth * rows * columns];
        for z in 0..depth {
            for r in 0..rows {
                for c in 0..columns {
                    out[(z * rows + r) * columns + c] =
                        self.f[(z + FRAME) * self.ps + (r + FRAME) * self.rs + c + FRAME] != 0;
                }
            }
        }
        out
    }

    /// Points of the border of the framed image (no 3 x 3 x 3 neighbourhood).
    #[inline]
    fn is_border(&self, p: usize) -> bool {
        let (rs, ps, n) = (self.rs, self.ps, self.n);
        p % rs == rs - 1 || p % ps < rs || p % rs == 0 || p % ps >= ps - rs || p < ps || p >= n - ps
    }

    /// 3D configuration of the 26 neighbours of p (nonzero = object).
    #[inline]
    fn config(&self, p: usize) -> u32 {
        let mut c = 0u32;
        for j in 0..26 {
            let q = (p as isize + self.vois[j]) as usize;
            c |= ((self.f[q] != 0) as u32) << self.bits[j];
        }
        c
    }

    /// mctopo3d_simple26.
    #[inline]
    fn simple26(&self, p: usize) -> bool {
        !self.is_border(p) && self.neighbourhood.is_simple_large(self.config(p))
    }

    /// mctopo3d_top26: (T26, T6 bar).
    #[inline]
    fn top26(&self, p: usize) -> (u8, u8) {
        debug_assert!(!self.is_border(p));
        self.neighbourhood
            .numbers32(self.config(p), Adjacency::Large)
    }

    /// Marks the simple object points not in I.
    fn mark_simple(&mut self, inhibit: &[u8]) {
        for i in 0..self.n {
            if is_object(self.f[i]) && inhibit[i] & I_INHIBIT == 0 && self.simple26(i) {
                self.f[i] |= S_SIMPLE;
            }
        }
    }

    /// For each simple point in raster order: extract_vois, the match, and
    /// insert_vois when it succeeds (the marks influence the next points).
    fn scan(&mut self, m: fn(&mut Vois, &Tables) -> bool) {
        let vois = self.vois;
        for i in 0..self.n {
            if is_simple(self.f[i]) {
                debug_assert!(!self.is_border(i));
                let mut v = [0u8; 27];
                for j in 0..27 {
                    v[j] = self.f[(i as isize + vois[j]) as usize];
                }
                if m(&mut v, &self.tables) {
                    for j in 0..27 {
                        self.f[(i as isize + vois[j]) as usize] = v[j];
                    }
                }
            }
        }
    }

    /// pink26_publish_marks.
    fn publish_marks(&mut self) {
        for v in self.f.iter_mut() {
            if is_dcrucial(*v) {
                *v |= S_PRIOR;
            }
        }
    }

    /// T := [S \ P] U marked points; S := T, values back to S_OBJECT.
    fn remove(&mut self, kept: u8) -> bool {
        let mut nonstab = false;
        for v in self.f.iter_mut() {
            if *v != 0 {
                if !is_simple(*v) || *v & kept != 0 {
                    *v = S_OBJECT;
                } else {
                    *v = 0;
                    nonstab = true;
                }
            }
        }
        nonstab
    }
}

fn steps(max_steps: Option<usize>) -> usize {
    max_steps.unwrap_or(1_000_000_000)
}

/// lskelMK3: ultimate symmetric thinning.
pub fn mk3(
    image: &[bool],
    shape: &[usize],
    max_steps: Option<usize>,
    inhibit: Option<&[bool]>,
) -> Vec<bool> {
    let mut fr = Framed::new(image, shape);
    let inhibit = fr.framed_mask(inhibit, shape);
    let (mut step, mut nonstab) = (0, true);
    while nonstab && step < steps(max_steps) {
        step += 1;
        fr.mark_simple(&inhibit);
        fr.scan(match2);
        fr.publish_marks();
        fr.scan(match1_prior);
        fr.publish_marks();
        fr.scan(match0_all_blocks);
        nonstab = fr.remove(S_DCRUCIAL);
    }
    fr.result(shape)
}

/// lskelAMK3: ultimate asymmetric thinning.
pub fn amk3(
    image: &[bool],
    shape: &[usize],
    max_steps: Option<usize>,
    inhibit: Option<&[bool]>,
) -> Vec<bool> {
    let mut fr = Framed::new(image, shape);
    let inhibit = fr.framed_mask(inhibit, shape);
    let (mut step, mut nonstab) = (0, true);
    while nonstab && step < steps(max_steps) {
        step += 1;
        fr.mark_simple(&inhibit);
        fr.scan(asym_match2);
        fr.scan(asym_match1);
        fr.scan(asym_match0_all_blocks);
        nonstab = fr.remove(S_SELECTED);
    }
    fr.result(shape)
}

/// lskelCK3a: curvilinear symmetric thinning based on 1D isthmuses.
pub fn ck3a(
    image: &[bool],
    shape: &[usize],
    max_steps: Option<usize>,
    inhibit: Option<&[bool]>,
) -> Vec<bool> {
    let mut fr = Framed::new(image, shape);
    let mut inhibit = fr.framed_mask(inhibit, shape);
    let (mut step, mut nonstab) = (0, true);
    while nonstab && step < steps(max_steps) {
        step += 1;
        fr.mark_simple(&inhibit);
        // Curve points (2) and (1).
        fr.scan(match2s);
        fr.scan(match1s);
        // Curve points (3), NEW_ISTHMUS: T = 2 and T bar = 1.
        for i in 0..fr.n {
            if is_object(fr.f[i]) && !is_simple(fr.f[i]) && fr.top26(i) == (2, 1) {
                fr.f[i] |= S_CURVE;
            }
        }
        for i in 0..fr.n {
            fr.f[i] &= !S_DCRUCIAL;
            if fr.f[i] & S_CURVE != 0 {
                fr.f[i] &= !S_SIMPLE;
                inhibit[i] = I_INHIBIT;
            }
        }
        fr.scan(match2);
        fr.publish_marks();
        fr.scan(match1_prior);
        fr.publish_marks();
        fr.scan(match0_all_blocks);
        nonstab = fr.remove(S_DCRUCIAL);
    }
    fr.result(shape)
}

/// lskelACK3a (n_earlysteps = 0): curvilinear asymmetric thinning.
pub fn ack3a(
    image: &[bool],
    shape: &[usize],
    max_steps: Option<usize>,
    inhibit: Option<&[bool]>,
) -> Vec<bool> {
    let mut fr = Framed::new(image, shape);
    let mut inhibit = fr.framed_mask(inhibit, shape);
    let (mut step, mut nonstab) = (0, true);
    while nonstab && step < steps(max_steps) {
        step += 1;
        // Curve points (3): T > 1.
        for i in 0..fr.n {
            if is_object(fr.f[i]) {
                debug_assert!(!fr.is_border(i));
                if fr.neighbourhood.t_above_one(fr.config(i), Adjacency::Large) {
                    fr.f[i] |= S_CURVE;
                }
            }
        }
        fr.mark_simple(&inhibit);
        for i in 0..fr.n {
            if fr.f[i] & S_CURVE != 0 {
                fr.f[i] &= !S_SIMPLE;
                inhibit[i] |= I_INHIBIT;
            }
        }
        fr.scan(asym_match2);
        fr.scan(asym_match1);
        fr.scan(asym_match0_all_blocks);
        nonstab = fr.remove(S_SELECTED);
    }
    fr.result(shape)
}

/// lskelSK3: surface symmetric thinning based on 2D isthmuses.
pub fn sk3(
    image: &[bool],
    shape: &[usize],
    max_steps: Option<usize>,
    inhibit: Option<&[bool]>,
) -> Vec<bool> {
    let mut fr = Framed::new(image, shape);
    let mut inhibit = fr.framed_mask(inhibit, shape);
    let (mut step, mut nonstab) = (0, true);
    while nonstab && step < steps(max_steps) {
        step += 1;
        fr.mark_simple(&inhibit);
        // Surface points (2).
        fr.scan(match2s);
        // Surface points (3), NEW_ISTHMUS: T bar = 2 and T = 1.
        for i in 0..fr.n {
            if is_object(fr.f[i]) && !is_simple(fr.f[i]) && fr.top26(i) == (1, 2) {
                fr.f[i] |= S_SURF;
            }
        }
        for i in 0..fr.n {
            fr.f[i] &= !S_DCRUCIAL;
            if fr.f[i] & S_SURF != 0 {
                inhibit[i] = I_INHIBIT;
            }
            if inhibit[i] != 0 {
                fr.f[i] &= !S_SIMPLE;
            }
        }
        fr.scan(match2);
        fr.publish_marks();
        fr.scan(match1_prior);
        fr.publish_marks();
        fr.scan(match0_all_blocks);
        nonstab = fr.remove(S_DCRUCIAL);
    }
    fr.result(shape)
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

    #[test]
    fn isometries_are_involutions() {
        for perm in [&ISO_XZ, &ISO_YZ] {
            for i in 0..26 {
                assert_eq!(perm[perm[i]], i);
            }
        }
    }

    #[test]
    fn vois_index_matches_extract_vois() {
        // The neighbours of extract_vois and of vois_index agree.
        for (j, &(dz, dy, dx)) in VOIS.iter().enumerate() {
            assert_eq!(vois_index(dx, dy, dz), j);
        }
    }

    #[test]
    fn neighbour_bits_are_a_bijection() {
        let fr = Framed::new(&[false; 1], &[1, 1, 1]);
        let mut seen = 0u32;
        for &b in &fr.bits {
            seen |= 1 << b;
        }
        assert_eq!(seen, (1 << 26) - 1);
    }

    #[test]
    fn topo2d_matches_pink_topotab() {
        let tables = Tables::new();
        for t in 0..256usize {
            let (t8, t4b) = tables.topo2d[t];
            assert_eq!((t4b, t8), PINK_TOPO[t], "mask {t:#x}");
        }
    }
}
