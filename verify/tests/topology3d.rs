// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! 3D: digitopo's `Neighbourhood` and `Cube` against Pink's mctopo3d.c, on
//! all 2^26 configurations of the 26 neighbours, and on random grey-level
//! neighbourhoods.
//!
//! What Pink's grey-level predicates compute (mctopo3d.c, `preparecubesh`):
//! with v the value of the centre, `mctopo3d_pdestr26` thresholds the
//! neighbourhood at v (the section {>= v}) and returns T6 = 1 and T26 bar = 1
//! (the centre is simple for the 6-connected section: minima are
//! 26-connected); `mctopo3d_pdestr6` returns T26 = 1 and T6 bar = 1;
//! `mctopo3d_pconstr26` and `mctopo3d_pconstr6` do the same on the section
//! {>= v + 1}. digitopo's grey-level operators (`grayscale.rs`) test
//! `Neighbourhood::is_simple` on the same sections, with the small
//! adjacency for minima 26 and the large one for minima 6. So on a binary
//! image whose centre is 1, pdestr26 is the 6-simplicity of the object and
//! pdestr6 its 26-simplicity; with a centre 0, pconstr26 and pconstr6 are
//! the 6- and 26-simplicity of the object the centre would join.

use digitopo::Adjacency::{self, Large, Small};
use digitopo::cube::Cube;
use digitopo::verification::Neighbourhood;
use digitopo_verify::{Layout, Random, pink, run};

const ALL: u64 = 1 << 26;

/// Object adjacencies and Pink's connectivity for each.
const ADJACENCIES: [(Adjacency, u32); 2] = [(Large, 26), (Small, 6)];

#[test]
fn layout_is_a_bijection() {
    let layout = Layout::new(3);
    let mut seen = [false; 27];
    for &i in &layout.index {
        assert!(i != 13 && !seen[i]);
        seen[i] = true;
    }
}

/// `mctopo3d_simple26`, `mctopo3d_simple6`, `mctopo3d_top26` (T26, T6 bar)
/// and `mctopo3d_top6` (T6, T26 bar) against `numbers32`, `is_simple`,
/// `t_above_one`, `t_bar_above_one` and `Cube::is_simple_for`.
#[test]
fn simplicity_and_numbers_of_all_configurations() {
    let layout = Layout::new(3);
    let neighbourhood = Neighbourhood::new(3);
    let cube = Cube::new(3);
    let report = run(ALL, |case, check| {
        let c = case as u32;
        let mut img: pink::Image3d = layout.image(c, 1);
        for (k, (adjacency, connectivity)) in ADJACENCIES.into_iter().enumerate() {
            let (t, tb) = pink::top3d(&mut img, connectivity);
            let simple = if connectivity == 26 {
                pink::simple3d_26(&mut img)
            } else {
                pink::simple3d_6(&mut img)
            };
            check.tally[k] += simple as u64;
            let (dt, dtb) = neighbourhood.numbers32(c, adjacency);
            check.check((dt as i32, dtb as i32) == (t, tb), || {
                format!("{c:#09x} top{connectivity}: Pink ({t}, {tb}), numbers32 ({dt}, {dtb})")
            });
            check.check(neighbourhood.is_simple(c, adjacency) == simple, || {
                format!("{c:#09x} simple{connectivity}: Pink {simple}, is_simple differs")
            });
            check.check(cube.is_simple_for(c as u128, adjacency) == simple, || {
                format!("{c:#09x} simple{connectivity}: Pink {simple}, is_simple_for differs")
            });
            check.check(neighbourhood.t_above_one(c, adjacency) == (t > 1), || {
                format!("{c:#09x} top{connectivity}: Pink T {t}, t_above_one differs")
            });
            check.check(
                neighbourhood.t_bar_above_one(c, adjacency) == (tb > 1),
                || format!("{c:#09x} top{connectivity}: Pink T bar {tb}, t_bar_above_one differs"),
            );
        }
    });
    report.finish(
        "3D simplicity and numbers, all configurations",
        &["26-simple", "6-simple"],
    );
}

/// `mctopo3d_pdestr26`, `mctopo3d_pdestr6` (centre 1) and
/// `mctopo3d_pconstr26`, `mctopo3d_pconstr6` (centre 0) on the binary image
/// of every configuration, against `is_simple` of the section, as digitopo's
/// grey-level operators test it.
#[test]
fn destructible_and_constructible_points_of_all_binary_configurations() {
    let layout = Layout::new(3);
    let neighbourhood = Neighbourhood::new(3);
    let report = run(ALL, |case, check| {
        let c = case as u32;
        let mut img: pink::Image3d = layout.image(c, 1);
        let destructible = [pink::pdestr3d_26(&mut img), pink::pdestr3d_6(&mut img)];
        let mut img: pink::Image3d = layout.image(c, 0);
        let constructible = [pink::pconstr3d_26(&mut img), pink::pconstr3d_6(&mut img)];
        // Section adjacency for minima 26, then minima 6.
        for (k, adjacency) in [Small, Large].into_iter().enumerate() {
            let minima = [26, 6][k];
            let simple = neighbourhood.is_simple(c, adjacency);
            check.tally[k] += destructible[k] as u64;
            check.tally[2 + k] += constructible[k] as u64;
            check.check(destructible[k] == simple, || {
                format!(
                    "{c:#09x} pdestr{minima}: Pink {}, digitopo {simple}",
                    destructible[k]
                )
            });
            check.check(constructible[k] == simple, || {
                format!(
                    "{c:#09x} pconstr{minima}: Pink {}, digitopo {simple}",
                    constructible[k]
                )
            });
        }
    });
    report.finish(
        "3D pdestr and pconstr, all binary configurations",
        &["pdestr26", "pdestr6", "pconstr26", "pconstr6"],
    );
}

/// A random grey-level 3 x 3 x 3 neighbourhood (one of four kinds).
fn grey_neighbourhood(random: &mut Random) -> pink::Image3d {
    let mut img = [0u8; 27];
    match random.below(4) {
        // Any values.
        0 => img.iter_mut().for_each(|v| *v = random.next_u64() as u8),
        // Few levels: many ties.
        1 => {
            let levels = 2 + random.below(3);
            img.iter_mut().for_each(|v| *v = random.below(levels) as u8);
        }
        // Each neighbour below, at or above the centre (any centre, the
        // extreme levels included), at least the centre with probability
        // 1/8 to 7/8.
        _ => {
            let centre = match random.below(6) {
                0 => 0,
                1 => 1,
                2 => 254,
                3 => 255,
                _ => random.next_u64() as u8,
            };
            let at_least = 1 + random.below(7);
            for v in img.iter_mut() {
                *v = if random.below(8) < at_least {
                    if random.below(2) == 0 {
                        centre
                    } else {
                        centre.saturating_add(1 + random.below(3) as u8)
                    }
                } else {
                    centre.saturating_sub(1 + random.below(3) as u8)
                };
            }
            img[13] = centre;
        }
    }
    img
}

/// The four grey-level predicates on 2^24 random neighbourhoods (fixed
/// seed): Pink's thresholds (>= v, >= v + 1) and digitopo's sections.
#[test]
fn destructible_and_constructible_points_of_random_grey_levels() {
    const SEED: u64 = 0x5EED_D161_7070_2026;
    let layout = Layout::new(3);
    let neighbourhood = Neighbourhood::new(3);
    let report = run(1 << 24, |case, check| {
        let mut img = grey_neighbourhood(&mut Random::new(SEED, case));
        let v = img[13] as u16;
        let (lower, upper) = (layout.section(&img, v), layout.section(&img, v + 1));
        let pink = [
            pink::pdestr3d_26(&mut img),
            pink::pdestr3d_6(&mut img),
            pink::pconstr3d_26(&mut img),
            pink::pconstr3d_6(&mut img),
        ];
        let digitopo = [
            neighbourhood.is_simple(lower, Small),
            neighbourhood.is_simple(lower, Large),
            neighbourhood.is_simple(upper, Small),
            neighbourhood.is_simple(upper, Large),
        ];
        for k in 0..4 {
            check.tally[k] += pink[k] as u64;
            check.check(pink[k] == digitopo[k], || {
                let name = ["pdestr26", "pdestr6", "pconstr26", "pconstr6"][k];
                format!(
                    "case {case} {name}: Pink {}, digitopo {}, values {img:?}, sections {lower:#09x} {upper:#09x}",
                    pink[k], digitopo[k]
                )
            });
        }
    });
    report.finish(
        "3D pdestr and pconstr, random grey levels",
        &["pdestr26", "pdestr6", "pconstr26", "pconstr6"],
    );
}
