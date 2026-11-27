// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! 2D: digitopo's `Neighbourhood::new(2)`, `Cube::new(2)` and
//! `pink_masks()` against Pink's mctopo.c (`top8`, `top4`, `simple8`,
//! `simple4`, hence its TopoTab, and the grey-level `pdestr4`, `pdestr8`,
//! `pconstr4`, `pconstr8`), on all 2^8 configurations and on every
//! grey-level 3 x 3 neighbourhood over the levels 0, 1, 2, 254, 255.

use digitopo::Adjacency::{Large, Small};
use digitopo::cube::Cube;
use digitopo::verification::{Neighbourhood, pink_masks};
use digitopo_verify::{Layout, pink, pink_mask_section, run};

/// `top8` (T8, T4 bar), `top4` (T4, T8 bar), `simple8`, `simple4` and
/// Pink's mask (the index of TopoTab) of every configuration.
#[test]
fn simplicity_and_numbers_of_all_configurations() {
    let layout = Layout::new(2);
    let neighbourhood = Neighbourhood::new(2);
    let cube = Cube::new(2);
    let masks = pink_masks();
    let mut seen = [false; 256];
    let report = run(256, |case, check| {
        let c = case as u32;
        let mut img: pink::Image2d = layout.image(c, 1);
        let m = pink::mask2d(&mut img) as usize;
        // Pink's mask order, as the grey-level tests below compute it.
        check.check(m == pink_mask_section(&img, 1), || {
            format!("{c:#04x}: Pink's mask {m:#04x} is not in the order E, NE, N, ...")
        });
        for (k, (adjacency, connectivity)) in [(Large, 8), (Small, 4)].into_iter().enumerate() {
            let (t, tb) = pink::top2d(&mut img, connectivity);
            let simple = if connectivity == 8 {
                pink::simple2d_8(&mut img)
            } else {
                pink::simple2d_4(&mut img)
            };
            check.tally[k] += simple as u64;
            let (dt, dtb) = neighbourhood.numbers32(c, adjacency);
            check.check((dt as i32, dtb as i32) == (t, tb), || {
                format!("{c:#04x} top{connectivity}: Pink ({t}, {tb}), numbers32 ({dt}, {dtb})")
            });
            check.check(neighbourhood.is_simple(c, adjacency) == simple, || {
                format!("{c:#04x} simple{connectivity}: Pink {simple}, is_simple differs")
            });
            check.check(cube.is_simple_for(c as u128, adjacency) == simple, || {
                format!("{c:#04x} simple{connectivity}: Pink {simple}, is_simple_for differs")
            });
            check.check(masks.simple[adjacency as usize][m] == simple, || {
                format!("{c:#04x} (mask {m:#04x}) simple{connectivity}: Pink {simple}, pink_masks differs")
            });
            check.check(neighbourhood.t_above_one(c, adjacency) == (t > 1), || {
                format!("{c:#04x} top{connectivity}: Pink T {t}, t_above_one differs")
            });
            check.check(
                neighbourhood.t_bar_above_one(c, adjacency) == (tb > 1),
                || format!("{c:#04x} top{connectivity}: Pink T bar {tb}, t_bar_above_one differs"),
            );
            if connectivity == 8 {
                let (mt, mtb) = masks.numbers[m];
                check.check((mt as i32, mtb as i32) == (t, tb), || {
                    format!(
                        "{c:#04x} (mask {m:#04x}) top8: Pink ({t}, {tb}), pink_masks ({mt}, {mtb})"
                    )
                });
            }
        }
    });
    report.finish(
        "2D simplicity and numbers, all configurations",
        &["8-simple", "4-simple"],
    );
    // Every mask is reached once: the comparison covers the whole of TopoTab.
    for c in 0..256u32 {
        let mut img: pink::Image2d = layout.image(c, 1);
        let m = pink::mask2d(&mut img) as usize;
        assert!(!seen[m]);
        seen[m] = true;
    }
}

/// `pdestr4`, `pdestr8`, `pconstr4`, `pconstr8` on all 5^9 neighbourhoods
/// over the levels 0, 1, 2, 254, 255 (centre included): every relation of
/// the 8 neighbours to the centre (below, equal, above) occurs, with the
/// extreme levels. Pink thresholds at v (`pdestr`) or v + 1 (`pconstr`),
/// v the centre, and tests the 8-simplicity (minima 4) or the 4-simplicity
/// (minima 8) of the section; digitopo's grey-level operators look the
/// section up in `pink_masks().simple`.
#[test]
fn destructible_and_constructible_points_of_grey_levels() {
    const LEVELS: [u8; 5] = [0, 1, 2, 254, 255];
    let layout = Layout::new(2);
    let neighbourhood = Neighbourhood::new(2);
    let masks = pink_masks();
    let report = run(5u64.pow(9), |case, check| {
        let mut img = [0u8; 9];
        let mut rest = case;
        for v in img.iter_mut() {
            *v = LEVELS[(rest % 5) as usize];
            rest /= 5;
        }
        let v = img[4] as u16;
        let pink = [
            pink::pdestr2d_4(&mut img),
            pink::pdestr2d_8(&mut img),
            pink::pconstr2d_4(&mut img),
            pink::pconstr2d_8(&mut img),
        ];
        for k in 0..4 {
            let level = if k < 2 { v } else { v + 1 };
            let adjacency = if k % 2 == 0 { Large } else { Small };
            let table = masks.simple[adjacency as usize][pink_mask_section(&img, level)];
            let simple = neighbourhood.is_simple(layout.section(&img, level), adjacency);
            check.tally[k] += pink[k] as u64;
            let name = ["pdestr4", "pdestr8", "pconstr4", "pconstr8"][k];
            check.check(pink[k] == table, || {
                format!("{img:?} {name}: Pink {}, pink_masks {table}", pink[k])
            });
            check.check(pink[k] == simple, || {
                format!("{img:?} {name}: Pink {}, is_simple {simple}", pink[k])
            });
        }
    });
    report.finish(
        "2D pdestr and pconstr, grey levels",
        &["pdestr4", "pdestr8", "pconstr4", "pconstr8"],
    );
}
