// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Operators on a small 2D or 3D binary image: simple points, point types,
//! topology, sequential and parallel skeletons, branches, distance maps.
//! Checks: no panic, lengths, skeletons are subsets that keep the
//! inhibited points and (homotopic ones) the topology, every point of the
//! measured skeleton is labelled, the distance is 0 exactly on the background.

#![no_main]

mod common;

use arbitrary::Arbitrary;
use common::{bits, cycle, is_subset, shape, topology};
use digitopo::distance::{self, DistanceKind};
use digitopo::skeleton::{self, ParallelShape};
use digitopo::{Adjacency, measure, numbers, parallel2d};
use libfuzzer_sys::fuzz_target;

#[derive(Arbitrary, Debug)]
struct Input {
    three_d: bool,
    axes: [u8; 3],
    large: bool,
    image: Vec<u8>,
    /// Bits of the inhibit image; its raw length when `bad_lengths`.
    inhibit: Option<Vec<u8>>,
    priority: Option<Vec<i32>>,
    bad_lengths: bool,
    max_steps: Option<u8>,
    shape_kind: u8,
    symmetric: bool,
    variant: u8,
    distance_code: u8,
    spacing: [f64; 3],
}

fuzz_target!(|input: Input| {
    let s = shape(input.three_d, input.axes);
    let n: usize = s.iter().product();
    let img = bits(&input.image, n);
    let adj = if input.large {
        Adjacency::Large
    } else {
        Adjacency::Small
    };
    let priority = input.priority;
    let (inhibit, priority) = if input.bad_lengths {
        (
            input
                .inhibit
                .map(|v| v.iter().map(|&b| b & 1 == 1).collect::<Vec<_>>()),
            priority,
        )
    } else {
        (
            input.inhibit.map(|v| bits(&v, n)),
            priority.map(|v| cycle(&v, n, 0)),
        )
    };
    let valid = |len: Option<usize>| len.is_none_or(|l| l == n);
    let inhibit_ok = valid(inhibit.as_ref().map(Vec::len));
    let priority_ok = valid(priority.as_ref().map(Vec::len));
    let inhibit = inhibit.as_deref();
    let priority = priority.as_deref();
    let max_steps = input.max_steps.map(usize::from);
    let kept = |r: &[bool]| inhibit.is_none_or(|h| (0..n).all(|i| !(img[i] && h[i]) || r[i]));

    let simple = digitopo::simple_points(&img, &s, adj).unwrap();
    assert!(is_subset(&simple, &img), "simple points: subset");
    let types = numbers::point_types(&img, &s, adj).unwrap();
    assert!((0..n).all(|i| (types[i] == 0) == !img[i]), "point types");
    let topo = topology(&img, &s, adj);

    // Sequential skeletons: homotopic for the adjacency of the object.
    let ultimate = skeleton::ultimate_skeleton(&img, &s, adj, priority, inhibit);
    let curvilinear = skeleton::curvilinear_skeleton(&img, &s, adj, priority, inhibit);
    if inhibit_ok && priority_ok {
        for (name, r) in [("ultimate", ultimate), ("curvilinear", curvilinear)] {
            let r = r.unwrap();
            assert!(is_subset(&r, &img), "{name}: subset");
            assert!(kept(&r), "{name}: inhibited points kept");
            assert_eq!(topology(&r, &s, adj), topo, "{name}: topology");
        }
    } else {
        assert!(ultimate.is_err() && curvilinear.is_err());
    }

    // Parallel skeletons: homotopic for an 8- or 26-connected object.
    let kind = [
        ParallelShape::Ultimate,
        ParallelShape::Curvilinear,
        ParallelShape::Surface,
    ][input.shape_kind as usize % 3];
    match skeleton::parallel_skeleton(&img, &s, kind, input.symmetric, max_steps, inhibit) {
        Ok(r) => {
            assert!(inhibit_ok);
            assert!(is_subset(&r, &img), "parallel: subset");
            assert!(kept(&r), "parallel: inhibited points kept");
            let large = Adjacency::Large;
            assert_eq!(
                topology(&r, &s, large),
                topology(&img, &s, large),
                "parallel {kind:?} (symmetric {}): topology",
                input.symmetric
            );
        }
        Err(digitopo::Error::NotProvided(_)) => {}
        Err(e) => assert!(!inhibit_ok, "parallel: {e}"),
    }
    if !input.three_d {
        if let Ok(r) = parallel2d::zhang_wang(&img, &s, max_steps) {
            assert!(is_subset(&r, &img), "zhang_wang: subset");
        }
        if let Ok(r) = parallel2d::guo_hall(&img, &s, input.variant, max_steps) {
            assert!(is_subset(&r, &img), "guo_hall: subset");
        }
    }

    // Branches of the image itself (any spacing: refused unless positive).
    let spacing = &input.spacing[..s.len()];
    if let Ok(b) = measure::branches(&img, &s, adj, spacing) {
        assert!(spacing.iter().all(|&v| v.is_finite() && v > 0.0));
        assert_eq!(b.labels.len(), n);
        assert!(
            (0..n).all(|i| (b.labels[i] != 0) == img[i]),
            "branches: every skeleton point labelled"
        );
        assert_eq!(b.offsets.len(), b.kinds.len() + 1);
        assert_eq!(*b.offsets.last().unwrap() as usize, b.points.len());
    }

    // Distance maps.
    let codes = [0u32, 1, 4, 8, 6, 18, 26];
    let kind = DistanceKind::from_code(codes[input.distance_code as usize % codes.len()]).unwrap();
    if let Ok(d) = distance::distance_map(&img, &s, kind) {
        assert!(
            (0..n).all(|i| (d[i] == 0) == !img[i]),
            "{kind:?}: 0 exactly on the background"
        );
    }
    let d = distance::squared_distance(&img, &s).unwrap();
    assert!(
        (0..n).all(|i| (d[i] == 0) == !img[i]),
        "squared distance: 0 exactly on the background"
    );
});
