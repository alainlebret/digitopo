// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Robustness of the public Rust API (property tests, stable Rust).
//!
//! * Arbitrary arguments (shapes of dimension 0 to 5, data lengths that do
//!   not match the shape, any connectivity, optional images of any length,
//!   bad spacings, any bytes for the Pink reader): every public function
//!   returns `Ok` or `Err`, never panics.
//! * Valid random images: invariants that hold whatever the operator
//!   (lengths, subsets, homotopy of the homotopic operators, distance maps
//!   against a brute-force computation, round trip of the Pink files...).
//!
//! The number of cases of each property is moderate, so that the file runs
//! in well under a minute with `cargo test --release --test robustness`;
//! `PROPTEST_CASES=<n>` runs `n` cases for every property instead.

use digitopo::cube::Cube;
use digitopo::distance::{self, DistanceKind};
use digitopo::io::{self, Pixels};
use digitopo::skeleton::{self, ParallelShape};
use digitopo::{Adjacency, euler, grayscale, measure, numbers, parallel2d, parallel3d, watershed};
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;
use std::sync::OnceLock;

// ---------------------------------------------------------------------------
// Configuration and strategies.

/// `default` cases, or the value of `PROPTEST_CASES`. Failures are reported
/// with their minimised input and not persisted to files.
fn cases(default: u32) -> ProptestConfig {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default);
    ProptestConfig {
        cases,
        failure_persistence: None,
        ..ProptestConfig::default()
    }
}

/// Axis sizes whose product overflows `usize`, or exceeds the index limit.
const HUGE: [usize; 6] = [
    usize::MAX,
    usize::MAX / 2 + 1,
    u32::MAX as usize,
    1 << 32,
    1 << 20,
    65_536,
];

/// A shape of dimension 0 to 5, axes 0 to 8, sometimes a huge axis.
fn any_shape() -> impl Strategy<Value = Vec<usize>> {
    vec(
        prop_oneof![30 => 0usize..=8, 1 => select(HUGE.to_vec())],
        0..=5,
    )
}

fn product(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1usize, |a, &n| a.checked_mul(n))
}

/// A length: mostly the number of points of the shape, sometimes another one.
fn any_len(points: Option<usize>) -> BoxedStrategy<usize> {
    match points {
        Some(n) => prop_oneof![4 => Just(n), 1 => 0usize..70].boxed(),
        None => (0usize..70).boxed(),
    }
}

/// An optional array: none, one value per point, or a random length.
fn any_opt<T: std::fmt::Debug + Clone + 'static>(
    element: impl Strategy<Value = T> + Clone + 'static,
    points: Option<usize>,
) -> BoxedStrategy<Option<Vec<T>>> {
    prop_oneof![
        Just(None),
        any_len(points).prop_flat_map(move |l| vec(element.clone(), l).prop_map(Some)),
    ]
    .boxed()
}

/// A priority: any `i32`.
fn any_priority() -> BoxedStrategy<i32> {
    any::<i32>().boxed()
}

fn any_connectivity() -> impl Strategy<Value = u32> {
    prop_oneof![
        3 => select(vec![0u32, 1, 4, 6, 8, 18, 26, 80]),
        1 => any::<u32>(),
    ]
}

fn any_spacing() -> impl Strategy<Value = Vec<f64>> {
    let special = vec![
        0.0,
        -0.0,
        -1.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
        5e-324,
        f64::MAX,
    ];
    vec(prop_oneof![select(special), 0.01f64..100.0], 0..=5)
}

fn any_steps() -> impl Strategy<Value = Option<usize>> {
    prop_oneof![
        Just(None),
        Just(Some(0)),
        (1usize..5).prop_map(Some),
        Just(Some(usize::MAX))
    ]
}

/// Arguments of any kind for every public function.
#[derive(Clone, Debug)]
struct Messy {
    shape: Vec<usize>,
    image: Vec<bool>,
    grey: Vec<u8>,
    markers: Vec<bool>,
    inhibit: Option<Vec<bool>>,
    priority: Option<Vec<i32>>,
    condition: Option<Vec<u8>>,
    connectivity: u32,
    spacing: Vec<f64>,
    max_steps: Option<usize>,
    variant: u8,
    lambda: u8,
}

fn messy() -> impl Strategy<Value = Messy> {
    any_shape().prop_flat_map(|shape| {
        let points = product(&shape).filter(|&n| n <= 100_000);
        (
            (
                Just(shape),
                any_len(points).prop_flat_map(|l| vec(any::<bool>(), l)),
                any_len(points).prop_flat_map(|l| vec(any::<u8>(), l)),
                any_len(points).prop_flat_map(|l| vec(any::<bool>(), l)),
            ),
            (
                any_opt(any::<bool>(), points),
                any_opt(any_priority(), points),
                any_opt(any::<u8>(), points),
            ),
            (
                any_connectivity(),
                any_spacing(),
                any_steps(),
                0u8..5,
                any::<u8>(),
            ),
        )
            .prop_map(
                |(
                    (shape, image, grey, markers),
                    (inhibit, priority, condition),
                    (connectivity, spacing, max_steps, variant, lambda),
                )| Messy {
                    shape,
                    image,
                    grey,
                    markers,
                    inhibit,
                    priority,
                    condition,
                    connectivity,
                    spacing,
                    max_steps,
                    variant,
                    lambda,
                },
            )
    })
}

/// A valid binary image of dimension `dim`: axes in `axes`, density random.
fn binary(dim: usize, axes: std::ops::RangeInclusive<usize>) -> impl Strategy<Value = Image> {
    (vec(axes, dim), 0u8..=255).prop_flat_map(|(shape, threshold)| {
        let n: usize = shape.iter().product();
        vec(any::<u8>(), n).prop_map(move |v| Image {
            shape: shape.clone(),
            data: v.iter().map(|&x| x < threshold).collect(),
        })
    })
}

/// A 2D (axes 1 to 12) or 3D (axes 1 to 7) binary image.
fn binary_2d_3d() -> impl Strategy<Value = Image> {
    prop_oneof![binary(2, 1..=12), binary(3, 1..=7)]
}

/// A 2D (axes 1 to 12) or 3D (axes 1 to 7) image with values in `levels`.
fn grey_2d_3d(levels: Vec<u8>) -> impl Strategy<Value = Grey> {
    prop_oneof![vec(1usize..=12, 2), vec(1usize..=7, 3)].prop_flat_map(move |shape| {
        let n: usize = shape.iter().product();
        vec(select(levels.clone()), n).prop_map(move |data| Grey {
            shape: shape.clone(),
            data,
        })
    })
}

#[derive(Clone, Debug)]
struct Image {
    shape: Vec<usize>,
    data: Vec<bool>,
}

#[derive(Clone, Debug)]
struct Grey {
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn adjacency() -> impl Strategy<Value = Adjacency> {
    prop_oneof![Just(Adjacency::Large), Just(Adjacency::Small)]
}

/// An optional array of one value per point.
fn opt_exact<T: std::fmt::Debug + Clone + 'static>(
    element: impl Strategy<Value = T> + Clone + 'static,
    n: usize,
) -> BoxedStrategy<Option<Vec<T>>> {
    prop_oneof![Just(None), vec(element, n).prop_map(Some)].boxed()
}

// ---------------------------------------------------------------------------
// Brute-force references on the grid.

/// Offsets in {-1, 0, 1}^dim with 1 to `max_nonzero` nonzero coordinates.
fn offsets(dim: usize, max_nonzero: usize) -> Vec<Vec<isize>> {
    let mut all = Vec::new();
    for code in 0..3usize.pow(dim as u32) {
        let o: Vec<isize> = (0..dim)
            .map(|a| (code / 3usize.pow(a as u32) % 3) as isize - 1)
            .collect();
        let nonzero = o.iter().filter(|&&c| c != 0).count();
        if (1..=max_nonzero).contains(&nonzero) {
            all.push(o);
        }
    }
    all
}

/// Offsets of an adjacency: Large (8, 26) or Small (4, 6).
fn adjacency_offsets(dim: usize, adjacency: Adjacency) -> Vec<Vec<isize>> {
    match adjacency {
        Adjacency::Large => offsets(dim, dim),
        Adjacency::Small => offsets(dim, 1),
    }
}

/// Offsets of a connectivity number: 4, 8 (2D), 6, 18, 26 (3D).
fn connectivity_offsets(dim: usize, connectivity: u32) -> Vec<Vec<isize>> {
    match (dim, connectivity) {
        (2, 4) | (3, 6) => offsets(dim, 1),
        (3, 18) => offsets(dim, 2),
        _ => offsets(dim, dim),
    }
}

fn coordinates(mut i: usize, shape: &[usize]) -> Vec<usize> {
    let mut c = vec![0; shape.len()];
    for a in (0..shape.len()).rev() {
        c[a] = i % shape[a];
        i /= shape[a];
    }
    c
}

fn index(c: &[isize], shape: &[usize]) -> Option<usize> {
    let mut i = 0usize;
    for (a, &x) in c.iter().enumerate() {
        if x < 0 || x as usize >= shape[a] {
            return None;
        }
        i = i * shape[a] + x as usize;
    }
    Some(i)
}

/// Number of connected components of `mask` (inside the array only).
fn components(mask: &[bool], shape: &[usize], offs: &[Vec<isize>]) -> usize {
    let mut seen = vec![false; mask.len()];
    let mut count = 0;
    let mut stack = Vec::new();
    for start in 0..mask.len() {
        if !mask[start] || seen[start] {
            continue;
        }
        count += 1;
        seen[start] = true;
        stack.push(start);
        while let Some(x) = stack.pop() {
            let c = coordinates(x, shape);
            for o in offs {
                let d: Vec<isize> = c.iter().zip(o).map(|(&a, &b)| a as isize + b).collect();
                if let Some(y) = index(&d, shape)
                    && mask[y]
                    && !seen[y]
                {
                    seen[y] = true;
                    stack.push(y);
                }
            }
        }
    }
    count
}

/// The image framed by one point of background on every side.
fn framed(image: &[bool], shape: &[usize]) -> (Vec<bool>, Vec<usize>) {
    let fshape: Vec<usize> = shape.iter().map(|&n| n + 2).collect();
    let mut out = vec![false; fshape.iter().product()];
    for (i, &v) in image.iter().enumerate() {
        let c: Vec<isize> = coordinates(i, shape)
            .iter()
            .map(|&x| x as isize + 1)
            .collect();
        out[index(&c, &fshape).unwrap()] = v;
    }
    (out, fshape)
}

/// (objects, enclosed background components) by brute force.
fn brute_topology(image: &[bool], shape: &[usize], adjacency: Adjacency) -> (i64, i64) {
    let dim = shape.len();
    let objects = components(image, shape, &adjacency_offsets(dim, adjacency));
    let (f, fshape) = framed(image, shape);
    let background: Vec<bool> = f.iter().map(|&v| !v).collect();
    let outside = components(
        &background,
        &fshape,
        &adjacency_offsets(dim, adjacency.complement()),
    );
    (objects as i64, outside as i64 - 1)
}

/// A distance of a difference of coordinates (absolute values).
type Metric = Box<dyn Fn(&[i64]) -> i64>;

/// Brute-force distance of every point to the background of the framed
/// image, with the metric `metric` of the difference of coordinates.
fn brute_distance(image: &[bool], shape: &[usize], metric: impl Fn(&[i64]) -> i64) -> Vec<i64> {
    let (f, fshape) = framed(image, shape);
    let background: Vec<Vec<i64>> = (0..f.len())
        .filter(|&q| !f[q])
        .map(|q| coordinates(q, &fshape).iter().map(|&x| x as i64).collect())
        .collect();
    (0..image.len())
        .map(|p| {
            if !image[p] {
                return 0;
            }
            let c: Vec<i64> = coordinates(p, shape)
                .iter()
                .map(|&x| x as i64 + 1)
                .collect();
            background
                .iter()
                .map(|q| {
                    let d: Vec<i64> = c.iter().zip(q).map(|(a, b)| (a - b).abs()).collect();
                    metric(&d)
                })
                .min()
                .unwrap()
        })
        .collect()
}

fn on_border(i: usize, shape: &[usize]) -> bool {
    coordinates(i, shape)
        .iter()
        .zip(shape)
        .any(|(&c, &n)| c == 0 || c + 1 == n)
}

fn is_subset(a: &[bool], b: &[bool]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| !x || y)
}

fn cube(dim: usize) -> &'static Cube {
    static CUBES: OnceLock<[Cube; 3]> = OnceLock::new();
    &CUBES.get_or_init(|| [Cube::new(2), Cube::new(3), Cube::new(4)])[dim - 2]
}

// ---------------------------------------------------------------------------
// Arbitrary arguments: Ok or Err, never a panic.

/// Calls every public function on `m`, and checks the length of every `Ok`.
fn call_everything(m: &Messy) {
    let (s, img, grey) = (&m.shape[..], &m.image[..], &m.grey[..]);
    let inhibit = m.inhibit.as_deref();
    let priority = m.priority.as_deref();
    let condition = m.condition.as_deref();
    let steps = m.max_steps;
    let grey_steps = m.max_steps.map(|n| n as u64);
    let n = img.len();
    let ng = grey.len();
    let len_ok = |len: usize, expected: usize, name: &str| {
        assert_eq!(len, expected, "{name}: output length");
    };

    let _ = Adjacency::from_connectivity(s.len(), m.connectivity);
    let _ = DistanceKind::from_code(m.connectivity);
    for adj in [Adjacency::Large, Adjacency::Small] {
        if let Ok(r) = digitopo::simple_points(img, s, adj) {
            len_ok(r.len(), n, "simple_points");
        }
        if let Ok((t, tb)) = numbers::topological_numbers(img, s, adj) {
            len_ok(t.len(), n, "topological_numbers");
            len_ok(tb.len(), n, "topological_numbers");
        }
        if let Ok(r) = numbers::point_types(img, s, adj) {
            len_ok(r.len(), n, "point_types");
        }
        if let Ok(r) = numbers::end_points(img, s, adj) {
            len_ok(r.len(), n, "end_points");
        }
        if let Ok(r) = numbers::curve_points(img, s, adj) {
            len_ok(r.len(), n, "curve_points");
        }
        if let Ok(r) = numbers::junction_points(img, s, adj) {
            len_ok(r.len(), n, "junction_points");
        }
        let _ = euler::euler_characteristic(img, s, adj);
        let _ = euler::topology(img, s, adj);
        if let Ok(r) = skeleton::ultimate_skeleton(img, s, adj, priority, inhibit) {
            len_ok(r.len(), n, "ultimate_skeleton");
        }
        if let Ok(r) = skeleton::curvilinear_skeleton(img, s, adj, priority, inhibit) {
            len_ok(r.len(), n, "curvilinear_skeleton");
        }
        if let Ok(b) = measure::branches(img, s, adj, &m.spacing) {
            len_ok(b.labels.len(), n, "branches");
        }
    }
    if let Ok(r) = numbers::point_classes_3d(img, s) {
        len_ok(r.len(), n, "point_classes_3d");
    }
    for kind in [
        DistanceKind::SquaredEuclidean,
        DistanceKind::Chamfer,
        DistanceKind::D4,
        DistanceKind::D8,
        DistanceKind::D6,
        DistanceKind::D18,
        DistanceKind::D26,
    ] {
        if let Ok(r) = distance::distance_map(img, s, kind) {
            len_ok(r.len(), n, "distance_map");
        }
    }
    if let Ok(r) = distance::squared_distance(img, s) {
        len_ok(r.len(), n, "squared_distance");
    }
    for kind in [
        ParallelShape::Ultimate,
        ParallelShape::Curvilinear,
        ParallelShape::Surface,
    ] {
        for symmetric in [true, false] {
            if let Ok(r) = skeleton::parallel_skeleton(img, s, kind, symmetric, steps, inhibit) {
                len_ok(r.len(), n, "parallel_skeleton");
            }
        }
    }
    type Thinning =
        fn(&[bool], &[usize], Option<usize>, Option<&[bool]>) -> digitopo::Result<Vec<bool>>;
    let thinnings: [(&str, Thinning); 8] = [
        ("mk2", parallel2d::mk2),
        ("nk2b", parallel2d::nk2b),
        ("ck2", parallel2d::ck2),
        ("mk3", parallel3d::mk3),
        ("amk3", parallel3d::amk3),
        ("ck3a", parallel3d::ck3a),
        ("ack3a", parallel3d::ack3a),
        ("sk3", parallel3d::sk3),
    ];
    for (name, f) in thinnings {
        if let Ok(r) = f(img, s, steps, inhibit) {
            len_ok(r.len(), n, name);
        }
    }
    if let Ok(r) = parallel2d::zhang_wang(img, s, steps) {
        len_ok(r.len(), n, "zhang_wang");
    }
    if let Ok(r) = parallel2d::guo_hall(img, s, m.variant, steps) {
        len_ok(r.len(), n, "guo_hall");
    }

    if let Ok(r) = watershed::topological_watershed(grey, s, m.connectivity) {
        len_ok(r.len(), ng, "topological_watershed");
    }
    if let Ok(r) = watershed::watershed_lines(grey, &m.markers, s, m.connectivity) {
        len_ok(r.len(), ng, "watershed_lines");
    }
    if let Ok(r) = watershed::watershed_basins(grey, &m.markers, s, m.connectivity) {
        len_ok(r.len(), ng, "watershed_basins");
    }
    if let Ok(r) = grayscale::homotopic_thinning(grey, s, m.connectivity, condition, grey_steps) {
        len_ok(r.len(), ng, "homotopic_thinning");
    }
    if let Ok(r) = grayscale::homotopic_thickening(grey, s, m.connectivity, condition, grey_steps) {
        len_ok(r.len(), ng, "homotopic_thickening");
    }
    if let Ok(r) = grayscale::homotopic_kernel(grey, s, m.connectivity, condition) {
        len_ok(r.len(), ng, "homotopic_kernel");
    }
    if let Ok(r) = grayscale::lambda_kernel(grey, s, m.lambda, condition) {
        len_ok(r.len(), ng, "lambda_kernel");
    }

    let _ = io::write_pink(s, grey);
    if let Some(p) = priority {
        let _ = io::write_pink(s, p);
        let f: Vec<f32> = p.iter().map(|&v| f32::from_bits(v as u32)).collect();
        let _ = io::write_pink(s, &f);
        let d: Vec<f64> = p
            .iter()
            .map(|&v| f64::from_bits((v as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)))
            .collect();
        let _ = io::write_pink(s, &d);
    }
}

proptest! {
    #![proptest_config(cases(1000))]

    #[test]
    fn arbitrary_arguments_never_panic(m in messy()) {
        call_everything(&m);
    }

    #[test]
    fn read_pink_never_panics_on_any_bytes(bytes in vec(any::<u8>(), 0..200)) {
        if let Ok(image) = io::read_pink(&bytes) {
            check_pixel_count(&image);
        }
    }

    /// Plausible headers followed by arbitrary data: the reader goes past the
    /// header and decodes the pixels.
    #[test]
    fn read_pink_never_panics_on_headers(
        magic in select(vec!["P2", "P5", "P7", "P8", "PB", "P9", "PA", "PC", "PD", "P1", "Q5", "P"]),
        comment in prop_oneof![Just(String::new()), "#[ -~]{0,12}\n"],
        dims in vec(prop_oneof![0i64..5, Just(-1), Just(i64::MAX), Just(1 << 40)], 0..5),
        max_value in prop_oneof![Just("255".to_string()), Just("0".into()), Just("256".into()), "[ -~]{0,6}"],
        separator in select(vec!["\n", "\r\n", " ", "\0"]),
        body in prop_oneof![
            vec(any::<u8>(), 0..200),
            vec(select(b" \t\n0123456789+-.eEinfaxp()#\0".to_vec()), 0..200),
        ],
    ) {
        let dims: Vec<String> = dims.iter().map(|d| d.to_string()).collect();
        let mut bytes = format!(
            "{magic}{separator}{comment}{}{separator}{max_value}{separator}",
            dims.join(" ")
        )
        .into_bytes();
        bytes.extend_from_slice(&body);
        if let Ok(image) = io::read_pink(&bytes) {
            check_pixel_count(&image);
        }
    }
}

fn check_pixel_count(image: &io::PinkImage) {
    let n: usize = image.shape.iter().product();
    let len = match &image.pixels {
        Pixels::U8(v) => v.len(),
        Pixels::I32(v) => v.len(),
        Pixels::F32(v) => v.len(),
        Pixels::F64(v) => v.len(),
    };
    assert!(image.shape.len() == 2 || image.shape.len() == 3);
    assert_eq!(len, n, "read_pink: pixels for shape {:?}", image.shape);
}

// ---------------------------------------------------------------------------
// Topology of binary images.

proptest! {
    #![proptest_config(cases(400))]

    /// Simple points, topological numbers, point types and point classes
    /// agree with each other; removing a simple point keeps the topology;
    /// `topology` agrees with a brute-force count of the components.
    #[test]
    fn point_functions_agree(im in binary_2d_3d(), adj in adjacency(), pick in any::<u64>()) {
        let (s, img) = (&im.shape[..], &im.data[..]);
        let simple = digitopo::simple_points(img, s, adj).unwrap();
        let (t, tb) = numbers::topological_numbers(img, s, adj).unwrap();
        let types = numbers::point_types(img, s, adj).unwrap();
        prop_assert!(is_subset(&simple, img));
        for i in 0..img.len() {
            prop_assert_eq!(types[i] == 0, !img[i], "point_types: background at {}", i);
            if img[i] {
                prop_assert_eq!(simple[i], t[i] == 1 && tb[i] == 1, "simple vs (T, Tbar) at {}", i);
                prop_assert_eq!(simple[i], types[i] == 1, "simple vs point type at {}", i);
            }
        }
        let ends = numbers::end_points(img, s, adj).unwrap();
        let curves = numbers::curve_points(img, s, adj).unwrap();
        let junctions = numbers::junction_points(img, s, adj).unwrap();
        prop_assert!(is_subset(&ends, img) && is_subset(&curves, img) && is_subset(&junctions, img));
        for i in 0..img.len() {
            prop_assert!(!(ends[i] && junctions[i]) && !(ends[i] && curves[i]) && !(curves[i] && junctions[i]));
        }
        if s.len() == 3 {
            let classes = numbers::point_classes_3d(img, s).unwrap();
            for i in 0..img.len() {
                prop_assert_eq!(classes[i] == 0, !img[i]);
                prop_assert!(classes[i] <= 9);
            }
        }

        // topology against brute force.
        let topo = euler::topology(img, s, adj).unwrap();
        let (objects, enclosed) = brute_topology(img, s, adj);
        prop_assert_eq!(euler::euler_characteristic(img, s, adj).unwrap(), topo.3);
        prop_assert_eq!(topo.0, objects, "objects");
        if s.len() == 2 {
            prop_assert_eq!((topo.1, topo.2), (enclosed, 0), "holes");
            prop_assert_eq!(topo.3, topo.0 - topo.1, "Euler = objects - holes");
        } else {
            prop_assert_eq!(topo.2, enclosed, "cavities");
            prop_assert_eq!(topo.3, topo.0 - topo.1 + topo.2);
            prop_assert!(topo.1 >= 0, "tunnels");
        }

        // Removing one simple point keeps the topology.
        let candidates: Vec<usize> = (0..img.len()).filter(|&i| simple[i]).collect();
        if !candidates.is_empty() {
            let x = candidates[(pick % candidates.len() as u64) as usize];
            let mut less = img.to_vec();
            less[x] = false;
            prop_assert_eq!(euler::topology(&less, s, adj).unwrap(), topo, "removing {}", x);
        }
    }

    /// 4D simple points: a subset of the object, and the 2D, 3D and 4D
    /// simplicity tests of `Cube` take any configuration of their neighbours.
    #[test]
    fn simple_points_4d(im in binary(4, 1..=5), adj in adjacency(), configuration in any::<u128>()) {
        let simple = digitopo::simple_points(&im.data, &im.shape, adj).unwrap();
        prop_assert!(is_subset(&simple, &im.data));
        for dim in 2..=4 {
            let c = cube(dim);
            let _ = c.is_simple_for(configuration & c.full(), adj);
        }
    }

    /// The sequential skeletons are subsets of the object, keep the
    /// inhibited points and the topology; the ultimate one keeps no simple
    /// point that is not inhibited.
    #[test]
    fn sequential_skeletons_are_homotopic(
        (im, priority, inhibit) in binary_2d_3d().prop_flat_map(|im| {
            let n = im.data.len();
            (Just(im), opt_exact(any_priority(), n), opt_exact(any::<bool>(), n))
        }),
        adj in adjacency(),
    ) {
        let (s, img) = (&im.shape[..], &im.data[..]);
        let topo = euler::topology(img, s, adj).unwrap();
        let kept = |r: &[bool]| match &inhibit {
            Some(h) => (0..img.len()).all(|i| !(img[i] && h[i]) || r[i]),
            None => true,
        };
        let ultimate = skeleton::ultimate_skeleton(img, s, adj, priority.as_deref(), inhibit.as_deref()).unwrap();
        prop_assert!(is_subset(&ultimate, img));
        prop_assert!(kept(&ultimate), "ultimate: inhibited points kept");
        prop_assert_eq!(euler::topology(&ultimate, s, adj).unwrap(), topo, "ultimate: topology");
        let left = digitopo::simple_points(&ultimate, s, adj).unwrap();
        for i in 0..img.len() {
            prop_assert!(!left[i] || inhibit.as_ref().is_some_and(|h| h[i]), "ultimate: simple point {} left", i);
        }
        let curvilinear = skeleton::curvilinear_skeleton(img, s, adj, priority.as_deref(), inhibit.as_deref()).unwrap();
        prop_assert!(is_subset(&curvilinear, img));
        prop_assert!(kept(&curvilinear), "curvilinear: inhibited points kept");
        prop_assert_eq!(euler::topology(&curvilinear, s, adj).unwrap(), topo, "curvilinear: topology");
    }

    /// The parallel thinnings based on critical kernels (8-connected 2D or
    /// 26-connected 3D objects) are subsets that keep the inhibited points
    /// and the topology, after any number of steps; the classic 2D
    /// thinnings (no topology proof) are subsets.
    #[test]
    fn parallel_skeletons_are_homotopic(
        (im, inhibit) in binary_2d_3d().prop_flat_map(|im| {
            let n = im.data.len();
            (Just(im), opt_exact(any::<bool>(), n))
        }),
        steps in prop_oneof![Just(None), (0usize..4).prop_map(Some)],
        variant in 1u8..=3,
    ) {
        let (s, img) = (&im.shape[..], &im.data[..]);
        let large = Adjacency::Large;
        let topo = euler::topology(img, s, large).unwrap();
        let inhibit = inhibit.as_deref();
        let check = |name: &str, r: &[bool]| -> Result<(), TestCaseError> {
            prop_assert!(is_subset(r, img), "{}: subset", name);
            if let Some(h) = inhibit {
                for i in 0..img.len() {
                    prop_assert!(!(img[i] && h[i]) || r[i], "{}: inhibited point {} removed", name, i);
                }
            }
            prop_assert_eq!(euler::topology(r, s, large).unwrap(), topo, "{}: topology", name);
            Ok(())
        };
        for kind in [ParallelShape::Ultimate, ParallelShape::Curvilinear, ParallelShape::Surface] {
            for symmetric in [true, false] {
                match skeleton::parallel_skeleton(img, s, kind, symmetric, steps, inhibit) {
                    Ok(r) => check(&format!("parallel_skeleton({kind:?}, {symmetric})"), &r)?,
                    Err(digitopo::Error::NotProvided(_)) => {}
                    Err(e) => prop_assert!(false, "parallel_skeleton({:?}, {}): {}", kind, symmetric, e),
                }
            }
        }
        type Thinning = fn(&[bool], &[usize], Option<usize>, Option<&[bool]>) -> digitopo::Result<Vec<bool>>;
        let thinnings: Vec<(&str, Thinning)> = if s.len() == 2 {
            vec![("mk2", parallel2d::mk2), ("nk2b", parallel2d::nk2b), ("ck2", parallel2d::ck2)]
        } else {
            vec![
                ("mk3", parallel3d::mk3),
                ("amk3", parallel3d::amk3),
                ("ck3a", parallel3d::ck3a),
                ("ack3a", parallel3d::ack3a),
                ("sk3", parallel3d::sk3),
            ]
        };
        for (name, f) in thinnings {
            check(name, &f(img, s, steps, inhibit).unwrap())?;
        }
        if s.len() == 2 {
            let r = parallel2d::zhang_wang(img, s, steps).unwrap();
            prop_assert!(is_subset(&r, img), "zhang_wang: subset");
            let r = parallel2d::guo_hall(img, s, variant, steps).unwrap();
            prop_assert!(is_subset(&r, img), "guo_hall: subset");
        }
    }

    /// Distance maps: 0 exactly on the background, and the brute-force
    /// distance to the background of the framed image.
    #[test]
    fn distance_maps_match_brute_force(im in binary_2d_3d()) {
        let (s, img) = (&im.shape[..], &im.data[..]);
        let squared = distance::squared_distance(img, s).unwrap();
        let reference = brute_distance(img, s, |d| d.iter().map(|x| x * x).sum());
        prop_assert_eq!(&squared, &reference, "squared_distance");
        let max = |d: &[i64]| *d.iter().max().unwrap();
        let sum = |d: &[i64]| d.iter().sum::<i64>();
        let kinds: Vec<(DistanceKind, Metric)> = if s.len() == 2 {
            vec![
                (DistanceKind::SquaredEuclidean, Box::new(|d: &[i64]| d.iter().map(|x| x * x).sum())),
                (DistanceKind::D4, Box::new(sum)),
                (DistanceKind::D8, Box::new(max)),
                (DistanceKind::Chamfer, Box::new(|d: &[i64]| {
                    let (a, b) = (d[0].max(d[1]), d[0].min(d[1]));
                    5 * (a - b) + 7 * b
                })),
            ]
        } else {
            vec![
                (DistanceKind::SquaredEuclidean, Box::new(|d: &[i64]| d.iter().map(|x| x * x).sum())),
                (DistanceKind::D6, Box::new(sum)),
                (DistanceKind::D26, Box::new(max)),
                (DistanceKind::D18, Box::new(move |d: &[i64]| max(d).max((sum(d) + 1) / 2))),
            ]
        };
        for (kind, metric) in kinds {
            let map = distance::distance_map(img, s, kind).unwrap();
            prop_assert_eq!(map.len(), img.len());
            for i in 0..img.len() {
                prop_assert_eq!(map[i] == 0, !img[i], "{:?}: zero exactly on the background at {}", kind, i);
            }
            let reference: Vec<i32> = brute_distance(img, s, metric).iter().map(|&v| v as i32).collect();
            prop_assert_eq!(&map, &reference, "{:?}", kind);
        }
        for kind in [DistanceKind::Chamfer, DistanceKind::D4, DistanceKind::D8, DistanceKind::D6, DistanceKind::D18, DistanceKind::D26] {
            let r = distance::distance_map(img, s, kind);
            let defined = matches!((s.len(), kind), (2, DistanceKind::Chamfer | DistanceKind::D4 | DistanceKind::D8) | (3, DistanceKind::D6 | DistanceKind::D18 | DistanceKind::D26));
            prop_assert_eq!(r.is_ok(), defined, "{:?} in {}D", kind, s.len());
        }
    }

    /// `branches` labels every point of the skeleton (0 exactly outside it),
    /// and its branches are consistent: offsets, kinds, lengths, labels.
    #[test]
    fn branches_label_every_point(
        im in binary_2d_3d(),
        adj in adjacency(),
        thin in any::<bool>(),
        spacing in vec(0.1f64..10.0, 3),
    ) {
        let s = &im.shape[..];
        let skel = if thin {
            skeleton::curvilinear_skeleton(&im.data, s, adj, None, None).unwrap()
        } else {
            im.data.clone()
        };
        let b = measure::branches(&skel, s, adj, &spacing[..s.len()]).unwrap();
        prop_assert_eq!(b.labels.len(), skel.len());
        prop_assert_eq!(b.offsets.len(), b.kinds.len() + 1);
        prop_assert_eq!(b.lengths.len(), b.kinds.len());
        prop_assert_eq!(b.offsets[0], 0);
        prop_assert_eq!(*b.offsets.last().unwrap() as usize, b.points.len());
        prop_assert!(b.offsets.windows(2).all(|w| w[0] < w[1]), "branches are not empty");
        prop_assert!(b.lengths.iter().all(|l| l.is_finite() && *l >= 0.0));
        prop_assert!(b.points.iter().all(|&p| (p as usize) < skel.len() && skel[p as usize]));
        for i in 0..skel.len() {
            let label = b.labels[i];
            prop_assert_eq!(label != 0, skel[i], "label of {}", i);
            if label > 0 {
                let k = label as usize - 1;
                prop_assert!(k < b.len(), "label {} of {}", label, i);
                prop_assert!(b.path(k).contains(&(i as u32)), "point {} in its branch {}", i, k);
            } else {
                prop_assert!(label >= -1, "label {} of {}", label, i);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Grey-level operators.

fn section(image: &[u8], k: u8) -> Vec<bool> {
    image.iter().map(|&v| v >= k).collect()
}

/// The sections {v >= k} of `a` and `b` have the same topology for every k.
fn same_sections(a: &[u8], b: &[u8], shape: &[usize], adjacency: Adjacency) -> Result<(), String> {
    let mut levels: Vec<u8> = a.iter().chain(b).copied().filter(|&v| v > 0).collect();
    levels.sort_unstable();
    levels.dedup();
    for k in levels {
        let (ta, tb) = (
            euler::topology(&section(a, k), shape, adjacency).unwrap(),
            euler::topology(&section(b, k), shape, adjacency).unwrap(),
        );
        if ta != tb {
            return Err(format!("section >= {k}: {ta:?} before, {tb:?} after"));
        }
    }
    Ok(())
}

/// Adjacency of the sections for a connectivity of the minima.
fn section_adjacency(connectivity: u32) -> Adjacency {
    match connectivity {
        4 | 6 => Adjacency::Large,
        _ => Adjacency::Small,
    }
}

fn grey_connectivity(dim: usize) -> impl Strategy<Value = u32> {
    if dim == 2 {
        select(vec![4u32, 8])
    } else {
        select(vec![6u32, 26])
    }
}

const LEVELS: [u8; 6] = [0, 40, 41, 128, 200, 255];

proptest! {
    #![proptest_config(cases(400))]

    /// Homotopic thinning, thickening and kernel move every point in the
    /// right direction, within the condition, never on the border, and keep
    /// the topology of every section.
    #[test]
    fn grey_homotopic_operators(
        (im, connectivity, condition) in grey_2d_3d(LEVELS.to_vec()).prop_flat_map(|im| {
            let n = im.data.len();
            let dim = im.shape.len();
            (Just(im), grey_connectivity(dim), opt_exact(select(LEVELS.to_vec()), n))
        }),
        steps in prop_oneof![Just(None), (0u64..4).prop_map(Some)],
    ) {
        let (s, img) = (&im.shape[..], &im.data[..]);
        let adj = section_adjacency(connectivity);
        let cond = condition.as_deref();
        let low = |i: usize| cond.map_or(0, |c| c[i]);
        let high = |i: usize| cond.map_or(255, |c| c[i]);
        let thin = grayscale::homotopic_thinning(img, s, connectivity, cond, steps).unwrap();
        let thick = grayscale::homotopic_thickening(img, s, connectivity, cond, steps).unwrap();
        let kernel = grayscale::homotopic_kernel(img, s, connectivity, cond).unwrap();
        for (name, out, lowers) in [("thinning", &thin, true), ("thickening", &thick, false), ("kernel", &kernel, true)] {
            prop_assert_eq!(out.len(), img.len());
            for i in 0..img.len() {
                if lowers {
                    prop_assert!(out[i] <= img[i] && out[i] >= img[i].min(low(i)), "{}: value at {}", name, i);
                } else {
                    prop_assert!(out[i] >= img[i] && out[i] <= img[i].max(high(i)), "{}: value at {}", name, i);
                }
                if on_border(i, s) {
                    prop_assert_eq!(out[i], img[i], "{}: border point {} modified", name, i);
                }
            }
            if let Err(e) = same_sections(img, out, s, adj) {
                prop_assert!(false, "{} (connectivity {}): {}", name, connectivity, e);
            }
        }
    }

    /// On a binary 0/255 image with a binary condition, the homotopic
    /// operators give a binary image whose object has the topology of the
    /// original one.
    #[test]
    fn grey_binary_homotopy(
        (im, connectivity, condition) in grey_2d_3d(vec![0, 255]).prop_flat_map(|im| {
            let n = im.data.len();
            let dim = im.shape.len();
            (Just(im), grey_connectivity(dim), opt_exact(select(vec![0u8, 255]), n))
        }),
    ) {
        let (s, img) = (&im.shape[..], &im.data[..]);
        let adj = section_adjacency(connectivity);
        let cond = condition.as_deref();
        let object = section(img, 255);
        let topo = euler::topology(&object, s, adj).unwrap();
        for (name, out) in [
            ("thinning", grayscale::homotopic_thinning(img, s, connectivity, cond, None).unwrap()),
            ("thickening", grayscale::homotopic_thickening(img, s, connectivity, cond, None).unwrap()),
            ("kernel", grayscale::homotopic_kernel(img, s, connectivity, cond).unwrap()),
        ] {
            prop_assert!(out.iter().all(|&v| v == 0 || v == 255), "{}: binary", name);
            prop_assert_eq!(euler::topology(&section(&out, 255), s, adj).unwrap(), topo, "{}: topology", name);
        }
    }

    /// The lambda-kernel lowers the image and leaves its border alone.
    #[test]
    fn lambda_kernel_lowers(
        (im, condition) in grey_2d_3d(LEVELS.to_vec())
            .prop_filter("2D", |g| g.shape.len() == 2)
            .prop_flat_map(|im| {
                let n = im.data.len();
                (Just(im), opt_exact(any::<u8>(), n))
            }),
        lambda in any::<u8>(),
    ) {
        let (s, img) = (&im.shape[..], &im.data[..]);
        let out = grayscale::lambda_kernel(img, s, lambda, condition.as_deref()).unwrap();
        prop_assert_eq!(out.len(), img.len());
        for i in 0..img.len() {
            prop_assert!(out[i] <= img[i], "value at {}", i);
            if on_border(i, s) {
                prop_assert_eq!(out[i], img[i], "border point {} modified", i);
            }
        }
    }

    /// The topological watershed lowers the image, keeps the number of
    /// components of every lower section {v < k} (connectivity of the
    /// minima), and is idempotent. The watershed lines avoid the markers.
    #[test]
    fn watershed_invariants(
        (im, connectivity, markers) in grey_2d_3d(LEVELS.to_vec()).prop_flat_map(|im| {
            let n = im.data.len();
            let c = if im.shape.len() == 2 { vec![4u32, 8] } else { vec![6u32, 18, 26] };
            (Just(im), select(c), vec(prop::bool::weighted(0.1), n))
        }),
    ) {
        let (s, img) = (&im.shape[..], &im.data[..]);
        let out = watershed::topological_watershed(img, s, connectivity).unwrap();
        prop_assert_eq!(out.len(), img.len());
        prop_assert!(out.iter().zip(img).all(|(o, i)| o <= i), "watershed: at most the input");
        let offs = connectivity_offsets(s.len(), connectivity);
        let mut levels: Vec<u8> = img.to_vec();
        levels.sort_unstable();
        levels.dedup();
        for &k in levels.iter().skip(1) {
            let below = |v: &[u8]| components(&v.iter().map(|&x| x < k).collect::<Vec<_>>(), s, &offs);
            prop_assert_eq!(below(&out), below(img), "components of the section < {}", k);
        }
        let again = watershed::topological_watershed(&out, s, connectivity).unwrap();
        prop_assert_eq!(&again, &out, "watershed: idempotent");

        let lines = watershed::watershed_lines(img, &markers, s, connectivity);
        if !markers.contains(&true) {
            // Refused: "markers must contain at least one point".
            prop_assert!(lines.is_err());
            return Ok(());
        }
        let lines = lines.unwrap();
        prop_assert_eq!(lines.len(), img.len());
        for i in 0..img.len() {
            prop_assert!(!(lines[i] && markers[i]), "watershed line on marker {}", i);
        }
        // Basins: every marker in a basin, basins numbered 1..=count, and the
        // lines of watershed_lines when no point outside the markers is at 0.
        let basins = watershed::watershed_basins(img, &markers, s, connectivity).unwrap();
        prop_assert_eq!(basins.len(), img.len());
        let count = basins.iter().copied().max().unwrap_or(0);
        let mut seen = vec![false; count as usize + 1];
        for i in 0..img.len() {
            prop_assert!(!markers[i] || basins[i] > 0, "marker {} outside the basins", i);
            seen[basins[i] as usize] = true;
        }
        prop_assert!(seen[1..].iter().all(|&b| b), "basins not numbered 1..={}", count);
        if (0..img.len()).all(|i| markers[i] || img[i] > 0) {
            for i in 0..img.len() {
                prop_assert_eq!(basins[i] == 0, lines[i], "basins and lines differ at {}", i);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pink files.

fn pink_shape() -> impl Strategy<Value = Vec<usize>> {
    prop_oneof![vec(1usize..=8, 2), vec(1usize..=8, 3)]
}

fn sized<T: Arbitrary + std::fmt::Debug + Clone>() -> impl Strategy<Value = (Vec<usize>, Vec<T>)> {
    pink_shape().prop_flat_map(|shape| {
        let n: usize = shape.iter().product();
        (Just(shape), vec(any::<T>(), n))
    })
}

proptest! {
    #![proptest_config(cases(300))]

    /// `write_pink` then `read_pink` gives back the shape and the values
    /// (bit for bit for the floats, NaN payloads included).
    #[test]
    fn pink_round_trip(
        (s8, v8) in sized::<u8>(),
        (s32, v32) in sized::<i32>(),
        (sf, vf) in sized::<u32>(),
        (sd, vd) in sized::<u64>(),
    ) {
        let r = io::read_pink(&io::write_pink(&s8, &v8).unwrap()).unwrap();
        prop_assert_eq!(&r.shape, &s8);
        prop_assert_eq!(r.pixels, Pixels::U8(v8));

        let r = io::read_pink(&io::write_pink(&s32, &v32).unwrap()).unwrap();
        prop_assert_eq!(&r.shape, &s32);
        prop_assert_eq!(r.pixels, Pixels::I32(v32));

        let floats: Vec<f32> = vf.iter().map(|&b| f32::from_bits(b)).collect();
        let r = io::read_pink(&io::write_pink(&sf, &floats).unwrap()).unwrap();
        prop_assert_eq!(&r.shape, &sf);
        match r.pixels {
            Pixels::F32(v) => prop_assert_eq!(v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), vf),
            other => prop_assert!(false, "f32 read as {:?}", other),
        }

        let doubles: Vec<f64> = vd.iter().map(|&b| f64::from_bits(b)).collect();
        let r = io::read_pink(&io::write_pink(&sd, &doubles).unwrap()).unwrap();
        prop_assert_eq!(&r.shape, &sd);
        match r.pixels {
            Pixels::F64(v) => prop_assert_eq!(v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), vd),
            other => prop_assert!(false, "f64 read as {:?}", other),
        }
    }

    /// `write_pink` refuses the shapes and lengths it cannot write.
    #[test]
    fn write_pink_refuses_bad_arguments(shape in any_shape(), len in 0usize..70) {
        let values = vec![7u8; len];
        let valid = (shape.len() == 2 || shape.len() == 3)
            && shape.iter().all(|&n| n > 0)
            && product(&shape) == Some(len);
        prop_assert_eq!(io::write_pink(&shape, &values).is_ok(), valid, "shape {:?}, {} values", shape, len);
    }
}

// ---------------------------------------------------------------------------
// Known bugs (see the reasons): run with `cargo test --release -- --ignored`.

/// `Cube::is_simple_for` reads a table in 2D: a configuration with a bit
/// above the 8 neighbours indexes past its end.
#[test]
fn cube_is_simple_for_takes_any_configuration() {
    for dim in 2..=4 {
        for configuration in [256u128, 1 << 80, u128::MAX] {
            for adjacency in [Adjacency::Large, Adjacency::Small] {
                let _ = cube(dim).is_simple_for(configuration, adjacency);
            }
        }
    }
}

/// `curvilinear_skeleton` computes Pink's key `factor * priority + d` in
/// `i32` (factor 10 in 2D, 30 in 3D): it overflows for a priority above
/// about `i32::MAX / factor` (or below `i32::MIN / factor`). With overflow
/// checks (debug builds, cargo-fuzz) it panics; in release it wraps, and
/// the points leave the queue in a wrapped order.
#[test]
fn curvilinear_skeleton_takes_any_priority() {
    for adjacency in [Adjacency::Large, Adjacency::Small] {
        for priority in [i32::MAX, i32::MIN, 214_748_365, 71_582_789] {
            let _ = skeleton::curvilinear_skeleton(
                &[true],
                &[1, 1],
                adjacency,
                Some(&[priority]),
                None,
            );
            let _ = skeleton::curvilinear_skeleton(
                &[true],
                &[1, 1, 1],
                adjacency,
                Some(&[priority]),
                None,
            );
        }
    }
}

/// `check_image` (src/error.rs) computes the size of the framed image with
/// `n + 4` unchecked: for an axis above `usize::MAX - 4` the addition
/// overflows. With overflow checks it panics; in release it wraps and the
/// call is refused anyway (the image cannot have `usize::MAX` points).
#[test]
fn huge_axes_are_refused() {
    for n in [usize::MAX, usize::MAX - 3] {
        assert!(digitopo::simple_points(&[], &[1, n], Adjacency::Large).is_err());
        assert!(euler::topology(&[], &[n, 1], Adjacency::Large).is_err());
        assert!(watershed::topological_watershed(&[], &[1, 1, n], 6).is_err());
    }
}
