// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! Errors of the public Rust API.
//!
//! Every public function checks its arguments and returns an [`Error`]
//! instead of panicking. The remaining panics in the crate guard internal
//! invariants that no input can break.

use std::fmt;

/// Why a call was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The image has a dimension that the operator does not handle.
    Dimension {
        expected: &'static str,
        found: usize,
    },
    /// The connectivity is not defined for this dimension, or not handled by the operator.
    Connectivity { connectivity: u32, dim: usize },
    /// An array does not have the number of points of the shape.
    Shape {
        name: &'static str,
        expected: usize,
        found: usize,
    },
    /// The image, with its frame of 2 points on every side, has more points
    /// than the indices of the operators can address. `points` counts the
    /// framed image (`usize::MAX` when that count overflows).
    TooLarge { points: usize, limit: usize },
    /// Another argument is out of its domain.
    Argument(String),
    /// The combination of options is not provided (see the operator).
    NotProvided(String),
    /// A result does not fit in its type.
    Overflow(String),
}

/// Result of the public functions.
pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Dimension { expected, found } => {
                write!(f, "expected a {expected} image, got {found}D")
            }
            Error::Connectivity { connectivity, dim } => {
                write!(
                    f,
                    "connectivity {connectivity} is not defined for a {dim}D image here"
                )
            }
            Error::Shape {
                name,
                expected,
                found,
            } => write!(
                f,
                "{name} has {found} points, expected {expected} (the shape of the image)"
            ),
            Error::TooLarge { points, limit } => {
                write!(
                    f,
                    "image has {points} points with its frame of 2 points on every side, \
                     at most {limit} are supported"
                )
            }
            Error::Argument(message) | Error::NotProvided(message) | Error::Overflow(message) => {
                f.write_str(message)
            }
        }
    }
}

impl std::error::Error for Error {}

/// Largest number of points of an image: the operators that store point
/// indices in `u32` (queues, trees, branch paths) need them below `u32::MAX`.
pub const MAX_POINTS: usize = u32::MAX as usize - 1;

/// Checks that `shape` has a dimension in `dims` and `len` points, and at
/// most [`MAX_POINTS`] points.
pub(crate) fn check_image(
    len: usize,
    shape: &[usize],
    dims: std::ops::RangeInclusive<usize>,
    expected: &'static str,
) -> Result<()> {
    if !dims.contains(&shape.len()) {
        return Err(Error::Dimension {
            expected,
            found: shape.len(),
        });
    }
    // The frame of up to 2 points on every side must fit too: the limit
    // applies to the framed image, and so does the reported count.
    let framed = shape
        .iter()
        .try_fold(1usize, |acc, &n| {
            n.checked_add(4).and_then(|m| acc.checked_mul(m))
        })
        .unwrap_or(usize::MAX);
    if framed > MAX_POINTS {
        return Err(Error::TooLarge {
            points: framed,
            limit: MAX_POINTS,
        });
    }
    // The framed count fits, so the plain count cannot overflow.
    let points: usize = shape.iter().product();
    if len != points {
        return Err(Error::Shape {
            name: "image",
            expected: points,
            found: len,
        });
    }
    Ok(())
}

/// Checks that an optional array (priority, inhibit, condition, markers)
/// has one value per point.
pub(crate) fn check_same<T>(name: &'static str, values: Option<&[T]>, points: usize) -> Result<()> {
    match values {
        Some(v) if v.len() != points => Err(Error::Shape {
            name,
            expected: points,
            found: v.len(),
        }),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Adjacency;
    use crate::skeleton::ParallelShape;

    #[test]
    fn public_functions_refuse_bad_arguments() {
        let image = vec![false; 20];
        let gray = vec![0u8; 20];
        let five_d = vec![false; 32];
        let large = Adjacency::Large;
        assert!(matches!(
            crate::simple_points(&five_d, &[2, 2, 2, 2, 2], large),
            Err(Error::Dimension { .. })
        ));
        assert!(matches!(
            crate::numbers::point_types(&image, &[4, 4], large),
            Err(Error::Shape { .. })
        ));
        assert!(crate::numbers::point_classes_3d(&image, &[4, 5]).is_err());
        assert!(crate::euler::topology(&image, &[20], large).is_err());
        assert!(matches!(
            crate::skeleton::ultimate_skeleton(&image, &[4, 5], large, Some(&[0; 3]), None),
            Err(Error::Shape {
                name: "priority",
                ..
            })
        ));
        assert!(matches!(
            crate::skeleton::parallel_skeleton(
                &image,
                &[4, 5],
                ParallelShape::Surface,
                true,
                None,
                None
            ),
            Err(Error::NotProvided(_))
        ));
        assert!(matches!(
            crate::watershed::topological_watershed(&gray, &[4, 5], 6),
            Err(Error::Connectivity { .. })
        ));
        assert!(crate::watershed::watershed_lines(&gray, &image, &[4, 5], 4).is_err());
        assert!(crate::grayscale::homotopic_kernel(&gray, &[4, 5], 26, None).is_err());
        assert!(crate::grayscale::lambda_kernel(&gray, &[2, 2, 5], 1, None).is_err());
        assert!(crate::parallel2d::guo_hall(&image, &[4, 5], 4, None).is_err());
        assert!(crate::measure::branches(&image, &[4, 5], large, &[1.0, 0.0]).is_err());
        assert!(
            crate::distance::distance_map(&image, &[4, 5], crate::distance::DistanceKind::D6)
                .is_err()
        );
        // A shape whose size overflows usize is refused, not wrapped.
        assert!(matches!(
            crate::simple_points(&image, &[usize::MAX, 2], large),
            Err(Error::TooLarge { .. })
        ));
    }

    #[test]
    fn empty_images_give_empty_results() {
        let large = Adjacency::Large;
        assert!(
            crate::simple_points(&[], &[0, 5], large)
                .unwrap()
                .is_empty()
        );
        assert!(
            crate::numbers::point_types(&[], &[3, 0, 2], large)
                .unwrap()
                .is_empty()
        );
        assert!(
            crate::skeleton::ultimate_skeleton(&[], &[0, 4], large, None, None)
                .unwrap()
                .is_empty()
        );
        assert!(
            crate::watershed::topological_watershed(&[], &[0, 3], 4)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            crate::euler::topology(&[], &[0, 3], large).unwrap(),
            (0, 0, 0, 0)
        );
    }
}
