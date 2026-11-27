// SPDX-License-Identifier: CECILL-2.1
// Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).

//! digitopo: digital topology operators for binary images.
//!
//! Images are row-major arrays (C order, as NumPy) of `bool`, with their
//! shape. Points outside the image belong to the background. The object uses
//! the large adjacency (8, 26, 80) or the small one (4, 6, 8, see
//! [`Adjacency`]); the background uses the other one.
//!
//! * [`cube`]: simplicity test of Couprie and Bertrand (2009), 2D to 4D.
//! * [`numbers`]: topological numbers and point classes (2D, 3D).
//! * [`euler`]: Euler characteristic and Betti numbers.
//! * [`distance`]: exact squared Euclidean distance, and pink26's distance maps.
//! * [`skeleton`]: ultimate and curvilinear homotopic skeletons (2D, 3D).
//! * [`watershed`]: topological watershed and watershed lines (2D, 3D).
//! * [`grayscale`]: homotopic thinning, thickening and kernels of grayscale images (2D, 3D).
//! * [`io`]: Pink's PGM format, read and written as pink26 does.

pub mod cube;
pub mod distance;
pub mod error;
pub mod euler;
pub mod grayscale;
pub(crate) mod grid;
pub mod io;
pub mod measure;
pub mod numbers;
pub mod parallel2d;
pub mod parallel3d;
pub(crate) mod pink_rbt;
pub(crate) mod queue;
pub mod skeleton;
pub mod watershed;

#[cfg(feature = "python")]
mod python;

pub use error::{Error, Result};

/// What the verification package (`verify/`, unpublished) compares with
/// Pink's C functions: the topological numbers and simplicity tests that
/// replaced them. Not part of the API.
#[doc(hidden)]
pub mod verification {
    pub use crate::grid::cube_bit;
    pub use crate::numbers::{Neighbourhood, PinkMasks, pink_masks};
}

/// Adjacency of the object; the background uses the other one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Adjacency {
    // The discriminants index the tables of `numbers`.
    /// Points touching by a face, an edge or a corner: 8 (2D), 26 (3D), 80 (4D).
    Large = 0,
    /// Points sharing a face: 4 (2D), 6 (3D), 8 (4D).
    Small = 1,
}

impl Adjacency {
    /// Adjacency of a connectivity number in dimension `dim`, if it is supported.
    pub fn from_connectivity(dim: usize, connectivity: u32) -> Option<Self> {
        match (dim, connectivity) {
            (2, 8) | (3, 26) | (4, 80) => Some(Adjacency::Large),
            (2, 4) | (3, 6) | (4, 8) => Some(Adjacency::Small),
            _ => None,
        }
    }

    /// The other adjacency.
    pub fn complement(self) -> Self {
        match self {
            Adjacency::Large => Adjacency::Small,
            Adjacency::Small => Adjacency::Large,
        }
    }
}

/// Mask of the simple points of a binary image of dimension 2, 3 or 4.
pub fn simple_points(image: &[bool], shape: &[usize], adjacency: Adjacency) -> Result<Vec<bool>> {
    error::check_image(image.len(), shape, 2..=4, "2D, 3D or 4D")?;
    let cube = cube::Cube::new(shape.len());
    let neighbourhood = (shape.len() == 3).then(|| numbers::Neighbourhood::new(3));
    let padded = grid::Padded::new(image, shape);
    let offsets = padded.offsets();
    Ok(padded.map(|x| {
        padded.data[x]
            && match (shape.len(), &neighbourhood) {
                (3, Some(n)) => {
                    n.is_simple(grid::configuration32(&padded.data, x, &offsets), adjacency)
                }
                (2, _) => cube.is_simple_for(
                    grid::configuration32(&padded.data, x, &offsets) as u128,
                    adjacency,
                ),
                _ => cube.is_simple_for(grid::configuration(&padded.data, x, &offsets), adjacency),
            }
    }))
}
