# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
"""Digital topology operators for binary images, implemented in Rust.

The public API follows pink26 (same modules, functions and parameters), so
that code written for one runs with the other:

* :mod:`digitopo.topology`: topological numbers, simple points, point
  classes, end, curve and junction points, Euler characteristic, topology;
* :mod:`digitopo.distance`: distance maps of binary images;
* :mod:`digitopo.io`: reading and writing images in the Pink PGM format;
* :mod:`digitopo.skeleton`: homotopic skeletons and parallel thinnings;
* :mod:`digitopo.watershed`: topological watershed and watershed lines;
* :mod:`digitopo.grayscale`: homotopic thinning, thickening and kernels of
  grayscale images;
* :mod:`digitopo.evaluation`: topological evaluation of a segmentation;
* :mod:`digitopo.measure`: branches of a skeleton and their lengths;
* :mod:`digitopo.interop`: conversions to and from the conventions of
  scikit-image (connectivity, grey levels).

Arrays are 2D ``(rows, columns)`` or 3D ``(depth, rows, columns)`` (4D for
:func:`digitopo.topology.simple_points`). Any nonzero value is an object
point; the outside of the array is background. The connectivity of the
object is mandatory: 4 or 8 in 2D, 6 or 26 in 3D (8 or 80 in 4D); the
background uses the complementary one. :func:`digitopo.connectivity`
converts a connectivity of scikit-image (1 to ``ndim``) into this number.
"""

from digitopo import (
    distance,
    evaluation,
    grayscale,
    interop,
    io,
    measure,
    skeleton,
    topology,
    watershed,
)
from digitopo._checks import DigitopoError
from digitopo._core import __version__
from digitopo.interop import connectivity, skimage_connectivity

__all__ = [
    "DigitopoError",
    "__version__",
    "connectivity",
    "distance",
    "evaluation",
    "grayscale",
    "interop",
    "io",
    "measure",
    "skeleton",
    "skimage_connectivity",
    "topology",
    "watershed",
]
