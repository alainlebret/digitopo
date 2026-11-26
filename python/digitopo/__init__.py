# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
"""Digital topology operators for binary images, implemented in Rust.

Arrays are 2D ``(rows, columns)``, 3D ``(depth, rows, columns)`` or 4D.
Any nonzero value is an object point; points outside the array belong to
the background. The object uses the largest adjacency (8 in 2D, 26 in 3D,
80 in 4D) and the background the smallest one (4, 6, 8).

The simplicity test is Theorem 15 of M. Couprie and G. Bertrand, "New
characterizations of simple points in 2D, 3D and 4D discrete spaces",
IEEE TPAMI 31(4):637-648, 2009.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from digitopo import _core

__all__ = ["simple_points", "thin", "euler_characteristic"]
__version__ = "0.0.1"


def _mask(name: str, value: ArrayLike) -> np.ndarray:
    array = np.ascontiguousarray(np.asarray(value) != 0)
    if array.ndim not in (2, 3, 4):
        raise ValueError(f"{name} must be a 2D, 3D or 4D array, got {array.ndim}D")
    return array


def simple_points(mask: ArrayLike) -> np.ndarray:
    """Return the boolean mask of the simple points of ``mask``.

    A point is simple when removing it alone changes neither the number of
    objects, nor the number of holes (2D), tunnels or cavities (3D).
    """
    return _core.simple_points(_mask("mask", mask))


def thin(mask: ArrayLike, keep: ArrayLike | None = None) -> np.ndarray:
    """Remove simple points one at a time until none is left.

    The result has the topology of ``mask``. Points set in ``keep`` are never
    removed. The scan is sequential, in raster order, so the result leans in
    that direction. Without ``keep``, an object without holes shrinks to a
    single point.
    """
    image = _mask("mask", mask)
    if keep is not None:
        keep = _mask("keep", keep)
        if keep.shape != image.shape:
            raise ValueError("keep must have the shape of mask")
    return _core.thin(image, keep)


def euler_characteristic(mask: ArrayLike) -> int:
    """Return the Euler characteristic of the union of the closed pixels.

    In 2D: objects - holes. In 3D: objects - tunnels + cavities.
    """
    return _core.euler_characteristic(_mask("mask", mask))
