# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
"""Topological watershed of grey-level images (2D and 3D).

The functions, parameters and results are those of ``pink26.watershed``.

Think of a grey-level image as a relief: dark points are low, bright points
are high. The *lower section* at level ``k`` is the set of the points below
``k``; its connected components are the *lakes* at level ``k``. The
topological watershed lowers the image as much as possible without ever
merging two lakes, creating one or making one disappear, at any level. The
minima then fill their basins, and what is left between the basins are thin
crest lines, at the level of the passes between the minima.

``connectivity`` is the adjacency of the lakes, the basins and the minima: 4
or 8 in 2D, 6, 18 or 26 in 3D. The image has no frame: a minimum that
touches the side of the image is a minimum like any other.

References
----------
M. Couprie, G. Bertrand, "Topological gray-scale watershed transformation",
Proc. SPIE Vision Geometry VI, vol. 3168, 1997, pp. 136-146.

G. Bertrand, "On topological watersheds", Journal of Mathematical Imaging
and Vision 22(2-3), 2005, pp. 217-230.

M. Couprie, L. Najman, G. Bertrand, "Quasi-linear algorithms for the
topological watershed", Journal of Mathematical Imaging and Vision 22(2-3),
2005, pp. 231-249.
"""

from __future__ import annotations

import operator

import numpy as np
from numpy.typing import ArrayLike

from digitopo import _core
from digitopo._checks import DigitopoError

__all__ = ["topological_watershed", "watershed_lines"]

_CONNECTIVITIES = {2: (4, 8), 3: (6, 18, 26)}
_MAX_POINTS = 1 << 25  # pink26's limit


def _prepare_image(image: ArrayLike, connectivity: int) -> tuple[np.ndarray, int]:
    array = np.asarray(image)
    if array.dtype != np.uint8:
        raise TypeError(f"unsupported dtype {array.dtype}: expected uint8")
    if array.ndim not in (2, 3):
        raise ValueError(f"expected a 2D or 3D array, got {array.ndim}D")
    try:
        connectivity = operator.index(connectivity)
    except TypeError:
        raise TypeError(
            f"connectivity must be an integer, got {type(connectivity).__name__}"
        ) from None
    if connectivity not in _CONNECTIVITIES[array.ndim]:
        allowed = ", ".join(map(str, _CONNECTIVITIES[array.ndim]))
        raise ValueError(
            f"connectivity {connectivity} is not accepted for a {array.ndim}D image: use {allowed}"
        )
    if array.size > _MAX_POINTS:
        raise DigitopoError(f"image has {array.size} points, at most {_MAX_POINTS} are supported")
    return np.ascontiguousarray(array), connectivity


def topological_watershed(image: ArrayLike, connectivity: int) -> np.ndarray:
    """Lower a grey-level image to its topological watershed.

    Lowers W-destructible points until none is left. The result is a new
    ``uint8`` array, at most ``image`` at every point, with the same number
    of lakes at every level, the same minima and the same level of passes.
    On a plateau, the place of a crest line depends on the order in which
    the points are visited (Pink's order).

    Parameters
    ----------
    image : array_like
        2D or 3D ``uint8`` array (any other dtype raises ``TypeError``).
    connectivity : int
        Connectivity of the minima and basins: 4 or 8 in 2D, 6, 18 or 26 in 3D.

    Returns
    -------
    numpy.ndarray
        New ``uint8`` array with the shape of ``image``.

    Examples
    --------
    >>> import numpy as np, digitopo
    >>> image = np.array([[0, 50, 100, 200, 100, 50, 0],
    ...                   [0, 50, 100, 200, 100, 50, 0]], dtype=np.uint8)
    >>> digitopo.watershed.topological_watershed(image, 4)
    array([[  0,   0,   0, 200,   0,   0,   0],
           [  0,   0,   0, 200,   0,   0,   0]], dtype=uint8)
    """
    array, connectivity = _prepare_image(image, connectivity)
    return _core._topological_watershed(array, connectivity)


def watershed_lines(image: ArrayLike, markers: ArrayLike, connectivity: int) -> np.ndarray:
    """Watershed lines of a grey-level image, from markers.

    Each marker region becomes the only minimum of its basin; the result is
    ``True`` on the lines and ``False`` in the basins. The markers are
    imposed at level 0, so two markers joined through points at 0 form one
    region, with no line between them.

    Parameters
    ----------
    image : array_like
        2D or 3D ``uint8`` array.
    markers : array_like
        ``bool`` or ``uint8`` array of the shape of ``image``; every nonzero
        point is a marker. At least one marker is required.
    connectivity : int
        As for :func:`topological_watershed`.

    Returns
    -------
    numpy.ndarray
        New ``bool`` array: ``True`` on the lines, ``False`` in the basins.

    Examples
    --------
    >>> import numpy as np, digitopo
    >>> image = np.array([[0, 50, 100, 200, 100, 50, 0],
    ...                   [0, 50, 100, 200, 100, 50, 0]], dtype=np.uint8)
    >>> markers = np.zeros(image.shape, dtype=bool)
    >>> markers[0, 0] = markers[0, 6] = True
    >>> digitopo.watershed.watershed_lines(image, markers, 4).astype(int)
    array([[0, 0, 0, 1, 0, 0, 0],
           [0, 0, 0, 1, 0, 0, 0]])
    """
    array, connectivity = _prepare_image(image, connectivity)
    marker_array = np.asarray(markers)
    if marker_array.dtype not in (np.bool_, np.uint8):
        raise TypeError(f"unsupported markers dtype {marker_array.dtype}: expected bool or uint8")
    if marker_array.shape != array.shape:
        raise ValueError(
            f"markers has shape {marker_array.shape}, expected the shape of the image {array.shape}"
        )
    if not marker_array.any():
        raise ValueError("markers must contain at least one point")
    return _core._watershed_lines(array, np.ascontiguousarray(marker_array != 0), connectivity)
