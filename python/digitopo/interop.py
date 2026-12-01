# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
"""Conversions between the conventions of digitopo and those of scikit-image.

digitopo keeps the conventions of pink26, which are not those of
scikit-image and SciPy on two points:

* **connectivity**: digitopo names a connectivity by its number of
  neighbours (4 or 8 in 2D, 6, 18 or 26 in 3D, 8 or 80 in 4D) and always
  asks for it; scikit-image and ``scipy.ndimage.generate_binary_structure``
  name it by the largest number of coordinates in which a neighbour differs,
  from 1 to ``ndim``. :func:`connectivity` and :func:`skimage_connectivity`
  convert one into the other.
* **grey levels**: the grey-level functions of digitopo take ``uint8``
  images, while scikit-image works on floats in [0, 1]. :func:`as_uint8`
  converts an image explicitly; the grey-level functions call it when they
  are given ``convert=True``.

These functions are additions of digitopo; they have no equivalent in pink26.
"""

from __future__ import annotations

import operator
from math import comb

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["as_uint8", "connectivity", "skimage_connectivity"]


def _index(name: str, value: int) -> int:
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}") from None


def _neighbours(ndim: int, rank: int) -> int:
    """Number of the neighbours that differ in 1 to ``rank`` coordinates."""
    return sum(comb(ndim, i) * 2**i for i in range(1, rank + 1))


def connectivity(ndim: int, skimage_connectivity: int) -> int:
    """Return the digitopo connectivity of a scikit-image connectivity.

    scikit-image (``connectivity`` of ``skimage.measure.label``,
    ``skimage.segmentation.watershed``, ``skimage.morphology``) and SciPy
    (``scipy.ndimage.generate_binary_structure(ndim, connectivity)``) count
    as neighbours the points that differ from the point by at most
    ``skimage_connectivity`` coordinates, each by 1. digitopo gives the
    number of these neighbours instead.

    ======  ==========================  ======================
    ndim    scikit-image connectivity   digitopo connectivity
    ======  ==========================  ======================
    2       1, 2                        4, 8
    3       1, 2, 3                     6, 18, 26
    4       1, 4                        8, 80
    ======  ==========================  ======================

    The result is not always accepted by the function it is given to: 18 is
    accepted only by :mod:`digitopo.watershed`, and 4D only by
    :func:`digitopo.topology.simple_points`.

    Parameters
    ----------
    ndim : int
        Number of dimensions of the image, at least 1.
    skimage_connectivity : int
        From 1 to ``ndim``.

    Returns
    -------
    int
        The number of neighbours of a point.

    Raises
    ------
    TypeError
        If ``ndim`` or ``skimage_connectivity`` is not an integer.
    ValueError
        If ``ndim`` is below 1, or ``skimage_connectivity`` is not between 1
        and ``ndim``.

    Examples
    --------
    >>> import digitopo
    >>> digitopo.connectivity(2, 1), digitopo.connectivity(2, 2)
    (4, 8)
    >>> digitopo.connectivity(3, 3)
    26
    """
    ndim = _index("ndim", ndim)
    rank = _index("skimage_connectivity", skimage_connectivity)
    if ndim < 1:
        raise ValueError(f"ndim must be at least 1, got {ndim}")
    if not 1 <= rank <= ndim:
        raise ValueError(f"a scikit-image connectivity is between 1 and ndim = {ndim}, got {rank}")
    return _neighbours(ndim, rank)


def skimage_connectivity(ndim: int, connectivity: int) -> int:
    """Return the scikit-image connectivity of a digitopo connectivity.

    The inverse of :func:`connectivity`: for example, to label the objects
    whose topology digitopo counts with ``connectivity=8``, call
    ``skimage.measure.label(mask, connectivity=skimage_connectivity(2, 8))``.

    Parameters
    ----------
    ndim : int
        Number of dimensions of the image, at least 1 (8 means two different
        neighbourhoods in 2D and in 4D).
    connectivity : int
        A number of neighbours: 4 or 8 in 2D, 6, 18 or 26 in 3D...

    Returns
    -------
    int
        From 1 to ``ndim``.

    Raises
    ------
    TypeError
        If ``ndim`` or ``connectivity`` is not an integer.
    ValueError
        If ``ndim`` is below 1, or ``connectivity`` is not a number of
        neighbours of the ``ndim``-dimensional grid (4 or 8 in 2D, 6, 18 or 26
        in 3D, ...).

    Examples
    --------
    >>> import digitopo
    >>> digitopo.skimage_connectivity(2, 8), digitopo.skimage_connectivity(3, 6)
    (2, 1)
    """
    ndim = _index("ndim", ndim)
    value = _index("connectivity", connectivity)
    if ndim < 1:
        raise ValueError(f"ndim must be at least 1, got {ndim}")
    allowed = [_neighbours(ndim, rank) for rank in range(1, ndim + 1)]
    if value not in allowed:
        listed = ", ".join(map(str, allowed))
        raise ValueError(f"connectivity {value} is not defined for a {ndim}D image: use {listed}")
    return allowed.index(value) + 1


def as_uint8(image: ArrayLike) -> NDArray[np.uint8]:
    """Return a grey-level image as ``uint8``, for the grey-level functions.

    The conversion depends on the dtype, and refuses the values that it
    could only clip:

    * ``uint8``: unchanged (no copy when the array is C-contiguous);
    * ``bool``: ``False`` becomes 0 and ``True`` 255;
    * other integers: the values are grey levels, kept as they are; they
      must lie between 0 and 255;
    * floats: the convention of scikit-image, an intensity between 0 and 1
      (``skimage.util.img_as_float``); ``v`` becomes ``rint(255 * v)``, as
      with ``skimage.util.img_as_ubyte``. NaN and values outside [0, 1] are
      refused: rescale them first, for example with
      ``skimage.exposure.rescale_intensity(image, out_range=(0.0, 1.0))``.

    The 256 levels merge close values: a smooth gradient may get plateaus,
    where the place of a crest line depends on the order in which digitopo
    visits the points.

    Parameters
    ----------
    image : array_like
        Array of any shape, of dtype ``bool``, integer or float.

    Returns
    -------
    numpy.ndarray
        C-contiguous ``uint8`` array of the shape of ``image``.

    Raises
    ------
    TypeError
        For another dtype (complex, object...).
    ValueError
        For integers outside 0..255, or floats outside [0, 1] or NaN.

    Examples
    --------
    >>> import numpy as np, digitopo
    >>> digitopo.interop.as_uint8(np.array([0.0, 0.5, 1.0]))
    array([  0, 128, 255], dtype=uint8)
    >>> digitopo.interop.as_uint8(np.array([True, False]))
    array([255,   0], dtype=uint8)
    """
    array = np.asarray(image)
    kind = array.dtype.kind
    if array.dtype == np.uint8:
        return np.ascontiguousarray(array)
    if kind == "b":
        return np.ascontiguousarray(np.where(array, np.uint8(255), np.uint8(0)))
    if kind in "iu":
        if array.size and (array.min() < 0 or array.max() > 255):
            raise ValueError(
                f"image has values from {array.min()} to {array.max()}: an integer image "
                "must lie between 0 and 255 (rescale it, or convert it to floats in [0, 1])"
            )
        return np.ascontiguousarray(array.astype(np.uint8))
    if kind == "f":
        if array.size:
            if np.isnan(array).any():
                raise ValueError("image contains NaN")
            low, high = float(array.min()), float(array.max())
            if low < 0.0 or high > 1.0:
                raise ValueError(
                    f"image has values from {low:g} to {high:g}: a float image must lie "
                    "between 0 and 1 (for example skimage.exposure.rescale_intensity("
                    "image, out_range=(0.0, 1.0)))"
                )
        return np.ascontiguousarray(np.rint(array * 255.0).astype(np.uint8))
    raise TypeError(f"unsupported dtype {array.dtype}: expected bool, integer or float")
