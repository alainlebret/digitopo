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

import itertools
import operator

import numpy as np
from numpy.typing import ArrayLike

from digitopo import _core
from digitopo._checks import DigitopoError
from digitopo.interop import as_uint8, skimage_connectivity

__all__ = ["topological_watershed", "watershed_labels", "watershed_lines"]

_CONNECTIVITIES = {2: (4, 8), 3: (6, 18, 26)}


def _prepare_image(
    image: ArrayLike, connectivity: int, convert: bool = False
) -> tuple[np.ndarray, int]:
    array = as_uint8(image) if convert else np.asarray(image)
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
    return np.ascontiguousarray(array), connectivity


def topological_watershed(
    image: ArrayLike,
    connectivity: int,
    *,
    convert: bool = False,
) -> np.ndarray:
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
    convert : bool, default False
        If ``True``, ``image`` is first converted by
        :func:`digitopo.interop.as_uint8` (floats in [0, 1] as in
        scikit-image, ``bool``, integers from 0 to 255). The result stays
        ``uint8``. With ``False``, as in pink26, only ``uint8`` is accepted.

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
    array, connectivity = _prepare_image(image, connectivity, convert)
    return _core._topological_watershed(array, connectivity)


def watershed_lines(
    image: ArrayLike,
    markers: ArrayLike,
    connectivity: int,
    *,
    convert: bool = False,
) -> np.ndarray:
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
    convert : bool, default False
        If ``True``, ``image`` is first converted by
        :func:`digitopo.interop.as_uint8` (floats in [0, 1] as in
        scikit-image, ``bool``, integers from 0 to 255). The result stays
        ``uint8``. With ``False``, as in pink26, only ``uint8`` is accepted.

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
    array, connectivity = _prepare_image(image, connectivity, convert)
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


def _neighbourhood(shape: tuple[int, ...], connectivity: int):
    """Pairs of slices (point, neighbour) for every offset of the connectivity."""
    rank = skimage_connectivity(len(shape), connectivity)
    for offset in itertools.product((-1, 0, 1), repeat=len(shape)):
        moved = sum(o != 0 for o in offset)
        if moved == 0 or moved > rank:
            continue
        here = tuple(slice(max(-o, 0), n - max(o, 0)) for o, n in zip(offset, shape))
        there = tuple(slice(max(o, 0), n - max(-o, 0)) for o, n in zip(offset, shape))
        yield here, there


def _contacts(labels: np.ndarray, connectivity: int) -> np.ndarray:
    """The labelled points with a neighbour of another label."""
    contact = np.zeros(labels.shape, dtype=bool)
    for here, there in _neighbourhood(labels.shape, connectivity):
        a, b = labels[here], labels[there]
        contact[here] |= (a != 0) & (b != 0) & (a != b)
    return contact


def _merge_lines(labels: np.ndarray, connectivity: int) -> None:
    """Give its label to every line point whose labelled neighbours share one.

    In place. A line point between two basins of the same label joins them;
    a line point that would make two labels touch stays 0, so that the lines
    left are those between different labels, as in scikit-image.
    """
    frozen = np.zeros(labels.shape, dtype=bool)
    info = np.iinfo(np.int64)
    while True:
        low = np.full(labels.shape, info.max, dtype=np.int64)
        high = np.zeros(labels.shape, dtype=np.int64)
        for here, there in _neighbourhood(labels.shape, connectivity):
            b = labels[there].astype(np.int64)
            labelled = b != 0
            low[here] = np.where(labelled, np.minimum(low[here], b), low[here])
            high[here] = np.maximum(high[here], b)
        chosen = (labels == 0) & ~frozen & (high > 0) & (low == high)
        if not chosen.any():
            return
        labels[chosen] = high[chosen].astype(labels.dtype)
        # Two points chosen at once may get different labels side by side.
        clash = _contacts(labels, connectivity) & chosen
        labels[clash] = 0
        frozen |= clash
        if not (chosen & ~clash).any():
            return


def watershed_labels(image: ArrayLike, markers: ArrayLike, connectivity: int) -> np.ndarray:
    """Label the basins of the watershed from labelled markers.

    The counterpart of ``skimage.segmentation.watershed(image, markers,
    connectivity=..., watershed_line=True)``, with the lines of the
    topological watershed: every point of a basin gets the label of the
    markers it contains, and the lines get 0. Unlike scikit-image, the lines
    are the crest lines of the topological watershed, which keeps the passes
    between the basins at their level.

    Every connected region of markers has its own basin. As in
    scikit-image, the basins of the same label are then joined: a line
    point whose labelled neighbours all have one label gets it, unless two
    labels would touch. The lines left separate different labels only.

    Two differences with :func:`watershed_lines`, which follows pink26:

    * the markers are the only points at level 0: the other points at 0 are
      raised to 1 first, so that two markers joined through points at 0 stay
      two basins, separated by a line (in :func:`watershed_lines` they form
      one region);
    * the points of a marker that touch a marker of another label (for
      ``connectivity``) are no longer markers: two touching markers would
      form one minimum, hence one basin. The line between the two basins
      then runs through their contact;
    * ``image`` may be a float image in [0, 1], as in scikit-image: it is
      converted by :func:`digitopo.interop.as_uint8`, like ``bool`` and
      integer images from 0 to 255.

    Parameters
    ----------
    image : array_like
        2D or 3D grey-level image: ``uint8``, ``bool``, integers from 0 to 255,
        or floats in [0, 1].
    markers : array_like
        Integer array of the shape of ``image``: 0 where there is no marker,
        a positive label on each marker (for example the result of
        ``skimage.measure.label``). Several regions may share a label. At
        least one marker is required.
    connectivity : int
        Connectivity of the basins and the markers: 4 or 8 in 2D, 6, 18 or 26
        in 3D (:func:`digitopo.connectivity` converts the one of
        scikit-image).

    Returns
    -------
    numpy.ndarray
        Array of the shape and dtype of ``markers``: 0 on the lines, the
        label of its markers on every basin and on the lines between
        basins of that label. Every marker point keeps its label, except the
        points of contact between two labels.

    Raises
    ------
    TypeError
        If ``markers`` is not an integer array (a ``bool`` mask included:
        label it first, for example with ``skimage.measure.label``).
    digitopo.DigitopoError
        If ``markers`` has a negative value or no marker, or if a label has
        only points of contact with other labels (it would get no basin).

    Examples
    --------
    >>> import numpy as np, digitopo
    >>> image = np.array([[0.0, 0.2, 0.4, 0.8, 0.4, 0.2, 0.0],
    ...                   [0.0, 0.2, 0.4, 0.8, 0.4, 0.2, 0.0]])
    >>> markers = np.zeros(image.shape, dtype=np.int32)
    >>> markers[0, 0], markers[0, 6] = 1, 2
    >>> digitopo.watershed.watershed_labels(image, markers, 4)
    array([[1, 1, 1, 0, 2, 2, 2],
           [1, 1, 1, 0, 2, 2, 2]], dtype=int32)
    """
    array, connectivity = _prepare_image(image, connectivity, convert=True)
    labels = np.asarray(markers)
    if labels.dtype.kind not in "iu":
        raise TypeError(
            f"unsupported markers dtype {labels.dtype}: expected integer labels "
            "(label a bool mask first, for example with skimage.measure.label)"
        )
    if labels.shape != array.shape:
        raise ValueError(
            f"markers has shape {labels.shape}, expected the shape of the image {array.shape}"
        )
    if labels.size and labels.min() < 0:
        raise DigitopoError("markers must be 0 (no marker) or a positive label")
    if not labels.any():
        raise DigitopoError("markers must contain at least one point")
    marked = (labels != 0) & ~_contacts(labels, connectivity)
    lost = np.setdiff1d(np.unique(labels[labels != 0]), np.unique(labels[marked]))
    if lost.size:
        raise DigitopoError(
            f"marker {lost[0]} only has points of contact with other labels "
            f"(connectivity {connectivity}): it would get no basin"
        )
    basins = _core._watershed_basins(array, np.ascontiguousarray(marked), connectivity)
    # The label of each basin: the markers no longer touch, so every basin
    # holds markers of one label only.
    pairs = np.unique(
        np.stack([basins[marked].astype(np.int64), labels[marked].astype(np.int64)]), axis=1
    )
    assert not (np.diff(pairs[0]) == 0).any(), "a basin with two labels"
    lookup = np.zeros(int(basins.max()) + 1, dtype=labels.dtype)
    lookup[pairs[0]] = pairs[1]
    result = lookup[basins]
    _merge_lines(result, connectivity)
    return result
