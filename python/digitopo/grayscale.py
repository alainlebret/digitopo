# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
"""Homotopic operators on grayscale images.

A grayscale image is seen as a stack of binary images, its *sections*: for
each level ``k``, the section is the set of the points whose value is at
least ``k``. An operator is *homotopic* when every section of the result has
the topology of the same section of the input (same components and holes in
2D; also cavities and tunnels in 3D). On a 0/1 image there is one nonempty
section, and these operators become binary thinning and thickening.

The functions, parameters and results are those of ``pink26.grayscale``,
point by point: digitopo ports the Pink code that pink26 calls (lhtkern.c,
lhtkern3d.c and llambdakern.c, with pink26's fix of the lambda-kernel) and
keeps its scan orders, queues and neighbour orders. The operators come from
Pink and from the papers [BEC97] and [CBB01] (see the references of each
function).

Words used by the docstrings
----------------------------
destructible point
    A point ``p`` that is simple in the section of level ``F(p)``: it can
    leave that section without changing its topology. Lowering ``p`` to the
    largest value of its neighbours below ``F(p)`` keeps the topology of
    every section.
constructible point
    The dual: a point that can join the section above it without changing
    its topology. Raising it to the smallest value of its neighbours above
    ``F(p)`` keeps the topology of every section.
lambda-destructible point
    A destructible point, or a *peak* (no neighbour at its level or above)
    at most ``lambda`` above its highest lower neighbour, or a *pass*
    between ``k >= 2`` lower regions of its neighbourhood of which at least
    ``k - 1`` lie entirely at most ``lambda`` below it. Lowering such a
    point may merge minima or erase a peak of contrast at most ``lambda``:
    the topology changes, but only by details of small contrast.

Connectivity
------------
In grayscale, ``connectivity`` is the connectivity of the **minima** (the
dark regions), as in [CBB01] and Pink. The sections (the bright regions) use
the complementary connectivity. This is not the convention of the binary
functions, where the connectivity is the one of the object: on a 0/1 image,
``connectivity=4`` thins like a binary 8-connected object on a 4-connected
background, and ``connectivity=8`` like a 4-connected object on an
8-connected background. Accepted values: 4 or 8 in 2D, 6 or 26 in 3D (18 is
refused: Pink would silently treat it as 26).

Border
------
The points on the border of the image (its first and last rows and columns,
and its first and last planes in 3D) are never modified: digitopo behaves like
pink26, Pink and its commands ``htkern``, ``hthin``, ``hthick`` and ``lambdaskel``.
Hence two minima that touch the border are never merged through the outside
of the image, and a crest that runs to the border is kept. A point next to
the border is judged with its full 3 x 3 (3 x 3 x 3 in 3D) neighbourhood,
which lies inside the image. To have the border processed too, pad the
image yourself and crop the result, for instance::

    padded = np.pad(image, 1, mode="edge")
    result = digitopo.grayscale.homotopic_kernel(padded, 4)[1:-1, 1:-1]

Condition image
---------------
Each operator accepts an optional ``condition`` image of the same shape as
the image, which limits the change. For the thinning and the kernels it is a
lower bound; for the thickening it is an upper bound (see each function).

References
----------
[BEC97] G. Bertrand, J.-C. Everat, M. Couprie, "Image segmentation through
operators based upon topology", Journal of Electronic Imaging 6(4), 1997,
pp. 395-405.

[CBB01] M. Couprie, F. N. Bezerra, G. Bertrand, "Topological operators for
grayscale image processing", Journal of Electronic Imaging 10(4), 2001,
pp. 1003-1015.
"""

from __future__ import annotations

import operator

import numpy as np
from numpy.typing import ArrayLike

from digitopo import _core
from digitopo._checks import DigitopoError

__all__ = [
    "homotopic_thinning",
    "homotopic_thickening",
    "homotopic_kernel",
    "lambda_kernel",
]

_INT32_MIN = np.iinfo(np.int32).min
_INT32_MAX = np.iinfo(np.int32).max


def _prepare_uint8(name: str, value: ArrayLike) -> np.ndarray:
    """Return value as a C-contiguous uint8 array; any other dtype is a TypeError."""
    array = np.asarray(value)
    if array.dtype != np.uint8:
        raise TypeError(f"unsupported {name} dtype {array.dtype}: expected uint8")
    return np.ascontiguousarray(array)


def _prepare_image(image: ArrayLike, connectivity: int) -> tuple[np.ndarray, int]:
    """Check the image and the connectivity; return the uint8 array and the int."""
    array = _prepare_uint8("image", image)
    if array.ndim not in (2, 3):
        raise ValueError(f"expected a 2D or 3D array, got {array.ndim}D")
    try:
        connectivity = operator.index(connectivity)
    except TypeError:
        raise TypeError(
            f"connectivity must be an integer, got {type(connectivity).__name__}"
        ) from None
    return array, connectivity


def _prepare_condition(condition: ArrayLike | None, shape: tuple[int, ...]) -> np.ndarray | None:
    """Check the condition image; return None or a C-contiguous uint8 array."""
    if condition is None:
        return None
    array = _prepare_uint8("condition", condition)
    if array.shape != shape:
        raise ValueError(
            f"condition has shape {array.shape}, expected the shape of the image {shape}"
        )
    return array


def _prepare_max_steps(max_steps: int | None) -> int:
    """Return the C value of max_steps: -1 (until stability) for None."""
    if max_steps is None:
        return -1
    try:
        value = operator.index(max_steps)
    except TypeError:
        raise TypeError(
            f"max_steps must be an integer or None, got {type(max_steps).__name__}"
        ) from None
    if not _INT32_MIN <= value <= _INT32_MAX:
        raise ValueError(f"max_steps {value} does not fit in int32")
    return value


# Pink stores a point index in 24 bits (ENCODE); pink26 refuses larger images.
_MAX_POINTS = 1 << 24


def _check_extent(array: np.ndarray) -> None:
    """Refuse an empty axis, as pink26's binding does."""
    for axis, size in enumerate(array.shape):
        if size == 0:
            raise ValueError(f"shape[{axis}] = {size} must be positive")


def _check_size(array: np.ndarray) -> None:
    """Pink's limit of 2^24 points (pink26 applies it to the four operators)."""
    if array.size > _MAX_POINTS:
        raise DigitopoError(
            f"Pink's grayscale homotopic operators handle at most {_MAX_POINTS} points"
        )


def _check_homotopic(array: np.ndarray, connectivity: int) -> None:
    """The checks of pink26's C layer for the thinning, thickening and kernel."""
    _check_extent(array)
    ndim = array.ndim
    if (ndim, connectivity) not in ((2, 4), (2, 8), (3, 6), (3, 26)):
        if ndim == 3 and connectivity == 18:
            raise DigitopoError(
                "Pink's 3D grayscale homotopic operators handle connectivity 6 or 26 "
                "(Pink would treat 18 as 26)"
            )
        allowed = "4 or 8" if ndim == 2 else "6 or 26"
        raise ValueError(
            f"connectivity of the minima of a {ndim}D image must be {allowed}, got {connectivity}"
        )
    _check_size(array)


def _check_lambda(array: np.ndarray, connectivity: int) -> None:
    """The checks of pink26's C layer for the lambda-kernel."""
    _check_extent(array)
    if array.ndim != 2:
        raise DigitopoError("Pink provides no 3D lambda-kernel")
    if connectivity == 8:
        raise DigitopoError("Pink's llambdakern implements 4-connected minima only")
    if connectivity != 4:
        raise ValueError(
            "connectivity of the minima of a 2D image must be 4 (or 8, not supported), "
            f"got {connectivity}"
        )
    _check_size(array)


def homotopic_thinning(
    image: ArrayLike,
    connectivity: int,
    condition: ArrayLike | None = None,
    max_steps: int | None = None,
) -> np.ndarray:
    """Lower the destructible points of a grayscale image, step by step.

    Each step lowers, one after the other, every point that was destructible
    at the start of the step, each to the lowest value that keeps the
    topology of all the sections, but never below the value it could reach at
    the start of the step. A step shrinks the bright regions by about one
    point. Run until stability, the result is a homotopic kernel (see
    :func:`homotopic_kernel` for the difference between the two).

    Parameters
    ----------
    image : array_like
        2D or 3D ``uint8`` array. Any other dtype, ``bool`` included, raises
        ``TypeError``.
    connectivity : int
        Connectivity of the **minima**: 4 or 8 in 2D, 6 or 26 in 3D. The
        bright regions use the complementary connectivity (see the module
        documentation: this is not the convention of the binary functions).
    condition : array_like, optional
        ``uint8`` array of the shape of ``image``: a lower bound. A point
        where ``condition >= image`` is never modified, no point is ever
        raised, and no point goes below its condition value. ``None`` means
        0 everywhere.
    max_steps : int or None, default None
        Number of steps. ``None`` (or any negative value) runs until no point
        changes; ``0`` returns a copy of the image; ``k > 0`` runs at most
        ``k`` steps. The result after ``k + 1`` steps is at most the result
        after ``k`` steps at every point.

    Returns
    -------
    numpy.ndarray
        New ``uint8`` array with the shape of ``image``, at most ``image`` at
        every point, whose sections have the topology of those of ``image``.

    Raises
    ------
    TypeError
        If ``image`` or ``condition`` is not ``uint8``, or ``connectivity``
        or ``max_steps`` is not an integer.
    ValueError
        If ``image`` is not 2D or 3D, ``connectivity`` is not accepted, or
        ``condition`` has another shape than ``image``.
    digitopo.DigitopoError
        If ``connectivity`` is 18 in 3D, or the image has more than 16777216
        points (Pink's limit: 4096 x 4096, or 256 x 256 x 256).

    See Also
    --------
    homotopic_thickening, homotopic_kernel, lambda_kernel

    Notes
    -----
    Complexity: O(N) time per step for N points, and about as many steps as
    the size of the bright regions.

    References
    ----------
    [BEC97], [CBB01] appendix A (see the module documentation). Pink
    functions: ``lhthindelta`` (2D), ``lhthindelta3d`` (3D), command
    ``hthin``.

    Examples
    --------
    A bump of height 40 with a peak of 90, on a background at 0. One step
    removes the border of the bump (the points next to the background) and
    keeps the peak. Run until stability, a single point is left, at the
    level of the peak: a last point cannot be lowered without deleting the
    bump, which would change the topology:

    >>> import numpy as np, digitopo
    >>> image = np.zeros((7, 7), dtype=np.uint8)
    >>> image[1:6, 1:6] = 40
    >>> image[3, 3] = 90
    >>> digitopo.grayscale.homotopic_thinning(image, 4, max_steps=1)
    array([[ 0,  0,  0,  0,  0,  0,  0],
           [ 0,  0,  0,  0,  0,  0,  0],
           [ 0,  0, 40, 40, 40,  0,  0],
           [ 0,  0, 40, 90, 40,  0,  0],
           [ 0,  0, 40, 40, 40,  0,  0],
           [ 0,  0,  0,  0,  0,  0,  0],
           [ 0,  0,  0,  0,  0,  0,  0]], dtype=uint8)
    >>> digitopo.grayscale.homotopic_thinning(image, 4)
    array([[ 0,  0,  0,  0,  0,  0,  0],
           [ 0,  0,  0,  0,  0,  0,  0],
           [ 0,  0,  0,  0,  0,  0,  0],
           [ 0,  0,  0, 90,  0,  0,  0],
           [ 0,  0,  0,  0,  0,  0,  0],
           [ 0,  0,  0,  0,  0,  0,  0],
           [ 0,  0,  0,  0,  0,  0,  0]], dtype=uint8)
    """
    array, connectivity = _prepare_image(image, connectivity)
    cond = _prepare_condition(condition, array.shape)
    steps = _prepare_max_steps(max_steps)
    _check_homotopic(array, connectivity)
    return _core._homotopic_thinning(array, connectivity, cond, steps)


def homotopic_thickening(
    image: ArrayLike,
    connectivity: int,
    condition: ArrayLike | None = None,
    max_steps: int | None = None,
) -> np.ndarray:
    """Raise the constructible points of a grayscale image, step by step.

    The dual of :func:`homotopic_thinning`: each step raises, one after the
    other, every point that was constructible at the start of the step, each
    to the highest value that keeps the topology of all the sections, but
    never above the value it could reach at the start of the step.

    Parameters
    ----------
    image : array_like
        2D or 3D ``uint8`` array. Any other dtype, ``bool`` included, raises
        ``TypeError``.
    connectivity : int
        Connectivity of the **minima**: 4 or 8 in 2D, 6 or 26 in 3D (see the
        module documentation).
    condition : array_like, optional
        ``uint8`` array of the shape of ``image``: an **upper** bound. A point
        where ``condition <= image`` is never modified, no point is ever
        lowered, and no point goes above its condition value. ``None`` means
        255 everywhere.
    max_steps : int or None, default None
        As for :func:`homotopic_thinning`. The result after ``k + 1`` steps
        is at least the result after ``k`` steps at every point.

    Returns
    -------
    numpy.ndarray
        New ``uint8`` array with the shape of ``image``, at least ``image``
        at every point, whose sections have the topology of those of
        ``image``.

    Raises
    ------
    TypeError, ValueError, digitopo.DigitopoError
        As for :func:`homotopic_thinning`.

    See Also
    --------
    homotopic_thinning, homotopic_kernel

    Notes
    -----
    Complexity: as :func:`homotopic_thinning`.

    References
    ----------
    [BEC97], [CBB01] (see the module documentation). Pink functions:
    ``lhthickdelta`` (2D), ``lhthickdelta3d`` (3D), command ``hthick``.

    Examples
    --------
    The dual of the thinning example, with the dual connectivity (8 for 4):
    a plateau at 255 with a pit at 215, which has a deeper point at 165. One
    step raises the border of the pit to the plateau; run until stability,
    only the deepest point is left:

    >>> import numpy as np, digitopo
    >>> image = np.full((7, 7), 255, dtype=np.uint8)
    >>> image[1:6, 1:6] = 215
    >>> image[3, 3] = 165
    >>> digitopo.grayscale.homotopic_thickening(image, 8, max_steps=1)
    array([[255, 255, 255, 255, 255, 255, 255],
           [255, 255, 255, 255, 255, 255, 255],
           [255, 255, 215, 215, 215, 255, 255],
           [255, 255, 215, 165, 215, 255, 255],
           [255, 255, 215, 215, 215, 255, 255],
           [255, 255, 255, 255, 255, 255, 255],
           [255, 255, 255, 255, 255, 255, 255]], dtype=uint8)
    >>> digitopo.grayscale.homotopic_thickening(image, 8)
    array([[255, 255, 255, 255, 255, 255, 255],
           [255, 255, 255, 255, 255, 255, 255],
           [255, 255, 255, 255, 255, 255, 255],
           [255, 255, 255, 165, 255, 255, 255],
           [255, 255, 255, 255, 255, 255, 255],
           [255, 255, 255, 255, 255, 255, 255],
           [255, 255, 255, 255, 255, 255, 255]], dtype=uint8)
    """
    array, connectivity = _prepare_image(image, connectivity)
    cond = _prepare_condition(condition, array.shape)
    steps = _prepare_max_steps(max_steps)
    _check_homotopic(array, connectivity)
    return _core._homotopic_thickening(array, connectivity, cond, steps)


def homotopic_kernel(
    image: ArrayLike,
    connectivity: int,
    condition: ArrayLike | None = None,
) -> np.ndarray:
    """Lower the destructible points of a grayscale image until none is left.

    Also called the *ultimate homotopic thinning*. The destructible points
    are lowered, always taking a point of the LOWEST level first (Pink uses a
    priority queue), until no point above its condition value is
    destructible. The minima therefore spread as much as possible, and end
    separated by thin crest lines.

    This is not the same as :func:`homotopic_thinning` run until stability.
    The thinning lowers the points of a step in the order of its work list
    (the first step takes the points in reverse raster order, the next ones
    the points just lowered and their neighbours), whatever their level,
    whereas the kernel lowers first the points next to the deepest minima.
    Both results have no destructible point and the topology of the input,
    but they may differ.

    Parameters
    ----------
    image : array_like
        2D or 3D ``uint8`` array. Any other dtype, ``bool`` included, raises
        ``TypeError``.
    connectivity : int
        Connectivity of the **minima**: 4 or 8 in 2D, 6 or 26 in 3D (see the
        module documentation).
    condition : array_like, optional
        ``uint8`` array of the shape of ``image``: a lower bound, as for
        :func:`homotopic_thinning`. ``None`` means 0 everywhere.

    Returns
    -------
    numpy.ndarray
        New ``uint8`` array with the shape of ``image``, at most ``image`` at
        every point, whose sections have the topology of those of ``image``.

    Raises
    ------
    TypeError, ValueError, digitopo.DigitopoError
        As for :func:`homotopic_thinning`.

    See Also
    --------
    homotopic_thinning, lambda_kernel

    Notes
    -----
    Complexity: about O(N) time for N points.

    References
    ----------
    [BEC97], [CBB01] section 4.1 (see the module documentation). Pink
    functions: ``lhtkern`` (2D), ``mctopo3d_lhtkern3d`` (3D), command
    ``htkern``.

    Examples
    --------
    A bump of height 40 with a peak of 90 has the topology of a point: its
    kernel is a single point, at the level of the peak.

    >>> import numpy as np, digitopo
    >>> image = np.zeros((7, 7), dtype=np.uint8)
    >>> image[1:6, 1:6] = 40
    >>> image[3, 3] = 90
    >>> digitopo.grayscale.homotopic_kernel(image, 4)
    array([[ 0,  0,  0,  0,  0,  0,  0],
           [ 0,  0,  0,  0,  0,  0,  0],
           [ 0,  0,  0,  0,  0,  0,  0],
           [ 0,  0,  0, 90,  0,  0,  0],
           [ 0,  0,  0,  0,  0,  0,  0],
           [ 0,  0,  0,  0,  0,  0,  0],
           [ 0,  0,  0,  0,  0,  0,  0]], dtype=uint8)
    """
    array, connectivity = _prepare_image(image, connectivity)
    cond = _prepare_condition(condition, array.shape)
    _check_homotopic(array, connectivity)
    return _core._homotopic_kernel(array, connectivity, cond)


def lambda_kernel(
    image: ArrayLike,
    connectivity: int,
    lambda_: int,
    condition: ArrayLike | None = None,
) -> np.ndarray:
    """Remove the minima and the peaks of contrast at most ``lambda_``, then thin.

    Lowers the lambda-destructible points above their condition value,
    lowest level first, until none is left. The minima and the peaks of
    contrast at most ``lambda_`` disappear: this is a filter, not a
    homotopic operator (for ``lambda_ = 0`` it is homotopic). The result is
    at most the image, and no lambda-destructible point above its condition
    is left off the border (the border is never modified, see the module
    documentation).

    .. note::
       **Difference with Pink.** Pink's ``lambdaskel`` command (function
       ``llambdakern``) misses points that stay lambda-destructible above the
       condition: it starts its work from the neighbours of the regional
       minima strictly above the condition only, so a minimum at the level of
       the condition (every minimum at level 0 when there is no condition)
       starts nothing, and a bump of height 40 on a background at 0 is left
       unchanged. With a condition image, points frozen by the condition can
       also cut a region off from the minima. pink26 fixes both by also
       starting from every lambda-destructible point above its condition
       value. The results of this function therefore differ from those of
       Pink's ``lambdaskel``; they are those of pink26.

    Two behaviours of Pink are kept:

    * a peak (a point with no neighbour at its level or above) is lowered
      only when it is at most ``lambda_`` above its highest lower neighbour:
      a peak of larger contrast stays;
    * the condition only chooses which points may be lowered (those above
      it). A chosen point is lowered to the highest value of its lower
      neighbours, and again while it stays lambda-destructible, even below
      its condition value. So the result is **not** always above the
      condition; only the points where ``condition >= image`` are
      guaranteed unchanged.

    Parameters
    ----------
    image : array_like
        2D ``uint8`` array. Any other dtype, ``bool`` included, raises
        ``TypeError``.
    connectivity : int
        Connectivity of the **minima**: only 4 is available (Pink implements
        no other). 8 and 3D images raise ``digitopo.DigitopoError``.
    lambda_ : int
        Contrast, in [0, 255]. A ``bool`` raises ``TypeError``; a value
        outside [0, 255] raises ``ValueError``.
    condition : array_like, optional
        ``uint8`` array of the shape of ``image``: only the points above it
        are selected. ``None`` means 0 everywhere.

    Returns
    -------
    numpy.ndarray
        New ``uint8`` array with the shape of ``image``, at most ``image`` at
        every point.

    Raises
    ------
    TypeError
        If ``image`` or ``condition`` is not ``uint8``, or ``connectivity``
        or ``lambda_`` is not an integer (a ``bool`` included for
        ``lambda_``).
    ValueError
        If ``image`` is not 2D or 3D, ``connectivity`` is not 4 or 8,
        ``lambda_`` is outside [0, 255], or ``condition`` has another shape
        than ``image``.
    digitopo.DigitopoError
        If ``connectivity`` is 8, the image is 3D, or the image has more than
        16777216 points.

    See Also
    --------
    homotopic_kernel

    Notes
    -----
    Complexity: as :func:`homotopic_kernel`, plus a labelling of the minima.

    References
    ----------
    [CBB01] section 5 (see the module documentation). Pink function:
    ``llambdakern``, command ``lambdaskel`` (corrected, see above).

    Examples
    --------
    Two bumps on a background at 0, of height 90 and 30. With
    ``lambda_ = 0`` (a homotopic operator) one point is left for each bump.
    With ``lambda_ = 30`` the lambda-kernel erases the bump of height 30,
    whose contrast is at most 30, and keeps the other:

    >>> import numpy as np, digitopo
    >>> image = np.zeros((5, 11), dtype=np.uint8)
    >>> image[1:4, 1:4] = 90
    >>> image[1:4, 7:10] = 30
    >>> digitopo.grayscale.lambda_kernel(image, 4, 0)
    array([[ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
           [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
           [ 0,  0, 90,  0,  0,  0,  0,  0, 30,  0,  0],
           [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
           [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0]], dtype=uint8)
    >>> digitopo.grayscale.lambda_kernel(image, 4, 30)
    array([[ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
           [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
           [ 0,  0, 90,  0,  0,  0,  0,  0,  0,  0,  0],
           [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
           [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0]], dtype=uint8)
    """
    array, connectivity = _prepare_image(image, connectivity)
    if isinstance(lambda_, (bool, np.bool_)):
        raise TypeError("lambda_ must be an integer, not a bool")
    try:
        contrast = operator.index(lambda_)
    except TypeError:
        raise TypeError(f"lambda_ must be an integer, got {type(lambda_).__name__}") from None
    if not 0 <= contrast <= 255:
        raise ValueError(f"lambda_ must be in [0, 255], got {contrast}")
    cond = _prepare_condition(condition, array.shape)
    _check_lambda(array, connectivity)
    return _core._lambda_kernel(array, contrast, cond)
