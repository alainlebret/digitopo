# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
"""Homotopic skeletons and parallel thinnings of binary images (2D and 3D).

The functions and parameters are those of ``pink26.skeleton``, and the
results are the same point by point: digitopo examines the points in the
order of Pink's lskelubp2, lskelubp3d2, lskelcurv and lskelcurv3d, and
ports Pink's parallel thinnings (lskelpar.c, lskelpar3d.c).

A homotopic thinning removes simple points one at a time, so the result has
the topology of the input. Among the simple points, the one with the lowest
*priority* goes first; by default the priority is the squared Euclidean
distance to the background, so the object is peeled from its boundary
inwards. Points of *inhibit* are never removed. The outside of the array is
background.

:func:`zhang_wang_thinning` and :func:`guo_hall_thinning` are two classic 2D
parallel thinnings, given for comparison: they have no topology proof.

References
----------
G. Bertrand, M. Couprie, "Transformations topologiques discretes", in
Geometrie discrete et images numeriques (D. Coeurjolly, A. Montanvert,
J.-M. Chassery, eds), Hermes, 2007, pp. 187-209.

Y. Y. Zhang, P. S. P. Wang, "A modified parallel thinning algorithm", Proc.
9th ICPR, 1988, pp. 1023-1025.

Z. Guo, R. W. Hall, "Fast fully parallel thinning algorithms", CVGIP: Image
Understanding 55(3), 1992, pp. 317-328.
"""

from __future__ import annotations

import operator
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from digitopo import _core
from digitopo._checks import (
    DigitopoError,
    check_extent,
    prepare_image,
    prepare_mask,
    prepare_max_steps,
)

__all__ = [
    "ultimate_skeleton",
    "curvilinear_skeleton",
    "parallel_skeleton",
    "zhang_wang_thinning",
    "guo_hall_thinning",
]

_INT32_MIN = int(np.iinfo(np.int32).min)
_INT32_MAX = int(np.iinfo(np.int32).max)
# Pink's curvilinear keys are 30 * priority + d with d <= 44 in int32.
_PASS_THROUGH_MIN = -(-_INT32_MIN // 30)  # C division truncates toward zero
_PASS_THROUGH_MAX = (_INT32_MAX - 44) // 30


def _prepare_priority(
    priority: ArrayLike | None, shape: tuple[int, ...], curvilinear: bool
) -> NDArray[np.int32] | None:
    """Return None or an int32 array that orders the points like ``priority``.

    Integer values within the safe range are kept as they are; any other
    priority is replaced by the dense rank of its values (as pink26 does).
    """
    if priority is None:
        return None
    array = np.asarray(priority)
    kind = array.dtype.kind
    if kind == "b":
        raise TypeError("priority must not be a bool array: use uint8 or int32 values")
    if kind not in "iuf":
        raise TypeError(
            f"unsupported priority dtype {array.dtype}: expected uint8, int32, "
            "float32 or float64 (other integer types are converted if their "
            "values fit in int32)"
        )
    if array.shape != shape:
        raise ValueError(
            f"priority has shape {array.shape}, expected the shape of the image {shape}"
        )
    if kind == "f" and array.dtype.itemsize not in (4, 8):
        raise TypeError(f"unsupported priority dtype {array.dtype}: expected float32 or float64")
    if (
        kind in "iu"
        and array.dtype not in (np.uint8, np.int32)
        and array.size
        and (int(array.min()) < _INT32_MIN or int(array.max()) > _INT32_MAX)
    ):
        raise ValueError(
            f"priority values do not fit in int32 (dtype {array.dtype}): "
            "rescale them, for example with numpy.unique(..., return_inverse=True)"
        )
    values = array.astype(np.float64)
    if np.isnan(values).any():
        raise ValueError("priority holds NaN")
    if values.size == 0 or (
        np.all(values == np.floor(values))
        and values.min() >= _PASS_THROUGH_MIN
        and values.max() <= _PASS_THROUGH_MAX
    ):
        return np.ascontiguousarray(values.astype(np.int32))
    distinct, ranks = np.unique(values, return_inverse=True)
    largest = _PASS_THROUGH_MAX if curvilinear else _INT32_MAX
    if len(distinct) - 1 > largest:
        raise DigitopoError(
            f"priority has {len(distinct)} distinct values, at most {largest + 1} are supported"
        )
    return np.ascontiguousarray(ranks.reshape(shape).astype(np.int32))


def _run(
    function: Callable[..., NDArray[np.bool_]],
    image: ArrayLike,
    connectivity: int,
    priority: ArrayLike | None,
    inhibit: ArrayLike | None,
    curvilinear: bool,
) -> NDArray[np.bool_]:
    binary, connectivity = prepare_image(image, connectivity)
    priority = _prepare_priority(priority, binary.shape, curvilinear)
    inhibit = prepare_mask("inhibit", inhibit, binary.shape)
    return function(binary, connectivity, priority, inhibit)


def ultimate_skeleton(
    image: ArrayLike,
    connectivity: int,
    priority: ArrayLike | None = None,
    inhibit: ArrayLike | None = None,
) -> NDArray[np.bool_]:
    """Compute the ultimate homotopic skeleton of a binary image.

    Repeats until no point changes: among the simple points of the object
    that are not in ``inhibit``, remove the one with the lowest priority. A
    component without holes (2D), or without tunnels and cavities (3D),
    usually shrinks to a single point; an annulus becomes a closed curve.

    Parameters
    ----------
    image : array_like
        2D or 3D array of ``bool`` or integers; any nonzero value is an object point.
    connectivity : int
        4 or 8 in 2D, 6 or 26 in 3D. No default.
    priority : array_like, optional
        Same shape as ``image``; the lowest values are removed first. By
        default, the squared Euclidean distance to the background. Only the
        order of the values matters.
    inhibit : array_like, optional
        Same shape as ``image``; the nonzero points are never removed.

    Returns
    -------
    numpy.ndarray
        New ``bool`` array, ``True`` on the skeleton.

    Raises
    ------
    TypeError
        If ``image`` has a floating-point dtype, ``connectivity`` is not an integer, or
        ``priority`` or ``inhibit`` has an unsupported dtype.
    ValueError
        If ``image`` is not 2D or 3D, has an empty axis, or ``connectivity`` does
        not exist in its dimension; if ``priority`` or ``inhibit`` does not have
        the shape of ``image``, or integer priorities do not fit in int32.
    digitopo.DigitopoError
        If ``connectivity`` is 18, or the image is too large for the core.

    Examples
    --------
    >>> import numpy as np, digitopo
    >>> y, x = np.ogrid[-6:7, -6:7]
    >>> int(digitopo.skeleton.ultimate_skeleton(x**2 + y**2 <= 25, 8).sum())
    1
    """
    return _run(_core._ultimate_skeleton, image, connectivity, priority, inhibit, False)


def curvilinear_skeleton(
    image: ArrayLike,
    connectivity: int,
    priority: ArrayLike | None = None,
    inhibit: ArrayLike | None = None,
) -> NDArray[np.bool_]:
    """Compute the curvilinear homotopic skeleton of a binary image.

    The same thinning as :func:`ultimate_skeleton`, except that the points
    where the object is locally a curve (``T > 1``) are kept as well, so the
    branches stay as thin curves. As in Pink, the ends of the curves may move
    inward, and the transformation is not idempotent: on a curve one pixel
    thick, the end points are simple and are removed.

    In 3D, Pink orders the points by ``30 * priority + d``, where ``d``
    codes the background face neighbours: the differences between the
    priority values matter, not only their order. In 2D, the key is
    ``10 * priority + d`` and the points are taken in batches of equal
    ``key / 10``, truncated toward zero as in C: the priorities -1 and 0 then
    fall in the same batch. Use non-negative priorities (the default, the
    squared distance, is) to have one batch per priority value.

    Parameters
    ----------
    image : array_like
        2D or 3D array of ``bool`` or integers; any nonzero value is an object point.
    connectivity : int
        4 or 8 in 2D, 6 or 26 in 3D. No default.
    priority : array_like, optional
        As for :func:`ultimate_skeleton`.
    inhibit : array_like, optional
        As for :func:`ultimate_skeleton`: the nonzero points are never removed.

    Returns
    -------
    numpy.ndarray
        New ``bool`` array, ``True`` on the skeleton.

    Raises
    ------
    TypeError
        If ``image`` has a floating-point dtype, ``connectivity`` is not an integer, or
        ``priority`` or ``inhibit`` has an unsupported dtype.
    ValueError
        If ``image`` is not 2D or 3D, has an empty axis, or ``connectivity`` does
        not exist in its dimension; if ``priority`` or ``inhibit`` does not have
        the shape of ``image``, or integer priorities do not fit in int32.
    digitopo.DigitopoError
        If ``connectivity`` is 18, ``priority`` has more distinct values than
        Pink's keys can order, or the image is too large for the core.

    Examples
    --------
    >>> import numpy as np, digitopo
    >>> thin = np.zeros((3, 9), dtype=bool)
    >>> thin[1, 1:8] = True
    >>> digitopo.skeleton.curvilinear_skeleton(thin, 8)[1].tolist()
    [False, False, True, True, True, True, True, False, False]
    """
    return _run(_core._curvilinear_skeleton, image, connectivity, priority, inhibit, True)


_SHAPES = {"ultimate": 0, "curvilinear": 1, "surface": 2}
# Combinations provided by pink26 (Pink's function in brackets).
_PROVIDED = {
    (2, "ultimate", True),  # lskelMK2
    (2, "ultimate", False),  # lskelNK2b
    (2, "curvilinear", True),  # lskelCK2
    (3, "ultimate", True),  # lskelMK3
    (3, "ultimate", False),  # lskelAMK3
    (3, "curvilinear", True),  # lskelCK3a
    (3, "curvilinear", False),  # lskelACK3a
    (3, "surface", True),  # lskelSK3
}


def parallel_skeleton(
    image: ArrayLike,
    connectivity: int,
    shape: str = "ultimate",
    symmetric: bool = True,
    max_steps: int | None = None,
    inhibit: ArrayLike | None = None,
) -> NDArray[np.bool_]:
    """Thin a binary image in parallel with critical kernels.

    Each step removes at once all the simple points, except that each small
    configuration of simple points whose complete removal would change the
    topology (two neighbouring pixels, two diagonal pixels, a 2 x 2 square;
    in 3D a few more) keeps at least one point. The result has the topology
    of the input.

    The *symmetric* version keeps all the points of such configurations: a
    rotated or mirrored object gives the rotated or mirrored result, but a
    small core may remain (a 2 x 2 block for a square of even side). The
    *asymmetric* version keeps one point per configuration, chosen by a fixed
    rule, and reaches one point for a disk.

    ``shape``: ``"ultimate"`` thins as far as possible; ``"curvilinear"``
    also keeps the points where the object is locally a curve;
    ``"surface"`` (3D) keeps the points where it is locally a surface.

    The parameters and results are those of
    ``pink26.skeleton.parallel_skeleton``. Combinations provided, with the
    function of Pink they reproduce (pink26's corrected versions in 3D):

    ===========  =========  =========  ===========
    shape        symmetric  2D         3D
    ===========  =========  =========  ===========
    ultimate     True       lskelMK2   lskelMK3
    ultimate     False      lskelNK2b  lskelAMK3
    curvilinear  True       lskelCK2   lskelCK3a
    curvilinear  False      (none)     lskelACK3a
    surface      True       (none)     lskelSK3
    ===========  =========  =========  ===========

    The transformation is not idempotent: applied again to its result, a
    curvilinear or surface skeleton may lose more points (its curves are two
    points thick in places, where the symmetric kernels keep both points).
    The topology is kept in every case.

    Parameters
    ----------
    image : array_like
        2D or 3D array of ``bool`` or integers; any nonzero value is an object point.
    connectivity : int
        8 in 2D, 26 in 3D (Pink defines these thinnings for these
        connectivities only; 4 and 6 raise :class:`digitopo.DigitopoError`).
    shape : {"ultimate", "curvilinear", "surface"}, default "ultimate"
        What the result keeps (``"surface"`` in 3D only).
    symmetric : bool, default True
        Symmetric or asymmetric algorithm.
    max_steps : int or None, default None
        ``None`` or a negative value: until stability; ``0``: a copy; ``k``:
        at most ``k`` parallel steps.
    inhibit : array_like, optional
        Object points that are never removed.

    Returns
    -------
    numpy.ndarray
        New ``bool`` array, ``True`` on the result.

    Raises
    ------
    TypeError
        If ``image`` has a floating-point dtype, or ``connectivity``,
        ``symmetric`` or ``max_steps`` has the wrong type.
    ValueError
        If ``image`` is not 2D or 3D or has an empty axis, ``connectivity`` does
        not exist in its dimension, ``shape`` is unknown (or ``"surface"`` in
        2D), ``max_steps`` does not fit in int32, or ``inhibit`` does not have
        the shape of ``image``.
    digitopo.DigitopoError
        If ``connectivity`` is the small one (4 or 6), Pink provides no such
        ``shape`` and ``symmetric`` combination in this dimension, or the
        image is too large for the core.

    Examples
    --------
    >>> import numpy as np, digitopo
    >>> bar = np.zeros((6, 10), dtype=bool)
    >>> bar[2:4, 2:8] = True
    >>> symmetric = digitopo.skeleton.parallel_skeleton(bar, 8)
    >>> asymmetric = digitopo.skeleton.parallel_skeleton(bar, 8, symmetric=False)
    >>> int(symmetric.sum()), int(asymmetric.sum())
    (4, 1)
    """
    array = np.asarray(image)
    if array.dtype.kind not in "biu":
        raise TypeError(
            f"unsupported dtype {array.dtype}: expected bool or integer "
            "(any nonzero value is an object point)"
        )
    if array.ndim not in (2, 3):
        raise ValueError(f"expected a 2D or 3D array, got {array.ndim}D")
    check_extent(array)
    try:
        connectivity = operator.index(connectivity)
    except TypeError:
        raise TypeError(
            f"connectivity must be an integer, got {type(connectivity).__name__}"
        ) from None
    large, small = {2: (8, 4), 3: (26, 6)}[array.ndim]
    if connectivity == small:
        raise DigitopoError(
            f"parallel_skeleton is defined for connectivity {large} only in {array.ndim}D"
        )
    if connectivity != large:
        raise ValueError(f"connectivity {connectivity} is not defined for a {array.ndim}D image")
    if not isinstance(shape, str) or shape not in _SHAPES:
        raise ValueError(
            f"unknown shape {shape!r}: expected 'ultimate', 'curvilinear' or 'surface'"
        )
    if shape == "surface" and array.ndim == 2:
        raise ValueError("shape 'surface' has no meaning in 2D")
    if not isinstance(symmetric, (bool, np.bool_)):
        raise TypeError(f"symmetric must be a bool, got {type(symmetric).__name__}")
    # A negative value, like None, runs until stability.
    steps = max(prepare_max_steps(max_steps), -1)
    if (array.ndim, shape, bool(symmetric)) not in _PROVIDED:
        raise DigitopoError(
            f"parallel_skeleton does not provide shape={shape!r} with symmetric={bool(symmetric)} "
            f"in {array.ndim}D"
        )
    binary = np.ascontiguousarray(array != 0)
    inhibit = prepare_mask("inhibit", inhibit, binary.shape)
    return _core._parallel_skeleton(binary, _SHAPES[shape], bool(symmetric), steps, inhibit)


def _prepare_classic(image: ArrayLike) -> np.ndarray:
    """The checks of pink26 for the classic thinnings; a C-contiguous bool array."""
    array = np.asarray(image)
    if array.dtype.kind not in "biu":
        raise TypeError(
            f"unsupported dtype {array.dtype}: expected bool or integer "
            "(any nonzero value is an object point)"
        )
    if array.ndim not in (2, 3):
        raise ValueError(f"expected a 2D or 3D array, got {array.ndim}D")
    if array.ndim != 2:
        raise ValueError(f"expected a 2D array, got {array.ndim}D")
    return array


def zhang_wang_thinning(image: ArrayLike, max_steps: int | None = None) -> NDArray[np.bool_]:
    """Thin a 2D binary image with the Zhang-Wang parallel algorithm.

    In each step, every object pixel that has 2 to 6 object neighbours (among
    its 8 neighbours) and whose neighbours, taken around it, form exactly one
    group of object pixels is removed, all at once, except where the object is
    two pixels thick (according to Pink's source comment, this is Zhang and
    Wang's correction of the older Zhang-Suen algorithm). The steps
    repeat until nothing changes. The object is 8-connected.

    The result is pink26's (Pink's ``lskelzhangwang`` on a copy framed by 2
    pixels of background).

    .. warning::
       This algorithm has no topology proof and Pink states that it may not
       preserve the topology: it can disconnect an object or erase a small
       part of it. It is given to compare with the critical-kernel
       thinnings (:func:`parallel_skeleton`), which are proved.

    Parameters
    ----------
    image : array_like
        2D array of ``bool`` or integers. Any nonzero value is an object
        point.
    max_steps : int or None, default None
        Maximal number of parallel steps; ``None`` (or any negative value)
        runs until no point changes, ``0`` returns a copy of the image.

    Returns
    -------
    numpy.ndarray
        New ``bool`` array with the shape of ``image``.

    Raises
    ------
    TypeError
        If ``image`` has a floating-point dtype or ``max_steps`` is not an
        integer.
    ValueError
        If ``image`` is not a 2D array, has an axis of length zero, or
        ``max_steps`` does not fit in int32.
    digitopo.DigitopoError
        If the image is too large for 32-bit point indices (about 4 x 10^9
        points with the frame; pink26's limit is 2^31 pixels).

    See Also
    --------
    guo_hall_thinning, parallel_skeleton

    References
    ----------
    Y. Y. Zhang, P. S. P. Wang, "A modified parallel thinning algorithm",
    Proc. 9th International Conference on Pattern Recognition, 1988,
    pp. 1023-1025. Pink function: ``lskelzhangwang``.

    Examples
    --------
    A bar 3 pixels thick becomes a thin line inside it:

    >>> import numpy as np, digitopo
    >>> bar = np.zeros((7, 14), dtype=bool)
    >>> bar[2:5, 2:12] = True
    >>> thin = digitopo.skeleton.zhang_wang_thinning(bar)
    >>> bool((thin <= bar).all()) and 0 < int(thin.sum()) < int(bar.sum())
    True
    """
    array = _prepare_classic(image)
    steps = prepare_max_steps(max_steps)
    check_extent(array)
    return _core._zhang_wang_thinning(np.ascontiguousarray(array != 0), steps)


def guo_hall_thinning(
    image: ArrayLike, variant: int = 1, max_steps: int | None = None
) -> NDArray[np.bool_]:
    """Thin a 2D binary image with the Guo-Hall parallel algorithm.

    In each step, every object pixel on the border of the object (it has a
    background 4-neighbour) with more than 2 object neighbours, whose
    neighbours, taken around it, form exactly one group of object pixels, is
    removed, all at once, except some configurations that depend on the
    variant. The steps repeat until nothing changes. The object is
    8-connected.

    The result is pink26's (Pink's ``lskelguohall`` on a copy framed by 2
    pixels of background).

    .. warning::
       Like :func:`zhang_wang_thinning`, these algorithms are not proved to
       preserve the topology: they may disconnect an object or remove a
       component. They are given to compare with the critical-kernel
       thinnings (:func:`parallel_skeleton`), which are proved.

    Parameters
    ----------
    image : array_like
        2D array of ``bool`` or integers. Any nonzero value is an object
        point.
    variant : {1, 2, 3}, default 1
        1: the first algorithm of Guo and Hall (a test on an L-shaped
        configuration two pixels away). 2: three tests on diagonal
        configurations instead. 3: variant 2, and two kinds of end pixels
        are removed too.
    max_steps : int or None, default None
        Maximal number of parallel steps; ``None`` (or any negative value)
        runs until no point changes, ``0`` returns a copy of the image.

    Returns
    -------
    numpy.ndarray
        New ``bool`` array with the shape of ``image``.

    Raises
    ------
    TypeError
        If ``image`` has a floating-point dtype, or ``variant`` or
        ``max_steps`` is not an integer (or ``variant`` does not fit in a C
        int).
    ValueError
        If ``image`` is not a 2D array or has an axis of length zero,
        ``variant`` is not 1, 2 or 3, or ``max_steps`` does not fit in int32.
    digitopo.DigitopoError
        If the image is too large for 32-bit point indices (about 4 x 10^9
        points with the frame; pink26's limit is 2^31 pixels).

    See Also
    --------
    zhang_wang_thinning, parallel_skeleton

    References
    ----------
    Z. Guo, R. W. Hall, "Fast fully parallel thinning algorithms", CVGIP:
    Image Understanding 55(3), 1992, pp. 317-328. Pink function:
    ``lskelguohall`` (variants 1, 2, 3 are the commands 8, 9, 10 of
    ``skelpar``).

    Examples
    --------
    A bar 3 pixels thick becomes a thin line inside it:

    >>> import numpy as np, digitopo
    >>> bar = np.zeros((7, 14), dtype=bool)
    >>> bar[2:5, 2:12] = True
    >>> thin = digitopo.skeleton.guo_hall_thinning(bar)
    >>> bool((thin <= bar).all()) and 0 < int(thin.sum()) < int(bar.sum())
    True
    """
    array = _prepare_classic(image)
    try:
        variant = operator.index(variant)
    except TypeError:
        raise TypeError(f"variant must be an integer, got {type(variant).__name__}") from None
    steps = prepare_max_steps(max_steps)
    if not _INT32_MIN <= variant <= _INT32_MAX:
        # pink26's binding takes a C int: nanobind refuses the call.
        raise TypeError(f"variant {variant} does not fit in a C int")
    check_extent(array)
    if variant not in (1, 2, 3):
        raise ValueError(f"Guo-Hall variant must be 1, 2 or 3, got {variant}")
    return _core._guo_hall_thinning(np.ascontiguousarray(array != 0), variant, steps)
