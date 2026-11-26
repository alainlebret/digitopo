# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
"""Sequential homotopic skeletons of binary images (2D and 3D).

The functions and parameters are those of ``pink26.skeleton``, and the
results are the same point by point: digitopo examines the points in the
order of Pink's lskelubp2, lskelubp3d2, lskelcurv and lskelcurv3d.

A homotopic thinning removes simple points one at a time, so the result has
the topology of the input. Among the simple points, the one with the lowest
*priority* goes first; by default the priority is the squared Euclidean
distance to the background, so the object is peeled from its boundary
inwards. Points of *inhibit* are never removed. The outside of the array is
background.

References
----------
G. Bertrand, M. Couprie, "Transformations topologiques discretes", in
Geometrie discrete et images numeriques (D. Coeurjolly, A. Montanvert,
J.-M. Chassery, eds), Hermes, 2007, pp. 187-209.
"""

from __future__ import annotations

import operator

import numpy as np
from numpy.typing import ArrayLike

from digitopo import _core
from digitopo._checks import DigitopoError, prepare_image, prepare_mask

__all__ = ["ultimate_skeleton", "curvilinear_skeleton", "parallel_skeleton"]

_INT32_MIN = int(np.iinfo(np.int32).min)
_INT32_MAX = int(np.iinfo(np.int32).max)
# Pink's curvilinear keys are 30 * priority + d with d <= 44 in int32.
_PASS_THROUGH_MIN = -(-_INT32_MIN // 30)  # C division truncates toward zero
_PASS_THROUGH_MAX = (_INT32_MAX - 44) // 30


def _prepare_priority(priority: ArrayLike | None, shape: tuple[int, ...], curvilinear: bool):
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
    if kind in "iu" and array.dtype not in (np.uint8, np.int32):
        if array.size and (int(array.min()) < _INT32_MIN or int(array.max()) > _INT32_MAX):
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


def _run(function, image, connectivity, priority, inhibit, curvilinear):
    binary, connectivity = prepare_image(image, connectivity)
    priority = _prepare_priority(priority, binary.shape, curvilinear)
    inhibit = prepare_mask("inhibit", inhibit, binary.shape)
    return function(binary, connectivity, priority, inhibit)


def ultimate_skeleton(
    image: ArrayLike,
    connectivity: int,
    priority: ArrayLike | None = None,
    inhibit: ArrayLike | None = None,
) -> np.ndarray:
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
) -> np.ndarray:
    """Compute the curvilinear homotopic skeleton of a binary image.

    The same thinning as :func:`ultimate_skeleton`, except that the points
    where the object is locally a curve (``T > 1``) are kept as well, so the
    branches stay as thin curves. As in Pink, the ends of the curves may move
    inward, and the transformation is not idempotent: on a curve one pixel
    thick, the end points are simple and are removed.

    In 3D, Pink orders the points by ``30 * priority + d``, where ``d``
    codes the background face neighbours: the differences between the
    priority values matter, not only their order.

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
) -> np.ndarray:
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

    The functions, parameters and results are those of
    ``pink26.skeleton.parallel_skeleton``: Pink's lskelMK2, lskelNK2b and
    lskelCK2 in 2D. ``connectivity`` must be 8 (2D) or 26 (3D).
    ``max_steps``: ``None`` or a negative value runs until stability, ``0``
    returns a copy, ``k`` runs at most ``k`` steps. ``inhibit``: object
    points that are never removed.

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
    if max_steps is None:
        steps = -1
    else:
        try:
            steps = operator.index(max_steps)
        except TypeError:
            raise TypeError(
                f"max_steps must be an integer or None, got {type(max_steps).__name__}"
            ) from None
        steps = max(steps, -1)
    if (array.ndim, shape, bool(symmetric)) not in _PROVIDED:
        raise DigitopoError(
            f"parallel_skeleton does not provide shape={shape!r} with symmetric={bool(symmetric)} "
            f"in {array.ndim}D"
        )
    binary = np.ascontiguousarray(array != 0)
    inhibit = prepare_mask("inhibit", inhibit, binary.shape)
    return _core._parallel_skeleton(binary, _SHAPES[shape], bool(symmetric), steps, inhibit)
