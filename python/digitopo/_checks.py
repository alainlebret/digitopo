# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
"""Argument checks shared by the modules (same rules and messages as pink26)."""

from __future__ import annotations

import operator

import numpy as np
from numpy.typing import ArrayLike, NDArray


class DigitopoError(ValueError):
    """An input that digitopo cannot process, although it is valid in principle.

    The rule of pink26's ``Pink26Error``: connectivity 18 where an operator
    does not handle it, a variant that Pink does not provide, an image too
    large for the core, a distance that overflows, a malformed file. An
    invalid value (a connectivity that does not exist in the dimension, a
    negative label, a value out of range) raises a plain ``ValueError``.
    ``DigitopoError`` derives from ``ValueError``, so ``except ValueError``
    catches both.
    """


_CONNECTIVITIES = {2: (4, 8), 3: (6, 26), 4: (8, 80)}
_INT32_MIN = int(np.iinfo(np.int32).min)
_INT32_MAX = int(np.iinfo(np.int32).max)


# Largest number of points of an image with its frame of 2 points on every
# side (the core stores point indices in uint32): MAX_POINTS of the crate.
_MAX_POINTS = 2**32 - 2


def check_extent(array: np.ndarray) -> None:
    """Refuse an empty axis, as pink26's binding does, and an image too large
    for the core, before any conversion copies it."""
    for axis, size in enumerate(array.shape):
        if size == 0:
            raise ValueError(f"shape[{axis}] = {size} must be positive")
    framed = 1
    for size in array.shape:
        framed *= size + 4
    if framed > _MAX_POINTS:
        raise DigitopoError(
            f"image has {framed} points with its frame of 2 points on every side, "
            f"at most {_MAX_POINTS} are supported"
        )


def prepare_max_steps(max_steps: int | None) -> int:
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


def prepare_image(
    image: ArrayLike, connectivity: int, dims: tuple[int, ...] = (2, 3)
) -> tuple[NDArray[np.bool_], int]:
    """Return a C-contiguous bool array and the connectivity as an int."""
    array = np.asarray(image)
    if array.dtype.kind not in "biu":
        raise TypeError(
            f"unsupported dtype {array.dtype}: expected bool or integer "
            "(any nonzero value is an object point)"
        )
    if array.ndim not in dims:
        expected = " or ".join(f"{d}D" for d in dims)
        raise ValueError(f"expected a {expected} array, got {array.ndim}D")
    check_extent(array)
    try:
        connectivity = operator.index(connectivity)
    except TypeError:
        raise TypeError(
            f"connectivity must be an integer, got {type(connectivity).__name__}"
        ) from None
    if array.ndim == 3 and connectivity == 18:
        raise DigitopoError("connectivity 18 is not supported: use 6 or 26")
    if connectivity not in _CONNECTIVITIES[array.ndim]:
        allowed = " or ".join(map(str, _CONNECTIVITIES[array.ndim]))
        raise ValueError(
            f"connectivity {connectivity} is not defined for a {array.ndim}D image: use {allowed}"
        )
    return np.ascontiguousarray(array != 0), connectivity


def prepare_mask(name: str, mask: ArrayLike | None, shape: tuple[int, ...]) -> np.ndarray | None:
    """Return None or a C-contiguous bool array of the given shape."""
    if mask is None:
        return None
    array = np.asarray(mask)
    if array.dtype.kind not in "biu":
        raise TypeError(
            f"unsupported {name} dtype {array.dtype}: expected bool or integer "
            f"(any nonzero value is an {name}ed point)"
        )
    if array.shape != shape:
        raise ValueError(f"{name} has shape {array.shape}, expected the shape of the image {shape}")
    return np.ascontiguousarray(array != 0)
