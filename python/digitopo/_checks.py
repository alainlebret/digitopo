# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
"""Argument checks shared by the modules (same rules and messages as pink26)."""

from __future__ import annotations

import operator

import numpy as np
from numpy.typing import ArrayLike


class DigitopoError(ValueError):
    """An argument that digitopo does not support (for example connectivity 18)."""


_CONNECTIVITIES = {2: (4, 8), 3: (6, 26), 4: (8, 80)}


def prepare_image(image: ArrayLike, connectivity: int, dims=(2, 3)) -> tuple[np.ndarray, int]:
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
        raise DigitopoError(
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
