# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
"""Measurements on skeletons: branches and their lengths (2D and 3D).

This module is an addition of digitopo; it has no equivalent in pink26.

A thin skeleton (for example the result of
:func:`digitopo.skeleton.parallel_skeleton` with ``shape="curvilinear"``)
is cut into branches at its nodes:

* an *end point* has exactly one skeleton neighbour;
* a *junction* is a connected group of points with three skeleton
  neighbours or more: when two branches leave a junction through two sides
  of a pixel that share a corner, several neighbouring points have three
  neighbours, and they form one junction.

A branch is the chain of points between two nodes, both included. Its
length is the sum of the Euclidean distances between the centres of its
successive points, in the units of ``spacing``: a step along an axis
counts ``spacing[axis]``, a diagonal step the square root of the sum of the
squares. This chain length overestimates oblique curves by a few percent
(up to about 8 % for a straight line at 22.5 degrees in 2D).

Two points of the skeleton are linked when they are neighbours for the
connectivity and no other skeleton point lies in the box that they span
(the *m-adjacency* of Gonzalez and Woods, extended to 3D): a staircase of
an 8-connected skeleton is then a chain, not a row of junctions.

A hole may be surrounded by junction points only, for example a one-pixel
hole in the skeleton of a noisy image. Each such hole gives an INTERNAL
branch from the junction to itself: the closed path round the hole through
the junction points. The branches thus keep the cycles of the skeleton, one
independent loop per hole (per tunnel in 3D).
"""

from __future__ import annotations

import enum
import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from digitopo import _core
from digitopo._checks import prepare_image
from digitopo.skeleton import ultimate_skeleton
from digitopo.topology import end_points

__all__ = ["BranchKind", "Branches", "branches", "prune"]


class BranchKind(enum.IntEnum):
    """Kind of a branch, as stored in :attr:`Branches.kind`.

    TERMINAL (1): from an end point to a junction. INTERNAL (2): between two
    junctions, possibly the same one (a loop on a junction, including the
    path round a hole surrounded by junction points only). ISOLATED (3):
    between two end points (a lone curve), or a single point. CYCLE (4): a
    closed curve with no end point and no junction.
    """

    TERMINAL = 1
    INTERNAL = 2
    ISOLATED = 3
    CYCLE = 4


@dataclass(frozen=True)
class Branches:
    """Branches of a skeleton, as returned by :func:`branches`.

    Attributes
    ----------
    start, end : numpy.ndarray
        ``(n, ndim)`` integer coordinates of the first and last point of each
        branch. A TERMINAL branch starts at its end point. For a CYCLE, the
        start and the end are the same point.
    length : numpy.ndarray
        ``(n,)`` lengths, in the units of ``spacing``.
    kind : numpy.ndarray
        ``(n,)`` ``uint8`` codes of :class:`BranchKind`.
    paths : list of numpy.ndarray
        For each branch, the ``(m, ndim)`` coordinates of its points, in order.
    labels : numpy.ndarray
        ``int32`` image of the shape of the skeleton: 0 outside the
        skeleton, ``k`` on the points of branch ``k - 1`` (labels start at 1),
        -1 on the junction points, which belong to several branches.
    skeleton : numpy.ndarray
        The ``bool`` skeleton that was measured: the input, thinned when
        ``thin=True``.
    """

    start: np.ndarray
    end: np.ndarray
    length: np.ndarray
    kind: np.ndarray
    paths: list[NDArray[np.intp]]
    labels: np.ndarray
    skeleton: np.ndarray

    def __len__(self) -> int:
        return len(self.length)

    def count(self, kind: BranchKind) -> int:
        """Number of branches of the given kind."""
        return int((self.kind == kind).sum())


def branches(
    skeleton: ArrayLike,
    connectivity: int,
    *,
    spacing: ArrayLike | None = None,
    thin: bool = True,
) -> Branches:
    """Cut a thin skeleton into branches and measure them.

    Parameters
    ----------
    skeleton : array_like
        2D or 3D array of ``bool`` or integers; any nonzero value is a
        skeleton point. It should be thin (one point wide), as given by the
        skeletons of :mod:`digitopo.skeleton`; on a thick object nearly every
        point is a junction.
    connectivity : int
        Adjacency of the skeleton points: 4 or 8 in 2D, 6 or 26 in 3D. Use
        the connectivity used to compute the skeleton.
    spacing : array_like, optional
        Physical size of a step along each axis, for example the voxel size
        ``(dz, dy, dx)`` of a volume. By default 1 on every axis.
    thin : bool, default True
        Thin the skeleton first: remove its simple points, except its end
        points (:func:`digitopo.skeleton.ultimate_skeleton` with the end
        points inhibited). The topology and the end points are kept; the
        points that make a curve two points thick, or a 2 x 2 block, go.
        The symmetric parallel skeletons keep such points, which would
        otherwise appear as junctions or small cycles. Set ``False`` for a
        skeleton that is already thin.

    Returns
    -------
    Branches

    Warns
    -----
    UserWarning
        When a component of the skeleton is made of junction points only and
        surrounds no hole (a block, or the surface left round a cavity): it
        is not a thin curve and gives no branch. Its points are labelled -1.

    Raises
    ------
    TypeError
        If ``skeleton`` has a floating-point dtype or ``connectivity`` is not an integer.
    ValueError
        If ``skeleton`` is not 2D or 3D, has an empty axis, or ``connectivity`` does
        not exist in its dimension, or ``spacing`` does not hold one positive
        finite value per axis.
    digitopo.DigitopoError
        If ``connectivity`` is 18, or the image is too large for the core.

    Examples
    --------
    A "Y" with three branches of 3 pixels around a centre:

    >>> import numpy as np, digitopo
    >>> y = np.zeros((11, 11), dtype=bool)
    >>> y[5, 5] = True
    >>> for k in (1, 2, 3):
    ...     y[5 + k, 5] = y[5 - k, 5 - k] = y[5 - k, 5 + k] = True
    >>> b = digitopo.measure.branches(y, 8)
    >>> len(b), b.count(digitopo.measure.BranchKind.TERMINAL)
    (3, 3)
    >>> np.round(np.sort(b.length), 3).tolist()
    [3.0, 4.243, 4.243]
    """
    binary, connectivity = prepare_image(skeleton, connectivity)
    if thin:
        binary = ultimate_skeleton(binary, connectivity, inhibit=end_points(binary, connectivity))
    if spacing is None:
        steps = np.ones(binary.ndim)
    else:
        steps = np.asarray(spacing, dtype=np.float64).reshape(-1)
        if steps.shape != (binary.ndim,):
            raise ValueError(f"spacing must have {binary.ndim} values, got {steps.size}")
        if not np.all(np.isfinite(steps)) or np.any(steps <= 0):
            raise ValueError("spacing must hold positive finite values")
    points, counts, kinds, lengths, labels, bare = _core._branches(
        binary, connectivity, steps.tolist()
    )
    if bare:
        warnings.warn(
            f"{bare} component(s) of the skeleton have no branch: they are made of points "
            "with three neighbours or more and surround no hole (a block or a surface, "
            "not a thin curve); their points are labelled -1",
            stacklevel=2,
        )
    coordinates = (
        np.stack(np.unravel_index(points, binary.shape), axis=1)
        if len(points)
        else (np.zeros((0, binary.ndim), dtype=np.intp))
    )
    bounds = np.concatenate([[0], np.cumsum(counts)]).astype(np.intp)
    paths = [coordinates[bounds[k] : bounds[k + 1]] for k in range(len(counts))]
    start = np.array([p[0] for p in paths], dtype=np.intp).reshape(-1, binary.ndim)
    end = np.array(
        [p[0] if kind == BranchKind.CYCLE else p[-1] for p, kind in zip(paths, kinds, strict=True)],
        dtype=np.intp,
    ).reshape(-1, binary.ndim)
    return Branches(
        start=start,
        end=end,
        length=lengths,
        kind=kinds,
        paths=paths,
        labels=labels,
        skeleton=binary,
    )


def prune(
    skeleton: ArrayLike,
    connectivity: int,
    min_length: float,
    *,
    spacing: ArrayLike | None = None,
    thin: bool = True,
) -> NDArray[np.bool_]:
    """Remove the short terminal branches (spurs) of a skeleton.

    One pass: every TERMINAL branch shorter than ``min_length`` (in the
    units of ``spacing``) loses its points, except its junction point. The
    other branches are kept: removing an ISOLATED branch would delete an
    object, an INTERNAL or CYCLE branch would cut the network or open a
    cycle. The topology of the skeleton therefore does not change. Small
    noise on the boundary of an object gives such spurs; a branch that
    becomes terminal after a pass can be removed by calling ``prune`` again.

    With ``thin=True`` (the default), the junction point of an 8-connected
    line is simple and the thinning removes it first: the junction moves
    one pixel into the spur, and a bump of one pixel remains after pruning.

    Parameters
    ----------
    skeleton : array_like
        2D or 3D thin skeleton (``bool`` or integers).
    connectivity : int
        4 or 8 in 2D, 6 or 26 in 3D, as for :func:`branches`.
    min_length : float
        Terminal branches strictly shorter than this length are removed.
    spacing : array_like, optional
        Physical size of a step along each axis, as for :func:`branches`.
    thin : bool, default True
        As for :func:`branches`: thin the skeleton first.

    Returns
    -------
    numpy.ndarray
        New ``bool`` array: the (thinned) skeleton without its short spurs.

    Raises
    ------
    TypeError
        If ``skeleton`` has a floating-point dtype or ``connectivity`` is not an integer.
    ValueError
        If ``skeleton`` is not 2D or 3D, has an empty axis, or ``connectivity`` does
        not exist in its dimension, ``spacing`` does not hold one positive
        finite value per axis, or ``min_length`` is negative or not finite.
    digitopo.DigitopoError
        If ``connectivity`` is 18, or the image is too large for the core.

    Examples
    --------
    A segment of 21 pixels with a spur of 2 pixels in its middle:

    >>> import numpy as np, digitopo
    >>> skeleton = np.zeros((9, 25), dtype=bool)
    >>> skeleton[5, 2:23] = True
    >>> skeleton[3:5, 12] = True
    >>> pruned = digitopo.measure.prune(skeleton, 8, min_length=3)
    >>> int(skeleton.sum()), int(pruned.sum())
    (23, 21)
    >>> len(digitopo.measure.branches(pruned, 8))
    1
    """
    if not np.isfinite(min_length) or min_length < 0:
        raise ValueError(f"min_length must be a non-negative finite number, got {min_length}")
    measured = branches(skeleton, connectivity, spacing=spacing, thin=thin)
    result = measured.skeleton.copy()
    for path, length, kind in zip(measured.paths, measured.length, measured.kind, strict=True):
        if kind == BranchKind.TERMINAL and length < min_length:
            # The path runs from the end point to the junction: keep the junction.
            result[tuple(path[:-1].T)] = False
    return result
