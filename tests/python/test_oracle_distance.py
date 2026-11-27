# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
"""Point-by-point comparison of digitopo.distance with pink26. Skipped without pink26."""

import numpy as np
import pytest

import digitopo
from conftest import blobs, noise
from digitopo import distance

pink26 = pytest.importorskip("pink26")

KINDS_2D = ["squared_euclidean", "chamfer", "d4", "d8"]
KINDS_3D = ["squared_euclidean", "d6", "d18", "d26"]
ALL_KINDS = sorted(set(KINDS_2D + KINDS_3D))


def compare(image, kind):
    expected = pink26.distance.distance_map(image, kind)
    ours = distance.distance_map(image, kind)
    assert ours.dtype == expected.dtype == np.int32
    assert ours.shape == expected.shape
    np.testing.assert_array_equal(ours, expected)


def images(seed, shape):
    yield blobs(seed, shape)
    yield blobs(seed, shape, sigma=4.0, level=0.45)  # wide blobs, large distances
    yield noise(seed, shape, 0.7)
    yield np.zeros(shape, dtype=bool)
    yield np.ones(shape, dtype=bool)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("kind", KINDS_2D)
def test_distance_2d(seed, kind):
    for image in images(seed, (61, 47)):
        compare(image, kind)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("kind", KINDS_3D)
def test_distance_3d(seed, kind):
    for image in images(seed, (17, 20, 23)):
        compare(image, kind)


@pytest.mark.parametrize("shape", [(1, 1), (1, 6), (6, 1), (2, 2), (1, 1, 1), (1, 5, 1), (3, 1, 4)])
def test_tiny_images(shape):
    kinds = KINDS_2D if len(shape) == 2 else KINDS_3D
    for kind in kinds:
        for image in (np.ones(shape, dtype=bool), noise(len(shape), shape, 0.5)):
            compare(image, kind)


def test_dtypes_and_non_contiguous_arrays():
    base = blobs(7, (40, 60))
    rng = np.random.default_rng(7)
    values = np.where(base, rng.integers(-3, 4, base.shape), 0)
    for image in (
        base.astype(np.uint8) * 200,
        values.astype(np.int64),
        values.astype(np.int8),
        base[:, ::2],
        base.T,
        base[::-1, 5:],
        values.astype(np.uint16)[::3, ::2],
    ):
        for kind in KINDS_2D:
            compare(image, kind)
    volume = blobs(8, (12, 14, 16))
    for image in (volume[:, ::2, :], volume.transpose(2, 0, 1), volume.astype(np.int32) * -1):
        for kind in KINDS_3D:
            compare(image, kind)
    compare(base.tolist(), "d8")  # array_like


def outcome(function, *args):
    try:
        result = function(*args)
    except (pink26.Pink26Error, digitopo.DigitopoError) as error:
        return ("DigitopoError", str(error))
    except Exception as error:  # noqa: BLE001 - the type is what is compared
        return (type(error).__name__, str(error))
    return ("result", result.tobytes())


@pytest.mark.parametrize(
    "image, kind",
    [
        (np.ones((3, 3), dtype=bool), "euclidean"),
        (np.ones((3, 3), dtype=bool), 0),
        (np.ones((3, 3), dtype=bool), None),
        (np.ones((3, 3)), "d4"),
        (np.ones((3, 3), dtype=np.complex64), "d4"),
        (np.ones(4, dtype=bool), "d4"),
        (np.ones((2, 2, 2, 2), dtype=bool), "squared_euclidean"),
        (np.ones((0, 3), dtype=bool), "d4"),
        (np.ones((3, 0, 2), dtype=bool), "chamfer"),
        (np.ones((3, 0, 2), dtype=bool), "d6"),
    ]
    + [(np.ones((3, 4), dtype=bool), kind) for kind in KINDS_3D[1:]]
    + [(np.ones((2, 3, 4), dtype=bool), kind) for kind in KINDS_2D[1:]],
)
def test_errors_match_pink26(image, kind):
    expected = outcome(pink26.distance.distance_map, image, kind)
    assert expected[0] != "result"
    assert outcome(distance.distance_map, image, kind) == expected


def test_every_kind_is_known():
    assert ALL_KINDS == sorted(pink26.distance._KINDS)
    assert distance._KINDS == pink26.distance._KINDS
