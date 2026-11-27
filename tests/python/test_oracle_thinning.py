# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
"""Point-by-point comparison of the Zhang-Wang and Guo-Hall thinnings with pink26.

Skipped without pink26.
"""

import numpy as np
import pytest

import digitopo
from conftest import blobs, noise
from digitopo import skeleton

pink26 = pytest.importorskip("pink26")

STEPS = [None, 0, 1, 3, -1, -7]
VARIANTS = [1, 2, 3]


def compare(image, variant, max_steps):
    if variant is None:
        expected = pink26.skeleton.zhang_wang_thinning(image, max_steps)
        ours = skeleton.zhang_wang_thinning(image, max_steps)
    else:
        expected = pink26.skeleton.guo_hall_thinning(image, variant, max_steps)
        ours = skeleton.guo_hall_thinning(image, variant, max_steps)
    assert ours.dtype == expected.dtype == np.bool_
    np.testing.assert_array_equal(ours, expected)


def images(seed, shape):
    yield blobs(seed, shape)
    yield blobs(seed, shape, sigma=4.0, level=0.45)
    yield noise(seed, shape, 0.6)
    yield noise(seed, shape, 0.85)
    yield np.zeros(shape, dtype=bool)
    yield np.ones(shape, dtype=bool)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("variant", [None] + VARIANTS)
def test_thinning(seed, variant):
    for image in images(seed, (53, 71)):
        for steps in STEPS:
            compare(image, variant, steps)


@pytest.mark.parametrize("variant", [None] + VARIANTS)
def test_tiny_and_non_contiguous_images(variant):
    tiny = [np.ones(shape, dtype=bool) for shape in [(1, 1), (1, 5), (5, 1), (2, 2), (3, 3), (2, 7)]]
    base = blobs(11, (60, 80))
    others = [
        base[:, ::2],
        base.T,
        base[::-1, 3:],
        base.astype(np.uint8) * 7,
        np.where(base, -2, 0).astype(np.int64),
        base.tolist(),
    ]
    for image in tiny + others:
        for steps in (None, 1):
            compare(image, variant, steps)


def outcome(function, *args):
    try:
        result = function(*args)
    except (pink26.Pink26Error, digitopo.DigitopoError) as error:
        return ("DigitopoError", str(error))
    except Exception as error:  # noqa: BLE001 - the type is what is compared
        return (type(error).__name__, str(error))
    return ("result", result.tobytes())


IMAGE = np.ones((4, 5), dtype=bool)


@pytest.mark.parametrize(
    "image, variant, max_steps",
    [
        (np.ones((4, 5)), 1, None),
        (np.ones(5, dtype=bool), 1, None),
        (np.ones((2, 3, 4), dtype=bool), 1, None),
        (np.ones((2, 2, 2, 2), dtype=bool), 1, None),
        (np.ones((0, 5), dtype=bool), 1, None),
        (np.ones((0, 5), dtype=bool), 9, None),
        (IMAGE, 0, None),
        (IMAGE, 4, None),
        (IMAGE, -1, 3),
        (IMAGE, 1.0, None),
        (IMAGE, "1", None),
        (IMAGE, 2**40, None),
        (IMAGE, 1, 1.5),
        (IMAGE, 1, "3"),
        (IMAGE, 1, 2**40),
        (IMAGE, 1, -(2**31) - 1),
    ],
)
def test_guo_hall_errors_match_pink26(image, variant, max_steps):
    expected = outcome(pink26.skeleton.guo_hall_thinning, image, variant, max_steps)
    ours = outcome(skeleton.guo_hall_thinning, image, variant, max_steps)
    assert expected[0] != "result"
    if "incompatible function arguments" in expected[1]:
        # A variant outside the C int: nanobind's message names pink26's binding.
        assert ours[0] == expected[0] == "TypeError"
    else:
        assert ours == expected


@pytest.mark.parametrize(
    "image, max_steps",
    [
        (np.ones((4, 5)), None),
        (np.ones(5, dtype=bool), None),
        (np.ones((2, 3, 4), dtype=bool), None),
        (np.ones((5, 0), dtype=bool), None),
        (IMAGE, 1.5),
        (IMAGE, 2**31),
    ],
)
def test_zhang_wang_errors_match_pink26(image, max_steps):
    expected = outcome(pink26.skeleton.zhang_wang_thinning, image, max_steps)
    assert expected[0] != "result"
    assert outcome(skeleton.zhang_wang_thinning, image, max_steps) == expected


def test_accepted_arguments_match_pink26():
    image = blobs(3, (30, 40))
    for variant in (True, np.int64(2), np.uint8(3)):
        compare(image, variant, np.int32(2))
    compare(image, None, np.int64(4))
    compare(image, 1, -(2**31))
    compare(image, None, 2**31 - 1)
