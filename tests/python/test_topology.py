"""Tests of the Python interface against independent NumPy and SciPy references."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from scipy import ndimage as ndi

import digitopo

EIGHT = np.ones((3, 3), dtype=bool)
FOUR = ndi.generate_binary_structure(2, 1)
RING = EIGHT.copy()
RING[1, 1] = False


def is_simple_2d(mask, row, column):
    """Bertrand's topological numbers: T8 = 1 and T4 bar = 1."""
    window = np.pad(mask, 1)[row:row + 3, column:column + 3]
    _, t8 = ndi.label(window & RING, structure=EIGHT)
    background, _ = ndi.label(~window & RING, structure=FOUR)
    t4_bar = len({background[0, 1], background[1, 0],
                  background[1, 2], background[2, 1]} - {0})
    return t8 == 1 and t4_bar == 1


def objects_and_holes(mask):
    objects = ndi.label(mask, structure=EIGHT)[1]
    background, count = ndi.label(np.pad(~mask, 1, constant_values=True), structure=FOUR)
    return objects, count - 1  # the outer background is not a hole


masks = arrays(bool, st.tuples(st.integers(1, 12), st.integers(1, 12)))


@given(masks)
@settings(max_examples=300, deadline=None)
def test_simple_points_match_topological_numbers(mask):
    expected = np.array([[mask[r, c] and is_simple_2d(mask, r, c)
                          for c in range(mask.shape[1])] for r in range(mask.shape[0])],
                        dtype=bool).reshape(mask.shape)
    np.testing.assert_array_equal(digitopo.simple_points(mask), expected)


@given(masks)
@settings(max_examples=300, deadline=None)
def test_thinning_preserves_objects_and_holes(mask):
    thin = digitopo.thin(mask)
    assert not (thin & ~mask).any()
    assert objects_and_holes(thin) == objects_and_holes(mask)
    assert not digitopo.simple_points(thin).any()


@given(masks)
@settings(max_examples=300, deadline=None)
def test_euler_characteristic_is_objects_minus_holes(mask):
    objects, holes = objects_and_holes(mask)
    assert digitopo.euler_characteristic(mask) == objects - holes


def test_keep_points_are_not_removed():
    mask = np.zeros((9, 9), dtype=bool)
    mask[2:7, 2:7] = True
    keep = np.zeros_like(mask)
    keep[2, 2] = keep[6, 6] = True
    thin = digitopo.thin(mask, keep)
    assert thin[2, 2] and thin[6, 6]
    assert digitopo.euler_characteristic(thin) == 1


def test_integer_input_and_wrong_dimension():
    assert digitopo.simple_points(np.eye(4, dtype=np.uint8)).dtype == bool
    with pytest.raises(ValueError):
        digitopo.simple_points(np.zeros(5))
