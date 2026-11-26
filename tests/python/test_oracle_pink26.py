"""Differential tests against pink26, the C reference. Skipped without pink26."""

import numpy as np
import pytest
from scipy import ndimage as ndi

import digitopo

pink26 = pytest.importorskip("pink26")


@pytest.mark.parametrize("seed", range(20))
def test_simple_points_2d_match_pink26(seed):
    rng = np.random.default_rng(seed)
    mask = ndi.gaussian_filter(rng.random((64, 64)), 2) > 0.5
    expected = pink26.topology.simple_points(mask, connectivity=8) != 0
    np.testing.assert_array_equal(digitopo.simple_points(mask), expected)


@pytest.mark.parametrize("seed", range(10))
def test_simple_points_3d_match_pink26(seed):
    rng = np.random.default_rng(seed)
    volume = ndi.gaussian_filter(rng.random((24, 24, 24)), 2) > 0.5
    expected = pink26.topology.simple_points(volume, connectivity=26) != 0
    np.testing.assert_array_equal(digitopo.simple_points(volume), expected)
