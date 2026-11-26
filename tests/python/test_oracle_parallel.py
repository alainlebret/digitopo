"""Point-by-point comparison of parallel_skeleton with pink26. Skipped without pink26."""

import numpy as np
import pytest

from conftest import blobs, noise
from digitopo import skeleton

pink26 = pytest.importorskip("pink26")

VARIANTS_2D = [("ultimate", True), ("ultimate", False), ("curvilinear", True)]
VARIANTS_3D = [("ultimate", True), ("ultimate", False), ("curvilinear", True),
               ("curvilinear", False), ("surface", True)]


def compare(mask, connectivity, shape, symmetric, inhibit, max_steps):
    expected = pink26.skeleton.parallel_skeleton(mask, connectivity, shape, symmetric,
                                                 max_steps, inhibit)
    ours = skeleton.parallel_skeleton(mask, connectivity, shape, symmetric, max_steps, inhibit)
    np.testing.assert_array_equal(ours, expected)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("shape, symmetric", VARIANTS_2D)
def test_parallel_2d(seed, shape, symmetric):
    for mask in (blobs(seed, (48, 60)), noise(seed, (30, 34), 0.6)):
        inhibit = noise(seed + 50, mask.shape, 0.02)
        for inhib in (None, inhibit):
            for steps in (None, 1, 3):
                compare(mask, 8, shape, symmetric, inhib, steps)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("shape, symmetric", VARIANTS_3D)
def test_parallel_3d(seed, shape, symmetric):
    for mask in (blobs(seed, (16, 18, 20)), noise(seed, (10, 11, 12), 0.6)):
        inhibit = noise(seed + 50, mask.shape, 0.02)
        for inhib in (None, inhibit):
            for steps in (None, 1, 3):
                compare(mask, 26, shape, symmetric, inhib, steps)
