"""Point-by-point comparison with pink26, the C reference. Skipped without pink26."""

import numpy as np
import pytest

from conftest import blobs, noise
from digitopo import skeleton, topology

pink26 = pytest.importorskip("pink26")

CASES = [((40, 52), 4), ((40, 52), 8), ((14, 16, 18), 6), ((14, 16, 18), 26)]
SEEDS = range(6)


def images(seed, shape):
    yield blobs(seed, shape)
    yield noise(seed, shape, 0.6)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("shape, connectivity", CASES)
@pytest.mark.parametrize(
    "name", ["simple_points", "point_types", "end_points", "curve_points", "junction_points"]
)
def test_per_point_functions(seed, shape, connectivity, name):
    for mask in images(seed, shape):
        expected = getattr(pink26.topology, name)(mask, connectivity)
        np.testing.assert_array_equal(getattr(topology, name)(mask, connectivity), expected)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("shape, connectivity", CASES)
def test_topological_numbers(seed, shape, connectivity):
    for mask in images(seed, shape):
        for ours, theirs in zip(topology.topological_numbers(mask, connectivity),
                                pink26.topology.topological_numbers(mask, connectivity)):
            np.testing.assert_array_equal(ours, theirs)


@pytest.mark.parametrize("seed", SEEDS)
def test_point_classes_3d(seed):
    for mask in images(seed, (14, 16, 18)):
        np.testing.assert_array_equal(topology.point_classes_3d(mask, 26),
                                      pink26.topology.point_classes_3d(mask, 26))


def priorities(seed, shape):
    """None (distance map), a random integer priority, a float priority to rank."""
    rng = np.random.default_rng(seed + 100)
    return [None, rng.integers(0, 20, shape).astype(np.int32), rng.random(shape)]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("shape, connectivity", CASES)
@pytest.mark.parametrize("name", ["ultimate_skeleton", "curvilinear_skeleton"])
def test_skeletons(seed, shape, connectivity, name):
    mask = blobs(seed, shape)
    inhibit = noise(seed + 50, shape, 0.02) & mask
    for priority in priorities(seed, shape):
        for inhib in (None, inhibit):
            expected = getattr(pink26.skeleton, name)(mask, connectivity, priority, inhib)
            ours = getattr(skeleton, name)(mask, connectivity, priority, inhib)
            np.testing.assert_array_equal(ours, expected)
