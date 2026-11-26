"""Properties of digitopo.skeleton that do not need pink26."""

import numpy as np
import pytest

from conftest import blobs
from digitopo import skeleton, topology

CASES = [((48, 60), 4), ((48, 60), 8), ((18, 20, 22), 6), ((18, 20, 22), 26)]


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("shape, connectivity", CASES)
@pytest.mark.parametrize("function", [skeleton.ultimate_skeleton, skeleton.curvilinear_skeleton])
def test_skeleton_keeps_topology_and_is_a_subset(seed, shape, connectivity, function):
    mask = blobs(seed, shape)
    result = function(mask, connectivity)
    assert not (result & ~mask).any()
    assert topology.topology(result, connectivity) == topology.topology(mask, connectivity)


@pytest.mark.parametrize("shape, connectivity", CASES)
def test_ultimate_skeleton_has_no_simple_point_left(shape, connectivity):
    result = skeleton.ultimate_skeleton(blobs(0, shape), connectivity)
    assert not topology.simple_points(result, connectivity).any()


def test_inhibit_and_priority_arguments():
    y, x = np.ogrid[-6:7, -6:7]
    disk = x**2 + y**2 <= 25
    inhibit = np.zeros_like(disk)
    inhibit[6, 1] = True
    assert skeleton.ultimate_skeleton(disk, 8, inhibit=inhibit)[6, 1]
    # A non-integer priority is replaced by its rank: same result as the rank.
    ramp = np.arange(disk.size, dtype=np.float64).reshape(disk.shape) / 7.0
    rank = np.arange(disk.size, dtype=np.int32).reshape(disk.shape)
    assert np.array_equal(skeleton.ultimate_skeleton(disk, 8, priority=ramp),
                          skeleton.ultimate_skeleton(disk, 8, priority=rank))
    with pytest.raises(TypeError):
        skeleton.ultimate_skeleton(disk, 8, priority=disk)
    with pytest.raises(ValueError):
        skeleton.ultimate_skeleton(disk, 8, priority=np.full(disk.shape, np.nan))
