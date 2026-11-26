"""digitopo.topology against independent references (NumPy, SciPy, scikit-image)."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from scipy import ndimage as ndi
from skimage.measure import euler_number

from conftest import blobs, noise
from digitopo import DigitopoError, topology

EIGHT = np.ones((3, 3), dtype=bool)
FOUR = ndi.generate_binary_structure(2, 1)
RING = EIGHT.copy()
RING[1, 1] = False


def numbers_2d_8(mask, row, column):
    """Bertrand's T8 and T4 bar, as in recipe-157 of the howto."""
    window = np.pad(mask, 1)[row:row + 3, column:column + 3]
    _, t8 = ndi.label(window & RING, structure=EIGHT)
    background, _ = ndi.label(~window & RING, structure=FOUR)
    t4_bar = len({background[0, 1], background[1, 0], background[1, 2], background[2, 1]} - {0})
    return t8, t4_bar


masks_2d = arrays(bool, st.tuples(st.integers(1, 10), st.integers(1, 10)))


@given(masks_2d)
@settings(max_examples=200, deadline=None)
def test_numbers_and_simple_points_2d(mask):
    t, t_bar = topology.topological_numbers(mask, 8)
    simple = topology.simple_points(mask, 8)
    for r, c in np.ndindex(mask.shape):
        assert (t[r, c], t_bar[r, c]) == numbers_2d_8(mask, r, c)
        assert simple[r, c] == (mask[r, c] and (t[r, c], t_bar[r, c]) == (1, 1))


@given(masks_2d)
@settings(max_examples=200, deadline=None)
def test_small_connectivity_is_the_dual(mask):
    # (T4, T8 bar) of X at p equal (T4 bar, T8) of the complement at p, away
    # from the border of the array (the outside is background for both).
    t, t_bar = topology.topological_numbers(mask, 4)
    dual_t, dual_t_bar = topology.topological_numbers(~mask, 8)
    inside = (slice(1, -1), slice(1, -1))
    np.testing.assert_array_equal(t[inside], dual_t_bar[inside])
    np.testing.assert_array_equal(t_bar[inside], dual_t[inside])


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("shape, connectivities", [((40, 50), (4, 8)), ((16, 18, 20), (6, 26))])
def test_euler_matches_scikit_image(seed, shape, connectivities):
    for make in (blobs, noise):
        mask = make(seed, shape)
        for connectivity, skimage_connectivity in zip(connectivities, (1, len(shape))):
            assert topology.euler_characteristic(mask, connectivity) == euler_number(
                mask, connectivity=skimage_connectivity
            )


@pytest.mark.parametrize("seed", range(10))
def test_topology_counts_components_with_scipy(seed):
    for shape, small, large in [((40, 50), 4, 8), ((16, 18, 20), 6, 26)]:
        mask = blobs(seed, shape)
        full = np.ones((3,) * len(shape), dtype=bool)
        face = ndi.generate_binary_structure(len(shape), 1)
        for connectivity, own, other in [(large, full, face), (small, face, full)]:
            result = topology.topology(mask, connectivity)
            objects = ndi.label(mask, own)[1]
            enclosed = ndi.label(np.pad(~mask, 1, constant_values=True), other)[1] - 1
            assert result.objects == objects
            if len(shape) == 2:
                assert (result.holes, result.cavities) == (enclosed, 0)
            else:
                assert result.cavities == enclosed
            assert result.euler == result.objects - result.holes + result.cavities
            assert result.euler == topology.euler_characteristic(mask, connectivity)


def test_simple_points_4d():
    mask = np.zeros((3, 3, 3, 3), dtype=bool)
    mask[1, 1, 1, :] = True  # a segment of three points
    simple = topology.simple_points(mask, 80)
    assert simple[1, 1, 1].tolist() == [True, False, True]


def test_arguments():
    with pytest.raises(TypeError):
        topology.simple_points(np.zeros((3, 3)), 8)
    with pytest.raises(DigitopoError):
        topology.simple_points(np.zeros((3, 3, 3), dtype=bool), 18)
    with pytest.raises(ValueError):
        topology.simple_points(np.zeros((3, 3), dtype=bool), 6)
    with pytest.raises(ValueError):
        topology.topology(np.zeros(5, dtype=bool), 8)
    assert topology.topology(np.eye(4, dtype=np.uint8), 4) == (4, 0, 0, 4)
