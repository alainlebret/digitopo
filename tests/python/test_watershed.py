"""Properties of digitopo.watershed that do not need pink26."""

import numpy as np
import pytest
from scipy import ndimage as ndi

from digitopo import watershed

CASES = [((32, 40), 4), ((32, 40), 8), ((10, 12, 14), 6), ((10, 12, 14), 26)]


def relief(seed, shape):
    smooth = ndi.gaussian_filter(np.random.default_rng(seed).random(shape), 2)
    return (255 * (smooth - smooth.min()) / np.ptp(smooth)).astype(np.uint8)


def structure(ndim, connectivity):
    return ndi.generate_binary_structure(ndim, 1 if connectivity in (4, 6) else ndim)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("shape, connectivity", CASES)
def test_watershed_lowers_keeps_minima_and_is_idempotent(seed, shape, connectivity):
    image = relief(seed, shape)
    result = watershed.topological_watershed(image, connectivity)
    assert (result <= image).all()
    s = structure(len(shape), connectivity)
    minima = lambda f: ndi.label(f == ndi.grey_erosion(f, footprint=s), s)[1]  # noqa: E731
    assert ndi.label(ndi.minimum_filter(image, footprint=s) == image, s)[1] >= 1
    np.testing.assert_array_equal(watershed.topological_watershed(result, connectivity), result)
    assert minima(result) >= 1


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("shape, connectivity", CASES)
def test_each_basin_holds_one_marker_region(seed, shape, connectivity):
    image = relief(seed, shape)
    rng = np.random.default_rng(seed)
    markers = np.zeros(shape, dtype=bool)
    markers.flat[rng.choice(markers.size, 5, replace=False)] = True
    lines = watershed.watershed_lines(image, markers, connectivity)
    assert not (lines & markers).any()
    s = structure(len(shape), connectivity)
    basins, count = ndi.label(~lines, s)
    regions = ndi.label(markers | (image == 0), s)[0]
    for basin in range(1, count + 1):
        assert len(set(np.unique(regions[(basins == basin) & markers]))) == 1


def test_arguments():
    image = np.zeros((4, 4), dtype=np.uint8)
    with pytest.raises(TypeError):
        watershed.topological_watershed(image.astype(bool), 4)
    with pytest.raises(ValueError):
        watershed.topological_watershed(image, 6)
    with pytest.raises(ValueError):
        watershed.watershed_lines(image, np.zeros((4, 4), dtype=bool), 4)
    with pytest.raises(ValueError):
        watershed.watershed_lines(image, np.ones((3, 4), dtype=bool), 4)
    assert watershed.topological_watershed(np.zeros((3, 3, 3), dtype=np.uint8), 18).shape == (3, 3, 3)
