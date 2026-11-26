"""Point-by-point comparison of digitopo.watershed with pink26. Skipped without pink26."""

import numpy as np
import pytest
from scipy import ndimage as ndi

from digitopo import watershed

pink26 = pytest.importorskip("pink26")

CASES = [((40, 52), 4), ((40, 52), 8), ((12, 14, 16), 6), ((12, 14, 16), 18), ((12, 14, 16), 26)]


def reliefs(seed, shape):
    """Smooth reliefs with plateaus, and quantised noise with many minima."""
    rng = np.random.default_rng(seed)
    smooth = ndi.gaussian_filter(rng.random(shape), 2)
    smooth = (255 * (smooth - smooth.min()) / (np.ptp(smooth) or 1)).astype(np.uint8)
    yield smooth
    yield (smooth // 32 * 32).astype(np.uint8)  # wide plateaus
    yield rng.integers(0, 8, shape).astype(np.uint8) * 30


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("shape, connectivity", CASES)
def test_topological_watershed(seed, shape, connectivity):
    for image in reliefs(seed, shape):
        np.testing.assert_array_equal(
            watershed.topological_watershed(image, connectivity),
            pink26.watershed.topological_watershed(image, connectivity),
        )


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("shape, connectivity", CASES)
def test_watershed_lines(seed, shape, connectivity):
    rng = np.random.default_rng(seed + 10)
    for image in reliefs(seed, shape):
        for density in (0.002, 0.02):
            markers = rng.random(shape) < density
            markers.flat[0] = True
            np.testing.assert_array_equal(
                watershed.watershed_lines(image, markers, connectivity),
                pink26.watershed.watershed_lines(image, markers, connectivity),
            )
