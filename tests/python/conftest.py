"""Random test images shared by the tests."""

import numpy as np
from scipy import ndimage as ndi


def blobs(seed, shape, sigma=2.0, level=0.5):
    """Smooth random binary image: blobs with holes, tunnels and cavities."""
    rng = np.random.default_rng(seed)
    return ndi.gaussian_filter(rng.random(shape), sigma) > level


def noise(seed, shape, density=0.5):
    """Independent random pixels: every local configuration occurs."""
    return np.random.default_rng(seed).random(shape) < density
