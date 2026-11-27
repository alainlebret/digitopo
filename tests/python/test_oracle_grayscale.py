# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
"""Point-by-point comparison of digitopo.grayscale with pink26. Skipped without pink26."""

import numpy as np
import pytest
from scipy import ndimage as ndi

import digitopo
from digitopo import grayscale

pink26 = pytest.importorskip("pink26")

CASES = [((40, 52), 4), ((40, 52), 8), ((12, 14, 16), 6), ((12, 14, 16), 26)]
STEPS = [None, 0, 1, 2, 5, -3]


def reliefs(seed, shape):
    """Smooth reliefs, wide plateaus, and noise (every local configuration)."""
    rng = np.random.default_rng(seed)
    smooth = ndi.gaussian_filter(rng.random(shape), 2)
    smooth = (255 * (smooth - smooth.min()) / (np.ptp(smooth) or 1)).astype(np.uint8)
    yield smooth
    yield (smooth // 48 * 48).astype(np.uint8)  # wide plateaus
    yield rng.integers(0, 256, shape).astype(np.uint8)
    yield rng.integers(0, 4, shape).astype(np.uint8) * 60  # noisy plateaus


def lower_conditions(image, seed):
    """No condition, a condition below the image, and a random one."""
    rng = np.random.default_rng(seed + 100)
    yield None
    yield (image // 2).astype(np.uint8)
    yield rng.integers(0, 256, image.shape).astype(np.uint8)


def upper_conditions(image, seed):
    rng = np.random.default_rng(seed + 200)
    yield None
    yield (255 - (255 - image) // 2).astype(np.uint8)
    yield rng.integers(0, 256, image.shape).astype(np.uint8)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("shape, connectivity", CASES)
def test_homotopic_thinning(seed, shape, connectivity):
    for image in reliefs(seed, shape):
        for condition in lower_conditions(image, seed):
            for steps in STEPS:
                np.testing.assert_array_equal(
                    grayscale.homotopic_thinning(image, connectivity, condition, steps),
                    pink26.grayscale.homotopic_thinning(image, connectivity, condition, steps),
                )


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("shape, connectivity", CASES)
def test_homotopic_thickening(seed, shape, connectivity):
    for image in reliefs(seed, shape):
        for condition in upper_conditions(image, seed):
            for steps in STEPS:
                np.testing.assert_array_equal(
                    grayscale.homotopic_thickening(image, connectivity, condition, steps),
                    pink26.grayscale.homotopic_thickening(image, connectivity, condition, steps),
                )


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("shape, connectivity", CASES)
def test_homotopic_kernel(seed, shape, connectivity):
    for image in reliefs(seed, shape):
        for condition in lower_conditions(image, seed):
            np.testing.assert_array_equal(
                grayscale.homotopic_kernel(image, connectivity, condition),
                pink26.grayscale.homotopic_kernel(image, connectivity, condition),
            )


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("lambda_", [0, 1, 10, 40, 255])
def test_lambda_kernel(seed, lambda_):
    for image in reliefs(seed, (40, 52)):
        for condition in lower_conditions(image, seed):
            np.testing.assert_array_equal(
                grayscale.lambda_kernel(image, 4, lambda_, condition),
                pink26.grayscale.lambda_kernel(image, 4, lambda_, condition),
            )


@pytest.mark.parametrize(
    "shape", [(1, 1), (1, 7), (7, 1), (2, 2), (3, 3), (3, 9), (1, 4, 4), (3, 3, 3), (4, 2, 5)]
)
def test_small_shapes(shape):
    image = np.random.default_rng(1).integers(0, 256, shape).astype(np.uint8)
    connectivities = (4, 8) if len(shape) == 2 else (6, 26)
    for connectivity in connectivities:
        for name in ("homotopic_thinning", "homotopic_thickening", "homotopic_kernel"):
            np.testing.assert_array_equal(
                getattr(grayscale, name)(image, connectivity),
                getattr(pink26.grayscale, name)(image, connectivity),
            )
    if len(shape) == 2:
        np.testing.assert_array_equal(
            grayscale.lambda_kernel(image, 4, 20), pink26.grayscale.lambda_kernel(image, 4, 20)
        )


def test_non_contiguous_inputs():
    image = next(reliefs(3, (30, 40)))
    condition = (image // 3).astype(np.uint8)
    strided, cond = np.asfortranarray(image), np.asfortranarray(condition)
    np.testing.assert_array_equal(
        grayscale.homotopic_kernel(strided, 8, cond),
        pink26.grayscale.homotopic_kernel(image, 8, condition),
    )
    np.testing.assert_array_equal(
        grayscale.lambda_kernel(image[:, ::-1], 4, 15, condition[:, ::-1]),
        pink26.grayscale.lambda_kernel(image[:, ::-1], 4, 15, condition[:, ::-1]),
    )


def raised(function, *args, **kwargs):
    """Type of the exception raised by function, and its message."""
    try:
        function(*args, **kwargs)
    except Exception as error:  # noqa: BLE001
        kind = type(error)
        if kind is digitopo.DigitopoError or kind is pink26.Pink26Error:
            kind = "unsupported"
        return kind, str(error)
    return None, None


def test_errors_match_pink26():
    image = next(reliefs(0, (8, 9)))
    volume = np.zeros((4, 4, 4), dtype=np.uint8)
    calls = [
        ("homotopic_thinning", (image.astype(np.int32), 4), {}),
        ("homotopic_thinning", (image.astype(bool), 4), {}),
        ("homotopic_thinning", (image, 4, image.astype(bool)), {}),
        ("homotopic_thinning", (image, 4, image[:5]), {}),
        ("homotopic_thinning", (image, 5), {}),
        ("homotopic_thinning", (image, 6), {}),
        ("homotopic_thinning", (image, 4.0), {}),
        ("homotopic_thinning", (image, 4), {"max_steps": 1.5}),
        ("homotopic_thinning", (image, 4), {"max_steps": 2**40}),
        ("homotopic_thinning", (np.zeros(5, dtype=np.uint8), 4), {}),
        ("homotopic_thinning", (np.zeros((0, 5), dtype=np.uint8), 4), {}),
        ("homotopic_thinning", (volume, 18), {}),
        ("homotopic_thinning", (volume, 8), {}),
        ("homotopic_thickening", (image, 8, image[:, :3]), {}),
        ("homotopic_thickening", (volume, 18), {}),
        ("homotopic_kernel", (image.astype(np.float32), 4), {}),
        ("homotopic_kernel", (image, 26), {}),
        ("homotopic_kernel", (volume, 18), {}),
        ("lambda_kernel", (image, 4, -1), {}),
        ("lambda_kernel", (image, 4, 256), {}),
        ("lambda_kernel", (image, 4, True), {}),
        ("lambda_kernel", (image, 4, 1.5), {}),
        ("lambda_kernel", (image, 4, None), {}),
        ("lambda_kernel", (image, 8, 3), {}),
        ("lambda_kernel", (image, 6, 3), {}),
        ("lambda_kernel", (volume, 6, 3), {}),
        ("lambda_kernel", (image, 4, 3, image[:5]), {}),
        ("lambda_kernel", (np.zeros((3, 0), dtype=np.uint8), 4, 3), {}),
    ]
    for name, args, kwargs in calls:
        ours = raised(getattr(grayscale, name), *args, **kwargs)
        theirs = raised(getattr(pink26.grayscale, name), *args, **kwargs)
        assert ours == theirs, (name, args, kwargs)
        assert ours[0] is not None, (name, args, kwargs)
