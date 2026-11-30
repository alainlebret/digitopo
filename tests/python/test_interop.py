# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
"""Conventions of scikit-image: connectivity, uint8 conversion, labelled basins."""

import digitopo
import numpy as np
import pytest
from digitopo import DigitopoError, grayscale, interop, watershed
from scipy import ndimage as ndi
from skimage import measure as skmeasure
from skimage import util

# --- connectivity -----------------------------------------------------------


@pytest.mark.parametrize("ndim", [1, 2, 3, 4, 5])
def test_connectivity_counts_the_neighbours_of_scipy(ndim):
    for rank in range(1, ndim + 1):
        structure = ndi.generate_binary_structure(ndim, rank)
        value = digitopo.connectivity(ndim, rank)
        assert value == structure.sum() - 1
        assert digitopo.skimage_connectivity(ndim, value) == rank


def test_connectivity_table():
    assert [digitopo.connectivity(2, r) for r in (1, 2)] == [4, 8]
    assert [digitopo.connectivity(3, r) for r in (1, 2, 3)] == [6, 18, 26]
    assert [digitopo.connectivity(4, r) for r in (1, 4)] == [8, 80]


@pytest.mark.parametrize(
    "call",
    [
        lambda: digitopo.connectivity(2, 0),
        lambda: digitopo.connectivity(2, 3),
        lambda: digitopo.connectivity(0, 1),
        lambda: digitopo.skimage_connectivity(2, 6),
        lambda: digitopo.skimage_connectivity(3, 8),
    ],
)
def test_connectivity_refuses_undefined_values(call):
    with pytest.raises(DigitopoError):
        call()


def test_connectivity_refuses_non_integers():
    with pytest.raises(TypeError):
        digitopo.connectivity(2, 1.0)
    with pytest.raises(TypeError):
        digitopo.skimage_connectivity(2.0, 4)


def test_skimage_label_agrees_with_digitopo_topology():
    rng = np.random.default_rng(1)
    mask = ndi.gaussian_filter(rng.random((60, 60)), 2) > 0.5
    for value in (4, 8):
        rank = digitopo.skimage_connectivity(2, value)
        objects = skmeasure.label(mask, connectivity=rank).max()
        assert digitopo.topology.topology(mask, value).objects == objects


# --- as_uint8 ---------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.float16])
def test_as_uint8_is_img_as_ubyte_for_floats(dtype):
    rng = np.random.default_rng(2)
    image = rng.random((40, 30)).astype(dtype)
    image[0, :4] = [0.0, 1.0, 0.5, 1.5 / 255]
    np.testing.assert_array_equal(interop.as_uint8(image), util.img_as_ubyte(image))


def test_as_uint8_bool_and_integers():
    np.testing.assert_array_equal(interop.as_uint8(np.array([True, False])), [255, 0])
    np.testing.assert_array_equal(
        interop.as_uint8(np.array([0, 7, 255], dtype=np.int64)), [0, 7, 255]
    )
    image = np.arange(12, dtype=np.uint8).reshape(3, 4)
    assert interop.as_uint8(image) is image


@pytest.mark.parametrize(
    "image",
    [
        np.array([0.0, 1.0 + 1e-9]),
        np.array([-0.1, 0.5]),
        np.array([np.nan, 0.5]),
        np.array([0, 256], dtype=np.uint16),
        np.array([-1, 3], dtype=np.int16),
    ],
)
def test_as_uint8_refuses_what_it_would_clip(image):
    with pytest.raises(DigitopoError):
        interop.as_uint8(image)


def test_as_uint8_refuses_other_dtypes():
    with pytest.raises(TypeError):
        interop.as_uint8(np.array([1 + 2j]))


def test_as_uint8_empty():
    assert interop.as_uint8(np.zeros((0, 3))).dtype == np.uint8


# --- convert ----------------------------------------------------------------


def _relief(shape, seed=3, sigma=4):
    rng = np.random.default_rng(seed)
    smooth = ndi.gaussian_filter(rng.standard_normal(shape), sigma)
    return (smooth - smooth.min()) / np.ptp(smooth)


@pytest.mark.parametrize(
    "operator",
    [
        lambda f, **k: grayscale.homotopic_thinning(f, 4, **k),
        lambda f, **k: grayscale.homotopic_thickening(f, 8, **k),
        lambda f, **k: grayscale.homotopic_kernel(f, 4, **k),
        lambda f, **k: grayscale.lambda_kernel(f, 4, 10, **k),
        lambda f, **k: watershed.topological_watershed(f, 4, **k),
    ],
)
def test_convert_is_as_uint8(operator):
    image = _relief((40, 50))
    with pytest.raises(TypeError):
        operator(image)  # pink26's rule: uint8 only
    np.testing.assert_array_equal(
        operator(image, convert=True), operator(interop.as_uint8(image))
    )


def test_convert_applies_to_the_condition():
    image = _relief((30, 30))
    condition = np.full(image.shape, 0.25)
    np.testing.assert_array_equal(
        grayscale.homotopic_kernel(image, 4, condition, convert=True),
        grayscale.homotopic_kernel(interop.as_uint8(image), 4, interop.as_uint8(condition)),
    )


def test_convert_watershed_lines():
    image = _relief((40, 50))
    markers = np.zeros(image.shape, dtype=bool)
    markers[0, 0] = markers[-1, -1] = True
    np.testing.assert_array_equal(
        watershed.watershed_lines(image, markers, 4, convert=True),
        watershed.watershed_lines(interop.as_uint8(image), markers, 4),
    )


# --- watershed_labels -------------------------------------------------------


def interop_contacts(labels, connectivity):
    return watershed._contacts(labels, connectivity)


def _minima_markers(image, connectivity):
    from skimage import morphology

    rank = digitopo.skimage_connectivity(image.ndim, connectivity)
    minima = morphology.local_minima(image, connectivity=rank)
    return skmeasure.label(minima, connectivity=rank).astype(np.int32)


@pytest.mark.parametrize(("shape", "connectivity"), [((64, 80), 4), ((64, 80), 8),
                                                     ((20, 22, 24), 6), ((20, 22, 24), 26)])
def test_watershed_labels_basins(shape, connectivity):
    # No point at 0 outside the markers: the basins are those of watershed_lines.
    image = np.maximum(interop.as_uint8(_relief(shape, sigma=3)), 1)
    markers = _minima_markers(image, connectivity)
    image[markers > 0] = 1
    labels = watershed.watershed_labels(image, markers, connectivity)
    assert labels.dtype == markers.dtype and labels.shape == markers.shape
    lines = watershed.watershed_lines(image, markers > 0, connectivity)
    # The lines left are lines of the topological watershed, and they keep
    # every two labels apart.
    assert not ((labels == 0) & ~lines).any()
    assert not interop_contacts(labels, connectivity).any()
    # Every marker keeps its label (the minima never touch), and every basin
    # carries one label.
    marked = markers > 0
    np.testing.assert_array_equal(labels[marked], markers[marked])
    rank = digitopo.skimage_connectivity(image.ndim, connectivity)
    basins, count = skmeasure.label(labels > 0, connectivity=rank, return_num=True)
    assert count == markers.max()
    for basin in range(1, count + 1):
        assert np.unique(labels[basins == basin]).size == 1


def test_watershed_labels_accepts_floats_and_shared_labels():
    image = _relief((50, 60))
    markers = _minima_markers(interop.as_uint8(image), 4)
    markers[markers > 0] = (markers[markers > 0] % 2) + 1  # labels 1 and 2 only
    labels = watershed.watershed_labels(image, markers, 4)
    assert set(np.unique(labels)) <= {0, 1, 2}
    assert (labels[markers > 0] == markers[markers > 0]).all()
    assert not interop_contacts(labels, 4).any()


def test_watershed_labels_joins_the_basins_of_one_label():
    # Three valleys; the two outer markers share label 1: no line between
    # them through the middle valley's crests, one line around label 2.
    row = np.array([0, 5, 9, 5, 0, 5, 9, 5, 0], dtype=np.uint8)
    image = np.tile(row, (5, 1))
    markers = np.zeros(image.shape, dtype=np.int32)
    markers[2, 0], markers[2, 8], markers[2, 4] = 1, 1, 2
    lines = watershed.watershed_lines(image, markers > 0, 4)
    labels = watershed.watershed_labels(image, markers, 4)
    assert lines[:, 2].all() and lines[:, 6].all()
    assert (labels[:, 2] == 0).all() and (labels[:, 6] == 0).all()  # 1 | 2 | 1
    assert skmeasure.label(labels == 2, connectivity=1).max() == 1
    # The same image with markers 1 and 1 only: one basin, no line.
    markers[2, 4] = 0
    assert (watershed.watershed_labels(image, markers, 4) == 1).all()


def test_watershed_labels_separates_markers_joined_at_level_zero():
    # Two markers on one plateau at 0: watershed_lines merges them, the
    # labelled basins keep them apart.
    image = np.zeros((5, 9), dtype=np.uint8)
    markers = np.zeros(image.shape, dtype=np.int32)
    markers[2, 1], markers[2, 7] = 1, 2
    assert not watershed.watershed_lines(image, markers > 0, 4).any()
    labels = watershed.watershed_labels(image, markers, 4)
    assert set(np.unique(labels)) == {0, 1, 2}
    assert labels[2, 1] == 1 and labels[2, 7] == 2
    assert skmeasure.label(labels == 1, connectivity=1).max() == 1


def test_watershed_labels_separates_touching_markers():
    image = np.full((5, 7), 10, dtype=np.uint8)
    markers = np.zeros(image.shape, dtype=np.int32)
    markers[:, :3], markers[:, 3:] = 1, 2  # two labels in contact along a column
    labels = watershed.watershed_labels(image, markers, 4)
    assert set(np.unique(labels)) == {0, 1, 2}
    assert (labels[:, 0] == 1).all() and (labels[:, -1] == 2).all()
    # The two basins are not 4-adjacent: a line runs through the contact.
    cross = ndi.generate_binary_structure(2, 1)
    assert not (ndi.binary_dilation(labels == 1, cross) & (labels == 2)).any()


def test_watershed_labels_contacts_depend_on_the_connectivity():
    image = np.full((5, 5), 10, dtype=np.uint8)
    markers = np.zeros(image.shape, dtype=np.int32)
    markers[2, 1], markers[1, 2] = 1, 2  # diagonal: touching for 8 only
    labels = watershed.watershed_labels(image, markers, 4)
    assert labels[2, 1] == 1 and labels[1, 2] == 2
    with pytest.raises(DigitopoError, match="contact"):
        watershed.watershed_labels(image, markers, 8)


@pytest.mark.parametrize(
    ("markers", "error"),
    [
        (np.zeros((4, 4), dtype=bool), TypeError),
        (np.zeros((4, 4), dtype=np.float64), TypeError),
        (np.zeros((4, 4), dtype=np.int32), DigitopoError),
        (np.full((4, 4), -1, dtype=np.int32), DigitopoError),
        (np.ones((3, 4), dtype=np.int32), ValueError),
    ],
)
def test_watershed_labels_refuses_bad_markers(markers, error):
    with pytest.raises(error):
        watershed.watershed_labels(np.zeros((4, 4), dtype=np.uint8), markers, 4)


def test_watershed_labels_keeps_labels_above_uint32():
    image = np.zeros((20, 20), dtype=np.uint8)
    image[:, 10] = 200
    markers = np.zeros(image.shape, dtype=np.int64)
    markers[2, 2], markers[15, 15] = 2**40, 5
    labels = watershed.watershed_labels(image, markers, 4)
    assert labels.dtype == np.int64
    assert set(np.unique(labels)) == {0, 5, 2**40}
    assert (labels[:, :10] == 2**40).all() and (labels[:, 11:] == 5).all()


def test_watershed_labels_names_the_lost_label_above_uint32():
    image = np.zeros((5, 5), dtype=np.uint8)
    markers = np.zeros(image.shape, dtype=np.int64)
    markers[2, 2], markers[2, 3], markers[0, 0] = 2**40, 7, 7
    with pytest.raises(DigitopoError, match=f"marker {2**40} only has points of contact"):
        watershed.watershed_labels(image, markers, 4)
