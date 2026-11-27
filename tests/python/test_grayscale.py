# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
"""Arguments and properties of digitopo.grayscale (no pink26 needed)."""

import doctest

import numpy as np
import pytest

import digitopo
from digitopo import grayscale

FUNCTIONS = [
    lambda image, c, **kw: grayscale.homotopic_thinning(image, c, **kw),
    lambda image, c, **kw: grayscale.homotopic_thickening(image, c, **kw),
    lambda image, c, **kw: grayscale.homotopic_kernel(image, c, **kw),
]


def test_docstring_examples():
    failures, _ = doctest.testmod(grayscale, optionflags=doctest.NORMALIZE_WHITESPACE)
    assert failures == 0


def test_output_is_a_new_uint8_array_and_input_is_kept():
    image = np.random.default_rng(0).integers(0, 256, (9, 11)).astype(np.uint8)
    before = image.copy()
    image.setflags(write=False)
    for function in FUNCTIONS:
        out = function(image, 4)
        assert out.dtype == np.uint8 and out.shape == image.shape and out is not image
    assert grayscale.lambda_kernel(image, 4, 10).dtype == np.uint8
    np.testing.assert_array_equal(image, before)


def test_border_is_never_modified():
    image = np.random.default_rng(1).integers(0, 256, (6, 7, 8)).astype(np.uint8)
    for function in FUNCTIONS:
        for connectivity in (6, 26):
            out = function(image, connectivity)
            for axis in range(3):
                for index in (0, -1):
                    np.testing.assert_array_equal(
                        np.take(out, index, axis), np.take(image, index, axis)
                    )


def test_directions_and_steps():
    image = np.random.default_rng(2).integers(0, 256, (20, 20)).astype(np.uint8)
    for connectivity in (4, 8):
        assert (grayscale.homotopic_thinning(image, connectivity) <= image).all()
        assert (grayscale.homotopic_thickening(image, connectivity) >= image).all()
        assert (grayscale.homotopic_kernel(image, connectivity) <= image).all()
        np.testing.assert_array_equal(
            grayscale.homotopic_thinning(image, connectivity, max_steps=0), image
        )
        one = grayscale.homotopic_thinning(image, connectivity, max_steps=1)
        two = grayscale.homotopic_thinning(image, connectivity, max_steps=2)
        assert (two <= one).all()


def test_argument_errors():
    image = np.zeros((5, 5), dtype=np.uint8)
    for function in FUNCTIONS:
        with pytest.raises(TypeError):
            function(image.astype(bool), 4)
        with pytest.raises(ValueError):
            function(image, 6)
        with pytest.raises(digitopo.DigitopoError):
            function(np.zeros((3, 3, 3), dtype=np.uint8), 18)
    with pytest.raises(TypeError):
        grayscale.homotopic_thinning(image, 4, max_steps=1.5)
    with pytest.raises(digitopo.DigitopoError):
        grayscale.lambda_kernel(image, 8, 3)
    with pytest.raises(digitopo.DigitopoError):
        grayscale.lambda_kernel(np.zeros((3, 3, 3), dtype=np.uint8), 6, 3)
    with pytest.raises(TypeError):
        grayscale.lambda_kernel(image, 4, True)
    with pytest.raises(ValueError):
        grayscale.lambda_kernel(image, 4, 256)


def test_size_limit():
    # Pink's limit of 2^24 points; a broadcast view costs no memory here.
    big = np.broadcast_to(np.uint8(0), (4097, 4096))
    with pytest.raises(digitopo.DigitopoError):
        grayscale.homotopic_kernel(big, 4)
    with pytest.raises(digitopo.DigitopoError):
        grayscale.lambda_kernel(big, 4, 1)
