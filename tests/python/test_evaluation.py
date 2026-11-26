"""digitopo.evaluation: topology errors and clDice."""

import numpy as np
import pytest
from scipy import ndimage as ndi

from conftest import blobs
from digitopo import evaluation, topology


def vessel_2d():
    mask = np.zeros((20, 40), dtype=bool)
    mask[8:12, 2:38] = True
    mask[2:18, 18:22] = True  # a cross
    return mask


def test_identical_masks_have_no_error_and_cldice_one():
    mask = vessel_2d()
    assert evaluation.topology_errors(mask, mask, 8) == (0, 0, 0, 0)
    assert evaluation.cl_dice(mask, mask, 8) == 1.0
    assert evaluation.cl_dice(mask, mask, 4) == 1.0


def test_a_cut_adds_an_object_and_lowers_cldice():
    reference = vessel_2d()
    cut = reference.copy()
    cut[:, 30] = False
    errors = evaluation.topology_errors(cut, reference, 8)
    assert errors.objects == 1 and errors.holes == 0
    assert evaluation.cl_dice(cut, reference, 8) < 1.0


def test_closing_a_gap_adds_a_hole():
    reference = np.zeros((20, 20), dtype=bool)
    reference[3:17, 3:17] = True
    reference[6:14, 6:14] = False
    reference[9:11, 3:6] = False  # an open ring (a C)
    closed = reference.copy()
    closed[9:11, 3:6] = True
    assert evaluation.topology_errors(closed, reference, 8) == (0, 1, 0, -1)


@pytest.mark.parametrize("seed", range(5))
def test_errors_are_differences_of_topologies(seed):
    reference = blobs(seed, (40, 50))
    prediction = ndi.binary_dilation(reference)
    expected = [a - b for a, b in zip(topology.topology(prediction, 4), topology.topology(reference, 4))]
    assert list(evaluation.topology_errors(prediction, reference, 4)) == expected
    score = evaluation.cl_dice(prediction, reference, 8)
    assert 0.0 <= score <= 1.0


def test_empty_masks_and_arguments():
    empty = np.zeros((5, 5), dtype=bool)
    full = np.ones((5, 5), dtype=bool)
    assert evaluation.cl_dice(empty, empty, 8) == 1.0
    assert evaluation.cl_dice(empty, full, 8) == 0.0
    with pytest.raises(ValueError):
        evaluation.cl_dice(empty, np.zeros((5, 6), dtype=bool), 8)


def test_cldice_3d():
    tube = np.zeros((12, 12, 30), dtype=bool)
    tube[4:8, 4:8, 2:28] = True
    assert evaluation.cl_dice(tube, tube, 26) == 1.0
    assert evaluation.cl_dice(tube, tube, 6) == 1.0
    cut = tube.copy()
    cut[:, :, 15] = False
    assert evaluation.topology_errors(cut, tube, 26).objects == 1
    assert evaluation.cl_dice(cut, tube, 6) < 1.0
