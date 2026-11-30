"""The Rust core refuses bad arguments with DigitopoError (never a crash).

The Python functions check their arguments first; these tests call the
private bindings directly, to check the second line of defence.
"""

import numpy as np
import pytest

from digitopo import DigitopoError, _core

FLAT5D = np.zeros((2, 2, 2, 2, 2), dtype=bool)
MASK1D = np.zeros(5, dtype=bool)
MASK2D = np.zeros((4, 5), dtype=bool)
GRAY2D = np.zeros((4, 5), dtype=np.uint8)


@pytest.mark.parametrize(
    "call",
    [
        lambda: _core._simple_points(FLAT5D, 8),
        lambda: _core._point_types(MASK1D, 8),
        lambda: _core._point_classes_3d(MASK2D),
        lambda: _core._topology(FLAT5D, 8),
        lambda: _core._ultimate_skeleton(MASK2D, 8, np.zeros(3, dtype=np.int32), None),
        lambda: _core._curvilinear_skeleton(MASK2D, 8, None, np.zeros((2, 2), dtype=bool)),
        lambda: _core._parallel_skeleton(MASK2D, 2, True, -1, None),
        lambda: _core._topological_watershed(GRAY2D, 6),
        lambda: _core._watershed_lines(GRAY2D, np.zeros((4, 5), dtype=bool), 4),
        lambda: _core._watershed_lines(GRAY2D, np.ones((2, 2), dtype=bool), 4),
        lambda: _core._homotopic_kernel(GRAY2D, 26, None),
        lambda: _core._lambda_kernel(np.zeros((2, 2, 2), dtype=np.uint8), 1, None),
        lambda: _core._branches(MASK2D, 8, [1.0]),
        lambda: _core._branches(MASK2D, 8, [1.0, -2.0]),
    ],
)
def test_core_refuses_with_digitopo_error(call):
    with pytest.raises(DigitopoError):
        call()


def test_core_reads_fortran_and_strided_arrays_in_logical_order():
    from digitopo import _core

    x = np.zeros((3, 5), dtype=bool)
    x[0, :] = True
    x[1, 0] = True
    expected = _core._end_points(np.ascontiguousarray(x), 8)
    assert np.array_equal(_core._end_points(np.asfortranarray(x), 8), expected)
    assert np.argwhere(expected).tolist() == [[0, 4]]


@pytest.mark.parametrize("shape", [(0, 5), (5, 0), (0, 4, 4)])
def test_empty_axis_is_refused_everywhere(shape):
    import digitopo

    mask = np.zeros(shape, dtype=bool)
    connectivity = 8 if len(shape) == 2 else 26
    calls = [
        lambda: digitopo.topology.simple_points(mask, connectivity),
        lambda: digitopo.topology.euler_characteristic(mask, connectivity),
        lambda: digitopo.topology.topology(mask, connectivity),
        lambda: digitopo.skeleton.curvilinear_skeleton(mask, connectivity),
        lambda: digitopo.skeleton.parallel_skeleton(mask, connectivity),
        lambda: digitopo.watershed.topological_watershed(mask.astype(np.uint8), connectivity),
        lambda: digitopo.evaluation.cl_dice(mask, mask, connectivity),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="must be positive"):
            call()


@pytest.mark.parametrize("max_steps", [2**31, -(2**31) - 1, 2**70, -(2**70)])
def test_parallel_skeleton_max_steps_must_fit_in_int32(max_steps):
    import digitopo

    bar = np.zeros((8, 12), dtype=bool)
    bar[2:5, 2:10] = True
    with pytest.raises(ValueError, match="does not fit in int32"):
        digitopo.skeleton.parallel_skeleton(bar, 8, max_steps=max_steps)


def test_size_is_checked_before_any_copy():
    import digitopo

    # A broadcast view: no memory behind it, refused before `!= 0` copies it.
    huge = np.broadcast_to(np.zeros(1, dtype=bool), (70_000, 70_000))
    with pytest.raises(DigitopoError, match="with its frame of 2 points on every side"):
        digitopo.topology.euler_characteristic(huge, 8)
