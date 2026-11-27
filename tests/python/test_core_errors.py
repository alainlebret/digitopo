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
