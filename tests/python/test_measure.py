"""digitopo.measure.branches: constructed cases and invariants on real skeletons."""

import numpy as np
import pytest

from conftest import blobs
from digitopo import skeleton, topology
from digitopo.measure import BranchKind, branches, prune


def test_y_shape():
    y = np.zeros((11, 11), dtype=bool)
    y[5, 5] = True
    for k in (1, 2, 3):
        y[5 + k, 5] = y[5 - k, 5 - k] = y[5 - k, 5 + k] = True
    b = branches(y, 8)
    assert len(b) == 3 and b.count(BranchKind.TERMINAL) == 3
    assert b.labels[5, 5] == -1
    assert set(np.unique(b.labels[y])) == {-1, 1, 2, 3}
    # TERMINAL branches start at their end point and end at the junction.
    assert all(tuple(e) == (5, 5) for e in b.end)


def test_spacing_in_3d():
    line = np.zeros((5, 5, 12), dtype=bool)
    line[2, 2, 1:11] = True
    b = branches(line, 26, spacing=(2.0, 2.0, 0.5))
    assert len(b) == 1 and b.kind[0] == BranchKind.ISOLATED
    assert b.length[0] == pytest.approx(9 * 0.5)
    diagonal = np.zeros((6, 6, 6), dtype=bool)
    for k in range(5):
        diagonal[k, k, k] = True
    assert branches(diagonal, 26, spacing=(1, 2, 2)).length[0] == pytest.approx(4 * 3.0)


def test_cycle_and_point():
    ring = np.zeros((9, 9), dtype=bool)
    ring[1, 1:6] = ring[5, 1:6] = ring[1:6, 1] = ring[1:6, 5] = True
    ring[7, 7] = True
    b = branches(ring, 4)
    assert sorted(b.kind.tolist()) == [BranchKind.ISOLATED, BranchKind.CYCLE]
    cycle = b.paths[int(np.flatnonzero(b.kind == BranchKind.CYCLE)[0])]
    assert len(cycle) == 16
    assert b.length[b.kind == BranchKind.CYCLE][0] == pytest.approx(16.0)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("shape, connectivity", [((60, 80), 8), ((20, 22, 24), 26)])
def test_invariants_on_curvilinear_skeletons(seed, shape, connectivity):
    raw = skeleton.parallel_skeleton(blobs(seed, shape), connectivity, "curvilinear")
    b = branches(raw, connectivity)
    skel = b.skeleton
    # Thinning keeps the topology and the end points, and removes points only.
    assert topology.topology(skel, connectivity) == topology.topology(raw, connectivity)
    assert not (skel & ~raw).any()
    assert (topology.end_points(raw, connectivity) <= skel).all()
    # Every point of the measured skeleton is labelled, and nothing else.
    assert ((b.labels != 0) == skel).all()
    # Successive points of a path are neighbours; lengths are at least the number of steps.
    for path, length in zip(b.paths, b.length):
        steps = np.abs(np.diff(path, axis=0))
        assert (steps.max(axis=1, initial=1) == 1).all()
        assert length >= len(path) - 1 - 1e-9
    # Every end point starts exactly one branch (TERMINAL or ISOLATED).
    ends = topology.end_points(skel, connectivity)
    isolated_curves = ((b.kind == BranchKind.ISOLATED) & (np.array([len(p) for p in b.paths]) > 1)).sum()
    assert ends.sum() == b.count(BranchKind.TERMINAL) + 2 * isolated_curves


def test_arguments():
    with pytest.raises(ValueError):
        branches(np.zeros((4, 4), dtype=bool), 8, spacing=(1, 2, 3))
    with pytest.raises(ValueError):
        branches(np.zeros((4, 4), dtype=bool), 8, spacing=(1, 0))
    empty = branches(np.zeros((4, 4), dtype=bool), 8)
    assert len(empty) == 0 and empty.start.shape == (0, 2)


def test_symmetric_skeleton_staircase_is_not_a_junction():
    stairs = np.zeros((8, 8), dtype=bool)
    for k in range(6):
        stairs[k + 1, k + 1] = stairs[k + 1, k + 2] = True
    b = branches(stairs, 8, thin=False)
    assert len(b) == 1 and b.kind[0] == BranchKind.ISOLATED


def test_prune_removes_short_spurs_only():
    skeleton = np.zeros((9, 25), dtype=bool)
    skeleton[5, 2:23] = True
    skeleton[3:5, 12] = True          # spur of length 2
    skeleton[6:9, 5] = True           # spur of length 3
    exact = prune(skeleton, 8, min_length=3, thin=False)
    assert not exact[3:5, 12].any() and exact[6:9, 5].all() and exact[5, 12]
    # Thinning first removes the junction point of the line (it is simple):
    # the junction moves up into the spur and a bump of one pixel remains.
    # (The spur of length 3 then measures 2 from its new junction and goes too.)
    thinned = prune(skeleton, 8, min_length=3)
    assert not thinned[3, 12]
    assert topology.topology(thinned, 8) == topology.topology(skeleton, 8)
    assert (prune(skeleton, 8, min_length=0) == branches(skeleton, 8).skeleton).all()
    # An isolated short segment is never removed.
    lone = np.zeros((5, 5), dtype=bool)
    lone[2, 1:3] = True
    assert prune(lone, 8, min_length=10).sum() == 2


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("shape, connectivity", [((60, 80), 8), ((60, 80), 4), ((20, 22, 24), 26), ((20, 22, 24), 6)])
def test_prune_keeps_topology_and_removes_only_terminal_points(seed, shape, connectivity):
    if connectivity in (8, 26):
        skel = skeleton.parallel_skeleton(blobs(seed, shape), connectivity, "curvilinear")
    else:
        skel = skeleton.curvilinear_skeleton(blobs(seed, shape), connectivity)
    measured = branches(skel, connectivity).skeleton
    pruned = prune(skel, connectivity, min_length=4)
    assert not (pruned & ~measured).any()
    assert topology.topology(pruned, connectivity) == topology.topology(measured, connectivity)
    left = branches(pruned, connectivity, thin=False)
    short = (left.kind == BranchKind.TERMINAL) & (left.length < 4)
    # A pass can leave short spurs only where a junction became a chain point.
    assert short.sum() <= branches(skel, connectivity).count(BranchKind.TERMINAL)


def test_prune_arguments():
    with pytest.raises(ValueError):
        prune(np.zeros((4, 4), dtype=bool), 8, min_length=-1)
