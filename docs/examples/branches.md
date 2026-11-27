# Branches and spurs

A skeleton is often measured: number of branches, their lengths, the
junctions. `measure.branches` cuts a thin skeleton into branches and
measures them; `measure.prune` removes the short terminal branches
(spurs) that small bumps of the boundary create. Both are additions of
digitopo, with no equivalent in pink26.

The code below is taken from
[`docs/examples/scripts/branches.py`](scripts/branches.py), which makes
the figures. The whole script is at the end of the page.

## Words

- An **end point** of a skeleton has exactly one skeleton neighbour.
- A **junction** is a connected group of points with three skeleton
  neighbours or more.
- A **branch** is the chain of points between two nodes (end points or
  junctions), both included. Its kind (`measure.BranchKind`) is
  TERMINAL (from an end point to a junction), INTERNAL (between two
  junctions, possibly the same one), ISOLATED (between two end points, or
  a single point) or CYCLE (a closed curve with no end point and no
  junction).
- The **length** of a branch is the sum of the Euclidean distances between
  the centres of its successive points, in the units of `spacing`.

Two skeleton points are linked when they are neighbours and no other
skeleton point lies in the box that they span (the m-adjacency of
Gonzalez and Woods, extended to 3D), so that a staircase is a chain and
not a row of junctions.

## Branches of a skeleton

The shape is a thick "Y" with a ring, and six small bumps on its
boundary. Its sequential curvilinear skeleton has a spur for most bumps.

```python
--8<-- "docs/examples/scripts/branches.py:shape"
```

```python
--8<-- "docs/examples/scripts/branches.py:branches"
```

```text
shape: Topology(objects=1, holes=1, cavities=0, euler=0)
14 branches: {'TERMINAL': 7, 'INTERNAL': 7, 'ISOLATED': 0, 'CYCLE': 0}
   0 TERMINAL length  54.5  from [ 13 117] to [53 82]
   1 TERMINAL length   5.0  from [49 60] to [54 60]
   2 TERMINAL length   5.0  from [ 49 110] to [ 54 110]
   3 TERMINAL length   4.0  from [55 15] to [55 19]
   4 TERMINAL length  10.4  from [ 55 125] to [ 56 115]
   5 TERMINAL length   5.0  from [61 95] to [56 95]
   6 TERMINAL length   5.0  from [ 61 115] to [ 56 115]
   7 INTERNAL length  23.2  from [53 82] to [54 60]
   8 INTERNAL length  14.2  from [53 82] to [56 95]
   9 INTERNAL length  15.4  from [54 60] to [55 45]
  10 INTERNAL length  15.8  from [ 54 110] to [56 95]
  11 INTERNAL length   5.8  from [ 54 110] to [ 56 115]
  12 INTERNAL length  36.6  from [55 19] to [55 45]
  13 INTERNAL length  35.5  from [55 19] to [55 45]
```

The result `b` is a `measure.Branches`: `b.start` and `b.end` hold the
`(row, column)` coordinates of the ends of each branch (a TERMINAL branch
starts at its end point), `b.length` the lengths, `b.kind` the codes of
`BranchKind`, `b.paths` the coordinates of the points of each branch in
order, and `b.labels` an image: 0 outside the skeleton, `k` on branch
`k - 1`, -1 on the junctions. `b.skeleton` is the skeleton that was
measured.

The two halves of the ring are the INTERNAL branches 12 and 13, between
the junctions at columns 19 and 45. Four TERMINAL branches of length 5
(1, 2, 5 and 6) are spurs made by the bumps; the two other bumps made no
spur. Branch 3 (length 4) is the short end of the bar, on the left of the
ring; branch 4 is the right end of the bar, and branch 0 the diagonal arm.

!!! note "`thin=True`"
    By default, `branches` first thins the skeleton: it removes its simple
    points, except its end points (`ultimate_skeleton` with the end points
    inhibited). The topology and the end points are kept; the points that
    make a curve two points thick, or a 2 x 2 block, go. The symmetric
    parallel skeletons keep such points, which would otherwise appear as
    junctions or small cycles. Use `thin=False` for a skeleton that is
    already thin.

## Pruning the spurs

`measure.prune` removes, in one pass, every TERMINAL branch shorter than
`min_length`, except its junction point. The other kinds are kept:
removing an ISOLATED branch would delete an object, removing an INTERNAL
or CYCLE branch would cut the network or open a loop. So the topology of
the skeleton does not change.

```python
--8<-- "docs/examples/scripts/branches.py:prune"
```

```text
after prune: 4 branches: {'TERMINAL': 2, 'INTERNAL': 2, 'ISOLATED': 0, 'CYCLE': 0}
topology before: Topology(objects=1, holes=1, cavities=0, euler=0)
topology after:  Topology(objects=1, holes=1, cavities=0, euler=0)
```

![Branches of the skeleton coloured by kind, before and after pruning the terminal branches shorter than 8 pixels](../figures/branches-prune.png)

The four spurs and the short end of the bar (length 4) are removed. The
diagonal arm (54.5) and the right end of the bar (10.4) are longer than 8
and stay. Once the spurs are gone their junctions are no longer junctions,
so 4 branches remain: the two arms, the bar between the ring and the "Y",
and the ring, now one INTERNAL branch that starts and ends at the same
junction.

Two points to keep in mind:

- `min_length` must be smaller than the real branches you want to keep:
  here the end of the bar, a real part of the shape, is shorter than 8 and
  is removed with the spurs.
- With `thin=True` (the default), the junction point of an 8-connected
  line is simple and the thinning removes it first: the junction moves one
  pixel into the spur, and a bump of one pixel remains after pruning (it
  can be seen where the spurs were, on the right of the figure). A branch that becomes terminal
  after a pass can be removed by calling `prune` again.

## Physical lengths with `spacing`

The length is counted in the units of `spacing`, the size of a step along
each axis: a step along an axis counts `spacing[axis]`, a diagonal step
the square root of the sum of the squares. For a volume, `spacing` is the
voxel size `(dz, dy, dx)`. The topology never uses `spacing`.

Here the same ring, of median radius 30 µm, is imaged twice: with square
pixels of 1 µm, and with pixels of 2 µm along the rows and 1 µm along the
columns.

```python
--8<-- "docs/examples/scripts/branches.py:spacing"
```

```text
spacing (1.0, 1.0): ['CYCLE'], length 197.8 um, circle 188.5 um, +4.9 %
spacing (2.0, 1.0): ['CYCLE'], length 204.1 um, circle 188.5 um, +8.3 %
```

![The ring on a grid of square pixels, and on a grid of rectangular pixels shown with its physical aspect](../figures/branches-spacing.png)

With `spacing`, both images give a length in micrometres, close to the
perimeter of the circle. The length is a raw chain length: it
overestimates oblique curves by a few percent, more on a coarse grid. The
module documentation gives up to about 8 % for a straight line at 22.5
degrees in 2D, with square pixels. There is no correction of the Kulpa
type.

??? note "The whole script"

    ```python
    --8<-- "docs/examples/scripts/branches.py"
    ```
