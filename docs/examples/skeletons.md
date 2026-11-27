# Skeletons

This page computes homotopic skeletons of a 2D shape and of a 3D volume:
sequential skeletons (ultimate and curvilinear), parallel skeletons
(symmetric and asymmetric), the effect of `priority` and `inhibit`, and a
3D skeleton shown as maximum projections. The terms are defined on the
[concepts](../concepts.md) page.

The code below is taken from
[`docs/examples/scripts/skeletons.py`](scripts/skeletons.py), which makes
the figures. The whole script is at the end of the page.

## The shape

A disk with a hole and two arms; the object is 8-connected.

```python
--8<-- "docs/examples/scripts/skeletons.py:shape"
```

```text
shape: 2954 pixels, Topology(objects=1, holes=1, cavities=0, euler=0)
```

## Sequential skeletons: ultimate and curvilinear

```python
--8<-- "docs/examples/scripts/skeletons.py:sequential"
```

```text
ultimate    104 pixels, Topology(objects=1, holes=1, cavities=0, euler=0)
curvilinear 169 pixels, Topology(objects=1, holes=1, cavities=0, euler=0)
```

![The shape, its ultimate skeleton (a closed curve) and its curvilinear skeleton (the closed curve and the two arms)](../figures/skeletons-sequential.png)

Both skeletons have the topology of the shape: one object, one hole. The
**ultimate** skeleton removes every simple point it can, so the arms
disappear and only the closed curve around the hole remains. The
**curvilinear** skeleton keeps the points where the object is locally a
curve, so the arms remain as branches.

!!! note "The ends of the branches"
    As in Pink, the ends of the curves of `curvilinear_skeleton` may move
    inward, and the transformation is not idempotent: on a curve one pixel
    thick, the end points are simple and are removed. To keep given
    points, use `inhibit` (below).

## Parallel skeletons: symmetric or asymmetric

`parallel_skeleton` removes points in parallel steps, with critical
kernels. It accepts connectivity 8 (2D) or 26 (3D) only.

```python
--8<-- "docs/examples/scripts/skeletons.py:parallel"
```

```text
square, symmetric  4 pixels
square, asymmetric 1 pixels
shape, symmetric curvilinear: 229 pixels, Topology(objects=1, holes=1, cavities=0, euler=0)
shape, asymmetric ultimate:   98 pixels, Topology(objects=1, holes=1, cavities=0, euler=0)
```

![A square of even side: the symmetric skeleton keeps a 2 x 2 block, the asymmetric one a single pixel; the symmetric curvilinear and asymmetric ultimate skeletons of the shape](../figures/skeletons-parallel.png)

The **symmetric** version treats all the points of a critical
configuration alike. Its result is unchanged, up to the same rotation or
mirror, when the object is rotated by 90 degrees or mirrored; the price is
a small core for some shapes, here a 2 x 2 block for a square of even
side. The **asymmetric** version keeps one point per configuration, with a
fixed rule, and reaches one pixel. The symmetric curvilinear skeleton can
be two pixels thick in places; `measure.branches` thins it before
measuring (see [branches and spurs](branches.md)).

In 2D, digitopo provides `shape="ultimate"` (symmetric or not) and
`shape="curvilinear"` (symmetric). In 3D it provides `"ultimate"` and
`"curvilinear"` (symmetric or not) and `"surface"` (symmetric). The other
combinations raise `DigitopoError`, as in pink26.

!!! note "Classic thinnings"
    `skeleton.zhang_wang_thinning` and `skeleton.guo_hall_thinning` are two
    classic 2D parallel thinnings, given to compare with the critical
    kernels. They have no topology proof: they may disconnect an object or
    erase a small part of it.

## The effect of `priority` and `inhibit`

A sequential skeleton removes first the simple point with the lowest
priority. The default priority is the squared Euclidean distance to the
background: the object is peeled from its boundary inwards, and the
skeleton is centred. Any other array of the shape of the image can be
used; only the order of the values matters (in 2D, and for the ultimate
skeleton in 3D).

```python
--8<-- "docs/examples/scripts/skeletons.py:priority"
```

```text
priority default   104 pixels, Topology(objects=1, holes=1, cavities=0, euler=0)
priority by column 101 pixels, Topology(objects=1, holes=1, cavities=0, euler=0)
```

With the column index as priority, the shape is eaten from the left: the
closed curve runs along the left side of the hole and ends in a point on
the right. The topology is the same, the place of the skeleton is not.

The points of `inhibit` are never removed. The ultimate skeleton then keeps
the paths that link them to the rest of the skeleton, which gives a
skeleton with chosen end points:

```python
--8<-- "docs/examples/scripts/skeletons.py:inhibit"
```

```text
inhibit: 176 pixels, Topology(objects=1, holes=1, cavities=0, euler=0) anchors kept: True
```

![Ultimate skeleton with the default priority, with the column index as priority, and with three inhibited points (orange)](../figures/skeletons-priority-inhibit.png)

!!! note "Priorities in 3D"
    For `curvilinear_skeleton` in 3D, Pink orders the points by
    `30 * priority + d`, where `d` codes the background face neighbours:
    the differences between the priority values matter, not only their
    order.

## A 3D skeleton

A volume made of a ring, a tube and a flat plate. Arrays are
`(depth, rows, columns)`; the object is 26-connected. In 3D, `holes` counts
the tunnels: the ring has one.

```python
--8<-- "docs/examples/scripts/skeletons.py:volume"
```

```text
volume: (40, 64, 72) 15219 voxels, Topology(objects=1, holes=1, cavities=0, euler=0)
curvilinear 147 voxels, Topology(objects=1, holes=1, cavities=0, euler=0)
surface     597 voxels, Topology(objects=1, holes=1, cavities=0, euler=0)
```

A volume is shown here by maximum projections: a pixel of the view is
grey if the line of voxels behind it meets the object, blue if it meets
the skeleton.

```python
--8<-- "docs/examples/scripts/skeletons.py:projection"
```

![Maximum projections of the volume, its curvilinear skeleton, its surface skeleton from above and from the side](../figures/skeletons-3d.png)

The curvilinear skeleton is made of curves only: the plate becomes a few
curves. The surface skeleton keeps the plate as a surface: a filled area
seen from above, a line seen from the side. Both have the topology of the
volume (one object, one tunnel).

??? note "The whole script"

    ```python
    --8<-- "docs/examples/scripts/skeletons.py"
    ```
