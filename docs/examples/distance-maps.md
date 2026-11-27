# Distance maps

The **distance map** of a binary image gives each object pixel its
distance to the nearest background pixel, and 0 on the background.
`distance.distance_map(image, kind)` computes seven kinds of distance. The
image is surrounded by an infinite background: the pixels on the border of
the array are at distance 1 from the outside.

| `kind` | Dimension | Distance |
| :--- | :--- | :--- |
| `"squared_euclidean"` (default) | 2D, 3D | straight-line distance, squared so that the values stay integers: $dx^2 + dy^2$ (+ $dz^2$) |
| `"chamfer"` | 2D | 5 for a step to a side neighbour, 7 for a diagonal step: about 5 times the Euclidean distance |
| `"d4"` | 2D | steps between side neighbours: $\lvert dx\rvert + \lvert dy\rvert$ |
| `"d8"` | 2D | diagonal steps allowed: $\max(\lvert dx\rvert, \lvert dy\rvert)$ |
| `"d6"` | 3D | steps between face neighbours: $\lvert dx\rvert + \lvert dy\rvert + \lvert dz\rvert$ |
| `"d18"` | 3D | steps along a face or an edge |
| `"d26"` | 3D | steps along a face, an edge or a corner: $\max(\lvert dx\rvert, \lvert dy\rvert, \lvert dz\rvert)$ |

The result is a new `int32` array. The squared Euclidean distance is
computed with the algorithm of Meijster et al. (2000); the other distances
are shortest paths with the neighbours and weights of Pink's `ldist` and
`lchamfrein`. The squared Euclidean distance is also the default priority
of the sequential skeletons.

The code below is taken from
[`docs/examples/scripts/distance_maps.py`](scripts/distance_maps.py), which
makes the figure. The whole script is at the end of the page. The checks
against SciPy need SciPy.

## In 2D

```python
--8<-- "docs/examples/scripts/distance_maps.py:maps2d"
```

```text
2D squared_euclidean dtype int32, maximum 324
2D chamfer           dtype int32, maximum 90
2D d4                dtype int32, maximum 18
2D d8                dtype int32, maximum 16
```

The largest squared Euclidean distance is 324, a distance of 18 pixels.

## Comparison with SciPy

`scipy.ndimage` measures the distance to the nearest background pixel
inside the array only. Pad the image with one pixel of background before
comparing, so that the outside counts as background as in digitopo.

```python
--8<-- "docs/examples/scripts/distance_maps.py:check"
```

```text
squared_euclidean == edt**2: True
d4 == taxicab: True
d8 == chessboard: True
```

## In 3D

```python
--8<-- "docs/examples/scripts/distance_maps.py:maps3d"
```

```text
3D squared_euclidean dtype int32, maximum 45
3D d6                dtype int32, maximum 9
3D d18               dtype int32, maximum 6
3D d26               dtype int32, maximum 6
d6 == taxicab: True
d26 == chessboard: True
squared_euclidean == edt**2: True
```

![Distance maps of the seven kinds: four of a 2D shape, four of a slice of a 3D ball with a tunnel](../figures/distance-maps.png)

In the figure, each map has its own colour scale, from white (the
background) to dark blue (the largest value of that map). The lines of
equal distance are close to circles for the squared Euclidean distance,
and polygons for the path distances, which follow the grid.

!!! note "Overflow"
    A squared Euclidean distance of $2^{31}$ or more does not fit in
    `int32`: `distance_map` then raises `DigitopoError`. This happens only
    for images of tens of thousands of pixels per side.

??? note "The whole script"

    ```python
    --8<-- "docs/examples/scripts/distance_maps.py"
    ```

## Reference

A. Meijster, J. B. T. M. Roerdink, W. H. Hesselink, "A general algorithm
for computing distance transforms in linear time", in *Mathematical
Morphology and its Applications to Image and Signal Processing*, Springer,
2000, pp. 331-340.
