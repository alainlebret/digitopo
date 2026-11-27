# digitopo with NumPy, SciPy and scikit-image

digitopo keeps the conventions of pink26, so that code written for one
runs with the other. Some of them differ from those of scikit-image and
SciPy. This page lists the differences, and how to go from one library
to the other.

The code below is taken from
[`docs/examples/scripts/scikit_image.py`](scripts/scikit_image.py). The
whole script is at the end of the page. It needs SciPy and scikit-image
(installed by the `docs` and `test` extras).

## The differences

| Topic | scikit-image, SciPy | digitopo | How to convert |
| :--- | :--- | :--- | :--- |
| Connectivity | `connectivity` from 1 to `ndim`: the number of coordinates in which a neighbour may differ; often a default value | the number of neighbours: 4 or 8 in 2D, 6 or 26 in 3D (18 for the watershed); always given | `digitopo.connectivity(ndim, c)` and `digitopo.skimage_connectivity(ndim, n)` |
| Connectivity of the grey-level operators | none | the connectivity of the **minima** (the dark regions), not of the bright ones | see [below](#grey-levels-the-connectivity-of-the-minima) |
| Grey-level images | floats in [0, 1] accepted everywhere | `uint8` only, as in pink26 | `convert=True`, or `digitopo.interop.as_uint8` |
| Watershed | `segmentation.watershed(image, markers)`: labelled markers, returns labels | `watershed_lines`: a `bool` mask of markers, returns the lines | `digitopo.watershed.watershed_labels` |
| Distance map | `ndi.distance_transform_edt`: Euclidean distance (floats) to the zeros of the array, with `sampling` | `distance_map`: **squared** distance (`int32`); the outside of the array is background; no physical spacing | `np.sqrt`, and pad the mask with zeros for SciPy |

What is the same:

- the order of the axes, `(rows, columns)` and `(depth, rows, columns)`;
- the masks: any nonzero value is an object point, and the results are
  `bool`;
- `digitopo.topology.euler_characteristic` is `skimage.measure.euler_number`
  for the same connectivity;
- the physical spacing of `digitopo.measure`, called `spacing` as in
  `skimage.measure.regionprops`;
- `digitopo.DigitopoError` is a `ValueError`;
- the functions release the GIL, and none modifies its input.

## Connectivity

scikit-image and `scipy.ndimage.generate_binary_structure` count as
neighbours the points that differ by at most `c` coordinates, each by 1.
digitopo gives the number of these neighbours:

| `ndim` | scikit-image | digitopo |
| :--- | :--- | :--- |
| 2 | 1, 2 | 4, 8 |
| 3 | 1, 2, 3 | 6, 18, 26 |

```python
--8<-- "docs/examples/scripts/scikit_image.py:connectivity"
```

```text
digitopo 4 = scikit-image 1: objects 19 19 | Euler 14 14
digitopo 8 = scikit-image 2: objects 17 17 | Euler 11 11
scikit-image 2 in 3D = 18
```

!!! warning "The default values of scikit-image"
    `skimage.measure.label`, `skimage.measure.euler_number` and
    `skimage.morphology.local_minima` use `ndim` by default (8 in 2D), but
    `skimage.segmentation.watershed`, `skimage.morphology.remove_small_objects`
    and `remove_small_holes` use 1 (4 in 2D). digitopo has no default: give
    the connectivity in both libraries, and convert it.

## Grey levels: the connectivity of the minima

In `digitopo.grayscale` and `digitopo.watershed`, `connectivity` is the
connectivity of the minima, as in Pink: the bright regions use the
complementary one. On a 0/255 image, `connectivity=4` thins the object as
an 8-connected object:

```python
--8<-- "docs/examples/scripts/scikit_image.py:minima"
```

```text
kernel (minima 4) keeps the 8-topology of the object: True
```

## Grey levels: `uint8` and floats

The grey-level functions take `uint8` images, as in pink26. With
`convert=True`, they also take the images of scikit-image, through
`digitopo.interop.as_uint8`:

- floats in [0, 1]: `v` becomes `rint(255 * v)`, as with
  `skimage.util.img_as_ubyte`;
- `bool`: 0 and 255;
- other integers: kept, if they lie between 0 and 255.

NaN, floats outside [0, 1] and integers outside 0..255 raise
`DigitopoError` instead of being clipped. The result stays `uint8`.

```python
--8<-- "docs/examples/scripts/scikit_image.py:floats"
```

```text
sobel: float float64 from 0.0 to 0.59
same as as_uint8 first: True
without convert: unsupported dtype float64: expected uint8
```

The 256 levels merge close values of a float image. On the plateaus that
this creates, the place of a crest line depends on the order in which
digitopo visits the points.

## Watershed: labels, as in scikit-image

`watershed_labels(image, markers, connectivity)` takes the labelled markers
of `skimage.segmentation.watershed` and returns labels, 0 on the lines, as
`watershed_line=True` does. The image may be a float image in [0, 1]. The
lines are those of the topological watershed. Every connected region of
markers gets its own basin; the basins of the same label are then joined
through their lines, so that the lines left separate different labels
only.

Here, the coins of the scikit-image gallery: markers from two thresholds,
and the watershed of the gradient.

```python
--8<-- "docs/examples/scripts/scikit_image.py:labels"
```

```text
same label on 99.5% of the points; coins: 26 and 25
line points: 3339 and 3098
```

Two choices differ from `watershed_lines`, which follows pink26:

- the markers are the only points at level 0: two markers joined through
  points at 0 get two basins, separated by a line;
- the points of a marker that touch a marker of another label are no longer
  markers, since two touching markers would form one minimum, hence one
  basin. The line between the two basins runs through their contact. A
  label whose points all touch other labels raises `DigitopoError`.

scikit-image has a `mask` argument; `watershed_labels` has none. To
separate touching objects, give the background a marker of its own, then
drop it:

```python
--8<-- "docs/examples/scripts/scikit_image.py:touching"
```

```text
cells: 3 | each one 4-connected component: True
```

## Distance maps

`digitopo.distance.distance_map` returns squared distances, in `int32`,
and the outside of the array is background: a point on the side of the
array is at distance 1. `scipy.ndimage.distance_transform_edt` only looks
at the zeros of the array. Pad the mask with zeros to get the same values:

```python
--8<-- "docs/examples/scripts/scikit_image.py:distance"
```

```text
sqrt(distance_map) == edt: False
sqrt(distance_map) == edt of the padded mask: True
```

For a physical spacing, use `ndi.distance_transform_edt(..., sampling=...)`;
the lengths of `digitopo.measure.branches` take a `spacing`.

??? note "The whole script"

    ```python
    --8<-- "docs/examples/scripts/scikit_image.py"
    ```
