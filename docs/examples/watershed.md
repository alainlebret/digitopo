# Watershed

This page computes the topological watershed of a grey-level image, the
watershed lines from markers, and compares these lines with those of
`skimage.segmentation.watershed`. The terms (lakes, W-destructible points)
are defined on the [concepts](../concepts.md#topological-watershed) page.

The code below is taken from
[`docs/examples/scripts/watershed.py`](scripts/watershed.py), which makes
the figure. The whole script is at the end of the page. It needs SciPy and
scikit-image (installed by the `docs` and `test` extras).

## The image

The functions of `digitopo.watershed` take a `uint8` image. Here, a smooth
random relief:

```python
--8<-- "docs/examples/scripts/watershed.py:image"
```

`connectivity` is the adjacency of the lakes, the basins and the minima: 4
or 8 in 2D, 6, 18 or 26 in 3D. Unlike the binary functions, the image has
no frame: a minimum that touches the side of the image is a minimum like
any other.

## Topological watershed

`topological_watershed` lowers the W-destructible points until none is
left. The result is at most the image at every point, with the same
minima, the same number of lakes at every level and the same level of
passes between the minima.

```python
--8<-- "docs/examples/scripts/watershed.py:topological"
```

```text
lowered <= image everywhere: True
regional minima before: 24 after: 24
points outside the minima after: 763 of 12288
```

The 24 minima of the image fill their basins; the 763 points left outside
the minima form thin crest lines, at the level of the passes (second panel
of the figure). On a plateau, the place of a crest line depends on the
order in which the points are visited, which is Pink's order.

## Watershed lines from markers

`watershed_lines` takes markers: each connected region of the markers
becomes the only minimum of its basin. The result is `True` on the lines.
Here the markers are the regional minima of the image, so that the result
can be compared with scikit-image given the same markers.

```python
--8<-- "docs/examples/scripts/watershed.py:lines"
```

```text
line pixels, digitopo: 778  scikit-image: 830
common: 380  digitopo within 1 pixel of scikit-image: 701
basins (4-connected), digitopo: 24  scikit-image: 24
```

![The image, its topological watershed, the watershed lines of digitopo on the image, and the lines of digitopo and scikit-image compared](../figures/watershed.png)

Both methods give 24 basins, one per marker. The lines are not the same
pixels: 380 of the 778 line pixels of digitopo are also line pixels of
scikit-image, and 701 are at most one pixel away from one. The two
algorithms differ: scikit-image floods the image from the markers with a
priority queue, while digitopo computes the topological watershed of the
image with the markers imposed at level 0. Where the relief is flat or
the crest is wide, the two choose different pixels for the line.

!!! note "Markers at level 0"
    The markers are imposed at level 0, so two markers joined through
    points at level 0 form one region, with no line between them.

??? note "The whole script"

    ```python
    --8<-- "docs/examples/scripts/watershed.py"
    ```

## References

- M. Couprie, G. Bertrand, "Topological gray-scale watershed
  transformation", Proc. SPIE Vision Geometry VI, vol. 3168, 1997,
  pp. 136-146.
- G. Bertrand, "On topological watersheds", *Journal of Mathematical
  Imaging and Vision* 22(2-3):217-230, 2005.
- M. Couprie, L. Najman, G. Bertrand, "Quasi-linear algorithms for the
  topological watershed", *Journal of Mathematical Imaging and Vision*
  22(2-3):231-249, 2005.
