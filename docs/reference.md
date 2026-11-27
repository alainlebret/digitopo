# API reference

The reference pages are generated from the docstrings of the modules
(numpydoc style). Each page lists the members of the module's `__all__`.

| Module | Content |
| :--- | :--- |
| [`digitopo.topology`](api/topology.md) | Topological numbers, simple points, point types and classes, end, curve and junction points, Euler characteristic, topology |
| [`digitopo.skeleton`](api/skeleton.md) | Sequential and parallel homotopic skeletons, classic 2D thinnings |
| [`digitopo.watershed`](api/watershed.md) | Topological watershed, watershed lines from markers, labelled basins as in scikit-image |
| [`digitopo.grayscale`](api/grayscale.md) | Homotopic thinning, thickening, kernel and lambda-kernel of grey-level images |
| [`digitopo.distance`](api/distance.md) | Distance maps (7 kinds) |
| [`digitopo.io`](api/io.md) | Reading and writing Pink PGM files |
| [`digitopo.evaluation`](api/evaluation.md) | Topological evaluation of a segmentation: topology errors, clDice |
| [`digitopo.measure`](api/measure.md) | Branches of a skeleton, their lengths, pruning of spurs |
| [`digitopo.interop`](api/interop.md) | Conventions of scikit-image: connectivity, conversion to `uint8` |

Conventions shared by all the modules (see [Design of the API](API.md)):

- any `array_like` is accepted; every nonzero value is an object point;
- 2D arrays are `(rows, columns)`, 3D arrays `(depth, rows, columns)`;
- the outside of the array is background (except for the watershed and the
  grey-level operators, see their pages);
- `connectivity` has no default (see
  [digitopo with scikit-image](examples/scikit-image.md) for the
  conversion);
- no function modifies its input.

::: digitopo
    options:
      show_root_heading: false
      heading_level: 2
