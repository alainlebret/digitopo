# Evaluating a segmentation

Overlap scores such as Dice barely change when a thin vessel is cut in
two, or when two branches are joined, although each of these errors
changes what is measured afterwards: number of objects, branches, loops.
`digitopo.evaluation` looks at the topology instead, for any
segmentation, including one produced by a neural network. Its two
functions are additions of digitopo, with no equivalent in pink26.

- `topology_errors(prediction, reference, connectivity)` returns the
  topology of the prediction minus the topology of the reference: signed
  differences of the number of objects, holes (2D) or tunnels (3D),
  cavities and of the Euler characteristic.
- `cl_dice(prediction, reference, connectivity)` is the centreline Dice of
  Shit et al. (2021). With $S_P$ and $S_R$ the skeletons of the prediction
  $P$ and of the reference $R$, the topological precision is
  $|S_P \cap R| / |S_P|$, the topological sensitivity is
  $|S_R \cap P| / |S_R|$, and clDice is their harmonic mean, between 0
  and 1.

The skeletons of `cl_dice` are digitopo's curvilinear skeletons: the
symmetric parallel skeleton for connectivity 8 or 26, the sequential one
for 4 or 6. The original article used the skeletonization of scikit-image,
so the values may differ slightly from other implementations.

The code below is taken from
[`docs/examples/scripts/evaluation.py`](scripts/evaluation.py), which makes
the figure. The whole script is at the end of the page.

## A reference vessel tree

```python
--8<-- "docs/examples/scripts/evaluation.py:reference"
```

```text
reference: Topology(objects=1, holes=0, cavities=0, euler=1)
```

## Three wrong segmentations

The first cuts the trunk, the second adds a bridge between two branches,
the third is the whole tree moved by two pixels.

```python
--8<-- "docs/examples/scripts/evaluation.py:predictions"
```

```text
cut      Dice 0.993  clDice 0.991  Topology(objects=1, holes=0, cavities=0, euler=1)
merged   Dice 0.951  clDice 0.908  Topology(objects=0, holes=1, cavities=0, euler=-1)
shifted  Dice 0.770  clDice 1.000  Topology(objects=0, holes=0, cavities=0, euler=0)
```

![The reference tree and three predictions: cut, merged by a bridge, shifted; added pixels in blue, missing pixels in orange](../figures/evaluation.png)

Read the three lines:

- **cut**: 4 rows of pixels are missing. Dice (0.993) and clDice (0.991)
  hardly change, but `topology_errors` reports one object too many
  (`objects=1`): the tree is in two pieces.
- **merged**: the bridge closes a loop. `topology_errors` reports one hole
  too many (`holes=1`); clDice drops more than Dice (0.908 against 0.951),
  because the skeleton of the bridge lies outside the reference.
- **shifted**: no topology error, and clDice is 1.000 because the skeleton
  of each mask lies inside the other mask; Dice drops to 0.770. The
  topology is right, the position is not.

So no single number is enough. `topology_errors` says whether the
topology is right; an overlap score says whether the objects are in the
right place; clDice is in between.

!!! warning "Global counts"
    The counts of `topology_errors` are global (Betti numbers of the whole
    image). They do not say which object is wrong, and an extra object in
    one place and a missing one in another place cancel out. All fields at
    0 does not mean that the objects are in the same place.

??? note "The whole script"

    ```python
    --8<-- "docs/examples/scripts/evaluation.py"
    ```

## Reference

S. Shit, J. C. Paetzold, A. Sekuboyina, I. Ezhov, A. Unger, A. Zhylka,
J. P. W. Pluim, U. Bauer, B. H. Menze, "clDice -- a novel
topology-preserving loss function for tubular structure segmentation",
CVPR 2021, pp. 16560-16569.
