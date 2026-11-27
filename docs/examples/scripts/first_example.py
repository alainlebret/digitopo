# SPDX-License-Identifier: CECILL-2.1
# Figure of docs/index.md. This script is the source of truth: the page
# includes it with pymdownx.snippets. Run it from the repository root:
#     python docs/examples/scripts/first_example.py
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from digitopo import skeleton, topology

# --8<-- [start:compute]
y, x = np.ogrid[-12:13, -12:13]
ring = (x**2 + y**2 <= 100) & (x**2 + y**2 >= 25)  # a disk with a hole
curve = skeleton.ultimate_skeleton(ring, 8)  # 8-connected object

print("ring: ", int(ring.sum()), "pixels,", topology.topology(ring, 8))
print("curve:", int(curve.sum()), "pixels,", topology.topology(curve, 8))
# --8<-- [end:compute]

# --8<-- [start:plot]
FIGURES = Path(__file__).resolve().parents[2] / "figures"


def overlay(obj, thin):
    """White background, object in light grey, thin result in blue."""
    rgb = np.ones(obj.shape + (3,))
    rgb[obj] = (0.85, 0.85, 0.85)
    rgb[thin] = (0.145, 0.490, 0.878)  # #257de0
    return rgb


fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.8), facecolor="white",
                         edgecolor="#bbbbbb", linewidth=1)
axes[0].imshow(overlay(ring, np.zeros_like(ring)), interpolation="nearest")
axes[0].set_title("ring: 1 object, 1 hole", fontsize=9)
axes[1].imshow(overlay(ring, curve), interpolation="nearest")
axes[1].set_title("ultimate_skeleton(ring, 8)", fontsize=9)
for ax in axes:
    ax.set_axis_off()
fig.tight_layout()
fig.savefig(FIGURES / "first-example.png", dpi=100)
# --8<-- [end:plot]
