# SPDX-License-Identifier: CECILL-2.1
# Figures of docs/concepts.md. This script is the source of truth: the page
# includes parts of it with pymdownx.snippets. Run it from the repository root:
#     python docs/examples/scripts/concepts.py
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from digitopo import grayscale, skeleton, topology, watershed

FIGURES = Path(__file__).resolve().parents[2] / "figures"
GREY = (0.85, 0.85, 0.85)
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
TEXT = "#222222"


def new_figure(width, height, ncols):
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), facecolor="white",
                             edgecolor="#bbbbbb", linewidth=1)
    return fig, np.atleast_1d(axes)


def draw_pixels(ax, mask, colour=GREY, edge="#999999"):
    """Draw each True pixel of a 2D mask as a unit square (row 0 at the top)."""
    rows, cols = mask.shape
    for r, c in zip(*np.nonzero(mask)):
        ax.add_patch(Rectangle((c, rows - 1 - r), 1, 1, facecolor=colour,
                               edgecolor=edge, linewidth=0.6))
    ax.set_xlim(-0.2, cols + 0.2)
    ax.set_ylim(-0.2, rows + 0.2)
    ax.set_aspect("equal")
    ax.set_axis_off()


# 1. Connectivity pairs ------------------------------------------------------
# --8<-- [start:connectivity]
y, x = np.ogrid[-5:6, -5:6]
diamond = np.abs(x) + np.abs(y) == 4  # pixels that touch by their corners only

print("(8, 4):", topology.topology(diamond, 8))
print("(4, 8):", topology.topology(diamond, 4))
# --8<-- [end:connectivity]

fig, axes = new_figure(7.0, 2.8, 3)
n4 = np.zeros((3, 3), bool)
n4[1, :] = n4[:, 1] = True
n8 = np.ones((3, 3), bool)
for ax, mask, title in ((axes[0], n4, "4-neighbours"), (axes[1], n8, "8-neighbours")):
    draw_pixels(ax, mask)
    draw_pixels(ax, np.pad([[True]], 1), colour=BLUE)
    ax.set_title(title, fontsize=9, color=TEXT)
draw_pixels(axes[2], diamond)
t8, t4 = topology.topology(diamond, 8), topology.topology(diamond, 4)
axes[2].set_title(f"(8, 4): {t8.objects} object, {t8.holes} hole\n"
                  f"(4, 8): {t4.objects} objects, {t4.holes} holes", fontsize=9, color=TEXT)
fig.tight_layout()
fig.savefig(FIGURES / "concepts-connectivity.png", dpi=100)
plt.close(fig)


# 2. Simple points and topological numbers -----------------------------------
# --8<-- [start:simple]
shape = np.zeros((9, 13), bool)
shape[1:8, 1:6] = True        # a block
shape[4, 6:11] = True         # a line leaving it
shape[2:7, 10:12] = True      # a small block at the end of the line
shape[4, 2] = False           # a hole in the first block

t, t_bar = topology.topological_numbers(shape, 8)
simple = topology.simple_points(shape, 8)
types = topology.point_types(shape, 8)

points = {"corner": (1, 1), "line": (4, 8), "wall of the hole": (4, 1), "inside": (6, 3)}
for name, (r, c) in points.items():
    kind = topology.PointType(types[r, c]).name
    print(f"{name:17s} T={t[r, c]} T_bar={t_bar[r, c]} simple={simple[r, c]} {kind}")
print("simple points:", int(simple.sum()), "of", int(shape.sum()))
# --8<-- [end:simple]

fig, axes = new_figure(7.0, 2.6, 2)
draw_pixels(axes[0], shape)
draw_pixels(axes[0], simple, colour=BLUE)
axes[0].set_title("simple points (blue), connectivity 8", fontsize=9, color=TEXT)
colours = {topology.PointType.SIMPLE: BLUE, topology.PointType.SEPARATING: ORANGE,
           topology.PointType.INTERIOR: AQUA, topology.PointType.MULTIPLE: "#f2a600"}
colours = {code: colour for code, colour in colours.items() if (types == code).any()}
draw_pixels(axes[1], shape)
for code, colour in colours.items():
    draw_pixels(axes[1], types == code, colour=colour)
handles = [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="#999999") for c in colours.values()]
handles.append(Rectangle((0, 0), 1, 1, facecolor=GREY, edgecolor="#999999"))
labels = [k.name.lower() for k in colours] + ["other"]
axes[1].legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8,
               frameon=False)
axes[1].set_title("point_types(shape, 8)", fontsize=9, color=TEXT)
fig.tight_layout()
fig.savefig(FIGURES / "concepts-simple-points.png", dpi=100)
plt.close(fig)


# 3. The attachment of a pixel in the cubical complex -------------------------
def attachment(block):
    """Faces of the centre square of a 3 x 3 block shared with the other pixels.

    Returns the vertices (corner offsets) and the edges (side names) of the
    attachment and its Euler characteristic (vertices - edges).
    """
    rest = block.copy()
    rest[1, 1] = False
    edges = {name for name, (r, c) in
             {"top": (0, 1), "bottom": (2, 1), "left": (1, 0), "right": (1, 2)}.items()
             if rest[r, c]}
    corners = {"tl": [(0, 0), (0, 1), (1, 0)], "tr": [(0, 2), (0, 1), (1, 2)],
               "bl": [(2, 0), (2, 1), (1, 0)], "br": [(2, 2), (2, 1), (1, 2)]}
    vertices = {name for name, cells in corners.items() if any(rest[r, c] for r, c in cells)}
    return vertices, edges, len(vertices) - len(edges)


configurations = {
    "A": np.array([[0, 1, 1], [0, 1, 1], [0, 0, 0]], bool),
    "B": np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]], bool),
    "C": np.ones((3, 3), bool),
}
fig, axes = new_figure(7.0, 2.7, 3)
vertex_xy = {"tl": (1, 2), "tr": (2, 2), "bl": (1, 1), "br": (2, 1)}
edge_xy = {"top": ((1, 2), (2, 2)), "bottom": ((1, 1), (2, 1)),
           "left": ((1, 1), (1, 2)), "right": ((2, 1), (2, 2))}
for ax, (name, block) in zip(axes, configurations.items()):
    vertices, edges, euler = attachment(block)
    is_simple = bool(topology.simple_points(np.pad(block, 1), 8)[2, 2])
    print(f"{name}: {len(vertices)} vertices, {len(edges)} edges, chi = {euler}, "
          f"simple = {is_simple}")
    draw_pixels(ax, block)
    draw_pixels(ax, np.pad([[True]], 1), colour="white", edge="#555555")
    for side in edges:
        (x0, y0), (x1, y1) = edge_xy[side]
        ax.plot([x0, x1], [y0, y1], color=ORANGE, linewidth=4, solid_capstyle="round")
    for corner in vertices:
        ax.plot(*vertex_xy[corner], "o", color=ORANGE, markersize=8)
    ax.set_title(f"{name}: chi = {euler}, " + ("simple" if is_simple else "not simple"),
                 fontsize=9, color=TEXT)
fig.tight_layout()
fig.savefig(FIGURES / "concepts-attachment.png", dpi=100)
plt.close(fig)


# 4. Removing simple points one at a time, or all at once --------------------
# --8<-- [start:parallel]
bar = np.zeros((6, 10), bool)
bar[2:4, 2:8] = True                                   # two pixels thick

all_simple = topology.simple_points(bar, 8)
naive = bar & ~all_simple                              # remove them all at once
sequential = skeleton.ultimate_skeleton(bar, 8)        # one at a time
kernel = skeleton.parallel_skeleton(bar, 8)            # critical kernels

print("simple points:", int(all_simple.sum()), "of", int(bar.sum()))
for name, result in (("all at once", naive), ("sequential", sequential),
                     ("critical kernels", kernel)):
    print(f"{name:17s} {int(result.sum())} pixels, {topology.topology(result, 8)}")
# --8<-- [end:parallel]

fig, axes = new_figure(7.4, 1.9, 4)
panels = (("every point is simple", all_simple), ("all removed at once", naive),
          ("ultimate_skeleton", sequential), ("parallel_skeleton", kernel))
for ax, (title, result) in zip(axes, panels):
    draw_pixels(ax, np.ones_like(bar), colour="white", edge="#e4e4e4")
    draw_pixels(ax, bar)
    draw_pixels(ax, result, colour=BLUE)
    ax.set_title(title, fontsize=9, color=TEXT)
fig.tight_layout()
fig.savefig(FIGURES / "concepts-parallel.png", dpi=100)
plt.close(fig)


# 5. Sections of a grey-level image ------------------------------------------
# --8<-- [start:sections]
relief = np.zeros((9, 15), np.uint8)
relief[1:8, 1:7] = 100
relief[3:6, 3:5] = 200                 # a peak on the first bump
relief[1:8, 8:14] = 100
relief[4, 10:12] = 30                  # a pit in the second bump

for level in (50, 150):
    section = relief >= level
    print(f"section >= {level}:", topology.topology(section, 8))
kernel = grayscale.homotopic_kernel(relief, 4)
for level in (50, 150):
    print(f"kernel, section >= {level}:", topology.topology(kernel >= level, 8))
# --8<-- [end:sections]

fig, axes = new_figure(7.4, 1.9, 4)
panels = (("image", relief), ("section >= 50", relief >= 50),
          ("section >= 150", relief >= 150), ("homotopic_kernel", kernel))
for ax, (title, image) in zip(axes, panels):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255 if image.dtype == np.uint8 else 1,
              interpolation="nearest")
    ax.set_title(title, fontsize=9, color=TEXT)
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
fig.savefig(FIGURES / "concepts-sections.png", dpi=100)
plt.close(fig)


# 6. Topological watershed of a profile --------------------------------------
# --8<-- [start:watershed]
s = np.arange(60)
profile = (120 + 60 * np.cos(s / 4.0) + 40 * np.cos(s / 9.0)).astype(np.uint8)
lowered = watershed.topological_watershed(profile[np.newaxis, :], 4)[0]
inner = np.arange(1, len(s) - 1)
crests = inner[(lowered[inner] > lowered[inner - 1]) & (lowered[inner] > lowered[inner + 1])]
print("crests at", crests.tolist(), "levels", lowered[crests].tolist(), "of", profile[crests].tolist())
print("minima levels:", sorted(set(lowered.tolist()) - set(lowered[crests].tolist())))
# --8<-- [end:watershed]

fig, ax = plt.subplots(figsize=(6.0, 2.4), facecolor="white", edgecolor="#bbbbbb", linewidth=1)
ax.step(s, profile, where="mid", color="#8a8a8a", linewidth=2, label="image")
ax.step(s, lowered, where="mid", color=BLUE, linewidth=2, label="topological_watershed")
ax.set_xlabel("position", fontsize=9, color=TEXT)
ax.set_ylabel("grey level", fontsize=9, color=TEXT)
ax.tick_params(labelsize=8, colors=TEXT)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(fontsize=8, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(FIGURES / "concepts-watershed.png", dpi=100)
plt.close(fig)
