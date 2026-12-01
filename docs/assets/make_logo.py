# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE).
"""Draw the digitopo logo: a ring of pixels and its ultimate skeleton.

The ring is a 23 x 23 binary image with a gentle wobble; its skeleton is
computed by digitopo itself (8-connectivity), so the orange curve is the
real result of the library: one object, one hole, and the skeleton keeps
the hole. The script checks that, then writes logo.svg next to itself.

Usage: python docs/assets/make_logo.py   (digitopo installed)
"""

from pathlib import Path

import numpy as np
from digitopo import skeleton, topology

SIZE = 23
GROUND = "#111827"
OBJECT = "#9FB1CC"
SKELETON = "#FF9A3D"
VIEW = 256  # viewBox side
CELL = 10  # side of a pixel in the viewBox
RADIUS = 48  # corner radius of the tile


def ring() -> np.ndarray:
    y, x = np.mgrid[:SIZE, :SIZE].astype(float)
    c = (SIZE - 1) / 2
    dx, dy = x - c, y - c
    theta = np.arctan2(dy, dx)
    r = np.hypot(dx, dy)
    wobble = 1 + 0.10 * np.sin(2 * theta + 0.7) + 0.06 * np.cos(3 * theta - 0.4)
    return (r <= 9.4 * wobble) & (r >= 4.6 * wobble)


def runs(row: np.ndarray):
    """Start and length of each run of True in a row."""
    start = None
    for i, on in enumerate([*row.tolist(), False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            yield start, i - start
            start = None


def rects(mask: np.ndarray, x0: float, y0: float, fill: str) -> list[str]:
    out = []
    for i, row in enumerate(mask):
        for j, n in runs(row):
            out.append(
                f'<rect x="{x0 + j * CELL:g}" y="{y0 + i * CELL:g}" '
                f'width="{n * CELL}" height="{CELL}" fill="{fill}"/>'
            )
    return out


def main() -> None:
    mask = ring()
    skel = skeleton.ultimate_skeleton(mask, 8)
    for image in (mask, skel):
        t = topology.topology(image, 8)
        assert (t.objects, t.holes) == (1, 1), t
    # Centre the bounding box of the ring in the tile.
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    mask = mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    skel = skel[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    x0 = (VIEW - mask.shape[1] * CELL) / 2
    y0 = (VIEW - mask.shape[0] * CELL) / 2
    body = [
        f'<rect width="{VIEW}" height="{VIEW}" rx="{RADIUS}" fill="{GROUND}"/>',
        *rects(mask & ~skel, x0, y0, OBJECT),
        *rects(skel, x0, y0, SKELETON),
    ]
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {VIEW} {VIEW}" '
        f'shape-rendering="crispEdges" '
        f'role="img" aria-label="digitopo: a ring of pixels and its skeleton">\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )
    (Path(__file__).parent / "logo.svg").write_text(svg)


if __name__ == "__main__":
    main()
