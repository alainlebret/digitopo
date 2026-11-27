"""Time digitopo against pink26 and check that the results are identical.

Usage: python benches/compare_pink26.py
Each time is the best of 5 runs. RAYON_NUM_THREADS limits digitopo's threads.
"""

import time

import numpy as np
from scipy import ndimage as ndi

import digitopo
from digitopo import skeleton, topology, watershed

try:
    import pink26
except ImportError:  # timings of digitopo only
    pink26 = None


def blobs(shape, sigma):
    return ndi.gaussian_filter(np.random.default_rng(0).random(shape), sigma) > 0.5


def best(function, runs=5):
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - start)
    return min(times), result


def same(a, b):
    if isinstance(a, tuple):
        return all(np.array_equal(x, y) for x, y in zip(a, b))
    return np.array_equal(a, b)


FUNCTIONS = [
    ("topology", "simple_points"),
    ("topology", "topological_numbers"),
    ("topology", "point_types"),
    ("topology", "euler_characteristic"),
    ("topology", "topology"),
    ("skeleton", "ultimate_skeleton"),
    ("skeleton", "curvilinear_skeleton"),
    ("skeleton", "parallel_skeleton"),
]


def relief(shape, sigma):
    smooth = ndi.gaussian_filter(np.random.default_rng(0).random(shape), sigma)
    return (255 * (smooth - smooth.min()) / np.ptp(smooth)).astype(np.uint8)

print(f"digitopo {digitopo.__version__}")
print(f"{'image':12s} {'function':22s} {'pink26':>9s} {'digitopo':>9s}  same")
for label, mask, connectivity in [
    ("2D 1024^2", blobs((1024, 1024), 4), 8),
    ("3D 128^3", blobs((128, 128, 128), 3), 26),
]:
    for module, name in FUNCTIONS:
        ours_time, ours = best(lambda: getattr(globals()[module], name)(mask, connectivity))
        theirs = None
        if pink26 is not None and hasattr(getattr(pink26, module), name):
            theirs_time, theirs = best(lambda: getattr(getattr(pink26, module), name)(mask, connectivity))
            print(f"{label:12s} {name:22s} {theirs_time:8.3f}s {ours_time:8.3f}s  {same(ours, theirs)}")
        else:
            print(f"{label:12s} {name:22s} {'-':>9s} {ours_time:8.3f}s")

for label, image, connectivity in [
    ("2D 1024^2", relief((1024, 1024), 3), 8),
    ("3D 128^3", relief((128, 128, 128), 3), 26),
]:
    markers = np.random.default_rng(1).random(image.shape) < 0.001
    for name, args in [("topological_watershed", (image, connectivity)),
                       ("watershed_lines", (image, markers, connectivity))]:
        ours_time, ours = best(lambda: getattr(watershed, name)(*args))
        if pink26 is not None:
            theirs_time, theirs = best(lambda: getattr(pink26.watershed, name)(*args))
            print(f"{label:12s} {name:22s} {theirs_time:8.3f}s {ours_time:8.3f}s  {same(ours, theirs)}")
        else:
            print(f"{label:12s} {name:22s} {'-':>9s} {ours_time:8.3f}s")

from digitopo import grayscale, measure  # noqa: E402

for label, image, connectivity in [
    ("2D 1024^2", relief((1024, 1024), 3), 8),
    ("3D 64^3", relief((64, 64, 64), 3), 26),
]:
    for name in ("homotopic_kernel", "homotopic_thinning"):
        ours_time, ours = best(lambda: getattr(grayscale, name)(image, connectivity), runs=3)
        if pink26 is not None:
            theirs_time, theirs = best(lambda: getattr(pink26.grayscale, name)(image, connectivity), runs=3)
            print(f"{label:12s} {name:22s} {theirs_time:8.3f}s {ours_time:8.3f}s  {same(ours, theirs)}")
        else:
            print(f"{label:12s} {name:22s} {'-':>9s} {ours_time:8.3f}s")

for label, mask, connectivity in [
    ("2D 1024^2", blobs((1024, 1024), 4), 8),
    ("3D 128^3", blobs((128, 128, 128), 3), 26),
]:
    skel = skeleton.parallel_skeleton(mask, connectivity, "curvilinear")
    ours_time, result = best(lambda: measure.branches(skel, connectivity), runs=3)
    print(f"{label:12s} {'measure.branches':22s} {'-':>9s} {ours_time:8.3f}s  ({len(result)} branches)")

from digitopo import distance  # noqa: E402

for label, mask, kinds in [
    ("2D 1024^2", blobs((1024, 1024), 4), ["squared_euclidean", "chamfer", "d4", "d8"]),
    ("3D 128^3", blobs((128, 128, 128), 3), ["squared_euclidean", "d6", "d18", "d26"]),
]:
    for kind in kinds:
        ours_time, ours = best(lambda: distance.distance_map(mask, kind))
        name = f"distance_map {kind}"
        if pink26 is not None:
            theirs_time, theirs = best(lambda: pink26.distance.distance_map(mask, kind))
            print(f"{label:12s} {name:22s} {theirs_time:8.3f}s {ours_time:8.3f}s  {same(ours, theirs)}")
        else:
            print(f"{label:12s} {name:22s} {'-':>9s} {ours_time:8.3f}s")

mask = blobs((1024, 1024), 4)
for name, args in [("zhang_wang_thinning", ()), ("guo_hall_thinning", (1,)),
                   ("guo_hall_thinning", (2,)), ("guo_hall_thinning", (3,))]:
    ours_time, ours = best(lambda: getattr(skeleton, name)(mask, *args))
    label = name if not args else f"guo_hall_thinning {args[0]}"
    if pink26 is not None:
        theirs_time, theirs = best(lambda: getattr(pink26.skeleton, name)(mask, *args))
        print(f"{'2D 1024^2':12s} {label:22s} {theirs_time:8.3f}s {ours_time:8.3f}s  {same(ours, theirs)}")
    else:
        print(f"{'2D 1024^2':12s} {label:22s} {'-':>9s} {ours_time:8.3f}s")
