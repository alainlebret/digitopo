"""Time a few functions of pink26 (C) and digitopo (Rust) on this machine,
check that both give the same result, and write the times to a JSON file.

    pip install digitopo scipy
    pip install pink26 --find-links https://github.com/alainlebret/pink26/releases/expanded_assets/v0.1.1
    python benches/timings.py timings-<machine>.json

digitopo is timed twice: on one thread (RAYON_NUM_THREADS=1, like pink26)
and on all the cores. Each time is the best of 5 runs (3 when a run takes
more than one second). The JSON file also describes the machine: OS, CPU,
number of cores, Python and library versions.

The Timings workflow runs this script on the GitHub runners; the personal
site turns the JSON files into a table.
"""

import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
from scipy import ndimage as ndi


def blobs(shape, sigma):
    return ndi.gaussian_filter(np.random.default_rng(0).random(shape), sigma) > 0.5


def relief(shape, sigma):
    smooth = ndi.gaussian_filter(np.random.default_rng(0).random(shape), sigma)
    return (255 * (smooth - smooth.min()) / np.ptp(smooth)).astype(np.uint8)


def cases():
    """(name, image, module, function, arguments after the image)."""
    for image, shape, connectivity in [("2D 1024×1024", (1024, 1024), 8),
                                       ("3D 128×128×128", (128, 128, 128), 26)]:
        mask = blobs(shape, 4 if len(shape) == 2 else 3)
        grey = relief(shape, 3)
        markers = np.random.default_rng(1).random(shape) < 0.001
        yield "simple_points", image, mask, "topology", "simple_points", (connectivity,)
        yield "ultimate_skeleton", image, mask, "skeleton", "ultimate_skeleton", (connectivity,)
        yield "curvilinear_skeleton", image, mask, "skeleton", "curvilinear_skeleton", (connectivity,)
        yield "distance_map (squared Euclidean)", image, mask, "distance", "distance_map", ("squared_euclidean",)
        yield "watershed_lines", image, grey, "watershed", "watershed_lines", (markers, connectivity)
    # The homotopic thinning of a grey-level image is slow in 3D: 64^3 only.
    yield "homotopic_thinning", "2D 1024×1024", relief((1024, 1024), 3), "grayscale", "homotopic_thinning", (8,)
    yield "homotopic_thinning", "3D 64×64×64", relief((64, 64, 64), 3), "grayscale", "homotopic_thinning", (26,)


def best(function):
    start = time.perf_counter()
    result = function()
    times = [time.perf_counter() - start]
    for _ in range(2 if times[0] > 1 else 4):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return min(times), result


def same(a, b):
    if isinstance(a, tuple):
        return all(np.array_equal(x, y) for x, y in zip(a, b))
    return np.array_equal(a, b)


def worker(libraries):
    """Times the cases with the given libraries; prints JSON."""
    modules = {name: __import__(name) for name in libraries}
    rows = []
    for name, image, data, module, function, args in cases():
        row = {"function": name, "image": image}
        results = {}
        for library, top in modules.items():
            __import__(f"{library}.{module}")
            call = getattr(getattr(top, module), function)
            row[library], results[library] = best(lambda: call(data, *args))
        if len(results) == 2:
            row["same"] = bool(same(*results.values()))
        rows.append(row)
    print(json.dumps(rows))


def cpu_name():
    system = platform.system()
    try:
        if system == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        if system == "Linux":
            out = subprocess.run(["lscpu"], capture_output=True, text=True, check=True).stdout
            for line in out.splitlines():
                key, _, value = line.partition(":")
                if key.strip() in ("Model name", "Nom de modèle"):
                    return value.strip()
        if system == "Windows":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or "unknown"


def os_name():
    system = platform.system()
    if system == "Darwin":
        return f"macOS {platform.mac_ver()[0]}"
    if system == "Linux":
        try:
            return platform.freedesktop_os_release()["PRETTY_NAME"]
        except OSError:
            return f"Linux {platform.release()}"
    if system == "Windows":
        return f"Windows {platform.release()} ({platform.version()})"
    return f"{system} {platform.release()}"


def run(libraries, threads=None):
    env = dict(os.environ)
    if threads:
        env["RAYON_NUM_THREADS"] = str(threads)
    out = subprocess.run([sys.executable, __file__, "--worker", *libraries],
                         env=env, capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def main(output):
    import digitopo
    import pink26

    shared = run(["pink26", "digitopo"])  # digitopo on all the cores
    single = run(["digitopo"], threads=1)
    rows = []
    for row, one in zip(shared, single):
        rows.append({
            "function": row["function"],
            "image": row["image"],
            "pink26": row["pink26"],
            "digitopo_1_thread": one["digitopo"],
            "digitopo": row["digitopo"],
            "same": row["same"],
        })
        print(f"{row['image']:16s} {row['function']:34s} pink26 {row['pink26']:8.4f}s  "
              f"digitopo 1 thread {one['digitopo']:8.4f}s  all cores {row['digitopo']:8.4f}s  "
              f"same={row['same']}")
    machine = {
        "label": os.environ.get("TIMINGS_LABEL") or platform.node(),
        "os": os_name(),
        "arch": platform.machine(),
        "cpu": cpu_name(),
        "cores": os.cpu_count(),
        "python": platform.python_version(),
        "pink26": pink26.__version__,
        "digitopo": digitopo.__version__,
        "numpy": np.__version__,
        "date": time.strftime("%Y-%m-%d"),
    }
    with open(output, "w", encoding="utf-8") as f:
        json.dump({"machine": machine, "rows": rows}, f, indent=1, ensure_ascii=False)
    print(json.dumps(machine, ensure_ascii=False))
    if not all(row["same"] for row in rows):
        sys.exit("pink26 and digitopo differ on some cases")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2:])
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "timings.json")
