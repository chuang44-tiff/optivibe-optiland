"""Measure a demo lens against its brief by tracing rays with Optiland alone.

None of this project's own tools are used, so the numbers check what the agent
reported. Run it from the repository folder with the name of the demo::

    uv run python demos/measure.py camera
    uv run python demos/measure.py scan
    uv run python demos/measure.py camera ../my-lens/BEST_camera.json

The system of the brief is set here, whatever the file says. Every row is
compared with its limit; the exit status is 1 when one is missed.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from optiland.fileio import load_optiland_file
from optiland.rays import RealRays

HERE = Path(__file__).parent


class Table:
    """Prints one row per target and counts the misses."""

    def __init__(self):
        """Start without a miss."""
        self.missed = 0

    def add(self, name, value, low=-math.inf, high=math.inf, unit="", digits=3):
        """Print a value beside its limits; a value that is no number is a miss."""
        good = low - 1e-9 <= value <= high + 1e-9
        self.missed += not good
        if math.isinf(low):
            limit = f"<= {high}"
        elif math.isinf(high):
            limit = f">= {low}"
        else:
            limit = f"{low} to {high}"
        text = f"{value:.{digits}f} {unit}"
        print(f"{name:34}{text:14}{limit:18}{'pass' if good else 'MISSED'}")

    def say(self, name, told, good):
        """Print a row that is a yes or a no."""
        self.missed += not good
        print(f"{name:34}{told:32}{'pass' if good else 'MISSED'}")


def rays_of(rays, place):
    """Return traced rays as plain arrays; stop when one is lost or clipped."""
    names = ("x", "y", "L", "M", "N", "opd", "i")
    out = {k: np.array(getattr(rays, k), dtype=float).ravel() for k in names}
    if not all(np.isfinite(v).all() for v in out.values()) or (out["i"] <= 0).any():
        raise SystemExit(f"MISSED: a ray is lost or clipped at {place}")
    return out


def pupil(n):
    """Return the points of an even n by n grid inside the unit circle."""
    line = (np.arange(n) + 0.5) / n * 2 - 1
    x, y = np.meshgrid(line, line)
    inside = x**2 + y**2 <= 1
    return x[inside], y[inside]


def positions(lens):
    """Return the vertex of every surface on the axis in mm."""
    return np.ravel(np.asarray(lens.surfaces.positions, dtype=float))


def glass_of(lens, wave):
    """Return the numbers of the surfaces with glass behind them."""
    surfaces = list(lens.surfaces.surfaces)[:-1]
    index = [float(np.ravel(s.material_post.n(wave))[0]) for s in surfaces]
    return [i for i, n in enumerate(index) if i > 0 and n > 1.01]


def shape(table, lens, top, wave, limits):
    """Measure thicknesses, gaps, diameter, surfaces and glasses.

    Args:
        table: Where the rows go.
        lens: The lens.
        top: The largest height of any beam on every surface in mm.
        wave: The wavelength in um at which glass is told from air.
        limits: The most elements, aspheres and mm of diameter.
    """
    surfaces, z = list(lens.surfaces.surfaces), positions(lens)
    glass, stop = glass_of(lens, wave), lens.surfaces.stop_index
    plate = stop not in glass and stop - 1 not in glass  # not on a face of glass

    def sag(i, height):
        # A face is ground to the edge of its beam and flat from there on.
        if plate and i == stop:
            return z[i]
        value = surfaces[i].geometry.sag(0.0, float(min(height, top[i])))
        value = float(np.ravel(value)[0])
        if not math.isfinite(value):
            raise SystemExit(f"MISSED: surface {i} does not reach its own beam")
        return z[i] + value

    def least(i, j, height):
        # the smallest distance from face i to face j, from the axis to a height
        heights = [*np.linspace(0, height, 60), *np.minimum((top[i], top[j]), height)]
        return min(sag(j, h) - sag(i, h) for h in heights)

    table.add("elements", len(glass), high=limits[0], digits=0)
    table.add("largest clear diameter", 2 * top[1:-1].max(), high=limits[2], unit="mm")
    centre = min(z[i + 1] - z[i] for i in glass)
    table.add("thinnest glass, centre", centre, low=1.0, unit="mm")
    edge = min(least(i, i + 1, max(top[i], top[i + 1])) for i in glass)
    table.add("thinnest glass, axis to edge", edge, low=0.7, unit="mm")
    faces = [i for i in range(glass[0], glass[-1] + 2) if not (plate and i == stop)]
    gaps = [
        least(i, j, min(top[i], top[j]))
        for i, j in zip(faces, faces[1:], strict=False)
        if i not in glass
    ]
    if plate:
        # It reaches outward, so the whole face of each neighbour has to clear it.
        before, after = [i for i in faces if i < stop], [i for i in faces if i > stop]
        gaps += [least(before[-1], stop, top[before[-1]])] if before else []
        gaps += [least(stop, after[0], top[after[0]])] if after else []
    table.add("smallest air gap, stop included", min(gaps), low=0.15, unit="mm")
    round_ones = ("Plane", "StandardGeometry")
    shaped = [
        s
        for s in surfaces
        if type(s.geometry).__name__ not in round_ones
        or abs(float(getattr(s.geometry, "k", 0) or 0)) > 0
    ]
    table.add("aspheric surfaces", len(shaped), high=limits[1], digits=0)
    flat = type(surfaces[-1].geometry).__name__ == "Plane"
    table.say("image surface", "flat" if flat else "curved", flat)
    names = [
        getattr(surfaces[i].material_post, "name", None)
        if type(surfaces[i].material_post).__name__ == "Material"
        else None
        for i in glass
    ]
    table.say(
        "glasses from a catalog", f"{sum(map(bool, names))} of {len(glass)}", all(names)
    )
    print("  " + ", ".join(str(n) for n in names))


# --- the camera lens ------------------------------------------------------------

WAVES = {0.4861: 1, 0.5461: 2, 0.5876: 2, 0.6563: 1}  # um: weight
PRIMARY = 0.5876
HEIGHTS = [0.0, 2.75, 5.5, 7.0, 8.8]  # real image heights in mm
CONTRAST = {60: [0.68, 0.60, 0.52, 0.40, 0.28], 100: [0.45, 0.28, 0.28, 0.10, 0.10]}
PUPIL_DIAMETER = 5.714  # mm


def load_camera(path):
    """Load a camera lens and set the system of the brief on it."""
    lens = load_optiland_file(str(path))
    lens.set_aperture("EPD", PUPIL_DIAMETER)
    lens.fields.fields.clear()
    lens.fields.set_type("real_image_height")
    for height in HEIGHTS:
        lens.fields.add(y=height)
    lens.wavelengths.wavelengths.clear()
    for wave, weight in WAVES.items():
        lens.wavelengths.add(wave, is_primary=wave == PRIMARY, weight=weight)
    lens.ray_tracer.set_aiming("robust")
    return lens


def camera_rays(lens, height, wave, px, py):
    """Trace rays of one field point through the real stop."""
    px, py = np.atleast_1d(px).astype(float), np.atleast_1d(py).astype(float)
    hy = np.full_like(px, height / HEIGHTS[-1])
    # The search for the stop may try a ray that misses; the final rays are checked.
    with np.errstate(invalid="ignore"):
        rays = lens.trace_generic(np.zeros_like(px), hy, px, py, wave)
    return rays_of(rays, f"image height {height} mm, {wave} um")


def spread(px, py, r, order=8):
    """Return how much each ray's share of the pupil is stretched in direction."""
    powers = [(a, b) for a in range(order + 1) for b in range(order + 1 - a)]
    base = np.stack([px**a * py**b for a, b in powers], 1)
    along_x = np.stack([a * px ** max(a - 1, 0) * py**b for a, b in powers], 1)
    along_y = np.stack([b * px**a * py ** max(b - 1, 0) for a, b in powers], 1)
    fit_l, fit_m = (np.linalg.lstsq(base, r[k], rcond=None)[0] for k in "LM")
    return np.abs(
        (along_x @ fit_l) * (along_y @ fit_m) - (along_y @ fit_l) * (along_x @ fit_m)
    )


def contrast(lens, height, frequencies, n=80):
    """Return the lower of tangential and sagittal MTF, all wavelengths together.

    Every ray stands for a plane wave that arrives at the image. Their sum is the
    light around the image point, computed over the whole width that n rays across
    the pupil can tell apart; its line spread gives the MTF.
    """
    px, py = pupil(n)
    center = camera_rays(lens, height, PRIMARY, 0.0, 0.0)["y"][0]
    total = np.zeros((2, len(frequencies)), dtype=complex)
    steps = np.arange(-2 * n, 2 * n) / (4 * n)
    for wave, weight in WAVES.items():
        r = camera_rays(lens, height, wave, px, py)
        k = 2 * math.pi / (wave * 1e-3)
        phase = k * (r["opd"] - r["L"] * r["x"] - r["M"] * (r["y"] - center))
        amplitude = np.sqrt(spread(px, py, r)) * np.exp(1j * (phase - phase[0]))
        u, v = (steps * wave * 1e-3 * (n - 1) / np.ptp(r[a]) for a in "LM")
        along_x = np.exp(1j * k * np.outer(u, r["L"])) * amplitude
        light = np.abs(along_x @ np.exp(1j * k * np.outer(v, r["M"])).T) ** 2
        for axis, place in ((0, v), (1, u)):
            line = light.sum(axis)
            for i, f in enumerate(frequencies):
                part = (line * np.exp(-2j * math.pi * f * place)).sum() / line.sum()
                total[axis, i] += weight * part
    return np.abs(total).min(0) / sum(WAVES.values())


def camera(path):
    """Measure a camera lens; return the number of missed targets."""
    lens, table = load_camera(path), Table()
    focal = float(np.ravel(lens.paraxial.f2())[0])
    table.add("focal length", focal, 15.8, 16.2, "mm")
    sine = abs(camera_rays(lens, 0.0, PRIMARY, 0.0, 1.0)["M"][0])
    table.add("working f-number", 1 / (2 * sine), 2.75, 2.85)

    camera_rays(lens, 1e-3 * HEIGHTS[-1], PRIMARY, 0.0, 0.0)
    y = np.array(lens.surfaces.y, dtype=float).reshape(lens.surfaces.num_surfaces, -1)
    paraxial = y[-1, 0] / y[0, 0]
    distortion = angle = 0.0
    light = []
    rim = np.linspace(0, 2 * math.pi, 180, endpoint=False)
    top = np.zeros(lens.surfaces.num_surfaces)
    for i, height in enumerate(HEIGHTS):
        for f, value in zip(CONTRAST, contrast(lens, height, CONTRAST), strict=True):
            table.add(f"MTF at {f} lp/mm, {height} mm", value, low=CONTRAST[f][i])
        chief = camera_rays(lens, height, PRIMARY, 0.0, 0.0)
        source = float(np.ravel(lens.surfaces.y)[0])
        angle = max(angle, math.degrees(math.acos(min(1.0, abs(chief["N"][0])))))
        if height:
            off = chief["y"][0] / (paraxial * source) - 1
            distortion = max(distortion, abs(off) * 100)
        for wave in WAVES:
            edge = camera_rays(lens, height, wave, np.cos(rim), np.sin(rim))
            x, y = np.array(lens.surfaces.x), np.array(lens.surfaces.y)
            top = np.maximum(top, np.hypot(x, y).max(1))
            if wave == PRIMARY:
                a, b = edge["L"], edge["M"]
                area = a * np.roll(b, -1) - np.roll(a, -1) * b
                light.append(abs(area.sum()) / 2)
    table.add("largest distortion", distortion, high=3.5, unit="%")
    corner = light[-1] / light[0] * 100
    table.add("light in the corner", corner, low=45, unit="%", digits=1)
    table.add("largest chief-ray angle", angle, high=18, unit="deg", digits=2)
    z, glass = positions(lens), glass_of(lens, PRIMARY)
    first, last = z[glass[0]], z[glass[-1] + 1]
    table.add("object to first vertex", first - z[0], 499.99, 500.01, "mm")
    table.add("first vertex to sensor", z[-1] - first, high=70, unit="mm")
    table.add("last vertex to sensor", z[-1] - last, low=12, unit="mm")
    shape(table, lens, top, PRIMARY, (11, 0, 40))
    return table.missed


# --- the scan lens --------------------------------------------------------------

BANDS = {
    "A": ({0.81: 1, 0.85: 2, 0.89: 1}, 6),
    "B": ({1.0: 1, 1.05: 2, 1.1: 1}, 8),
}  # um: weight, and the limit of the spot in um
ANGLES = [-7.5, -3.75, 0.0, 3.75, 7.5]  # beam angles in degrees
FOCAL = 35.8  # mm, of the scan law


def scan(path):
    """Measure a scan lens; return the number of missed targets."""
    lens, table = load_optiland_file(str(path)), Table()
    surfaces, stop = list(lens.surfaces.surfaces), lens.surfaces.stop_index
    z, top = positions(lens), np.zeros(len(surfaces))

    def trace(ax, ay, wave, x, y):
        """Trace a beam that crosses the pivot plane at x, y."""
        tx, ty = math.tan(math.radians(ax)), math.tan(math.radians(ay))
        cosine, one = 1 / math.sqrt(1 + tx * tx + ty * ty), np.ones_like(x)
        start = one * (z[stop] - 1.0)
        way = one * tx * cosine, one * ty * cosine, one * cosine
        rays = RealRays(x - tx, y - ty, start, *way, one, one * wave)
        for i in range(stop, len(surfaces)):
            surfaces[i].trace(rays)
            here = rays_of(rays, f"{ax}, {ay} degrees, {wave} um, surface {i}")
            top[i] = max(top[i], np.hypot(here["x"], here["y"]).max())
        return here

    axis, small = np.zeros(1), np.array([1e-3])
    px, py = (2.0 * p for p in pupil(24))
    turn = np.linspace(0, 2 * math.pi, 72, endpoint=False)
    rim_x, rim_y = 2.0 * np.cos(turn), 2.0 * np.sin(turn)
    centroids = {}
    for name, (band, limit) in BANDS.items():
        center = max(band, key=band.get)
        spot = law = incidence = 0.0
        for ax in ANGLES:
            for ay in ANGLES:
                beams = [(w, trace(ax, ay, lam, px, py)) for lam, w in band.items()]
                total = sum(band.values()) * len(px)
                cx, cy = (sum(w * r[k].sum() for w, r in beams) / total for k in "xy")
                square = sum(
                    w * ((r["x"] - cx) ** 2 + (r["y"] - cy) ** 2).sum()
                    for w, r in beams
                )
                spot = max(spot, math.sqrt(square / total) * 1e3)
                centroids[name, ax, ay] = (cx, cy)
                ideal = (FOCAL * math.radians(ax), FOCAL * math.radians(ay))
                chief = trace(ax, ay, center, axis, axis)
                law = max(law, math.dist((chief["x"][0], chief["y"][0]), ideal) * 1e3)
                for lam in band:
                    trace(ax, ay, lam, rim_x, rim_y)
                    cosine = abs(trace(ax, ay, lam, axis, axis)["N"][0])
                    angle = math.degrees(math.acos(min(1.0, cosine)))
                    incidence = max(incidence, angle)
        near = trace(0.0, 0.0, center, axis, small)
        focal = -small[0] * near["N"][0] / near["M"][0]
        table.add(f"band {name}: focal length", focal, 35.3, 36.3, "mm")
        table.add(f"band {name}: worst RMS spot radius", spot, high=limit, unit="um")
        table.add(f"band {name}: worst scan-law error", law, high=70, unit="um")
        table.add(f"band {name}: worst chief-ray angle", incidence, high=1, unit="deg")
    grid = [(ax, ay) for ax in ANGLES for ay in ANGLES]
    apart = max(math.dist(centroids["A", *g], centroids["B", *g]) for g in grid)
    table.add("bands apart, worst", apart * 1e3, high=15, unit="um")
    glass = glass_of(lens, 0.85)
    first, last = z[glass[0]], z[glass[-1] + 1]
    table.add("pivot to first vertex", first - z[stop], 10, 22, "mm")
    table.add("last vertex to target", z[-1] - last, low=23, unit="mm")
    table.add("pivot to target", z[-1] - z[stop], high=95, unit="mm")
    shape(table, lens, top, 0.85, (8, 2, 36))
    return table.missed


DEMOS = {
    "camera": (camera, HERE / "camera-lens/run-3/result_camera.json"),
    "scan": (scan, HERE / "scan-lens/result_scan.json"),
}


def main():
    """Measure the lens named on the command line."""
    if len(sys.argv) not in (2, 3) or sys.argv[1] not in DEMOS:
        raise SystemExit("usage: measure.py camera|scan [LENS.json]")
    check, path = DEMOS[sys.argv[1]]
    missed = check(Path(sys.argv[2]) if len(sys.argv) == 3 else path)
    print(f"{missed} missed" if missed else "every row passes")
    raise SystemExit(bool(missed))


if __name__ == "__main__":
    main()
