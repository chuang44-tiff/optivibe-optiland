"""A ray that fails is seen at every surface, also behind an aperture.

The lens is a plano-convex one in air (index 1.7, back radius -10): a ray higher
than ``LIMIT`` on its back is totally reflected there, and one higher than the
radius misses the sphere. A failed ray has no position on the next surface, so an
aperture there takes it for a clipped one.

The mutations these catch are named at each test.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import optiland.backend as be
import pytest
from optiland.fileio import load_optiland_file, save_optiland_file
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.samples.microscopes import UVReflectingMicroscope
from optiland.samples.telescopes import HubbleTelescope

from optivibe_optiland.design import MetricRefused, metrics, verify_system
from optivibe_optiland.design import verify as design_verify

pytestmark = pytest.mark.usefixtures("numpy_entry")

LIMIT = 10.0 / 1.7
OVER = 1.03 * LIMIT  # 72 of the 469 rays of 12 hexapolar rings are reflected
UNDER = 0.99 * LIMIT
WAVE = 0.5876
NAMES = ("x", "y", "z", "L", "M", "N", "opd", "intensity")
_DEMOS = Path(__file__).parents[2] / "demos"
# the half beam as it is and moved, so that no count hangs on a ray at an edge
_NUDGES = pytest.mark.parametrize("nudge", [1.0, 1.0 + 1e-12], ids=["0", "1e-12"])


def plano(height, apertures=None, wavelengths=(WAVE,), aiming=None):
    """The lens at a half beam; ``apertures``: surface to radius."""
    lens = Optic()
    rows = [
        {"thickness": np.inf, "radius": np.inf},
        {"thickness": 3.0, "radius": np.inf},
        {
            "thickness": 4.0,
            "radius": np.inf,
            "material": IdealMaterial(1.7),
            "is_stop": True,
        },
        {"thickness": 2.0, "radius": -10.0},
        {"thickness": 3.0, "radius": np.inf},
        {},
    ]
    for k, row in enumerate(rows):
        if apertures and k in apertures:
            row["aperture"] = 2.0 * apertures[k]
        lens.surfaces.add(index=k, **row)
    lens.set_aperture("EPD", 2.0 * height)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    for i, value in enumerate(wavelengths):
        lens.wavelengths.add(value, is_primary=i == 0)
    lens.updater.update_paraxial()
    lens.updater.image_solve()
    if aiming:
        lens.ray_tracer.set_aiming(aiming)
    return lens


def _trace(lens, rings=12):
    return lens.trace(0.0, 0.0, WAVE, rings, "hexapolar")


def _radii(rings=12):
    from optiland.distribution import create_distribution

    points = create_distribution("hexapolar")
    points.generate_points(rings)
    return np.hypot(be.to_numpy(points.x), be.to_numpy(points.y))


# mutations: the image alone asked; the position alone looked at
@_NUDGES
@pytest.mark.parametrize("surface", [None, 1, 2, 3, 4, 5])
def test_a_reflected_ray_is_lost_whatever_stands_behind_it(surface, nudge):
    lens = plano(OVER * nudge, None if surface is None else {surface: 50.0})
    _trace(lens)
    lost = design_verify.lost_rays(lens)
    assert lost.shape == (469,)
    assert lost.sum() == (_radii() * OVER > LIMIT).sum() == 72


def test_no_ray_of_a_lens_under_its_limit_is_lost():
    lens = plano(UNDER, {4: 50.0})
    _trace(lens)
    assert not design_verify.lost_rays(lens).any()


# mutation: a cut ray looked at again behind its cut (intensity 0 not looked at)
@pytest.mark.parametrize("surface", [2, 3], ids=["front", "back"])
def test_a_ray_that_an_aperture_stops_is_cut_whatever_becomes_of_it(surface):
    lens = plano(OVER, {surface: 5.7})
    rays = _trace(lens)
    assert (be.to_numpy(rays.i) == 0).sum() == 72
    assert not design_verify.lost_rays(lens).any()


# mutation: the order of cut and lost exchanged at one surface
@_NUDGES
def test_a_ray_that_misses_a_surface_outside_its_aperture_hits_the_mount(nudge):
    radii = _radii() * 11.0
    for apertures, count in (
        (None, (radii > LIMIT).sum()),
        ({3: 9.0}, ((radii > LIMIT) & (radii <= 9.0)).sum()),
    ):
        lens = plano(11.0 * nudge, apertures)
        _trace(lens)
        assert design_verify.lost_rays(lens).sum() == count
    assert (radii > LIMIT).sum() == 342
    assert ((radii > LIMIT) & (radii <= 9)).sum() == 144


def _made(sizes=(2, 2, 2), **changes):
    """A record made by hand: ``changes`` is ``name=(surface, ray, value)``."""
    surfaces = []
    for size in sizes:
        surfaces.append(SimpleNamespace(**{name: np.ones(size) for name in NAMES}))
    for name, (k, ray, value) in changes.items():
        getattr(surfaces[k], name)[ray] = value
    return SimpleNamespace(surfaces=surfaces)


# mutations: each of the eight left out in turn; begun at surface 1
@pytest.mark.parametrize("value", [math.nan, math.inf])
@pytest.mark.parametrize("surface", [0, 1, 2], ids=["object", "middle", "image"])
@pytest.mark.parametrize("name", NAMES)
def test_each_of_the_eight_values_alone_marks_a_ray(name, surface, value):
    lost = design_verify.lost_rays(_made(**{name: (surface, 1, value)}))
    assert lost.tolist() == [False, True]


def test_a_cut_ray_stays_cut_when_its_intensity_is_not_a_value_later():
    lens = _made()
    lens.surfaces[1].intensity[1] = 0.0
    lens.surfaces[2].intensity[1] = math.nan
    lens.surfaces[2].x[1] = math.nan
    assert not design_verify.lost_rays(lens).any()


# mutation: the last surface's intensity used for all
def test_a_ray_lost_before_it_is_cut_is_lost():
    lens = _made()
    lens.surfaces[1].L[1] = math.nan
    lens.surfaces[2].intensity[1] = 0.0
    assert design_verify.lost_rays(lens).tolist() == [False, True]


def test_no_record_means_no_lost_ray():
    assert design_verify.lost_rays(_made((0, 0, 0))).size == 0


# mutations: lengths broadcast; surfaces without a record skipped
@pytest.mark.parametrize("sizes", [(5, 1, 5), (5, 0, 5), (5, 5, 0), (3, 5, 5)], ids=str)
def test_records_of_two_lengths_are_not_of_one_trace(sizes):
    lost = design_verify.lost_rays(_made(sizes))
    assert lost.tolist() == [True] * 5


def test_a_paraxial_trace_leaves_no_record_of_real_rays():
    lens = plano(OVER)
    lens.surfaces.reset()
    lens.paraxial.trace(0.0, 1.0, WAVE)
    assert be.to_numpy(lens.surfaces[-1].y).size  # the trace did write
    assert design_verify.lost_rays(lens).size == 0


def _words(call):
    with pytest.raises(MetricRefused) as caught:
        call()
    return str(caught.value)


def _probe(lens):
    metrics._require_no_failed_rays(lens, 0.0, WAVE)


def _blur(lens):
    metrics._blur(lens, 0.0, WAVE, (0.0, 0.0))


def _spot(lens):
    metrics.rms_spot_polychromatic(lens, 0.0, 0.0)


def _wave(lens):
    metrics._wfe_one(lens, 0.0, WAVE)


def _referred(lens):
    metrics._referred_wavefront(lens, 0.0, 0.0, WAVE, 12, np.zeros(3), 1.0)


# mutations: the question left out at each place of metrics.py in turn
@pytest.mark.parametrize(
    ("call", "factor"),
    [
        (_probe, 1.003),  # only the ring on the pupil edge is reflected
        (_blur, 1.03),
        (_spot, 1.03),
        (_wave, 1.03),
        (_referred, 1.03),
    ],
    ids=["probe", "blur", "spot", "wavefront", "referred"],
)
def test_each_image_number_asks_behind_its_own_trace(monkeypatch, call, factor):
    if call is _wave:
        monkeypatch.setattr(metrics, "_require_no_failed_rays", lambda *a, **k: None)
    call(plano(UNDER, {4: 50.0}))  # a lens that loses nothing gives its number
    assert "fail" in _words(lambda: call(plano(factor * LIMIT, {4: 50.0})))


def _poison(lens):
    """Make the record of the last trace say that its first ray failed."""
    surface = lens.surfaces[2]
    values = np.array(be.to_numpy(surface.L), dtype=float)
    values[0] = math.nan
    surface.L = values


def _fake_bundles(monkeypatch, lose):
    """The first three traces of the check: those of ``lose`` (0 chief ray, 1
    ring, 2 hexapolar) leave a lost ray in the record."""
    real = design_verify._bundles
    seen = []

    def bundles(lens, frac, wl):
        runs = real(lens, frac, wl)
        if seen:
            return runs
        seen.append(True)

        def wrap(k, run):
            def traced():
                rays = run()
                if k in lose:
                    _poison(lens)
                return rays

            return traced

        return tuple(wrap(k, run) for k, run in enumerate(runs))

    monkeypatch.setattr(design_verify, "_bundles", bundles)


def _nonfinite(report):
    return [c for c in report.checks if c.name == "trace_nonfinite"]


# mutation: asked once after the last trace
@pytest.mark.parametrize(
    "lose", [(0, 1), (1,), (2,)], ids=["chief and ring", "ring", "inner bundle"]
)
def test_the_check_asks_behind_each_of_its_traces(monkeypatch, lose):
    assert verify_system(plano(UNDER, aiming="robust")).verdict == "pass"
    _fake_bundles(monkeypatch, lose)
    report = verify_system(plano(UNDER, aiming="robust"))
    assert report.verdict == "fail" and _nonfinite(report)


# mutation: asked after the last group only
def test_a_grouped_trace_with_a_lost_ray_is_left_to_the_three(monkeypatch):
    lens = plano(UNDER, aiming="iterative")
    sizes = design_verify._Traces()
    assert design_verify._trace_grouped(lens, 0.0, WAVE, sizes) is not None
    real = lens.trace_generic
    calls = []

    def first_lost(*args, **kwargs):
        rays = real(*args, **kwargs)
        if not calls:
            _poison(lens)
        calls.append(True)
        return rays

    monkeypatch.setattr(lens, "trace_generic", first_lost)
    assert design_verify._trace_grouped(lens, 0.0, WAVE, sizes) is None


# mutation: asked once after the loop over the colors
def test_a_spot_of_two_colors_asks_behind_each(monkeypatch):
    lens = plano(UNDER, wavelengths=(WAVE, 0.65))
    assert metrics.rms_spot_polychromatic(lens, 0.0, 0.0) > 0
    real = lens.trace
    calls = []

    def first_lost(*args, **kwargs):
        rays = real(*args, **kwargs)
        if not calls:
            _poison(lens)
        calls.append(True)
        return rays

    monkeypatch.setattr(lens, "trace", first_lost)
    assert "fail" in _words(lambda: metrics.rms_spot_polychromatic(lens, 0.0, 0.0))
    assert len(calls) == 1


# The verdicts of the lenses with obscurations and of the demos, as before.
@pytest.mark.parametrize(
    ("make", "verdict"),
    [
        (HubbleTelescope, "pass"),
        (UVReflectingMicroscope, "pass"),
        (lambda: _demo("camera-lens/run-1/result_camera.json"), "pass"),
        (lambda: _demo("camera-lens/run-2/result_camera.json"), "pass"),
        (lambda: _demo("camera-lens/run-3/result_camera.json"), "pass"),
        (lambda: _demo("scan-lens/result_scan.json"), "pass"),
    ],
    ids=["Hubble", "UVMicroscope", "camera1", "camera2", "camera3", "scan"],
)
def test_lenses_with_apertures_and_the_demos_keep_their_verdicts(
    tmp_path, make, verdict
):
    path = tmp_path / "lens.json"
    save_optiland_file(make(), str(path))
    report = verify_system(load_optiland_file(str(path)))
    assert report.verdict == verdict
    assert not _nonfinite(report)


def _demo(name):
    return Optic.from_dict(json.loads((_DEMOS / name).read_text(encoding="utf-8")))
