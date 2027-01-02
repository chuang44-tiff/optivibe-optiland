"""A ray that fails is seen at every surface, also behind an aperture.

The lens is a plano-convex one in air (index 1.7, back radius -10): a ray higher
than ``LIMIT`` on its back is totally reflected there, and one higher than the
radius misses the sphere. A failed ray has no position on the next surface, so an
aperture there takes it for a clipped one. The aperture of the missed surface
itself does so too; ``curved`` is the lens for that.

The mutations these catch are named at each test.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import optiland.backend as be
import pytest
from optiland.fileio import load_optiland_file, save_optiland_file
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.physical_apertures.offset_radial import OffsetRadialAperture
from optiland.physical_apertures.radial import RadialAperture
from optiland.physical_apertures.rectangular import RectangularAperture
from optiland.physical_apertures.spider import SpiderAperture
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


def curved(
    radius, aperture=None, field=0.0, surface=2, beam=11.0, gap=3.0, coefficients=None
):
    """A thick lens with a plane back: ``radius`` is its front, ``surface`` 1 or
    2, which has ``aperture``, an aperture or a radius. The plane stop stands
    ``gap`` before it, or behind it when the front is surface 1."""
    front = {"radius": radius, "thickness": 8.0, "material": IdealMaterial(1.5)}
    if aperture is not None:
        front["aperture"] = (
            RadialAperture(aperture) if np.isscalar(aperture) else aperture
        )
    if coefficients:
        front.update(surface_type="even_asphere", coefficients=list(coefficients))
    plane = {"radius": np.inf, "thickness": 5.0}
    if surface == 1:
        rows = [front, {**plane, "is_stop": True}]
    else:
        rows = [{**plane, "thickness": gap, "is_stop": True}, front, plane]
    lens = Optic()
    rows = [{"radius": np.inf, "thickness": np.inf}, *rows, {}]
    for k, row in enumerate(rows):
        lens.surfaces.add(index=k, **row)
    lens.set_aperture("EPD", 2.0 * beam)
    lens.fields.set_type("angle")
    lens.fields.add(y=field)
    lens.wavelengths.add(WAVE, is_primary=True)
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


def _lost(lens, hy=0.0):
    lens.trace(0.0, hy, WAVE, 12, "hexapolar")
    return design_verify.lost_rays(lens)


def _past(beam=11.0, radius=7.0):
    """The rays of a parallel beam on the axis that run past a sphere."""
    return _radii() * beam > radius


# mutations: the question left out; its answer turned round
@_NUDGES
@pytest.mark.parametrize("radius", [7.0, -7.0])
def test_a_missed_ray_is_lost_when_the_surface_ends_inside_its_aperture(radius, nudge):
    lost = _lost(curved(radius, 50.0, beam=11.0 * nudge))
    assert lost.tolist() == _past().tolist()
    assert lost.sum() == 300
    for aperture in (6.9, 5.0):  # the glass fills the opening: the mount stops them
        assert not _lost(curved(radius, aperture, beam=11.0 * nudge)).any()


# mutation: the question asked from surface 2 on
@pytest.mark.parametrize("radius", [7.0, -7.0])
def test_the_first_surface_is_asked_too(radius):
    lost = _lost(curved(radius, 50.0, surface=1))
    assert lost.tolist() == _past().tolist()


# mutation: lost whenever a ray misses
@pytest.mark.parametrize("field", [60.0, -60.0])
def test_a_wide_angle_beam_past_a_glass_that_fills_its_aperture_is_cut(field):
    for aperture, count in ((19.0, 0), (50.0, _radii().size)):
        lens = curved(20.0, aperture, field=field, beam=18.0, gap=14.0)
        lost = _lost(lens, 1.0)
        assert not np.isfinite(be.to_numpy(lens.surfaces[2].x)).any()  # all miss
        assert lost.sum() == count


# mutation: the grid without its ends
@pytest.mark.parametrize("aperture", [1e5, 7.001])
def test_an_aperture_wider_than_the_glass_does_not_cut(aperture):
    assert _lost(curved(7.0, aperture)).tolist() == _past().tolist()


# mutations: the height asked in the whole square, not inside the aperture; 33 points
# a side
@pytest.mark.parametrize(
    ("aperture", "ends"),
    [
        (RectangularAperture(-4.5, 4.5, -4.5, 4.5), False),  # corners at 6.4
        (RectangularAperture(-6.0, 6.0, -6.0, 6.0), True),  # corners at 8.5
        (OffsetRadialAperture(3.0, 0.0, 0.0, 9.0), True),  # reaches over the rim
        # reaches 7.03; 33 points a side see 6.97 only
        (OffsetRadialAperture(3.0, 0.0, 2.85, 2.85), True),
        (OffsetRadialAperture(3.0, 0.0, 0.0, 3.0), False),
        (RadialAperture(6.0, 2.0), False),  # its square has corners without a height
    ],
    ids=[
        "rectangle",
        "wide rectangle",
        "circle over",
        "circle just over",
        "circle inside",
        "ring",
    ],
)
def test_apertures_of_other_forms_are_asked_where_they_open(aperture, ends):
    lost = _lost(curved(7.0, aperture))
    assert lost.tolist() == (_past() & ends).tolist()


def test_a_second_kind_of_surface_is_asked_the_same_way():
    for aperture, ends in ((6.9, False), (50.0, True)):
        lens = curved(7.0, aperture, coefficients=(0.0, 1e-5))
        lost = _lost(lens)
        missed = ~np.isfinite(be.to_numpy(lens.surfaces[2].x))
        assert missed.sum() == 300
        assert lost.tolist() == (missed & ends).tolist()


def _stand_in(aperture, sag=None):
    """A surface whose height is 0 for every input, unless ``sag`` is given."""
    sag = sag or (lambda x, y: np.zeros_like(x))
    return SimpleNamespace(aperture=aperture, geometry=SimpleNamespace(sag=sag))


def _refuse(*args):
    raise RuntimeError("cannot be read")


def _inside_only(x, y):
    if np.any(np.hypot(x, y) > 5.0):
        _refuse()
    return np.zeros_like(x)


class _NoExtent:
    @property
    def extent(self):
        _refuse()


# mutations: isfinite(extent), inside.any(), the except, errstate taken out
@pytest.mark.parametrize(
    "surface",
    [
        lambda: _stand_in(SpiderAperture(1.0, 3)),
        lambda: _stand_in(RadialAperture(5.0) - RadialAperture(5.0)),  # empty
        lambda: _stand_in(_NoExtent()),
        lambda: _stand_in(RadialAperture(5.0), _refuse),
        lambda: curved(7.0, 50.0).surfaces[2],
    ],
    ids=["spider", "empty", "no extent", "no height", "r 50 on R 7"],
)
def test_what_cannot_be_shown_to_fill_the_aperture_does_not(surface):
    surface = surface()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert design_verify._fills_its_aperture(surface) is False
    assert [str(w.message) for w in caught] == []


# mutation: the height asked at every point and indexed afterwards
def test_the_height_is_asked_inside_the_aperture_only():
    surface = _stand_in(RadialAperture(5.0), _inside_only)
    assert design_verify._fills_its_aperture(surface) is True


def _clipping_lens():
    return plano(OVER, {3: 5.7})


def _reflecting_own_aperture():
    return plano(OVER, {3: 50.0})


def _reflecting_aperture_behind():
    return plano(OVER, {4: 50.0})


# mutations: asked for every ray that is 0; ~cut left out; ~lost left out
def test_the_surface_is_asked_only_about_a_ray_that_first_stops_without_a_position(
    monkeypatch,
):
    monkeypatch.setattr(design_verify, "_fills_its_aperture", _refuse)
    for make, count in (
        (_clipping_lens, 0),
        (_reflecting_own_aperture, 72),
        (_reflecting_aperture_behind, 72),
    ):
        lens = make()
        _trace(lens)
        assert design_verify.lost_rays(lens).sum() == count
    cut = _made()
    cut.surfaces[1].intensity[1] = 0.0
    cut.surfaces[2].intensity[1] = 0.0
    cut.surfaces[2].x[1] = math.nan
    assert design_verify.lost_rays(cut).tolist() == [False, False]
    lost = _made()
    lost.surfaces[1].L[1] = math.nan
    lost.surfaces[2].intensity[1] = 0.0
    lost.surfaces[2].x[1] = math.nan
    assert design_verify.lost_rays(lost).tolist() == [False, True]


# mutations: x and y asked only; isnan in place of isfinite
@pytest.mark.parametrize(("name", "value"), [("z", math.nan), ("x", math.inf)])
def test_any_of_the_three_coordinates_without_a_value_is_no_position(name, value):
    lens = _made(**{name: (1, 1, value)})
    lens.surfaces[1].intensity[1] = 0.0  # a record made by hand has no aperture
    assert design_verify.lost_rays(lens).tolist() == [False, True]


# mutation: be.array left out
def test_both_backends_see_the_same_rays_miss(set_test_backend):
    assert _lost(curved(7.0, 50.0)).tolist() == _past().tolist()
    assert not _lost(curved(7.0, 6.9)).any()
    # this aperture takes arrays of the backend only
    assert not _lost(curved(7.0, OffsetRadialAperture(3.0, 0.0, 0.0, 3.0))).any()


# mutation: the question left out
def test_the_check_and_the_image_numbers_see_a_missed_ray():
    lens = curved(7.0, 50.0)
    report = verify_system(lens)
    assert report.verdict == "fail" and _nonfinite(report)
    for call in (
        lambda: metrics.rms_spot_polychromatic(lens, 0.0, 0.0),
        lambda: metrics.rms_wfe_by_wavelength(lens, 0.0),
    ):
        assert "fail" in _words(call)
    lens = curved(7.0, 6.9)
    report = verify_system(lens)
    assert report.verdict == "pass" and not _nonfinite(report)
    assert any(w.startswith("vignetting") for w in report.warnings)
    assert metrics.rms_spot_polychromatic(lens, 0.0, 0.0) > 0
    assert metrics.rms_wfe_by_wavelength(lens, 0.0)[WAVE] > 0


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
