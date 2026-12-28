"""The polychromatic MTF: against OpticStudio, at any frequency and for blur."""

from __future__ import annotations

import dataclasses
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

import optiland.backend as be
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture, RectangularAperture
from optiland.psf import MMDFTPSF
from optiland.samples.objectives import CookeTriplet, DoubleGauss

from optivibe_optiland import assess
from optivibe_optiland.design import metrics
from optivibe_optiland.design.criteria import Criterion
from optivibe_optiland.session import DesignSession

_COLORS = ((0.4861, False), (0.5876, True), (0.6563, False))
_PRIMARY = ((0.5876, True),)
_BLUR_FIX = "refocus the lens or reduce its blur: the image is too wide for this MTF"
_COLOR_FIX = (
    "reduce lateral color until it is under half a line period at this frequency"
)


def _singlet(defocus: float, colors=_COLORS, epd: float = 8.0) -> Optic:
    """A biconvex N-BK7 singlet, stop behind it, image ``defocus`` mm early."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=np.inf)
    add(index=1, thickness=5.0, radius=60.0, material="N-BK7")
    add(index=2, thickness=3.0, radius=-60.0)
    add(index=3, thickness=54.21373894 - defocus, is_stop=True)
    add(index=4)
    lens.set_aperture("EPD", epd)
    lens.fields.set_type("angle")
    for angle in (0.0, 2.0, 3.0):
        lens.fields.add(y=angle)
    for wavelength, primary in colors:
        lens.wavelengths.add(wavelength, is_primary=primary)
    return lens


def _parabola(epd: float) -> Optic:
    """A parabolic mirror of focal length 50 mm, perfect on axis."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=np.inf)
    add(
        index=1,
        thickness=-50.0,
        radius=-100.0,
        conic=-1.0,
        material="mirror",
        is_stop=True,
    )
    add(index=2)
    lens.set_aperture("EPD", epd)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.fields.add(y=1.0)  # a system needs a field off the axis
    lens.wavelengths.add(0.5876, is_primary=True)
    return lens


def _system(lens: Optic, weights=None):
    system = assess._system_from_lens(lens)
    if weights is None:
        return system
    return dataclasses.replace(system, wavelength_weights=tuple(weights))


def _measure(lens: Optic, fraction: float | None, nu: float, system=None):
    criterion = Criterion(
        "mtf",
        "mtf_poly",
        fraction,
        {"frequency_lpmm": nu},
        "ge",
        0.0,
        "target",
        (),
        "",
    )
    return metrics.measure(lens, criterion, system or _system(lens))


def _value(array) -> float:
    return float(np.ravel(be.to_numpy(array))[0])


def _psf(lens: Optic, hy: float, wavelength: float, rays: int):
    return MMDFTPSF(
        lens,
        field=(0.0, hy),
        wavelength=wavelength,
        num_rays=rays,
        image_size=round(2.5 * rays),
    )


def _one_period_sum(lens: Optic, hy: float, nu: float, rays: int) -> tuple:
    """T and S of a lens, every wavelength weighed 1, summed at ``nu``."""
    primary = float(lens.primary_wavelength)
    y0 = _value(lens.trace_generic(0.0, hy, 0.0, 0.0, primary).y)
    t = s = 0.0
    colors = [float(w) for w in lens.wavelengths.get_wavelengths()]
    for wavelength in colors:
        psf = _psf(lens, hy, wavelength, rays)
        image = np.asarray(be.to_numpy(psf.psf), dtype=float)
        pitch = float(psf.pixel_pitch) * 1e-3
        c = (np.arange(len(image)) - len(image) // 2) * pitch
        wave = np.exp(-2j * np.pi * nu * c)
        dy = _value(lens.trace_generic(0.0, hy, 0.0, 0.0, wavelength).y) - y0
        shift = np.exp(-2j * np.pi * nu * dy)
        t += (image.sum(axis=1) * wave).sum() / image.sum() * shift
        s += (image.sum(axis=0) * wave).sum() / image.sum()
    return abs(t) / len(colors), abs(s) / len(colors)


# -- against OpticStudio (FFT MTF, sampling 512), T and S at 5, 10, 20, 50 -----

_NU = (5.0, 10.0, 20.0, 50.0)
_ZEMAX = [
    ("cooke", "all", 0.0, "0.9758 0.9392 0.8334 0.3985"),
    ("cooke", "all", 0.7, "0.9080/0.9542 0.7242/0.8640 0.3673/0.6259 0.0646/0.2024"),
    ("cooke", "all", 1.0, "0.9420/0.9533 0.8275/0.8585 0.5240/0.5927 0.0883/0.1472"),
    ("cooke", "primary", 0.0, "0.9783 0.9485 0.8676 0.5211"),
    (
        "cooke",
        "primary",
        0.7,
        "0.9197/0.9481 0.7578/0.8423 0.4165/0.5668 0.0583/0.1353",
    ),
    (
        "cooke",
        "primary",
        1.0,
        "0.9530/0.9480 0.8621/0.8390 0.5948/0.5378 0.1352/0.1120",
    ),
    ("gauss", "all", 0.0, "0.9619 0.8933 0.7201 0.3823"),
    (
        "gauss",
        "all",
        10 / 14,
        "0.9152/0.8315 0.7347/0.4913 0.3307/0.0234 0.0254/0.0041",
    ),
    ("gauss", "all", 1.0, "0.7990/0.6475 0.4025/0.1060 0.0582/0.0062 0.0069/0.0032"),
    ("gauss", "primary", 0.0, "0.9626 0.8968 0.7275 0.3314"),
    (
        "gauss",
        "primary",
        10 / 14,
        "0.9108/0.8225 0.7201/0.4646 0.2882/0.0161 0.0072/0.0043",
    ),
    (
        "gauss",
        "primary",
        1.0,
        "0.7845/0.6304 0.3658/0.0773 0.0761/0.0072 0.0243/0.0098",
    ),
    ("singlet_0.5", "all", 0.0, "0.8892 0.6632 0.2161 0.0083"),
    ("singlet_2.0", "all", 0.0, "0.0937 0.0280 0.0441 0.0025"),
]
_LENSES = {
    "cooke": CookeTriplet,
    "gauss": DoubleGauss,
    "singlet_0.5": lambda: _singlet(0.5),
    "singlet_2.0": lambda: _singlet(2.0),
}


@pytest.mark.parametrize(
    "name, colors, hy, cells",
    _ZEMAX,
    ids=[f"{n}-{c}-{h:.3f}" for n, c, h, _ in _ZEMAX],
)
def test_the_mtf_is_opticstudios(name, colors, hy, cells):
    lens = _LENSES[name]()
    system = _system(lens, None if colors == "all" else (0.0, 1.0, 0.0))
    for nu, cell in zip(_NU, cells.split(), strict=True):
        wanted = [float(v) for v in (cell.split("/") * 2)[:2]]
        got = metrics.polychromatic_mtf(lens, system, hy, nu)
        assert got == pytest.approx(wanted, abs=0.008), f"{nu} lp/mm"


# -- a fast, perfect mirror against the diffraction formula -------------------


def _diffraction(nu: float, cutoff: float) -> float:
    v = min(nu / cutoff, 1.0)
    return 2.0 / math.pi * (math.acos(v) - v * math.sqrt(1.0 - v * v))


@pytest.mark.parametrize("epd", [12.5, 25.0, 50.0])
def test_a_perfect_mirror_gives_the_diffraction_mtf(epd):
    lens = _parabola(epd)
    marginal = lens.trace_generic(0.0, 0.0, 0.0, 1.0, 0.5876)
    working_f = 1.0 / (2.0 * abs(_value(marginal.M)))
    cutoff = 1000.0 / (0.5876 * working_f)
    for nu in (50.0, 300.0, 600.0):
        t, s = metrics.polychromatic_mtf(lens, _system(lens), 0.0, nu)
        wanted = _diffraction(nu, cutoff)
        assert (t, s) == pytest.approx((wanted, wanted), abs=0.01), f"{nu} lp/mm"


def test_an_image_surface_turned_over_changes_nothing():
    lens = DoubleGauss()  # lateral color, so the offsets between colors count
    system = _system(lens)
    wanted = metrics.polychromatic_mtf(lens, system, 0.7, 50.0)
    lens.surfaces.surfaces[-1].geometry.cs.rx = math.pi  # the same plane
    got = metrics.polychromatic_mtf(lens, system, 0.7, 50.0)
    assert got == pytest.approx(wanted, abs=1e-4)


# -- above the limit frequency ------------------------------------------------


def test_the_frequency_where_the_samples_repeat_gives_zero():
    lens = DoubleGauss()
    system = _system(lens, (0.0, 1.0, 0.0))
    pitch = float(_psf(lens, 0.7, lens.primary_wavelength, 128).pixel_pitch)
    assert metrics.polychromatic_mtf(lens, system, 0.7, 1000.0 / pitch) == (0.0, 0.0)


def test_the_limit_is_half_the_sampling_frequency():
    lens = DoubleGauss()
    system = _system(lens, (0.0, 1.0, 0.0))
    pitch = float(_psf(lens, 0.0, lens.primary_wavelength, 128).pixel_pitch)
    limit = 1000.0 / (2.0 * pitch)
    assert metrics._poly_mtf(lens, system, 0.0, limit).beyond
    assert not metrics._poly_mtf(lens, system, 0.0, 0.999 * limit).beyond


def test_above_the_limit_zero_is_said_without_refusal_or_warning(tmp_path):
    lens = DoubleGauss()
    m = _measure(lens, 0.7, 5000.0)
    assert (m.value, m.why, m.unreliable, m.unreliable_kinds) == (0.0, "", "", ())
    assert "lateral color" not in m.basis and "unreliable" not in m.basis
    session = DesignSession(str(tmp_path))
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    result = session.evaluate(handle, ["mtf_poly"], [0.7], [5000.0])
    assert result["rows"][0]["value"] == 0.0
    assert result["warnings"] == []


def test_above_the_limit_a_wide_blur_is_not_called_unreliable(monkeypatch):
    monkeypatch.setattr(metrics, "_blur", lambda *a: 1e5)
    m = _measure(DoubleGauss(), 0.7, 5000.0)
    assert (m.value, m.unreliable, m.unreliable_kinds) == (0.0, "", ())
    assert "unreliable" not in m.basis


@pytest.mark.parametrize(
    "long_first", [False, True], ids=["short_first", "long_first"]
)
def test_one_color_above_its_limit_leaves_the_checks_on(long_first):
    lens = DoubleGauss()
    if long_first:  # the color above its limit comes before those under theirs
        lens.wavelengths.wavelengths.reverse()
        colors = lens.wavelengths.get_wavelengths()
        assert colors == sorted(colors, reverse=True)
    limits = [
        500.0 / float(_psf(lens, 0.7, w, 128).pixel_pitch)
        for w in lens.wavelengths.get_wavelengths()
    ]
    nu = 0.5 * (min(limits) + max(limits))  # above red's, below blue's
    m = _measure(lens, 0.7, nu)
    assert m.value > 0.0
    assert m.unreliable_kinds == ("lateral color",)


# -- the step to 256 rays -----------------------------------------------------


def _record_psfs(monkeypatch, change=None) -> list:
    """Record (wavelength, rays) of every PSF, and let ``change`` edit it."""
    made = []

    def record(lens, **kwargs):
        psf = MMDFTPSF(lens, **kwargs)
        made.append((kwargs["wavelength"], kwargs["num_rays"]))
        if change is not None:
            change(psf, kwargs["wavelength"], kwargs["num_rays"])
        return psf

    monkeypatch.setattr(metrics, "MMDFTPSF", record)
    return made


def test_a_blur_over_the_window_is_computed_with_256_rays(monkeypatch):
    lens = _singlet(3.8, _PRIMARY)
    window = _psf(lens, 0.0, 0.5876, 128)
    window = float(window.pixel_pitch) * window.image_size
    made = _record_psfs(monkeypatch)
    result = metrics._poly_mtf(lens, _system(lens), 0.0, 10.0)
    assert 0.8 < result.blur / window < 0.9
    assert made == [(0.5876, 128), (0.5876, 256)]
    assert result.rays == 256 and result.ratio < 0.5
    for nu in _NU:
        got = metrics.polychromatic_mtf(lens, _system(lens), 0.0, nu)
        wanted = _one_period_sum(lens, 0.0, nu, 512)
        assert got == pytest.approx(wanted, abs=0.005), f"{nu} lp/mm"
    m = _measure(lens, 0.0, 10.0)
    assert m.unreliable == "" and ", 256 rays, " in m.basis


def test_a_blur_under_the_limit_stays_at_128_rays(monkeypatch):
    lens = _singlet(3.5, _PRIMARY)
    made = _record_psfs(monkeypatch)
    result = metrics._poly_mtf(lens, _system(lens), 0.0, 10.0)
    assert 0.7 < result.ratio < 0.8
    assert made == [(0.5876, 128)] and result.rays == 128
    assert ", 128 rays, " in _measure(lens, 0.0, 10.0).basis


def test_one_wide_color_repeats_all_colors_at_256(monkeypatch):
    lens = CookeTriplet()
    monkeypatch.setattr(metrics, "_blur", lambda lens, hy, w, c: 2000 * (w > 0.6))
    made = _record_psfs(monkeypatch)
    metrics._poly_mtf(lens, _system(lens), 0.0, 10.0)
    colors = lens.wavelengths.get_wavelengths()
    assert made == [(w, rays) for rays in (128, 256) for w in colors]


@pytest.mark.parametrize("part, noted", [(0.79, False), (0.81, True)])
def test_the_blur_limit_is_0_8_of_the_window_at_256_rays(monkeypatch, part, noted):
    lens = _singlet(0.0, _PRIMARY)
    psf = _psf(lens, 0.0, 0.5876, 256)
    window = float(psf.pixel_pitch) * psf.image_size
    monkeypatch.setattr(metrics, "_blur", lambda *a: part * window)
    made = _record_psfs(monkeypatch)
    m = _measure(lens, 0.0, 10.0)
    assert made == [(0.5876, 128), (0.5876, 256)]
    assert m.value is not None
    reason = (
        f"blur {part * window:.3g} um is {part:.2f} of the {window:.3g} um PSF "
        "window (limit 0.8)"
    )
    basis = (
        f"polychromatic MTF at 10 lp/mm, PSF window {window:.3g} um, 256 rays, "
        f"T = {m.value:.4f}, S = {m.value:.4f}, graded min(T, S)"
    )
    if noted:
        assert m.unreliable == reason
        assert m.unreliable_kinds == ("blur",)
        assert m.basis.endswith(f"{basis}; {reason}: this MTF is unreliable")
    else:
        assert (m.unreliable, m.unreliable_kinds) == ("", ())
        assert m.basis.endswith(basis)


def test_the_window_named_is_the_smallest_and_the_blur_the_largest_ratio(
    monkeypatch,
):
    lens = CookeTriplet()
    colors = lens.wavelengths.get_wavelengths()
    windows = {}
    for w in colors:
        psf = _psf(lens, 0.0, w, 256)
        windows[w] = float(psf.pixel_pitch) * psf.image_size
    # each color's blur over its own window
    parts = dict(zip(colors, (0.9, 1.5, 1.3), strict=True))
    blurs = {w: parts[w] * windows[w] for w in colors}
    monkeypatch.setattr(metrics, "_blur", lambda lens, hy, w, c: blurs[w])
    worst = colors[1]
    # three colors: the smallest window, the largest ratio, the largest blur
    assert min(windows, key=windows.get) == colors[0]
    assert max(parts, key=parts.get) == worst
    assert max(blurs, key=blurs.get) == colors[2]
    m = _measure(lens, 0.0, 10.0)
    assert f"PSF window {min(windows.values()):.3g} um" in m.basis
    assert m.unreliable == (
        f"blur {blurs[worst]:.3g} um is {parts[worst]:.2f} of the "
        f"{windows[worst]:.3g} um PSF window (limit 0.8)"
    )


# -- the blur -----------------------------------------------------------------


def _bundle(monkeypatch, lens: Optic, make) -> None:
    """Replace the blur's 12-ring trace with ``make(x, y, w)`` about the chief.

    ``make`` gets the wavelength's chief-ray point in mm and returns x, y, i.
    """
    real = lens.trace

    def trace(*args, **kwargs):
        blur = (kwargs.get("num_rays"), kwargs.get("distribution"))
        if blur != (12, "hexapolar"):
            return real(*args, **kwargs)
        w = kwargs["wavelength"]
        x0, y0 = metrics._chief(lens, kwargs["Hy"], w)
        x, y, i = (np.asarray(v, dtype=float) for v in make(x0, y0, w))
        return SimpleNamespace(x=x, y=y, i=i)

    monkeypatch.setattr(lens, "trace", trace)


def _blur_of(lens: Optic, hy: float = 0.7, weights=None) -> float:
    return metrics._poly_mtf(lens, _system(lens, weights), hy, 10.0).blur


def _one_side(dx: float, dy: float):
    """Five rays from the chief ray out to (dx, dy) mm, on one side only."""
    steps = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    return lambda x0, y0, w: (x0 + steps * dx, y0 + steps * dy, np.ones(5))


@pytest.mark.parametrize(
    "dx, dy", [(0.0, 0.02), (0.02, 0.0), (0.0, -0.02), (-0.02, 0.0)]
)
def test_the_blur_is_twice_the_reach_from_the_chief_ray(monkeypatch, dx, dy):
    lens = DoubleGauss()  # lateral color: each color has its own chief ray
    _bundle(monkeypatch, lens, _one_side(dx, dy))
    assert _blur_of(lens) == pytest.approx(40.0, abs=1e-6)


def test_the_blur_of_a_color_that_is_not_the_primary_counts(monkeypatch):
    lens = CookeTriplet()
    red = max(lens.wavelengths.get_wavelengths())
    narrow, wide = _one_side(0.0, 0.001), _one_side(0.0, 0.03)
    _bundle(monkeypatch, lens, lambda x, y, w: (wide if w == red else narrow)(x, y, w))
    assert _blur_of(lens) == pytest.approx(60.0, abs=1e-6)
    assert _blur_of(lens, weights=(1.0, 1.0, 0.0)) == pytest.approx(2.0, abs=1e-6)


def test_the_blur_in_x_is_measured_from_the_chief_ray(monkeypatch):
    lens = CookeTriplet()
    x = np.array([3.0, 3.0025, 3.005, 3.0075, 3.01])
    rays = SimpleNamespace(x=x, y=np.ones(5), i=np.ones(5))
    monkeypatch.setattr(lens, "trace", lambda *a, **k: rays)

    blur = metrics._blur(lens, 0.7, 0.55, (3.0, 1.0))

    assert blur == pytest.approx(20.0, abs=1e-6)


def test_clipped_rays_do_not_count_in_the_blur(monkeypatch):
    lens = CookeTriplet()

    def make(x0, y0, w):
        x = [x0, x0, x0, x0, math.nan, 50.0, x0]
        y = [y0, y0 + 0.4, y0, y0, math.nan, 50.0, math.nan]
        return x, y, [1, 1, 1, 1, 0, 0, 0]

    _bundle(monkeypatch, lens, make)
    assert _blur_of(lens) == pytest.approx(800.0, abs=1e-6)
    assert _measure(lens, 0.7, 10.0).unreliable_kinds == ("blur",)


def test_a_ray_that_fails_in_the_blur_trace_is_refused(monkeypatch):
    lens = CookeTriplet()

    def make(x0, y0, w):
        return [x0] * 5, [y0] * 4 + [math.nan], [1] * 5

    _bundle(monkeypatch, lens, make)
    m = _measure(lens, 0.7, 10.0)
    assert m.value is None and "fail" in m.why


def test_three_rays_at_the_image_are_refused(monkeypatch):
    lens = CookeTriplet()

    def make(x0, y0, w):
        return [x0] * 5, [y0] * 5, [1, 1, 1, 0, 0]

    _bundle(monkeypatch, lens, make)
    m = _measure(lens, 0.7, 10.0)
    first = lens.wavelengths.get_wavelengths()[0]
    assert (m.value, m.why) == (None, f"only 3 rays reach the image at {first:g} um")


def test_four_rays_at_the_image_are_enough(monkeypatch):
    lens = CookeTriplet()
    _bundle(monkeypatch, lens, lambda x, y, w: ([x] * 5, [y] * 5, [1, 1, 1, 1, 0]))
    assert _measure(lens, 0.7, 10.0).value is not None


# -- the lit pupil ------------------------------------------------------------


def _stopped(aperture) -> Optic:
    lens = _singlet(0.0, _PRIMARY)
    lens.surfaces.surfaces[3].aperture = aperture
    return lens


def _across(lens: Optic, rays: int) -> tuple[int, int]:
    lit = np.abs(be.to_numpy(_psf(lens, 0.0, 0.5876, rays).pupil)) > 0
    return int(lit.any(axis=0).sum()), int(lit.any(axis=1).sum())


@pytest.mark.parametrize(
    "aperture",
    [
        RadialAperture(0.11 * 4.0),
        RectangularAperture(-0.11 * 4.0, 0.11 * 4.0, -4.0, 4.0),
        RectangularAperture(-4.0, 4.0, -0.11 * 4.0, 0.11 * 4.0),
    ],
    ids=["round", "narrow in x", "narrow in y"],
)
def test_too_few_lit_samples_at_256_rays_are_refused(aperture):
    lens = _stopped(aperture)
    n = min(_across(lens, 256))
    assert 20 < n < 32
    m = _measure(lens, 0.0, 10.0)
    assert (m.value, m.why) == (
        None,
        f"the light fills only {n} of 256 pupil samples across at 0.5876 um",
    )


def test_a_small_lit_pupil_is_computed_with_256_rays(monkeypatch):
    lens = _stopped(RadialAperture(0.18 * 4.0))
    assert min(_across(lens, 128)) < 32 <= min(_across(lens, 256))
    made = _record_psfs(monkeypatch)
    m = _measure(lens, 0.0, 10.0)
    assert made == [(0.5876, 128), (0.5876, 256)]
    assert m.value is not None and ", 256 rays, " in m.basis


def test_one_color_with_few_lit_samples_repeats_all_colors(monkeypatch):
    lens = CookeTriplet()
    colors = lens.wavelengths.get_wavelengths()

    def narrow(psf, wavelength, rays):
        if wavelength == colors[2] and rays == 128:
            pupil = np.array(psf.pupil)
            pupil[:, 31:] = 0.0  # 31 columns or fewer stay lit
            psf.pupil = pupil

    made = _record_psfs(monkeypatch, narrow)
    assert _measure(lens, 0.0, 10.0).value is not None
    assert made[:6] == [(w, rays) for rays in (128, 256) for w in colors]


@pytest.mark.parametrize("lit, rays", [(31, 256), (32, 128)])
def test_thirty_two_lit_samples_are_enough(monkeypatch, lit, rays):
    lens = _singlet(0.0, _PRIMARY)

    def narrow(psf, wavelength, used):
        if used == 128:
            pupil = np.zeros_like(np.array(psf.pupil))
            assert np.iscomplexobj(pupil)
            pupil[40 : 40 + lit, 40 : 40 + lit] = 1j  # lit, with no real part
            psf.pupil = pupil

    _record_psfs(monkeypatch, narrow)
    assert metrics._poly_mtf(lens, _system(lens), 0.0, 10.0).rays == rays


def test_an_empty_psf_is_refused_before_its_pupil_is_counted(monkeypatch):
    def empty(psf, wavelength, rays):
        psf.psf = np.zeros_like(np.array(psf.psf))
        psf.pupil = np.zeros_like(np.array(psf.pupil))

    _record_psfs(monkeypatch, empty)
    m = _measure(_singlet(0.0, _PRIMARY), 0.0, 10.0)
    assert m.value is None and "empty or non-finite" in m.why


# -- what evaluate and grade say ----------------------------------------------


def _wide_blur(monkeypatch, at, blur_um: float = 2000.0) -> None:
    """Make the blur ``blur_um`` at the Hy ``at`` says, and nothing elsewhere."""
    monkeypatch.setattr(
        metrics, "_blur", lambda lens, hy, w, chief: blur_um if at(hy) else 0.0
    )


def _rows_file(tmp_path, rows, grid=(0.0, 0.7, 1.0)) -> str:
    spec = assess._system_from_lens(DoubleGauss())
    document = {
        "task_id": "synthetic",
        "system": {
            "aperture_type": spec.aperture_type,
            "aperture_value": spec.aperture_value,
            "aperture_rel_tol": 0.02,
            "field_type": "angle",
            "field_max_deg": spec.field_max_deg,
            "field_rel_tol": 0.005,
            "wavelengths_um": list(spec.wavelengths_um),
            "primary_wavelength_um": spec.primary_wavelength_um,
            "wavelength_weights": [1.0, 1.0, 1.0],
            "field_grid": list(grid),
            "require_real_glass": False,
        },
        "criteria": rows,
    }
    (tmp_path / "criteria.json").write_text(json.dumps(document), encoding="utf-8")
    return "criteria.json"


def _row(cid="mtf", fraction=0.7, nu=100.0) -> dict:
    row = {
        "id": cid,
        "metric": "mtf_poly",
        "class": "required",
        "sample": {"frequency_lpmm": nu},
        "comparator": "ge",
        "threshold": 0.0,
        "sources": [{"section": "acceptance", "quote": "synthetic"}],
    }
    if fraction is not None:
        row["field_fraction"] = fraction
    return row


def _grade(tmp_path, rows, grid=(0.0, 0.7, 1.0)) -> dict:
    session = DesignSession(str(tmp_path))
    path = _rows_file(tmp_path, rows, grid)
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    # values are compared bit for bit with a lens that aims paraxially
    session._get(handle).ray_tracer.set_aiming("paraxial")
    result = session.grade(handle, path)
    assert result["system"]["verdict"] == "pass", result["why"]
    json.dumps(result, allow_nan=False)
    return result


# at 0.7 field DoubleGauss is over the color limit at 100 lp/mm, not at 20
@pytest.mark.parametrize(
    "nu, blurred, kinds, fix",
    [
        (20.0, True, "blur", _BLUR_FIX),
        (100.0, False, "lateral color", _COLOR_FIX),
        (100.0, True, "lateral color, blur", f"{_COLOR_FIX}; {_BLUR_FIX}"),
    ],
    ids=["blur", "color", "both"],
)
def test_evaluate_and_grade_name_the_cause(
    tmp_path, monkeypatch, nu, blurred, kinds, fix
):
    _wide_blur(monkeypatch, lambda hy: blurred)
    m = _measure(DoubleGauss(), 0.7, nu)
    assert m.unreliable_kinds == tuple(kinds.split(", "))
    parts = m.unreliable.split("; ")
    starts = [part.split(" ")[0] for part in parts]
    assert starts == [kind.split(" ")[0] for kind in kinds.split(", ")]
    if blurred:
        blur_note = m.basis.index(f"; {parts[-1]}: this MTF is unreliable")
        assert m.basis.find("; lateral color") < blur_note

    session = DesignSession(str(tmp_path))
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    session._get(handle).ray_tracer.set_aiming("paraxial")
    evaluated = session.evaluate(handle, ["mtf_poly"], [0.7], [nu])
    assert evaluated["rows"][0]["value"] == m.value
    assert evaluated["rows"][0]["code"] is None
    assert evaluated["warnings"] == [
        f"unreliable_mtf: mtf_poly at field 0.7, {nu:g} lp/mm: {m.unreliable}; do "
        "not rely on the value. Tell the user."
    ]

    result = _grade(tmp_path, [_row(nu=nu)])
    row = result["rows"][0]
    assert (row["verdict"], row["value"]) == ("refused", m.value)
    assert row["why"] == f"not graded: {m.unreliable}"
    assert row["fix"] == fix
    assert result["why"] == (
        f"required row(s) refused: mtf; MTF not graded, unreliable ({kinds}): mtf"
    )


def test_the_closing_sentence_names_the_causes_of_all_rows(tmp_path, monkeypatch):
    _wide_blur(monkeypatch, lambda hy: hy == 0.0)
    rows = [_row("on_axis", 0.0, 20.0), _row("colored", 0.7, 100.0)]
    result = _grade(tmp_path, rows)
    assert [row["fix"] for row in result["rows"]] == [_BLUR_FIX, _COLOR_FIX]
    assert result["why"].endswith(
        "; MTF not graded, unreliable (lateral color, blur): on_axis, colored"
    )


def _zero_at(monkeypatch, worst: float) -> None:
    real = metrics._poly_mtf

    def poly(lens, system, hy, nu):
        result = real(lens, system, hy, nu)
        if math.isclose(hy, worst, abs_tol=1e-9):
            result = dataclasses.replace(result, t=0.0, s=0.0)
        return result

    monkeypatch.setattr(metrics, "_poly_mtf", poly)


_SENTENCES = (
    "; unreliable MTF at field 0.7: lateral color over 0.5 line period"
    "; unreliable MTF at field 0: blur over 0.8 of the PSF window"
)


@pytest.mark.parametrize(
    "ratio, named",
    # 0.88 of the window is 1.10 of the limit, the color 1.14 of its own; as
    # differences from the limits they are 0.08 and 0.07, the other way round
    [(3.0, ("blur", "0")), (0.88, ("lateral color", "0.7"))],
    ids=["the blur is further over", "the color is further over"],
)
def test_a_grid_row_with_two_causes_names_both_and_the_larger(
    tmp_path, monkeypatch, ratio, named
):
    lens = DoubleGauss()
    # every color's blur is the same, the shortest wavelength's window smallest
    short = _psf(lens, 0.0, min(lens.wavelengths.get_wavelengths()), 256)
    window = float(short.pixel_pitch) * short.image_size
    _wide_blur(monkeypatch, lambda hy: hy == 0.0, ratio * window)
    _zero_at(monkeypatch, 1.0)
    result = _grade(tmp_path, [_row(fraction=None)])
    row = result["rows"][0]
    assert row["basis"].startswith("worst over the field grid at fraction 1:")
    assert row["basis"].endswith(_SENTENCES)
    cause, fraction = named
    assert row["why"].startswith(f"not graded: {cause} ")
    assert row["why"].endswith(f" at fraction {fraction}")
    assert row["why"].count("at fraction") == 1
    assert row["fix"] == f"{_COLOR_FIX}; {_BLUR_FIX}"
    assert result["why"].endswith("unreliable (lateral color, blur): mtf")


def test_a_field_counts_by_the_worst_of_its_two_excesses(tmp_path, monkeypatch):
    lens = DoubleGauss()
    short = min(lens.wavelengths.get_wavelengths())
    windows = {}
    for hy in (0.0, 0.7):
        psf = _psf(lens, hy, short, 256)
        windows[hy] = float(psf.pixel_pitch) * psf.image_size
    # at 0.7 the color is a little over and the blur far over (3.75 of its limit);
    # the on-axis blur, 2 of its limit, lies between them
    blurs = {0.0: 1.6 * windows[0.0], 0.7: 3.0 * windows[0.7]}
    monkeypatch.setattr(
        metrics, "_blur", lambda lens, hy, w, chief: blurs.get(round(hy, 9), 0.0)
    )
    row = _grade(tmp_path, [_row(fraction=None)])["rows"][0]
    assert row["why"].startswith("not graded: lateral color ")
    assert "; blur " in row["why"]
    assert row["why"].endswith(" at fraction 0.7")


def test_a_grid_row_tied_in_blur_names_the_first_field(tmp_path, monkeypatch):
    real = metrics._poly_mtf
    # faked: each field has its own PSF window, and only equal ratios tie
    monkeypatch.setattr(
        metrics, "_poly_mtf", lambda *a: dataclasses.replace(real(*a), ratio=1.5)
    )
    result = _grade(tmp_path, [_row(fraction=None, nu=20.0)], (0.5, 0.7, 1.0))
    row = result["rows"][0]
    assert row["why"].startswith("not graded: blur ")
    assert row["why"].endswith(" at fraction 0.5")


# -- both backends ------------------------------------------------------------


def test_the_value_is_the_same_on_every_backend(set_test_backend):
    entry = be.get_backend()
    be.set_backend("numpy")
    lens = CookeTriplet()  # built on NumPy, as every backend test here does
    system = _system(lens)
    wanted = metrics.polychromatic_mtf(lens, system, 0.7, 20.0)
    be.set_backend(entry)
    got = metrics.polychromatic_mtf(lens, system, 0.7, 20.0)
    assert be.get_backend() == entry
    assert got == pytest.approx(wanted, abs=1e-12)
    assert got == pytest.approx((0.3673, 0.6259), abs=0.008)  # OpticStudio


def test_a_sample_lit_with_a_negative_phase_counts(monkeypatch):
    # mutation: np.abs on the pupil removed, so -1j compares as not above zero
    lens = _singlet(0.0, _PRIMARY)

    def turned(psf, wavelength, used):
        if used == 128:
            pupil = np.zeros_like(np.array(psf.pupil))
            assert np.iscomplexobj(pupil)
            pupil[40:80, 40:80] = -1j
            psf.pupil = pupil

    _record_psfs(monkeypatch, turned)
    assert metrics._poly_mtf(lens, _system(lens), 0.0, 10.0).rays == 128


def test_the_excess_of_two_causes_is_the_larger_one(monkeypatch):
    # mutations: the last excess, or their sum. The color's comes first and is
    # the larger.
    result = SimpleNamespace(
        t=0.5,
        s=0.4,
        window=100.0,
        rays=256,
        beyond=False,
        ratio=2.0 * metrics._MAX_BLUR_RATIO,
        blur=160.0,
        blur_window=100.0,
    )
    periods = 5.0 * metrics._MAX_COLOR_PERIODS
    monkeypatch.setattr(metrics, "_poly_mtf", lambda *a: result)
    monkeypatch.setattr(metrics, "_color_over_limit", lambda *a: (1.0, 3, periods))
    criterion = SimpleNamespace(sample={"frequency_lpmm": 10.0})
    doubt = metrics._mtf_poly(None, None, 0.0, criterion)[2]
    assert len(doubt.kinds) == 2
    assert doubt.excess == pytest.approx(5.0)
