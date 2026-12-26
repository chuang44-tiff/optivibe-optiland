"""Metric definitions: invariances, limits and agreement with Optiland analyses."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.analysis import Distortion
from optiland.psf import MMDFTPSF
from optiland.samples.objectives import CookeTriplet

pytestmark = pytest.mark.usefixtures("numpy_entry")

from optivibe_optiland.design.criteria import Criterion, SystemSpec  # noqa: E402
from optivibe_optiland.design.metrics import (  # noqa: E402
    _rms_without_piston_tilt,
    measure,
)


def _system(wavelengths=(0.48, 0.55, 0.65), weights=None, **kw):
    base = {
        "aperture_type": "FNO",
        "aperture_value": 5.0,
        "aperture_rel_tol": 0.02,
        "field_type": "angle",
        "field_max_deg": 20.0,
        "field_rel_tol": 0.005,
        "wavelengths_um": tuple(wavelengths),
        "primary_wavelength_um": 0.55,
        "wavelength_weights": tuple(weights or (1.0,) * len(wavelengths)),
    }
    base.update(kw)
    return SystemSpec(**base)


def _crit(metric, fraction, sample=None, comparator="le", threshold=1.0):
    return Criterion(
        "t", metric, fraction, sample or {}, comparator, threshold, "required", (), ""
    )


def _single_wavelength_cooke():
    lens = CookeTriplet()
    lens.wavelengths.remove(2)
    lens.wavelengths.remove(0)
    assert lens.wavelengths.get_wavelengths() == [0.55]
    return lens


def test_single_wavelength_mtf_equals_own_psf_mtf():
    lens = _single_wavelength_cooke()
    hy, nu = 0.7, 30.0
    m = measure(lens, _crit("mtf_poly", hy, {"frequency_lpmm": nu}), _system((0.55,)))
    assert m.value is not None, m.why
    psf = MMDFTPSF(
        lens,
        field=(0.0, hy),
        wavelength=0.55,
        num_rays=128,
        image_size=320,
    )
    img = np.asarray(be.to_numpy(psf.psf), dtype=float)
    c = (np.arange(320) - 160) * float(psf.pixel_pitch) * 1e-3
    wave = np.exp(-2j * np.pi * nu * c)
    t = abs((img.sum(axis=1) * wave).sum()) / img.sum()
    s = abs((img.sum(axis=0) * wave).sum()) / img.sum()
    assert m.value == pytest.approx(min(t, s), abs=1e-12)
    assert f"T = {t:.4f}" in m.basis and f"S = {s:.4f}" in m.basis


def test_piston_and_tilt_do_not_change_rms_wfe():
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-1, 1, 400), rng.uniform(-1, 1, 400)
    keep = x**2 + y**2 <= 1
    x, y = x[keep], y[keep]
    opd = 0.05 * (x**2 + y**2) ** 2 + 0.02 * x * y  # not a plane: has real residual
    w = rng.uniform(0.5, 1.0, x.size)
    base = _rms_without_piston_tilt(x, y, opd, w)
    shifted = _rms_without_piston_tilt(x, y, opd + 0.7 + 0.3 * x - 0.2 * y, w)
    assert base > 1e-3
    assert shifted == pytest.approx(base, abs=1e-12)


def test_rms_wfe_ignores_clipped_rays_and_needs_four_rays():
    x = np.array([0.0, 0.5, -0.5, 0.2, 0.9])
    y = np.array([0.0, 0.1, 0.4, -0.7, 0.1])
    opd = np.array([0.0, 0.1, 0.0, 0.05, 99.0])
    w = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    assert _rms_without_piston_tilt(x, y, opd, w) < 0.1
    with pytest.raises(ValueError):
        _rms_without_piston_tilt(x[:3], y[:3], opd[:3], w[:3])


def test_lateral_color_is_zero_for_single_wavelength():
    lens = _single_wavelength_cooke()
    m = measure(lens, _crit("lateral_color_um", 1.0), _system((0.55,)))
    assert m.value == 0.0


def test_lateral_color_positive_for_three_wavelengths():
    m = measure(CookeTriplet(), _crit("lateral_color_um", 1.0), _system())
    assert m.value is not None and m.value > 0.0


def test_distortion_zero_at_axis_and_small_near_axis():
    lens = CookeTriplet()
    assert measure(lens, _crit("distortion_pct", 0.0), _system()).value == 0.0
    near = measure(lens, _crit("distortion_pct", 0.01), _system()).value
    assert near is not None and near < 1e-3


def test_distortion_matches_optiland_f_tan_at_full_field():
    lens = CookeTriplet()
    ours = measure(lens, _crit("distortion_pct", 1.0), _system()).value
    d = Distortion(lens, wavelengths="primary", num_points=5, distortion_type="f-tan")
    theirs = abs(float(np.ravel(be.to_numpy(d.data[0]))[-1]))
    assert ours == pytest.approx(theirs, abs=1e-6)
    assert ours > 0.01  # a meaningful comparison, not 0 == 0


def test_relative_illumination_is_one_on_axis():
    assert (
        measure(CookeTriplet(), _crit("relative_illumination", 0.0), _system()).value
        == 1.0
    )


def test_relative_illumination_falls_off_axis():
    m = measure(CookeTriplet(), _crit("relative_illumination", 1.0), _system())
    assert m.value is not None and 0.3 < m.value < 1.0


def test_scalar_metrics():
    lens = CookeTriplet()
    system = _system()
    assert measure(lens, _crit("efl_mm", None), system).value == pytest.approx(
        50.0, abs=0.01
    )
    assert measure(lens, _crit("bfd_mm", None), system).value == pytest.approx(
        float(be.to_numpy(lens.surfaces.surfaces[-2].thickness))
    )


def test_unknown_metric_is_refused_with_a_reason():
    m = measure(CookeTriplet(), _crit("strehl", 0.0), _system())
    assert m.value is None and "strehl" in m.why


def test_optiland_exception_refuses_instead_of_raising(monkeypatch):
    import optivibe_optiland.design.metrics as metrics

    def boom(*args, **kwargs):
        raise ValueError("padding too small for this F/#")

    monkeypatch.setattr(metrics, "MMDFTPSF", boom)
    m = measure(
        CookeTriplet(), _crit("mtf_poly", 0.0, {"frequency_lpmm": 30.0}), _system()
    )
    assert m.value is None and m.why.startswith("ValueError: padding")


@pytest.mark.parametrize("metric", ["rms_spot_um", "rms_wfe_waves"])
def test_failed_rays_refuse_spot_and_wfe_instead_of_dropping_them(metric):
    lens = CookeTriplet()
    lens.updater.set_radius(
        3.0, 2
    )  # full-field rays miss downstream: NaN with intensity
    m = measure(lens, _crit(metric, 1.0), _system())
    assert m.value is None and "fail" in m.why


def test_mtf_poly_refuses_when_marginal_rays_fail_but_the_chief_ray_survives():
    lens = CookeTriplet()
    lens.updater.set_radius(3.0, 2)
    ray = lens.trace_generic(Hx=0.0, Hy=1.0, Px=0.0, Py=0.0, wavelength=0.55)
    assert np.isfinite(float(np.ravel(be.to_numpy(ray.y))[0]))  # the chief ray survives
    m = measure(lens, _crit("mtf_poly", 1.0, {"frequency_lpmm": 30.0}), _system())
    assert m.value is None and "fail" in m.why


def _weights_system(weights):
    return _system(weights=weights)


@pytest.mark.parametrize(
    ("metric", "sample", "fraction"),
    [("mtf_poly", {"frequency_lpmm": 40.0}, 0.7), ("rms_spot_um", {}, 1.0)],
)
def test_wavelength_weights_move_the_result(metric, sample, fraction):
    lens = CookeTriplet()
    crit = _crit(metric, fraction, sample)
    uniform = measure(lens, crit, _system()).value
    blue = measure(lens, crit, _weights_system((1.0, 0.0, 0.0))).value
    green = measure(lens, crit, _weights_system((0.0, 1.0, 0.0))).value
    assert None not in (uniform, blue, green)
    assert abs(blue - green) > 1e-4 and abs(uniform - green) > 1e-4
    # all weight on the primary equals the single-wavelength lens
    single = measure(_single_wavelength_cooke(), crit, _system((0.55,))).value
    assert green == pytest.approx(single, abs=1e-9)


def test_duplicate_lens_wavelength_is_refused_by_weights():
    lens = CookeTriplet()
    lens.wavelengths.add(0.55)
    m = measure(lens, _crit("rms_spot_um", 0.0), _system())
    assert m.value is None and ("wavelengths" in m.why or "duplicated" in m.why)


def test_duplicate_wavelength_with_matching_count_is_refused():
    lens = CookeTriplet()
    lens.wavelengths.remove(2)
    lens.wavelengths.add(0.55)  # [0.48, 0.55, 0.55]: three wavelengths, one duplicated
    assert len(lens.wavelengths.get_wavelengths()) == 3
    m = measure(lens, _crit("rms_spot_um", 0.0), _system())
    assert m.value is None and "duplicated" in m.why


def test_frequency_above_the_limit_is_zero():
    m = measure(
        CookeTriplet(), _crit("mtf_poly", 0.0, {"frequency_lpmm": 5000.0}), _system()
    )
    assert (m.value, m.why) == (0.0, "")


def test_large_chief_ray_offset_gives_a_value(monkeypatch):
    import optivibe_optiland.design.metrics as metrics

    # the colors 0.5 mm apart at the image, far more than the PSF window holds
    monkeypatch.setattr(metrics, "_image_y", lambda lens, hy, w: (w - 0.55) * 5.0)
    m = measure(
        CookeTriplet(), _crit("mtf_poly", 1.0, {"frequency_lpmm": 30.0}), _system()
    )
    assert m.value is not None and np.isfinite(m.value) and m.why == ""


def test_none_fraction_skips_the_axis_for_lateral_color_and_ri():
    lens = CookeTriplet()
    lat = measure(lens, _crit("lateral_color_um", None, comparator="ge"), _system())
    assert lat.value > 0.0 and "fraction 0 " not in lat.basis  # the axis would give 0
    ri = measure(lens, _crit("relative_illumination", None, comparator="le"), _system())
    assert ri.value < 1.0 and "fraction 0 " not in ri.basis  # the axis would give 1
