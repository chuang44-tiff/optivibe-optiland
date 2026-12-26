"""RMS values count every part of the pupil by its area.

The reference of most tests is an even square grid of pupil points made here,
which shares no point with the quadrature. The Zemax numbers are its reads of
public samples (RSCE and RWCE, ring 6 and 12, no ray aiming).
"""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.distribution import (
    BaseDistribution,
    GaussianQuadrature,
    create_distribution,
)
from optiland.optic import Optic
from optiland.samples.objectives import CookeTriplet, DoubleGauss
from optiland.samples.telescopes import HubbleTelescope
from optiland.wavefront import Wavefront

pytestmark = pytest.mark.usefixtures("numpy_entry")

from optivibe_optiland.design import metrics as design_metrics  # noqa: E402
from optivibe_optiland.design.criteria import Criterion, SystemSpec  # noqa: E402
from optivibe_optiland.design.metrics import (  # noqa: E402
    _rms_without_piston_tilt,
    measure,
    rms_wfe_by_wavelength,
)
from optivibe_optiland.session import DesignSession  # noqa: E402

_HY = (0.0, 0.7, 1.0)


def _value(metric, lens, hy, weights=None, sample=None):
    """The measurement of one metric at ``hy`` of the lens's own field."""
    wavelengths = [float(w) for w in lens.wavelengths.get_wavelengths()]
    field = float(np.ravel(be.to_numpy(lens.fields.max_field))[0])
    system = SystemSpec(
        aperture_type="FNO",
        aperture_value=5.0,
        aperture_rel_tol=0.02,
        field_type="angle",
        field_max_deg=field,
        field_rel_tol=0.005,
        wavelengths_um=tuple(wavelengths),
        primary_wavelength_um=float(lens.primary_wavelength),
        wavelength_weights=tuple(weights or (1.0,) * len(wavelengths)),
    )
    crit = Criterion(
        "t", metric, hy, sample or {}, "le", 1.0, "required", (), ""
    )
    return measure(lens, crit, system)


def _grid(n=200):
    """An even square grid of pupil points inside the unit disk."""
    c = (np.arange(n) + 0.5) / n * 2 - 1
    x, y = map(np.ravel, np.meshgrid(c, c))
    inside = x * x + y * y <= 1
    return x[inside], y[inside]


def _grid_spot(lens, hy, weights=None, share=lambda py: 1.0 + 0.0 * py):
    """RMS spot radius in um on the even grid, rays weighted by their intensity."""
    px, py = _grid()
    wavelengths = [float(w) for w in lens.wavelengths.get_wavelengths()]
    xs, ys, ws = [], [], []
    for wl, weight in zip(
        wavelengths, weights or [1.0] * len(wavelengths), strict=True
    ):
        rays = lens.trace_generic(0 * px, 0 * px + hy, px, py, wl)
        x, y, i = (np.asarray(be.to_numpy(a)) for a in (rays.x, rays.y, rays.i))
        lit = i > 0
        xs.append(x[lit])
        ys.append(y[lit])
        ws.append(weight * i[lit] * share(py[lit]))
    x, y, w = map(np.concatenate, (xs, ys, ws))
    cx, cy = np.average(x, weights=w), np.average(y, weights=w)
    return 1000 * float(np.sqrt(np.average((x - cx) ** 2 + (y - cy) ** 2, weights=w)))


class _Grid(BaseDistribution):
    """The even grid as an Optiland pupil distribution."""

    def __init__(self):
        super().__init__()
        self.x, self.y = _grid()

    def generate_points(self, num_points):
        """The points are already made."""


def _grid_wfe(lens, hy):
    """RMS wavefront error of the primary on the even grid, piston and tilt out."""
    wl = float(lens.primary_wavelength)
    data = Wavefront(lens, [(0.0, hy)], [wl], 200, _Grid()).get_data((0.0, hy), wl)
    return _rms_without_piston_tilt(
        *(
            np.asarray(be.to_numpy(a))
            for a in (data.pupil_x, data.pupil_y, data.opd, data.intensity)
        )
    )


# --- Zemax -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lens_type", "zemax", "rel"),
    [
        (DoubleGauss, (9.4015, 21.6416, 35.2737), 0.003),
        (CookeTriplet, (5.1156, 14.9904, 11.8206), 0.007),
    ],
)
def test_the_spot_agrees_with_zemax_rsce(lens_type, zemax, rel):
    lens = lens_type()
    got = [_value("rms_spot_um", lens, hy).value for hy in _HY]
    assert got == pytest.approx(list(zemax), rel=rel)


# per color at Hy 0, 0.7, 1, in the lens's order of wavelengths
_RWCE = {
    DoubleGauss: (
        (0.447788, 0.236370, 0.053844),
        (0.985581, 0.730522, 0.495025),
        (1.520990, 1.217123, 0.943771),
    ),
    CookeTriplet: (
        (0.213201, 0.183872, 0.269163),
        (0.668382, 0.633157, 0.593245),
        (0.603691, 0.412357, 0.245563),
    ),
}


@pytest.mark.parametrize(
    ("lens_type", "rels"),
    [(DoubleGauss, (0.001, 0.001, 0.001)), (CookeTriplet, (0.03, 0.01, 0.01))],
)
def test_the_wavefront_agrees_with_zemax_rwce(lens_type, rels):
    lens = lens_type()
    for hy, zemax, rel in zip(_HY, _RWCE[lens_type], rels, strict=True):
        got = rms_wfe_by_wavelength(lens, hy)
        assert list(got.values()) == pytest.approx(list(zemax), rel=rel), hy


# --- an even grid ----------------------------------------------------------------


@pytest.mark.parametrize("hy", _HY)
def test_a_clipping_telescope_agrees_with_an_even_grid(hy):
    lens = HubbleTelescope()
    spot = _value("rms_spot_um", lens, hy)
    wfe = _value("rms_wfe_waves", lens, hy)
    assert spot.value == pytest.approx(_grid_spot(lens, hy), rel=0.005), spot.why
    assert wfe.value == pytest.approx(_grid_wfe(lens, hy), rel=0.005), wfe.why


def _patch_trace(monkeypatch, change):
    """Let ``change(rays, wavelength, num_rays, distribution)`` edit every trace."""
    original = Optic.trace

    def trace(
        self, Hx, Hy, wavelength, num_rays=100, distribution="hexapolar", **kwargs
    ):
        rays = original(self, Hx, Hy, wavelength, num_rays, distribution, **kwargs)
        change(rays, wavelength, num_rays, distribution)
        return rays

    monkeypatch.setattr(Optic, "trace", trace)


def _pupil_y(num_rays, distribution):
    if isinstance(distribution, str):
        distribution = create_distribution(distribution)
        distribution.generate_points(num_rays)
    return np.asarray(be.to_numpy(distribution.y))


def test_the_ray_intensity_is_part_of_the_spot_weight(monkeypatch):
    lens = DoubleGauss()

    def share(py):
        return (1 + py) / 2

    want = _grid_spot(lens, 0.7, share=share)
    assert want == pytest.approx(20.712, abs=0.01)

    def change(rays, wavelength, num_rays, distribution):
        rays.i = rays.i * share(_pupil_y(num_rays, distribution))

    _patch_trace(monkeypatch, change)
    got = _value("rms_spot_um", lens, 0.7)
    assert got.value == pytest.approx(want, rel=0.005), got.why


# --- color weights ---------------------------------------------------------------


@pytest.mark.parametrize("first_color_fails", [False, True])
def test_the_color_weights_count_and_a_color_of_weight_0_is_not_traced(
    monkeypatch, first_color_fails
):
    lens = DoubleGauss()
    want = _grid_spot(lens, 0.7, weights=[0.0, 1.0, 4.0])
    assert want == pytest.approx(18.169, abs=0.01)
    assert _grid_spot(lens, 0.7, weights=[0.0, 1.0, 1.0]) == pytest.approx(
        19.823, abs=0.01
    )
    first = float(lens.wavelengths.get_wavelengths()[0])

    def change(rays, wavelength, num_rays, distribution):
        if wavelength == first:
            rays.x = np.full_like(rays.x, np.nan)

    if first_color_fails:
        _patch_trace(monkeypatch, change)
    got = _value("rms_spot_um", lens, 0.7, weights=[0.0, 1.0, 4.0])
    assert got.value == pytest.approx(want, rel=0.003), got.why


# --- failed rays -----------------------------------------------------------------

_SPOT_FAILS = (
    "rays at wavelength 0.5876 um fail (non-finite) at Hy = 0; the spot would be "
    "measured on a subset"
)
_WFE_FAILS = (
    "rays at wavelength 0.5876 um fail (non-finite) at Hy = 0; the wavefront would "
    "be measured on a subset"
)


def _singlet(tmp_path, epd):
    """A lens whose rays fail only in the outermost 0.5 % of the pupil radius."""
    session = DesignSession(tmp_path)
    built = session.build_lens(
        session.new_lens()["handle"],
        [
            {
                "radius": 1e9,
                "thickness": 8,
                "material": "N-BK7",
                "is_stop": True,
            },
            {"radius": -10.0, "thickness": 20, "material": "air"},
        ],
        {
            "aperture_type": "EPD",
            "aperture_value": epd,
            "field_type": "angle",
            "fields": [0, 1],
            "wavelengths": [0.5876],
            "primary_index": 0,
        },
    )
    return session, built["handle"]


@pytest.mark.parametrize(("epd", "fails"), [(12.0, False), (13.2, True)])
def test_a_failed_ray_on_the_pupil_edge_refuses_both(tmp_path, epd, fails):
    session, handle = _singlet(tmp_path, epd)
    rows = session.evaluate(handle, ["rms_spot_um", "rms_wfe_waves"], fields=[0.0])
    by_metric = {row["metric"]: row for row in rows["rows"]}
    for metric, text in (
        ("rms_spot_um", _SPOT_FAILS),
        ("rms_wfe_waves", _WFE_FAILS),
    ):
        row = by_metric[metric]
        if fails:
            assert (row["value"], row["why"]) == (None, text)
        else:
            assert row["value"] is not None, row["why"]


@pytest.mark.parametrize(
    ("metric", "text"),
    [("rms_spot_um", _SPOT_FAILS), ("rms_wfe_waves", _WFE_FAILS)],
)
def test_a_failed_quadrature_ray_alone_refuses(monkeypatch, metric, text):
    lens = CookeTriplet()
    lens.wavelengths.remove(2)
    lens.wavelengths.remove(0)

    def change(rays, wavelength, num_rays, distribution):
        if isinstance(distribution, GaussianQuadrature):
            x = np.array(rays.x)
            x[3] = np.nan
            rays.x = x

    _patch_trace(monkeypatch, change)
    got = _value(metric, lens, 0.0)
    assert (got.value, got.why) == (None, text.replace("0.5876", "0.55"))


def _patch_wavefront(monkeypatch, edit):
    """Let ``edit(wavefront)`` change each Wavefront the metrics have just made."""

    def make(*args, **kwargs):
        wavefront = Wavefront(*args, **kwargs)
        edit(wavefront)
        return wavefront

    monkeypatch.setattr(design_metrics, "Wavefront", make)


def _primary_cooke():
    lens = CookeTriplet()
    lens.wavelengths.remove(2)
    lens.wavelengths.remove(0)
    return lens


_PRIMARY_FAILS = _WFE_FAILS.replace("0.5876", "0.55")


def test_a_quadrature_ray_with_a_failed_path_length_refuses(monkeypatch):
    def change(rays, wavelength, num_rays, distribution):
        opd = np.array(rays.opd)
        opd[3] = np.nan  # x and y stay finite
        rays.opd = opd

    def edit(wavefront):
        # only what is traced after Wavefront is made: its own data stays sound
        _patch_trace(monkeypatch, change)

    _patch_wavefront(monkeypatch, edit)
    got = _value("rms_wfe_waves", _primary_cooke(), 0.0)
    assert (got.value, got.why) == (None, _PRIMARY_FAILS)


def test_a_lit_ray_that_wavefront_darkened_refuses(monkeypatch):
    def edit(wavefront):
        data = wavefront.get_data((0.0, 0.0), 0.55)
        intensity = np.array(data.intensity)
        intensity[3] = 0.0
        data.intensity = intensity

    _patch_wavefront(monkeypatch, edit)
    got = _value("rms_wfe_waves", _primary_cooke(), 0.0)
    assert (got.value, got.why) == (None, _PRIMARY_FAILS)


def test_a_value_error_of_wavefront_is_a_refused_measurement(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("no reference sphere")

    monkeypatch.setattr(design_metrics, "Wavefront", fail)
    got = _value("rms_wfe_waves", _primary_cooke(), 0.0)
    assert (got.value, got.why) == (None, "wavelength 0.55 um: no reference sphere")


# --- basis texts -----------------------------------------------------------------


def test_the_basis_names_the_quadrature():
    lens = CookeTriplet()
    prefix = "Hy = 0.7 (fraction 0.7 of 20 deg); "
    spot = _value("rms_spot_um", lens, 0.7)
    assert spot.basis == prefix + (
        "polychromatic RMS spot radius about the centroid, 12-ring Gaussian "
        "quadrature"
    )
    wfe = _value("rms_wfe_waves", lens, 0.7)
    assert wfe.basis == prefix + (
        "RMS wavefront error at 0.55 um, piston and tilt removed, 12-ring Gaussian "
        "quadrature"
    )
    worst = _value("rms_wfe_waves", lens, 0.7, sample={"wavelength": "worst"})
    values = rms_wfe_by_wavelength(lens, 0.7)
    top = max(values, key=values.__getitem__)
    detail = ", ".join(f"{wl:g}: {v:.4f}" for wl, v in values.items())
    assert worst.basis == prefix + (
        f"RMS wavefront error, worst wavelength {top:g} um ({detail}), 12-ring "
        "Gaussian quadrature"
    )
