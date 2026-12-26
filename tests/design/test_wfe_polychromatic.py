"""``rms_wfe_polychromatic``: the RMS wavefront error of all colors together.

The expected values come from a second calculation in this file, written from the
definition (its own traces and normal equations, no helper of the module), and from
numbers read in OpticStudio (RWCE, wave 0, ring 6, equal weights unless said) on
Optiland's own samples.
"""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest

import optiland.backend as be
from optiland import operand_registry
from optiland.distribution import GaussianQuadrature
from optiland.materials import IdealMaterial, Material
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.samples.objectives import CookeTriplet, DoubleGauss, ReverseTelephoto
from optiland.wavefront import Wavefront
from optivibe_optiland.design import MetricRefused, metrics, rms_wfe_polychromatic

pytestmark = pytest.mark.usefixtures("numpy_entry")


def _array(value):
    return np.asarray(be.to_numpy(value), dtype=float).ravel()


def _second(lens, hx, hy, weights, rings=6, pupil="exit"):
    """The value again, from the definition, by normal equations."""
    wavelengths = [float(w) for w in lens.wavelengths.get_wavelengths()]
    counted = [(w, s) for w, s in zip(wavelengths, weights, strict=True) if s > 0]

    def landing(w):
        ray = lens.trace_generic(hx, hy, 0.0, 0.0, w)
        return np.array([_array(ray.x)[0], _array(ray.y)[0], _array(ray.z)[0]])

    origin = landing(float(lens.primary_wavelength))
    blocks = []
    for k, (w, share) in enumerate(counted):
        quad = GaussianQuadrature()
        quad.generate_points(rings)
        data = Wavefront(lens, [(hx, hy)], [w], rings, quad).data[((hx, hy), w)]
        rays = lens.trace(hx, hy, w, None, quad)
        dx, dy, dz = landing(w) - origin
        along = dx * _array(rays.L) + dy * _array(rays.M) + dz * _array(rays.N)
        index = _array(lens.surfaces.n(w))[-1]
        opd = _array(data.opd) + along * index * 1000.0 / w
        if pupil == "exit":
            px, py = _array(data.pupil_x), _array(data.pupil_y)
        else:
            px, py = _array(quad.x), _array(quad.y)
        weight = _array(data.intensity) * _array(quad.weights)
        keep = (weight > 0) & np.isfinite(opd) & np.isfinite(px) & np.isfinite(py)
        matrix = np.zeros((keep.sum(), len(counted) + 2))
        matrix[:, k] = 1.0
        matrix[:, -2], matrix[:, -1] = px[keep], py[keep]
        blocks.append((matrix, opd[keep], share * weight[keep] / weight[keep].sum()))
    a = np.vstack([b[0] for b in blocks])
    y = np.concatenate([b[1] for b in blocks])
    w = np.concatenate([b[2] for b in blocks])
    coef = np.linalg.solve(a.T @ (w[:, None] * a), a.T @ (w * y))
    return math.sqrt(np.sum(w * (y - a @ coef) ** 2) / np.sum(w))


def _own(lens, hx, hy, wavelength, rings=6):
    """Optiland's operand: one wavelength, piston and tilt removed."""
    return float(
        _array(
            operand_registry.get("rms_wavefront")(
                optic=lens,
                Hx=hx,
                Hy=hy,
                num_rays=rings,
                wavelength=wavelength,
                distribution="gaussian_quad",
                remove_tilt=True,
            )
        )[0]
    )


def _wavelengths(lens):
    return [float(w) for w in lens.wavelengths.get_wavelengths()]


def _set_wavelengths(lens, values, primary):
    lens.wavelengths.wavelengths.clear()
    for i, value in enumerate(values):
        lens.wavelengths.add(value, is_primary=i == primary)


def _image_radius(lens, radius):
    lens.updater.set_radius(radius, len(lens.surfaces) - 1)


# --- the definition -------------------------------------------------------------


@pytest.mark.parametrize("rings", [4, 6])
@pytest.mark.parametrize(("hx", "hy"), [(0.0, 0.0), (0.0, 0.7), (0.5, 0.5)])
def test_one_wavelength_is_optilands_tilt_free_rms(hx, hy, rings):
    lens = DoubleGauss()
    value = rms_wfe_polychromatic(lens, hx, hy, weights=[0, 1, 0], rings=rings)
    assert type(value) is float
    assert value == pytest.approx(_own(lens, hx, hy, 0.5876, rings), abs=1e-8)


@pytest.mark.parametrize("index", [0, 2])
def test_one_weighted_color_is_still_shifted_to_the_primary(index):
    lens = ReverseTelephoto()
    weights = [0.0, 0.0, 0.0]
    weights[index] = 1.0
    value = rms_wfe_polychromatic(lens, 0.0, 1.0, weights=weights)
    assert value == pytest.approx(_second(lens, 0.0, 1.0, weights), abs=1e-9)
    own = _own(lens, 0.0, 1.0, _wavelengths(lens)[index])
    assert value == pytest.approx(own, abs=1e-3)


def _lateral_color_singlet():
    """A singlet behind a remote stop: far more lateral color than blur."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=np.inf)
    lens.surfaces.add(index=1, radius=np.inf, thickness=20, is_stop=True)
    lens.surfaces.add(index=2, radius=60.0, thickness=4, material="N-SF6")
    lens.surfaces.add(index=3, radius=-60.0, thickness=40)
    lens.surfaces.add(index=4)
    lens.set_aperture("EPD", 1.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.fields.add(y=15)
    for i, value in enumerate((0.4861, 0.5876, 0.6563)):
        lens.wavelengths.add(value, is_primary=i == 1)
    lens.updater.image_solve()
    return lens


def test_lateral_color_counts():
    lens = _lateral_color_singlet()
    value = rms_wfe_polychromatic(lens, 0.0, 1.0)
    assert value == pytest.approx(_second(lens, 0.0, 1.0, [1, 1, 1]), abs=1e-9)
    assert value > 3 * max(_own(lens, 0.0, 1.0, w) for w in _wavelengths(lens))
    # the tilt is linear in the exit pupil, not the entrance pupil
    entrance = _second(lens, 0.0, 1.0, [1, 1, 1], pupil="entrance")
    assert abs(entrance - value) > 1e-3


def test_all_colors_at_full_field():
    lens = ReverseTelephoto()
    value = rms_wfe_polychromatic(lens, 0.0, 1.0)
    assert value == pytest.approx(_second(lens, 0.0, 1.0, [1, 1, 1]), abs=1e-9)


def test_the_rings_are_passed_on():
    lens = DoubleGauss()
    lens.surfaces[1].aperture = RadialAperture(r_max=14.0)
    value = rms_wfe_polychromatic(lens, 0.0, 1.0, rings=2)
    assert value == pytest.approx(_second(lens, 0.0, 1.0, [1, 1, 1], rings=2), abs=1e-9)
    assert abs(value - rms_wfe_polychromatic(lens, 0.0, 1.0)) > 1e-2


# --- OpticStudio ----------------------------------------------------------------

# Hy: all colors, then each wavelength of the sample alone.
_DOUBLE_GAUSS = {
    0.0: (0.293986, 0.447788, 0.236370, 0.053844),
    0.7: (0.786872, 0.985581, 0.730522, 0.495025),
    1.0: (1.251035, 1.520990, 1.217123, 0.943771),
}


@pytest.mark.parametrize("hy", sorted(_DOUBLE_GAUSS))
def test_zemax_double_gauss(hy):
    lens = DoubleGauss()
    together, *singles = _DOUBLE_GAUSS[hy]
    assert rms_wfe_polychromatic(lens, 0.0, hy) == pytest.approx(together, abs=2e-4)
    for i, expected in enumerate(singles):
        weights = [1.0 if j == i else 0.0 for j in range(3)]
        value = rms_wfe_polychromatic(lens, 0.0, hy, weights=weights)
        assert value == pytest.approx(expected, abs=2e-4)


@pytest.mark.parametrize(
    ("hy", "expected"), [(0.0, 0.280693), (0.7, 0.773743), (1.0, 1.242667)]
)
def test_zemax_double_gauss_with_unequal_weights(hy, expected):
    value = rms_wfe_polychromatic(DoubleGauss(), 0.0, hy, weights=[1, 2, 1])
    assert value == pytest.approx(expected, abs=2e-4)


@pytest.mark.parametrize(
    ("hy", "expected"), [(0.0, 0.293986), (0.7, 3.012377), (1.0, 6.285934)]
)
def test_zemax_double_gauss_with_a_curved_image(hy, expected):
    lens = DoubleGauss()
    _image_radius(lens, -100.0)
    assert rms_wfe_polychromatic(lens, 0.0, hy) == pytest.approx(expected, abs=1e-3)


# Only all colors: CookeTriplet's glass differs from OpticStudio's by up to 1.5e-5
# in index, which moves a single color's value by up to 0.006.
@pytest.mark.parametrize(
    ("hy", "expected"), [(0.0, 0.224880), (0.7, 0.632352), (1.0, 0.445303)]
)
def test_zemax_cooke_triplet(hy, expected):
    assert rms_wfe_polychromatic(CookeTriplet(), 0.0, hy) == pytest.approx(
        expected, abs=4e-3
    )


# --- fields, primary, weights, image space ---------------------------------------


def test_the_field_can_be_in_x():
    lens = DoubleGauss()
    in_x = rms_wfe_polychromatic(lens, 0.7, 0.0)
    assert in_x == pytest.approx(rms_wfe_polychromatic(lens, 0.0, 0.7), abs=1e-9)


def test_a_diagonal_field():
    lens = ReverseTelephoto()
    value = rms_wfe_polychromatic(lens, 0.6, 0.6)
    assert value == pytest.approx(_second(lens, 0.6, 0.6, [1, 1, 1]), abs=1e-9)


def test_the_reference_is_the_primary():
    lens = ReverseTelephoto()
    before = rms_wfe_polychromatic(lens, 0.0, 1.0)
    for i, wavelength in enumerate(lens.wavelengths):
        wavelength.is_primary = i == 0
    value = rms_wfe_polychromatic(lens, 0.0, 1.0)
    assert value == pytest.approx(_second(lens, 0.0, 1.0, [1, 1, 1]), abs=1e-9)
    assert abs(value - before) > 1e-5


def test_weights_count_in_proportion():
    lens = DoubleGauss()
    equal = rms_wfe_polychromatic(lens, 0.0, 0.7, weights=[1, 1, 1])
    assert rms_wfe_polychromatic(lens, 0.0, 0.7, weights=[2, 2, 2]) == pytest.approx(
        equal, abs=1e-12
    )
    middle = rms_wfe_polychromatic(lens, 0.0, 0.7, weights=[1, 2, 1])
    assert abs(middle - equal) > 1e-3
    assert middle == pytest.approx(_second(lens, 0.0, 0.7, [1, 2, 1]), abs=1e-9)


def test_none_takes_the_lens_weights():
    lens = DoubleGauss()
    lens.wavelengths[1].weight = 2.0
    assert rms_wfe_polychromatic(lens, 0.0, 0.7) == pytest.approx(
        _second(lens, 0.0, 0.7, [1, 2, 1]), abs=1e-9
    )


def test_two_equal_wavelengths_are_two_wavelengths():
    twice, once = DoubleGauss(), DoubleGauss()
    _set_wavelengths(twice, [0.4861, 0.6563, 0.6563], primary=0)
    _set_wavelengths(once, [0.4861, 0.6563], primary=0)
    value = rms_wfe_polychromatic(twice, 0.0, 0.7, weights=[1, 1, 1])
    expected = rms_wfe_polychromatic(once, 0.0, 0.7, weights=[1, 2])
    assert value == pytest.approx(expected, abs=1e-9)


def _image_space(lens, material):
    for index in (len(lens.surfaces) - 2, len(lens.surfaces) - 1):
        lens.updater.set_material(material, index)


def test_the_image_space_index_scales_the_shift():
    lens = DoubleGauss()
    _image_space(lens, IdealMaterial(n=1.5))
    assert _array(lens.surfaces.n(0.4861))[-1] == 1.5
    value = rms_wfe_polychromatic(lens, 0.0, 0.7)
    assert value == pytest.approx(_second(lens, 0.0, 0.7, [1, 1, 1]), abs=1e-9)


def test_a_dispersive_image_space_is_refused():
    lens = DoubleGauss()
    _image_space(lens, Material("N-BK7"))
    with pytest.raises(MetricRefused, match="image-space index"):
        rms_wfe_polychromatic(lens, 0.0, 0.7)
    # a color of weight 0 does not count
    assert rms_wfe_polychromatic(lens, 0.0, 0.7, weights=[0, 1, 0]) > 0.0


def test_a_curved_image():
    lens = DoubleGauss()
    _image_radius(lens, -100.0)
    value = rms_wfe_polychromatic(lens, 0.0, 0.7)
    assert value == pytest.approx(_second(lens, 0.0, 0.7, [1, 1, 1]), abs=1e-9)


def test_a_lens_with_vignetting_factors():
    lens = CookeTriplet()
    plain = rms_wfe_polychromatic(lens, 0.0, 1.0)
    for field in lens.fields:
        if field.y > 0:
            field.vx, field.vy = 0.15, 0.3
    value = rms_wfe_polychromatic(lens, 0.0, 1.0)
    assert value == pytest.approx(_second(lens, 0.0, 1.0, [1, 1, 1]), abs=1e-9)
    assert abs(value - plain) > 1e-2


# --- refusals --------------------------------------------------------------------


@pytest.mark.parametrize(
    "weights",
    [[1, 1], [1, 1, 1, 1], [1, -1, 1], [1, math.nan, 1], [1, math.inf, 1], [0, 0, 0]],
)
def test_bad_weights_are_refused(weights):
    with pytest.raises(MetricRefused, match="weights"):
        rms_wfe_polychromatic(DoubleGauss(), 0.0, 0.0, weights=weights)


@pytest.mark.parametrize("rings", [0, -1, 1.5, 6.0, True, "6", None])
def test_bad_rings_are_refused(rings):
    with pytest.raises(MetricRefused, match="rings"):
        rms_wfe_polychromatic(DoubleGauss(), 0.0, 0.0, rings=rings)


def test_a_numpy_integer_is_a_ring_count():
    lens = DoubleGauss()
    assert rms_wfe_polychromatic(lens, 0.0, 0.0, rings=np.int64(6)) > 0.0


def _patch_trace(monkeypatch, lens, edit, wavelength=None, which="own"):
    """Edit the rays of a trace: ours, Wavefront's (it retains the launch) or both."""
    original = lens.trace

    def trace(*args, **kwargs):
        rays = original(*args, **kwargs)
        theirs = kwargs.get("retain_launch", False)
        wanted = which == "both" or theirs == (which == "wavefront")
        if wanted and wavelength in (None, args[2]):
            edit(rays)
        return rays

    monkeypatch.setattr(lens, "trace", trace)


def _patch_chief(monkeypatch, lens, target, name, value):
    original = lens.trace_generic

    def trace_generic(Hx, Hy, Px, Py, wavelength, **kwargs):
        rays = original(Hx, Hy, Px, Py, wavelength, **kwargs)
        if wavelength == target and not kwargs.get("retain_launch", False):
            setattr(rays, name, np.array([value]))
        return rays

    monkeypatch.setattr(lens, "trace_generic", trace_generic)


def _set_ray(name, value, rays_index=3):
    def edit(rays):
        column = np.array(getattr(rays, name), dtype=float)
        column[rays_index] = value
        setattr(rays, name, column)

    return edit


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("x", math.nan),
        ("y", math.inf),
        ("z", math.nan),
        ("i", math.nan),
        ("i", 0.0),
        ("i", -1.0),
    ],
)
@pytest.mark.parametrize(
    ("weights", "wavelength"),
    [([1, 1, 1], 0.5876), ([1, 0, 1], 0.5876), ([1, 1, 1], 0.6563)],
    ids=["primary", "primary of weight 0", "another color"],
)
def test_a_lost_chief_ray_is_refused(monkeypatch, weights, wavelength, name, value):
    lens = DoubleGauss()
    _patch_chief(monkeypatch, lens, wavelength, name, value)
    with pytest.raises(MetricRefused, match="chief ray is lost"):
        rms_wfe_polychromatic(lens, 0.0, 0.7, weights=weights)


@pytest.mark.parametrize("name", ["x", "y", "z", "L", "M", "N", "opd"])
def test_a_failed_ray_is_refused(monkeypatch, name):
    lens = DoubleGauss()
    _patch_trace(monkeypatch, lens, _set_ray(name, math.nan), wavelength=0.6563)
    with pytest.raises(MetricRefused, match="0.6563 um fail"):
        rms_wfe_polychromatic(lens, 0.0, 0.7)


def test_a_ray_that_wavefront_dropped_is_refused(monkeypatch):
    lens = DoubleGauss()
    edit = _set_ray("x", math.nan)
    _patch_trace(monkeypatch, lens, edit, wavelength=0.6563, which="wavefront")
    with pytest.raises(MetricRefused, match="0.6563 um fail"):
        rms_wfe_polychromatic(lens, 0.0, 0.7)


def _total_reflection():
    lens = Optic()
    lens.surfaces.add(index=0, thickness=np.inf)
    lens.surfaces.add(
        index=1, radius=np.inf, thickness=8, material="N-BK7", is_stop=True
    )
    lens.surfaces.add(index=2, radius=-7.0, thickness=20)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 12.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.fields.add(y=10)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


@pytest.mark.parametrize(("hx", "hy"), [(0.0, 0.0), (1.0, 0.0)])
def test_total_reflection_is_refused(hx, hy):
    with pytest.raises(MetricRefused, match="0.55 um fail"):
        rms_wfe_polychromatic(_total_reflection(), hx, hy)


def test_a_color_of_weight_0_is_not_traced(monkeypatch):
    lens = DoubleGauss()
    expected = rms_wfe_polychromatic(lens, 0.0, 0.7, weights=[1, 1, 0])
    _patch_trace(
        monkeypatch, lens, _set_ray("x", math.nan), wavelength=0.6563, which="both"
    )
    _patch_chief(monkeypatch, lens, 0.6563, "x", math.nan)
    value = rms_wfe_polychromatic(lens, 0.0, 0.7, weights=[1, 1, 0])
    assert value == expected


def _keep_only(count):
    """Clip all rays but ``count``, with directions that are not finite."""

    def edit(rays):
        lost = np.arange(len(_array(rays.x))) >= count
        rays.i = np.where(lost, 0.0, _array(rays.i))
        for name in ("L", "M", "N"):
            setattr(rays, name, np.where(lost, np.nan, _array(getattr(rays, name))))

    return edit


@pytest.mark.parametrize("count", [1, 3])
def test_fewer_than_four_rays_are_refused(monkeypatch, count):
    lens = DoubleGauss()
    _patch_trace(monkeypatch, lens, _keep_only(count), which="both")
    with pytest.raises(MetricRefused, match="fewer than four"):
        rms_wfe_polychromatic(lens, 0.0, 0.0)


def test_four_rays_will_do(monkeypatch):
    lens = DoubleGauss()
    _patch_trace(monkeypatch, lens, _keep_only(4), which="both")
    assert math.isfinite(rms_wfe_polychromatic(lens, 0.0, 0.0))


def test_no_ray_through_is_refused_with_wavefronts_words(monkeypatch):
    lens = DoubleGauss()
    _patch_trace(monkeypatch, lens, _keep_only(0), which="both")
    with pytest.raises(MetricRefused, match="No valid ray samples"):
        rms_wfe_polychromatic(lens, 0.0, 0.0)


def test_a_value_that_is_not_finite_is_refused(monkeypatch):
    lens = DoubleGauss()
    _patch_chief(monkeypatch, lens, 0.6563, "x", 1e300)
    with np.errstate(all="ignore"), pytest.raises(MetricRefused, match="not finite"):
        rms_wfe_polychromatic(lens, 0.0, 0.7)


def test_a_clipped_lens_matches():
    lens = Optic()
    lens.surfaces.add(index=0, thickness=np.inf)
    lens.surfaces.add(
        index=1, radius=50.0, thickness=5, material="N-BK7", is_stop=True
    )
    lens.surfaces.add(index=2, radius=np.inf, thickness=93, aperture=8.0)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 14.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.fields.add(y=10)
    for i, value in enumerate((0.4861, 0.5876, 0.6563)):
        lens.wavelengths.add(value, is_primary=i == 1)
    quad = GaussianQuadrature()
    quad.generate_points(6)
    assert (_array(lens.trace(0.0, 1.0, 0.5876, None, quad).i) == 0).any()
    value = rms_wfe_polychromatic(lens, 0.0, 1.0)
    assert value == pytest.approx(_second(lens, 0.0, 1.0, [1, 1, 1]), abs=1e-9)


def test_clipped_rays_without_directions_do_no_harm(monkeypatch):
    lens = DoubleGauss()
    _patch_trace(monkeypatch, lens, _keep_only(100), which="both")
    assert math.isfinite(rms_wfe_polychromatic(lens, 0.0, 0.7))


# --- weights count in proportion, however large or small -----------------------


@pytest.mark.parametrize("weight", [1e308, 1e-320])
def test_extreme_weights_count_in_proportion(weight):
    lens = DoubleGauss()
    equal = rms_wfe_polychromatic(lens, 0.0, 0.7, weights=[1, 1, 1])
    value = rms_wfe_polychromatic(lens, 0.0, 0.7, weights=[weight] * 3)
    assert value == pytest.approx(equal, rel=1e-12)


def test_a_weight_whose_share_rounds_to_0_is_still_traced(monkeypatch):
    lens = DoubleGauss()
    weights = [1e-20, 1e308, 0.0]
    alone = rms_wfe_polychromatic(lens, 0.0, 0.7, weights=[0, 1, 0])
    value = rms_wfe_polychromatic(lens, 0.0, 0.7, weights=weights)
    assert value == pytest.approx(alone, rel=1e-12)
    _patch_chief(monkeypatch, lens, 0.4861, "x", math.nan)
    with pytest.raises(MetricRefused, match="chief ray is lost.*0.4861"):
        rms_wfe_polychromatic(lens, 0.0, 0.7, weights=weights)


# --- nothing that is not finite reaches the fit ---------------------------------


def _nan_index(monkeypatch, lens, target):
    original = lens.surfaces.n

    def n(wavelength):
        values = original(wavelength)
        # only the module's own reading: the traces ask for the indices too
        asked_by = sys._getframe(1).f_code.co_filename
        if asked_by == metrics.__file__ and wavelength == target:
            values = np.array(_array(values))
            values[-1] = math.nan
        return values

    monkeypatch.setattr(lens.surfaces, "n", n)


@pytest.mark.parametrize(
    ("target", "weights"),
    [(0.5876, [1, 0, 1]), (0.6563, [1, 1, 1])],
    ids=["the primary, of weight 0", "a color that counts"],
)
def test_an_image_space_index_that_is_nan_is_refused(monkeypatch, target, weights):
    lens = DoubleGauss()
    _nan_index(monkeypatch, lens, target)
    with pytest.raises(MetricRefused, match="image-space index"):
        rms_wfe_polychromatic(lens, 0.0, 0.7, weights=weights)


def test_an_infinite_intensity_is_refused(monkeypatch):
    # Optiland zeroes one that its own trace gives, so it is faked in the data
    original = Wavefront.get_data

    def get_data(self, field, wavelength):
        data = original(self, field, wavelength)
        _set_ray("intensity", math.inf)(data)
        return data

    monkeypatch.setattr(Wavefront, "get_data", get_data)
    with np.errstate(all="ignore"), pytest.raises(MetricRefused, match="or an OPD"):
        rms_wfe_polychromatic(DoubleGauss(), 0.0, 0.7)


def test_a_shifted_opd_that_is_not_finite_is_refused(monkeypatch):
    lens = DoubleGauss()
    _patch_chief(monkeypatch, lens, 0.6563, "x", 1e308)
    with np.errstate(all="ignore"), pytest.raises(MetricRefused, match="or an OPD"):
        rms_wfe_polychromatic(lens, 0.0, 0.7)


def test_a_fit_that_fails_is_refused(monkeypatch):
    def lstsq(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(np.linalg, "lstsq", lstsq)
    with pytest.raises(MetricRefused, match="SVD did not converge"):
        rms_wfe_polychromatic(DoubleGauss(), 0.0, 0.7)


# --- partial intensity, the image-space index, one ring -------------------------


def test_partial_intensity_weighs_the_rays_and_not_the_colors(monkeypatch):
    lens = DoubleGauss()
    plain = rms_wfe_polychromatic(lens, 0.0, 0.7)
    original = lens.trace
    power = {0.4861: 1, 0.5876: 2, 0.6563: 6}

    def trace(*args, **kwargs):
        rays = original(*args, **kwargs)
        # Wavefront reads its intensities from the image surface, not the rays
        image = lens.surfaces[-1]
        i = _array(image.intensity)
        image.intensity = i * np.linspace(0.05, 1.0, len(i)) ** power[args[2]]
        return rays

    monkeypatch.setattr(lens, "trace", trace)
    value = rms_wfe_polychromatic(lens, 0.0, 0.7)
    assert value == pytest.approx(_second(lens, 0.0, 0.7, [1, 1, 1]), abs=1e-9)
    assert abs(value - plain) > 1e-3


def test_the_index_is_checked_against_the_primary_not_the_first_color():
    lens = DoubleGauss()
    _image_space(lens, Material("N-BK7"))
    with pytest.raises(MetricRefused, match="image-space index"):
        rms_wfe_polychromatic(lens, 0.0, 0.7, weights=[1, 0, 0])


def test_one_ring_is_not_refused():
    value = rms_wfe_polychromatic(DoubleGauss(), 0.0, 0.7, rings=1)
    assert math.isfinite(value) and value > 0.0
