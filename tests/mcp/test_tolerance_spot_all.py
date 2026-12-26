"""The RMS spot of all colors, in the function and in the tolerance tools.

The expected values come from a second calculation in this file (its own traces,
quadrature and centroid, no helper of the module). The mutations these catch are
named at each test.
"""

from __future__ import annotations

import copy
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest

import optiland.backend as be

pytest.importorskip("mcp")

from optiland import operand_registry  # noqa: E402
from optiland.distribution import (  # noqa: E402
    GaussianQuadrature,
    SobolDistribution,
)
from optiland.optic import Optic  # noqa: E402
from optiland.physical_apertures import RadialAperture  # noqa: E402
from optiland.samples.objectives import CookeTriplet, DoubleGauss  # noqa: E402

from optivibe_optiland.design import MetricRefused, metrics, tolerance  # noqa: E402
from optivibe_optiland.design.criteria import Criterion, SystemSpec  # noqa: E402
from optivibe_optiland.design.metrics import rms_spot_polychromatic  # noqa: E402
from optivibe_optiland.design.zoom import position_lens  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_folded_lens import ONE_RADIUS, _fold90  # noqa: E402
from test_zoom import GAPS, NAMES, _positions, _put  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

_SKILL = Path(__file__).parents[2] / "skills" / "optiland-design" / "SKILL.md"
ALL = {"type": "rms_spot_size", "Hx": 0, "Hy": 1, "wavelength": "all"}
ONE = {"type": "rms_spot_size", "Hx": 0, "Hy": 1}
TOLS = [{"type": "radius", "surface": 1, "limit": 0.2}]


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _load(session, sample="ReverseTelephoto"):
    handle = session.load_lens(sample=sample)["handle"]
    return handle, session._get(handle)


def _array(value):
    return np.asarray(be.to_numpy(value), dtype=float).ravel()


def _singlet():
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


def _weigh(lens, weights):
    for wavelength, weight in zip(lens.wavelengths, weights, strict=True):
        wavelength.weight = weight


def _second(lens, hx, hy, weights, about=None):
    """The value again: own traces and centroid; ``about`` moves the reference."""
    colors = []
    for wavelength, weight in zip(
        lens.wavelengths.get_wavelengths(), weights, strict=True
    ):
        if weight == 0:
            continue
        quad = GaussianQuadrature()
        quad.generate_points(12)
        rays = lens.trace(hx, hy, float(wavelength), None, quad)
        i = _array(rays.i)
        w = weight * i * _array(quad.weights)
        keep = i > 0
        colors.append(
            (float(wavelength), _array(rays.x)[keep], _array(rays.y)[keep], w[keep])
        )
    x = np.concatenate([c[1] for c in colors])
    y = np.concatenate([c[2] for c in colors])
    w = np.concatenate([c[3] for c in colors])
    if about is None:
        cx, cy = np.sum(w * x) / w.sum(), np.sum(w * y) / w.sum()
    else:
        _, ax, ay, aw = next(c for c in colors if c[0] == about)
        cx, cy = np.sum(aw * ax) / aw.sum(), np.sum(aw * ay) / aw.sum()
    return 1000.0 * math.sqrt(np.sum(w * ((x - cx) ** 2 + (y - cy) ** 2)) / w.sum())


def _fail_color(lens, monkeypatch, wavelength, hx=None):
    """Make the traced rays of one color (at one Hx) not finite, with light."""
    original = lens.trace

    def trace(*args, **kwargs):
        rays = original(*args, **kwargs)
        x_field = args[0] if args else kwargs["Hx"]
        color = args[2] if len(args) > 2 else kwargs["wavelength"]
        if (wavelength is None or color == wavelength) and hx in (None, x_field):
            x = _array(rays.x).copy()
            x[-1] = np.nan
            rays.x = be.array(x)
        return rays

    monkeypatch.setattr(lens, "trace", trace)


# --- the value -------------------------------------------------------------------


@pytest.mark.parametrize(("hx", "hy"), [(0.0, 0.0), (0.0, 1.0), (0.4, 0.6)])
def test_the_value_is_the_definition_with_the_lens_weights(hx, hy):
    """Mutations: weights left out; about the primary's centroid; not in um."""
    lens = _singlet()
    _weigh(lens, (1.0, 0.3, 0.0))
    value = rms_spot_polychromatic(lens, hx, hy)
    assert type(value) is float
    assert value == pytest.approx(_second(lens, hx, hy, (1, 0.3, 0)), rel=1e-9)
    if hy:
        equal = _second(lens, hx, hy, (1, 1, 0))
        primary = _second(lens, hx, hy, (1, 0.3, 0), about=0.5876)
        for other in (equal, primary):
            assert math.isfinite(other)
            assert abs(other - value) > 1e-3 * value


def test_optilands_all_is_about_one_color_and_ours_is_not():
    lens = _singlet()
    theirs = operand_registry.get("rms_spot_size")(
        optic=lens,
        surface_number=-1,
        Hx=0,
        Hy=1,
        num_rays=12,
        wavelength="all",
        distribution="hexapolar",
    )
    ours = rms_spot_polychromatic(lens, 0.0, 1.0)
    assert ours == pytest.approx(_second(lens, 0.0, 1.0, (1, 1, 1)), rel=1e-9)
    assert abs(float(_array(theirs)[0]) * 1000.0 - ours) > 1e-3 * ours


def test_a_color_of_weight_0_is_not_traced(monkeypatch):
    """Mutation: weight 0 traced."""
    lens = _singlet()
    _weigh(lens, (1.0, 0.3, 0.0))
    want = rms_spot_polychromatic(lens, 0.0, 1.0)
    _fail_color(lens, monkeypatch, 0.6563)
    assert rms_spot_polychromatic(lens, 0.0, 1.0) == want
    with pytest.raises(MetricRefused, match="fail"):
        rms_spot_polychromatic(lens, 0.0, 1.0, weights=[1, 0.3, 1])


@pytest.mark.parametrize("index", [0, 1, 2])
def test_every_position_of_a_zoom_reads_its_own_lens(session, index):
    handle = _put(session)
    _weigh(session._get(handle), (1.0, 0.3, 0.0))
    session.set_zoom(handle, _positions(GAPS, NAMES))
    operands = [ALL]
    result = _sens(session, handle, operands, compensator="none")
    view = position_lens(session._get(handle), session._zooms[handle], index)
    assert list(view.wavelengths.weights) == [1.0, 0.3, 0.0]
    want = _second(view, 0, 1, (1, 0.3, 0))
    assert result["nominal"][index] == pytest.approx(want / 1000.0, rel=1e-9)
    assert len(set(result["nominal"])) == 3


# --- the weights of grade --------------------------------------------------------


def _system(weights):
    return SystemSpec(
        aperture_type="FNO",
        aperture_value=5.0,
        aperture_rel_tol=0.02,
        field_type="angle",
        field_max_deg=15.0,
        field_rel_tol=0.005,
        wavelengths_um=(0.4861, 0.5876, 0.6563),
        primary_wavelength_um=0.5876,
        wavelength_weights=weights,
    )


def test_weights_given_beat_the_lens_weights():
    """Mutation: the lens's weights taken although others are given."""
    lens = _singlet()
    _weigh(lens, (1.0, 1.0, 1.0))
    value = rms_spot_polychromatic(lens, 0.0, 1.0, weights=[1, 3, 0.2])
    assert value == pytest.approx(_second(lens, 0.0, 1.0, (1, 3, 0.2)), rel=1e-9)
    assert abs(value - rms_spot_polychromatic(lens, 0.0, 1.0)) > 1e-3 * value


def test_grade_hands_on_the_weights_of_the_criteria():
    """Mutation: the system's weights not handed on."""
    lens = _singlet()
    criterion = Criterion("t", "rms_spot_um", 1.0, {}, "le", 1.0, "required", (), "")
    m = metrics.measure(lens, criterion, _system((1.0, 3.0, 0.2)))
    assert m.value == pytest.approx(_second(lens, 0.0, 1.0, (1, 3, 0.2)), rel=1e-9), (
        m.why
    )
    assert abs(m.value - rms_spot_polychromatic(lens, 0.0, 1.0)) > 1e-3 * m.value


def test_grade_still_probes_the_pupil_edge(monkeypatch):
    """Mutation: the probe left out of the metric."""
    lens = _singlet()
    original = lens.trace

    def trace(*args, **kwargs):
        rays = original(*args, **kwargs)
        if kwargs.get("distribution") == "hexapolar":
            x = _array(rays.x).copy()
            x[-1] = np.nan
            rays.x = be.array(x)
        return rays

    monkeypatch.setattr(lens, "trace", trace)
    criterion = Criterion("t", "rms_spot_um", 1.0, {}, "le", 1.0, "required", (), "")
    m = metrics.measure(lens, criterion, _system((1.0, 1.0, 1.0)))
    assert m.value is None and "spot would be measured on a subset" in m.why
    assert math.isfinite(rms_spot_polychromatic(lens, 0.0, 1.0))


def test_grade_does_not_probe_a_color_of_weight_0(monkeypatch):
    """Mutation: the pupil edge of a color without weight probed."""
    lens = _singlet()
    _fail_color(lens, monkeypatch, 0.6563)
    criterion = Criterion("t", "rms_spot_um", 1.0, {}, "le", 1.0, "required", (), "")
    m = metrics.measure(lens, criterion, _system((1.0, 1.0, 0.0)))
    assert m.value == pytest.approx(_second(lens, 0.0, 1.0, (1, 1, 0)), rel=1e-9), m.why
    assert metrics.measure(lens, criterion, _system((1.0, 1.0, 1.0))).value is None


def test_the_function_is_public():
    assert "rms_spot_polychromatic" in metrics.__all__


# --- fields in x, failed and clipped rays ----------------------------------------


def test_hx_equals_hy_on_a_round_lens():
    lens = CookeTriplet()
    x = rms_spot_polychromatic(lens, 0.7, 0.0)
    assert x == pytest.approx(rms_spot_polychromatic(lens, 0.0, 0.7), rel=1e-9)
    assert x != pytest.approx(rms_spot_polychromatic(lens, 0.0, 0.0), rel=1e-3)


def test_rays_that_fail_off_axis_in_x_are_refused_naming_hx(monkeypatch):
    """Mutation: hx dropped in the trace (or in the refusal)."""
    lens = CookeTriplet()
    _fail_color(lens, monkeypatch, None, hx=0.7)
    assert math.isfinite(rms_spot_polychromatic(lens, 0.0, 0.0))
    with pytest.raises(MetricRefused) as info:
        rms_spot_polychromatic(lens, 0.7, 0.0)
    assert "at Hx = 0.7, Hy = 0; the spot would" in str(info.value)
    operand = operand_registry.get("rms_spot_all")
    assert math.isnan(operand(optic=lens, Hx=0.7, Hy=0.0))
    assert operand(optic=lens, Hx=0.0, Hy=0.0) == pytest.approx(
        rms_spot_polychromatic(lens, 0.0, 0.0) / 1000.0, rel=1e-12
    )


def test_a_clipped_ray_gives_a_value():
    lens = DoubleGauss()
    open_value = rms_spot_polychromatic(lens, 0.0, 1.0)
    lens.surfaces[1].aperture = RadialAperture(r_max=14.0)
    value = rms_spot_polychromatic(lens, 0.0, 1.0)
    assert value == pytest.approx(_second(lens, 0, 1, (1, 1, 1)), rel=1e-9)
    assert abs(value - open_value) > 1e-3 * value


def test_the_intensity_of_a_ray_counts(monkeypatch):
    """Mutation: the intensity left out of the weight."""
    lens = CookeTriplet()
    full = rms_spot_polychromatic(lens, 0.0, 1.0)
    original = lens.trace

    def trace(*args, **kwargs):
        rays = original(*args, **kwargs)
        light = _array(rays.i).copy()
        light[: light.size // 2] *= 0.1
        rays.i = be.array(light)
        return rays

    monkeypatch.setattr(lens, "trace", trace)
    value = rms_spot_polychromatic(lens, 0.0, 1.0)
    assert value == pytest.approx(_second(lens, 0, 1, (1, 1, 1)), rel=1e-9)
    assert abs(value - full) > 1e-3 * full


# --- the function's own refusals -------------------------------------------------


@pytest.mark.parametrize(
    "weights",
    [[1, 1], [1, -1, 1], [0, 0, 0], [1, math.nan, 1]],
    ids=["short", "negative", "all 0", "nan"],
)
def test_bad_weights_are_refused(weights):
    with pytest.raises(MetricRefused, match="weights"):
        rms_spot_polychromatic(CookeTriplet(), 0.0, 1.0, weights=weights)


def test_no_light_is_refused():
    lens = CookeTriplet()
    lens.surfaces[1].aperture = RadialAperture(r_max=1e-9)
    with pytest.raises(MetricRefused, match="no ray reaches the image"):
        rms_spot_polychromatic(lens, 0.0, 1.0)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_value_that_is_not_finite_is_refused(monkeypatch):
    """Mutation: the finiteness check left out."""
    lens = CookeTriplet()
    original = lens.trace

    def trace(*args, **kwargs):
        rays = original(*args, **kwargs)
        x = _array(rays.x).copy()
        x[-1] = 1e300
        rays.x = be.array(x)
        return rays

    monkeypatch.setattr(lens, "trace", trace)
    with pytest.raises(MetricRefused, match="not finite"):
        rms_spot_polychromatic(lens, 0.0, 1.0)


def test_hx_0_is_not_named(monkeypatch):
    lens = CookeTriplet()
    _fail_color(lens, monkeypatch, None)
    with pytest.raises(MetricRefused) as info:
        rms_spot_polychromatic(lens, 0.0, 1.0)
    assert "at Hy = 1;" in str(info.value) and "Hx" not in str(info.value)


def test_the_skill_says_what_all_colors_do_for_a_spot():
    text = " ".join(_SKILL.read_text(encoding="utf-8").split())
    assert (
        'An `rms_wavefront` or `rms_spot_size` operand takes `"wavelength": "all"` '
        "for a polychromatic limit." in text
    )
    assert '`"wavelength": "all"` on either operand included.' in text
    assert (
        "the tolerance tools trace a spot of one color on a fixed even pattern of "
        '1024 rays; with `"wavelength": "all"` their `rms_spot_size` is `rms_spot_um` '
        "(there in mm) with the lens's own color weights." in text
    )


# --- the three tools -------------------------------------------------------------


def _sens(session, handle, operands, **kwargs):
    kwargs.setdefault("tolerances", TOLS)
    result = session.tolerance_sensitivity(handle, operands, **kwargs)
    json.dumps(result, allow_nan=False)
    return result


def _mc(session, handle, operands, **kwargs):
    kwargs.setdefault("tolerances", TOLS)
    kwargs.setdefault("trials", 4)
    result = session.tolerance_monte_carlo(handle, operands, **kwargs)
    json.dumps(result, allow_nan=False)
    return result


def _inverse(session, handle, operands, **kwargs):
    kwargs.setdefault("tolerances", TOLS)
    kwargs.setdefault("max_change", [0.002] * len(operands))
    result = session.tolerance_inverse(handle, operands, **kwargs)
    json.dumps(result, allow_nan=False)
    return result


@pytest.mark.parametrize("call", [_sens, _mc, _inverse])
def test_each_tool_labels_and_values_both_spots(session, call):
    handle, lens = _load(session)
    result = call(session, handle, [ALL, ONE], compensator="none")
    assert result["operands"] == ["0: rms spot all", "1: rms spot size"]
    want = rms_spot_polychromatic(lens, 0.0, 1.0) / 1000.0
    if call is _mc:
        stats = result["stats"]
        assert [s["operand"] for s in stats] == result["operands"]
        return
    nominal = result["nominal"]
    assert nominal[0] == pytest.approx(want, rel=1e-12)
    assert abs(nominal[1] - want) > 1e-3 * want


def test_both_field_coordinates_reach_the_operand(session):
    """Mutations: Hx dropped on the way; Hx and Hy swapped."""
    handle, lens = _load(session)
    seen = []
    original = tolerance.rms_spot_polychromatic

    def spy(optic, hx, hy):
        seen.append((hx, hy))
        return original(optic, hx, hy)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tolerance, "rms_spot_polychromatic", spy)
        result = _sens(
            session, handle, [{**ALL, "Hx": 0.6, "Hy": 0.3}], compensator="none"
        )
    assert set(seen) == {(0.6, 0.3)}
    want = rms_spot_polychromatic(lens, 0.6, 0.3) / 1000.0
    assert result["nominal"] == [pytest.approx(want, rel=1e-12)]
    assert abs(want - rms_spot_polychromatic(lens, 0.0, 0.3) / 1000.0) > 1e-3 * want


@pytest.mark.parametrize("call", [_sens, _mc, _inverse])
def test_a_zoom_labels_with_the_position(session, call):
    handle = _put(session)
    session.set_zoom(handle, _positions(GAPS, NAMES))
    result = call(session, handle, [{**ALL, "position": 1}])
    assert result["operands"] == ["0: rms spot all at mid"]


def test_a_threshold_is_on_the_value_in_mm(session):
    handle, lens = _load(session)
    nominal = rms_spot_polychromatic(lens, 0.0, 1.0) / 1000.0
    for factor, fraction in ((10.0, 1.0), (0.1, 0.0)):
        result = _mc(session, handle, [ALL], thresholds=[nominal * factor], seed=3)
        assert result["yield"]["fraction"] == fraction
        assert result["nan_trials"] == 0


def test_a_trial_that_fails_counts_as_not_finite(session, monkeypatch):
    handle, _ = _load(session)
    calls = []
    original = tolerance.rms_spot_polychromatic

    def refusing(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise MetricRefused("no")
        return original(*args, **kwargs)

    monkeypatch.setattr(tolerance, "rms_spot_polychromatic", refusing)
    result = _mc(
        session,
        handle,
        [ALL],
        include_trials=True,
        thresholds=[1e9],
        seed=3,
        compensator="none",
    )
    assert result["nan_trials"] == 1
    assert result["yield"]["count"] == 3
    values = [t["0: rms spot all"] for t in result["trials"]]
    assert values.count(None) == 1


def _refusing_where(monkeypatch, bad):
    original = tolerance.rms_spot_polychromatic

    def refusing(lens, *args, **kwargs):
        if bad(lens):
            raise MetricRefused("no")
        return original(lens, *args, **kwargs)

    monkeypatch.setattr(tolerance, "rms_spot_polychromatic", refusing)


def test_inverse_refuses_a_nominal_that_is_not_finite(session, monkeypatch):
    handle, _ = _load(session)
    _refusing_where(monkeypatch, lambda lens: True)
    with pytest.raises(ValueError, match=r"^\[optic_refused\].*not finite"):
        _inverse(session, handle, [ALL], compensator="none")


def test_inverse_gives_a_failed_row_its_reason(session, monkeypatch):
    handle, lens = _load(session)
    nominal = float(_array(lens.surfaces[1].geometry.radius)[0])
    _refusing_where(
        monkeypatch,
        lambda lens: float(_array(lens.surfaces[1].geometry.radius)[0]) != nominal,
    )
    result = _inverse(session, handle, [ALL], compensator="none")
    (row,) = result["rows"]
    assert "not finite" in row["reason"]
    assert row["inverse_plus"] is None


# --- the ray_aiming warning ------------------------------------------------------


def test_the_warning_compares_and_names_all_colors(session, monkeypatch):
    """Mutations: not named; not in um; only one color compared."""
    handle, lens = _load(session, "CookeTriplet")
    values = []
    original = tolerance.nominal_values

    def nominal_values(lens, operands, compensator):
        values.append([row.get("wavelength") for row in operands])
        return original(lens, operands, compensator)

    monkeypatch.setattr(tolerance, "nominal_values", nominal_values)
    result = _sens(session, handle, [ALL], compensator="none")
    assert values == [["all"], ["all"]]
    (warning,) = result["warnings"]
    aimed = copy.deepcopy(lens)
    aimed.ray_tracer.set_aiming("iterative")
    before = rms_spot_polychromatic(lens, 0.0, 1.0)
    after = rms_spot_polychromatic(aimed, 0.0, 1.0)
    change = 100.0 * (after - before) / before
    assert (
        f"the nominal operands[0] (rms_spot_size, all colors at 0, 1) is "
        f"{before:.3g} um, but {after:.3g} um ({change:+.0f} %)" in warning
    )


@pytest.mark.parametrize("row", [ONE, {**ALL, "type": "rms_wavefront"}])
def test_the_other_operands_are_named_as_before(session, row):
    """Mutation: "all colors" at an rms_wavefront or a spot of one color."""
    handle, _ = _load(session)
    result = _sens(session, handle, [row], compensator="none")
    (warning,) = result["warnings"]
    assert f"operands[0] ({row['type']} at 0, 1)" in warning


# --- refusals --------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["rms_spot_size", "rms_wavefront"])
@pytest.mark.parametrize("word", ["ALL", "blue", "0.55"])
@pytest.mark.parametrize("call", [_sens, _mc, _inverse])
def test_another_string_is_refused_on_both_types(session, call, word, kind):
    handle, _ = _load(session)
    with pytest.raises(ValueError) as info:
        call(session, handle, [{**ALL, "type": kind, "wavelength": word}])
    assert str(info.value) == (
        '[bad_input] operands[0].wavelength must be a number in um, or "all", got '
        f"{word!r} on {kind}. Fix: correct the named argument and call again"
    )


@pytest.mark.parametrize("call", [_sens, _mc, _inverse])
def test_num_rays_with_all_on_a_spot_is_refused(session, call):
    handle, _ = _load(session)
    with pytest.raises(ValueError) as info:
        call(session, handle, [{**ALL, "num_rays": 6}])
    assert str(info.value) == (
        "[bad_input] operands[0].num_rays is for rms_wavefront; a spot uses a fixed "
        "pattern of rays. Fix: leave num_rays out"
    )


@pytest.mark.parametrize("name", ["rms_spot_size", "rms_spot_all"])
def test_optimize_refuses_the_operand_on_a_folded_lens(session, name):
    """Mutation: rms_spot_all not among the operands in global axes."""
    handle = _put(session, _fold90())
    row = {"name": name, "Hx": 0, "Hy": 0, "target": 0.0}
    if name == "rms_spot_size":
        row.update(
            surface_number=-1,
            num_rays=6,
            wavelength=0.5876,
            distribution="hexapolar",
        )
    with pytest.raises(ValueError, match=r"^\[unsupported_system\]"):
        session.optimize(handle, ONE_RADIUS, operands=[row], floors=None)


# --- the one-color spot; the texts -----------------------------------------------


def _count_patterns(monkeypatch):
    made = []
    original = tolerance._spot_pattern

    def pattern():
        made.append(1)
        return original()

    monkeypatch.setattr(tolerance, "_spot_pattern", pattern)
    return made


@pytest.mark.parametrize("call", [_sens, _mc, _inverse])
def test_no_spot_pattern_is_made_for_all_alone(session, monkeypatch, call):
    """Mutation: the pattern made for any spot row."""
    handle, _ = _load(session)
    made = _count_patterns(monkeypatch)
    call(session, handle, [ALL])
    assert made == []
    call(session, handle, [ONE])
    assert made


def test_the_one_color_spot_is_what_it_was(session):
    handle, lens = _load(session, "CookeTriplet")
    pattern = SobolDistribution(seed=0)
    pattern.generate_points(1024)
    want = operand_registry.get("rms_spot_size")(
        optic=lens,
        surface_number=-1,
        Hx=0,
        Hy=1,
        num_rays=1024,
        wavelength=lens.primary_wavelength,
        distribution=pattern,
    )
    result = _sens(session, handle, [ONE], compensator="none")
    assert result["nominal"] == [pytest.approx(float(_array(want)[0]), rel=1e-12)]


@pytest.mark.parametrize(
    "tool", ["tolerance_sensitivity", "tolerance_monte_carlo", "tolerance_inverse"]
)
def test_each_tool_says_what_all_colors_do_for_a_spot(tool):
    text = " ".join(inspect.getdoc(getattr(DesignSession, tool)).split())
    for part in (
        '"wavelength": "all"`` is for both operand types',
        "it is grade's and evaluate's rms_spot_um (here in mm)",
        "with the lens's own color weights",
        "a threshold on it is grade's when the criteria file sets no other weights",
        'its label is "<index>: rms spot all"',
        "a ray that fails only at the very edge of the pupil is not seen",
        'Without "all" an operand is at one wavelength, a spot on 1024 even rays',
        "about three times as long as one color on a lens with three colors",
    ):
        assert part in text, part


def test_the_time_of_inverse_has_no_number_for_the_spot():
    text = " ".join(inspect.getdoc(DesignSession.tolerance_inverse).split())
    assert "take longer, about 1.5 s" not in text
    assert (
        "rms_wavefront about 1.5 s per tolerance with 2 of them, and rms_spot_size "
        "longer than in one color." in text
    )


# --- PyTorch ---------------------------------------------------------------------


def test_a_torch_caller_gets_numpys_value(monkeypatch):
    """Mutation: ``@on_numpy`` left out."""
    pytest.importorskip("torch")
    lens = CookeTriplet()
    want = rms_spot_polychromatic(lens, 0.0, 1.0)
    original = lens.trace
    seen = []

    def spy(*args, **kwargs):
        seen.append(be.get_backend())
        return original(*args, **kwargs)

    monkeypatch.setattr(lens, "trace", spy)
    be.set_backend("torch")
    be.set_device("cpu")
    be.set_precision("float64")
    value = rms_spot_polychromatic(lens, 0.0, 1.0)
    assert be.get_backend() == "torch"
    assert seen == ["numpy"] * 3
    assert value == pytest.approx(want, rel=1e-9)
