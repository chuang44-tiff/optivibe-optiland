"""``rms_wfe_poly_waves`` in evaluate and grade, and ``wavelength: "all"``."""

from __future__ import annotations

import copy
import importlib.util
import inspect
import json
import math

import numpy as np
import pytest

import optiland.backend as be

pytest.importorskip("mcp")

from optiland import operand_registry  # noqa: E402
from optiland.physical_apertures import RadialAperture  # noqa: E402
from optivibe_optiland.design import (  # noqa: E402
    MetricRefused,
    rms_wfe_polychromatic,
    tolerance,
)
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

METRIC = "rms_wfe_poly_waves"
TOLS = [{"type": "radius", "surface": 1, "limit": 0.3}]
ALL = {"type": "rms_wavefront", "Hx": 0, "Hy": 1, "wavelength": "all"}
ONE = {"type": "rms_wavefront", "Hx": 0, "Hy": 1}


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _load(session, sample="ReverseTelephoto"):
    handle = session.load_lens(sample=sample)["handle"]
    return handle, session._get(handle)


def _dumps(result):
    return json.dumps(result, allow_nan=False)


def _value(lens, hy=1.0, weights=None, rings=12):
    return rms_wfe_polychromatic(lens, 0.0, hy, weights=weights, rings=rings)


# --- evaluate --------------------------------------------------------------------


def test_evaluate_reads_12_rings_at_each_field(session):
    handle, lens = _load(session, "DoubleGauss")
    # a clipping surface: here 6 and 12 rings differ in the second digit; with
    # real aiming it loses the chief ray
    lens.ray_tracer.set_aiming("paraxial")
    lens.surfaces[1].aperture = RadialAperture(r_max=14.0)
    result = session.evaluate(handle, [METRIC], fields=[0.0, 1.0])
    for row, hy in zip(result["rows"], (0.0, 1.0), strict=True):
        assert row["value"] == pytest.approx(_value(lens, hy), abs=1e-12)
        assert row["unit"] == "waves"
        assert row["by_wavelength"] is None
        assert row["by_wavelength_why"] is None
        assert row["basis"].endswith(
            "polychromatic RMS wavefront error over 3 wavelengths, about the primary "
            "chief-ray image point, piston removed per wavelength, one tilt for all, "
            "12-ring Gaussian quadrature"
        )
    assert abs(_value(lens) - _value(lens, rings=6)) > 1e-2
    _dumps(result)


@pytest.mark.parametrize(
    ("weights", "words"),
    [((0.0, 1.0, 0.0), "1 wavelength,"), ((0.0, 1.0, 3.0), "2 wavelengths,")],
)
def test_evaluate_takes_the_lens_weights_and_counts_them(session, weights, words):
    handle, lens = _load(session)
    for wavelength, weight in zip(lens.wavelengths, weights, strict=True):
        wavelength.weight = weight
    (row,) = session.evaluate(handle, [METRIC], fields=[1.0])["rows"]
    assert row["value"] == pytest.approx(_value(lens, weights=weights), abs=1e-12)
    assert f"over {words}" in row["basis"]


def test_evaluate_takes_17_metrics_and_refuses_18(session):
    handle, _ = _load(session)
    names = ["efl_mm"] * 16 + [METRIC]
    assert len(session.evaluate(handle, names, fields=[0.0])["rows"]) == 17
    with pytest.raises(ValueError, match=r"^\[bad_input\].*1 to 17"):
        session.evaluate(handle, [*names, "efl_mm"])


def test_evaluate_gives_the_refusal_in_the_row(session):
    handle, lens = _load(session)
    for i, wavelength in enumerate(lens.wavelengths):
        wavelength.weight = 0.0 if i else 1.0
    original = lens.trace_generic

    def lost(Hx, Hy, Px, Py, wavelength, **kwargs):
        rays = original(Hx, Hy, Px, Py, wavelength, **kwargs)
        if not kwargs.get("retain_launch", False):
            rays.i = rays.i * 0.0
        return rays

    lens.trace_generic = lost
    (row,) = session.evaluate(handle, [METRIC], fields=[1.0])["rows"]
    assert row["value"] is None
    assert row["code"] == "metric_refused"
    assert "chief ray is lost" in row["why"]


# --- grade -------------------------------------------------------------------------


def _criteria_file(tmp_path, rows, weights=(1.0, 2.0, 1.0)):
    document = {
        "task_id": "synthetic-poly",
        "system": {
            "aperture_type": "FNO",
            "aperture_value": 5.0,
            "aperture_rel_tol": 0.02,
            "field_type": "angle",
            "field_max_deg": 20.0,
            "field_rel_tol": 0.005,
            "wavelengths_um": [0.48, 0.55, 0.65],
            "primary_wavelength_um": 0.55,
            "wavelength_weights": list(weights),
            "field_grid": [0.0, 0.7, 1.0],
            "require_real_glass": True,
        },
        "criteria": rows,
    }
    path = tmp_path / "poly.criteria.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path.name


def _row(cid, threshold, fraction=1.0, sample=None):
    row = {
        "id": cid,
        "metric": METRIC,
        "class": "required",
        "comparator": "le",
        "threshold": threshold,
        "sources": [{"section": "acceptance", "quote": cid}],
    }
    if fraction is not None:
        row["field_fraction"] = fraction
    if sample is not None:
        row["sample"] = sample
    return row


def test_grade_uses_the_system_weights(session, tmp_path):
    handle, lens = _load(session, "CookeTriplet")
    expected = _value(lens, weights=[1, 2, 1])
    assert abs(expected - _value(lens)) > 1e-6
    rows = [_row("pass", expected + 0.01), _row("fail", expected - 0.01)]
    rows.append(_row("grid", 9.0, fraction=None))
    result = session.grade(handle, _criteria_file(tmp_path, rows))
    assert [r["verdict"] for r in result["rows"]] == ["pass", "fail", "pass"]
    assert result["rows"][0]["value"] == pytest.approx(expected, abs=1e-12)
    worst = max(_value(lens, hy, [1, 2, 1]) for hy in (0.0, 0.7, 1.0))
    assert result["rows"][2]["value"] == pytest.approx(worst, abs=1e-12)
    assert result["rows"][2]["basis"].startswith("worst over the field grid")
    _dumps(result)


def test_grade_refuses_a_sample_key(session, tmp_path):
    handle, _ = _load(session, "CookeTriplet")
    path = _criteria_file(tmp_path, [_row("a", 1.0, sample={"wavelength": "worst"})])
    with pytest.raises(ValueError, match=r"^\[bad_input\].*unknown key"):
        session.grade(handle, path)


def test_save_candidate_takes_the_row(session, tmp_path):
    handle, _ = _load(session, "CookeTriplet")
    path = _criteria_file(tmp_path, [_row("a", 9.0, sample={})])
    result = session.save_candidate(handle, "poly", criteria_path=path)
    assert result["grade"]["verdict"] == "pass", result


# --- the one-color rms_wfe_waves metric ------------------------------------------

# Optiland's own rms_wavefront, 12-ring Gaussian quadrature, tilt removed
_ONE_COLOR = {
    "DoubleGauss": (0.2363728808935626, 0.7305277970098086, 1.2171517833206826),
    "CookeTriplet": (0.18235138654228994, 0.6330817544377917, 0.41386801526271405),
}


@pytest.mark.parametrize("sample", sorted(_ONE_COLOR))
def test_the_one_color_metric_is_unchanged(session, sample):
    handle, lens = _load(session, sample)
    lens.ray_tracer.set_aiming("paraxial")  # the aiming of the numbers above
    result = session.evaluate(handle, ["rms_wfe_waves"], fields=[0.0, 0.7, 1.0])
    values = [row["value"] for row in result["rows"]]
    assert values == pytest.approx(_ONE_COLOR[sample], abs=1e-9)
    primary = f"RMS wavefront error at {lens.primary_wavelength:g} um, "
    assert all(primary in row["basis"] for row in result["rows"])
    assert all(len(row["by_wavelength"]) == 3 for row in result["rows"])


# --- tolerance tools ---------------------------------------------------------------


def _sens(session, handle, operands, **kwargs):
    kwargs.setdefault("tolerances", TOLS)
    kwargs.setdefault("compensator", "none")
    return session.tolerance_sensitivity(handle, operands, **kwargs)


def _mc(session, handle, operands, **kwargs):
    kwargs.setdefault("tolerances", TOLS)
    kwargs.setdefault("trials", 4)
    return session.tolerance_monte_carlo(handle, operands, **kwargs)


def test_the_nominal_is_the_function_at_num_rays(session):
    handle, lens = _load(session)
    result = _sens(session, handle, [{**ALL, "num_rays": 3}])
    assert result["operands"] == ["0: rms wavefront all"]
    assert result["nominal"] == [pytest.approx(_value(lens, rings=3), abs=1e-12)]
    assert abs(_value(lens, rings=3) - _value(lens, rings=6)) > 1e-9
    _dumps(result)


def test_a_trial_is_the_function_on_the_perturbed_lens(session):
    handle, lens = _load(session)
    result = _sens(session, handle, [ALL])
    radius = float(be.to_numpy(lens.surfaces[1].geometry.radius))
    for row, delta in zip(result["rows"], (-0.3, 0.3), strict=True):
        perturbed = copy.deepcopy(lens)
        perturbed.updater.set_radius(radius + delta, 1)
        expected = _value(perturbed, rings=6)
        assert row["results"] == [pytest.approx(expected, abs=1e-9)]
        assert abs(expected - result["nominal"][0]) > 1e-6


def test_the_lens_weights_are_taken(session):
    handle, lens = _load(session)
    lens.wavelengths[0].weight = 3.0
    result = _sens(session, handle, [ALL])
    expected = _value(lens, weights=[3, 1, 1], rings=6)
    assert result["nominal"] == [pytest.approx(expected, abs=1e-12)]


def test_monte_carlo_with_a_threshold(session):
    handle, _ = _load(session)
    result = _mc(
        session, handle, [ALL], include_trials=True, thresholds=[1e9], seed=3
    )
    assert result["operands"] == ["0: rms wavefront all"]
    assert result["yield"]["fraction"] == 1.0
    assert result["nan_trials"] == 0
    _dumps(result)


@pytest.mark.parametrize(
    "row",
    [
        {**ALL, "type": "rms_spot_size", "wavelength": "ALL"},
        {**ALL, "wavelength": "ALL"},
        {**ALL, "wavelength": "blue"},
        {**ALL, "wavelength": "0.55"},
        {**ALL, "wavelength": None},
    ],
    ids=["ALL on a spot", "ALL", "blue", "a number in a string", "null"],
)
def test_other_wavelength_strings_are_bad_input(session, row):
    handle, _ = _load(session)
    for call in (_sens, _mc):
        with pytest.raises(ValueError, match=r"^\[bad_input\].*wavelength"):
            call(session, handle, [row])


def test_a_refusing_trial_is_null_and_fails_the_yield(session, monkeypatch):
    handle, _ = _load(session)
    calls = []
    original = tolerance.rms_wfe_polychromatic

    def refusing(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise MetricRefused("no")
        return original(*args, **kwargs)

    monkeypatch.setattr(tolerance, "rms_wfe_polychromatic", refusing)
    result = _mc(
        session, handle, [ALL], include_trials=True, thresholds=[1e9], seed=3
    )
    assert result["trials_run"] == 4
    assert result["nan_trials"] == 1
    assert result["yield"]["count"] == 3
    values = [t["0: rms wavefront all"] for t in result["trials"]]
    assert values.count(None) == 1
    _dumps(result)


def test_a_fit_that_fails_costs_its_trial_alone(session, monkeypatch):
    handle, _ = _load(session)
    calls = []
    original = tolerance.rms_wfe_polychromatic

    def lstsq(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    def failing(*args, **kwargs):
        calls.append(1)
        with monkeypatch.context() as patch:
            if len(calls) == 3:
                patch.setattr(np.linalg, "lstsq", lstsq)
            return original(*args, **kwargs)

    monkeypatch.setattr(tolerance, "rms_wfe_polychromatic", failing)
    result = _mc(session, handle, [ALL], include_trials=True, seed=3)
    assert result["trials_run"] == 4
    assert result["nan_trials"] == 1
    _dumps(result)


def test_the_field_in_x_reaches_the_operand(session):
    handle, lens = _load(session)
    lens.ray_tracer.set_aiming("paraxial")  # no solved aim: equal to 1e-12
    result = _sens(session, handle, [{**ALL, "Hx": 0.6, "Hy": 0.6}])
    expected = rms_wfe_polychromatic(lens, 0.6, 0.6, rings=6)
    assert result["nominal"] == [pytest.approx(expected, abs=1e-12)]
    assert abs(expected - _value(lens, hy=0.6, rings=6)) > 1e-3


def test_the_description_gives_the_label_of_an_all_operand():
    text = " ".join(inspect.getdoc(DesignSession.tolerance_sensitivity).split())
    assert 'its label is "<index>: rms wavefront all"' in text


def test_another_failure_is_optic_refused(session, monkeypatch):
    handle, _ = _load(session)

    def boom(*args, **kwargs):
        raise RuntimeError("no rays")

    monkeypatch.setattr(tolerance, "rms_wfe_polychromatic", boom)
    with pytest.raises(ValueError, match=r"^\[optic_refused\].*no rays"):
        _sens(session, handle, [ALL])


def test_importing_the_module_again_does_not_fail(monkeypatch):
    for name in ("rms_wavefront_all", "rms_spot_all"):
        registered = operand_registry.get(name)
        monkeypatch.setitem(operand_registry._registry, name, registered)
    spec = importlib.util.spec_from_file_location(
        tolerance.__name__, tolerance.__file__
    )
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


def test_the_refocus_is_the_same_as_with_the_primary(session):
    handle, _ = _load(session)
    results = [
        _mc(session, handle, [row], compensator="quick_focus", seed=3)
        for row in (ALL, ONE)
    ]
    assert results[0]["compensator"] == results[1]["compensator"]
    assert math.isfinite(results[0]["compensator"]["mean"])
    assert results[0]["stats"][0]["mean"] != results[1]["stats"][0]["mean"]
    for result in results:
        _dumps(result)
