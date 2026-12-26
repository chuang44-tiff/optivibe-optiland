"""The tolerance tools say when real ray aiming changes their numbers.

With the default (paraxial) aiming the rays need not fill the stop. After a run
that finished, the nominal value of every operand is measured once on a copy of
the lens and once on a copy with iterative aiming; the answer's ``warnings``
says what moved. Nothing else of the answer changes.

The mutations these catch are named at each test.
"""

from __future__ import annotations

import copy
import inspect
import json
import math
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mcp")

from optiland import operand_registry  # noqa: E402
from optiland.distribution import SobolDistribution  # noqa: E402
from optiland.optimization import CancelToken  # noqa: E402
from optiland.raytrace.real_ray_tracer import RealRayTracer  # noqa: E402
from optiland.samples import objectives  # noqa: E402

import optivibe_optiland.session as sess  # noqa: E402
from optivibe_optiland import assess  # noqa: E402
from optivibe_optiland.design import tolerance  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

_SKILL = Path(__file__).parents[2] / "skills" / "optiland-design"
TOLS = [
    {"type": "radius", "surface": 1, "limit": 0.05},
    {"type": "thickness", "surface": 1, "limit": 0.02},
]
SPOT = {"type": "rms_spot_size", "Hx": 0, "Hy": 1}
WAVE = {"type": "rms_wavefront", "Hx": 0, "Hy": 1}
MISSES = (
    "with rays aimed at the real stop instead of the paraxial pupil (the default). "
    "The changes found here use the default rays and can be too large or too small."
)


def _cure(mode):
    text = (
        "For the real stop call set_system with only handle and ray_aiming "
        f'"{mode}", then this tool again'
    )
    return text + (
        "; it takes about 3 to 5 times as long." if mode == "iterative" else "."
    )


def _warning(*parts, mode="iterative"):
    return " ".join(["ray_aiming:", *parts, _cure(mode), "Tell the user."])


def _moved(row, before, after, unit="waves", change=None):
    change = (after - before) / before if change is None else change
    return (
        f"the nominal {row} is {before:.3g} {unit}, but {after:.3g} {unit} "
        f"({100 * change:+.0f} %) {MISSES}"
    )


def _row(index, kind="rms_wavefront", hx="0", hy="1"):
    return f"operands[{index}] ({kind} at {hx}, {hy})"


def _not_compared(*rows, more=""):
    return f"Not compared, iterative aiming gave no value: {'; '.join(rows)}{more}."


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


def _sens(session, handle, operands=(SPOT,), **kwargs):
    kwargs.setdefault("tolerances", TOLS)
    result = session.tolerance_sensitivity(handle, list(operands), **kwargs)
    json.dumps(result, allow_nan=False)
    return result


def _mc(session, handle, operands=(SPOT,), **kwargs):
    kwargs.setdefault("tolerances", TOLS)
    kwargs.setdefault("trials", 3)
    result = session.tolerance_monte_carlo(handle, list(operands), **kwargs)
    json.dumps(result, allow_nan=False)
    return result


def _inverse(session, handle, operands=(SPOT,), **kwargs):
    kwargs.setdefault("tolerances", TOLS[:1])
    kwargs.setdefault("max_change", [0.001] * len(operands))
    result = session.tolerance_inverse(handle, list(operands), **kwargs)
    json.dumps(result, allow_nan=False)
    return result


TOOLS = [_sens, _mc, _inverse]


def _ops(*rows):
    return sess._tolerance_operands(list(rows), 20)


def _own_value(lens, kind, aiming, num_rays=6):
    """The nominal of a field-1 operand, built by hand on a copy of the lens."""
    optic = copy.deepcopy(lens)
    optic.ray_tracer.set_aiming(aiming)
    tolerance.RefocusCompensator(optic).apply()
    data = {
        "optic": optic,
        "Hx": 0,
        "Hy": 1,
        "wavelength": optic.primary_wavelength,
    }
    if kind == "rms_spot_size":
        pattern = SobolDistribution(seed=0)
        pattern.generate_points(1024)
        data.update(num_rays=1024, distribution=pattern, surface_number=-1)
    else:
        data.update(num_rays=num_rays, distribution="gaussian_quad", remove_tilt=True)
    return float(np.ravel(operand_registry.get(kind)(**data))[0])


# --- real lenses -------------------------------------------------------------


def test_cooke_is_told_its_spot_at_full_field(session, cooke):
    lens = session._lenses[cooke]
    before, after = (
        1000 * _own_value(lens, "rms_spot_size", aiming)
        for aiming in ("paraxial", "iterative")
    )
    assert abs(after / before - 1) > 0.05
    said = _moved(_row(0, "rms_spot_size"), before, after, unit="um")
    assert _sens(session, cooke)["warnings"] == [_warning(said)]


def test_a_lens_the_aiming_hardly_moves_is_silent(session):
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    assert _sens(session, handle, [SPOT, WAVE])["warnings"] == []


def test_a_diffraction_limited_nominal_is_said(session):
    """Mutation: the silence of evaluate for two diffraction-limited values."""
    handle = session.load_lens(sample="ReverseTelephoto")["handle"]
    lens = session._lenses[handle]
    before, after = (
        _own_value(lens, "rms_wavefront", aiming)
        for aiming in ("paraxial", "iterative")
    )
    assert max(before, after) < 0.07 and abs(after / before - 1) > 0.05
    said = _moved(_row(0), before, after)
    assert _sens(session, handle, [WAVE])["warnings"] == [_warning(said)]


# --- the three tools ---------------------------------------------------------


@pytest.mark.parametrize("call", TOOLS)
def test_every_tool_carries_the_warning_last(session, cooke, call):
    """Mutation: one tool left out; the key not the last."""
    result = call(session, cooke)
    assert result["stop_reason"] == "done"
    assert list(result)[-1] == "warnings"
    (said,) = result["warnings"]
    assert said.startswith("ray_aiming: the nominal operands[0] (rms_spot_size")


# --- set nominals ------------------------------------------------------------


def _nominals(monkeypatch, paraxial, iterative):
    """Stand in for ``nominal_values``, by the aiming of the lens it is given."""
    table = {"paraxial": paraxial, "iterative": iterative}

    def read(optic, operands, compensator):
        return list(table[optic.ray_tracer.ray_aiming_config["mode"]])

    monkeypatch.setattr(tolerance, "nominal_values", read)


def _said(monkeypatch, paraxial, iterative):
    _nominals(monkeypatch, paraxial, iterative)
    ops = _ops(*[WAVE] * len(paraxial))
    return sess._tolerance_aiming_warning(objectives.CookeTriplet(), ops, "quick_focus")


@pytest.mark.parametrize(
    ("after", "said"),
    [
        ([115.0, 75.0], (1, 75.0)),
        ([120.0, 80.0], (0, 120.0)),
    ],
    ids=["largest-and-its-sign", "first-on-a-tie"],
)
def test_the_largest_change_is_the_one_said(monkeypatch, after, said):
    index, value = said
    text = _said(monkeypatch, [100.0, 100.0], after)
    assert text == _warning(_moved(_row(index), 100.0, value))


@pytest.mark.parametrize(
    ("after", "speaks"), [(105.0, False), (95.0, False), (105.1, True), (94.9, True)]
)
def test_only_more_than_5_percent_counts(monkeypatch, after, speaks):
    text = _said(monkeypatch, [100.0], [after])
    assert text == (_warning(_moved(_row(0), 100.0, after)) if speaks else None)


def test_a_value_of_0_never_counts(monkeypatch):
    """Mutation: no guard for 0, whose division would lose the whole warning."""
    assert _said(monkeypatch, [0.0], [5.0]) is None
    text = _said(monkeypatch, [0.0, 10.0], [5.0, 20.0])
    assert text == _warning(_moved(_row(1), 10.0, 20.0))


def test_a_row_without_a_first_value_is_passed_over(monkeypatch):
    text = _said(monkeypatch, [None, 10.0], [50.0, 20.0])
    assert text == _warning(_moved(_row(1), 10.0, 20.0))


def test_a_row_without_a_second_value_is_not_compared(monkeypatch):
    text = _said(monkeypatch, [10.0, 10.0], [20.0, None])
    assert text == _warning(
        _moved(_row(0), 10.0, 20.0), _not_compared(_row(1)), mode="robust"
    )


def test_only_what_could_not_be_compared(monkeypatch):
    text = _said(monkeypatch, [10.0, 10.0], [None, None])
    assert text == _warning(_not_compared(_row(0), _row(1)), mode="robust")


@pytest.mark.parametrize(("count", "more"), [(5, ""), (7, "; and 2 more")])
def test_five_rows_are_named_and_the_rest_counted(monkeypatch, count, more):
    text = _said(monkeypatch, [10.0] * count, [None] * count)
    rows = [_row(i) for i in range(5)]
    assert text == _warning(_not_compared(*rows, more=more), mode="robust")


def test_a_spot_is_said_in_um_and_the_fields_with_4_digits(monkeypatch):
    _nominals(monkeypatch, [0.0124], [0.0138])
    ops = _ops({"type": "rms_spot_size", "Hx": 0.123456, "Hy": -1})
    text = sess._tolerance_aiming_warning(objectives.CookeTriplet(), ops, "none")
    row = _row(0, "rms_spot_size", "0.1235", "-1")
    assert text == _warning(_moved(row, 12.4, 13.8, unit="um"))


# --- the nominal values ------------------------------------------------------

FOUR = [
    SPOT,
    {**WAVE, "num_rays": 3},
    {**WAVE, "wavelength": 0.48},
    {**WAVE, "wavelength": "all"},
]


@pytest.mark.parametrize("compensator", ["quick_focus", "none"])
def test_the_nominals_are_those_of_a_sensitivity_run(session, cooke, compensator):
    """Mutations: always refocused; never; num_rays lost."""
    result = _sens(session, cooke, FOUR, compensator=compensator)
    lens = copy.deepcopy(session._lenses[cooke])
    assert tolerance.nominal_values(lens, _ops(*FOUR), compensator) == result["nominal"]
    assert len(set(result["nominal"])) == 4
    if compensator == "quick_focus":
        # the run shares the input's making, so one value is also built by hand
        three = _own_value(lens, "rms_wavefront", "paraxial", num_rays=3)
        six = _own_value(lens, "rms_wavefront", "paraxial")
        assert three != pytest.approx(six, rel=1e-9)
        assert result["nominal"][1] == pytest.approx(three, rel=1e-12)


def _broken_spot(monkeypatch):
    def boom(**kwargs):
        raise RuntimeError("no rays")

    monkeypatch.setitem(operand_registry._registry, "rms_spot_size", boom)


def test_a_row_that_raises_leaves_the_others(monkeypatch):
    """Mutation: one guard around all rows."""
    _broken_spot(monkeypatch)
    lens = objectives.CookeTriplet()
    spot, wave = tolerance.nominal_values(lens, _ops(SPOT, WAVE), "none")
    assert spot is None and wave > 0


def test_a_row_that_is_not_finite_has_no_value(monkeypatch):
    monkeypatch.setitem(
        operand_registry._registry, "rms_spot_size", lambda **kwargs: math.inf
    )
    lens = objectives.CookeTriplet()
    assert tolerance.nominal_values(lens, _ops(SPOT), "none") == [None]


def _no_focus(how, only=None):
    """A refocus that finds no focus, on lenses of the aiming ``only`` or all."""
    real = tolerance.RefocusCompensator.apply

    def apply(self):
        if only not in (None, self.optic.ray_tracer.ray_aiming_config["mode"]):
            return real(self)
        if how == "raises":
            raise ValueError("no focus")
        return {self.label: math.nan}

    return apply


@pytest.mark.parametrize("how", ["not-finite", "raises"])
def test_without_a_focus_there_is_no_value(monkeypatch, how):
    """Mutation: the refocus's value not asked."""
    monkeypatch.setattr(tolerance.RefocusCompensator, "apply", _no_focus(how))
    lens = objectives.CookeTriplet()
    assert tolerance.nominal_values(lens, _ops(SPOT, WAVE), "quick_focus") == [
        None,
        None,
    ]
    assert sess._tolerance_aiming_warning(lens, _ops(SPOT), "quick_focus") is None


@pytest.mark.parametrize("how", ["not-finite", "raises"])
def test_without_a_focus_on_the_aimed_copy_no_row_is_compared(monkeypatch, how):
    apply = _no_focus(how, only="iterative")
    monkeypatch.setattr(tolerance.RefocusCompensator, "apply", apply)
    lens = objectives.CookeTriplet()
    text = sess._tolerance_aiming_warning(lens, _ops(SPOT, WAVE), "quick_focus")
    rows = (_row(0, "rms_spot_size"), _row(1))
    assert text == _warning(_not_compared(*rows), mode="robust")


# --- what cannot be done -----------------------------------------------------


def test_a_first_copy_that_fails_says_nothing(monkeypatch):
    def fail(*args):
        raise RuntimeError("no")

    monkeypatch.setattr(sess, "copy", SimpleNamespace(deepcopy=fail))
    lens = objectives.CookeTriplet()
    assert sess._tolerance_aiming_warning(lens, _ops(SPOT), "none") is None


def test_a_second_copy_that_cannot_be_aimed_compares_nothing(monkeypatch):
    """Mutation: rows without a first value named too."""
    _broken_spot(monkeypatch)

    def fail(*args, **kwargs):
        raise RuntimeError("no")

    lens = objectives.CookeTriplet()
    monkeypatch.setattr(RealRayTracer, "set_aiming", fail)
    text = sess._tolerance_aiming_warning(lens, _ops(SPOT, WAVE), "none")
    assert text == _warning(_not_compared(_row(1)), mode="robust")


# --- the session's lens ------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "copies"), [("iterative", 1), ("robust", 1), ("paraxial", 3)]
)
def test_only_a_paraxially_aimed_lens_is_copied_again(
    session, cooke, monkeypatch, mode, copies
):
    lens = session._lenses[cooke]
    lens.ray_tracer.set_aiming(mode)
    before = lens.to_dict()
    made = []
    real = copy.deepcopy

    def deepcopy(value, *args):
        if value is lens:
            made.append(value)
        return real(value, *args)

    monkeypatch.setattr(copy, "deepcopy", deepcopy)
    result = _sens(session, cooke)
    monkeypatch.undo()
    assert len(made) == copies
    assert bool(result["warnings"]) is (mode == "paraxial")
    assert lens.to_dict() == before
    assert lens.ray_tracer.ray_aiming_config["mode"] == mode


# --- only after a run that finished ------------------------------------------


def _compared(monkeypatch):
    calls = []
    real = sess._tolerance_aiming_warning

    def spy(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(sess, "_tolerance_aiming_warning", spy)
    return calls


def _token(monkeypatch):
    token = CancelToken()
    monkeypatch.setattr(sess, "_new_cancel_token", lambda: token)
    return token


def _clock(monkeypatch):
    now = SimpleNamespace(value=0.0)
    monkeypatch.setattr(sess, "_ramp_clock", lambda: now.value)
    return now


def _after(monkeypatch, runner, action):
    """Do ``action`` when the runner has returned."""
    real = getattr(tolerance, runner)

    def run(*args, **kwargs):
        result = real(*args, **kwargs)
        action()
        return result

    monkeypatch.setattr(tolerance, runner, run)


RUNNERS = [
    (_sens, "run_sensitivity"),
    (_mc, "run_monte_carlo"),
    (_inverse, "run_inverse"),
]


@pytest.mark.parametrize(("call", "runner"), RUNNERS)
def test_a_stop_at_the_last_trial_compares_nothing(
    session, cooke, monkeypatch, call, runner
):
    """Mutation: the token not asked."""
    token = _token(monkeypatch)
    calls = _compared(monkeypatch)
    _after(monkeypatch, runner, token.cancel)
    result = call(session, cooke)
    assert result["stop_reason"] == "done"
    assert result["warnings"] == [] and calls == []


@pytest.mark.parametrize(("call", "runner"), RUNNERS)
def test_a_budget_passed_in_the_last_evaluation_compares_nothing(
    session, cooke, monkeypatch, call, runner
):
    """Mutation: the deadline not asked."""
    now = _clock(monkeypatch)
    calls = _compared(monkeypatch)
    _after(monkeypatch, runner, lambda: setattr(now, "value", 1e9))
    result = call(session, cooke)
    assert result["stop_reason"] == "done"
    assert result["warnings"] == [] and calls == []


@pytest.mark.parametrize("how", ["cancelled", "max_seconds"])
@pytest.mark.parametrize("call", TOOLS)
def test_a_run_that_stopped_compares_nothing(session, cooke, monkeypatch, call, how):
    """Mutation: the stop reason not asked (with the token and the clock back)."""
    calls = _compared(monkeypatch)
    token = _token(monkeypatch)
    now = _clock(monkeypatch)
    real = operand_registry.get("rms_spot_size")

    def stop_in_the_run(**kwargs):
        if how == "cancelled":
            token.cancel()
        else:
            now.value = 1e9
        return real(**kwargs)

    monkeypatch.setitem(operand_registry._registry, "rms_spot_size", stop_in_the_run)

    def back():
        token.__init__()
        now.value = 0.0

    for _, runner in RUNNERS:
        _after(monkeypatch, runner, back)
    result = call(session, cooke)
    assert result["stop_reason"] == how
    said = {
        _sens: (
            "time_limit: max_seconds ended the run; tolerances done: 0 of 2. rss and "
            "nominal are null, and what is missing can hold the largest change. At this "
            "pace the whole run takes about 4000000000 s and does not fit into the "
            "largest max_seconds, 300. A call takes less time with fewer tolerances, "
            "fewer operands or one color. Tell the user."
        ),
        _mc: (
            "time_limit: max_seconds ended the run; trials done: 1 of 3. The stats, the "
            "percentiles and any yield are those of the trials done. At this pace the "
            "whole run takes about 3000000000 s and does not fit into the largest "
            "max_seconds, 600. A call takes less time with fewer trials, fewer operands "
            "or one color. Tell the user."
        ),
        _inverse: (
            "time_limit: max_seconds ended the run; tolerances done: 0 of 1. The rest "
            "was not searched. max_seconds can be at most 300. A call takes less time "
            "with fewer tolerances, fewer operands or one color. Tell the user."
        ),
    }
    expected = [] if how == "cancelled" else [said[call]]
    assert result["warnings"] == expected and calls == []


def test_the_comparison_comes_after_the_run_has_ended_for_the_viewer(
    session, cooke, monkeypatch
):
    log = []
    monkeypatch.setattr(
        session, "_watch_run", lambda tool, state, reason: log.append(state)
    )
    monkeypatch.setattr(
        sess, "_tolerance_aiming_warning", lambda *args: log.append("compared")
    )
    _sens(session, cooke)
    assert log == ["start", "end", "compared"]


# --- everything else is as it was --------------------------------------------


@pytest.mark.parametrize("call", TOOLS)
def test_the_other_keys_are_those_without_the_comparison(
    session, cooke, monkeypatch, call
):
    result = call(session, cooke, operands=(SPOT, WAVE))
    monkeypatch.setattr(sess, "_tolerance_aiming_warning", lambda *args: None)
    without = call(session, cooke, operands=(SPOT, WAVE))
    assert without.pop("warnings") == [] and len(result.pop("warnings")) == 1
    result.pop("run_time_s")
    without.pop("run_time_s")
    assert result == without


# --- evaluate and grade: Airy radius, duplicate names, aiming advice ---------


def test_the_airy_radius_takes_arrays_of_one_element():
    """Mutation: float() on the array itself."""
    at_infinity = SimpleNamespace(cs=SimpleNamespace(z=np.array([-np.inf])))
    lens = SimpleNamespace(
        paraxial=SimpleNamespace(FNO=lambda: np.array([5.0])),
        primary_wavelength=np.array([0.55]),
        object_surface=SimpleNamespace(is_infinite=True, geometry=at_infinity),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert assess._airy_radius_um(lens) == pytest.approx(1.22 * 0.55 * 5.0)


def test_two_comparisons_of_one_name_are_named_once(session, cooke, monkeypatch):
    real = assess.design_metrics.measure

    def measure(lens, criterion, system, **kwargs):
        if lens.ray_tracer.ray_aiming_config["mode"] == "paraxial":
            return real(lens, criterion, system, **kwargs)
        return assess.design_metrics.Measurement(None, "set", "set to no value")

    monkeypatch.setattr(assess.design_metrics, "measure", measure)
    result = session.evaluate(cooke, ["rms_spot_um"], fields=[0.70001, 0.70002])
    (said,) = result["warnings"]
    assert said.count("rms_spot_um at field 0.7") == 1


def _petzval_grade(session, *fields):
    handle = session.load_lens(sample="PetzvalLens")["handle"]
    spec = assess._system_from_lens(session._lenses[handle])
    system = {
        "aperture_type": spec.aperture_type,
        "aperture_value": spec.aperture_value,
        "aperture_rel_tol": 0.02,
        "field_type": "angle",
        "field_max_deg": spec.field_max_deg,
        "field_rel_tol": 0.005,
        "wavelengths_um": list(spec.wavelengths_um),
        "primary_wavelength_um": spec.primary_wavelength_um,
    }
    criteria = [
        {
            "id": f"f{i}",
            "metric": "rms_spot_um",
            "field_fraction": field,
            "class": "required",
            "comparator": "le",
            "threshold": 1e4,
            "sources": [{"section": "acceptance", "quote": "synthetic"}],
        }
        for i, field in enumerate(fields)
    ]
    document = {
        "task_id": "synthetic-grade-aiming", "system": system, "criteria": criteria
    }
    (session.root / "p.json").write_text(json.dumps(document), encoding="utf-8")
    result = session.grade(handle, "p.json")
    assert any(w.startswith("real_aiming:") for w in result["system"]["warnings"])
    (said,) = result["warnings"]
    return said


FAILS = "Aiming at the real stop fails on this lens at some field; see real_aiming."
SET_IT = "To measure with the real stop, call set_system"


@pytest.mark.parametrize(
    ("fields", "moved", "uncompared"),
    [((0.0, 1.0), True, True), ((1.0,), False, True), ((0.0,), True, False)],
    ids=["moved-and-uncompared", "uncompared", "moved"],
)
def test_a_grade_does_not_advise_an_aiming_that_fails(
    session, fields, moved, uncompared
):
    """Mutations: the advice left out always; never; only with a moved row."""
    said = _petzval_grade(session, *fields)
    assert ("%) with rays aimed at the real stop" in said) is moved
    assert ("Not compared" in said) is uncompared
    if uncompared:
        assert SET_IT not in said
        assert said.endswith(f"{FAILS} Tell the user.")
    else:
        assert FAILS not in said
        assert said.endswith(
            f'{SET_IT} with only handle and ray_aiming "iterative". Tell the user.'
        )


def test_a_grade_without_real_aiming_still_advises_robust(session, cooke, monkeypatch):
    """Mutation: real_aiming not asked."""
    real = assess.design_metrics.measure

    def measure(lens, criterion, system, **kwargs):
        if lens.ray_tracer.ray_aiming_config["mode"] == "paraxial":
            return real(lens, criterion, system, **kwargs)
        return assess.design_metrics.Measurement(None, "set", "set to no value")

    monkeypatch.setattr(assess.design_metrics, "measure", measure)
    spec = assess._system_from_lens(session._lenses[cooke])
    system = {
        "aperture_type": spec.aperture_type,
        "aperture_value": spec.aperture_value,
        "aperture_rel_tol": 0.02,
        "field_type": "angle",
        "field_max_deg": spec.field_max_deg,
        "field_rel_tol": 0.005,
        "wavelengths_um": list(spec.wavelengths_um),
        "primary_wavelength_um": spec.primary_wavelength_um,
    }
    criteria = [
        {
            "id": "s",
            "metric": "rms_spot_um",
            "field_fraction": 0.7,
            "class": "required",
            "comparator": "le",
            "threshold": 1e4,
            "sources": [{"section": "acceptance", "quote": "synthetic"}],
        }
    ]
    document = {
        "task_id": "synthetic-grade-aiming", "system": system, "criteria": criteria
    }
    (session.root / "c.json").write_text(json.dumps(document), encoding="utf-8")
    result = session.grade(cooke, "c.json")
    assert result["system"]["warnings"] == []
    (said,) = result["warnings"]
    assert f'{SET_IT} with only handle and ray_aiming "robust".' in said


# --- the texts ---------------------------------------------------------------

AIM_FIRST = (
    "With the default ray aiming the rays need not fill the real stop, and the "
    "pupil does not follow the decenters and tilts of a trial. Aim at the real "
    'stop (set_system with ray_aiming "iterative") before tolerancing a fast or '
    "wide lens."
)
NOT_LOOKED_AT = "it is not looked at after STOP or max_seconds"


def _flat(source):
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8")
    else:
        text = inspect.getdoc(source)
    return " ".join(text.split())


@pytest.mark.parametrize(
    "tool",
    ["tolerance_sensitivity", "tolerance_monte_carlo", "tolerance_inverse"],
)
def test_each_tolerance_tool_says_to_aim_first(tool):
    text = _flat(getattr(DesignSession, tool))
    assert AIM_FIRST in text
    returns = text.split("Returns:")[1].split("Raises:")[0]
    assert "``warnings``" in returns and "``ray_aiming``" in returns
    assert NOT_LOOKED_AT in returns
    assert "or has none there" in returns


@pytest.mark.parametrize(
    "source",
    [
        DesignSession.evaluate,
        DesignSession.grade,
        assess.evaluate_result,
        assess.grade_result,
        _SKILL / "references" / "grading-and-acceptance.md",
    ],
    ids=["evaluate", "grade", "evaluate_result", "grade_result", "reference"],
)
def test_the_texts_name_the_not_compared_case(source):
    text = _flat(source)
    assert "Not compared" in text
    assert "misses off axis" not in text


def test_the_skill_says_to_aim_before_tolerancing():
    assert (
        "Before tolerancing a fast or wide lens, aim its rays at the real stop"
        in _flat(_SKILL / "SKILL.md")
    )
    assert "set the aiming it names with `set_system`, if it names one," in _flat(
        _SKILL / "references" / "grading-and-acceptance.md"
    )
