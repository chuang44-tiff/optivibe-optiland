"""``tolerance_inverse``, the largest limit each tolerance may have.

The mutations these catch: another ``rtol``, ``max_factor``, side or tolerance list than
Optiland's own run; a null ``max_change`` that limits, or an index among the limited
operands only; a capped side without its flag; one failing tolerance losing the run, or
half a row kept; a value that is not finite passed over; a stop not seen before a
compensation or an evaluation, a stopped search given as a failed row, or a finished
trial thrown away; no run events; a missing refusal or a ray traced before it; the
session's lens changed; a schema or tool list that does not agree; a limit far below its
start given as a number.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import math

import numpy as np
import pytest

import optiland.backend as be

pytest.importorskip("mcp")

from optiland import operand_registry  # noqa: E402
from optiland.distribution import SobolDistribution  # noqa: E402
from optiland.optic import Optic  # noqa: E402
from optiland.tolerancing import Tolerancing  # noqa: E402
from optiland.tolerancing.inverse_sensitivity import InverseSensitivity  # noqa: E402
from optiland.tolerancing.tolerance import Tolerance  # noqa: E402
from optivibe_optiland.design import tolerance  # noqa: E402
from optivibe_optiland.design.tolerance import RefocusCompensator  # noqa: E402
from optivibe_optiland.server import create_server  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

import optivibe_optiland.session as sess  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

WF = {"type": "rms_wavefront", "Hx": 0, "Hy": 0}
SPOT = {"type": "rms_spot_size", "Hx": 0, "Hy": 1}
THREE = [
    {"type": "radius", "surface": 1, "limit": 0.05},
    {"type": "thickness", "surface": 3, "limit": 0.02},
    {"type": "radius", "surface": 5, "limit": 0.05},
]
SIX = (
    "inverse_minus",
    "inverse_plus",
    "limiting_minus",
    "limiting_plus",
    "capped_minus",
    "capped_plus",
)
FAR = "the limit found is far below the starting limit; start from a smaller one"


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


class _Token:
    cancelled = False


def _inv(session, handle, **kwargs):
    kwargs.setdefault("operands", [WF])
    kwargs.setdefault("max_change", [0.1] * len(kwargs["operands"]))
    result = session.tolerance_inverse(handle, **kwargs)
    json.dumps(result, allow_nan=False)
    return result


def _code(info) -> str:
    return str(info.value).split("]")[0].lstrip("[")


def _value(x):
    return float(np.ravel(be.to_numpy(x))[0])


def _radius(optic, surface):
    return _value(optic.surfaces[surface].geometry.radius)


def _thickness(optic, surface):
    return _value(optic.surfaces[surface + 1].geometry.cs.z) - _value(
        optic.surfaces[surface].geometry.cs.z
    )


def _patch_operand(monkeypatch, name, wrap):
    original = operand_registry.get(name)
    monkeypatch.setitem(operand_registry._registry, name, wrap(original))


def _watch_log(session, monkeypatch):
    log = []
    monkeypatch.setattr(
        session, "_watch_run", lambda tool, state, reason: log.append((tool, state))
    )
    return log


def _count_evaluations(monkeypatch):
    """Count the calls that reach Optiland's ``Tolerancing.evaluate``."""
    seen = []
    original = Tolerancing.evaluate
    monkeypatch.setattr(
        Tolerancing, "evaluate", lambda self: seen.append(1) or original(self)
    )
    return seen


def _direct(lens, operands, rows, table=None, surfaces=None, compensator="quick_focus"):
    """Build an Optiland Tolerancing by hand, as a person would."""
    optic = copy.deepcopy(lens)
    tol = Tolerancing(optic)
    for row in operands:
        data = {"optic": optic, "Hx": row["Hx"], "Hy": row["Hy"], "num_rays": 6}
        data["wavelength"] = optic.primary_wavelength
        if row["type"] == "rms_spot_size":
            pattern = SobolDistribution(seed=0)
            pattern.generate_points(1024)
            data.update(num_rays=1024, distribution=pattern, surface_number=-1)
        else:
            data.update(distribution="gaussian_quad", remove_tilt=True)
        tol.add_operand(row["type"], data)
    for row in rows:
        keywords = {k: v for k, v in row.items() if k not in ("type", "surface")}
        tol.add_tolerance(row["type"], surface_number=row["surface"], **keywords)
    if table:
        tol.add_default_tolerances(table, surfaces)
    if compensator == "quick_focus":
        tol.quick_focus = RefocusCompensator(optic)
    return tol


# --- the numbers are Optiland's -------------------------------------------------

MIXED = [
    {"type": "thickness", "surface": 1, "minus": -0.02, "plus": 0.05},
    {"type": "radius", "surface": 2, "minus": 0.0, "plus": 0.1},
]
TABLE = {"index": 0.0005, "element_decenter": 0.015}


@pytest.mark.parametrize("compensator", ["none", "quick_focus"])
def test_the_limits_are_optilands_at_the_same_rtol(session, cooke, compensator):
    operands, change = [WF, SPOT], [0.01, 0.0005]
    result = _inv(
        session,
        cooke,
        operands=operands,
        max_change=change,
        tolerances=MIXED,
        table=TABLE,
        table_surfaces=[1],
        compensator=compensator,
        max_factor=2.5,
    )
    tol = _direct(session._get(cooke), operands, MIXED, TABLE, [1], compensator)
    whole = InverseSensitivity(
        tol, dict(enumerate(change)), max_factor=2.5, rtol=1e-6, max_iter=50
    )
    whole.run()
    expected = whole.get_results()
    assert result["operands"] == whole.operand_names
    assert result["max_change"] == change and result["max_factor"] == 2.5
    assert result["compensator"] == compensator and result["stop_reason"] == "done"
    tol.apply_compensators()
    np.testing.assert_allclose(
        result["nominal"], [_value(v) for v in tol.evaluate()], rtol=1e-9
    )
    n = len(expected)
    assert n >= 4 and result["tolerances_total"] == result["tolerances_covered"] == n
    assert [r["tolerance"] for r in result["rows"]] == list(expected["tolerance"])
    assert [e["tolerance"] for e in result["tolerances"]] == list(expected["tolerance"])
    capped = []
    for row, (_, want) in zip(result["rows"], expected.iterrows(), strict=True):
        assert row["reason"] is None
        assert (row["minus"], row["plus"]) == (want["minus"], want["plus"])
        for side in ("minus", "plus"):
            np.testing.assert_allclose(
                row[f"inverse_{side}"], want[f"inverse_{side}"], rtol=1e-9
            )
            assert row[f"capped_{side}"] == bool(want[f"capped_{side}"])
            capped.append(row[f"capped_{side}"])
            index = row[f"limiting_{side}"]
            if want[f"capped_{side}"]:
                assert index is None
            else:
                assert whole.operand_names[index] == want[f"limiting_{side}"]
    assert True in capped and False in capped  # both kinds of side were compared


def test_at_each_limit_the_change_is_the_allowed_one(session, cooke):
    operands, change = [WF, SPOT], [0.01, 0.001]
    result = _inv(
        session, cooke, operands=operands, max_change=change, tolerances=THREE
    )
    tol = _direct(session._get(cooke), operands, THREE)
    tol.apply_compensators()
    nominal = np.array([_value(v) for v in tol.evaluate()])

    def ratio(part, delta):
        tol.reset()
        part.apply_value(delta)
        tol.apply_compensators()
        values = np.array([_value(v) for v in tol.evaluate()])
        tol.reset()
        return max(abs(values - nominal) / change)

    checked = 0
    for row, part in zip(result["rows"], list(tol.perturbations), strict=True):
        for side in ("minus", "plus"):
            if row[f"capped_{side}"]:
                continue
            limit = row[f"inverse_{side}"]
            assert (limit < 0) == (side == "minus")
            assert ratio(part, limit) == pytest.approx(1.0, abs=1e-3)
            assert ratio(part, 1.02 * limit) > 1
            checked += 1
    assert checked >= 4


def test_an_all_wavelength_operand_is_searched_like_any_other(session, cooke):
    row = {"type": "rms_wavefront", "Hx": 0, "Hy": 1, "wavelength": "all"}
    result = _inv(session, cooke, operands=[row], tolerances=THREE[:1])
    lens = copy.deepcopy(session._get(cooke))
    tol = Tolerancing(lens)
    data = {"optic": lens, "Hx": 0, "Hy": 1, "num_rays": 6}
    tol.add_operand("rms_wavefront_all", data)
    tol.add_tolerance("radius", 0.05, surface_number=1)
    tol.quick_focus = RefocusCompensator(lens)
    direct = InverseSensitivity(tol, {0: 0.1}, max_factor=10, rtol=1e-6)
    direct.run()
    want = direct.get_results().iloc[0]
    (got,) = result["rows"]
    assert result["operands"] == direct.operand_names and got["reason"] is None
    for side in ("minus", "plus"):
        np.testing.assert_allclose(
            got[f"inverse_{side}"], want[f"inverse_{side}"], rtol=1e-9
        )


def test_each_side_names_its_own_limit_as_a_sensitivity_run_confirms(session, cooke):
    operands, change = [WF, {"type": "rms_wavefront", "Hx": 0, "Hy": 1}], [0.017, 0.05]
    rows = [
        {"type": "thickness", "surface": 2, "limit": 0.03},
        {"type": "thickness", "surface": 4, "limit": 0.03},
        # one side capped at 10 times its tiny start, the other side not
        {"type": "thickness", "surface": 2, "minus": -1e-4, "plus": 0.03},
        {"type": "thickness", "surface": 2, "minus": -0.03, "plus": 1e-4},
    ]
    result = _inv(
        session, cooke, operands=operands, max_change=change, tolerances=rows
    )
    seen = []
    for given, row in zip(rows, result["rows"], strict=True):
        assert row["reason"] is None
        low, high = row["inverse_minus"], row["inverse_plus"]
        assert low < 0 < high
        limits = {"type": "thickness", "surface": given["surface"]}
        limits.update(minus=low, plus=high)
        second = session.tolerance_sensitivity(cooke, operands, tolerances=[limits])
        for side, limit in (("minus", low), ("plus", high)):
            (at,) = [
                r
                for r in second["rows"]
                if r["value"] is not None and (r["value"] < 0) == (limit < 0)
            ]
            ratio = np.abs(np.subtract(at["results"], second["nominal"])) / change
            index = row[f"limiting_{side}"]
            start = abs(given.get(side, given.get("limit")))
            if row[f"capped_{side}"]:
                assert index is None and ratio.max() < 0.999
                assert abs(limit) == pytest.approx(10 * start)
            else:
                assert index == int(np.argmax(ratio))
                assert ratio[index] == pytest.approx(1.0, abs=1e-3)
            seen.append((row[f"capped_{side}"], index))
    # both orders of two limiting operands, and each side capped on its own
    assert seen == [
        (False, 0),
        (False, 1),
        (False, 1),
        (False, 0),
        (True, None),
        (False, 1),
        (False, 0),
        (True, None),
    ]


# --- which operand limits, and the cap ------------------------------------------


def test_an_operand_with_null_never_limits_and_indices_are_of_the_full_list(
    session, cooke
):
    second = {"type": "rms_wavefront", "Hx": 0, "Hy": 1}
    every = _inv(
        session,
        cooke,
        operands=[SPOT, second, WF],
        max_change=[None, 0.05, None],
        tolerances=THREE,
    )
    alone = _inv(
        session, cooke, operands=[second], max_change=[0.05], tolerances=THREE
    )
    assert every["max_change"] == [None, 0.05, None] and len(every["nominal"]) == 3
    found = []
    for row, want in zip(every["rows"], alone["rows"], strict=True):
        for side in ("minus", "plus"):
            assert row[f"inverse_{side}"] == want[f"inverse_{side}"]
            found.append(row[f"limiting_{side}"])
    assert set(found) <= {1, None} and 1 in found


def test_a_side_without_a_crossing_is_capped_at_max_factor_times_the_start(
    session, cooke
):
    rows = [{"type": "thickness", "surface": 1, "minus": -1e-5, "plus": 2e-5}]
    result = _inv(session, cooke, max_change=[0.5], tolerances=rows)
    (row,) = result["rows"]
    assert result["max_factor"] == 10
    assert row["inverse_minus"] == pytest.approx(-1e-4)
    assert row["inverse_plus"] == pytest.approx(2e-4)
    assert row["capped_minus"] is True and row["capped_plus"] is True
    assert row["limiting_minus"] is None and row["limiting_plus"] is None
    assert row["reason"] is None


# --- one tolerance fails, the others do not ---------------------------------------


def _operand_on_plus_side(monkeypatch, outcome):
    """Operand 0 does ``outcome`` while the gap of surface 3 is above nominal."""
    home = {}
    seen = {"negative": 0}

    def wrap(original):
        def metric(**kwargs):
            gap = _thickness(kwargs["optic"], 3)
            delta = gap - home.setdefault("gap", gap)
            if delta < -1e-9:
                seen["negative"] += 1
            if delta > 1e-9:
                return outcome()
            return original(**kwargs)

        return metric

    _patch_operand(monkeypatch, "rms_wavefront", wrap)
    return seen


def _assert_one_failed(result, plain, reason):
    assert result["stop_reason"] == "done" and result["tolerances_covered"] == 3
    good, bad, last = result["rows"]
    assert bad["tolerance"] == "Thickness S3" and bad["reason"] == reason
    assert bad["minus"] == -0.02 and bad["plus"] == 0.02
    assert [bad[key] for key in SIX] == [None] * 6
    assert [good, last] == [plain["rows"][0], plain["rows"][2]]
    assert result["nominal"] == plain["nominal"]


def _raise(exc):
    def outcome():
        raise exc

    return outcome


@pytest.mark.parametrize(
    ("exc", "reason"),
    [
        (ValueError("m" * 300), "m" * 200),
        (RuntimeError(), "RuntimeError"),
    ],
)
def test_a_tolerance_that_raises_gives_one_failed_row(
    session, cooke, monkeypatch, exc, reason
):
    plain = _inv(session, cooke, tolerances=THREE)
    seen = _operand_on_plus_side(monkeypatch, _raise(exc))
    result = _inv(session, cooke, tolerances=THREE)
    assert seen["negative"] > 0  # the minus side had been searched
    _assert_one_failed(result, plain, reason)


def test_an_error_from_applying_the_tolerance_fails_the_row(
    session, cooke, monkeypatch
):
    plain = _inv(session, cooke, tolerances=THREE)
    original = Tolerance.apply_value

    def apply_value(self, delta):
        original(self, delta)
        if self.label == "Thickness S3" and delta > 0:
            raise ValueError("cannot move")

    monkeypatch.setattr(Tolerance, "apply_value", apply_value)
    result = _inv(session, cooke, tolerances=THREE)
    _assert_one_failed(result, plain, "cannot move")


def _at_one_step(monkeypatch, name, bad):
    """``name`` gives ``bad`` only where the gap of surface 1 is 0.002 too long."""
    home = {}
    seen = []

    def wrap(original):
        def metric(**kwargs):
            gap = _thickness(kwargs["optic"], 1)
            if abs(gap - home.setdefault("gap", gap) - 0.002) < 1e-9:
                seen.append(1)
                return bad
            return original(**kwargs)

        return metric

    _patch_operand(monkeypatch, name, wrap)
    return seen


SMALL = [{"type": "thickness", "surface": 1, "limit": 0.001}]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_a_value_that_is_not_finite_at_one_step_fails_the_row(
    session, cooke, monkeypatch, bad
):
    seen = _at_one_step(monkeypatch, "rms_wavefront", bad)
    result = _inv(session, cooke, max_change=[1.0], tolerances=SMALL)
    assert seen
    (row,) = result["rows"]
    assert row["reason"] == "operand 0 is not finite"
    assert [row[key] for key in SIX] == [None] * 6


def test_a_nan_on_an_operand_without_a_limit_changes_nothing(
    session, cooke, monkeypatch
):
    args = {"operands": [WF, SPOT], "max_change": [1.0, None], "tolerances": SMALL}
    plain = _inv(session, cooke, **args)
    seen = _at_one_step(monkeypatch, "rms_spot_size", math.nan)
    result = _inv(session, cooke, **args)
    assert seen
    assert result["rows"] == plain["rows"] and result["nominal"] == plain["nominal"]
    assert result["rows"][0]["reason"] is None


def test_a_refocus_that_finds_no_focus_fails_the_row(session, cooke, monkeypatch):
    original = RefocusCompensator._focus
    home = {}

    def focus(self, z_image):
        gap = _thickness(self.optic, 3)
        if abs(gap - home.setdefault("gap", gap)) > 1e-9:
            return None
        return original(self, z_image)

    monkeypatch.setattr(RefocusCompensator, "_focus", focus)
    result = _inv(session, cooke, tolerances=THREE[:2])
    good, bad = result["rows"]
    assert good["reason"] is None
    assert bad["reason"] == "the compensator found no focus"
    assert [bad[key] for key in SIX] == [None] * 6


# --- the nominal ------------------------------------------------------------------


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_a_nominal_that_is_not_finite_is_refused_once(
    session, cooke, monkeypatch, bad
):
    log = _watch_log(session, monkeypatch)
    evaluated = _count_evaluations(monkeypatch)
    _patch_operand(monkeypatch, "rms_spot_size", lambda original: lambda **k: bad)
    with pytest.raises(ValueError) as info:
        _inv(session, cooke, operands=[WF, SPOT], tolerances=THREE)
    assert _code(info) == "optic_refused"
    assert "operand 1 is not finite" in str(info.value)
    assert len(evaluated) == 1  # the nominal, and no search after it
    assert log == [("tolerance_inverse", "start"), ("tolerance_inverse", "end")]
    result = _inv(
        session, cooke, operands=[WF, SPOT], max_change=[0.1, None], tolerances=THREE
    )
    assert result["nominal"][1] is None and result["nominal"][0] > 0
    assert [row["reason"] for row in result["rows"]] == [None] * 3


def test_a_nominal_without_a_focus_is_refused(session, cooke, monkeypatch):
    monkeypatch.setattr(RefocusCompensator, "_focus", lambda self, z: None)
    with pytest.raises(ValueError) as info:
        _inv(session, cooke, tolerances=THREE)
    assert _code(info) == "optic_refused"
    assert "the compensator found no focus" in str(info.value)


# --- STOP and the deadline ----------------------------------------------------------


class _Stop:
    """A token and a clock the test moves; ``how`` picks which one ``fire`` uses."""

    def __init__(self, monkeypatch, how):
        self.how = how
        self.token = _Token()
        self.now = 0.0
        self.fired = False
        monkeypatch.setattr(sess, "_new_cancel_token", lambda: self.token)
        monkeypatch.setattr(sess, "_ramp_clock", lambda: self.now)

    def fire(self):
        self.fired = True
        if self.how in ("cancelled", "both"):
            self.token.cancelled = True
        if self.how in ("max_seconds", "both"):
            self.now = 1e9

    @property
    def reason(self):
        return "cancelled" if self.how == "both" else self.how


def _count(monkeypatch, on_evaluation=None):
    """Count the runs, compensations and operand evaluations of a call."""
    seen = {"runs": 0, "in_run": 0, "evaluations": 0, "applied": 0}
    run, apply = InverseSensitivity.run, RefocusCompensator.apply

    def spy_run(self, **kwargs):
        seen["runs"] += 1
        seen["in_run"] = 0
        run(self, **kwargs)

    def spy_apply(self):
        seen["applied"] += 1
        return apply(self)

    def wrap(original):
        def metric(**kwargs):
            seen["evaluations"] += 1
            seen["in_run"] += 1
            if on_evaluation:
                on_evaluation(seen)
            return original(**kwargs)

        return metric

    monkeypatch.setattr(InverseSensitivity, "run", spy_run)
    monkeypatch.setattr(RefocusCompensator, "apply", spy_apply)
    _patch_operand(monkeypatch, "rms_wavefront", wrap)
    return seen


HOWS = ["cancelled", "max_seconds", "both"]


@pytest.mark.parametrize("how", HOWS)
def test_a_stop_inside_a_search_keeps_the_rows_before_it(
    session, cooke, monkeypatch, how
):
    plain = _inv(session, cooke, tolerances=THREE)
    stop = _Stop(monkeypatch, how)
    seen = _count(
        monkeypatch,
        lambda s: stop.fire() if (s["runs"], s["in_run"]) == (2, 3) else None,
    )
    result = _inv(session, cooke, tolerances=THREE)
    assert result["stop_reason"] == stop.reason
    assert seen["runs"] == 2 and seen["in_run"] == 3  # nothing after the stop
    assert result["rows"] == plain["rows"][:1]
    assert result["tolerances_covered"] == 1 and result["tolerances_total"] == 3
    assert result["tolerances"] == plain["tolerances"]
    assert result["nominal"] == plain["nominal"]


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("where", ["before", "after_compensating"])
def test_a_stop_in_the_nominal_gives_no_rows_and_a_null_nominal(
    session, cooke, monkeypatch, how, where
):
    stop = _Stop(monkeypatch, how)
    seen = _count(monkeypatch)
    evaluated = _count_evaluations(monkeypatch)
    if where == "before":
        build = tolerance._build

        def built(*args, **kwargs):
            out = build(*args, **kwargs)
            stop.fire()
            return out

        monkeypatch.setattr(tolerance, "_build", built)
    else:
        apply = RefocusCompensator.apply

        def applied(self):
            out = apply(self)
            stop.fire()
            return out

        monkeypatch.setattr(RefocusCompensator, "apply", applied)
    result = _inv(session, cooke, tolerances=THREE)
    assert stop.fired and result["stop_reason"] == stop.reason
    assert result["nominal"] is None and result["rows"] == []
    assert result["tolerances_covered"] == 0 and result["tolerances_total"] == 3
    assert evaluated == [] and seen["runs"] == 0
    assert seen["applied"] == (0 if where == "before" else 1)


@pytest.mark.parametrize("how", HOWS)
def test_a_trial_that_has_finished_counts(session, cooke, monkeypatch, how):
    # the ray-aiming comparison evaluates the operands after the run, so it would
    # be counted here and the stop would come in it, not in the search
    monkeypatch.setattr(sess, "_tolerance_aiming_warning", lambda *args: None)
    with monkeypatch.context() as patch:
        seen = _count(patch)
        _inv(session, cooke, tolerances=THREE[:1])
        first = seen["evaluations"]
    with monkeypatch.context() as patch:
        seen = _count(patch)
        plain = _inv(session, cooke, tolerances=THREE[:2])
        last = seen["evaluations"]
    for when, reason, rows in ((last, "done", 2), (first, None, 1)):
        with monkeypatch.context() as patch:
            stop = _Stop(patch, how)
            _count(
                patch,
                lambda s, at=when, stop=stop: (
                    stop.fire() if s["evaluations"] == at else None
                ),
            )
            result = _inv(session, cooke, tolerances=THREE[:2])
        assert stop.fired and result["stop_reason"] == (reason or stop.reason)
        assert result["rows"] == plain["rows"][:rows]


@pytest.mark.parametrize(
    ("reading", "reason"), [(5.5, "max_seconds"), (4.999, "done")]
)
def test_max_seconds_reaches_the_run(session, cooke, monkeypatch, reading, reason):
    stop = _Stop(monkeypatch, "max_seconds")

    def move(seen):
        if seen["evaluations"] == 3:
            stop.now = reading

    _count(monkeypatch, move)
    result = _inv(session, cooke, tolerances=THREE[:1], max_seconds=5)
    assert result["stop_reason"] == reason


def test_the_handle_and_the_elapsed_time_are_given(session, cooke, monkeypatch):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    assert handle != cooke
    stop = _Stop(monkeypatch, "max_seconds")
    stop.now = 100.0

    def move(seen):
        stop.now = 103.0

    _count(monkeypatch, move)
    result = _inv(session, handle, tolerances=THREE[:1])
    assert result["handle"] == handle
    assert result["run_time_s"] == 3.0


# --- the watch link and the lens ----------------------------------------------------


def test_one_run_is_announced(session, cooke, monkeypatch):
    log = _watch_log(session, monkeypatch)
    _inv(session, cooke, tolerances=THREE)
    assert log == [("tolerance_inverse", "start"), ("tolerance_inverse", "end")]


def test_a_stop_on_the_link_cancels_the_search(session, cooke, monkeypatch):
    seen = _count(
        monkeypatch,
        lambda s: session._watch.cancel_run() if s["evaluations"] == 4 else None,
    )
    result = _inv(session, cooke, tolerances=THREE)
    assert result["stop_reason"] == "cancelled" and seen["evaluations"] == 4
    assert not session._watch.is_active()


def test_the_lens_under_the_handle_is_unchanged(session, cooke):
    lens = session._get(cooke)
    before = json.dumps(lens.to_dict(), sort_keys=True, default=str)
    _inv(session, cooke, table={"thickness": 0.02, "radius": 0.05})
    assert session._get(cooke) is lens
    assert json.dumps(lens.to_dict(), sort_keys=True, default=str) == before


# --- refusals -----------------------------------------------------------------------

ONE = {"tolerances": THREE[:1]}


def _pair(minus, plus):
    return {"type": "radius", "surface": 1, "minus": minus, "plus": plus}


@pytest.mark.parametrize(
    ("code", "change"),
    [
        ("bad_input", {"max_change": None}),
        ("bad_input", {"max_change": 0.1}),
        ("bad_input", {"max_change": (0.1, 0.1)}),
        ("bad_input", {"max_change": [0.1]}),
        ("bad_input", {"max_change": [0.1, 0.1, 0.1]}),
        ("bad_input", {"max_change": [True, 0.1]}),
        ("bad_input", {"max_change": [0.1, "0.1"]}),
        ("bad_input", {"max_change": [math.nan, 0.1]}),
        ("bad_input", {"max_change": [0.1, math.inf]}),
        ("bad_input", {"max_change": [0.1, -math.inf]}),
        ("bad_input", {"max_change": [10**400, 0.1]}),
        ("bad_input", {"max_change": [None, None]}),
        ("out_of_range", {"max_change": [0, 0.1]}),
        ("out_of_range", {"max_change": [None, -0.1]}),
        ("bad_input", {"max_factor": "5"}),
        ("bad_input", {"max_factor": True}),
        ("bad_input", {"max_factor": None}),
        ("bad_input", {"max_factor": math.nan}),
        ("bad_input", {"max_factor": math.inf}),
        ("bad_input", {"max_factor": -math.inf}),
        ("out_of_range", {"max_factor": 1}),
        ("out_of_range", {"max_factor": 0.5}),
        ("out_of_range", {"max_factor": 100.5}),
        ("out_of_range", {"max_seconds": 0.5}),
        ("out_of_range", {"max_seconds": 301}),
        ("unknown_name", {"compensator": "focus"}),
        ("out_of_range", {"tolerances": [_pair(0.01, 0.02)]}),
        ("out_of_range", {"tolerances": [THREE[0], _pair(-0.02, -0.01)]}),
        ("out_of_range", {"table": {"radius": {"minus": 0.01, "plus": 0.02}}}),
        ("out_of_range", {"table": {"radius": {"minus": -0.02, "plus": -0.01}}}),
        ("bad_input", {"tolerances": None}),
        ("out_of_range", {"tolerances": []}),
        ("out_of_range", {"tolerances": THREE[:1] * 201}),
        ("out_of_range", {"table": {"index": 0.1}, "table_surfaces": [2]}),
        ("out_of_range", {"operands": [WF] * 21}),
    ],
)
def test_each_refusal_comes_before_a_ray(session, cooke, monkeypatch, code, change):
    traced = []
    log = _watch_log(session, monkeypatch)
    monkeypatch.setattr(Optic, "trace", lambda *a, **k: traced.append(1))
    for name in ("rms_wavefront", "rms_spot_size"):
        _patch_operand(
            monkeypatch, name, lambda original: lambda **k: traced.append(1) or 1.0
        )
    call = {"operands": [WF, SPOT], "max_change": [0.1, 0.1], **ONE, **change}
    with pytest.raises(ValueError) as info:
        session.tolerance_inverse(cooke, **call)
    assert _code(info) == code, str(info.value)
    assert traced == [] and log == [] and "Fix:" in str(info.value)


def test_a_lens_with_no_stop_is_refused(session):
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError) as info:
        _inv(session, handle, tolerances=THREE[:1])
    assert _code(info) == "no_stop"


def test_the_bounds_that_are_allowed(session, cooke, monkeypatch):
    stop = _Stop(monkeypatch, "cancelled")
    stop.token.cancelled = True
    result = _inv(
        session,
        cooke,
        operands=[WF] * 20,
        tolerances=[_pair(0.0, 0.02), _pair(-0.02, 0.0)],
        table={"thickness": {"minus": 0.0, "plus": 0.02}},
        max_factor=100,
    )
    assert result["max_factor"] == 100 and len(result["operands"]) == 20
    assert result["stop_reason"] == "cancelled" and result["tolerances_total"] == 7


# --- the server --------------------------------------------------------------------


def test_the_server_lists_the_tool_read_only(tmp_path):
    server = create_server(tmp_path)
    tools = asyncio.run(server.list_tools())
    (tool,) = [t for t in tools if t.name == "tolerance_inverse"]
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.open_world_hint is False
    assert tool.description == inspect.getdoc(DesignSession.tolerance_inverse)
    assert tool.input_schema["required"] == ["handle", "operands", "max_change"]
    assert "tolerance_inverse" in server.instructions
    asyncio.run(server.call_tool("load_lens", {"sample": "CookeTriplet"}))
    out = asyncio.run(
        server.call_tool(
            "tolerance_inverse",
            {
                "handle": "lens-1",
                "operands": [WF],
                "max_change": [0.1],
                "tolerances": THREE[:1],
                "max_factor": 2.5,
            },
        )
    )
    assert '"max_factor": 2.5' in out.content[0].text


# --- a start far too loose ----------------------------------------------------------


def _linear_in_radius(monkeypatch, shrinking=1000.0, growing=1000.0):
    """Operand 0 is 5 plus a slope, per side, times the change of radius 1."""
    home = {}

    def wrap(original):
        def metric(**kwargs):
            radius = _radius(kwargs["optic"], 1)
            delta = radius - home.setdefault("r", radius)
            return 5.0 + (shrinking if delta < 0 else growing) * delta

        return metric

    _patch_operand(monkeypatch, "rms_wavefront", wrap)


@pytest.mark.parametrize(
    ("minus", "plus", "far"),
    [
        (-10.0, 10.0, True),  # the limit is 1e-5 of both starts
        (-10.0, 1e-4, True),  # the minus side alone
        (-1e-4, 10.0, True),  # the plus side alone
        (0.0, 10.0, True),  # a 0 side starts from the other one
        (-0.5, 0.5, False),  # 2e-4 of the start
    ],
)
def test_a_limit_far_below_its_start_is_a_reason_not_a_number(
    session, cooke, monkeypatch, minus, plus, far
):
    _linear_in_radius(monkeypatch)
    result = _inv(
        session,
        cooke,
        max_change=[0.1],
        tolerances=[_pair(minus, plus)],
        compensator="none",
    )
    (row,) = result["rows"]
    if far:
        assert row["reason"] == FAR
        assert [row[key] for key in SIX] == [None] * 6
    else:
        assert row["reason"] is None
        assert row["inverse_minus"] == pytest.approx(-1e-4, rel=1e-3)
        assert row["inverse_plus"] == pytest.approx(1e-4, rel=1e-3)


@pytest.mark.parametrize(
    ("minus", "plus", "slopes"),
    [
        (0.0, 10.0, {"shrinking": 1000.0, "growing": 0.1}),
        (-10.0, 0.0, {"shrinking": 0.1, "growing": 1000.0}),
    ],
)
def test_only_the_zero_side_far_below_the_other_sides_size(
    session, cooke, monkeypatch, minus, plus, slopes
):
    # the given side crosses at a tenth of its start; the 0 side at 1e-5 of it
    _linear_in_radius(monkeypatch, **slopes)
    result = _inv(
        session,
        cooke,
        max_change=[0.1],
        tolerances=[_pair(minus, plus)],
        compensator="none",
    )
    (row,) = result["rows"]
    assert row["reason"] == FAR
    assert [row[key] for key in SIX] == [None] * 6


def test_a_small_side_is_judged_against_its_own_start(session, cooke, monkeypatch):
    # the minus limit is its own start of 1e-4, which is 1e-5 of the plus one
    _linear_in_radius(monkeypatch, shrinking=1000.0, growing=0.1)
    result = _inv(
        session,
        cooke,
        max_change=[0.1],
        tolerances=[_pair(-1e-4, 10.0)],
        compensator="none",
    )
    (row,) = result["rows"]
    assert row["reason"] is None
    assert row["inverse_minus"] == pytest.approx(-1e-4, rel=1e-3)
    assert row["inverse_plus"] == pytest.approx(1.0, rel=1e-3)
