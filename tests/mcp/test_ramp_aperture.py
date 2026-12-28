"""The ``ramp_aperture`` tool.

The mutations these catch: the optimized lens never taken back from the trial key, so
the handle keeps an un-optimized design; no halving after a failed step, the step
regrown after a pass, the ceiling read as the last accepted value, and the stop tested
as ``s <= min_step`` instead of ``s <``; no clamp, so a failed clipped attempt retries
the same value instead of bisecting the gap; a direction taken from the aperture size
instead of ``sign(target - current)``, and a clip that only works going up; a refusal
swallowed, and the trial key left behind; the budget not checked, the whole budget
handed to every step, refused attempts not counted, the precedence of the stop reasons,
the first attempt skipped by the budget, and ``max_seconds`` forwarded to the dry run
uncapped; a ramp that accepted nothing touching the session lens, and its readback and
warnings not coming from the right lens; a preflight skipped; and any lost argument
check, code or fix. The ``warnings`` and every number of the result and of the step rows
go through ``json.dumps(allow_nan=False)``.

Six more: a step's ``iterations`` coming back as the float ``_maybe_finite`` makes of
it; the handle storing each accepted step inside the loop, which a mid-ramp refusal or a
failing readback after an accepted step would survive; a snap tolerance removed, which
walks a ramp in tenths to one ulp under its target and needs a fourth attempt; a ``t0``
taken after the preflight, which leaves a slow dry run unbilled against ``max_seconds``;
an argument of ``operands``, ``floors``, ``default_merit`` or ``maxiter`` hardcoded into
the attempt call; and a subnormal ``step`` whose default minimum underflows to 0.0, so
the ramp runs on to ``max_steps`` instead of stopping at the ceiling.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json

import numpy as np
import pytest

import optiland.backend as be
from optiland.optimization.operand.lens import LensOperand

pytest.importorskip("mcp")

from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402
from optivibe_optiland.design import numpy_backend  # noqa: E402
from optivibe_optiland.design.verify import verify_system  # noqa: E402
from optivibe_optiland.refusals import FIX, Refusal  # noqa: E402
from optivibe_optiland.server import _MINUTES_NOTES, create_server  # noqa: E402
from optivibe_optiland.session import (  # noqa: E402
    _RAMP_KEY,
    DesignSession,
    _state,
)

import optivibe_optiland.session as sess  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

VARS = [{"type": "radius", "surface": 1}]
COOKE_VARS = [{"type": "radius", "surface": s} for s in range(1, 7)] + [
    {"type": "thickness", "surface": s} for s in range(1, 7)
]
SYSTEM_IMAGE_FNO = {
    "aperture_type": "imageFNO",
    "aperture_value": 5.0,
    "field_type": "angle",
    "fields": [0.0, 10.0],
    "wavelengths": [0.48, 0.55, 0.65],
    "primary_index": 1,
}
SYSTEM_FLOAT = dict(
    SYSTEM_IMAGE_FNO, aperture_type="float_by_stop_size", aperture_value=3.0
)


def _dumps(result):
    return json.dumps(result, allow_nan=False)


def _shape(lens):
    """A comparable snapshot of a lens: its own ``to_dict``, JSON-rendered."""
    return json.dumps(lens.to_dict(), sort_keys=True, default=str)


def _number(value):
    return float(np.ravel(be.to_numpy(value))[0])


def _radii(lens):
    return [_number(lens.surfaces[s].geometry.radius) for s in range(1, 7)]


def _aperture(lens):
    return lens.aperture.ap_type, _number(lens.aperture.value)


def _values(result):
    return [row["value"] for row in result["steps"]]


def _outcomes(result):
    return [row["outcome"] for row in result["steps"]]


def _assert_untouched(session, handle, before, original):
    assert _shape(session._get(handle)) == before
    assert session._get(handle) is original
    assert _RAMP_KEY not in session._lenses


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


# --- the scripted optimize ---------------------------------------------------


def _dry_result(ready=True, failing_gate=None, gates=None):
    """What a dry run answers, as far as the ramp reads it."""
    if gates is None:
        gates = [
            {"gate": "merit_finite", "status": "pass", "detail": None},
            {"gate": "variables_move_merit", "status": "pass", "detail": None},
            {"gate": "stop_free", "status": "pass", "detail": None},
        ]
    return {
        "handle": None,
        "ready": ready,
        "failing_gate": failing_gate,
        "gates": gates,
        "floors": None,
        "warnings": [],
        "readback": {},
    }


def _run_result(handle, verdict, **kwargs):
    """What a real run answers, as far as the ramp reads it."""
    return {
        "handle": handle,
        "verdict": verdict,
        "why": kwargs.get("why", f"stubbed {verdict}"),
        "merit_before": kwargs.get("merit_before", 4.0),
        "merit_after": kwargs.get("merit_after", 1.0),
        "gain_pct": None,
        "stop_reason": kwargs.get("stop_reason", "converged"),
        "budget_reached": False,
        "iterations": kwargs.get("iterations", 3),
        "run_time_s": 0.25,
        "optimizer_message": "stubbed run",
        "floors": None,
        "warnings": kwargs.get("warnings", []),
        "restored": verdict != "pass",
        "readback": {},
    }


class _Steps:
    """A ``_ramp_clock`` stand-in: a reading ``step`` seconds after the last."""

    def __init__(self, step=0.0):
        self.step = step
        self.value = 0.0

    def __call__(self):
        reading = self.value
        self.value += self.step
        return reading


class _Jumps:
    """A ``_ramp_clock`` stand-in the scripted attempts move forward by hand."""

    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value


def _keyed(mapping):
    """Key ``mapping`` by its aperture values, rounded off the float noise."""
    return {round(float(k), 9): v for k, v in dict(mapping or {}).items()}


class _FakeOptimize:
    """A stand-in for ``DesignSession.optimize``, keyed by the trial aperture.

    ``verdicts`` maps an aperture value to ``"pass"`` (anything else, and
    anything unlisted, is a ``"fail"``); ``refusals`` maps one to the text of
    the ``ValueError`` to raise there, and ``refuse_all`` raises that text at
    every value. A pass leaves a design of its own under the trial key, with
    surface 1's radius bumped, so a ramp that kept the trial it sent instead of
    what optimize stored can be told apart. ``warnings`` maps an aperture
    value to the warnings list that attempt answers with, and ``merits`` to its
    two merits. ``clock`` with a non-zero ``jump`` moves the ramp's clock on
    every attempt, and ``dry_jump`` moves it on the preflight's dry run alone.
    """

    def __init__(
        self,
        session,
        verdicts=(),
        refusals=(),
        *,
        dry=None,
        refuse_all=None,
        warnings=None,
        merits=None,
        clock=None,
        jump=0.0,
        dry_jump=0.0,
    ):
        self.session = session
        self.verdicts = _keyed(verdicts)
        self.refusals = _keyed(refusals)
        self.dry = _dry_result() if dry is None else dry
        self.refuse_all = refuse_all
        self.warnings = _keyed(warnings)
        self.merits = _keyed(merits)
        self.clock = clock
        self.jump = jump
        self.dry_jump = dry_jump
        self.calls = []
        self.budgets = []
        self.stored = {}

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("dry_run"):
            if self.clock is not None and self.dry_jump:
                self.clock.value += self.dry_jump
            return self.dry
        assert kwargs["handle"] == _RAMP_KEY, kwargs["handle"]
        assert _RAMP_KEY in self.session._lenses, "the ramp must store the trial"
        self.budgets.append(kwargs["max_seconds"])
        trial = self.session._lenses[_RAMP_KEY]
        value = round(_number(trial.aperture.value), 9)
        if self.refuse_all is not None:
            raise ValueError(self.refuse_all)
        if value in self.refusals:
            raise ValueError(self.refusals[value])
        verdict = "pass" if self.verdicts.get(value) == "pass" else "fail"
        if verdict == "pass":
            stored = copy.deepcopy(trial)
            geometry = stored.surfaces[1].geometry
            geometry.radius = _number(geometry.radius) + 1.0
            self.session._lenses[_RAMP_KEY] = stored
            self.stored[value] = _radii(stored)
        if self.clock is not None:
            self.clock.value += self.jump
        before, after = self.merits.get(value, (4.0, 1.0))
        return _run_result(
            kwargs["handle"],
            verdict,
            warnings=self.warnings.get(value, []),
            merit_before=before,
            merit_after=after,
        )


def _install(session, monkeypatch, fake):
    """Put ``fake`` in place of ``DesignSession.optimize``, and return it."""
    monkeypatch.setattr(DesignSession, "optimize", fake)
    return fake


def _ramp(session, handle, **kwargs):
    """Call the tool with the scripted defaults every scripted test wants."""
    kwargs.setdefault("variables", VARS)
    kwargs.setdefault("max_seconds", 120)
    return session.ramp_aperture(handle, **kwargs)


# --- a real ramp, with no stub anywhere --------------------------------------


def test_a_real_ramp_walks_the_epd_to_the_target_and_keeps_the_last_step(
    session, cooke,
):
    # The radii and the back focus only. With every thickness free and no bounds
    # the path turned on the last digits of the start: on some machines the try
    # at 15 ended on a negative edge and the ramp halved its step.
    variables = [row for row in COOKE_VARS if row["type"] == "radius"]
    variables.append({"type": "thickness", "surface": 6})
    result = session.ramp_aperture(
        cooke,
        15.0,
        variables,
        default_merit={"kind": "spot"},
        step=1.25,
        max_seconds=120,
    )
    _dumps(result)
    assert result["aperture_type"] == "EPD"
    assert result["start_value"] == pytest.approx(10.0)
    assert result["target"] == pytest.approx(15.0)
    assert result["final_value"] == pytest.approx(15.0)
    assert result["reached_target"] is True
    assert result["stop_reason"] == "target"
    assert result["ceiling"] is None
    assert _values(result) == pytest.approx([11.25, 12.5, 13.75, 15.0])
    assert _outcomes(result) == ["accepted"] * 4
    assert result["steps"][0]["merit_after"] is not None
    # optimize's own int, not the float _maybe_finite gives: a count stays an int
    assert type(result["steps"][0]["iterations"]) is int
    assert _aperture(session._get(cooke)) == ("EPD", pytest.approx(15.0))
    assert _RAMP_KEY not in session._lenses
    # every element and space of the kept lens has an edge at its own beam
    lens = copy.deepcopy(session._get(cooke))
    lens.updater.update_paraxial()
    for gap in range(1, 6):
        assert _number(LensOperand.edge_thickness(lens, gap)) > 0, gap
    # and at the sizes of the beam that fills the stop, which verify_system judges
    with numpy_backend():
        report = verify_system(session._get(cooke))
    assert report.verdict == "pass", report.why
    assert not any(w.startswith("real_aiming") for w in report.warnings)


def test_a_real_ramp_in_coarse_steps_ends_at_a_ceiling_below_the_target(
    session, cooke
):
    # the steps below are those of paraxial aiming
    session._get(cooke).ray_tracer.set_aiming("paraxial")
    result = session.ramp_aperture(
        cooke,
        15.0,
        COOKE_VARS,
        default_merit={"kind": "spot"},
        step=2.5,
        max_seconds=120,
    )
    _dumps(result)
    # mutation: the steps are not the ones measured. With the edge floors at the
    # beam heights of each step's start, a try that ends on a negative edge
    # is rejected; heights kept from 10 mm accepted the first try at 15. The try
    # at 13.75 is rejected too: its first element has an edge of +0.13 mm at
    # the paraxial beam's size and -0.33 mm at that of the beam filling the stop
    assert _values(result) == pytest.approx(
        [12.5, 15.0, 13.75, 13.125, 12.8125, 12.65625]
    )
    assert _outcomes(result) == ["accepted"] + ["rejected"] * 5
    assert all("surfaces 1-2" in row["why"] for row in result["steps"][1:])
    assert result["final_value"] == pytest.approx(12.5)
    assert result["reached_target"] is False
    assert result["stop_reason"] == "ceiling"
    assert result["ceiling"] == pytest.approx(12.65625)
    with numpy_backend():
        report = verify_system(session._get(cooke))
    assert report.verdict == "pass", report.why


def test_the_stored_lens_is_the_one_optimize_left_under_the_key(
    session, cooke, monkeypatch
):
    """About which lens the ramp stores, so with paraxial aiming: real aiming makes
    the same ramp about three times as long.

    Mutation: accepted = trial, so the handle keeps the un-optimized design.
    """
    session._get(cooke).ray_tracer.set_aiming("paraxial")
    real = DesignSession.optimize
    left = {}

    def spy(self, *args, **kwargs):
        result = real(self, *args, **kwargs)
        if kwargs.get("handle") == _RAMP_KEY and result["verdict"] == "pass":
            lens = self._lenses[_RAMP_KEY]
            left[_number(lens.aperture.value)] = _radii(lens)
        return result

    monkeypatch.setattr(DesignSession, "optimize", spy)
    before = _radii(session._get(cooke))
    result = session.ramp_aperture(
        cooke,
        15.0,
        COOKE_VARS,
        default_merit={"kind": "spot"},
        step=1.25,
        max_seconds=120,
    )
    _dumps(result)
    assert result["stop_reason"] == "target"
    stored = _radii(session._get(cooke))
    assert stored == left[15.0]
    assert stored != before


# --- the scripted verdicts step, halve and stop ------------------------------


def test_a_failed_step_halves_the_step_and_stops_at_the_ceiling(
    session, cooke, monkeypatch
):
    fake = _install(
        session, monkeypatch, _FakeOptimize(session, {14.0: "pass", 16.0: "pass"})
    )
    result = _ramp(session, cooke, target=20.0, step=4, min_step=1)
    _dumps(result)
    # mutations: no halving; the step regrown after a pass
    assert _values(result) == [14.0, 18.0, 16.0, 18.0, 17.0]
    assert _outcomes(result) == [
        "accepted",
        "rejected",
        "accepted",
        "rejected",
        "rejected",
    ]
    assert result["stop_reason"] == "ceiling"
    # mutation: ceiling = the last accepted value
    assert result["ceiling"] == 17.0
    assert result["final_value"] == 16.0
    assert result["reached_target"] is False
    assert len(fake.calls) == 6  # the dry run and five attempts
    assert fake.calls[0]["dry_run"] is True


def test_the_handle_holds_the_last_accepted_aperture(
    session, cooke, monkeypatch
):
    fake = _install(
        session, monkeypatch, _FakeOptimize(session, {14.0: "pass", 16.0: "pass"})
    )
    result = _ramp(session, cooke, target=20.0, step=4, min_step=1)
    _dumps(result)
    lens = session._get(cooke)
    # mutation: the lens is stored only when the target is reached
    assert _number(lens.aperture.value) == 16.0
    # the design is the one optimize left under the key, not the trial sent in
    assert _radii(lens) == fake.stored[16.0]


def test_an_accepted_step_reports_iterations_as_an_int(session, cooke, monkeypatch):
    _install(session, monkeypatch, _FakeOptimize(session, {12.5: "pass", 15.0: "pass"}))
    result = _ramp(session, cooke, target=15.0, step=2.5)
    _dumps(result)
    assert _outcomes(result) == ["accepted", "accepted"]
    for row in result["steps"]:
        # mutation: the row goes through _maybe_finite, which makes 3 into 3.0
        assert type(row["iterations"]) is int
        assert row["iterations"] == 3


# --- a step is never larger than the distance left to go ---------------------


def test_a_step_bigger_than_the_gap_is_clipped_and_bisected(
    session, cooke, monkeypatch
):
    _install(session, monkeypatch, _FakeOptimize(session, {10.5: "pass"}))
    result = _ramp(session, cooke, target=11.0, step=4, min_step=0.25)
    _dumps(result)
    # mutation: no clip and no clamp, so 14 is tried and 11 retried forever
    assert _values(result)[:2] == [11.0, 10.5]
    assert _values(result) == [11.0, 10.5, 11.0, 10.75]
    assert result["stop_reason"] == "ceiling"
    assert result["ceiling"] == 10.75
    assert result["final_value"] == 10.5


# --- the direction comes from the target alone -------------------------------


def test_an_image_fno_ramp_walks_down_to_its_target(session, cooke, monkeypatch):
    session.set_system(cooke, **SYSTEM_IMAGE_FNO)
    _install(session, monkeypatch, _FakeOptimize(session, {4.0: "pass", 3.0: "pass"}))
    result = _ramp(session, cooke, target=3.0, step=1)
    _dumps(result)
    # mutation: a smaller F/# read as a smaller aperture, so nothing is tried
    assert _values(result) == [4.0, 3.0]
    assert result["aperture_type"] == "imageFNO"
    assert result["stop_reason"] == "target"
    assert _number(session._get(cooke).aperture.value) == 3.0


def test_an_image_fno_ramp_snaps_the_last_step_to_the_target(
    session, cooke, monkeypatch
):
    session.set_system(cooke, **SYSTEM_IMAGE_FNO)
    _install(session, monkeypatch, _FakeOptimize(session, {4.0: "pass", 3.5: "pass"}))
    result = _ramp(session, cooke, target=3.5, step=1)
    _dumps(result)
    # mutation: the clip and the snap applied only when walking up
    assert _values(result) == [4.0, 3.5]
    assert result["reached_target"] is True
    assert _number(session._get(cooke).aperture.value) == 3.5


def test_a_ramp_in_tenths_snaps_the_last_step_to_the_target(
    session, cooke, monkeypatch
):
    _install(
        session,
        monkeypatch,
        _FakeOptimize(session, {10.1: "pass", 10.2: "pass", 10.3: "pass"}),
    )
    result = _ramp(session, cooke, target=10.3, step=0.1)
    _dumps(result)
    # mutation: the snap tolerance removed, so 10.2 + 0.1 — one ulp under
    # 10.3 — is taken as a step and a fourth attempt walks to 10.3
    assert _values(result) == [10.1, 10.2, 10.3]
    assert len(result["steps"]) == 3
    assert result["steps"][-1]["value"] == 10.3
    assert result["stop_reason"] == "target"
    assert result["reached_target"] is True
    assert result["final_value"] == 10.3
    assert _number(session._get(cooke).aperture.value) == 10.3


# --- what a step does with what optimize raises ------------------------------


def test_a_refused_step_is_recorded_and_halves_the_step(
    session, cooke, monkeypatch
):
    text = "[optic_refused] x"
    fake = _install(
        session,
        monkeypatch,
        _FakeOptimize(session, {11.25: "pass", 11.875: "pass"}, {12.5: text}),
    )
    result = _ramp(session, cooke, target=15.0, step=2.5, min_step=0.5)
    _dumps(result)
    assert _values(result) == [12.5, 11.25, 12.5, 11.875, 12.5]
    assert _outcomes(result) == [
        "refused",
        "accepted",
        "refused",
        "accepted",
        "refused",
    ]
    row = result["steps"][0]
    assert row["why"] == text
    assert row["merit_before"] is None
    assert row["merit_after"] is None
    assert row["iterations"] is None
    assert row["stop_reason"] is None
    assert result["stop_reason"] == "ceiling"
    assert result["ceiling"] == 12.5
    assert result["final_value"] == 11.875
    assert len(fake.calls) == 6


def test_any_other_refusal_from_optimize_aborts_the_ramp(
    session, cooke, monkeypatch
):
    original = session._get(cooke)
    before = _shape(original)
    _install(session, monkeypatch, _FakeOptimize(session, {}, {12.5: "[bad_input] y"}))
    with pytest.raises(ValueError) as info:
        _ramp(session, cooke, target=15.0, step=2.5)
    # mutation: the refusal swallowed as a rejected step
    assert str(info.value) == "[bad_input] y"
    _assert_untouched(session, cooke, before, original)


def test_a_refusal_after_an_accepted_step_leaves_the_handle_alone(
    session, cooke, monkeypatch
):
    original = session._get(cooke)
    before = _shape(original)
    before_state = _state(original)
    _install(
        session,
        monkeypatch,
        _FakeOptimize(session, {12.5: "pass"}, {15.0: "[bad_input] y"}),
    )
    with pytest.raises(ValueError) as info:
        _ramp(session, cooke, target=15.0, step=2.5)
    # mutation: the handle stores each accepted step inside the loop, so the
    # second attempt's refusal no longer finds the original lens there
    assert str(info.value) == "[bad_input] y"
    _assert_untouched(session, cooke, before, original)
    assert _state(session._get(cooke)) == before_state


def test_a_readback_that_fails_after_an_accepted_step_leaves_the_handle_alone(
    session, cooke, monkeypatch
):
    original = session._get(cooke)
    before = _shape(original)

    def broken_state(lens):
        raise RuntimeError("no readback")

    _install(session, monkeypatch, _FakeOptimize(session, {12.5: "pass", 15.0: "pass"}))
    monkeypatch.setattr(sess, "_state", broken_state)
    with pytest.raises(ValueError) as info:
        _ramp(session, cooke, target=15.0, step=2.5)
    text = str(info.value)
    # mutation: stored inside the loop, so an accepted step survives the abort
    assert text.startswith("[optic_refused] "), text
    assert "the ramp result could not be read back" in text
    assert "no readback" in text
    _assert_untouched(session, cooke, before, original)


def test_the_trial_key_never_survives_a_call(session, cooke, monkeypatch):
    _install(session, monkeypatch, _FakeOptimize(session, {12.5: "pass", 15.0: "pass"}))
    result = _ramp(session, cooke, target=15.0, step=2.5)
    _dumps(result)
    # mutation: the key popped only when optimize raises
    assert _RAMP_KEY not in session._lenses
    assert list(session._lenses) == [cooke]


# --- the caps, the budget and the precedence ---------------------------------


def test_max_steps_caps_the_attempts(session, cooke, monkeypatch):
    fake = _install(session, monkeypatch, _FakeOptimize(session))
    result = _ramp(session, cooke, target=15.0, step=2.5, min_step=0.05, max_steps=2)
    _dumps(result)
    assert len(fake.calls) == 3  # the dry run and two attempts
    assert _values(result) == [12.5, 11.25]
    assert result["stop_reason"] == "max_steps"
    assert result["reached_target"] is False


def test_the_time_budget_stops_the_ramp_after_the_first_attempt(
    session, cooke, monkeypatch
):
    clock = _Jumps()
    fake = _install(
        session,
        monkeypatch,
        _FakeOptimize(session, {}, clock=clock, jump=200.0),
    )
    monkeypatch.setattr(sess, "_ramp_clock", clock)
    result = _ramp(session, cooke, target=30.0, step=1, min_step=0.05, max_seconds=120)
    _dumps(result)
    assert len(fake.budgets) == 1
    assert result["stop_reason"] == "time_budget"
    assert result["run_time_s"] == pytest.approx(200.0)


def test_a_slow_preflight_eats_the_budget_before_the_second_attempt(
    session, cooke, monkeypatch
):
    clock = _Jumps()
    fake = _install(
        session,
        monkeypatch,
        _FakeOptimize(session, {}, clock=clock, dry_jump=200.0),
    )
    monkeypatch.setattr(sess, "_ramp_clock", clock)
    result = _ramp(session, cooke, target=30.0, step=1, min_step=0.05, max_seconds=120)
    _dumps(result)
    # mutation: t0 taken after the preflight, so its 200 s are never billed
    # and the ramp keeps stepping past the budget
    assert len(fake.budgets) == 1
    assert fake.budgets == [1]  # the first attempt still gets optimize's 1 s
    assert fake.calls[0]["dry_run"] is True
    assert result["stop_reason"] == "time_budget"
    assert result["run_time_s"] == pytest.approx(200.0)


def test_one_attempt_never_gets_more_than_optimize_own_cap(
    session, cooke, monkeypatch
):
    clock = _Jumps()
    fake = _install(
        session,
        monkeypatch,
        _FakeOptimize(session, {}, clock=clock, jump=250.0),
    )
    monkeypatch.setattr(sess, "_ramp_clock", clock)
    result = _ramp(session, cooke, target=30.0, step=1, min_step=0.05, max_seconds=500)
    _dumps(result)
    # mutations: the full budget given each step; no 300 cap on one attempt
    assert fake.budgets == [300, 250]
    assert result["stop_reason"] == "time_budget"
    assert len(fake.calls) == 3


def test_refused_attempts_count_toward_max_steps(session, cooke, monkeypatch):
    fake = _install(
        session,
        monkeypatch,
        _FakeOptimize(session, {}, refuse_all="[optic_refused] n"),
    )
    result = _ramp(session, cooke, target=20.0, step=1, min_step=1e-9, max_steps=3)
    _dumps(result)
    # mutation: a refused attempt not counted, so a fourth attempt runs
    assert len(fake.budgets) == 3
    assert _outcomes(result) == ["refused", "refused", "refused"]
    assert result["steps"][0]["why"] == "[optic_refused] n"
    assert result["stop_reason"] == "max_steps"


def test_the_last_allowed_attempt_reaching_the_target_stops_with_target(
    session, cooke, monkeypatch
):
    _install(session, monkeypatch, _FakeOptimize(session, {12.5: "pass"}))
    result = _ramp(session, cooke, target=12.5, step=2.5, max_steps=1)
    _dumps(result)
    assert result["stop_reason"] == "target"
    assert result["reached_target"] is True


def test_the_last_allowed_attempt_failing_stops_with_the_ceiling(
    session, cooke, monkeypatch
):
    _install(session, monkeypatch, _FakeOptimize(session))
    result = _ramp(session, cooke, target=12.5, step=2.5, min_step=2, max_steps=1)
    _dumps(result)
    assert result["stop_reason"] == "ceiling"
    assert result["ceiling"] == 12.5
    assert result["reached_target"] is False


def test_the_first_attempt_always_runs_even_on_a_one_second_budget(
    session, cooke, monkeypatch
):
    clock = _Steps(step=0.6)
    fake = _install(session, monkeypatch, _FakeOptimize(session))
    monkeypatch.setattr(sess, "_ramp_clock", clock)
    result = _ramp(session, cooke, target=30.0, step=1, min_step=0.05, max_seconds=1)
    _dumps(result)
    # mutation: the budget checked before the first attempt, so it runs none
    assert len(fake.budgets) == 1
    # the first attempt keeps at least the 1 second optimize itself demands
    assert fake.budgets == [1]
    assert result["stop_reason"] == "time_budget"


def test_the_preflight_dry_run_gets_optimize_own_cap(session, cooke, monkeypatch):
    # no stub for the dry run: an uncapped max_seconds would be refused
    real = DesignSession.optimize
    seen = []

    def spy(self, *args, **kwargs):
        if kwargs.get("dry_run"):
            seen.append(kwargs["max_seconds"])
        return real(self, *args, **kwargs)

    monkeypatch.setattr(DesignSession, "optimize", spy)
    result = session.ramp_aperture(
        cooke,
        12.5,
        VARS,
        default_merit={"kind": "spot"},
        step=2.5,
        max_steps=1,
        max_seconds=500,
        maxiter=5,
    )
    _dumps(result)
    assert seen == [300]
    assert result["stop_reason"] in {"target", "ceiling", "max_steps", "time_budget"}


def test_every_call_gets_the_pass_through_arguments_unchanged(
    session, cooke, monkeypatch
):
    operands = [{"name": "center_thickness", "surface_number": 1, "target": 0.0}]
    merit = {"kind": "wavefront", "rings": 4, "weight": 2.0}
    floors = {"min_edge_glass": 0.3}
    fake = _install(session, monkeypatch, _FakeOptimize(session, {12.5: "pass"}))
    result = _ramp(
        session,
        cooke,
        target=15.0,
        step=2.5,
        min_step=1.3,
        operands=operands,
        default_merit=merit,
        floors=floors,
        maxiter=7,
    )
    _dumps(result)
    # the accepted 12.5, then a 15.0 that halves below min_step
    assert _outcomes(result) == ["accepted", "rejected"]
    assert len(fake.calls) == 3  # the dry run and two attempts
    for call in fake.calls:
        # mutation: an operand, floor, merit or maxiter default hardcoded in
        # the loop's call instead of forwarded as it came
        assert call["variables"] is VARS
        assert call["operands"] is operands
        assert call["default_merit"] is merit
        assert call["floors"] is floors
        assert call["maxiter"] == 7
    assert fake.calls[0]["handle"] == cooke
    assert fake.calls[0]["dry_run"] is True
    assert [call["handle"] for call in fake.calls[1:]] == [_RAMP_KEY, _RAMP_KEY]
    assert all("dry_run" not in call for call in fake.calls[1:])


# --- a ramp that accepts nothing ---------------------------------------------


def test_a_ramp_that_accepts_nothing_leaves_the_lens_untouched(
    session, cooke, monkeypatch
):
    original = session._get(cooke)
    before = _shape(original)
    _install(session, monkeypatch, _FakeOptimize(session))
    result = _ramp(session, cooke, target=15.0, step=2.5, min_step=1)
    _dumps(result)
    assert _outcomes(result) == ["rejected", "rejected"]
    assert result["stop_reason"] == "ceiling"
    assert result["ceiling"] == 11.25
    assert result["final_value"] == 10.0
    assert result["warnings"] == []
    _assert_untouched(session, cooke, before, original)
    assert result["readback"] == _state(session._get(cooke))


def test_the_warnings_of_the_last_accepted_step_are_reported(
    session, cooke, monkeypatch
):
    # the stand-in's changed radius moves the color too; not what is tested here
    monkeypatch.setattr(sess, "_color_growth_warning", lambda *a: None)
    _install(
        session,
        monkeypatch,
        _FakeOptimize(
            session, {12.5: "pass", 15.0: "pass"}, warnings={12.5: ["a"], 15.0: ["b"]}
        ),
    )
    result = _ramp(
        session,
        cooke,
        target=15.0,
        step=2.5,
        operands=[{"name": "f2", "target": 50.0}],
    )
    _dumps(result)
    assert _outcomes(result) == ["accepted", "accepted"]
    assert result["warnings"] == ["b"]


def test_the_warnings_of_the_last_accepted_step_survive_a_later_failure(
    session, cooke, monkeypatch
):
    # the stand-in's changed radius moves the color too; not what is tested here
    monkeypatch.setattr(sess, "_color_growth_warning", lambda *a: None)
    _install(
        session,
        monkeypatch,
        _FakeOptimize(session, {12.5: "pass"}, warnings={12.5: ["a"], 15.0: ["b"]}),
    )
    result = _ramp(
        session,
        cooke,
        target=15.0,
        step=2.5,
        min_step=1.3,
        operands=[{"name": "f2", "target": 50.0}],
    )
    _dumps(result)
    # the last accepted attempt's warnings, not the last attempt's
    assert _outcomes(result) == ["accepted", "rejected"]
    assert result["warnings"] == ["a"]


# --- the preflight gate ------------------------------------------------------


def test_a_preflight_gate_that_fails_stops_the_ramp_before_any_step(
    session, cooke, monkeypatch
):
    original = session._get(cooke)
    before = _shape(original)
    dry = _dry_result(
        ready=False,
        failing_gate="variables_move_merit",
        gates=[
            {"gate": "merit_finite", "status": "pass", "detail": None},
            {
                "gate": "variables_move_merit",
                "status": "fail",
                "detail": "every column is zero",
            },
        ],
    )
    fake = _install(
        session, monkeypatch, _FakeOptimize(session, {12.5: "pass"}, dry=dry)
    )
    with pytest.raises(ValueError) as info:
        _ramp(session, cooke, target=15.0, step=2.5)
    text = str(info.value)
    # mutation: the preflight skipped and the ramp walks anyway
    assert text.startswith("[optic_refused] "), text
    assert "variables_move_merit" in text
    assert "every column is zero" in text
    assert "run optimize with dry_run=True and fix what the failing gate names" in text
    assert [call.get("dry_run") for call in fake.calls] == [True]
    _assert_untouched(session, cooke, before, original)


# --- the refusals, each with its own code ------------------------------------


@pytest.mark.parametrize(
    ("args", "code", "message"),
    [
        ({"target": True}, "bad_input", "~target must be a number, got True."),
        ({"target": "x"}, "bad_input", "~target must be a number, got 'x'."),
        ({"target": 0}, "out_of_range", "~target must be greater than 0, got 0."),
        ({"target": -1}, "out_of_range", "~target must be greater than 0, got -1."),
        ({"target": float("inf")}, "out_of_range", "~target must be finite"),
        ({"target": float("nan")}, "out_of_range", "~target must be finite"),
        ({"target": 15.0, "step": 0}, "out_of_range", "~step must be greater than 0"),
        ({"target": 15.0, "step": "x"}, "bad_input", "~step must be a number"),
        ({"target": 15.0, "step": True}, "bad_input", "~step must be a number"),
        ({"target": 15.0, "min_step": "x"}, "bad_input", "~min_step must be a number"),
        ({"target": None}, "bad_input", "~target must be a number"),
        ({"target": 15.0, "min_step": 0}, "out_of_range", "~got 0.0."),
        ({"target": 15.0, "min_step": -1}, "out_of_range", "~got -1.0."),
        ({"target": 15.0, "max_steps": 0}, "out_of_range", "~got 0."),
        ({"target": 15.0, "max_steps": 51}, "out_of_range", "~got 51."),
        ({"target": 15.0, "max_steps": 2.0}, "bad_input", "~must be an integer"),
        ({"target": 15.0, "max_seconds": 0.5}, "out_of_range", "~got 0.5."),
        ({"target": 15.0, "max_seconds": 601}, "out_of_range", "~got 601."),
    ],
)
def test_a_ramp_argument_out_of_range_refuses_with_its_code(
    session, cooke, monkeypatch, args, code, message
):
    original = session._get(cooke)
    before = _shape(original)
    fake = _install(session, monkeypatch, _FakeOptimize(session))
    with pytest.raises(ValueError) as info:
        _ramp(session, cooke, **args)
    text = str(info.value)
    assert text.startswith(f"[{code}] "), text
    assert message[1:] in text, text
    assert f"Fix: {FIX[Refusal(code)]}" in text, text
    assert fake.calls == []
    _assert_untouched(session, cooke, before, original)


def test_min_step_bigger_than_the_step_refuses_with_both_values(
    session, cooke, monkeypatch
):
    original = session._get(cooke)
    before = _shape(original)
    _install(session, monkeypatch, _FakeOptimize(session))
    with pytest.raises(ValueError) as info:
        _ramp(session, cooke, target=15.0, step=2.5, min_step=5)
    assert str(info.value) == (
        "[out_of_range] min_step must be greater than 0 and at most step "
        f"(2.5), got 5.0. Fix: {FIX[Refusal.OUT_OF_RANGE]}"
    )
    _assert_untouched(session, cooke, before, original)


def test_a_target_the_aperture_already_holds_is_refused_as_no_effect(
    session, cooke, monkeypatch
):
    original = session._get(cooke)
    before = _shape(original)
    fake = _install(session, monkeypatch, _FakeOptimize(session))
    with pytest.raises(ValueError) as info:
        _ramp(session, cooke, target=10.0, step=2.5)
    assert str(info.value) == (
        "[no_effect] the aperture already holds 10.0, which is where the ramp "
        f"would walk to. Fix: {FIX[Refusal.NO_EFFECT]}"
    )
    # the tolerance, not only the exact equality: 1e-13 off a 10 mm EPD
    with pytest.raises(ValueError) as info:
        _ramp(session, cooke, target=10.0 + 1e-13, step=2.5)
    assert str(info.value).startswith("[no_effect] "), str(info.value)
    assert fake.calls == []
    _assert_untouched(session, cooke, before, original)


def test_a_missing_step_walks_a_quarter_of_the_gap(session, cooke, monkeypatch):
    _install(session, monkeypatch, _FakeOptimize(session))
    result = _ramp(session, cooke, target=18.0)
    _dumps(result)
    # step null = (18 - 10)/4 = 2, min_step null = 2/16 = 0.125: five tries
    assert _values(result) == [12.0, 11.0, 10.5, 10.25, 10.125]
    assert result["stop_reason"] == "ceiling"
    assert result["ceiling"] == 10.125
    assert result["final_value"] == 10.0


def test_an_aperture_the_ramp_cannot_move_is_refused(session, cooke, monkeypatch):
    session.set_system(cooke, **SYSTEM_FLOAT)
    original = session._get(cooke)
    before = _shape(original)
    fake = _install(session, monkeypatch, _FakeOptimize(session))
    with pytest.raises(ValueError) as info:
        _ramp(session, cooke, target=2.0, step=1)
    text = str(info.value)
    assert text.startswith("[unsupported_system] "), text
    assert "float_by_stop_size" in text
    assert "it needs EPD, imageFNO or objectNA." in text
    assert "set an EPD, imageFNO or objectNA aperture with set_system first" in text
    assert fake.calls == []
    _assert_untouched(session, cooke, before, original)


def test_an_aperture_value_that_cannot_be_ramped_is_refused(session, cooke):
    lens = session._get(cooke)
    with numpy_backend():
        # Optiland's factory takes any number here; the ramp is what refuses it
        lens.set_aperture("EPD", float("inf"))
    original = session._get(cooke)
    before = _shape(original)
    with pytest.raises(ValueError) as info:
        _ramp(session, cooke, target=15.0, step=2.5)
    text = str(info.value)
    assert text.startswith("[optic_refused] "), text
    assert "the lens's aperture value Infinity cannot be ramped" in text
    assert "set a finite aperture with set_system" in text
    assert _shape(session._get(cooke)) == before
    assert _RAMP_KEY not in session._lenses


# --- the edges around those refusals -----------------------------------------


def test_a_pass_through_refusal_from_the_preflight_surfaces_unchanged(
    session, cooke
):
    # no stub: variables, operands, default_merit, floors and maxiter stay
    # optimize's own to refuse, and their text comes through unchanged
    original = session._get(cooke)
    before = _shape(original)
    with pytest.raises(ValueError) as info:
        session.ramp_aperture(cooke, 15.0, [], step=2.5)
    text = str(info.value)
    assert text.startswith("[out_of_range] "), text
    assert "variables must be a list of 1 to 60 dicts" in text
    _assert_untouched(session, cooke, before, original)


def test_a_lens_that_optimize_cannot_read_is_refused_first(session, monkeypatch):
    handle = session.new_lens()["handle"]
    session.set_system(handle, **SYSTEM_IMAGE_FNO)
    original = session._get(handle)
    before = _shape(original)
    fake = _install(session, monkeypatch, _FakeOptimize(session))
    with pytest.raises(ValueError) as info:
        _ramp(session, handle, target=3.0, step=1)
    # mutation: the system check skipped, so the ramp starts on a blind lens
    assert str(info.value).startswith("[no_stop] "), str(info.value)
    assert fake.calls == []
    _assert_untouched(session, handle, before, original)


def test_a_far_target_walks_until_max_steps_without_an_overflow(
    session, cooke, monkeypatch
):
    _install(session, monkeypatch, _FakeOptimize(session))
    result = _ramp(session, cooke, target=1000.0, step=1, max_steps=3)
    _dumps(result)
    # every failure halves, so the walk is 11, 10.5, 10.25 and not 11, 12, 13
    assert _values(result) == [11.0, 10.5, 10.25]
    assert result["stop_reason"] == "max_steps"
    assert result["final_value"] == 10.0
    assert result["target"] == 1000.0


def test_the_two_ends_of_the_argument_ranges_are_accepted(
    session, cooke, monkeypatch
):
    _install(session, monkeypatch, _FakeOptimize(session))
    result = _ramp(
        session, cooke, target=15.0, step=2.5, min_step=2.5, max_steps=50, max_seconds=600
    )
    _dumps(result)
    # a step equal to min_step is in range, and one failure halves below it
    assert _values(result) == [12.5]
    assert result["stop_reason"] == "ceiling"


def test_a_subnormal_step_stops_at_the_ceiling_before_max_steps(
    session, cooke, monkeypatch
):
    fake = _install(session, monkeypatch, _FakeOptimize(session))
    result = _ramp(session, cooke, target=15.0, step=1e-323, max_steps=6)
    _dumps(result)
    # mutation: smallest = size / 16 underflows to 0.0, so size < smallest is
    # never true and the ramp steps on to max_steps instead of the ceiling
    assert _outcomes(result) == ["rejected"]
    assert len(fake.budgets) == 1
    assert result["stop_reason"] == "ceiling"
    # the subnormal never moves a 10 mm EPD, so the one try was the start value
    assert _values(result) == [10.0]
    assert result["ceiling"] == 10.0
    assert result["final_value"] == 10.0
    assert result["reached_target"] is False


# --- every number the result carries is JSON-safe ----------------------------


def test_a_non_finite_merit_comes_back_as_null_and_still_serializes(
    session, cooke, monkeypatch
):
    _install(
        session,
        monkeypatch,
        _FakeOptimize(
            session,
            {12.5: "pass", 15.0: "pass"},
            merits={15.0: (float("nan"), float("inf"))},
        ),
    )
    result = _ramp(session, cooke, target=15.0, step=2.5)
    # mutation: a raw nan or inf handed back, which a strict dumps rejects
    assert result["steps"][1]["merit_before"] is None
    assert result["steps"][1]["merit_after"] is None
    _dumps(result)


def test_the_tool_is_registered_with_optimize_annotations(tmp_path):
    tools = asyncio.run(create_server(tmp_path).list_tools())
    (tool,) = [t for t in tools if t.name == "ramp_aperture"]
    note = tool.annotations
    assert (
        note.read_only_hint,
        note.destructive_hint,
        note.idempotent_hint,
        note.open_world_hint,
    ) == (False, True, False, False)
    said = inspect.getdoc(DesignSession.ramp_aperture)
    assert tool.description == f"{said}\n\n{_MINUTES_NOTES['ramp_aperture']}"
    assert "Next:" not in tool.description


def test_a_refusal_over_mcp_reaches_the_client_as_a_tool_error(tmp_path):
    server = create_server(tmp_path)
    with pytest.raises(ToolError) as info:
        asyncio.run(
            server.call_tool(
                "ramp_aperture",
                {"handle": "lens-9", "target": 5.0, "variables": VARS},
            )
        )
    assert "[unknown_handle]" in str(info.value)


# --- the snap tolerance, the default minimum step and the readback -----------


def test_the_snap_tolerance_grows_with_the_size_of_the_target(
    session, cooke, monkeypatch
):
    # mutation: the tolerance without max(1.0, abs(goal)). The first step ends
    # 5e-10 short of 1000, inside 1e-12 * 1000 and outside 1e-12
    _install(session, monkeypatch, _FakeOptimize(session, {1000.0: "pass"}))
    result = _ramp(session, cooke, target=1000.0, step=990.0 - 5e-10)
    _dumps(result)
    assert _values(result) == [1000.0]
    assert result["final_value"] == 1000.0


def test_a_ramp_downward_snaps_the_last_step_to_the_target(session, cooke, monkeypatch):
    # mutation: snapping only upward, so 9.8 - 0.1, one ulp over 9.7, is taken
    # as a step and a fourth attempt walks to 9.7
    _install(
        session,
        monkeypatch,
        _FakeOptimize(session, {9.9: "pass", 9.8: "pass", 9.7: "pass"}),
    )
    result = _ramp(session, cooke, target=9.7, step=0.1)
    _dumps(result)
    assert _values(result) == [9.9, 9.8, 9.7]
    assert result["final_value"] == 9.7
    assert result["stop_reason"] == "target"


def test_a_tiny_step_halves_by_its_own_default_minimum(session, cooke, monkeypatch):
    # mutation: the default min_step a larger constant, 1e-6. A sixteenth of
    # the step allows four halvings before the ceiling
    _install(session, monkeypatch, _FakeOptimize(session))
    result = _ramp(session, cooke, target=15.0, step=1e-6)
    _dumps(result)
    assert _outcomes(result) == ["rejected"] * 5
    assert result["stop_reason"] == "ceiling"


def test_the_readback_of_a_ramp_that_moved_is_of_the_kept_lens(
    session, cooke, monkeypatch
):
    # mutation: _state(original) whether or not the ramp moved
    start = _state(session._get(cooke))
    _install(session, monkeypatch, _FakeOptimize(session, {12.5: "pass", 15.0: "pass"}))
    result = _ramp(session, cooke, target=15.0, step=2.5)
    _dumps(result)
    assert result["readback"] == _state(session._get(cooke))
    assert result["readback"] != start
