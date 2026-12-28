"""What the tools say and keep when STOP ends a run inside a step.

STOP is pressed by the session's own token: before the run, at a step, or at a
counted evaluation after a step. Each test names the mutation it catches.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mcp")

from optiland.optimization import CancelToken, OptimizationProblem  # noqa: E402

from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design import optimize as opt  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_watch_events import (  # noqa: E402
    ONE_RADIUS,
    RMS,
    _await,
    _linked,
    _only,
    _perturbed,
    _wire,
)
from test_zoom import _zoom  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SPOT = {"kind": "spot"}
RADIUS_1 = {"type": "radius", "surface": 1}
GAP_2 = {"type": "thickness", "surface": 2, "min": 1.0, "max": 40.0}
TWO_RADII = [*ONE_RADIUS, {"type": "radius", "surface": 2}]
NO_STEP = "run_stopped: the run was stopped with no step accepted. Tell the user."
AS_IT_WAS = NO_STEP + " The lens is as it was."
AT_APERTURE = "stopped with no step accepted at this aperture"


def _at_step(number: int) -> str:
    return (
        f"run_stopped: the run was stopped; the last accepted step is step {number}, "
        "and any work after it was discarded. Tell the user."
    )


def _stopping(monkeypatch, *, run=1, step=0, evaluation=None, cancelled=False):
    """Give the session a token of the test's own, and press it in a run.

    STOP is pressed in the ``run``-th call of ``minimize``: at its ``step``-th
    accepted step, or at the ``evaluation``-th call of ``update_optics`` that
    follows that step (the start, for step 0). ``cancelled`` presses it at once.

    Returns:
        The token, what each step of that run held, and its problem.
    """
    token = CancelToken()
    if cancelled:
        token.cancel()
    monkeypatch.setattr(ses, "_new_cancel_token", lambda: token)
    seen = SimpleNamespace(token=token, runs=0, steps=[], problem=None, at=None)
    calls = [0]
    real_minimize = opt.minimize
    real_update = OptimizationProblem.update_optics
    real_step = ses._StepObserver.on_step

    def minimize(problem, method, **kwargs):
        seen.runs += 1
        if seen.runs == run:
            seen.problem = problem
            calls[0] = 0
            seen.at = 0
        else:
            seen.at = None
        try:
            return real_minimize(problem, method, **kwargs)
        finally:
            seen.at = None

    def update_optics(self):
        if seen.at == step and evaluation is not None:
            calls[0] += 1
            if calls[0] == evaluation:
                token.cancel()
        real_update(self)

    def on_step(self, state):
        real_step(self, state)
        if seen.at is not None:
            seen.at = state.iteration
            seen.steps.append(
                [float(np.ravel(v.value)[0]) for v in seen.problem.variables]
            )
            if state.iteration == step and evaluation is None:
                token.cancel()

    monkeypatch.setattr(opt, "minimize", minimize)
    monkeypatch.setattr(OptimizationProblem, "update_optics", update_optics)
    monkeypatch.setattr(ses._StepObserver, "on_step", on_step)
    return seen


def _stopped_warnings(answer) -> list[str]:
    return [w for w in answer["warnings"] if w.startswith("run_stopped")]


def _plain_run(session, **kwargs):
    handle = _perturbed(session)
    return session.optimize(handle, ONE_RADIUS, [RMS], floors=None, **kwargs)


def _zoom_run(session, **kwargs):
    handle = _zoom(session)
    return session.optimize(
        handle, [RADIUS_1], default_merit=SPOT, floors=None, **kwargs
    )


# --- the warning ---------------------------------------------------------------


@pytest.mark.parametrize("run", [_plain_run, _zoom_run], ids=["plain", "zoom"])
@pytest.mark.parametrize("steps", [0, 1, 2])
def test_a_stopped_run_says_at_which_step(tmp_path, monkeypatch, run, steps):
    """Mutations: no warning; the two texts swapped; the zoom says nothing."""
    seen = _stopping(monkeypatch, step=steps, cancelled=steps == 0)
    answer = run(DesignSession(tmp_path))
    assert answer["stop_reason"] == "cancelled"
    assert answer["iterations"] == steps
    assert len(seen.steps) == steps
    expected = _at_step(steps) if steps else AS_IT_WAS
    assert _stopped_warnings(answer) == [expected]
    outcome_s = [w for w in answer["warnings"] if w.startswith("stop_frozen")]
    assert outcome_s, "no warning of the outcome to stand in front of"
    at = answer["warnings"].index(expected)
    assert at < answer["warnings"].index(outcome_s[0])


def test_a_bound_optiland_moved_the_start_to_is_not_called_as_it_was(
    tmp_path, monkeypatch
):
    """Mutation: "as it was" is said of every run with no step."""
    token = CancelToken()
    monkeypatch.setattr(ses, "_new_cancel_token", lambda: token)
    monkeypatch.setattr(
        ses._StepObserver, "on_end", lambda self, state, result: token.cancel()
    )
    session = DesignSession(tmp_path)
    handle = _perturbed(session)
    bounded = [{**ONE_RADIUS[0], "min": 26.0}]
    answer = session.optimize(handle, bounded, [RMS], floors=None, maxiter=1)
    assert answer["stop_reason"] == "cancelled" and answer["iterations"] == 0
    assert _stopped_warnings(answer) == [NO_STEP]


def test_no_warning_for_a_budget(tmp_path, monkeypatch):
    """Mutation: the warning speaks for every run."""
    ticks = itertools.count(0, 10)
    monkeypatch.setattr(opt, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    answer = _plain_run(DesignSession(tmp_path), max_seconds=5)
    assert answer["stop_reason"] == "time_budget"
    assert _stopped_warnings(answer) == []


def test_no_warning_for_a_converged_run(tmp_path):
    """Mutation: the warning speaks for every run."""
    answer = _plain_run(DesignSession(tmp_path), maxiter=100000)
    assert answer["stop_reason"] == "converged"
    assert _stopped_warnings(answer) == []


# --- a zoom --------------------------------------------------------------------


def test_every_position_of_a_stopped_zoom_is_at_the_step(tmp_path, monkeypatch):
    """Mutation: only the variables of position 0 are written back."""
    seen = _stopping(monkeypatch, step=1, evaluation=4)
    session = DesignSession(tmp_path)
    handle = _zoom(session)
    answer = session.optimize(
        handle, [RADIUS_1, GAP_2], default_merit=SPOT, floors=None
    )
    assert answer["stop_reason"] == "cancelled" and answer["iterations"] == 1
    assert answer["verdict"] == "pass", answer["why"]
    values = [float(np.ravel(v.value)[0]) for v in seen.problem.variables]
    assert len(values) == 4  # the radius, and the gap of each position
    assert values == pytest.approx(seen.steps[-1], rel=1e-12, abs=0)


# --- what the window is told -----------------------------------------------------


def test_the_window_is_told_check_and_end_after_a_stop_inside_a_step(
    tmp_path, monkeypatch
):
    """Mutation: the observers are not told the end."""
    session, viewer = _linked(tmp_path)
    try:
        _stopping(monkeypatch, step=1, evaluation=2)
        answer = _plain_run(session)
        assert answer["stop_reason"] == "cancelled" and answer["iterations"] == 1
        events = _await(viewer, "optimize")
        kinds = [
            event["state"] if event["event"] == "run" else event["event"]
            for event in events
            if event["event"] in ("run", "step")
        ]
        assert kinds == ["start", "step", "check", "end"]
    finally:
        session.close()
        viewer.close()


# --- a ramp ----------------------------------------------------------------------


def _ramp(session, handle, target=13.0, **kwargs):
    return session.ramp_aperture(
        handle,
        target,
        TWO_RADII,
        default_merit=SPOT,
        floors=None,
        step=1.0,
        max_seconds=300,
        **kwargs,
    )


def _first_step_of_a_ramp(tmp_path) -> str:
    """The lens a ramp of one step from the same start keeps."""
    session = DesignSession(tmp_path)
    handle = _perturbed(session)
    assert _ramp(session, handle, max_steps=1)["steps"][0]["outcome"] == "accepted"
    return _wire(session._get(handle))


@pytest.mark.parametrize("target", [13.0, 12.0], ids=["on_the_way", "the_target"])
def test_a_ramp_does_not_take_an_aperture_no_step_was_made_at(
    tmp_path, monkeypatch, target
):
    """Mutation: an attempt with no step is taken when it verifies."""
    kept = _first_step_of_a_ramp(tmp_path)
    session, viewer = _linked(tmp_path)
    try:
        _stopping(monkeypatch, run=2, evaluation=3)
        handle = _perturbed(session)
        result = _ramp(session, handle, target)
        assert [s["outcome"] for s in result["steps"]] == ["accepted", "rejected"]
        row = result["steps"][1]
        assert row["why"] == AT_APERTURE
        assert row["iterations"] == 0 and row["stop_reason"] == "cancelled"
        assert result["stop_reason"] == "cancelled"
        assert result["reached_target"] is False
        assert result["final_value"] == pytest.approx(11.0)
        assert _wire(session._get(handle)) == kept
        assert _stopped_warnings(result) == []
        events = _await(viewer, "ramp_aperture")
        assert [run["state"] for run in _only(events, "run")] == ["start", "end"]
    finally:
        session.close()
        viewer.close()


def test_a_ramp_stopped_at_its_first_aperture_keeps_its_lens(tmp_path, monkeypatch):
    """Mutation: an attempt with no step is taken when it verifies."""
    _stopping(monkeypatch, run=1, evaluation=3)
    session = DesignSession(tmp_path)
    handle = _perturbed(session)
    before = _wire(session._get(handle))
    result = _ramp(session, handle)
    assert [s["outcome"] for s in result["steps"]] == ["rejected"]
    assert result["steps"][0]["why"] == AT_APERTURE
    assert result["stop_reason"] == "cancelled"
    assert result["final_value"] == result["start_value"]
    assert _wire(session._get(handle)) == before
    assert _stopped_warnings(result) == []


def test_an_attempt_that_failed_by_itself_keeps_its_own_why(tmp_path, monkeypatch):
    """Mutation: every attempt with no step gets the stop's ``why``."""
    seen = _stopping(monkeypatch, run=1, evaluation=3)
    real = opt.verify_system

    def verify(lens, **kwargs):
        if seen.token.cancelled:
            return SimpleNamespace(verdict="fail", why="no", warnings=(), checks=())
        return real(lens, **kwargs)

    monkeypatch.setattr(opt, "verify_system", verify)
    session = DesignSession(tmp_path)
    result = _ramp(session, _perturbed(session))
    (row,) = result["steps"]
    assert row["outcome"] == "rejected"
    assert "does not verify" in row["why"]
    assert result["stop_reason"] == "cancelled"


def test_a_ramp_takes_an_aperture_stopped_after_a_step(tmp_path, monkeypatch):
    """Mutations: every stopped attempt is rejected; a ramp warns run_stopped."""
    _stopping(monkeypatch, run=2, step=1, evaluation=2)
    session = DesignSession(tmp_path)
    result = _ramp(session, _perturbed(session))
    assert [s["outcome"] for s in result["steps"]] == ["accepted", "accepted"]
    assert result["steps"][1]["iterations"] == 1
    assert _stopped_warnings(result) == []
    assert result["stop_reason"] == "cancelled"
    assert result["final_value"] == pytest.approx(12.0)


# --- the texts -------------------------------------------------------------------


@pytest.mark.parametrize("name", ["optimize", "ramp_aperture"])
def test_the_tools_say_where_a_stop_ends_the_run(name):
    """Mutation: a description still says nothing of the next evaluation."""
    text = " ".join(getattr(DesignSession, name).__doc__.split())
    assert "next evaluation" in text
    assert "run_stopped" in text
    if name == "ramp_aperture":
        assert "no step was made is not kept" in text
