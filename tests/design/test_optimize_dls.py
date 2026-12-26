"""The dls optimizer, its clock and its vocabulary.

The mutations these catch: ``should_stop`` comparing with ``>`` in place of
``>=``; a budget hardcoded to 1.0; ``minimize`` called without ``stop=``;
``maxiter=`` dropped; the status-0 mapping broken; ``max_seconds`` accepted on
an optimizer that cannot honour it; ``method_choice`` accepted with ``"dls"``;
the clock bound as a default argument, so a patched module ``time`` cannot
reach it; the legacy optimizers losing their outcome defaults, which
``tests/design/test_design_optimize.py`` pins unchanged; and a
``stop_reason`` table that maps a status wrong, reports ``time_budget`` for a
clock that never fired, or raises on a missing, bool or odd status.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import optiland.backend as be
from optiland.optimization import OptimizationProblem
from optiland.samples.objectives import CookeTriplet

pytestmark = pytest.mark.usefixtures("numpy_entry")

import optivibe_optiland.design.optimize as opt  # noqa: E402
from optivibe_optiland.design.optimize import (  # noqa: E402
    _WallClock,
    optimize_and_verify,
)


class _Steps:
    """A clock that hands out a reading ``step`` seconds after the last one."""

    def __init__(self, step=10.0):
        self.step = step
        self.value = 0.0

    def __call__(self):
        reading = self.value
        self.value += self.step
        return reading


class _FakeTime:
    """A stand-in for this module's ``time``, advancing on every read."""

    def __init__(self, step=10.0):
        self.clock = _Steps(step)
        self.reads = 0

    def monotonic(self):
        self.reads += 1
        return self.clock()


class _FakeResult:
    """What ``minimize`` answers, as far as the glue reads it."""

    def __init__(self, status=1, nit=1, message="fake dls", success=True):
        self.status = status
        self.nit = nit
        self.message = message
        self.success = success


def _lens():
    """A Cooke triplet pushed off its optimum, so its first step is accepted."""
    lens = CookeTriplet()
    lens.updater.set_radius(
        float(be.to_numpy(lens.surfaces[1].geometry.radius)) * 1.15, 1
    )
    return lens


def _problem(lens, radius_surfaces=(1, 2, 3, 5, 6), thickness_surfaces=()):
    problem = OptimizationProblem()
    for k in radius_surfaces:
        problem.add_variable(lens, "radius", surface_number=k)
    for k in thickness_surfaces:
        problem.add_variable(lens, "thickness", surface_number=k)
    for hy in (0.0, 1.0):
        problem.add_operand(
            operand_type="rms_spot_size",
            target=0,
            weight=1,
            input_data={
                "optic": lens,
                "surface_number": -1,
                "Hx": 0,
                "Hy": hy,
                "num_rays": 5,
                "wavelength": 0.55,
                "distribution": "hexapolar",
            },
        )
    return problem


# --- the wall-clock criterion itself -----------------------------------------


def test_wall_clock_fires_at_the_budget_and_not_before_it():
    reads = iter([0.0, 2.4, 2.5])  # the first read is the construction
    clock = _WallClock(2.5, clock=lambda: next(reads))
    assert clock.should_stop(None) == (False, None)
    assert clock.fired is False
    assert clock.should_stop(None) == (True, "time budget")
    assert clock.fired is True


def test_wall_clock_reads_the_module_clock_at_construction(monkeypatch):
    fake = _FakeTime(step=7.0)
    monkeypatch.setattr(opt, "time", fake)
    clock = _WallClock(1.0)
    assert clock.start == 0.0  # read from the patched module's clock, not the OS
    assert fake.reads == 1
    assert clock.should_stop(None) == (True, "time budget")
    assert clock.fired is True


def test_stop_reason_maps_the_budget_ahead_of_the_evaluation_cap():
    assert opt._dls_stop_reason(None, _FakeResult(status=0)) == "max_iter"
    assert opt._dls_stop_reason(None, _FakeResult(status=1)) == "converged"
    clock = _WallClock(1.0, clock=_Steps(step=0.0))
    clock.fired = True
    assert opt._dls_stop_reason(clock, _FakeResult(status=0)) == "time_budget"


# --- the dls run --------------------------------------------------------------


def test_dls_run_stops_when_the_budget_is_spent(monkeypatch):
    monkeypatch.setattr(opt, "time", _FakeTime(step=10.0))
    lens = _lens()
    outcome = optimize_and_verify(_problem(lens), lens, "dls", max_seconds=5)
    assert outcome.verdict == "pass", outcome.why
    assert outcome.budget_reached is True
    assert outcome.stop_reason == "time_budget"
    assert outcome.iterations is not None and outcome.iterations >= 1
    assert outcome.run_time_s is not None


def test_dls_run_without_a_budget_never_reports_one(monkeypatch):
    monkeypatch.setattr(opt, "time", _FakeTime(step=10.0))
    lens = _lens()
    outcome = optimize_and_verify(
        _problem(lens), lens, "dls", max_seconds=None, maxiter=40
    )
    assert outcome.budget_reached is False
    assert outcome.stop_reason in ("max_iter", "converged")


def test_maxiter_ends_the_run_as_the_evaluation_cap():
    lens = _lens()
    # Four variables and two evaluations: Optiland cannot finish one Jacobian.
    outcome = optimize_and_verify(
        _problem(lens, radius_surfaces=(1, 2, 3, 5)), lens, "dls", maxiter=2
    )
    assert outcome.stop_reason == "max_iter"
    assert outcome.budget_reached is False
    assert outcome.iterations is not None


def test_the_budget_reaches_minimize_as_stop_and_the_arguments_as_given(monkeypatch):
    seen = {}

    def fake_minimize(problem, method, **kwargs):
        seen["method"] = method
        seen["kwargs"] = kwargs
        return _FakeResult(status=1, nit=3)

    monkeypatch.setattr(opt, "minimize", fake_minimize)
    lens = _lens()
    outcome = optimize_and_verify(
        _problem(lens), lens, "dls", max_seconds=5, maxiter=9
    )
    assert seen["method"] == "dls"
    assert isinstance(seen["kwargs"].get("stop"), _WallClock)
    assert seen["kwargs"].get("disp") is False
    assert seen["kwargs"].get("maxiter") == 9
    assert "tol" not in seen["kwargs"]  # Optiland keeps its own default
    assert outcome.iterations == 3
    assert outcome.stop_reason == "converged"


def test_tol_is_passed_only_when_given(monkeypatch):
    seen = {}

    def fake_minimize(problem, method, **kwargs):
        seen.update(kwargs)
        return _FakeResult()

    monkeypatch.setattr(opt, "minimize", fake_minimize)
    lens = _lens()
    optimize_and_verify(_problem(lens), lens, "dls", tol=1e-9)
    assert seen["tol"] == 1e-9


def test_a_raising_dls_run_keeps_the_clock_it_was_given(monkeypatch):
    seen = {}

    def boom(problem, method, **kwargs):
        seen["stop"] = kwargs.get("stop")  # the criterion was built before the call
        raise RuntimeError("solver blew up")

    monkeypatch.setattr(opt, "minimize", boom)
    lens = _lens()
    outcome = optimize_and_verify(_problem(lens), lens, "dls", max_seconds=5)
    assert isinstance(seen["stop"], _WallClock)
    assert outcome.verdict == "fail"
    assert "RuntimeError" in outcome.why
    assert outcome.stop_reason is None
    assert outcome.iterations is None
    assert outcome.run_time_s is not None
    assert outcome.budget_reached is False


def test_a_raise_after_the_run_keeps_the_run_it_reported(monkeypatch):
    # when the post-run sum_squared raises, the outcome keeps the
    # run_time_s, stop_reason and iterations of the completed minimize
    monkeypatch.setattr(opt, "time", _FakeTime(step=10.0))

    def fake_minimize(problem, method, **kwargs):
        return _FakeResult(status=0, nit=7)

    calls = {"n": 0}
    real_sum = OptimizationProblem.sum_squared

    def flaky(self):
        calls["n"] += 1
        if calls["n"] >= 2:  # the start is read; the recompute after fails
            raise RuntimeError("post-run evaluation blew up")
        return real_sum(self)

    monkeypatch.setattr(opt, "minimize", fake_minimize)
    monkeypatch.setattr(OptimizationProblem, "sum_squared", flaky)
    lens = _lens()
    outcome = optimize_and_verify(_problem(lens), lens, "dls", max_seconds=5)
    assert outcome.verdict == "fail"
    assert "RuntimeError" in outcome.why
    assert outcome.merit_after is None
    assert outcome.stop_reason == "max_iter"
    assert outcome.iterations == 7
    assert outcome.run_time_s == 20.0  # not extended by the failed recompute
    assert outcome.budget_reached is False


# --- the argument rules -------------------------------------------------------


@pytest.mark.parametrize(
    "bad", [True, False, 0, 0.0, -1, -0.5, float("inf"), float("nan"), "5", [5]]
)
def test_an_unusable_budget_is_an_error(bad):
    lens = _lens()
    with pytest.raises(ValueError, match="max_seconds"):
        optimize_and_verify(_problem(lens), lens, "dls", max_seconds=bad)


def test_numpy_real_scalars_are_usable_budgets():
    # any numbers.Real is a real number, NumPy scalars included;
    # a bool still is not
    assert opt._check_max_seconds(np.int64(5)) == 5.0
    assert opt._check_max_seconds(np.float32(2.5)) == 2.5
    assert opt._check_max_seconds(np.float64(0.25)) == 0.25
    with pytest.raises(ValueError, match="max_seconds"):
        opt._check_max_seconds(True)
    with pytest.raises(ValueError, match="max_seconds"):
        opt._check_max_seconds(np.float64(float("nan")))


def test_a_budget_needs_the_dls_optimizer():
    lens = _lens()
    with pytest.raises(ValueError, match="max_seconds only applies"):
        optimize_and_verify(_problem(lens), lens, "least_squares", max_seconds=1)
    with pytest.raises(ValueError, match="max_seconds only applies"):
        optimize_and_verify(_problem(lens), lens, "generic", max_seconds=1)


def test_method_choice_is_refused_with_dls():
    lens = _lens()
    with pytest.raises(ValueError, match="method_choice"):
        optimize_and_verify(_problem(lens), lens, "dls", method_choice="trf")


def test_an_unknown_optimizer_is_still_an_error():
    lens = _lens()
    with pytest.raises(ValueError, match="unknown optimizer"):
        optimize_and_verify(_problem(lens), lens, "dlsx")


# --- the legacy paths are unchanged -------------------------------------------


def test_legacy_optimizers_leave_the_new_fields_at_their_defaults(monkeypatch):
    class Fake:
        def __init__(self, problem):
            self.problem = problem

        def optimize(self, **kwargs):
            return _FakeResult()

    monkeypatch.setattr(opt, "LeastSquares", Fake)
    lens = _lens()
    outcome = optimize_and_verify(_problem(lens), lens, maxiter=5)
    assert outcome.stop_reason is None
    assert outcome.budget_reached is False
    assert outcome.iterations is None
    assert outcome.run_time_s is None


def test_the_outcome_defaults_need_no_arguments():
    outcome = opt.OptimizeOutcome("pass", "why", 1.0, 0.5, True, "msg", ())
    assert (outcome.stop_reason, outcome.budget_reached) == (None, False)
    assert (outcome.iterations, outcome.run_time_s) == (None, None)


# --- the stop_reason vocabulary -----------------------------------------------


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (0, "max_iter"),
        (1, "converged"),
        (2, "converged"),
        (3, "converged"),
        (4, "converged"),
        (-2, "stopped"),
        (-3, "no_progress"),
        (-4, "stopped"),
        (-5, "infeasible"),
        (99, "stopped"),
        (None, "stopped"),
        (True, "stopped"),
        (False, "stopped"),
        ("1", "stopped"),
        ([1, 2], "stopped"),
    ],
)
def test_the_stop_reason_follows_the_result_status(monkeypatch, status, expected):
    """Each status, with no clock: the table of stop reasons."""

    def fake_minimize(problem, method, **kwargs):
        return _FakeResult(status=status, nit=2)

    monkeypatch.setattr(opt, "minimize", fake_minimize)
    lens = _lens()
    outcome = optimize_and_verify(_problem(lens), lens, "dls")
    assert outcome.verdict == "pass", outcome.why
    assert outcome.stop_reason == expected


@pytest.mark.parametrize(
    ("status", "expected"),
    [(-2, "stopped"), (-3, "no_progress"), (-4, "stopped")],
)
def test_stop_reason_needs_the_clock_to_have_actually_fired(
    monkeypatch, status, expected
):
    """A clock that exists but never fired does not make it ``time_budget``."""
    seen = {}

    def fake_minimize(problem, method, **kwargs):
        seen["stop"] = kwargs.get("stop")
        return _FakeResult(status=status, nit=1)

    monkeypatch.setattr(opt, "minimize", fake_minimize)
    lens = _lens()
    outcome = optimize_and_verify(_problem(lens), lens, "dls", max_seconds=5)
    assert isinstance(seen["stop"], _WallClock)  # mutation: time_budget on any clock
    assert seen["stop"].fired is False
    assert outcome.stop_reason == expected
    assert outcome.budget_reached is False


@pytest.mark.parametrize("status", [-2, -3, -4])
def test_a_fired_clock_outranks_the_status_table(monkeypatch, status):
    monkeypatch.setattr(opt, "time", _FakeTime(step=10.0))

    def fake_minimize(problem, method, **kwargs):
        kwargs["stop"].should_stop(None)  # the fake clock is already past 5 s
        return _FakeResult(status=status, nit=1)

    monkeypatch.setattr(opt, "minimize", fake_minimize)
    lens = _lens()
    outcome = optimize_and_verify(_problem(lens), lens, "dls", max_seconds=5)
    assert outcome.stop_reason == "time_budget"
    assert outcome.budget_reached is True


def test_stop_reason_survives_an_absent_or_odd_status():
    # mutation: int(getattr(result, "status", 1)) raises on None and reads a
    # bool as 1; a missing, null, bool or unlisted status says "stopped"
    assert opt._dls_stop_reason(None, SimpleNamespace()) == "stopped"
    assert opt._dls_stop_reason(None, SimpleNamespace(status=None)) == "stopped"
    assert opt._dls_stop_reason(None, _FakeResult(status=True)) == "stopped"
    assert opt._dls_stop_reason(None, _FakeResult(status=np.bool_(True))) == "stopped"
    assert opt._dls_stop_reason(None, _FakeResult(status="1")) == "stopped"
    assert opt._dls_stop_reason(None, _FakeResult(status=np.int64(0))) == "max_iter"
