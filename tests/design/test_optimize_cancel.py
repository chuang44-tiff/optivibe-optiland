"""Tests of the cancel half of ``optimize_and_verify``.

The mutations these catch: ``cancel_token`` or ``observers`` accepted on an
optimizer that cannot honour them; either taken positionally, where a later
argument would silently become one of them; the token never reaching
``minimize``, so a pressed STOP runs the optimization to convergence; the
clock consulted before the token, so a budget that fires on the same step
hides the STOP; and a cancelled run kept unconditionally, so a design that got
worse stands under the handle.
"""

from __future__ import annotations

import inspect

import pytest

import optiland.backend as be
from optiland.optimization import CancelToken, OptimizationProblem
from optiland.samples.objectives import CookeTriplet

pytestmark = pytest.mark.usefixtures("numpy_entry")

import optivibe_optiland.design.optimize as opt  # noqa: E402
from optivibe_optiland.design.optimize import (  # noqa: E402
    _WallClock,
    _dls_stop_reason,
    optimize_and_verify,
)


class _FakeResult:
    """What ``minimize`` answers, as far as the glue reads it."""

    def __init__(self, status=1, nit=1, message="fake dls", success=True):
        """Carry the four fields the outcome is built from."""
        self.status = status
        self.nit = nit
        self.message = message
        self.success = success


class _Steps:
    """A clock that hands out a reading ``step`` seconds after the last one."""

    def __init__(self, step=10.0):
        """Take the jump each read makes."""
        self.step = step
        self.value = 0.0

    def __call__(self):
        """Read the clock and move it on."""
        reading = self.value
        self.value += self.step
        return reading


class _FakeTime:
    """A stand-in for this module's ``time``, advancing on every read."""

    def __init__(self, step=10.0):
        """Take the jump each read makes."""
        self.clock = _Steps(step)

    def monotonic(self):
        """Read the fake clock."""
        return self.clock()


class _Observer:
    """An observer that only counts what Optiland tells it."""

    def __init__(self):
        """Start with nothing seen."""
        self.starts = 0
        self.steps = 0
        self.ends = 0

    def on_start(self, state):
        """Note the start."""
        self.starts += 1

    def on_step(self, state):
        """Note one accepted step."""
        self.steps += 1

    def on_end(self, state, result):
        """Note the end."""
        self.ends += 1


def _merits(monkeypatch, values):
    """Hand ``sum_squared`` the readings in ``values``, then keep the last one.

    The two merits the glue compares are both ``problem.sum_squared()`` (the
    one it takes before the run and the one it takes after), so a test that
    wants a better or a worse run says so here rather than bending the lens
    into a configuration Optiland cannot trace: a hand-pushed radius can reach
    total internal reflection, and a hand-written merit keeps the comparison
    about the verdict instead of about the optics.
    """
    readings = list(values)

    def sum_squared(self):
        """Give the next reading; the last one repeats."""
        value = readings.pop(0) if len(readings) > 1 else readings[0]
        return be.array(value)

    monkeypatch.setattr(OptimizationProblem, "sum_squared", sum_squared)


def _lens():
    """A Cooke triplet pushed off its optimum, so its first step is accepted."""
    lens = CookeTriplet()
    lens.updater.set_radius(
        float(be.to_numpy(lens.surfaces[1].geometry.radius)) * 1.15, 1
    )
    return lens


def _problem(lens, radius_surfaces=(1,)):
    """A one-variable problem on ``lens``, with two fields to judge it by."""
    problem = OptimizationProblem()
    for number in radius_surfaces:
        problem.add_variable(lens, "radius", surface_number=number)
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


# --- the two new arguments ----------------------------------------------------


def test_the_two_new_arguments_are_keyword_only():
    """A positional ``True`` may never quietly become someone's token."""
    signature = inspect.signature(optimize_and_verify)
    assert list(signature.parameters)[:3] == ["problem", "lens", "optimizer"]
    keyword_only = {
        name
        for name, parameter in signature.parameters.items()
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY
    }
    assert {"cancel_token", "observers"} <= keyword_only
    lens = _lens()
    with pytest.raises(TypeError):
        optimize_and_verify(_problem(lens), lens, "dls", None, None, None, None, True)


@pytest.mark.parametrize("optimizer", ["least_squares", "generic"])
def test_a_cancel_token_on_an_optimizer_that_cannot_honour_it_is_refused(optimizer):
    lens = _lens()
    with pytest.raises(ValueError, match="cancel_token only applies to the 'dls'"):
        optimize_and_verify(
            _problem(lens), lens, optimizer, cancel_token=CancelToken()
        )


@pytest.mark.parametrize("optimizer", ["least_squares", "generic"])
def test_observers_on_an_optimizer_that_cannot_honour_them_are_refused(optimizer):
    lens = _lens()
    with pytest.raises(ValueError, match="observers only applies to the 'dls'"):
        optimize_and_verify(_problem(lens), lens, optimizer, observers=[_Observer()])


def test_the_dls_path_hands_both_to_minimize_unchanged(monkeypatch):
    seen = {}
    token = CancelToken()
    observers = [_Observer()]

    def fake_minimize(problem, method, **kwargs):
        seen["method"] = method
        seen.update(kwargs)
        for observer in kwargs["observers"]:
            observer.on_start(None)
            observer.on_step(None)
            observer.on_end(None, _FakeResult())
        return _FakeResult(status=1, nit=1)

    monkeypatch.setattr(opt, "minimize", fake_minimize)
    lens = _lens()
    outcome = optimize_and_verify(
        _problem(lens), lens, "dls", cancel_token=token, observers=observers
    )
    assert seen["method"] == "dls"
    assert seen["cancel_token"] is token
    assert seen["observers"] is observers
    assert observers[0].starts == 1 and observers[0].steps == 1
    assert observers[0].ends == 1
    assert outcome.stop_reason == "converged"


def test_the_two_arguments_are_omitted_from_minimize_when_not_asked(monkeypatch):
    """An old caller's call shape is what it always was: both null."""
    seen = {}

    def fake_minimize(problem, method, **kwargs):
        seen.update(kwargs)
        return _FakeResult()

    monkeypatch.setattr(opt, "minimize", fake_minimize)
    lens = _lens()
    optimize_and_verify(_problem(lens), lens, "dls", max_seconds=5)
    assert seen["cancel_token"] is None
    assert seen["observers"] is None
    assert isinstance(seen["stop"], _WallClock)


# --- the stop reason ----------------------------------------------------------


def test_a_cancelled_token_is_reported_before_anything_else():
    token = CancelToken()
    token.cancel()
    assert _dls_stop_reason(None, _FakeResult(status=1), token) == "cancelled"


def test_the_pressed_stop_wins_over_a_budget_that_fired_on_the_same_step():
    clock = _WallClock(1.0, clock=lambda: 5.0)
    clock.fired = True  # the budget ran out on the very step the STOP landed on
    token = CancelToken()
    token.cancel()
    assert _dls_stop_reason(clock, _FakeResult(status=0), token) == "cancelled"


def test_a_budget_without_a_token_still_says_time_budget():
    clock = _WallClock(1.0, clock=lambda: 5.0)
    clock.fired = True
    assert _dls_stop_reason(clock, _FakeResult(status=1), None) == "time_budget"
    assert _dls_stop_reason(clock, _FakeResult(status=1)) == "time_budget"


def test_an_armed_but_unpressed_token_changes_nothing():
    """A token that was never pressed must not turn a budget stop into a STOP."""
    clock = _WallClock(1.0, clock=lambda: 5.0)
    clock.fired = True
    assert (
        _dls_stop_reason(clock, _FakeResult(status=1), CancelToken()) == "time_budget"
    )
    assert _dls_stop_reason(None, _FakeResult(status=1), CancelToken()) == "converged"
    assert _dls_stop_reason(None, _FakeResult(status=-3), CancelToken()) == (
        "no_progress"
    )


def test_the_old_two_argument_call_still_reads_the_result():
    """The keyword added at the end did not move ``result`` out of place."""
    assert _dls_stop_reason(None, _FakeResult(status=0)) == "max_iter"


# --- the cancel, for real -----------------------------------------------------


def test_a_pre_cancelled_run_ends_at_its_first_step():
    """Without the token reaching minimize this runs to converge."""
    token = CancelToken()
    token.cancel()
    lens = _lens()
    outcome = optimize_and_verify(
        _problem(lens), lens, "dls", maxiter=100000, cancel_token=token
    )
    assert outcome.stop_reason == "cancelled"
    assert outcome.iterations is not None
    assert outcome.iterations <= 1
    assert outcome.budget_reached is False

    plain = _lens()
    uncalled = optimize_and_verify(_problem(plain), plain, "dls", maxiter=100000)
    assert uncalled.iterations > outcome.iterations, (
        "the same run without a token took no more steps: the token cannot be "
        "seen to have done anything"
    )
    assert uncalled.stop_reason != "cancelled"


def test_a_run_cancelled_halfway_through_reports_cancelled(monkeypatch):
    """A token pressed while the run goes on ends it, and says who stopped it."""
    token = CancelToken()

    def fake_minimize(problem, method, **kwargs):
        assert not kwargs["cancel_token"].cancelled, "the run started cancelled"
        kwargs["cancel_token"].cancel()  # the viewer pressed STOP
        return _FakeResult(status=-4, nit=2, message="cancelled by user")

    monkeypatch.setattr(opt, "minimize", fake_minimize)
    lens = _lens()
    outcome = optimize_and_verify(_problem(lens), lens, "dls", cancel_token=token)
    assert outcome.stop_reason == "cancelled"
    assert outcome.iterations == 2


def test_a_cancelled_run_that_got_worse_is_restored(monkeypatch):
    """The mutation "keep a cancelled run unconditionally" has to fail here."""
    token = CancelToken()
    token.cancel()
    lens = _lens()
    problem = _problem(lens)
    start = float(problem.variables[0].value)
    _merits(monkeypatch, [1.0, 9.0])  # the run left the design worse than it found it

    def make_it_worse(problem_arg, method, **kwargs):
        problem_arg.variables[0].update(start * 1.6)
        return _FakeResult(status=-4, nit=1, message="cancelled by user")

    monkeypatch.setattr(opt, "minimize", make_it_worse)
    outcome = optimize_and_verify(problem, lens, "dls", cancel_token=token)
    assert outcome.stop_reason == "cancelled"
    assert outcome.verdict == "fail"
    assert "worse" in outcome.why
    assert outcome.merit_before == pytest.approx(1.0)
    assert outcome.merit_after == pytest.approx(9.0)
    # the run's own step is undone: a STOP does not license a worse design
    assert float(problem.variables[0].value) == pytest.approx(start)


def test_a_cancelled_run_that_improved_is_kept(monkeypatch):
    """The other half: a cancelled run is judged like a budget stop, not vetoed."""
    token = CancelToken()
    token.cancel()
    lens = _lens()
    problem = _problem(lens)
    start = float(problem.variables[0].value)
    _merits(monkeypatch, [9.0, 1.0])  # the run had improved the design when STOP came

    def improve(problem_arg, method, **kwargs):
        problem_arg.variables[0].update(start * 0.9)
        return _FakeResult(status=-4, nit=1, message="cancelled by user")

    monkeypatch.setattr(opt, "minimize", improve)
    outcome = optimize_and_verify(problem, lens, "dls", cancel_token=token)
    assert outcome.stop_reason == "cancelled"
    assert outcome.verdict == "pass", outcome.why
    assert outcome.merit_after < outcome.merit_before
    # nothing restored the run's step: the better design stands under the handle
    assert float(problem.variables[0].value) == pytest.approx(start * 0.9)


def test_the_clock_and_the_token_together_report_the_stop_not_the_budget(
    monkeypatch,
):
    """The budget fires, the token is set, STOP is the reason."""
    monkeypatch.setattr(opt, "time", _FakeTime(step=10.0))
    token = CancelToken()
    token.cancel()
    seen = {}

    def fake_minimize(problem, method, **kwargs):
        seen["stop"] = kwargs["stop"]
        seen["token"] = kwargs["cancel_token"]
        stopped, _ = kwargs["stop"].should_stop(None)  # Optiland asks after a step
        assert stopped, "the fake run should have outlasted its budget"
        return _FakeResult(status=0, nit=4)

    monkeypatch.setattr(opt, "minimize", fake_minimize)
    lens = _lens()
    outcome = optimize_and_verify(
        _problem(lens), lens, "dls", max_seconds=2.5, cancel_token=token
    )
    assert isinstance(seen["stop"], _WallClock)
    assert seen["stop"].fired is True  # the budget really did run out
    assert seen["token"] is token
    assert outcome.stop_reason == "cancelled"
    assert outcome.budget_reached is True


def test_the_outcome_s_vocabulary_names_the_cancel():
    """The docstrings a caller reads list the reason a STOP gives."""
    assert "cancelled" in optimize_and_verify.__doc__
    assert "cancelled" in opt.OptimizeOutcome.__doc__
    assert "cancel_token" in optimize_and_verify.__doc__
    assert "observers" in optimize_and_verify.__doc__
