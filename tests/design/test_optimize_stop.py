"""STOP ends a dls run inside a step, at the optimizer's next evaluation.

The runs are real ``minimize`` runs on a Cooke triplet with five radius
variables. STOP is pressed at a counted call of ``update_optics`` inside
``minimize``: each evaluation makes one, after it has written the variables.
Each test names the mutation it catches.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from optiland.optimization import CancelToken, OptimizationProblem
from optiland.samples.objectives import DoubleGauss

pytestmark = pytest.mark.usefixtures("numpy_entry")

import optivibe_optiland.design.optimize as opt  # noqa: E402
from optivibe_optiland.design.optimize import optimize_and_verify  # noqa: E402

from test_optimize_cancel import _merits  # noqa: E402
from test_optimize_dls import _FakeResult, _FakeTime, _lens, _problem  # noqa: E402

# Calls of update_optics in the run on ``_problem(_lens())``, counted from 1.
FIRST_JACOBIAN = 4
FIRST_TRIAL = 9
SECOND_JACOBIAN = 16
SECOND_TRIAL = 22


def _values(problem) -> list[float]:
    """The value of every variable."""
    return [float(np.ravel(var.value)[0]) for var in problem.variables]


class _Watcher:
    """An observer that records each step and the end, and may press STOP."""

    def __init__(self, problem, token, at_step=None):
        self.problem = problem
        self.token = token
        self.at_step = at_step
        self.steps: list[tuple[list[float], float]] = []
        self.ends: list[SimpleNamespace] = []

    def on_start(self, state):
        pass

    def on_step(self, state):
        merit = float(np.ravel(self.problem.sum_squared())[0])
        self.steps.append((_values(self.problem), merit))
        if state.iteration == self.at_step:
            self.token.cancel()

    def on_end(self, state, result):
        self.ends.append(
            SimpleNamespace(
                values=_values(self.problem),
                x=state.x,
                iteration=state.iteration,
                nit=result.nit,
                status=result.status,
                fun=result.fun,
                message=result.message,
                success=result.success,
                stop_reason=result.stop_reason,
                n_evals=result.n_evals,
                hooked="update_optics" in self.problem.__dict__,
            )
        )


def _count(monkeypatch, problem, token, at):
    """Press STOP at the ``at``-th evaluation; count those begun after the STOP.

    Only calls made inside ``minimize`` count: what is written back after it is
    no evaluation. An evaluation begins by writing the first variable.
    """
    seen = SimpleNamespace(calls=0, begun=0, inside=False)
    real_update = OptimizationProblem.update_optics
    real_minimize = opt.minimize
    first = problem.variables[0]
    real_write = first.update

    def update_optics(self):
        if seen.inside:
            seen.calls += 1
            if seen.calls == at:
                token.cancel()
        real_update(self)

    def write(value):
        if seen.inside and token.cancelled:
            seen.begun += 1
        real_write(value)

    def minimize(*args, **kwargs):
        seen.inside = True
        try:
            return real_minimize(*args, **kwargs)
        finally:
            seen.inside = False

    monkeypatch.setattr(OptimizationProblem, "update_optics", update_optics)
    monkeypatch.setattr(first, "update", write)
    monkeypatch.setattr(opt, "minimize", minimize)
    return seen


def _stopped(monkeypatch, at=None, at_step=None, problem=None, lens=None, **kwargs):
    """One run that is stopped; with neither ``at`` nor ``at_step``, at once."""
    lens = _lens() if lens is None else lens
    problem = _problem(lens) if problem is None else problem
    token = CancelToken()
    if at is None and at_step is None:
        token.cancel()
    start = _values(problem)
    watcher = _Watcher(problem, token, at_step)
    seen = _count(monkeypatch, problem, token, at)
    kwargs.setdefault("observers", [watcher])
    outcome = optimize_and_verify(problem, lens, "dls", cancel_token=token, **kwargs)
    return SimpleNamespace(
        outcome=outcome,
        lens=lens,
        problem=problem,
        start=start,
        watcher=watcher,
        seen=seen,
    )


@pytest.mark.parametrize(
    ("at", "at_step", "steps"),
    [
        (FIRST_JACOBIAN, None, 0),
        (SECOND_JACOBIAN, None, 1),
        (FIRST_TRIAL, None, 0),
        (SECOND_TRIAL, None, 1),
        (None, None, 0),
        (None, 2, 2),
    ],
    ids=["jacobian1", "jacobian2", "trial1", "trial2", "before", "on_step"],
)
def test_a_stop_ends_the_run_at_its_next_evaluation(monkeypatch, at, at_step, steps):
    """Mutations: no hook; the last point is left; the start is not put back;
    ``_StopNow`` an Exception; ``except`` inside the ``with``."""
    run = _stopped(monkeypatch, at=at, at_step=at_step)
    assert run.seen.begun == 1
    assert run.outcome.stop_reason == "cancelled"
    assert run.outcome.iterations == steps
    assert len(run.watcher.steps) == steps
    if steps:
        values, merit = run.watcher.steps[-1]
    else:
        values, merit = run.start, run.outcome.merit_before
    assert _values(run.problem) == pytest.approx(values, rel=1e-12, abs=0)
    assert run.outcome.merit_after == pytest.approx(merit, rel=1e-12, abs=0)
    assert run.outcome.verdict == "pass", run.outcome.why
    assert run.outcome.optimizer_success is False
    assert run.outcome.optimizer_message == "cancelled by user"
    assert run.outcome.stopped_at_start is (steps == 0)


def test_a_stop_leaves_no_linked_value_of_the_interrupted_evaluation(monkeypatch):
    """Mutation: the variables are written back without ``update_optics``."""
    lens = DoubleGauss()
    lens.pickups.add(1, "radius", 2, scale=2.5)
    lens.update()
    problem = OptimizationProblem()
    f2 = float(np.ravel(lens.paraxial.f2())[0])
    for number in (1, 3, 5, 7):
        problem.add_variable(lens, "radius", surface_number=number)
    problem.add_operand("f2", target=f2, weight=1.0, input_data={"optic": lens})
    problem.add_default_merit(lens, kind="spot")
    token = CancelToken()
    ratios: list[float] = []

    def ratio() -> float:
        first, second = (
            float(np.ravel(lens.surfaces[k].geometry.radius)[0]) for k in (1, 2)
        )
        return second / first

    class _Ratio(_Watcher):
        def on_end(self, state, result):
            ratios.append(ratio())

    # The 10th evaluation has perturbed surface 1, in the second Jacobian.
    _count(monkeypatch, problem, token, 10)
    outcome = optimize_and_verify(
        problem,
        lens,
        "dls",
        cancel_token=token,
        observers=[_Ratio(problem, token)],
    )
    assert outcome.stop_reason == "cancelled" and outcome.iterations == 1
    assert outcome.verdict == "pass", outcome.why
    assert ratios == [pytest.approx(2.5, rel=1e-12, abs=0)]
    assert ratio() == pytest.approx(2.5, rel=1e-12, abs=0)


def test_a_stop_leaves_the_problem_fit_for_a_second_run(monkeypatch):
    """Mutation: the hook is left on the problem."""
    monkeypatch.setenv("OPTILAND_EPOCH_CHECK", "1")
    with monkeypatch.context() as counting:
        run = _stopped(counting, at=SECOND_JACOBIAN)
    fresh = copy.deepcopy(run.lens)
    again = optimize_and_verify(run.problem, run.lens, "dls", maxiter=40)
    other = optimize_and_verify(_problem(fresh), fresh, "dls", maxiter=40)
    assert again.verdict == "pass", again.why
    assert again.iterations == other.iterations >= 1
    assert again.merit_after == pytest.approx(other.merit_after, rel=1e-9)


def test_a_stop_gives_back_the_rows_optiland_dropped(monkeypatch):
    """Mutation: Optiland's own ``finally`` is kept from restoring the rows."""
    lens = _lens()
    problem = _problem(lens)
    problem.add_default_merit(lens, kind="spot")
    row = len(problem.operands)
    token = CancelToken()
    dropped: list[int] = []

    class _Drop(_Watcher):
        def on_step(self, state):
            if state.iteration == 1:
                dropped.append(problem.drop_block_rows([row]))

    seen = _count(monkeypatch, problem, token, None)
    real = OptimizationProblem.update_optics

    def update_optics(self):
        if dropped and seen.inside:
            token.cancel()  # inside the Jacobian that follows the step
        real(self)

    monkeypatch.setattr(OptimizationProblem, "update_optics", update_optics)
    outcome = optimize_and_verify(
        problem,
        lens,
        "dls",
        cancel_token=token,
        observers=[_Drop(problem, token)],
    )
    assert dropped == [1]
    assert outcome.stop_reason == "cancelled" and outcome.iterations == 1
    assert [block.dropped_rows.size for block in problem.residual_blocks] == [0] * len(
        problem.residual_blocks
    )
    assert problem.residual_blocks


def _reading(*values):
    """A quality that reads differently each time."""
    left = list(values)
    return lambda: left.pop(0) if len(left) > 1 else left[0]


def test_no_step_takes_the_start_s_merits_without_reading_them_again(monkeypatch):
    """Mutation: the merit and the quality are read again after the restore."""
    _merits(monkeypatch, [1.0, 2.0])  # a second reading is "worse"
    lens = _lens()
    token = CancelToken()
    token.cancel()
    read = []
    outcome = optimize_and_verify(
        _problem(lens),
        lens,
        "dls",
        cancel_token=token,
        quality=_reading(3.0, 4.0),
        after_run=lambda: read.append(True),
    )
    assert outcome.verdict == "pass", outcome.why
    assert outcome.merit_after == outcome.merit_before == 1.0
    assert outcome.quality_after == outcome.quality_before == 3.0
    assert read == [True]


def test_a_start_that_cannot_be_put_back_ends_the_run_there(monkeypatch):
    """Mutation: the note of ``_restore`` is not returned at once."""
    monkeypatch.setattr(opt, "_restore", lambda *args: "restore incomplete: boom")
    verified = []
    monkeypatch.setattr(opt, "verify_system", lambda *a, **k: verified.append(True))
    run = _stopped(monkeypatch, at=FIRST_JACOBIAN, quality=lambda: 3.0)
    outcome = run.outcome
    assert outcome.verdict == "fail"
    assert outcome.why == "stopped with no step accepted; restore incomplete: boom"
    assert outcome.restore_incomplete is True
    assert outcome.stop_reason == "cancelled"
    assert outcome.iterations == 0
    assert outcome.run_time_s is not None
    assert outcome.merit_after is None and outcome.quality_after is None
    assert outcome.quality_before == 3.0
    assert outcome.optimizer_success is False
    assert outcome.optimizer_message == "cancelled by user"
    assert outcome.stopped_at_start is False
    assert run.watcher.ends == [] and verified == []


def test_a_stopped_start_that_does_not_verify_is_not_a_pass(monkeypatch):
    """Mutation: a run with no step is kept without being judged."""
    report = SimpleNamespace(
        verdict="fail", why="no", warnings=(), semi_diameters={}, checks=()
    )
    monkeypatch.setattr(opt, "verify_system", lambda *args, **kwargs: report)
    run = _stopped(monkeypatch)
    assert run.outcome.verdict == "fail"
    assert "does not verify" in run.outcome.why


def test_a_write_back_that_raises_is_still_a_stopped_run(monkeypatch):
    """Mutations: the stopped run's fields are set after the write-back; the
    ``why`` blames the optimizer; the lens is not restored."""
    lens = _lens()
    problem = _problem(lens)
    start = _values(problem)
    token = CancelToken()
    seen = _count(monkeypatch, problem, token, SECOND_JACOBIAN)
    counted = OptimizationProblem.update_optics
    raised = []

    def update_optics(self):
        if token.cancelled and not seen.inside and not raised:
            raised.append(True)
            raise RuntimeError("boom")
        counted(self)

    monkeypatch.setattr(OptimizationProblem, "update_optics", update_optics)
    outcome = optimize_and_verify(problem, lens, "dls", cancel_token=token)
    assert raised == [True]
    assert outcome.verdict == "fail"
    assert outcome.why == (
        "stopped after step 1; writing its lens back raised RuntimeError: boom; "
        "restored"
    )
    assert outcome.stop_reason == "cancelled"
    assert outcome.iterations == 1
    assert outcome.optimizer_success is False
    assert outcome.optimizer_message == "cancelled by user"
    assert outcome.run_time_s is not None
    assert outcome.merit_after is None
    assert outcome.restore_incomplete is False
    assert _values(problem) == pytest.approx(start, rel=1e-12, abs=0)


def test_a_later_restore_that_fails_does_not_say_the_start_stands(monkeypatch):
    """Mutation: ``stopped_at_start`` ignores the note of the second restore."""
    real = opt._restore
    notes = ["", "restore incomplete: boom"]

    def restore(*args):
        real(*args)
        return notes.pop(0)

    report = SimpleNamespace(
        verdict="fail", why="no", warnings=(), semi_diameters={}, checks=()
    )
    monkeypatch.setattr(opt, "_restore", restore)
    monkeypatch.setattr(opt, "verify_system", lambda *args, **kwargs: report)
    outcome = _stopped(monkeypatch).outcome
    assert notes == []
    assert outcome.restore_incomplete is True
    assert outcome.stopped_at_start is False


def _stub(monkeypatch, then):
    """A ``minimize`` that presses STOP, asks the problem and does ``then``."""
    seen = SimpleNamespace(hooked=None)

    def fake(problem, method, **kwargs):
        seen.hooked = "update_optics" in problem.__dict__
        kwargs["cancel_token"].cancel()
        problem.variables[0].update(float(problem.variables[0].value) * 1.01)
        try:
            problem.update_optics()
        except BaseException as stop:
            then(stop)
        return _FakeResult(status=-4, nit=0)

    monkeypatch.setattr(opt, "minimize", fake)
    return seen


def test_a_minimize_that_swallows_the_stop_ends_as_today(monkeypatch):
    seen = _stub(monkeypatch, lambda stop: None)
    lens = _lens()
    problem = _problem(lens)
    outcome = optimize_and_verify(problem, lens, "dls", cancel_token=CancelToken())
    assert seen.hooked is True
    assert outcome.stop_reason == "cancelled"
    assert outcome.iterations == 0
    assert "update_optics" not in problem.__dict__


def test_a_minimize_that_turns_the_stop_into_an_error_is_restored(monkeypatch):
    def refuse(stop):
        raise ValueError("turned") from stop

    _stub(monkeypatch, refuse)
    lens = _lens()
    problem = _problem(lens)
    start = _values(problem)
    outcome = optimize_and_verify(problem, lens, "dls", cancel_token=CancelToken())
    assert outcome.verdict == "fail"
    assert "the optimizer raised ValueError" in outcome.why
    assert _values(problem) == pytest.approx(start, rel=1e-12)
    assert "update_optics" not in problem.__dict__


def test_an_interrupt_leaves_as_today_with_the_hook_gone(monkeypatch):
    """Mutation: the hook is not taken off in a ``finally``."""

    def interrupt(stop):
        raise KeyboardInterrupt from stop

    _stub(monkeypatch, interrupt)
    lens = _lens()
    problem = _problem(lens)
    with pytest.raises(KeyboardInterrupt):
        optimize_and_verify(problem, lens, "dls", cancel_token=CancelToken())
    assert "update_optics" not in problem.__dict__


@pytest.mark.parametrize("end", ["normal", "stop", "raise"])
def test_the_hook_is_gone_after_every_end(monkeypatch, end):
    """Mutation: the hook is left on the problem."""
    lens = _lens()
    problem = _problem(lens)
    token = CancelToken()
    if end == "raise":

        def fail(problem, method, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(opt, "minimize", fail)
    elif end == "stop":
        token.cancel()
    optimize_and_verify(problem, lens, "dls", cancel_token=token, maxiter=40)
    assert "update_optics" not in problem.__dict__


@pytest.mark.parametrize("stopped", [False, True], ids=["normal", "stop"])
def test_a_callers_own_update_is_called_and_given_back(stopped):
    """Mutations: the hook calls the class's method; the caller's is dropped."""
    lens = _lens()
    problem = _problem(lens)
    calls = []

    def own():
        calls.append(True)
        OptimizationProblem.update_optics(problem)

    problem.update_optics = own
    token = CancelToken()

    class _Press(_Watcher):
        def on_step(self, state):
            if stopped:
                token.cancel()

    optimize_and_verify(
        problem,
        lens,
        "dls",
        cancel_token=token,
        maxiter=40,
        observers=[_Press(problem, token)],
    )
    assert len(calls) > 5
    assert problem.__dict__["update_optics"] is own


def test_without_a_token_nothing_is_set_on_the_problem(monkeypatch):
    """Mutation: the hook is set without a token."""
    seen = {}

    def fake(problem, method, **kwargs):
        seen["hooked"] = "update_optics" in problem.__dict__
        return _FakeResult()

    monkeypatch.setattr(opt, "minimize", fake)
    lens = _lens()
    optimize_and_verify(_problem(lens), lens, "dls")
    assert seen == {"hooked": False}


def test_each_observer_is_told_the_end_once_after_the_step_is_back(monkeypatch):
    """Mutations: ``on_end`` before the write-back; one that raises ends it all."""
    lens = _lens()
    problem = _problem(lens)
    token = CancelToken()

    class _Broken(_Watcher):
        def on_end(self, state, result):
            super().on_end(state, result)
            raise RuntimeError("an observer's own fault")

    broken = _Broken(problem, token)
    fine = _Watcher(problem, token)
    seen = _count(monkeypatch, problem, token, SECOND_JACOBIAN)
    outcome = optimize_and_verify(
        problem, lens, "dls", cancel_token=token, observers=[broken, fine]
    )
    assert seen.begun == 1
    assert outcome.verdict == "pass", outcome.why
    for watcher in (broken, fine):
        (end,) = watcher.ends
        assert end.nit == end.iteration == 1
        assert end.status == -4
        assert end.message == end.stop_reason == "cancelled by user"
        assert end.success is False
        assert np.ndim(end.fun) == 0
        assert end.fun == pytest.approx(watcher.steps[-1][1], rel=1e-12, abs=0)
        assert end.n_evals > 0
        assert end.hooked is False
        assert end.values == pytest.approx(watcher.steps[-1][0], rel=1e-12, abs=0)


def test_no_step_tells_the_observers_the_start(monkeypatch):
    """Mutation: the state Optiland last held is handed on."""
    lens = _lens()
    problem = _problem(lens, radius_surfaces=())
    # The start is under the bound, so Optiland's own x is moved to the bound.
    radius = float(np.ravel(lens.surfaces[1].geometry.radius)[0])
    problem.add_variable(lens, "radius", surface_number=1, min_val=radius * 1.1)
    # The 4th evaluation ends the first Jacobian: the state is there, no step.
    run = _stopped(monkeypatch, at=4, problem=problem, lens=lens)
    (end,) = run.watcher.ends
    assert isinstance(end.x, np.ndarray) and end.x.dtype == float
    assert end.x.tolist() == pytest.approx(run.start, rel=1e-12, abs=0)
    assert end.fun == run.outcome.merit_before
    assert end.nit == end.iteration == 0


@pytest.mark.parametrize(
    ("merits", "verdict"), [([1.0, 9.0], "fail"), ([9.0, 1.0], "pass")]
)
def test_a_run_stopped_inside_a_step_is_judged_by_its_merit(
    monkeypatch, merits, verdict
):
    """Mutation: a run stopped inside a step is kept without the comparison."""
    _merits(monkeypatch, merits)
    lens = _lens()
    problem = _problem(lens)
    start = _values(problem)
    token = CancelToken()
    _count(monkeypatch, problem, token, SECOND_JACOBIAN)
    outcome = optimize_and_verify(problem, lens, "dls", cancel_token=token)
    assert outcome.stop_reason == "cancelled" and outcome.iterations == 1
    assert outcome.verdict == verdict, outcome.why
    kept = _values(problem) != pytest.approx(start, rel=1e-9)
    assert kept is (verdict == "pass")


def test_a_budget_and_a_stop_together_say_cancelled(monkeypatch):
    """Mutation: the reason is read without the token."""
    monkeypatch.setattr(opt, "time", _FakeTime(step=10.0))
    run = _stopped(monkeypatch, at_step=1, max_seconds=5)
    assert run.outcome.iterations == 1
    assert run.outcome.stop_reason == "cancelled"
    assert run.outcome.budget_reached is True
    assert run.watcher.ends[0].hooked is False  # ended by the hook, not as usual


def test_the_docstrings_say_where_a_stop_ends_the_run():
    """Mutation: a docstring still says STOP is asked after a step only."""
    text = " ".join(optimize_and_verify.__doc__.split())
    assert "next evaluation" in text
    assert "must not call ``update_optics``" in text
    assert "hard constraints" in text
