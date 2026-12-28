"""A run that accepted no step does not read its merit again.

Read again after the variables were written back through their scaling, the same
merit can differ in its last digit and call the start worse than itself. Each
test names the mutation it catches.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mcp")

from optiland.optimization import CancelToken, OptimizationProblem  # noqa: E402

from optivibe_optiland.design import optimize as opt  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_optimize_tool import _FakeResult  # noqa: E402
from test_stop_inside_step import _stopping, _wire  # noqa: E402
from test_zoom import _base, _zoom  # noqa: E402
from test_zoom_optimize import RADIUS_1, TRACK, _asphere_lens  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SPOT = {"kind": "spot"}
#: what a merit read again can differ by, as measured
NOISE = 1 + 1e-14


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _value(var) -> float:
    return float(np.ravel(var.value)[0])


def _scaled(call, factor):
    return lambda: call() * factor


def _run_of(monkeypatch, *, nit=0, shift=0.0, merit=NOISE, token=None):
    """A ``minimize`` whose ``x`` is the start, and a merit that reads ``merit`` x.

    ``shift`` moves the first variable and its ``x``; ``token`` is pressed as the
    run ends.
    """

    def fake(problem, method, **kwargs):
        result = _FakeResult(nit=nit)
        result.x = np.array([_value(var) for var in problem.variables])
        if shift:
            moved = result.x[0] + shift
            assert moved != result.x[0]
            result.x[0] = moved
            problem.variables[0].update(float(moved))
            problem.update_optics()
        problem.sum_squared = _scaled(problem.sum_squared, merit)
        problem.residual_vector = _scaled(problem.residual_vector, merit)
        if token is not None:
            token.cancel()
        return result

    monkeypatch.setattr(opt, "minimize", fake)


def _f2_problem(lens, variable="radius", **where):
    problem = OptimizationProblem(batching=False)
    problem.add_variable(lens, variable, **(where or {"surface_number": 1}))
    target = float(np.ravel(lens.paraxial.f2())[0]) + 1.0
    problem.add_operand("f2", target=target, input_data={"optic": lens})
    return problem


def _reading(*values):
    """A quality that reads differently each time."""
    left = list(values)
    return lambda: left.pop(0) if len(left) > 1 else left[0]


# -- no step, the start's own merits stand -----------------------------------------


@pytest.mark.parametrize("stop", [False, True], ids=["normal", "stop at the end"])
def test_no_step_keeps_the_merit_and_the_quality_of_the_start(monkeypatch, stop):
    """Mutations: the merit or the quality read always; ``unmoved`` used for the
    flag; the rule asked of the stop_reason.
    """
    lens = _base()
    token = CancelToken()
    _run_of(monkeypatch, token=token if stop else None)
    outcome = opt.optimize_and_verify(
        _f2_problem(lens),
        lens,
        "dls",
        cancel_token=token,
        quality=_reading(3.0, 4.0),
    )
    assert outcome.stop_reason == ("cancelled" if stop else "converged")
    assert outcome.verdict == "pass", outcome.why
    assert outcome.merit_after == outcome.merit_before
    assert outcome.quality_after == outcome.quality_before == 3.0
    assert outcome.stopped_at_start is False


def test_no_step_on_a_lens_that_does_not_verify_is_not_a_pass(monkeypatch):
    """Mutation: a run without a step kept without being judged."""
    report = SimpleNamespace(
        verdict="fail", why="no", warnings=(), semi_diameters={}, checks=()
    )
    monkeypatch.setattr(opt, "verify_system", lambda *args, **kwargs: report)
    lens = _base()
    _run_of(monkeypatch)
    outcome = opt.optimize_and_verify(_f2_problem(lens), lens, "dls")
    assert outcome.verdict == "fail"
    assert "does not verify" in outcome.why


def test_no_step_is_said_by_the_tool(session, monkeypatch):
    """Mutation: the merit read always."""
    _run_of(monkeypatch)
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    result = session.optimize(handle, [RADIUS_1], default_merit=SPOT, floors=None)
    assert result["verdict"] == "pass", result["why"]
    assert result["why"].startswith("no step was accepted")
    assert result["merit_after"] == result["merit_before"]
    assert [w for w in result["warnings"] if w.startswith("no_step:")]


# -- a zoom's positions ------------------------------------------------------------


def test_the_positions_of_a_zoom_without_a_step_keep_their_merits(
    session, monkeypatch
):
    """Mutation: each position's merit read again after the run."""
    _run_of(monkeypatch)
    result = session.optimize(
        _zoom(session), [RADIUS_1], default_merit=SPOT, floors=None
    )
    assert result["verdict"] == "pass", result["why"]
    assert result["merit_after"] == result["merit_before"]
    after = [row["merit_after"] for row in result["positions"]]
    assert after == [row["merit_before"] for row in result["positions"]]
    assert sum(after) == pytest.approx(result["merit_after"], rel=1e-9)


def test_a_variable_moved_to_its_bound_has_the_positions_read(session, monkeypatch):
    """Mutation: ``not moved`` left out, with a merit that comes out the same."""

    def fake(problem, method, **kwargs):
        before = problem.sum_squared()
        (var,) = problem.variables
        var.update(var.bounds[0])
        problem.update_optics()
        result = _FakeResult()
        result.x = np.array([_value(var)])
        problem.sum_squared = lambda: before
        problem.residual_vector = _scaled(problem.residual_vector, 2.0)
        return result

    monkeypatch.setattr(opt, "minimize", fake)
    rows = [{**RADIUS_1, "min": 81.0}]
    result = session.optimize(_zoom(session), rows, [TRACK], floors=None)
    assert result["merit_after"] == result["merit_before"]
    for row in result["positions"]:
        assert row["merit_after"] > 2 * row["merit_before"]


def test_a_zoom_stopped_at_its_start_keeps_the_merits_of_the_positions(
    session, monkeypatch
):
    """Mutation: ``stopped_at_start`` left out beside ``not moved``."""
    _stopping(monkeypatch, evaluation=1)
    stopping = opt.minimize

    def fake(problem, method, **kwargs):
        problem.residual_vector = _scaled(problem.residual_vector, NOISE)
        return stopping(problem, method, **kwargs)

    monkeypatch.setattr(opt, "minimize", fake)
    rows = [{**RADIUS_1, "min": 81.0}]
    result = session.optimize(_zoom(session), rows, default_merit=SPOT, floors=None)
    assert result["stop_reason"] == "cancelled" and result["iterations"] == 0
    assert result["verdict"] == "pass", result["why"]
    for row in result["positions"]:
        assert row["merit_after"] == row["merit_before"]


# -- no step, but a value is not the start's ---------------------------------------


def test_no_step_with_a_clipped_radius_is_judged_by_its_merit(session):
    """Mutation: the start's merit taken for every run of 0 steps."""
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    before = _wire(session._get(handle))
    start = float(np.ravel(session._get(handle).surfaces[1].geometry.radius)[0])
    rows = [{**RADIUS_1, "min": start + 0.5, "max": start + 50.0}]
    result = session.optimize(
        handle, rows, default_merit=SPOT, floors=None, maxiter=1
    )
    assert result["iterations"] == 0
    assert result["why"].startswith("the merit got worse")
    assert result["verdict"] == "fail" and result["restored"] is True
    assert result["merit_after"] > result["merit_before"]
    assert _wire(session._get(handle)) == before


def test_no_step_with_a_coefficient_moved_a_little_is_judged(monkeypatch):
    """Mutation: a tolerance in the comparison of ``x``."""
    lens = _asphere_lens()
    problem = _f2_problem(lens, "asphere_coeff", surface_number=6, coeff_number=1)
    _run_of(monkeypatch, shift=1e-14, merit=2.0)
    outcome = opt.optimize_and_verify(problem, lens, "dls")
    assert outcome.iterations == 0
    assert outcome.why.startswith("the merit got worse"), outcome.why


def test_no_step_with_one_clipped_gap_of_a_zoom_is_judged(session):
    """Mutations: the start's merit taken for every run of 0 steps; only the
    first value of ``x`` compared.
    """
    rows = [
        {"type": "thickness", "surface": 2, "position": position}
        for position in range(3)
    ]
    rows[1]["min"] = 12.5
    target = {
        "name": "center_thickness",
        "surface_number": 2,
        "position": 1,
        "target": 12.0,
    }
    result = session.optimize(
        _zoom(session), rows, [target], floors=None, maxiter=1
    )
    assert result["iterations"] == 0
    assert result["why"].startswith("the merit got worse")
    assert result["verdict"] == "fail"
    middle = result["positions"][1]
    assert middle["merit_after"] > middle["merit_before"]


def test_no_step_with_an_index_variable_reads_the_merit(monkeypatch):
    """Mutation: the condition on the variable's type left out."""
    lens = _base()
    problem = _f2_problem(
        lens,
        "index",
        surface_number=1,
        wavelength=float(lens.primary_wavelength),
    )
    _run_of(monkeypatch, merit=2.0)
    outcome = opt.optimize_and_verify(problem, lens, "dls")
    assert outcome.iterations == 0
    assert outcome.why.startswith("the merit got worse"), outcome.why


#: what ``x`` can be, made from the start value
ODD_X = {
    "none": lambda start: None,
    "text": lambda start: "text",
    "empty": lambda start: np.array([]),
    "deeper": lambda start: np.array([[start]]),
    "longer": lambda start: np.array([start, start]),
    "nan": lambda start: np.array([np.nan]),
}


@pytest.mark.parametrize("case", ODD_X)
def test_an_x_that_is_not_the_start_reads_the_merit(monkeypatch, case):
    """Mutations: a missing or odd ``x`` counts as the start; the values compared
    by broadcasting.
    """
    lens = _base()
    problem = _f2_problem(lens)

    def fake(problem, method, **kwargs):
        result = _FakeResult()
        result.x = ODD_X[case](_value(problem.variables[0]))
        problem.sum_squared = _scaled(problem.sum_squared, 2.0)
        return result

    monkeypatch.setattr(opt, "minimize", fake)
    outcome = opt.optimize_and_verify(problem, lens, "dls")
    assert outcome.why.startswith("the merit got worse"), outcome.why


# -- one step or more is judged by its merit ---------------------------------------


def test_a_step_that_ends_at_the_start_is_judged_by_its_merit(monkeypatch):
    """Mutation: ``iterations`` not asked."""
    lens = _base()
    problem = _f2_problem(lens)
    _run_of(monkeypatch, nit=1, merit=1.5)
    outcome = opt.optimize_and_verify(problem, lens, "dls")
    assert outcome.verdict == "fail"
    assert outcome.why.startswith("the merit got worse"), outcome.why


# -- what raised -------------------------------------------------------------------


def _raise():
    raise ValueError("boom")


def _replace_run(monkeypatch, optimizer, run):
    """Make the call of ``optimizer`` be ``run(problem)``."""
    if optimizer == "dls":
        monkeypatch.setattr(
            opt, "minimize", lambda problem, method, **kwargs: run(problem)
        )
        return
    name = "LeastSquares" if optimizer == "least_squares" else "OptimizerGeneric"

    class Fake:
        def __init__(self, problem):
            self.problem = problem

        def optimize(self, **kwargs):
            return run(self.problem)

    monkeypatch.setattr(opt, name, Fake)


@pytest.mark.parametrize("optimizer", ["dls", "generic", "least_squares"])
def test_a_merit_that_cannot_be_read_after_the_run_is_said(monkeypatch, optimizer):
    """Mutations: one text for both raises; the text guessed from ``run_time_s``."""

    def run(problem):
        problem.sum_squared = _raise
        return _FakeResult(nit=2)

    _replace_run(monkeypatch, optimizer, run)
    lens = _base()
    outcome = opt.optimize_and_verify(_f2_problem(lens), lens, optimizer)
    assert outcome.why == (
        "reading the merit after the run raised ValueError: boom; restored"
    )
    assert outcome.merit_after is None
    if optimizer == "dls":
        assert outcome.stop_reason == "converged"
        assert outcome.iterations == 2


@pytest.mark.parametrize("optimizer", ["dls", "generic", "least_squares"])
def test_an_optimizer_that_raises_keeps_its_words(monkeypatch, optimizer):
    """Mutation: one text for both raises."""
    _replace_run(monkeypatch, optimizer, lambda problem: _raise())
    lens = _base()
    outcome = opt.optimize_and_verify(_f2_problem(lens), lens, optimizer)
    assert outcome.why == "the optimizer raised ValueError: boom; restored"


# -- where no_step stands on a zoom ------------------------------------------------


def test_no_step_of_a_zoom_stands_behind_the_floors(session, monkeypatch):
    """Mutation: ``no_step`` before the floors, or behind the run's own warnings."""
    _run_of(monkeypatch)
    result = session.optimize(
        _zoom(session), [RADIUS_1], [TRACK], floors={"min_center_glass": 100.0}
    )
    starts = [w.split(":")[0] for w in result["warnings"]]
    floors = [i for i, start in enumerate(starts) if start.startswith("floor_")]
    assert floors, starts
    assert max(floors) < starts.index("no_step") < starts.index("stop_frozen")
