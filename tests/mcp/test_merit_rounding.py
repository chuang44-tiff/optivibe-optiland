"""A rise of the merit within rounding is not "worse".

A variable written back with its own value can move the merit in its last digits.
The reading of the merit is stubbed here, so that no test depends on what a
platform rounds. Each test names the mutation it catches.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("mcp")

from optiland.optimization import OptimizationProblem  # noqa: E402

from optivibe_optiland.design import optimize as opt  # noqa: E402
from optivibe_optiland.session import DesignSession, _stands  # noqa: E402

from test_optimize_no_step import _f2_problem, _value  # noqa: E402
from test_optimize_tool import _FakeResult  # noqa: E402
from test_zoom import _base  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")


def _later_reading(monkeypatch, later):
    """Each problem reads its merit truly once, then ``later(first)``."""
    real = OptimizationProblem.sum_squared

    def sum_squared(problem):
        first = getattr(problem, "_first_reading", None)
        if first is None:
            problem._first_reading = first = real(problem)
            return first
        return later(first)

    monkeypatch.setattr(OptimizationProblem, "sum_squared", sum_squared)


def _moving_run(monkeypatch):
    """A ``minimize`` of one step that moves the first variable a little."""

    def fake(problem, method, **kwargs):
        variable = problem.variables[0]
        variable.update(_value(variable) + 1e-3)
        problem.update_optics()
        result = _FakeResult(nit=1)
        result.x = np.array([_value(var) for var in problem.variables])
        return result

    monkeypatch.setattr(opt, "minimize", fake)


def _run(monkeypatch, later):
    """The outcome of one moving run, and the variable at the start and the end."""
    lens = _base()
    problem = _f2_problem(lens)
    start = _value(problem.variables[0])
    _later_reading(monkeypatch, later)
    _moving_run(monkeypatch)
    outcome = opt.optimize_and_verify(problem, lens, "dls")
    return outcome, start, _value(problem.variables[0])


def test_a_rise_within_rounding_is_kept(monkeypatch):
    """Mutations: a bare ``>`` in optimize_and_verify; ``_REL`` 1e-10."""
    outcome, start, end = _run(monkeypatch, lambda first: first * (1 + 5e-10))
    assert outcome.merit_after > outcome.merit_before
    assert outcome.verdict == "pass", outcome.why
    assert end == pytest.approx(start + 1e-3, abs=1e-9)


def test_a_rise_above_rounding_is_worse(monkeypatch):
    """Mutation: ``_REL`` 1e-8."""
    outcome, start, end = _run(monkeypatch, lambda first: first * (1 + 2e-9))
    assert outcome.merit_after > outcome.merit_before
    assert outcome.verdict == "fail"
    assert "the merit got worse" in outcome.why
    assert end == pytest.approx(start, abs=1e-9)


def test_a_merit_of_zero_stays_strict(monkeypatch):
    """Mutation: an absolute part of 1e-12 in the rule."""
    real = OptimizationProblem.sum_squared
    monkeypatch.setattr(
        OptimizationProblem, "sum_squared", lambda problem: real(problem) * 0.0
    )
    outcome, start, end = _run(monkeypatch, lambda first: 1e-15)
    assert outcome.merit_before == 0.0
    assert outcome.merit_after > outcome.merit_before
    assert outcome.verdict == "fail"
    assert "the merit got worse" in outcome.why
    assert end == pytest.approx(start, abs=1e-9)


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        (0.0, 0.0, True),
        (0.0, 1e-15, False),
        (-1.0, -1.0 + 5e-10, True),
        (-1.0, -1.0 + 2e-9, False),
        (math.nan, 1.0, False),
        (1.0, math.nan, False),
    ],
)
def test_the_rule(before, after, expected):
    """Mutations: ``<`` for ``<=``; no ``abs``; the form ``not after > ...``."""
    assert opt.merit_no_worse(before, after) is expected


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        (1e-6, 1e-6 * (1 + 5e-10), "image"),
        (1e-6, 1e-6 * (1 + 2e-9), None),
        (0.0, 1e-15, None),
        (1e-6, math.nan, None),
    ],
)
def test_the_image_of_a_stage(before, after, expected):
    """Mutations: a bare ``<=`` in _stands; an absolute tolerance written there."""
    assert _stands((before, 0.5), (after, 0.5)) == expected


def test_a_ramp_whose_steps_end_within_rounding_reaches_its_target(
    monkeypatch, tmp_path
):
    """Mutation: a bare ``>`` in optimize_and_verify."""
    session = DesignSession(tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    _later_reading(monkeypatch, lambda first: first * (1 + 5e-10))
    _moving_run(monkeypatch)
    result = session.ramp_aperture(
        handle,
        11.0,
        [{"type": "radius", "surface": 1}],
        [{"name": "f2", "target": 51.0}],
        floors=None,
        step=0.5,
    )
    assert len(result["steps"]) == 2, result["steps"]
    assert result["stop_reason"] == "target"
    for row in result["steps"]:
        assert row["outcome"] == "accepted", row["why"]
        assert row["merit_after"] > row["merit_before"]
