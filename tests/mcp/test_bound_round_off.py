"""A variable that ends on its bound does not read outside it.

The optimizer clips its scaled number to the scaled bound, and the way back to
the lens loses the last digits. Each test names the mutation it catches.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from optiland.optimization import CancelToken, OptimizationProblem
from optiland.samples.objectives import CookeTriplet

pytestmark = pytest.mark.usefixtures("numpy_entry")

import optivibe_optiland.design.optimize as opt  # noqa: E402
from optivibe_optiland.design.optimize import optimize_and_verify  # noqa: E402
from optivibe_optiland.design.zoom import position_lens  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_assess import _criteria_document, _criteria_row  # noqa: E402


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _load(session, sample="CookeTriplet"):
    return session.load_lens(sample=sample)["handle"]


def _stored(session, handle, surface):
    return float(session._get(handle).surfaces[surface].thickness)


def _problem(lens, gap_min):
    """A back gap pushed onto its minimum by a short track, with two radii."""
    problem = OptimizationProblem()
    problem.add_variable(lens, "thickness", surface_number=6, min_val=gap_min)
    problem.add_variable(lens, "radius", surface_number=1)
    problem.add_variable(lens, "radius", surface_number=6)
    for name, target in (("total_track", 10.0), ("f2", 50.0)):
        problem.add_operand(
            name, target=target, weight=1.0, input_data={"optic": lens}
        )
    return problem


def test_a_back_gap_on_its_minimum_passes_a_grade_at_that_number(session, tmp_path):
    """Mutation: the call left out."""
    handle = _load(session)
    answer = session.optimize(
        handle,
        [{"type": "thickness", "surface": 6, "min": 42.1}],
        [{"name": "total_track", "target": 10.0}],
        floors=None,
        maxiter=60,
    )
    assert answer["verdict"] == "pass"
    assert 42.1 <= _stored(session, handle, 6) < 42.1 + 1e-9
    rows = [_criteria_row("bfl", "bfd_mm", comparator="ge", threshold=42.1)]
    (tmp_path / "c.json").write_text(json.dumps(_criteria_document(rows)))
    assert session.grade(handle, "c.json")["rows"][0]["verdict"] == "pass"


def test_a_gap_on_its_maximum_is_not_over_it(session):
    """Mutation: only min is looked at."""
    handle = _load(session, "TessarLens")
    answer = session.optimize(
        handle,
        [{"type": "thickness", "surface": 7, "max": 0.37}],
        [{"name": "center_thickness", "surface_number": 7, "target": 0.6}],
        floors=None,
        maxiter=60,
    )
    assert answer["verdict"] == "pass"
    assert 0.37 - 1e-9 < _stored(session, handle, 7) <= 0.37


def test_a_radius_on_its_minimum_is_not_under_it(session):
    """Mutation: only a thickness is set."""
    handle = _load(session)
    answer = session.optimize(
        handle,
        [{"type": "radius", "surface": 3, "min": -23.32}],
        [{"name": "f2", "target": 40.0}],
        floors=None,
        maxiter=60,
    )
    assert answer["verdict"] == "pass"
    radius = float(session._get(handle).surfaces[3].geometry.radius)
    assert -23.32 <= radius < -23.32 + 1e-9


def _counted(problem):
    """Count the calls of ``problem.update_optics``."""
    calls = []
    real = problem.update_optics

    def update_optics():
        calls.append(None)
        real()

    problem.update_optics = update_optics
    return calls


def _scaled(problem):
    return np.array([float(np.ravel(v.value)[0]) for v in problem.variables])


def test_values_within_their_bounds_are_left_alone(session):
    """Mutations: a band in place of the comparison; update_optics always."""
    handle = _load(session)
    session.set_asphere(handle, 1, [1e-13])
    session.set_surface(handle, 3, conic=-0.5)
    session.set_surface(handle, 3, radius=1e13)
    session.set_surface(handle, 5, radius=1e5 - 5e-8)
    lens = session._get(handle)
    problem = OptimizationProblem()
    problem.add_variable(
        lens,
        "asphere_coeff",
        surface_number=1,
        coeff_number=1,
        min_val=-1e-9,
        max_val=1e-9,
    )
    problem.add_variable(lens, "reciprocal_radius", surface_number=3, min_val=0.0)
    problem.add_variable(lens, "radius", surface_number=5, max_val=1e5)
    calls = _counted(problem)
    before = [float(np.ravel(v.variable.get_value())[0]) for v in problem.variables]
    assert before[0] == 1e-13 and 0.0 < before[1] < 2e-13 and before[2] < 1e5

    opt._clamp_round_off(problem, _scaled(problem))

    after = [float(np.ravel(v.variable.get_value())[0]) for v in problem.variables]
    assert after == before
    assert calls == []


@pytest.mark.parametrize("inside", [False, True], ids=["on-it", "a-step-inside"])
@pytest.mark.parametrize(
    ("side", "index", "away"), [("min_val", 0, 0.0), ("max_val", 1, math.inf)]
)
def test_a_gap_a_hair_outside_its_bound_is_set_to_it(side, index, away, inside):
    """Mutations: update_optics never; x asked to equal the scaled bound."""
    lens = CookeTriplet()
    lens.updater.set_thickness(float(np.nextafter(42.1, away)), 6)
    problem = OptimizationProblem()
    problem.add_variable(lens, "thickness", surface_number=6, **{side: 42.1})
    calls = _counted(problem)

    x = problem.variables[0].bounds[index]
    if inside:
        # one step from the scaled bound, to the other side of ``away``
        x = np.nextafter(x, math.inf if side == "min_val" else -math.inf)

    opt._clamp_round_off(problem, np.array([x]))

    assert float(lens.surfaces[6].thickness) == 42.1
    assert len(calls) == 1


def test_the_optics_are_updated_once_for_all_variables():
    """Mutation: update_optics in the loop."""
    lens = CookeTriplet()
    lens.updater.set_thickness(float(np.nextafter(42.1, 0.0)), 6)
    lens.updater.set_thickness(float(np.nextafter(6.0, math.inf)), 2)
    problem = OptimizationProblem()
    problem.add_variable(lens, "thickness", surface_number=6, min_val=42.1)
    problem.add_variable(lens, "thickness", surface_number=2, max_val=6.0)
    calls = _counted(problem)
    x = np.array([problem.variables[0].bounds[0], problem.variables[1].bounds[1]])

    opt._clamp_round_off(problem, x)

    assert float(lens.surfaces[6].thickness) == 42.1
    assert float(lens.surfaces[2].thickness) == 6.0
    assert len(calls) == 1


def test_values_exactly_on_their_bounds_are_left_alone():
    """Mutations: a value on its min or on its max counts as outside."""
    lens = CookeTriplet()
    lens.updater.set_thickness(42.1, 6)
    lens.updater.set_thickness(6.0, 2)
    problem = OptimizationProblem()
    problem.add_variable(lens, "thickness", surface_number=6, min_val=42.1)
    problem.add_variable(lens, "thickness", surface_number=2, max_val=6.0)
    calls = _counted(problem)
    x = np.array([problem.variables[0].bounds[0], problem.variables[1].bounds[1]])

    opt._clamp_round_off(problem, x)

    assert float(lens.surfaces[6].thickness) == 42.1
    assert float(lens.surfaces[2].thickness) == 6.0
    assert calls == []


@pytest.mark.parametrize(("side", "gap"), [("min_val", 41.6), ("max_val", 42.6)])
def test_a_gap_left_outside_by_the_optimizer_is_left_alone(side, gap):
    """Mutation: x not asked, on either side."""
    lens = CookeTriplet()
    lens.updater.set_thickness(gap, 6)
    problem = OptimizationProblem()
    problem.add_variable(lens, "thickness", surface_number=6, **{side: 42.1})
    calls = _counted(problem)

    opt._clamp_round_off(problem, _scaled(problem))

    assert float(lens.surfaces[6].thickness) == gap
    assert calls == []


@pytest.mark.parametrize(
    ("bounds", "x"),
    [
        ({"min_val": -math.inf, "max_val": math.inf}, [3.0]),
        ({}, [3.0]),
        ({"min_val": 43.0}, [math.nan]),
        ({"min_val": 43.0}, None),
        ({"min_val": 43.0}, []),
        ({"min_val": 43.0}, [3.0, 3.0]),
    ],
    ids=["infinite", "none", "nan", "no-x", "short-x", "long-x"],
)
def test_nothing_to_set(bounds, x):
    lens = CookeTriplet()
    gap = float(lens.surfaces[6].thickness)
    problem = OptimizationProblem()
    problem.add_variable(lens, "thickness", surface_number=6, **bounds)
    calls = _counted(problem)

    opt._clamp_round_off(problem, None if x is None else np.array(x))

    assert float(lens.surfaces[6].thickness) == gap
    assert calls == []


def test_a_variable_without_bounds_is_not_read():
    """A material's value is no number."""
    variable = SimpleNamespace(
        type="material",
        min_val=None,
        max_val=None,
        variable=SimpleNamespace(get_value=object),
    )
    problem = SimpleNamespace(variables=[variable])

    opt._clamp_round_off(problem, np.array([0.0]))


def test_a_zoom_reads_no_gap_under_the_bound(session):
    """Mutations: only the first position's variables; get_thickness in the reading.

    At this bound the gap of the third position is stored under it without the
    clamp, and reads under it from the positions with the clamp.
    """
    position, bound = 2, 5.19
    handle = _load(session)
    lens = session._get(handle)
    g2, g4 = (float(lens.surfaces[k].thickness) for k in (2, 4))
    moves = (0.0, 0.313, 0.711)
    session.set_zoom(
        handle,
        [
            {"name": name, "gaps": {"2": g2 - d, "4": g4 + d}}
            for name, d in zip("wmt", moves, strict=True)
        ],
    )
    targets = (g2, g2 - 0.313, 0.5 * bound)
    answer = session.optimize(
        handle,
        [
            {"type": "thickness", "surface": 2, "min": bound},
            {"type": "radius", "surface": 1},
        ],
        [
            {
                "name": "center_thickness",
                "surface_number": 2,
                "target": target,
                "position": i,
            }
            for i, target in enumerate(targets)
        ],
        floors=None,
        maxiter=200,
    )
    assert answer["verdict"] == "pass"
    told = [row["gaps_after"]["2"] for row in answer["positions"]]
    assert bound <= told[position] < bound + 1e-9
    assert min(told) >= bound
    zoom = session._zooms[handle]
    assert zoom.gaps[position - 1][2] >= bound
    switched = position_lens(session._get(handle), zoom, position)
    assert float(switched.surfaces[2].thickness) >= bound


def test_two_stages_that_end_on_the_bound_stay_inside(session):
    """Mutation: the call left out."""
    handle = _load(session)
    session.set_surface(handle, 6, thickness=42.6)
    answer = session.optimize(
        handle,
        [{"type": "thickness", "surface": 6, "min": 42.3}],
        None,
        floors={"min_center_glass": 0.5},
        default_merit={"kind": "spot"},
        maxiter=300,
    )
    assert answer["verdict"] == "pass"
    assert [(stage["pass"], stage["floors"]) for stage in answer["stages"]] == [
        (1, "light"),
        (1, "firm"),
        (2, "light"),
        (2, "firm"),
    ]
    assert 42.3 <= _stored(session, handle, 6) < 42.3 + 1e-9


def test_stop_after_a_step_on_the_bound_stays_inside(monkeypatch):
    """Mutation: the call only on the path without a STOP."""
    lens = CookeTriplet()
    problem = _problem(lens, 42.1)
    token = CancelToken()
    stepped = []
    real = OptimizationProblem.update_optics

    def update_optics(self):
        if stepped:
            token.cancel()
        real(self)

    monkeypatch.setattr(OptimizationProblem, "update_optics", update_optics)
    observer = SimpleNamespace(
        on_start=lambda state: None,
        on_step=lambda state: stepped.append(float(lens.surfaces[6].thickness)),
        on_end=lambda state, result: None,
    )

    outcome = optimize_and_verify(
        problem, lens, "dls", cancel_token=token, observers=[observer]
    )

    assert outcome.verdict == "pass" and outcome.stop_reason == "cancelled"
    assert outcome.iterations == 1 and stepped[0] < 42.1
    assert 42.1 <= float(lens.surfaces[6].thickness) < 42.1 + 1e-9


def test_a_run_without_a_step_on_the_bound_stays_inside():
    """Mutation: the call only when the lens has moved."""
    lens = CookeTriplet()
    lens.updater.set_thickness(40.12, 6)
    problem = OptimizationProblem()
    problem.add_variable(lens, "thickness", surface_number=6, min_val=40.12)
    problem.add_operand(
        "total_track", target=10.0, weight=1.0, input_data={"optic": lens}
    )

    outcome = optimize_and_verify(problem, lens, "dls", maxiter=1)

    assert outcome.verdict == "pass" and outcome.iterations == 0
    assert outcome.merit_after == outcome.merit_before
    assert float(lens.surfaces[6].thickness) == 40.12


def test_stop_with_no_step_leaves_the_stored_gap():
    """Mutation: the call also after a STOP with no step."""
    lens = CookeTriplet()
    gap = float(np.nextafter(42.1, 0.0))
    lens.updater.set_thickness(gap, 6)
    problem = OptimizationProblem()
    problem.add_variable(lens, "thickness", surface_number=6, min_val=42.1)
    problem.add_operand(
        "total_track", target=10.0, weight=1.0, input_data={"optic": lens}
    )
    # the scaled number is on the scaled bound, so only the STOP keeps the gap
    assert _scaled(problem)[0] >= problem.variables[0].bounds[0]
    token = CancelToken()
    token.cancel()

    outcome = optimize_and_verify(problem, lens, "dls", cancel_token=token)

    assert outcome.stop_reason == "cancelled" and outcome.iterations == 0
    assert float(lens.surfaces[6].thickness) == gap


def test_a_raise_in_the_clamp_restores_the_lens(monkeypatch):
    """Mutation: the call outside the try."""

    def clamp(problem, x):
        raise RuntimeError("no clamp")

    monkeypatch.setattr(opt, "_clamp_round_off", clamp)
    lens = CookeTriplet()
    start = float(lens.surfaces[6].thickness)

    outcome = optimize_and_verify(_problem(lens, 42.1), lens, "dls", maxiter=60)

    assert outcome.verdict == "fail"
    assert outcome.why == (
        "reading the merit after the run raised RuntimeError: no clamp; restored"
    )
    assert float(lens.surfaces[6].thickness) == pytest.approx(start, rel=1e-9)


def test_the_merit_after_is_read_on_the_landed_lens(monkeypatch):
    """Mutation: the call behind the reading."""

    def run():
        lens = CookeTriplet()
        return optimize_and_verify(_problem(lens, 42.1), lens, "dls", maxiter=60)

    plain = run()

    def clamp(problem, x):
        optic = problem.variables[0].optic
        optic.updater.set_thickness(float(optic.surfaces[6].thickness) + 1.0, 6)
        problem.update_optics()

    monkeypatch.setattr(opt, "_clamp_round_off", clamp)
    moved = run()

    assert moved.merit_after != pytest.approx(plain.merit_after, rel=1e-6)


def test_another_optimizer_is_left_as_it_ends(monkeypatch):
    """Mutation: the call for every optimizer."""
    called = []
    monkeypatch.setattr(opt, "_clamp_round_off", lambda *args: called.append(args))
    lens = CookeTriplet()

    optimize_and_verify(_problem(lens, 42.1), lens, "least_squares", maxiter=5)

    assert called == []


def test_the_description_tells_of_the_bound():
    """Mutation: the sentence removed."""
    text = " ".join(DesignSession.optimize.__doc__.split())
    assert (
        "a variable that ends on its bound does not read outside it "
        "(1/radius may, by its last digit)." in text
    )
