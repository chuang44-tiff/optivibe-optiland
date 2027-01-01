"""``scale_by_effect``: every variable scaled by its effect on the merit rows.

Each test names the mutation it catches.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import optiland.backend as be
from optiland.optimization import CancelToken, OptimizationProblem
from optiland.optimization.evaluators import FiniteDiffEvaluator
from optiland.optimization.scaling import LinearScaler
from optiland.samples.objectives import CookeTriplet

pytestmark = pytest.mark.usefixtures("numpy_entry")

import optivibe_optiland.design.optimize as opt  # noqa: E402
from optivibe_optiland.design.optimize import (  # noqa: E402
    optimize_and_verify,
    scale_by_effect,
)

INF = float("inf")


def _value(value) -> float:
    return float(np.ravel(be.to_numpy(value))[0])


def _radius(lens, surface) -> float:
    return _value(lens.surfaces[surface].geometry.radius)


def _f2(problem, lens, target=52.0):
    problem.add_operand("f2", target=target, weight=1.0, input_data={"optic": lens})


def _three(**bounds):
    """A strong radius, a weaker one, and the back gap, which f2 does not see."""
    lens = CookeTriplet()
    problem = OptimizationProblem()
    problem.add_variable(lens, "radius", surface_number=1)
    problem.add_variable(lens, "radius", surface_number=4)
    problem.add_variable(lens, "thickness", surface_number=6, **bounds)
    _f2(problem, lens)
    return lens, problem


def _scalers(problem):
    return [variable.variable.scaler for variable in problem.variables]


def _same(before, lens) -> bool:
    return opt._differences(before, lens.to_dict()) == []


def _on_call(problem, number, act):
    """Call ``act`` in the ``number``-th reading of the residuals."""
    own = problem.residual_vector
    calls = []

    def residual_vector():
        calls.append(1)
        if len(calls) == number:
            act()
        return own()

    problem.residual_vector = residual_vector
    return calls


def _initials(problem):
    return [variable.initial_value for variable in problem.variables]


def _norms(problem):
    evaluator = FiniteDiffEvaluator(problem)
    x = evaluator.read_x()
    jacobian = evaluator.jacobian(x, r0=evaluator.residuals(x))
    return np.linalg.norm(jacobian, axis=0)


# -- the effects ---------------------------------------------------------------


def test_every_column_has_norm_1_and_one_without_effect_a_thousandth():
    """Mutations: the factor turned round; the least effect left out."""
    lens, problem = _three()
    norms = _norms(problem)
    assert norms[0] > norms[1] > 1 and norms[2] == 0
    values = [_value(variable.value) for variable in problem.variables]
    assert scale_by_effect(problem, [lens]) == (4, False)
    effects = [norms[0], norms[1], norms[0] / 1000]
    now = [_value(variable.value) for variable in problem.variables]
    assert now == pytest.approx(
        [value * effect for value, effect in zip(values, effects, strict=True)],
        rel=1e-6,
    )
    assert _norms(problem) == pytest.approx([1, 1, 0], rel=1e-4)


@pytest.mark.parametrize(
    ("radius", "negative", "bounds"),
    [
        (40.0, False, {"min_val": 30.0, "max_val": 90.0}),
        (40.0, False, {"min_val": 30.0}),
        (40.0, False, {"max_val": 90.0}),
        (-40.0, True, {"max_val": -30.0}),
        (40.0, False, {}),
    ],
    ids=["two", "min", "max", "negative", "none"],
)
def test_the_bounds_are_scaled_with_the_value(radius, negative, bounds):
    """Mutation: the bounds not scaled."""
    lens = CookeTriplet()
    lens.updater.set_radius(radius, 1)
    problem = OptimizationProblem()
    scaler = opt.CurvatureScaler(negative)
    problem.add_variable(
        lens, "radius", surface_number=1, scaler=scaler, **bounds
    )
    _f2(problem, lens)
    (variable,) = problem.variables
    value, limits = variable.value, variable.bounds
    scale_by_effect(problem, [lens])
    effect = variable.value / value
    assert effect != pytest.approx(1)
    assert [bound is None for bound in variable.bounds] == [
        bound is None for bound in limits
    ]
    for old, new in zip(limits, variable.bounds, strict=True):
        if old is not None:
            assert new == pytest.approx(old * effect, rel=1e-12)
    # in mm, the number on a scaled bound is still a bound
    for number in variable.bounds:
        if number:
            mm = variable.variable.inverse_scale(number)
            assert any(mm == pytest.approx(b, rel=1e-12) for b in bounds.values())
    assert variable.variable.inverse_scale(variable.value) == pytest.approx(radius)


def test_the_new_scaler_is_monotonic_as_the_old_one_is():
    """Mutation: always True."""
    lens, problem = _exact()
    scale_by_effect(problem, [lens])
    linear, curvature, _ = _scalers(problem)
    assert linear.monotonic is True and curvature.monotonic is False


def test_a_scaled_run_stops_on_the_bound_in_mm():
    """Mutation: the bounds not scaled."""
    lens, problem = _three(min_val=40.0)
    problem.add_operand(
        "total_track", target=1.0, weight=1.0, input_data={"optic": lens}
    )
    scale_by_effect(problem, [lens])
    optimize_and_verify(problem, lens, "dls")
    assert _value(lens.surfaces[6].thickness) == pytest.approx(40.0, abs=1e-6)
    assert _value(lens.surfaces[6].thickness) >= 40.0


# -- when nothing is set -------------------------------------------------------


def _made_up(monkeypatch, columns):
    """The Jacobian of the run is ``columns``, one per variable."""

    class Evaluator(FiniteDiffEvaluator):
        def jacobian(self, x, r0=None):
            return np.array(columns, dtype=float).reshape(len(columns), -1).T

    monkeypatch.setattr(opt, "FiniteDiffEvaluator", Evaluator)


def _conics(lens, values, **bounds):
    """One conic variable per value; conic 0 stays 0 whatever multiplies it."""
    problem = OptimizationProblem()
    for surface, value in enumerate(values, start=1):
        lens.surfaces[surface].geometry.k = value
        problem.add_variable(lens, "conic", surface_number=surface, **bounds)
    _f2(problem, lens)
    return problem


@pytest.mark.parametrize(
    ("columns", "values", "bounds"),
    [
        ([0.0, 0.0], [0.0, 0.0], {}),
        ([[1.7e308, 1.7e308], [1.0, 1.0]], [0.0, 0.0], {}),
        ([1e-322, 0.0], [0.0, 0.0], {}),
        ([1.0, 1e308], [1.0, 5.0], {}),
        ([1e-300, 1e-300], [0.0, 1e-30], {}),
        ([1.0, 1e10], [0.0, 0.0], {"max_val": 1e300}),
        ([1e-300, 1e-300], [0.0, 0.0], {"min_val": -1e-30}),
    ],
    ids=["all 0", "not finite", "a thousandth of it 0", "a number to inf"]
    + ["a number to 0", "a bound to inf", "a bound to 0"],
)
def test_no_scaler_is_set_when_one_cannot_be(monkeypatch, columns, values, bounds):
    """Mutations: each guard left out; the scalers set one by one."""
    lens = CookeTriplet()
    problem = _conics(lens, values, **bounds)
    _made_up(monkeypatch, columns)
    own = _scalers(problem)
    initials = _initials(problem)
    before = lens.to_dict()
    assert scale_by_effect(problem, [lens]) == (0, False)  # none is traced
    assert _scalers(problem) == own
    assert _initials(problem) == initials
    assert _same(before, lens)


@pytest.mark.parametrize(
    ("columns", "created"),
    [([1.0, 1e308], 5.0), ([1e-300, 1e-300], 1e-30)],
    ids=["to inf", "to 0"],
)
def test_no_scaler_is_set_when_an_initial_value_cannot_be(
    monkeypatch, columns, created
):
    """Mutation: the initial value not tried."""
    lens = CookeTriplet()
    problem = _conics(lens, [0.0, created])
    lens.surfaces[2].geometry.k = 0.0  # moved since: only initial_value is not 0
    _made_up(monkeypatch, columns)
    own = _scalers(problem)
    initials = _initials(problem)
    scale_by_effect(problem, [lens])
    assert _scalers(problem) == own
    assert _initials(problem) == initials


def test_a_made_up_column_that_is_fine_is_set(monkeypatch):
    """The stand-in of the test above does reach the scalers."""
    lens = CookeTriplet()
    problem = _conics(lens, [0.0, 5.0])
    _made_up(monkeypatch, [1.0, 2.0])
    scale_by_effect(problem, [lens])
    assert [v.value for v in problem.variables] == [0.0, 10.0]


def test_a_problem_without_variables():
    """Mutation: the guard left out."""
    lens = CookeTriplet()
    problem = OptimizationProblem()
    _f2(problem, lens)
    assert scale_by_effect(problem, [lens]) == (0, False)


def test_a_problem_cannot_be_scaled_twice():
    """Mutation: the guard left out."""
    lens, problem = _three()
    scale_by_effect(problem, [lens])
    own = _scalers(problem)
    with pytest.raises(ValueError, match="already scaled"):
        scale_by_effect(problem, [lens])
    assert _scalers(problem) == own


@pytest.mark.parametrize(
    "columns", [[1e200, 1e200], [1e-200, 1e-200]], ids=["overflow", "vanish"]
)
def test_a_column_whose_squares_leave_the_floats_is_scaled(monkeypatch, columns):
    """Mutation: the norm as the root of the sum of squares."""
    lens = CookeTriplet()
    problem = _conics(lens, [5.0])
    _made_up(monkeypatch, [columns])
    scale_by_effect(problem, [lens])
    (variable,) = problem.variables
    assert variable.value == pytest.approx(5.0 * math.hypot(*columns), rel=1e-12)


def test_an_infinite_number_of_optilands_scaler_stops_no_other():
    """Mutation: a number that is not finite must stay finite."""
    lens = CookeTriplet()
    lens.updater.set_radius(INF, 2)
    problem = OptimizationProblem()
    problem.add_variable(lens, "radius", surface_number=1)
    problem.add_variable(lens, "radius", surface_number=2)
    _f2(problem, lens)
    first, flat = _scalers(problem)
    assert problem.variables[1].value == INF
    scale_by_effect(problem, [lens])
    assert _scalers(problem)[0] is not first and _scalers(problem)[1] is not flat
    assert _radius(lens, 2) == INF


@pytest.mark.parametrize(
    ("radius", "negative", "bounds"),
    [
        (40.0, False, {"min_val": 0.0}),
        (-40.0, True, {"max_val": 0.0}),
        (-40.0, True, {"min_val": -90.0, "max_val": -30.0}),
        (-40.0, True, {"min_val": -90.0}),
        (INF, False, {"min_val": 30.0}),
        (-INF, True, {"max_val": -30.0}),
    ],
    ids=["min 0", "max 0", "negative two", "negative min", "flat", "negative flat"],
)
def test_the_two_scalers_together(radius, negative, bounds):
    """Mutation: a bound of 0 taken for None in the multiplying scaler."""
    lens = CookeTriplet()
    lens.updater.set_radius(radius, 1)
    problem = OptimizationProblem()
    scaler = opt.CurvatureScaler(negative)
    problem.add_variable(lens, "radius", surface_number=1, scaler=scaler, **bounds)
    _f2(problem, lens)
    (variable,) = problem.variables
    limits = variable.bounds
    effect = _norms(problem)[0]  # the only variable: its effect is its norm
    scale_by_effect(problem, [lens])
    assert variable.bounds == tuple(
        None if bound is None else pytest.approx(bound * effect) for bound in limits
    )
    assert _radius(lens, 1) == radius
    if math.isinf(radius):
        assert variable.value == 0
        assert variable.variable.inverse_scale(variable.value) == radius


@pytest.mark.parametrize(
    ("kind", "keys"),
    [
        ("decenter", {"axis": "x"}),
        ("nurbs_control_point", {"coeff_index": (0, 1, 1)}),
        ("nurbs_weight", {"coeff_index": (1, 1)}),
    ],
)
def test_a_variable_optiland_scales_itself_keeps_its_scaler(monkeypatch, kind, keys):
    """Mutations: it gets the new scaler, or its initial_value the effect."""
    lens = CookeTriplet()
    lens.surfaces.remove(1)
    lens.surfaces.add(
        index=1, surface_type="nurbs", radius=22.0, thickness=3.26, material="SK16"
    )
    geometry = lens.surfaces[1].geometry
    geometry.P = np.full((3, 3, 3), 0.1)
    geometry.W = np.full((3, 3), 0.5)
    geometry.cs.x = 0.1
    problem = OptimizationProblem()
    problem.add_variable(lens, kind, surface_number=1, **keys)
    problem.add_variable(lens, "radius", surface_number=4)
    _f2(problem, lens)
    _made_up(monkeypatch, [3.0, 2.0])  # an effect of 3 for the one left alone
    own, radius = _scalers(problem)
    kept = problem.variables[0]
    value = _value(kept.value)
    scale_by_effect(problem, [lens])
    assert kept.variable.scaler is own
    assert problem.variables[1].variable.scaler is not radius
    assert _value(kept.value) == value
    kept.update(value + 0.3)
    kept.reset()
    assert _value(kept.value) == value


def test_a_scaled_variable_beside_an_unscaled_one_is_refused_too():
    """Mutation: refused only when every variable is scaled."""
    lens = CookeTriplet()
    problem = OptimizationProblem()
    problem.add_variable(lens, "decenter", surface_number=1, axis="x")
    problem.add_variable(lens, "radius", surface_number=1)
    _f2(problem, lens)
    scale_by_effect(problem, [lens])
    with pytest.raises(ValueError, match="already scaled"):
        scale_by_effect(problem, [lens])


def test_reset_goes_back_to_the_start():
    """Mutations: initial_value left in the old scale, or taken from the lens."""
    lens = CookeTriplet()
    problem = OptimizationProblem()
    problem.add_variable(lens, "radius", surface_number=1)
    problem.add_variable(
        lens, "radius", surface_number=4, scaler=opt.CurvatureScaler(negative=True)
    )
    problem.add_variable(lens, "thickness", surface_number=6)
    _f2(problem, lens)
    before = lens.to_dict()
    # moved since add_variable: initial_value is not the value scaling starts from
    lens.updater.set_radius(_radius(lens, 1) * 1.1, 1)
    scale_by_effect(problem, [lens])
    lens.updater.set_radius(_radius(lens, 1) * 1.2, 1)
    lens.updater.set_radius(_radius(lens, 4) * 1.2, 4)
    lens.updater.set_thickness(30.0, 6)
    for variable in problem.variables:
        variable.reset()
    problem.update_optics()
    assert _same(before, lens)


# -- the count and the way back ------------------------------------------------


# Optiland's own way there and back misses the last digit of 30.1 and 0.7, and
# it reads a gap of 0.7, a difference of positions, with another last digit
def _exact():
    """A radius and a gap on their bounds, and a flat surface on the minus side."""
    lens = CookeTriplet()
    lens.updater.set_radius(30.1, 1)
    lens.updater.set_radius(-INF, 2)
    lens.updater.set_thickness(0.7, 6)
    problem = OptimizationProblem()
    problem.add_variable(lens, "radius", surface_number=1, min_val=30.1)
    problem.add_variable(
        lens,
        "radius",
        surface_number=2,
        scaler=opt.CurvatureScaler(negative=True),
    )
    problem.add_variable(lens, "thickness", surface_number=6, max_val=0.7)
    _f2(problem, lens)
    for scaler, value in ((LinearScaler(1 / 100, -1), 30.1),
                          (LinearScaler(1 / 10, -1), 0.7)):
        assert scaler.inverse_scale(scaler.scale(value)) != value
    assert _value(lens.surfaces[6].thickness) == 0.7
    assert _value(problem.variables[2].variable.get_value()) != 0.7
    return lens, problem


def _assert_exact(lens):
    assert _radius(lens, 1) == 30.1
    assert _radius(lens, 2) == -INF
    assert _value(lens.surfaces[6].thickness) == 0.7


def test_the_lens_is_given_back_exactly():
    """Mutation: the way back left to Optiland."""
    lens, problem = _exact()
    assert scale_by_effect(problem, [lens]) == (4, False)
    _assert_exact(lens)


# the evaluation that STOP ends is counted; the point itself (call 1) and the last
# column are followed by none that is begun
@pytest.mark.parametrize(("call", "evaluations"), [(1, 1), (2, 3), (3, 4), (4, 4)])
def test_a_stop_in_each_column_changes_nothing(call, evaluations):
    """Mutations: n + 1 fixed; the way back left to Optiland."""
    lens, problem = _exact()
    before = lens.to_dict()
    own = _scalers(problem)
    token = CancelToken()
    _on_call(problem, call, token.cancel)
    assert scale_by_effect(problem, [lens], token) == (evaluations, True)
    assert _scalers(problem) == own
    assert _same(before, lens)
    _assert_exact(lens)
    assert "update_optics" not in problem.__dict__


def _follower():
    """Two radii, and surface 2 picked up as the first one times -1."""
    lens = CookeTriplet()
    lens.updater.set_radius(30.1, 1)
    lens.pickups.add(
        source_surface_idx=1, attr_type="radius", target_surface_idx=2, scale=-1
    )
    lens.updater.update()
    problem = OptimizationProblem()
    problem.add_variable(lens, "radius", surface_number=1)
    problem.add_variable(lens, "radius", surface_number=4)
    _f2(problem, lens)
    assert _radius(lens, 2) == -30.1
    return lens, problem


@pytest.mark.parametrize("call", [None, 2], ids=["to the end", "stop in a column"])
def test_what_follows_a_variable_is_given_back_too(call):
    """Mutation: the optics not updated after the values are written back."""
    lens, problem = _follower()
    # the premise: writing the variable back alone leaves the follower behind
    first = problem.variables[0]
    first.update(first.value)
    problem.update_optics()
    first.variable.update_value(30.1)
    assert _radius(lens, 1) == 30.1 and _radius(lens, 2) != -30.1
    problem.update_optics()

    before = lens.to_dict()
    token = CancelToken()
    _on_call(problem, call, token.cancel)
    assert scale_by_effect(problem, [lens], token)[1] is (call is not None)
    assert _radius(lens, 1) == 30.1 and _radius(lens, 2) == -30.1
    assert _same(before, lens)


def test_a_stop_before_it_traces_nothing():
    """Mutation: the token not asked before the first trace."""
    lens, problem = _exact()
    own = _scalers(problem)
    token = CancelToken()
    token.cancel()
    calls = _on_call(problem, 0, None)
    assert scale_by_effect(problem, [lens], token) == (0, True)
    assert calls == [] and _scalers(problem) == own
    _assert_exact(lens)


def test_an_exception_changes_nothing(monkeypatch):
    """Mutation: the way back only after an end without an exception."""
    lens, problem = _exact()
    own = _scalers(problem)

    class Evaluator(FiniteDiffEvaluator):
        def jacobian(self, x, r0=None):
            self.write_x(x + 0.1)
            raise RuntimeError("boom")

    monkeypatch.setattr(opt, "FiniteDiffEvaluator", Evaluator)
    with pytest.raises(RuntimeError, match="boom"):
        scale_by_effect(problem, [lens])
    assert _scalers(problem) == own
    _assert_exact(lens)


def test_a_column_that_fails_forward_is_counted():
    """Mutation: n + 1 fixed."""
    lens, problem = _three()
    start = _radius(lens, 1)
    own = problem.residual_vector

    def residual_vector():
        rows = own()
        return rows * np.nan if _radius(lens, 1) > start * (1 + 1e-10) else rows

    problem.residual_vector = residual_vector
    assert scale_by_effect(problem, [lens]) == (5, False)


# -- aiming and backends -------------------------------------------------------


def test_the_jacobian_runs_under_the_aiming_of_the_run():
    """Mutations: without _fast_aiming; only the problem's first lens."""
    lenses = [CookeTriplet(), CookeTriplet()]
    for lens in lenses:
        lens.ray_tracer.set_aiming("robust")
    before = [dict(lens.ray_tracer.ray_aiming_config) for lens in lenses]
    problem = OptimizationProblem()
    for lens in lenses:
        problem.add_variable(lens, "radius", surface_number=1)
        problem.add_default_merit(lens, "spot")
    problem.enable_batching()
    seen = []
    own = problem.residual_vector

    def residual_vector():
        seen.append([x.ray_tracer.ray_aiming_config["mode"] for x in lenses])
        return own()

    problem.residual_vector = residual_vector
    assert scale_by_effect(problem, lenses) == (3, False)
    # the two readings of the aiming check, then the Jacobian
    assert seen[2:] == [["iterative", "iterative"]] * 3
    assert [dict(x.ray_tracer.ray_aiming_config) for x in lenses] == before


def test_it_computes_on_numpy_and_restores_the_backend(set_test_backend):
    """Mutation: not on NumPy."""
    entry = be.get_backend()
    be.set_backend("numpy")
    lens, problem = _three()  # built on NumPy, as the helpers are given lenses
    be.set_backend(entry)
    seen = []
    own = problem.residual_vector

    def residual_vector():
        seen.append(be.get_backend())
        return own()

    problem.residual_vector = residual_vector
    assert scale_by_effect(problem, [lens]) == (4, False)
    assert set(seen) == {"numpy"} and be.get_backend() == entry


# -- the run behind it ---------------------------------------------------------


def _scaled_run_lens():
    """A Cooke triplet off its optimum, scaled: a radius as curvature and a gap."""
    lens = CookeTriplet()
    lens.updater.set_radius(_radius(lens, 1) * 1.15, 1)
    problem = OptimizationProblem()
    problem.add_variable(
        lens, "radius", surface_number=1, scaler=opt.CurvatureScaler()
    )
    problem.add_variable(lens, "thickness", surface_number=6)
    problem.add_default_merit(lens, "spot")
    before = lens.to_dict()
    scale_by_effect(problem, [lens])
    return lens, problem, before


def test_a_stop_with_no_step_gives_the_start():
    """Mutation: the scalers set after the start values were read."""
    lens, problem, before = _scaled_run_lens()
    token = CancelToken()
    _on_call(problem, 2, token.cancel)
    outcome = optimize_and_verify(problem, lens, "dls", cancel_token=token)
    assert outcome.iterations == 0 and outcome.stop_reason == "cancelled"
    assert not outcome.restore_incomplete and _same(before, lens)


def test_a_stop_after_a_step_gives_the_steps_lens():
    """Mutation: the step's numbers written back through the old scalers."""
    lens, problem, before = _scaled_run_lens()
    token = CancelToken()
    steps = []

    class Stop:
        def on_start(self, state):
            pass

        def on_step(self, state):
            steps.append(lens.to_dict())
            token.cancel()

        def on_end(self, state, result):
            pass

    outcome = optimize_and_verify(
        problem, lens, "dls", cancel_token=token, observers=[Stop()]
    )
    assert outcome.iterations == 1 and outcome.verdict == "pass", outcome.why
    assert not _same(before, lens) and _same(steps[0], lens)


def test_an_exception_of_the_optimizer_gives_the_start(monkeypatch):
    """Mutation: the scalers set after the start values were read."""
    lens, problem, before = _scaled_run_lens()

    def boom(problem, method, **kwargs):
        lens.updater.set_radius(99.0, 1)
        raise RuntimeError("boom")

    monkeypatch.setattr(opt, "minimize", boom)
    outcome = optimize_and_verify(problem, lens, "dls")
    assert outcome.verdict == "fail" and not outcome.restore_incomplete
    assert _same(before, lens)


def test_a_run_without_a_step_gives_the_start():
    """Mutation: the scalers set after the start values were read."""
    lens, problem, before = _scaled_run_lens()
    readings = []
    outcome = optimize_and_verify(
        problem, lens, "dls", maxiter=1, quality=lambda: readings.append(1) or 1.0
    )
    assert outcome.iterations == 0 and outcome.verdict == "pass", outcome.why
    assert _same(before, lens)
    assert len(readings) == 1  # known to stand at the start: nothing read again
