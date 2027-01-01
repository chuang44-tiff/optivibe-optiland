"""The scaler that gives the optimizer a curvature, and the round-off check
of bounds it turns round.

Each test names the mutation it catches.
"""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem, minimize

pytestmark = pytest.mark.usefixtures("numpy_entry")

import optivibe_optiland.design.optimize as opt  # noqa: E402
from optivibe_optiland.design.optimize import optimize_and_verify  # noqa: E402

INF = float("inf")


def _singlet(front, back=INF):
    """A thin N-BK7 element with a stop behind it."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=np.inf)
    add(index=1, radius=front, thickness=4, material="N-BK7")
    add(index=2, radius=back, thickness=1)
    add(index=3, thickness=50, is_stop=True)
    add(index=4)
    lens.set_aperture("EPD", 5.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(0.5876, is_primary=True)
    return lens


def _radius(lens, surface=1) -> float:
    return float(np.ravel(lens.surfaces[surface].geometry.radius)[0])


def _problem(lens, negative=False, surface=1, **bounds):
    problem = OptimizationProblem()
    problem.add_variable(
        lens,
        "radius",
        surface_number=surface,
        scaler=opt.CurvatureScaler(negative),
        **bounds,
    )
    return problem


# -- the scaler ----------------------------------------------------------------


def test_the_optimizers_number_is_the_curvature():
    """Mutations: 0 taken for None; negative not asked."""
    positive = opt.CurvatureScaler()
    negative = opt.CurvatureScaler(negative=True)
    assert positive.scale(50.0) == 0.2
    assert positive.inverse_scale(0.2) == 50.0
    assert positive.scale(INF) == 0 and positive.scale(-INF) == 0
    assert positive.scale(0.0) == INF
    assert positive.inverse_scale(0.0) == INF
    assert negative.inverse_scale(0.0) == -INF
    assert negative.inverse_scale(-0.2) == -50.0
    assert positive.monotonic is False


@pytest.mark.parametrize(
    ("negative", "bounds", "scaled"),
    [
        (False, (50, 100), (0.1, 0.2)),
        (False, (50, None), (0.0, 0.2)),
        (False, (None, 100), (0.1, None)),
        (False, (0, 80), (0.125, None)),
        (False, (0, None), (0.0, None)),
        (False, (None, None), (None, None)),
        (True, (-100, -50), (-0.2, -0.1)),
        (True, (None, -50), (-0.2, 0.0)),
        (True, (-100, None), (None, -0.1)),
        (True, (-80, 0), (None, -0.125)),
        (True, (None, 0), (None, 0.0)),
        (True, (None, None), (None, None)),
    ],
)
def test_the_bounds_in_curvature(negative, bounds, scaled):
    """Mutations: each line of transform_bounds turned round; 0 taken for None."""
    assert opt.CurvatureScaler(negative).transform_bounds(*bounds) == scaled


@pytest.mark.parametrize(
    ("negative", "bounds"),
    [
        (False, (-1, 5)),
        (False, (None, 0)),
        (False, (-5, None)),
        (True, (0, None)),
        (True, (None, 5)),
        (True, (-5, 5)),
        (False, (None, -5)),
        (True, (5, None)),
    ],
)
def test_a_bound_on_the_wrong_side_is_an_error(negative, bounds):
    """Mutations: no check; a bound of 0 only refused, not one beyond it."""
    with pytest.raises(ValueError):
        opt.CurvatureScaler(negative).transform_bounds(*bounds)


@pytest.mark.parametrize("factor", [None, 3.0], ids=["alone", "multiplied"])
def test_a_number_of_the_backend_stays_one(set_test_backend, factor):
    """The values are the same on NumPy and Torch, and of that backend.

    Also through the scaler that multiplies by a variable's effect.
    """
    positive = opt.CurvatureScaler()
    negative = opt.CurvatureScaler(negative=True)
    if factor is not None:
        positive = opt._EffectScaler(positive, factor)
        negative = opt._EffectScaler(negative, factor)
    by = factor or 1.0
    pairs = [
        (positive.scale(be.array(50.0)), 0.2 * by),
        (positive.inverse_scale(be.array(0.2 * by)), 50.0),
        (negative.scale(be.array(-50.0)), -0.2 * by),
        (negative.inverse_scale(be.array(-0.2 * by)), -50.0),
        *zip(
            positive.transform_bounds(be.array(50.0), be.array(100.0)),
            (0.1 * by, 0.2 * by),
            strict=True,
        ),
        *zip(
            negative.transform_bounds(be.array(-100.0), be.array(-50.0)),
            (-0.2 * by, -0.1 * by),
            strict=True,
        ),
    ]
    for result, expected in pairs:
        assert type(result).__module__.split(".")[0] == be.get_backend()
        assert float(result) == pytest.approx(expected, rel=1e-12)


# -- the round-off check -------------------------------------------------------


# 10 / (10 / b) is under 30.1 and over 30.5: a number on the scaled bound reads
# outside the bound unless the bound is written back
@pytest.mark.parametrize(
    ("negative", "bounds", "bound", "outside"),
    [
        (False, {"min_val": 30.1, "max_val": 90.0}, 30.1, 30.0999999),
        (False, {"min_val": 60.2}, 60.2, 60.1999999),
        (False, {"max_val": 30.5}, 30.5, 30.5000001),
        (False, {"min_val": 5.0, "max_val": 30.5}, 30.5, 30.5000001),
        (True, {"max_val": -60.2}, -60.2, -60.1999999),
        (True, {"min_val": -30.5}, -30.5, -30.5000001),
        (True, {"min_val": -30.5, "max_val": -5.0}, -30.5, -30.5000001),
    ],
    ids=["min of two", "min", "max", "max of two"]
    + ["negative max", "negative min", "negative min of two"],
)
def test_round_off_over_a_turned_bound_is_written_back(
    negative, bounds, bound, outside
):
    """Mutation: the min asks the scaled min, the max the scaled max."""
    lens = _singlet(outside)
    problem = _problem(lens, negative, **bounds)
    opt._clamp_round_off(problem, [10.0 / bound])
    assert _radius(lens) == bound


def test_a_number_beyond_its_scaled_bound_is_no_round_off():
    """Mutation: one of the two scaled bounds not asked."""
    for bounds, number in (({"min_val": 30.0}, 0.4), ({"max_val": 30.0}, 0.3)):
        start = 25.0 if "min_val" in bounds else 33.0
        lens = _singlet(start)
        opt._clamp_round_off(_problem(lens, **bounds), [number])
        assert _radius(lens) == start


@pytest.mark.parametrize(
    ("negative", "flat", "bounds"),
    [
        (False, -INF, {"min_val": 50.0}),
        (False, -INF, {"min_val": 0.0}),
        (True, INF, {"max_val": -50.0}),
        (True, INF, {"max_val": 0.0}),
    ],
)
def test_a_flat_radius_outside_its_bound_is_no_round_off(negative, flat, bounds):
    """Mutation: a value that is not finite is not asked in _clamp_round_off.

    A run writes its own number back first, which gives a flat surface the sign
    of its side, so the check is asked for directly.
    """
    lens = _singlet(40.0)
    lens.updater.set_radius(flat, 2)
    problem = _problem(lens, negative, surface=2, **bounds)
    opt._clamp_round_off(problem, [0.0])
    assert _radius(lens, 2) == flat


@pytest.mark.parametrize(
    ("start", "target", "negative", "bounds", "bound"),
    [
        (40.0, 40.0, False, {"min_val": 30.1, "max_val": 90.0}, 30.1),
        (70.0, 100.0, False, {"min_val": 60.2}, 60.2),
        (25.0, 100.0, False, {"max_val": 30.5}, 30.5),
        (-70.0, -100.0, True, {"max_val": -60.2}, -60.2),
        (-25.0, -100.0, True, {"min_val": -30.5}, -30.5),
    ],
    ids=["min of two", "min", "max", "negative max", "negative min"],
)
def test_a_run_that_ends_on_a_bound_reads_the_bound(
    start, target, negative, bounds, bound
):
    """Mutation: _clamp_round_off left as it was (raises or reads outside)."""
    lens = _singlet(start)
    problem = _problem(lens, negative, **bounds)
    problem.add_operand("f2", target=target, weight=1.0, input_data={"optic": lens})
    outcome = optimize_and_verify(problem, lens, "dls")
    assert outcome.verdict == "pass", outcome.why
    assert _radius(lens) == bound


def test_a_run_without_bounds_passes_through_flat():
    """Mutation: the bounds of a free radius not (None, None)."""
    # the back face has power of its own, so that f2 is smooth through a flat front
    lens = _singlet(200.0, back=-60.0)
    problem = _problem(lens)
    problem.add_operand("f2", target=300.0, weight=1.0, input_data={"optic": lens})
    minimize(problem, "dls", disp=False)
    assert _radius(lens) < 0
    assert float(np.ravel(lens.paraxial.f2())[0]) == pytest.approx(300.0, rel=1e-6)
