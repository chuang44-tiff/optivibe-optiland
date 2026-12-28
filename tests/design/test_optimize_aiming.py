"""optimize with real ray aiming: iterative aiming for a robust lens when both
give the same start rows, and no policy of ours for the slopes.

The lenses are Optiland's samples, the problems are batched. Where a test patches
``residual_vector``, ``sum_squared`` or ``minimize``, it says so by its stubs.
"""

from __future__ import annotations

import numpy as np
import pytest

from optiland.optimization import CancelToken, OptimizationProblem
from optiland.samples.objectives import CookeTriplet, WideAngle170FOV

pytestmark = pytest.mark.usefixtures("numpy_entry")

import optivibe_optiland.design.optimize as opt  # noqa: E402
from optivibe_optiland.design.optimize import optimize_and_verify  # noqa: E402

from test_optimize_dls import _FakeResult  # noqa: E402

# A config of its own with every kind of key: what must come back after a run.
ROBUST = {"max_iter": 7, "tol": 1e-5, "cache": True}
# What the run of such a lens has while the rows of iterative aiming agree.
SWITCHED = {"mode": "iterative", "max_iter": 7, "tol": 1e-5}


def _lens(mode="robust", **keys):
    """A Cooke triplet off its optimum, with the given aiming."""
    lens = CookeTriplet()
    radius = float(np.ravel(lens.surfaces[1].geometry.radius)[0])
    lens.updater.set_radius(radius * 1.1, 1)
    lens.ray_tracer.set_aiming(mode, **keys)
    return lens


def _problem(*lenses):
    """A batched spot merit on every lens, with the first radius of each free."""
    problem = OptimizationProblem()
    for lens in lenses:
        problem.add_default_merit(lens, "spot")
        problem.add_variable(lens, "radius", surface_number=1)
    problem.enable_batching()
    return problem


def _config(lens):
    return dict(lens.ray_tracer.ray_aiming_config)


def _rows(problem):
    return np.ravel(problem.residual_vector()).copy()


def _stub(monkeypatch, lenses, then=None):
    """``minimize`` replaced: record what it was given and each lens's config."""
    seen = {}

    def fake(problem, method, **kwargs):
        seen["kwargs"] = kwargs
        seen["configs"] = [_config(lens) for lens in lenses]
        if then is not None:
            then(problem)
        return _FakeResult(nit=1)

    monkeypatch.setattr(opt, "minimize", fake)
    return seen


def _by_mode(problem, lens, robust, iterative):
    """``residual_vector`` replaced: the rows depend on the lens's aiming only."""
    rows = {"robust": robust, "iterative": iterative}

    def residual_vector():
        value = rows[_config(lens)["mode"]]
        if isinstance(value, BaseException):
            raise value
        return np.array(value, dtype=float)

    problem.residual_vector = residual_vector


# --- the policy --------------------------------------------------------------


@pytest.mark.parametrize("mode", ["robust", "iterative"])
def test_a_lens_with_real_aiming_gets_no_policy(monkeypatch, mode):
    """Mutation: a policy is passed."""
    lens = _lens(mode)
    seen = _stub(monkeypatch, [lens])
    optimize_and_verify(_problem(lens), lens, "dls")
    assert "aim_policy" not in seen["kwargs"]


def test_a_paraxial_lens_gets_no_policy_and_keeps_its_aiming(monkeypatch):
    """Mutation: the policy is passed whatever the aiming."""
    lens = _lens("paraxial")
    before = _config(lens)
    seen = _stub(monkeypatch, [lens])
    optimize_and_verify(_problem(lens), lens, "dls")
    assert "aim_policy" not in seen["kwargs"]
    assert seen["configs"] == [before]


@pytest.mark.parametrize("policy", ["frozen", "exact"])
def test_a_policy_of_the_caller_wins(monkeypatch, policy):
    """Mutations: the caller's policy is dropped; it is overwritten."""
    lens = _lens()
    seen = _stub(monkeypatch, [lens])
    optimize_and_verify(_problem(lens), lens, "dls", aim_policy=policy)
    assert seen["kwargs"]["aim_policy"] == policy


@pytest.mark.parametrize(
    "modes",
    [
        ("paraxial", "iterative"),
        ("robust", "paraxial"),
        ("robust", "iterative"),
        ("iterative", "robust"),
    ],
)
def test_no_position_gets_a_policy_and_all_must_be_robust(monkeypatch, modes):
    """Mutations: a policy is passed for any position with real aiming; one
    robust lens is enough for the switch.
    """
    lenses = [_lens(mode) for mode in modes]
    before = [_config(lens) for lens in lenses]
    seen = _stub(monkeypatch, lenses)
    optimize_and_verify(
        _problem(*lenses),
        lenses[0],
        "dls",
        positions={"a": lenses[0], "b": lenses[1]},
    )
    assert "aim_policy" not in seen["kwargs"]
    assert seen["configs"] == before
    assert [_config(lens) for lens in lenses] == before


def test_least_squares_on_a_robust_lens_is_left_alone(monkeypatch):
    """Mutation: the switch is made for every optimizer."""
    lens = _lens(**ROBUST)
    before = _config(lens)
    seen = {}

    class _Stub:
        def __init__(self, problem):
            pass

        def optimize(self, **kwargs):
            seen.update(kwargs=kwargs, config=_config(lens))
            return _FakeResult()

    monkeypatch.setattr(opt, "LeastSquares", _Stub)
    optimize_and_verify(_problem(lens), lens, "least_squares")
    assert "aim_policy" not in seen["kwargs"]
    assert seen["config"] == before


# --- the switch --------------------------------------------------------------


def test_a_robust_lens_runs_with_iterative_aiming_when_the_rows_agree(monkeypatch):
    """Mutations: never switched; the whole config is passed on (``cache``); the
    lens's own ``max_iter`` and ``tol`` are dropped.
    """
    lens = _lens(**ROBUST)
    before = _config(lens)
    seen = _stub(monkeypatch, [lens])
    optimize_and_verify(_problem(lens), lens, "dls")
    assert seen["configs"] == [SWITCHED]
    assert _config(lens) == before


def test_no_switch_when_iterative_cannot_trace_the_lens(monkeypatch):
    """The 170 degree sample: a batched row that fails is NaN.

    Mutation: switched without the check of the rows.
    """
    lens = WideAngle170FOV()
    lens.ray_tracer.set_aiming("robust")
    before = _config(lens)
    problem = _problem(lens)
    assert np.isfinite(_rows(problem)).all()
    lens.ray_tracer.set_aiming("iterative")
    assert not np.isfinite(_rows(problem)).all()
    lens.ray_tracer.ray_aiming_config = dict(before)
    seen = _stub(monkeypatch, [lens])
    optimize_and_verify(problem, lens, "dls")
    assert seen["configs"] == [before]
    assert "aim_policy" not in seen["kwargs"]


@pytest.mark.parametrize(
    ("robust", "iterative"),
    [
        ([1.0, 1.0], ValueError("Iterative aimer failed to converge.")),
        ([1.0, 1.0], [np.nan, 1.0]),
        ([np.inf, 1.0], [1.0, 1.0]),
        ([1000.0, 0.01], [1000.0, 0.0102]),
        ([1.0, 1.0], [1.0]),
        ([1.0], [0.99]),
        ([0.0], [2e-6]),
        ([100.0], [100.02]),
    ],
    ids=[
        "raises",
        "nan",
        "infinite_robust",
        "small_row_under_a_heavy_one",
        "shape",
        "iterative_below",
        "above_the_absolute_part",
        "above_the_relative_part",
    ],
)
def test_no_switch_for_rows_that_cannot_be_trusted(monkeypatch, robust, iterative):
    """Patched rows. Mutations: the raise is not caught; rows are refused only when
    one is beyond the bound (NaN passes); no finite check; the sums of squares are
    compared instead of each row; the shapes are not compared; the difference is
    taken without ``abs``; either part of the bound is 100 times wider.
    """
    lens = _lens(**ROBUST)
    before = _config(lens)
    problem = _problem(lens)
    _by_mode(problem, lens, robust, iterative)
    seen = _stub(monkeypatch, [lens])
    outcome = optimize_and_verify(problem, lens, "dls")
    assert "raised" not in outcome.why
    assert seen["configs"] == [before]
    assert _config(lens) == before


@pytest.mark.parametrize(
    ("robust", "iterative"),
    [
        ([0.0, 0.0], [0.0, 0.0]),
        ([0.0, 1.0], [5e-7, 1.0]),
        ([100.0, 1.0], [100.009, 1.0]),
    ],
    ids=["merit_0", "a_row_at_0", "relative"],
)
def test_rows_within_the_bound_switch(monkeypatch, robust, iterative):
    """Patched rows. Mutations: no absolute part in the bound; no relative part;
    a ratio of the difference to the row (0/0 at merit 0).
    """
    lens = _lens(**ROBUST)
    problem = _problem(lens)
    _by_mode(problem, lens, robust, iterative)
    seen = _stub(monkeypatch, [lens])
    outcome = optimize_and_verify(problem, lens, "dls")
    assert "raised" not in outcome.why
    assert seen["configs"] == [SWITCHED]


def test_the_switch_is_seen_by_a_batched_problem_and_undone_to_the_bit(monkeypatch):
    """Real rows. Mutations: never switched; not put back."""
    lens = _lens("paraxial")
    problem = _problem(lens)
    paraxial = _rows(problem)
    lens.ray_tracer.set_aiming("robust")
    robust = _rows(problem)
    lens.ray_tracer.set_aiming("iterative")
    iterative = _rows(problem)
    lens.ray_tracer.set_aiming("robust")
    assert np.abs(paraxial - robust).max() > 1e-3 * np.abs(robust).max()
    assert iterative.tobytes() != robust.tobytes()

    seen = {}
    _stub(monkeypatch, [lens], then=lambda p: seen.update(rows=_rows(p)))
    optimize_and_verify(problem, lens, "dls")
    assert seen["rows"].tobytes() == iterative.tobytes()
    assert _rows(problem).tobytes() == robust.tobytes()


# --- the config afterwards ---------------------------------------------------


class _Press:
    """An observer that presses STOP at the first accepted step."""

    def __init__(self, token, lens, seen):
        self.token, self.lens, self.seen = token, lens, seen

    def on_start(self, state):
        pass

    def on_step(self, state):
        self.seen.append(_config(self.lens))
        self.token.cancel()

    def on_end(self, state, result):
        pass


@pytest.mark.parametrize("end", ["end", "stop_with_step", "stop_without", "raise"])
def test_the_config_is_back_however_the_run_ends(monkeypatch, end):
    """Mutations: not put back after a raise (no ``finally``); the check and the
    run stand outside the ``try`` of STOP, so ``_restore`` sees iterative aiming.
    """
    lens = _lens(**ROBUST)
    before = _config(lens)
    problem = _problem(lens)
    token = CancelToken()
    during: list[dict] = []
    kwargs = {}
    if end == "stop_with_step":
        kwargs["observers"] = [_Press(token, lens, during)]
    else:

        def then(problem):
            during.append(_config(lens))
            if end == "stop_without":
                token.cancel()
                problem.update_optics()  # raises from inside the run
            if end == "raise":
                raise RuntimeError("boom")

        _stub(monkeypatch, [lens], then=then)

    outcome = optimize_and_verify(problem, lens, "dls", cancel_token=token, **kwargs)

    assert during[0] == SWITCHED
    assert _config(lens) == before
    assert not outcome.restore_incomplete, outcome.why
    if end == "stop_with_step":
        assert outcome.stop_reason == "cancelled" and outcome.iterations == 1
    if end == "stop_without":
        assert outcome.stop_reason == "cancelled" and outcome.iterations == 0
        assert outcome.verdict == "pass" or outcome.stopped_at_start
    if end == "raise":
        assert "RuntimeError: boom" in outcome.why


def test_a_stop_without_a_step_is_not_told_as_an_incomplete_restore(monkeypatch):
    """The stopped start does not verify: ``stopped_at_start``, and nothing differs.

    Mutation: the check and the run stand outside the ``try`` of STOP.
    """
    lens = _lens(**ROBUST)
    token = CancelToken()

    def then(problem):
        token.cancel()
        problem.update_optics()

    _stub(monkeypatch, [lens], then=then)
    outcome = optimize_and_verify(
        _problem(lens),
        lens,
        "dls",
        cancel_token=token,
        after_run=lambda: "not kept for the test",
    )
    assert outcome.why == "not kept for the test; restored"
    assert outcome.stopped_at_start and not outcome.restore_incomplete


def test_the_config_is_back_after_a_break_inside_the_check(monkeypatch):
    """Patched rows: something that is no ``Exception`` leaves the iterative read.

    Mutation: the aiming is set before the ``try`` whose ``finally`` puts it back.
    """
    lens = _lens(**ROBUST)
    before = _config(lens)
    problem = _problem(lens)
    _by_mode(problem, lens, [1.0], KeyboardInterrupt())
    _stub(monkeypatch, [lens])
    with pytest.raises(KeyboardInterrupt):
        optimize_and_verify(problem, lens, "dls")
    assert _config(lens) == before


@pytest.mark.parametrize("agree", [True, False], ids=["agree", "disagree"])
def test_each_robust_lens_keeps_its_own_keys(monkeypatch, agree):
    """Patched rows, two lenses of different ``max_iter`` and ``tol``.

    Mutations: only position 0 is put back before the run; position 0's config is
    given to every lens on the way out.
    """
    lenses = [_lens(**ROBUST), _lens(max_iter=9, tol=1e-4)]
    before = [_config(lens) for lens in lenses]
    problem = _problem(*lenses)
    _by_mode(problem, lenses[0], [1.0], [1.0] if agree else [2.0])
    seen = _stub(monkeypatch, lenses)
    optimize_and_verify(
        problem, lenses[0], "dls", positions={"a": lenses[0], "b": lenses[1]}
    )
    switched = [SWITCHED, {"mode": "iterative", "max_iter": 9, "tol": 1e-4}]
    assert seen["configs"] == (switched if agree else before)
    assert [_config(lens) for lens in lenses] == before
    assert "aim_policy" not in seen["kwargs"]


@pytest.mark.parametrize("mode", ["iterative", "robust"])
def test_a_change_of_the_config_in_place_does_not_reach_the_end(monkeypatch, mode):
    """A lens that runs with its own aiming: iterative, or robust with patched rows
    that disagree.

    Mutations: the configs are kept by reference; the lens of the run gets the
    kept config itself.
    """
    lens = _lens(mode)
    before = _config(lens)
    problem = _problem(lens)
    if mode == "robust":
        _by_mode(problem, lens, [1.0], [2.0])

    def write(problem):
        lens.ray_tracer.ray_aiming_config["note"] = 1

    seen = _stub(monkeypatch, [lens], then=write)
    optimize_and_verify(problem, lens, "dls")
    assert seen["configs"] == [before]
    assert _config(lens) == before


# --- the end is read with the lens's own aiming ------------------------------


@pytest.mark.parametrize("positions", [1, 2], ids=["plain", "position_1_of_a_zoom"])
def test_a_run_better_only_with_iterative_aiming_is_not_kept(monkeypatch, positions):
    """Patched merit: the end is better with iterative aiming and worse with
    robust, by the aiming of the last lens alone.

    Mutations: the merit after the run is read before the aiming is put back;
    only position 0 is put back.
    """
    lenses = [_lens() for _ in range(positions)]
    last = lenses[-1]
    problem = _problem(*lenses)
    start = [float(v.variable.get_value()) for v in problem.variables]

    def sum_squared():
        if [float(v.variable.get_value()) for v in problem.variables] == start:
            return 10.0
        return 12.0 if _config(last)["mode"] == "robust" else 5.0

    def move(p):
        assert _config(last)["mode"] == "iterative"
        for variable in p.variables:
            variable.update(variable.value * 1.001)
        p.update_optics()

    problem.sum_squared = sum_squared
    _stub(monkeypatch, lenses, then=move)
    zoom = None if positions == 1 else {"a": lenses[0], "b": lenses[1]}
    outcome = optimize_and_verify(problem, lenses[0], "dls", positions=zoom)
    assert (outcome.merit_before, outcome.merit_after) == (10.0, 12.0)
    assert outcome.why == "the merit got worse (10 -> 12); restored"
    assert [float(v.variable.get_value()) for v in problem.variables] == pytest.approx(
        start, rel=1e-12
    )
