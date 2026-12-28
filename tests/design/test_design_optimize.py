"""optimize_and_verify: pass on real improvement, restore on anything else."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.optimization import OptimizationProblem
from optiland.samples.objectives import CookeTriplet, DoubleGauss

pytestmark = pytest.mark.usefixtures("numpy_entry")

import optivibe_optiland.design.optimize as opt  # noqa: E402
from optivibe_optiland.design.optimize import (  # noqa: E402
    optimize_and_verify,
)
from optivibe_optiland.design.verify import verify_system  # noqa: E402


def _problem(lens, thickness_surfaces=(), radius_surfaces=(1, 2, 3, 5, 6)):
    problem = OptimizationProblem()
    for k in radius_surfaces:
        problem.add_variable(lens, "radius", surface_number=k)
    for k in thickness_surfaces:
        problem.add_variable(lens, "thickness", surface_number=k)
    for hy in (0.0, 0.7, 1.0):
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


def _perturbed():
    lens = CookeTriplet()
    lens.updater.set_radius(
        float(be.to_numpy(lens.surfaces[1].geometry.radius)) * 1.15, 1
    )
    return lens


def _values(lens):
    out = []
    for s in lens.surfaces.surfaces:
        out.append(float(np.ravel(be.to_numpy(s.thickness))[0]))
        if hasattr(s.geometry, "radius"):
            out.append(float(np.ravel(be.to_numpy(s.geometry.radius))[0]))
    return np.array(out)


class _FakeResult:
    success = True
    message = "fake optimizer"


def _patch(monkeypatch, action):
    class Fake:
        def __init__(self, problem):
            self.problem = problem

        def optimize(self, **kwargs):
            action(self.problem)
            return _FakeResult()

    monkeypatch.setattr(opt, "LeastSquares", Fake)


def _assert_restored(lens, start):
    assert np.allclose(_values(lens), start, rtol=1e-9, atol=1e-12, equal_nan=True)


def test_optimize_improves_cooke_triplet():
    lens = _perturbed()
    problem = _problem(lens, thickness_surfaces=(3,))
    outcome = optimize_and_verify(problem, lens, maxiter=20)
    assert outcome.verdict == "pass", outcome.why
    assert outcome.merit_after < outcome.merit_before
    assert verify_system(lens).verdict == "pass"


def test_optimize_restores_on_nan_merit(monkeypatch):
    lens = _perturbed()
    start = _values(lens)
    problem = _problem(lens, thickness_surfaces=(3,))
    _patch(
        monkeypatch, lambda p: (lens.updater.set_radius(3.0, 2), p.update_optics())
    )  # TIR
    outcome = optimize_and_verify(problem, lens)
    assert outcome.verdict == "fail" and "not finite" in outcome.why
    assert outcome.optimizer_success is True  # the optimizer's flag is not trusted
    _assert_restored(lens, start)


def test_optimize_restores_on_worse_merit(monkeypatch):
    lens = _perturbed()
    start = _values(lens)
    problem = _problem(lens, thickness_surfaces=(3,))
    _patch(
        monkeypatch, lambda p: (lens.updater.set_thickness(4.0, 3), p.update_optics())
    )
    outcome = optimize_and_verify(problem, lens)
    assert outcome.verdict == "fail" and "worse" in outcome.why
    _assert_restored(lens, start)


def test_optimize_restores_on_verify_fail(monkeypatch):
    lens = CookeTriplet()
    start = _values(lens)
    problem = _problem(lens, thickness_surfaces=(1, 3))

    def thin_element(p):
        # a finite merit improvement that leaves element 1 with a negative edge
        # thickness
        monkeypatch.setattr(type(p), "sum_squared", lambda self: be.array(0.0))
        lens.updater.set_thickness(0.3, 1)
        p.update_optics()

    _patch(monkeypatch, thin_element)
    outcome = optimize_and_verify(problem, lens)
    assert outcome.verdict == "fail" and "does not verify" in outcome.why
    monkeypatch.undo()
    _assert_restored(lens, start)


@pytest.mark.parametrize("which", ["before", "at"])
def test_unfrozen_stop_has_no_warning(which):
    lens = CookeTriplet()
    stop = lens.surfaces.stop_index
    problem = _problem(
        lens, thickness_surfaces=(stop - 1 if which == "before" else stop,)
    )
    outcome = optimize_and_verify(problem, lens, maxiter=1)
    assert not any(w.startswith("stop_frozen") for w in outcome.warnings)


def test_negative_surface_number_counts_for_the_stop_check():
    lens = CookeTriplet()
    stop = lens.surfaces.stop_index
    n = len(lens.surfaces.surfaces)
    problem = _problem(
        lens, thickness_surfaces=(stop - n,)
    )  # negative index of the stop
    outcome = optimize_and_verify(problem, lens, maxiter=1)
    assert not any(w.startswith("stop_frozen") for w in outcome.warnings)


def test_frozen_stop_warns_and_still_passes_when_the_run_improves():
    lens = _perturbed()
    stop = lens.surfaces.stop_index
    others = tuple(k for k in (1, 2, 5, 6) if k not in (stop - 1, stop))
    problem = _problem(lens, thickness_surfaces=others)
    outcome = optimize_and_verify(problem, lens, maxiter=20)
    assert any(w.startswith("stop_frozen") for w in outcome.warnings)
    assert outcome.verdict == "pass", outcome.why


def test_generic_optimizer_path_runs_once(monkeypatch):
    calls = []

    class Spy:
        def __init__(self, problem):
            pass

        def optimize(self, **kwargs):
            calls.append(kwargs)
            return _FakeResult()

    monkeypatch.setattr(opt, "OptimizerGeneric", Spy)
    lens = CookeTriplet()
    outcome = optimize_and_verify(_problem(lens), lens, optimizer="generic", maxiter=3)
    assert calls == [{"maxiter": 3}]
    assert outcome.optimizer_message == "fake optimizer"


def test_unknown_optimizer_is_an_error():
    lens = CookeTriplet()
    with pytest.raises(ValueError, match="unknown optimizer"):
        optimize_and_verify(_problem(lens), lens, optimizer="adam")


def _no_worse(p, monkeypatch):
    monkeypatch.setattr(type(p), "sum_squared", lambda self: be.array(0.0))


def test_refused_system_returns_refused_and_restores(monkeypatch):
    lens = CookeTriplet()
    lens.set_aperture("float_by_stop_size", 4.0)  # verify_system refuses it
    start = _values(lens)
    problem = _problem(lens, thickness_surfaces=(3,))
    assert np.isfinite(float(be.to_numpy(problem.sum_squared())))

    def move(p):
        _no_worse(p, monkeypatch)
        lens.updater.set_thickness(
            2.0, 3
        )  # a tracked variable, so the restore must undo it
        p.update_optics()

    _patch(monkeypatch, move)
    outcome = optimize_and_verify(problem, lens)
    assert outcome.verdict == "refused", outcome.why
    assert outcome.why.endswith("restored")
    assert outcome.failed_checks == ()
    monkeypatch.undo()
    _assert_restored(lens, start)


def test_refused_then_incomplete_restore_ends_in_fail(monkeypatch):
    lens = CookeTriplet()
    lens.set_aperture("float_by_stop_size", 4.0)  # verify_system refuses it
    problem = _problem(lens, radius_surfaces=(), thickness_surfaces=(3,))
    problem.add_variable(lens, "index", surface_number=1, wavelength=0.55)

    def move(p):
        _no_worse(p, monkeypatch)
        lens.updater.set_index(
            1.9, 1
        )  # replaces the catalog glass; the restore cannot undo it

    _patch(monkeypatch, move)
    outcome = optimize_and_verify(problem, lens)
    assert outcome.verdict == "fail", outcome.why
    assert "restore incomplete" in outcome.why


def test_non_finite_starting_merit_fails_without_running_the_optimizer(monkeypatch):
    lens = CookeTriplet()
    lens.updater.set_radius(3.0, 2)  # rays fail: the starting merit is NaN
    problem = _problem(lens, radius_surfaces=(1,), thickness_surfaces=(3,))
    ran = []
    _patch(monkeypatch, lambda p: ran.append(1))
    outcome = optimize_and_verify(problem, lens)
    assert outcome.verdict == "fail" and outcome.merit_after is None and not ran
    assert "starting merit" in outcome.why


def test_optimizer_that_raises_is_restored(monkeypatch):
    lens = _perturbed()
    start = _values(lens)
    problem = _problem(lens, thickness_surfaces=(3,))

    def boom(p):
        lens.updater.set_thickness(5.0, 3)
        raise RuntimeError("solver blew up")

    _patch(monkeypatch, boom)
    outcome = optimize_and_verify(problem, lens)
    assert outcome.verdict == "fail" and outcome.merit_after is None
    assert "RuntimeError" in outcome.why and outcome.why.endswith("restored")
    _assert_restored(lens, start)


def _asphere_lens(coefficients):
    from optiland.geometries import EvenAsphere

    lens = CookeTriplet()
    surf = lens.surfaces.surfaces[1]
    geo = surf.geometry
    surf.geometry = EvenAsphere(
        geo.cs, _scalar(geo.radius), 0.0, coefficients=coefficients
    )
    lens.updater.update()
    return lens


def _scalar(v):
    return float(np.ravel(be.to_numpy(v))[0])


def _coefficients(lens):
    return [float(c) for c in np.ravel(lens.surfaces[1].geometry.coefficients)]


def test_asphere_coefficient_is_restored_and_reported_restored(monkeypatch):
    lens = _asphere_lens([1e-5, 0.0])
    problem = _problem(lens, radius_surfaces=(), thickness_surfaces=(3,))
    problem.add_variable(lens, "asphere_coeff", surface_number=1, coeff_number=0)
    _patch(
        monkeypatch,
        lambda p: (
            lens.updater.set_asphere_coeff(5e-3, 1, 0),
            lens.updater.set_thickness(5.0, 3),
        ),
    )
    outcome = optimize_and_verify(problem, lens)
    assert outcome.verdict == "fail" and outcome.why.endswith("restored"), outcome.why
    assert _coefficients(lens)[0] == pytest.approx(1e-5, rel=1e-9)


def test_unrestored_asphere_coefficient_is_reported_incomplete(monkeypatch):
    from optiland.optimization.variable.variable import Variable

    lens = _asphere_lens([1e-5, 0.0])
    problem = _problem(lens, radius_surfaces=(), thickness_surfaces=(3,))
    problem.add_variable(lens, "asphere_coeff", surface_number=1, coeff_number=0)
    _patch(
        monkeypatch,
        lambda p: (
            lens.updater.set_asphere_coeff(5e-3, 1, 0),
            lens.updater.set_thickness(5.0, 3),
        ),
    )
    monkeypatch.setattr(
        Variable, "update", lambda self, value: None
    )  # nothing is restored
    outcome = optimize_and_verify(problem, lens)
    assert outcome.verdict == "fail" and "restore incomplete" in outcome.why
    assert "coefficients" in outcome.why


def test_padded_asphere_coefficients_do_not_break_the_diff(monkeypatch):
    lens = _asphere_lens([1e-5, 0.0])
    problem = _problem(lens, radius_surfaces=(), thickness_surfaces=(3,))
    problem.add_variable(
        lens, "asphere_coeff", surface_number=1, coeff_number=3
    )  # pads to ndarray
    assert isinstance(lens.surfaces[1].geometry.coefficients, np.ndarray)
    _patch(monkeypatch, lambda p: lens.updater.set_thickness(5.0, 3))
    outcome = optimize_and_verify(problem, lens)
    assert outcome.verdict == "fail" and outcome.why.endswith("restored"), outcome.why


def test_restore_on_a_flat_surface_does_not_crash(monkeypatch):
    lens = (
        CookeTriplet()
    )  # surface 7 is a Plane; set_radius turns it into a StandardGeometry
    problem = _problem(lens, radius_surfaces=(1, 7), thickness_surfaces=(3,))
    _patch(
        monkeypatch,
        lambda p: (
            lens.updater.set_radius(500.0, 7),
            lens.updater.set_thickness(5.0, 3),
        ),
    )
    outcome = optimize_and_verify(problem, lens)
    assert outcome.verdict == "fail" and "restore incomplete" not in outcome.why
    assert outcome.why.endswith("restored")
    assert type(lens.surfaces[7].geometry).__name__ in ("Plane", "StandardGeometry")
    assert float(be.to_numpy(lens.surfaces[3].thickness)) == pytest.approx(0.99997)


def test_index_variable_on_catalog_glass_is_restore_incomplete(monkeypatch):
    lens = CookeTriplet()
    problem = _problem(lens, radius_surfaces=(), thickness_surfaces=(3,))
    problem.add_variable(lens, "index", surface_number=1, wavelength=0.55)
    _patch(
        monkeypatch, lambda p: lens.updater.set_thickness(5.0, 3)
    )  # worse: forces a restore
    outcome = optimize_and_verify(problem, lens)
    assert outcome.verdict == "fail"
    assert "restore incomplete" in outcome.why and "material_post" in outcome.why
    assert not outcome.why.endswith("restored")
    assert any(w.startswith("index_variable_replaces_glass") for w in outcome.warnings)


def test_restore_failure_is_reported(monkeypatch):
    lens = _perturbed()
    problem = _problem(lens)
    _patch(monkeypatch, lambda p: lens.updater.set_thickness(9.0, 3))  # not a variable
    monkeypatch.setattr(
        opt,
        "_scalar",
        lambda v: (
            float("inf")
            if lens.surfaces[3].thickness == 9.0
            else float(np.ravel(be.to_numpy(v))[0])
        ),
    )
    outcome = optimize_and_verify(problem, lens)
    assert outcome.verdict == "fail" and "restore incomplete" in outcome.why


def _gap_problem(lens, surface=6):
    """One air-gap variable bounded below, pulled by an operand below the bound."""
    start = float(be.to_numpy(lens.surfaces[surface].thickness))
    problem = OptimizationProblem()
    problem.add_variable(
        lens,
        "thickness",
        surface_number=surface,
        min_val=0.9 * start,
        max_val=2 * start,
    )
    problem.add_operand(
        operand_type="center_thickness",
        target=0.5 * start,
        weight=1.0,
        input_data={"optic": lens, "surface_number": surface},
    )
    return problem, start


def test_default_method_respects_bounds():
    lens = DoubleGauss()
    problem, start = _gap_problem(lens)
    out = optimize_and_verify(problem, lens)
    assert out.verdict == "pass", out.why
    assert out.merit_after < out.merit_before
    gap = float(be.to_numpy(lens.surfaces[6].thickness))
    assert gap >= 0.9 * start - 1e-9
    assert gap < start  # it did move toward the target


def test_lm_ignores_the_bound_which_is_why_it_is_not_the_default():
    lens = DoubleGauss()
    problem, start = _gap_problem(lens)
    out = optimize_and_verify(problem, lens, method_choice="lm")
    assert out.verdict == "pass", out.why
    gap = float(be.to_numpy(lens.surfaces[6].thickness))
    assert gap < 0.9 * start  # the bound was broken, and the helper still passes it


@pytest.mark.parametrize("method", ["trf", "lm", ""])
def test_generic_rejects_method_choice(method):
    lens = DoubleGauss()
    problem, _ = _gap_problem(lens)
    with pytest.raises(ValueError, match="method_choice"):
        optimize_and_verify(problem, lens, optimizer="generic", method_choice=method)


def test_generic_gets_tol_and_maxiter_only_when_given(monkeypatch):
    calls = []

    class Spy:
        def __init__(self, problem):
            pass

        def optimize(self, **kwargs):
            calls.append(kwargs)
            return _FakeResult()

    monkeypatch.setattr(opt, "OptimizerGeneric", Spy)
    lens = CookeTriplet()
    optimize_and_verify(_problem(lens), lens, optimizer="generic")
    optimize_and_verify(_problem(lens), lens, optimizer="generic", tol=1e-9, maxiter=7)
    assert calls == [{}, {"tol": 1e-9, "maxiter": 7}]


def test_tol_and_maxiter_are_passed_only_when_given(monkeypatch):
    calls = []

    class Fake:
        def __init__(self, problem):
            self.problem = problem

        def optimize(self, **kwargs):
            calls.append(kwargs)
            return _FakeResult()

    monkeypatch.setattr(opt, "LeastSquares", Fake)
    lens = CookeTriplet()
    optimize_and_verify(_problem(lens), lens)
    assert calls == [{"method_choice": "trf"}]
    calls.clear()
    optimize_and_verify(_problem(lens), lens, tol=1e-9, maxiter=7, method_choice="lm")
    assert calls == [{"method_choice": "lm", "tol": 1e-9, "maxiter": 7}]


# --- the optional quality merit, and restore_incomplete -----------------------


def _boom():
    raise RuntimeError("boom")


def test_without_a_quality_function_both_qualities_are_none(monkeypatch):
    lens = _perturbed()
    _patch(monkeypatch, lambda p: None)
    outcome = optimize_and_verify(_problem(lens), lens)
    assert outcome.verdict == "pass", outcome.why
    assert outcome.quality_before is None and outcome.quality_after is None
    assert outcome.restore_incomplete is False


def test_quality_before_is_kept_when_the_starting_merit_is_not_finite(monkeypatch):
    lens = CookeTriplet()
    lens.updater.set_radius(3.0, 2)  # rays fail: the starting merit is NaN
    problem = _problem(lens, radius_surfaces=(1,), thickness_surfaces=(3,))
    _patch(monkeypatch, lambda p: None)
    outcome = optimize_and_verify(problem, lens, quality=lambda: 7.0)
    assert "starting merit" in outcome.why
    assert outcome.quality_before == 7.0 and outcome.quality_after is None


def test_quality_before_is_kept_when_the_optimizer_raises(monkeypatch):
    lens = _perturbed()
    _patch(monkeypatch, lambda p: _boom())
    outcome = optimize_and_verify(_problem(lens), lens, quality=lambda: 7.0)
    assert outcome.verdict == "fail" and "RuntimeError" in outcome.why
    assert outcome.quality_before == 7.0 and outcome.quality_after is None


@pytest.mark.parametrize(
    "end", ["worse", "not_finite", "raises", "after_run", "pass"]
)
def test_failed_checks_are_empty_without_a_report_that_fails(monkeypatch, end):
    """Mutations: ``failed()`` or the field names a check by default."""
    lens = _perturbed()
    problem = _problem(lens, thickness_surfaces=(3,))
    actions = {
        "worse": lambda p: (lens.updater.set_thickness(4.0, 3), p.update_optics()),
        "not_finite": lambda p: (
            lens.updater.set_radius(3.0, 2),
            p.update_optics(),
        ),
        "raises": lambda p: _boom(),
    }
    _patch(monkeypatch, actions.get(end, lambda p: None))
    refuse = (lambda: "no") if end == "after_run" else None
    outcome = optimize_and_verify(problem, lens, after_run=refuse)
    assert outcome.verdict == ("pass" if end == "pass" else "fail"), outcome.why
    assert outcome.failed_checks == ()


@pytest.mark.parametrize("failing", [1, 2], ids=["before", "after"])
def test_a_quality_function_that_raises_gives_none(monkeypatch, failing):
    lens = _perturbed()
    calls = []

    def quality():
        calls.append(1)
        if len(calls) == failing:
            _boom()
        return 7.0

    _patch(monkeypatch, lambda p: None)
    outcome = optimize_and_verify(_problem(lens), lens, quality=quality)
    assert outcome.verdict == "pass", outcome.why
    assert outcome.quality_before == (None if failing == 1 else 7.0)
    assert outcome.quality_after == (None if failing == 2 else 7.0)


@pytest.mark.parametrize("raises", [False, True], ids=["worse", "raised"])
def test_an_incomplete_restore_is_flagged(monkeypatch, raises):
    lens = _perturbed()
    problem = _problem(lens)

    def move(p):
        monkeypatch.setattr(type(p), "sum_squared", lambda self: be.array(1e9))
        lens.updater.set_index(1.9, 1)  # no variable: the restore cannot undo it
        if raises:
            _boom()

    _patch(monkeypatch, move)
    outcome = optimize_and_verify(problem, lens)
    assert outcome.verdict == "fail", outcome.why
    assert outcome.restore_incomplete is True


def test_a_complete_restore_is_not_flagged_whatever_the_error_says(monkeypatch):
    lens = _perturbed()
    problem = _problem(lens, thickness_surfaces=(3,))

    def move(p):
        lens.updater.set_thickness(5.0, 3)
        raise RuntimeError("restore incomplete")

    _patch(monkeypatch, move)
    outcome = optimize_and_verify(problem, lens)
    assert outcome.why.endswith("; restored"), outcome.why
    assert outcome.restore_incomplete is False
