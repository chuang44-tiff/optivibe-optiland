"""The answer of ``optimize`` says how many evaluations a run used.

``evaluations`` stands beside ``iterations`` in the answer of a real run, in the
unit of ``maxiter``. Each test names the mutation it catches.
"""

from __future__ import annotations

import pytest

pytest.importorskip("mcp")

from optiland.optimization import OptimizationProblem, minimize  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402

from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design import optimize as opt  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_stop_inside_step import (  # noqa: E402
    _plain_run,
    _ramp,
    _stopping,
    _zoom_run,
)
from test_two_stage_floors import (  # noqa: E402
    BEST,
    FLOOR,
    WORSE,
    _play,
    _run,
    _set,
    _stage,
    _trail,
)
from test_watch_events import _perturbed  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _recorded(monkeypatch, *, raise_at=None):
    """Record what each ``minimize`` call reports as used; raise in one of them."""
    counts = []
    calls = []
    real = opt.minimize

    def run(problem, method, **kwargs):
        calls.append(method)
        if len(calls) == raise_at:
            raise RuntimeError("boom")
        result = real(problem, method, **kwargs)
        counts.append(result.n_evals)
        return result

    monkeypatch.setattr(opt, "minimize", run)
    return counts


def _says(value) -> bool:
    """Whether the key ``evaluations`` stands anywhere in ``value``."""
    if isinstance(value, dict):
        return "evaluations" in value or any(map(_says, value.values()))
    return isinstance(value, list) and any(map(_says, value))


@pytest.mark.parametrize("run", [_plain_run, _zoom_run], ids=["plain", "zoom"])
@pytest.mark.usefixtures("first_pass_alone")
def test_the_answer_has_what_the_optimizer_counted(session, monkeypatch, run):
    """Mutations: ``iterations`` given; the key only on a plain lens."""
    counts = _recorded(monkeypatch)
    answer = run(session)
    (count,) = counts
    assert answer["evaluations"] == count
    assert type(answer["evaluations"]) is int
    assert count > answer["iterations"] > 0


# --- two stages ---------------------------------------------------------------


@pytest.mark.usefixtures("first_pass_alone")
def test_two_real_stages_are_summed(session, monkeypatch):
    """Mutation: only the last stage."""
    counts = _recorded(monkeypatch)
    answer = _run(session)
    assert len(counts) == 2 and len(answer["stages"]) == 2 and min(counts) > 0
    assert answer["evaluations"] == sum(counts)


@pytest.mark.parametrize(
    ("light", "firm", "kept", "floors", "verdict", "iterations"),
    [
        (_set(t6=43.0), _set(t6=BEST, t3=2.0), True, FLOOR, "pass", 2),
        (_set(t6=BEST), _set(t6=WORSE), True, FLOOR, "pass", 1),
        (_set(t6=45.0), _set(t6=WORSE), True, {"min_center_glass": 0.5}, "fail", 2),
        (None, None, False, FLOOR, "fail", 1),
    ],
    ids=["firm_kept", "light_stands", "all_restored", "none_kept"],
)
@pytest.mark.usefixtures("first_pass_alone")
def test_every_stage_that_ran_counts(
    session, monkeypatch, light, firm, kept, floors, verdict, iterations
):
    """Mutations: only the last stage; only the stages that led to the kept lens
    (``light_stands``); only the last stage when no stage's lens is a candidate,
    as ``iterations`` has it (``none_kept``).
    """
    _play(
        monkeypatch,
        _stage(light, kept=kept, evals=11),
        _stage(firm, kept=kept, evals=23),
    )
    answer = _run(session, floors=floors)
    assert answer["verdict"] == verdict and answer["iterations"] == iterations
    assert answer["evaluations"] == 34


def test_a_firm_stage_left_out_leaves_the_light_count(session, monkeypatch):
    """Mutations: null, the budget of the call, or the unused rest of it added,
    for a stage that did not run.
    """
    # 4 are left, too few for a firm stage with 4 variables
    log = _play(monkeypatch, _stage(_set(t6=BEST), evals=996), _stage())
    answer = _run(session, maxiter=1000)
    assert len(log) == 1 and len(answer["stages"]) == 1
    assert answer["evaluations"] == 996


@pytest.mark.parametrize("raise_at", [1, 2], ids=["light", "firm"])
def test_a_stage_without_a_count_makes_the_sum_null(session, monkeypatch, raise_at):
    """Mutations: None skipped, as for the times; only the last stage asked for
    None (``light``).
    """
    counts = _recorded(monkeypatch, raise_at=raise_at)
    answer = _run(session)
    # both stages ran: the one that raised has no stop reason, the other a count
    reasons = [stage["stop_reason"] for stage in answer["stages"]]
    assert len(reasons) == 2
    assert [reason is None for reason in reasons] == [raise_at == 1, raise_at == 2]
    (other,) = counts
    assert other > 0
    assert answer["evaluations"] is None


# --- after a STOP -------------------------------------------------------------


def test_a_stopped_run_counts_up_to_the_last_accepted_step(session, monkeypatch):
    """Mutation: ``iterations`` given."""
    _stopping(monkeypatch, step=1, evaluation=2)
    counted = []
    real = ses._StepObserver.on_step

    def on_step(self, state):
        counted.append(state.n_evals)
        real(self, state)

    monkeypatch.setattr(ses._StepObserver, "on_step", on_step)
    answer = _plain_run(session)
    assert answer["stop_reason"] == "cancelled" and answer["iterations"] == 1
    assert answer["evaluations"] == counted[-1] > 1


@pytest.mark.parametrize(
    "press",
    [{"cancelled": True}, {"step": 0, "evaluation": 3}],
    ids=["before_the_run", "inside_the_first_step"],
)
def test_a_stop_without_a_step_says_zero(session, monkeypatch, press):
    """Mutation: ``or None``."""
    _stopping(monkeypatch, **press)
    answer = _plain_run(session)
    assert answer["stop_reason"] == "cancelled" and answer["iterations"] == 0
    assert answer["evaluations"] == 0


# --- where it is not ----------------------------------------------------------


def test_a_dry_run_has_no_count(session):
    """Mutation: the key added to the dry run."""
    answer = _plain_run(session, dry_run=True)
    assert "ready" in answer
    assert not _says(answer)


def test_the_stages_and_the_trail_file_have_no_count(session, monkeypatch):
    """Mutations: the key added to a stage's entry, or to the file's record."""
    _play(monkeypatch, _stage(_set(t6=43.0)), _stage(_set(t6=BEST)))
    answer = _run(session)
    record = _trail(session)
    assert "evaluations" in answer
    assert len(answer["stages"]) == 2 and record["stages"] == answer["stages"]
    assert not _says(answer["stages"])
    assert not _says(record)


def test_a_ramp_has_no_count(session):
    """Mutations: the key added to the ramp's answer, or to its steps."""
    answer = _ramp(session, _perturbed(session), maxiter=30)
    assert answer["steps"] and answer["trail"] is not None
    assert not _says(answer)


# --- Optiland -----------------------------------------------------------------


def test_optiland_runs_over_a_small_budget():
    """About Optiland, not this code: the texts say a run can end over ``maxiter``.

    If an upgrade changes this, the texts are due.
    """
    lens = CookeTriplet()
    problem = OptimizationProblem()
    for field in (0.0, 0.7, 1.0):
        problem.add_operand(
            "rms_spot_size",
            target=0.0,
            input_data={
                "optic": lens,
                "surface_number": -1,
                "Hx": 0.0,
                "Hy": field,
                "num_rays": 5,
                "wavelength": 0.55,
                "distribution": "hexapolar",
            },
        )
    for surface in range(1, 7):
        problem.add_variable(lens, "reciprocal_radius", surface_number=surface)
    assert minimize(problem, "dls", maxiter=1, disp=False).n_evals == 7
