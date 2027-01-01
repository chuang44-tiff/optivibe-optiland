"""What the second pass of ``optimize`` builds and decides, without any run of it.

The budget, which lens stands, the joining of two passes into one result and the
object the answer tells of the second pass are functions of their own; they are
asked here with made-up outcomes. The builds are made on Optiland's samples.
Each test names the mutation it catches.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mcp")

from optiland.optimization import OptimizationProblem  # noqa: E402

from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design.optimize import (  # noqa: E402
    CurvatureScaler,
    OptimizeOutcome,
)
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SECONDS = ses._MAX_SECONDS_RANGE[1]
EVALS = ses._MAX_ITER_RANGE[1]


def _num(value) -> float:
    return float(np.ravel(value)[0])


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _cooke(session):
    return session._get(session.load_lens(sample="CookeTriplet")["handle"])


# --- made-up outcomes ---------------------------------------------------------


def _outcome(**changes) -> OptimizeOutcome:
    given = {
        "verdict": "pass",
        "why": "merit 9 -> 5; the lens verifies",
        "merit_before": 9.0,
        "merit_after": 5.0,
        "optimizer_success": True,
        "optimizer_message": "done",
        "warnings": (),
        "stop_reason": "converged",
        "iterations": 3,
        "run_time_s": 10.0,
        "evaluations": 100,
        "quality_before": 8.0,
        "quality_after": 4.0,
    }
    return OptimizeOutcome(**{**given, **changes})


def _build(applied=None, notes=()) -> ses._OptimizeBuild:
    return ses._OptimizeBuild(
        lens=None,
        problem=None,
        applied=applied,
        added=[],
        groups=[],
        floor_warnings=[],
        stale=[],
        start_notes=list(notes),
        edge_floors=False,
        start_heights=[],
        color_rows=[],
        left_out=None,
        start_floors=None,
    )


def _made(
    *,
    worst=None,
    warnings=(),
    lens="lens",
    moved=False,
    stages=None,
    applied=None,
    notes=(),
    left_out=None,
    **outcome,
) -> ses._Pass:
    return ses._Pass(
        build=_build(applied, notes),
        outcome=_outcome(**outcome),
        lens=lens,
        moved=moved,
        warnings=list(warnings),
        stages=stages,
        worst=worst,
        left_out=left_out,
    )


def _short(share, surface=15, gap=0.897, floor=0.95) -> ses._Short:
    return ses._Short(share, surface, gap, floor)


def _unjudged(surface=15) -> ses._Short:
    return ses._Short(math.inf, surface, None, None)


def _second(done=None, **changes) -> ses._Second:
    given = {
        "evaluations": 50,
        "seconds": 5.0,
        "stop_reason": "converged" if done is None else done.outcome.stop_reason,
        "why": "",
        "given": True,
    }
    return ses._Second(done=done, **{**given, **changes})


# --- the budget of rule 4 -----------------------------------------------------

N = 4
NEEDED = 2 * N + 3


def _budget(
    evaluations=1000, seconds=100.0, *, staged=False, kept=True, n=N, **call
):
    call = {"maxiter": 1000, "max_seconds": 100.0, **call}
    mine = _outcome(
        verdict="pass" if kept else "fail",
        evaluations=call["maxiter"] - evaluations,
        run_time_s=call["max_seconds"] - seconds,
    )
    return ses._second_budget(mine, n, staged, **call)


@pytest.mark.parametrize(
    "evaluations, seconds, staged, missing",
    [
        (NEEDED - 1, 50.0, False, "evaluations"),
        (NEEDED, 50.0, False, None),
        (500, 1.0, False, None),
        (500, 0.5, False, "time"),
        (2 * NEEDED - 1, 50.0, True, "evaluations"),
        (2 * NEEDED, 50.0, True, None),
        (500, 2.0, True, None),
        (500, 1.5, True, "time"),
        (NEEDED - 1, 0.5, False, "time"),
        (2 * NEEDED - 1, 1.5, True, "time"),
    ],
)
def test_the_budget_at_its_edges(evaluations, seconds, staged, missing):
    """Mutations: N or 1 s off by one; one run asked of two stages; the order."""
    got = _budget(evaluations, seconds, staged=staged)
    if missing is None:
        assert got == (evaluations, seconds)
        return
    reason = {"time": "time_budget", "evaluations": "max_iter"}[missing]
    assert got["why"].startswith(f"no {missing} left for it: ")
    assert got == {
        "kept": False,
        "why": got["why"],
        "stop_reason": reason,
        "iterations": 0,
        "evaluations": 0,
        "quality_before": None,
        "quality_after": None,
    }
    json.dumps(got, allow_nan=False)


@pytest.mark.parametrize(
    "kind, had, kept, why",
    [
        ("time", 100.0, True, ": call optimize again from here, or give more X"),
        ("time", SECONDS, True, ": call optimize again from here"),
        ("time", 100.0, False, ": give more X"),
        ("time", SECONDS, False, ""),
        ("evaluations", 1000, True, ": call optimize again from here, or give more X"),
        ("evaluations", EVALS, True, ": call optimize again from here"),
        ("evaluations", 1000, False, ": give more X"),
        ("evaluations", EVALS, False, ""),
    ],
)
def test_the_advice_of_a_missing_budget(kind, had, kept, why):
    """Mutations: "call again" for a lens not kept; "give more" at the most."""
    if kind == "time":
        got = _budget(500, 0.5, kept=kept, max_seconds=had)
        name = "max_seconds"
    else:
        got = _budget(2, 50.0, kept=kept, maxiter=had)
        name = "maxiter"
    assert got["why"] == f"no {kind} left for it{why.replace('X', name)}"


@pytest.mark.parametrize(
    "stop_reason, kept, tail",
    [
        ("time_budget", True, ": call optimize again from here, or give more X"),
        ("max_iter", False, ": give more X"),
        ("max_iter", True, ": call optimize again from here, or give more X"),
    ],
)
def test_the_advice_after_a_measuring(stop_reason, kept, tail):
    """Mutations: the budget named by something else than how it ended; a colon
    with no advice behind it."""
    name = "max_seconds" if stop_reason == "time_budget" else "maxiter"
    advice = ses._second_advice(kept, stop_reason, 1000, 100.0)
    text = "the budget ended while the variables were measured"
    assert ses._with_advice(text, advice) == text + tail.replace("X", name)
    most = ses._second_advice(False, stop_reason, EVALS, SECONDS)
    assert ses._with_advice(text, most) == text


@pytest.mark.parametrize(
    "changes",
    [
        {"stop_reason": reason}
        for reason in (
            "time_budget",
            "max_iter",
            "no_progress",
            "infeasible",
            "cancelled",
            "stopped",
            None,
        )
    ]
    + [{"verdict": "refused"}, {"evaluations": None}],
)
def test_no_second_pass_without_its_condition(changes):
    """Mutation: a condition of rule 4 left out."""
    mine = _outcome(**changes)
    assert ses._second_budget(mine, N, False, 1000, 100.0) is None


def test_a_first_pass_that_failed_and_converged_gets_a_budget():
    """Mutation: only a kept first pass goes on."""
    mine = _outcome(verdict="fail", evaluations=200, run_time_s=40.0)
    assert ses._second_budget(mine, N, False, 1000, 100.0) == (800, 60.0)


@pytest.mark.parametrize("n", [1, 9])
def test_a_run_needs_the_measuring_and_one_step(n):
    """Mutation: the number of another count of variables."""
    needed = 2 * n + 3
    assert _budget(needed, 50.0, n=n) == (needed, 50.0)
    assert _budget(needed - 1, 50.0, n=n)["stop_reason"] == "max_iter"


@pytest.mark.parametrize("run_time", [None, math.nan, math.inf])
def test_a_run_time_that_is_no_number_counts_as_none(run_time):
    """Mutations: None or NaN taken from the seconds."""
    mine = _outcome(run_time_s=run_time)
    assert ses._second_budget(mine, N, False, 1000, 100.0) == (900, 100.0)


# --- which lens stands, rule 6 ------------------------------------------------


def _ruled(first, second, given=True) -> ses._Ruling:
    return ses._second_stands(first, second, given)


def _a_b(a, b, **first):
    second = first.pop("second", {})
    return (
        _made(quality_after=a, **first),
        _made(quality_after=b, **second),
    )


GIVEN_SHORT = "short of the floor of 0.95 mm you gave"


def test_row_1_a_first_lens_that_was_not_kept():
    """Mutations: the image asked for a first lens that does not stand."""
    for b, worst in ((9.0, None), (9.0, _short(0.5)), (None, _unjudged())):
        first = _made(verdict="fail", quality_after=4.0)
        second = _made(quality_after=b, worst=worst)
        assert _ruled(first, second) == ses._Ruling(True, 1, None)


@pytest.mark.parametrize(
    "first, second, given",
    [
        (None, None, True),
        (0.2, 0.2, True),
        (0.3, 0.2, True),
        (0.0, 0.5, False),  # default floors
        (None, _unjudged(), False),
    ],
)
def test_row_2_a_second_that_is_no_worse_and_breaks_no_more(first, second, given):
    """Mutations: the row turned round; default floors counted."""
    made = [_short(s) if isinstance(s, float) else s for s in (first, second)]
    one, two = _a_b(4.0, 4.0, worst=made[0], second={"worst": made[1]})
    assert _ruled(one, two, given) == ses._Ruling(True, 2, None)


def test_the_image_is_judged_within_rounding():
    """Mutation: a bare ``<=``."""
    one, two = _a_b(4.0, 4.0 * (1 + 1e-12))
    assert _ruled(one, two).stands


@pytest.mark.parametrize("share", [0.099, 0.1])
def test_row_3_a_floor_a_little_short_stands_and_is_named(share):
    """Mutation: the limit left out, or "under" for "no more than"."""
    one, two = _a_b(4.0, 3.0, second={"worst": _short(share)})
    assert _ruled(one, two) == ses._Ruling(
        True, 3, f"the gap after surface 15 is 0.897 mm, {GIVEN_SHORT}"
    )


LIGHT = "floors_light: the firm stage was left out"


@pytest.mark.parametrize(
    "worst, warnings, reason",
    [
        (_short(0.101, gap=0.8), (), f"its gap after surface 15 is 0.8 mm, {GIVEN_SHORT}"),
        (_short(0.05), (LIGHT,), "it held your floors only lightly"),
        (_unjudged(), (), "its floors could not be checked"),
        (_unjudged(), (LIGHT,), "it held your floors only lightly"),
        (_short(0.3, gap=0.8), (LIGHT,), f"its gap after surface 15 is 0.8 mm, {GIVEN_SHORT}"),
    ],
)
def test_row_3_why_the_second_lens_is_not_taken(worst, warnings, reason):
    """Mutations: the limit left out; ``floors_light`` not asked; an unjudged
    floor taken as whole; lightness named before the short floor."""
    one, two = _a_b(4.0, 3.0, second={"worst": worst, "warnings": warnings})
    assert _ruled(one, two) == ses._Ruling(False, 3, reason)


def test_the_limit_is_of_the_second_lens():
    """Mutation: the limit asked of the first lens."""
    one, two = _a_b(4.0, 3.0, worst=_short(0.2), second={"worst": _short(0.3)})
    assert not _ruled(one, two).stands
    one, two = _a_b(4.0, 3.0, worst=_short(0.02), second={"worst": _short(0.05)})
    assert _ruled(one, two).stands


@pytest.mark.parametrize(
    "first, second, stands",
    [
        (_unjudged(), None, False),
        (_unjudged(), _short(0.2), False),
        (_unjudged(), _short(0.05), True),
    ],
)
def test_an_unjudged_first_lens_counts_as_not_broken(first, second, stands):
    """Mutation: an unjudged first lens counted as broken."""
    b = 6.0 if second is None else 3.0
    one, two = _a_b(4.0, b, worst=first, second={"worst": second})
    assert _ruled(one, two).stands is stands


def test_row_4_a_worse_image_that_repairs_the_floors():
    """Mutation: the image before the caller's floor."""
    one, two = _a_b(4.0, 6.0, worst=_short(0.02))
    assert _ruled(one, two) == ses._Ruling(
        True,
        4,
        "after the first pass the image was better (quality 4), but the gap after "
        f"surface 15 was {GIVEN_SHORT}",
    )


@pytest.mark.parametrize(
    "first, second, given",
    [
        (None, None, True),
        (_short(0.2), _short(0.05), True),
        (None, _short(0.05), True),
        (_short(0.2), None, False),
        (_short(0.2), _unjudged(), True),
    ],
)
def test_row_5_a_worse_image_keeps_the_first_lens(first, second, given):
    """Mutations: fewer broken floors are enough; default floors counted."""
    one, two = _a_b(4.0, 6.0, worst=first, second={"worst": second})
    assert _ruled(one, two, given) == ses._Ruling(
        False, 5, "the image got worse (quality 4 -> 6)"
    )


@pytest.mark.parametrize("a, b", [(None, 3.0), (4.0, None), (4.0, math.nan)])
def test_an_image_that_cannot_be_read_keeps_the_first_lens(a, b):
    """Mutation: an unread image counted as no worse."""
    one, two = _a_b(a, b)
    assert _ruled(one, two) == ses._Ruling(
        False, 0, "the image merit could not be read"
    )
    one = _made(verdict="fail", quality_after=a)
    assert _ruled(one, two).stands


# --- one result of two passes, rule 8 -----------------------------------------

FLOORS = {"min_center_glass": 0.95}


def _first(**changes) -> ses._Pass:
    given = {
        "lens": "first lens",
        "iterations": 3,
        "why": "merit 9 -> 5; the lens verifies",
        "warnings": ["floor_violation: first"],
    }
    return _made(**{**given, **changes})


def _done(**changes) -> ses._Pass:
    given = {
        "lens": "second lens",
        "iterations": 7,
        "why": "merit 5 -> 2; the lens verifies",
        "merit_before": 50.0,
        "merit_after": 20.0,
        "quality_before": 4.0,
        "quality_after": 2.0,
        "run_time_s": 4.0,
        "warnings": ["floor_violation: second"],
        "optimizer_message": "done too",
        "stop_reason": "max_iter",
    }
    return _made(**{**given, **changes})


def test_the_second_lens_from_the_firsts():
    """Mutations: a value of the joined result taken from the other pass."""
    mine = _first(applied={"min_center_air": 1.0}, moved=True)
    done = _done(applied={"min_center_air": 2.0}, worst=_short(0.0))
    got = ses._join(mine, _second(done, given=False), False)
    out = got.outcome
    assert (got.lens, got.build.applied) == ("second lens", {"min_center_air": 2.0})
    assert (got.moved, got.worst, got.warnings) == (True, done.worst, done.warnings)
    assert (out.quality_before, out.quality_after) == (8.0, 2.0)
    assert (out.merit_before, out.merit_after) == (8.0, 2.0)
    assert out.iterations == 10
    assert (out.stop_reason, out.optimizer_message) == ("max_iter", "done too")
    assert (out.evaluations, out.run_time_s) == (150, 15.0)
    assert out.why == "quality 8 -> 2; the lens verifies"
    assert not out.budget_reached and not got.lost_steps


def test_without_floors_why_speaks_of_the_merit():
    """Mutation: "quality" whatever the call has."""
    got = ses._join(_first(), _second(_done(), given=False), False)
    assert got.outcome.why == "merit 8 -> 2; the lens verifies"


def test_the_second_lens_from_the_start():
    """Mutation: the first pass's steps counted though its lens was thrown away."""
    mine = _first(verdict="fail", why="got worse; restored", moved=True)
    got = ses._join(mine, _second(_done()), False)
    assert (got.outcome.verdict, got.outcome.iterations) == ("pass", 7)
    assert got.moved is False
    got = ses._join(mine, _second(_done(moved=True)), False)
    assert got.moved is True
    got = ses._join(_first(), _second(_done(moved=True)), False)
    assert got.moved is True


def test_every_other_value_is_of_the_lens_that_stands():
    """Mutation: verdict, failed checks or the stop at the start of the other."""
    mine = _first(verdict="fail", failed_checks=("a",), stopped_at_start=True)
    done = _done(verdict="pass", failed_checks=())
    got = ses._join(mine, _second(done), False)
    assert (got.outcome.verdict, got.outcome.failed_checks) == ("pass", ())
    assert got.outcome.stopped_at_start is False
    got = ses._join(mine, _second(_done(iterations=0)), False)
    assert (got.outcome.verdict, got.outcome.failed_checks) == ("fail", ("a",))
    assert got.outcome.stopped_at_start is False


@pytest.mark.parametrize(
    "done",
    [
        _done(quality_after=6.0),  # worse
        _done(iterations=0),
        _done(verdict="fail"),
    ],
)
def test_a_second_that_does_not_stand_leaves_the_first(done):
    """Mutations: a second without a step or not kept taken; values of it."""
    mine = _first(moved=True)
    got = ses._join(mine, _second(done), False)
    out = got.outcome
    assert (got.lens, got.moved, got.warnings) == ("first lens", True, mine.warnings)
    assert (out.merit_before, out.merit_after) == (9.0, 5.0)
    assert (out.quality_before, out.quality_after, out.iterations) == (8.0, 4.0, 3)
    assert (out.why, out.verdict) == (mine.outcome.why, "pass")
    assert (out.stop_reason, out.evaluations, out.run_time_s) == (
        "converged",
        150,
        15.0,
    )


def test_neither_lens_stands():
    """Mutation: the second's words for a call that kept nothing."""
    mine = _first(verdict="fail", why="got worse; restored", quality_after=11.0)
    got = ses._join(mine, _second(_done(verdict="fail")), False)
    assert (got.outcome.verdict, got.outcome.why) == ("fail", "got worse; restored")
    assert (got.outcome.quality_after, got.outcome.iterations) == (11.0, 3)


def test_why_of_the_third_row():
    """Mutation: today's ``why`` alone; the image before the floor."""
    reason = f"the gap after surface 15 is 0.897 mm, {GIVEN_SHORT}"
    mine = _first(applied=FLOORS)
    got = ses._join(mine, _second(_done(worst=_short(0.05))), False)
    assert got.outcome.why == f"{reason}; quality 8 -> 2; the lens verifies"
    got = ses._join(mine, _second(_done(worst=_short(0.2, gap=0.8))), False)
    assert got.lens == "first lens"
    assert got.outcome.why == (
        "merit 9 -> 5; the lens verifies; a second pass reached quality 2, but its "
        f"gap after surface 15 is 0.8 mm, {GIVEN_SHORT}, so its lens was not taken"
    )


def test_why_of_the_fourth_row():
    """Mutation: the image the first pass had not told."""
    mine = _first(applied=FLOORS, worst=_short(0.02))
    got = ses._join(mine, _second(_done(quality_after=6.0)), False)
    assert got.lens == "second lens"
    assert got.outcome.why == (
        "quality 8 -> 6; the lens verifies; after the first pass the image was "
        f"better (quality 4), but the gap after surface 15 was {GIVEN_SHORT}"
    )


@pytest.mark.parametrize(
    "start, first, second, words",
    [
        (0.5, None, None, "the floors are repaired, "),
        (0.5, _short(0.3), _short(0.05), "the floors are less broken, "),
        (
            0.5,
            _short(0.02),
            _short(0.05),
            "the gap after surface 15 is 0.897 mm, short of the floor of 0.95 mm "
            "you gave; the floors are less broken, ",
        ),
    ],
)
def test_a_second_lens_that_stands_by_its_floors_says_so(start, first, second, words):
    """Mutation: the start left out, so a worse image reads as the reason."""
    mine = _first(applied=FLOORS, quality_before=1.0, quality_after=1.5, worst=first)
    built = ses.replace(mine.build, start_floors=([], start, _short(start)))
    mine = ses.replace(mine, build=built)
    done = _done(quality_after=1.2, worst=second)
    got = ses._join(mine, _second(done), False)
    assert got.outcome.why == f"{words}quality 1 -> 1.2; the lens verifies"
    better = _done(quality_after=0.9, worst=second)
    got = ses._join(mine, _second(better), False)
    assert "the floors are" not in got.outcome.why


@pytest.mark.parametrize("stands", [True, False])
def test_a_stop_ends_the_call_cancelled(stands):
    """Mutations: the stop reason of the lens that stands; the steps thrown away
    and not told; the new text though the lens stands."""
    done = _done(stop_reason="cancelled", quality_after=2.0 if stands else 6.0)
    got = ses._join(_first(), _second(done))
    out = got.outcome
    assert (out.stop_reason, out.optimizer_message) == (
        "cancelled",
        "cancelled by user",
    )
    assert got.lost_steps is not stands
    (said,) = ses._stopped_warnings(out, got.lost_steps)
    if stands:
        assert "the last accepted step is step 10," in said
    else:
        assert said == (
            "run_stopped: the run was stopped in its second pass, and the work of "
            "that pass was discarded. Tell the user."
        )


@pytest.mark.parametrize("stands", [True, False])
def test_a_stop_after_a_second_pass_that_converged_is_not_its_stop(stands):
    """Mutation: the caller's ``stopped`` read though the second pass ran."""
    done = _done(stop_reason="converged", quality_after=2.0 if stands else 6.0)
    mine, second = _first(), _second(done)
    got = ses._join(mine, second, True)
    assert got.outcome.stop_reason == "converged"
    assert got.outcome.optimizer_message == ("done too" if stands else "done")
    assert ses._stopped_warnings(got.outcome, got.lost_steps) == []
    assert ses._second_object(mine, second)["stop_reason"] == "converged"


@pytest.mark.parametrize("stands", [True, False])
def test_a_second_pass_that_stop_ended_is_told_the_same_everywhere(stands):
    """Mutation: the caller's ``stopped`` read though the second pass ran."""
    done = _done(stop_reason="cancelled", quality_after=2.0 if stands else 6.0)
    mine, second = _first(), _second(done)
    got = ses._join(mine, second, False)
    assert got.outcome.stop_reason == "cancelled"
    assert got.outcome.optimizer_message == "cancelled by user"
    assert len(ses._stopped_warnings(got.outcome, got.lost_steps)) == 1
    assert ses._second_object(mine, second)["stop_reason"] == "cancelled"


def test_a_stop_just_before_the_second_pass():
    """Mutation: the stop not told when no second pass began."""
    mine = _first(stages=[{"floors": "light"}], stopped_at_start=True)
    got = ses._join(mine, None, True)
    assert got.outcome.stopped_at_start is False
    assert (got.outcome.stop_reason, got.outcome.optimizer_message) == (
        "cancelled",
        "cancelled by user",
    )
    assert (got.lens, got.outcome.iterations, got.lost_steps) == ("first lens", 3, False)
    assert (got.outcome.evaluations, got.outcome.run_time_s) == (100, 10.0)
    assert got.stages == [{"floors": "light", "pass": 1}]


@pytest.mark.parametrize(
    "done",
    [None, _done(stop_reason="converged", iterations=0)],
    ids=["in its measuring", "outcome says converged"],
)
def test_a_second_that_stop_ended_makes_the_call_cancelled(done):
    """Mutation: the stop reason of the outcome asked, not the second's."""
    second = _second(done, stop_reason="cancelled", why="stopped")
    got = ses._join(_first(), second)
    assert (got.outcome.stop_reason, got.outcome.optimizer_message) == (
        "cancelled",
        "cancelled by user",
    )
    assert (got.lens, got.lost_steps) == ("first lens", False)


def test_one_pass_alone_is_as_it_was():
    """Mutations: a value changed where there is nothing to join; the guard of
    ``stopped_at_start`` left out.
    """
    mine = _first(
        notes=["floor_start: x", "floor_left_out: y"],
        moved=True,
        stopped_at_start=True,
    )
    assert ses._join(mine, None, False) == mine


def test_the_stages_of_both_passes():
    """Mutations: one pass's stages; no number; a list where today has none."""
    mine = _first(stages=[{"floors": "light"}, {"floors": "firm"}])
    done = _done(stages=[{"floors": "light"}], quality_after=6.0)
    got = ses._join(mine, _second(done), False)
    assert got.stages == [
        {"floors": "light", "pass": 1},
        {"floors": "firm", "pass": 1},
        {"floors": "light", "pass": 2},
    ]
    assert mine.stages == [{"floors": "light"}, {"floors": "firm"}]
    assert ses._join(_first(), _second(_done()), False).stages is None


@pytest.mark.parametrize(
    "mine, theirs, total",
    [(100, None, None), (None, 50, None), (100, 50, 150)],
)
def test_a_count_that_is_not_known(mine, theirs, total):
    """Mutation: null added up as 0."""
    got = ses._join(
        _first(evaluations=mine), _second(_done(), evaluations=theirs), False
    )
    assert got.outcome.evaluations == total


@pytest.mark.parametrize(
    "mine, theirs, total", [(None, None, None), (None, 5.0, 5.0), (10.0, None, 10.0)]
)
def test_the_time_is_the_sum_of_what_is_known(mine, theirs, total):
    """Mutations: null when one part is not known; 0 when none is."""
    got = ses._join(_first(run_time_s=mine), _second(_done(), seconds=theirs), False)
    assert got.outcome.run_time_s == total


def test_the_budget_reached_by_either():
    """Mutations: of the lens that stands only; a measuring's end left out."""
    worse = _done(quality_after=6.0, budget_reached=True)
    assert ses._join(_first(), _second(worse), False).outcome.budget_reached
    mine = _first(budget_reached=True)
    assert ses._join(mine, _second(_done()), False).outcome.budget_reached
    measured = _second(None, stop_reason="time_budget")
    assert ses._join(_first(), measured, False).outcome.budget_reached
    measured = _second(None, stop_reason="max_iter")
    assert not ses._join(_first(), measured, False).outcome.budget_reached


@pytest.mark.parametrize("stopped", [False, True])
def test_no_step_is_said_of_the_call(stopped):
    """Mutations: "no step was accepted" said of a call whose second pass made
    steps; "no step" for "stopped"."""
    done = _done(quality_after=6.0, stop_reason="cancelled" if stopped else "converged")
    got = ses._join(_first(iterations=0), _second(done), stopped)
    out = got.outcome
    assert ses._no_step_warnings(out, got.moved, got.lost_steps) == []
    answer = ses._optimize_answer(
        "lens1", out, None, [], {}, "paraxial", got.lost_steps
    )
    assert answer["why"] == out.why
    said = ses._stopped_warnings(out, got.lost_steps)
    assert [t.startswith("run_stopped: the run was stopped in") for t in said] == (
        [True] if stopped else []
    )


def test_neither_pass_stepped():
    """Mutation: the silence of a call without a step."""
    got = ses._join(_first(iterations=0), _second(_done(iterations=0)), False)
    assert not got.lost_steps
    assert ses._no_step_warnings(got.outcome, got.moved, got.lost_steps)
    answer = ses._optimize_answer(
        "lens1", got.outcome, None, [], {}, "paraxial", got.lost_steps
    )
    assert answer["why"].startswith("no step was accepted; ")


@pytest.mark.parametrize("mine_start", ["floor_start: one", None])
def test_floor_start_is_of_the_first_pass(mine_start):
    """Mutations: the second's ``floor_start``; said when the first had none."""
    mine = _first(notes=[mine_start] if mine_start else ["spot_rows: x"])
    theirs = ["spot_rows: x", "floor_start: two", "floor_left_out: theirs"]
    done = _done(notes=theirs, left_out="floor_left_out: theirs")
    got = ses._join(mine, _second(done), False)
    expected = ["spot_rows: x", mine_start, "floor_left_out: theirs"]
    assert got.build.start_notes == [n for n in expected if n]


def test_floor_left_out_of_the_last_build_only():
    """Mutation: the light build's text beside the firm one's."""
    mine = _first(notes=["floor_left_out: first"])
    done = _done(
        notes=["floor_left_out: light"],
        warnings=["floor_left_out: firm"],
        left_out="floor_left_out: firm",
    )
    got = ses._join(mine, _second(done), False)
    assert got.build.start_notes == []
    assert got.warnings == ["floor_left_out: firm"]


def test_the_floor_start_without_an_edge_left_out():
    """Mutation: the first pass's ``floor_start`` before the other notes."""
    mine = _first(notes=["floor_start: one"])
    got = ses._join(mine, _second(_done(notes=["spot_rows: x"])), False)
    assert got.build.start_notes == ["spot_rows: x", "floor_start: one"]


@pytest.mark.parametrize(
    "firm_steps, firm_q, held, expected",
    [
        (3, 3.0, None, None),  # the firm lens: its build left nothing out
        (3, 3.0, "firm", "firm"),
        (0, 4.0, None, None),  # the light lens, judged by the firm build
        (3, 9.0, None, "light"),  # the light lens, by its own build
        (3, 9.0, "firm", "light"),
    ],
)
def test_the_edge_left_out_is_of_the_build_of_the_standing_lens(
    firm_steps, firm_q, held, expected
):
    """Mutation: the light build's edge kept where the firm build holds it."""
    said = {name: f"floor_left_out: {name}" for name in ("light", "firm")}
    light_build = ses.replace(
        _build(notes=[said["light"]]),
        lens="light lens",
        start_floors=([], 0.0, None),
        left_out=said["light"],
    )
    firm_build = ses.replace(
        _build(), lens="firm lens", left_out=None if held is None else said[held]
    )
    light = _outcome(quality_before=8.0, quality_after=4.0)
    firm = _outcome(quality_after=firm_q, iterations=firm_steps)
    judged = {"light": ([], 0.0, None), "firm": ([], 0.0, None)}
    made = ses._choose(
        light_build,
        light,
        firm_build,
        firm,
        None,
        (False, False),
        False,
        judged,
    )
    done = ses._Pass(
        build=light_build,
        outcome=made.outcome,
        lens=made.lens,
        moved=False,
        warnings=made.warnings,
        stages=made.stages,
        left_out=made.left_out,
    )
    got = ses._join(_first(), _second(done), False)
    told = got.build.start_notes + got.warnings
    left = [t for t in told if t.startswith("floor_left_out:")]
    assert left == ([] if expected is None else [said[expected]])


@pytest.mark.parametrize("staged", [True, False])
def test_a_judged_pass_hands_on_the_edge_left_out(session, staged):
    """Mutation: the other build's text, or none."""
    original, rows, build = _floored(session)
    build = ses.replace(build, left_out="floor_left_out: built")
    made = None
    if staged:
        made = ses._Staged(
            _outcome(), None, False, [], [], None, "floor_left_out: staged"
        )
    done = ses._judge_pass(original, build, _outcome(), made, rows, False)
    assert done.left_out == f"floor_left_out: {'staged' if staged else 'built'}"


# --- the object of the answer -------------------------------------------------


def _object(done=None, mine=None, **changes) -> dict:
    got = ses._second_object(mine or _first(), _second(done, **changes))
    assert list(got) == [
        "kept",
        "why",
        "stop_reason",
        "iterations",
        "evaluations",
        "quality_before",
        "quality_after",
    ]
    json.dumps(got, allow_nan=False)
    return got


def test_the_object_of_a_second_that_stands():
    """Mutations: the call's counts or qualities."""
    got = _object(_done(), evaluations=60)
    assert got == {
        "kept": True,
        "why": "merit 5 -> 2; the lens verifies",
        "stop_reason": "max_iter",
        "iterations": 7,
        "evaluations": 60,
        "quality_before": 4.0,
        "quality_after": 2.0,
    }


@pytest.mark.parametrize(
    "done, why",
    [
        (_done(verdict="fail", why="got worse; restored"), "got worse; restored"),
        (_done(iterations=0), "no step was accepted"),
        (_done(iterations=0, stop_reason="cancelled"), "stopped"),
        (_done(quality_after=6.0), "the image got worse (quality 4 -> 6)"),
        (_done(quality_after=math.nan), "the image merit could not be read"),
        (
            _done(worst=_unjudged()),
            "its floors could not be checked",
        ),
    ],
)
def test_why_the_second_does_not_stand(done, why):
    """Mutations: one text for another; "no step" for "stopped"."""
    got = _object(done)
    assert (got["kept"], got["why"]) == (False, why)


@pytest.mark.parametrize(
    "why, stop_reason, evaluations",
    [
        ("it could not start: ValueError: x", None, None),
        ("stopped", "cancelled", 9),
        ("the budget ended while the variables were measured", "max_iter", 9),
    ],
)
def test_the_object_of_a_second_that_never_ran(why, stop_reason, evaluations):
    """Mutations: steps or qualities where no run ended."""
    got = _object(None, why=why, stop_reason=stop_reason, evaluations=evaluations)
    assert got == {
        "kept": False,
        "why": why,
        "stop_reason": stop_reason,
        "iterations": 0,
        "evaluations": evaluations,
        "quality_before": None,
        "quality_after": None,
    }


def test_the_object_tells_how_the_second_pass_ended():
    """Mutation: the stop reason of the run that ended last."""
    got = _object(_done(stop_reason="converged"), stop_reason="cancelled")
    assert got["stop_reason"] == "cancelled"
    got = _object(_done(iterations=0), stop_reason="cancelled")
    assert got["why"] == "stopped"


def test_a_run_that_raised_has_no_count_and_no_end():
    """Mutation: a number that is not finite in the object."""
    done = _done(
        verdict="fail",
        why="the optimizer raised",
        iterations=None,
        stop_reason=None,
        quality_after=math.nan,
    )
    got = _object(done, evaluations=None)
    assert (got["iterations"], got["quality_after"]) == (None, None)
    assert got["quality_before"] == 4.0


# --- the worst floor of a pass ------------------------------------------------


def _floor_rows(lens, floor):
    problem = OptimizationProblem()
    added = problem.add_physical_constraints(
        lens, min_center_glass=floor, mode="penalty"
    )
    return [ses._FloorRows(lens, added, {1, 3, 5}, set())]


def test_the_shortfalls_carry_the_floor_and_the_gap(session):
    """Mutation: bare numbers; the value and the floor swapped."""
    lens = _cooke(session)
    shorts: list = []
    ses._floor_result_warnings(_floor_rows(lens, 4.0), shorts)
    # the flint is 1 mm, the other two glasses thicker than the floor allows
    worst = ses._worst(shorts)
    assert (worst.surface, worst.floor) == (3, 4.0)
    assert worst.gap == pytest.approx(_num(lens.surfaces[3].thickness))
    assert worst.share == pytest.approx((4.0 - worst.gap) / 4.0)
    assert ses._worst([]) is None


@pytest.mark.parametrize(
    "shorts, worst",
    [
        ([_short(0.1, surface=1), _short(0.4, surface=3)], 1),
        ([_short(0.4, surface=3), _short(0.1, surface=1)], 0),
        ([_short(0.4, surface=3), _unjudged()], 1),
    ],
)
def test_the_worst_is_the_largest_shortfall(shorts, worst):
    """Mutation: the smallest, or the last."""
    assert ses._worst(shorts) == shorts[worst]


def test_a_mirrored_gap_of_0_is_not_minus_0(session):
    """Mutation: the sign of a gap of 0 behind a mirror kept."""
    row = SimpleNamespace(
        operand_type="center_thickness",
        input_data={"surface_number": 3},
        value=0.0,
        min_val=None,
        max_val=-1.0,
    )
    shorts: list = []
    ses._floor_result_warnings(
        [ses._FloorRows(_cooke(session), [row], {3}, set())], shorts
    )
    assert f"{shorts[0].gap:.4g}" == "0"


def test_a_floor_that_cannot_be_judged_is_infinitely_short(session, monkeypatch):
    """Mutation: an unjudged row left out."""
    lens = _cooke(session)
    groups = _floor_rows(lens, 4.0)

    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(ses, "_floor_violation_note", broken)
    shorts: list = []
    ses._floor_result_warnings(groups, shorts)
    worst = ses._worst(shorts)
    assert (worst.share, worst.gap) == (math.inf, None)


def test_an_edge_without_a_value_is_infinitely_short(session, monkeypatch):
    """Mutation: an edge floor that could not be judged left out."""
    lens = _cooke(session)
    for surface in (1, 2):
        lens.surfaces[surface].set_semi_aperture(5.0)
    row = SimpleNamespace(
        operand_type="edge_thickness",
        input_data={"surface_number": 1},
        value=math.nan,
        min_val=1.0,
        max_val=None,
    )
    monkeypatch.setattr(ses, "_edge_at_traced_size", lambda *args: None)
    shorts: list = []
    ses._floor_result_warnings([ses._FloorRows(lens, [row], set(), {1})], shorts)
    assert shorts == [ses._Short(math.inf, 1, None, None)]


def _one_row(lens):
    return ses._opt_operands(lens, [{"name": "f2", "target": 50}])


def _floored(session, floor=4.0):
    original = _cooke(session)
    rows = ses._opt_variables(original, [{"type": "thickness", "surface": 3}])
    build = session._build_optimize(
        original, rows, _one_row(original), None, {"min_center_glass": floor}
    )
    return original, rows, build


@pytest.mark.parametrize("floor, short", [(4.0, True), (0.5, False)])
def test_a_pass_of_one_run_keeps_its_worst_floor(session, floor, short):
    """Mutation: the worst floor not kept."""
    original, rows, build = _floored(session, floor)
    done = ses._judge_pass(original, build, _outcome(), None, rows, False)
    assert (done.worst is not None) is short
    if short:
        assert (done.worst.surface, done.worst.floor) == (3, floor)


def test_a_restore_that_failed_leaves_the_floors_unjudged(session):
    """Mutation: an unjudged lens read as short of nothing."""
    original, rows, build = _floored(session)
    outcome = _outcome(verdict="fail", restore_incomplete=True)
    done = ses._judge_pass(original, build, outcome, None, rows, False)
    assert (done.worst.share, done.worst.gap) == (math.inf, None)


def test_without_floors_there_is_no_worst(session):
    original = _cooke(session)
    rows = ses._opt_variables(original, [{"type": "thickness", "surface": 3}])
    build = session._build_optimize(original, rows, _one_row(original), None, None)
    done = ses._judge_pass(original, build, _outcome(), None, rows, False)
    assert done.worst is None


def test_the_judged_stage_hands_on_the_worst(session):
    """Mutation: the share alone."""
    _, _, build = _floored(session)
    notes, share, worst = ses._judge_floors(build, _outcome())
    assert notes and share == worst.share > 0.7
    assert worst.surface == 3


@pytest.mark.parametrize("taken", [True, False])
def test_two_stages_keep_the_worst_of_the_lens_taken_or_the_starts(taken):
    """Mutation: the worst of the other lens."""
    start, light = _short(0.5), _short(0.1)
    first = ses.replace(_build(), lens="copy", start_floors=([], 0.5, start))
    outcome = _outcome(quality_before=8.0, quality_after=4.0 if taken else 9.0)
    judged = {"light": ([], 0.1 if taken else 0.9, light)}
    made = ses._choose(
        first, outcome, None, None, "no budget left", (False, False), False, judged
    )
    assert made.worst == (light if taken else start)


def test_a_pass_of_two_stages_hands_on_their_worst(session):
    """Mutation: the worst floor of two stages lost in ``_judge_pass``."""
    original, rows, build = _floored(session)
    outcome, worst = _outcome(), _short(0.3)
    made = ses._Staged(outcome, None, False, [], [], worst)
    done = ses._judge_pass(original, build, outcome, made, rows, False)
    assert done.worst == worst


def test_a_judgement_that_raises_is_an_unjudged_floor(session, monkeypatch):
    """Mutation: no worst floor where the judging raised."""
    _, _, build = _floored(session)

    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(ses, "_floor_result_warnings", broken)
    _, share, worst = ses._judge_floors(build, _outcome())
    assert (share, worst.share, worst.gap) == (math.inf, math.inf, None)


# --- the builds ---------------------------------------------------------------


def _merit():
    return ses._opt_default_merit({"kind": "wavefront", "rings": 2}, None)


def _center_floors(build):
    return {
        (o.operand_type, o.input_data["surface_number"]): (o.min_val, o.weight)
        for o in build.problem.operands.operands
        if o.operand_type in ("center_thickness", "edge_thickness")
    }


def test_held_default_floors_are_not_made_or_capped_again(session):
    """Mutations: capped again; made from the focal length; weight 100 times."""
    original = _cooke(session)
    rows = ses._opt_variables(
        original,
        [{"type": "thickness", "surface": s} for s in (1, 3, 5)],
    )
    merit = _merit()
    first = session._build_optimize(original, rows, [], merit, "default")
    thinner = ses.copy.deepcopy(original)
    thinner.updater.set_thickness(0.4, 3)
    again = session._build_optimize(
        thinner, rows, [], merit, "default", color_rows=first.color_rows
    )
    held = session._build_optimize(
        thinner,
        rows,
        [],
        merit,
        "default",
        color_rows=first.color_rows,
        held=first.applied,
    )
    assert again.applied != first.applied  # capped again, it would fall
    assert held.applied == first.applied
    assert _center_floors(held) == _center_floors(first)
    weight = ses._CAPPED_WEIGHT_FACTORS["wavefront"] * merit["weight"]
    assert {w for _, w in _center_floors(held).values()} == {weight}
    assert held.color_rows == first.color_rows != []


def test_held_floors_are_the_values_handed_in(session):
    """Mutation: the values made from the focal length of the lens."""
    original = _cooke(session)
    rows = ses._opt_variables(original, [{"type": "thickness", "surface": 3}])
    held = {"min_center_glass": 0.7, "min_center_air": 0.2, "min_edge_glass": 0.3}
    build = session._build_optimize(
        original, rows, [], _merit(), "default", held=held
    )
    assert build.applied == held


def test_held_floors_do_not_replace_the_callers(session):
    """Mutation: ``held`` taken whatever was asked."""
    original = _cooke(session)
    rows = ses._opt_variables(original, [{"type": "thickness", "surface": 3}])
    asked = {"min_center_glass": 0.95}
    build = session._build_optimize(
        original,
        rows,
        _one_row(original),
        None,
        asked,
        held={"min_center_glass": 0.5},
    )
    assert build.applied == asked


@pytest.mark.parametrize(
    "radius, low, high, expected",
    [
        (30.0, None, None, (False, None, None)),
        (30.0, 50.0, 100.0, (False, 50.0, 100.0)),
        (30.0, -100.0, -50.0, (True, -100.0, -50.0)),
        (-30.0, 50.0, None, (False, 50.0, None)),
        (40.0, None, 100.0, (False, None, 100.0)),
        (-40.0, None, 100.0, (True, None, 0.0)),
        (math.inf, None, 100.0, (False, None, 100.0)),
        (-math.inf, None, 100.0, (True, None, 0.0)),
        (40.0, -50.0, None, (False, 0.0, None)),
        (-80.0, -50.0, None, (True, -50.0, None)),
        (30.0, -50.0, 50.0, (False, 0.0, 50.0)),
        (-30.0, -50.0, 50.0, (True, -50.0, 0.0)),
        (math.inf, -50.0, 50.0, (False, 0.0, 50.0)),
        (30.0, 0.0, 80.0, (False, 0.0, 80.0)),
        (-30.0, 0.0, 80.0, (False, 0.0, 80.0)),
        (-30.0, 0.0, None, (False, 0.0, None)),
        (30.0, -80.0, 0.0, (True, -80.0, 0.0)),
        (30.0, None, -50.0, (True, None, -50.0)),
        (30.0, 0.0, None, (False, 0.0, None)),
        (30.0, None, 0.0, (True, None, 0.0)),
    ],
)
def test_one_side(radius, low, high, expected):
    """Mutation: each branch."""
    assert ses._one_side(radius, low, high) == expected


def _variable(lens, row, curvature=True):
    problem = OptimizationProblem()
    ses._add_variable(problem, lens, row, curvature)
    return problem.variables[0]


def _row(kind="radius", surface=1, low=None, high=None):
    return {"type": kind, "surface": surface, "coeff": None, "min": low, "max": high}


def test_a_radius_is_a_curvature_on_its_side(session):
    """Mutation: ``_one_side`` left out."""
    lens = _cooke(session)
    radius = _num(lens.surfaces[1].geometry.radius)
    assert radius > 0
    scaled = _variable(lens, _row(low=-50.0, high=50.0))
    assert isinstance(scaled.variable.scaler, CurvatureScaler)
    assert scaled.variable.scaler.negative is False
    low, high = scaled.bounds
    assert (low, high) == (pytest.approx(10 / 50.0), None)
    negative = _variable(lens, _row(surface=3, low=-50.0, high=50.0))
    assert negative.variable.scaler.negative is True
    assert negative.bounds[1] == pytest.approx(10 / -50.0)
    assert _variable(lens, _row()).bounds == (None, None)


def test_a_surface_without_a_radius_is_refused_by_code(session):
    """Mutation: the radius read outside the block that refuses."""
    lens = _cooke(session)
    lens.surfaces[1].geometry = SimpleNamespace()
    with pytest.raises(ValueError, match=r"^\[bad_input\]"):
        ses._add_variable(OptimizationProblem(), lens, _row(), True)


def test_without_curvature_the_radius_is_optilands(session):
    """Mutation: the curvature in the first pass."""
    variable = _variable(_cooke(session), _row(low=-50.0, high=50.0), False)
    assert not isinstance(variable.variable.scaler, CurvatureScaler)


def test_a_radius_of_0_keeps_the_plain_variable(session):
    """Mutation: the radius of 0 scaled, which is infinite."""
    lens = _cooke(session)
    lens.updater.set_radius(0.0, 1)
    variable = _variable(lens, _row())
    assert not isinstance(variable.variable.scaler, CurvatureScaler)


def test_a_reciprocal_radius_stays_the_callers(session):
    """Mutation: a ``CurvatureScaler`` on it, or its bounds cut."""
    lens = _cooke(session)
    row = _row("reciprocal_radius", low=-0.1, high=0.1)
    scaled, plain = _variable(lens, row, True), _variable(lens, row, False)
    assert not isinstance(scaled.variable.scaler, CurvatureScaler)
    assert scaled.bounds == plain.bounds
    assert scaled.bounds[0] < 0 < scaled.bounds[1]


@pytest.mark.parametrize("curvature, conic", [(True, 0.0), (False, -0.5)])
def test_a_flat_radius_loses_its_conic_only_in_curvature(session, curvature, conic):
    """Mutation: the conic kept; cleared also after a plain radius."""
    lens = _cooke(session)
    lens.updater.set_radius(math.inf, 1)
    lens.updater.set_conic(-0.5, 1)
    ses._clear_flat_conics(lens, [_row()], curvature)
    assert _num(lens.surfaces[1].geometry.k) == conic
    lens.updater.set_conic(-0.5, 1)
    ses._clear_flat_conics(lens, [_row("reciprocal_radius")], curvature)
    assert _num(lens.surfaces[1].geometry.k) == 0.0


@pytest.mark.parametrize("curvature, conic", [(True, 0.0), (False, -0.5)])
def test_the_judgement_of_a_pass_asks_for_its_curvature(session, curvature, conic):
    """Mutation: ``curvature`` not handed on by ``_judge_pass``."""
    original = _cooke(session)
    original.updater.set_radius(math.inf, 1)
    original.updater.set_conic(-0.5, 1)
    rows = [_row()]
    build = ses.replace(_build(), lens=ses.copy.deepcopy(original))
    done = ses._judge_pass(
        original, build, _outcome(), None, rows, False, curvature=curvature
    )
    assert _num(done.lens.surfaces[1].geometry.k) == conic


def test_the_build_hands_on_the_curvature(session):
    """Mutation: ``curvature`` not handed to the variables."""
    original = _cooke(session)
    rows = ses._opt_variables(original, [{"type": "radius", "surface": 1}])
    ops = _one_row(original)
    for curvature in (True, False):
        build = session._build_optimize(
            original, rows, ops, None, None, curvature=curvature
        )
        scaler = build.problem.variables[0].variable.scaler
        assert isinstance(scaler, CurvatureScaler) is curvature
