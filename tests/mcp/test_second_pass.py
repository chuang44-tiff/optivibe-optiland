"""``optimize`` goes on once in curvature, from the lens its first pass leaves.

The runs and the measurings of the variables are mostly played by stand-ins: each
test says what every run does and reads what the call made of it. A run or a
measuring that nobody planned fails the test, and so does one that was planned
and did not come. Each test names the mutation it catches.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")

from optiland.optimization import CancelToken  # noqa: E402

from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design import optimize as opt  # noqa: E402
from optivibe_optiland.design.optimize import (  # noqa: E402
    CurvatureScaler,
    LateralColorBlock,
    OptimizeOutcome,
)
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_asphere import COOKE_OPS  # noqa: E402
from test_two_stage_floors import (  # noqa: E402, F401
    BEST,
    FLOOR,
    SPOT,
    VARS,
    WAVE,
    _events,
    _gap,
    _num,
    _set,
    _start,
    _trail,
    linked,
    token,
)
from test_zoom import _zoom  # noqa: E402
from test_zoom_optimize import RADIUS_1, _stub  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

# the variables' count and N, the evaluations one run needs: measuring and a step
_COUNT = len(VARS)
_N = 2 * _COUNT + 3
_STATUS = {"converged": 1, "max_iter": 0, "cancelled": -4}
_WHILE = "the budget ended while the variables were measured"


# --- the player ---------------------------------------------------------------


def _r(
    apply=None,
    *,
    kept=True,
    steps=1,
    reason="converged",
    evals=10,
    seconds=1.0,
    press=None,
    before=None,
    after=None,
    how=None,
    verdict=None,
    after_end=None,
):
    """What one run does.

    ``how``: None for a run that ends; ``"raises_inside"`` for the outcome of an
    exception inside the optimizer; ``"no_start"`` for an outcome returned before
    the optimizer started; ``"end_only"`` for ``on_end`` without ``on_start``;
    ``"raise"`` for an exception out of ``optimize_and_verify``. ``after_end``
    is called once ``on_end`` has returned, as the lens is verified next.
    """
    return SimpleNamespace(**locals())


def _m(count=5, *, took=0.0, stopped=False, late=False, raises=False):
    """What one measuring of the variables does; ``late`` is a STOP at its end."""
    return SimpleNamespace(**locals())


def _floor_rows(problem):
    return [
        (row.operand_type, row.input_data["surface_number"], row.min_val, row.weight)
        for row in problem.operands.operands
        if row.operand_type in ("center_thickness", "edge_thickness")
    ]


class _Player:
    """Stand in for ``optimize_and_verify`` and ``scale_by_effect``.

    ``measures`` None lets every measuring take 5 evaluations, ``"real"`` calls
    the real one.
    """

    def __init__(self, monkeypatch, runs, measures, repeat=False):
        self.runs, self.measures, self.repeat = runs, measures, repeat
        self.log, self.measured = [], 0
        self.clock = 1000.0
        self.real_scale = ses.scale_by_effect
        monkeypatch.setattr(
            ses,
            "time",
            SimpleNamespace(monotonic=lambda: self.clock, sleep=time.sleep),
        )
        monkeypatch.setattr(ses, "optimize_and_verify", self.run)
        monkeypatch.setattr(ses, "scale_by_effect", self.scale)

    def scale(self, problem, lenses, cancel_token=None):
        self.measured += 1
        if self.measures == "real":
            return self.real_scale(problem, lenses, cancel_token)
        if self.measures is None:
            return 5, False
        if self.measured > len(self.measures):
            pytest.fail("a measuring nobody planned")
        spec = self.measures[self.measured - 1]
        self.clock += spec.took
        if spec.raises:
            raise RuntimeError("no jacobian")
        if spec.stopped or spec.late:
            cancel_token.cancel()
        return spec.count, spec.stopped

    def run(self, problem, lens, optimizer, **kwargs):
        if len(self.log) >= len(self.runs) and not self.repeat:
            pytest.fail("a run nobody planned")
        spec = self.runs[min(len(self.log), len(self.runs) - 1)]
        token = kwargs.get("cancel_token")
        self.log.append(
            SimpleNamespace(
                problem=problem,
                lens=lens,
                maxiter=kwargs["maxiter"],
                max_seconds=kwargs["max_seconds"],
                floors=_floor_rows(problem),
                blocks=[
                    (b.Hx, b.Hy, b.wavelength, b.axis, b.weight)
                    for b in problem.residual_blocks
                    if isinstance(b, LateralColorBlock)
                ],
                variables=list(problem.variables),
            )
        )
        if spec.how == "raise":
            raise RuntimeError("no merit")
        quality = kwargs["quality"]
        before, merit_before = quality(), _num(problem.sum_squared())
        self.log[-1].quality = before
        if spec.before is not None:
            before = spec.before
        observers = kwargs.get("observers") or []
        self.clock += spec.seconds
        if spec.how == "no_start":
            return OptimizeOutcome(
                "fail",
                "the starting merit is not finite",
                merit_before,
                None,
                None,
                "",
                (),
                quality_before=before,
            )
        if spec.how != "end_only":
            for observer in observers:
                observer.on_start(None)
                for _ in range(spec.steps):
                    observer.on_step(None)
        if spec.press == "run":
            token.cancel()
        if spec.how == "raises_inside":
            return OptimizeOutcome(
                "fail",
                "the optimizer raised RuntimeError: boom; restored",
                merit_before,
                None,
                None,
                "",
                (),
                run_time_s=spec.seconds,
                quality_before=before,
            )
        if spec.apply is not None and spec.kept:
            spec.apply(lens)
        after = quality() if spec.after is None else spec.after
        merit_after = _num(problem.sum_squared())
        reason = "cancelled" if spec.press == "run" else spec.reason
        for observer in observers:
            status = _STATUS.get(reason, -2)
            observer.on_end(None, SimpleNamespace(n_evals=spec.evals, status=status))
        if spec.after_end is not None:
            spec.after_end()
        if spec.press == "check":
            token.cancel()
        return OptimizeOutcome(
            spec.verdict or ("pass" if spec.kept else "fail"),
            "the stand-in keeps it" if spec.kept else "the stand-in says no; restored",
            merit_before,
            merit_after,
            True,
            "stub",
            (),
            stop_reason=reason,
            iterations=0 if spec.how == "end_only" else spec.steps,
            stopped_at_start=spec.press == "run" and not spec.steps,
            run_time_s=spec.seconds,
            quality_before=before,
            quality_after=after,
            evaluations=spec.evals,
        )

    def done(self):
        assert len(self.log) == len(self.runs), "a planned run did not come"
        if isinstance(self.measures, list):
            assert self.measured == len(self.measures), "a measuring did not come"


@pytest.fixture
def play(monkeypatch):
    players = []

    def make(*runs, measures=None, repeat=False, patch=None):
        players.append(_Player(patch or monkeypatch, runs, measures, repeat))
        return players[-1]

    yield make
    for player in players:
        if not player.repeat:
            player.done()


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _call(
    session, handle=None, *, floors=None, merit=SPOT, variables=VARS, **extra
) -> dict:
    handle = handle or _start(session)
    extra.setdefault("maxiter", 1000)
    extra.setdefault("max_seconds", 100)
    result = session.optimize(
        handle, variables, floors=floors, default_merit=merit, **extra
    )
    json.dumps(result, allow_nan=False)
    return result


def _staged(session, handle=None, **extra) -> dict:
    return _call(session, handle, floors=FLOOR, **extra)


def _heads(result):
    return [w.split(":")[0] for w in result["warnings"]]


def _said(result, head):
    return [w for w in result["warnings"] if w.startswith(f"{head}:")]


def _alone(tmp_path, play, monkeypatch, runs, **call):
    """The same call without a second pass: its answer, lens and trail."""
    (tmp_path / "alone").mkdir()
    session = DesignSession(tmp_path / "alone")
    handle = _start(session)
    with monkeypatch.context() as patch:
        patch.setattr(ses, "_second_budget", lambda *args, **kwargs: None)
        play(*runs, patch=patch)
        answer = _call(session, handle, **call)
    return answer, session._get(handle).to_dict(), _trail(session)


# what a second pass adds to an answer whose lens it does not change
_COUNTS = ("second_pass", "evaluations", "run_time_s", "budget_reached")


def _without(answer, *keys):
    return {key: value for key, value in answer.items() if key not in keys}


# --- rule 4: when a second pass starts -----------------------------------------


@pytest.mark.parametrize(
    "first",
    [
        _r(reason="max_iter"),
        _r(reason="time_budget"),
        _r(reason="no_progress"),
        _r(reason="infeasible"),
        _r(reason="stopped"),
        _r(how="raises_inside"),
        _r(kept=False, verdict="refused"),
        _r(press="run"),
        _r(evals=None),
    ],
    ids=[
        "max_iter",
        "time_budget",
        "no_progress",
        "infeasible",
        "stopped",
        "raised",
        "refused",
        "stop",
        "evaluations_unknown",
    ],
)
def test_no_second_pass_without_its_condition(session, play, token, first):
    """Mutation: one condition left out; the run nobody planned fails."""
    play(first)
    assert _call(session)["second_pass"] is None


def test_a_dry_run_has_no_second_pass(session, play):
    """Mutation: the key in a dry run."""
    play()
    assert "second_pass" not in _call(session, dry_run=True)


def test_a_zoom_has_none(session, monkeypatch):
    """Mutations: the key left out; a second pass on a zoom."""
    monkeypatch.setattr(ses, "_second_budget", _never)
    handle = _zoom(session)
    _stub(monkeypatch, lambda problem: None)
    result = session.optimize(handle, [RADIUS_1], floors=None, default_merit=SPOT)
    assert result["second_pass"] is None


def _never(*args, **kwargs):
    pytest.fail("a second pass was asked for")


def test_a_step_of_a_ramp_has_none(session, play, monkeypatch):
    """Mutation: the step of a ramp not left out."""
    monkeypatch.setattr(ses, "_second_budget", _never)
    play(_r(), repeat=True)
    answers = []
    real = session.optimize

    def spy(*args, **kwargs):
        answers.append(real(*args, **kwargs))
        return answers[-1]

    monkeypatch.setattr(session, "optimize", spy)
    handle = _start(session, image=BEST)
    result = session.ramp_aperture(
        handle,
        10.3,
        VARS,
        floors=None,
        default_merit=SPOT,
        step=0.3,
        maxiter=30,
        max_seconds=100,
    )
    json.dumps(result, allow_nan=False)
    steps = [answer for answer in answers if "second_pass" in answer]
    assert steps and all(answer["second_pass"] is None for answer in steps)


def test_stop_is_asked_last(session, play, token):
    """Mutations: a second pass after a STOP; the call not "cancelled"."""
    play(_r(press="check"))
    result = _call(session)
    assert result["second_pass"] is None
    assert result["stop_reason"] == "cancelled"
    assert result["optimizer_message"] == "cancelled by user"


@pytest.mark.parametrize("stop", [None, "check"], ids=["run", "stopped"])
@pytest.mark.parametrize(
    ("first", "why", "reason"),
    [
        (
            _r(evals=1000 - _N + 1, press=None),
            "no evaluations left for it: call optimize again from here, or give "
            "more maxiter",
            "max_iter",
        ),
        (
            _r(seconds=99.5),
            "no time left for it: call optimize again from here, or give more "
            "max_seconds",
            "time_budget",
        ),
        (
            _r(evals=999, kept=False),
            "no evaluations left for it: give more maxiter",
            "max_iter",
        ),
    ],
    ids=["evaluations", "time", "not_kept"],
)
def test_a_missing_budget_is_said_and_changes_nothing(
    tmp_path, session, play, token, monkeypatch, first, why, reason, stop
):
    """Mutations: null instead; "call again" after a lens not kept; the call's
    ``stop_reason`` or ``budget_reached`` changed; STOP asked before the budget.
    """
    first = SimpleNamespace(**{**vars(first), "press": stop})
    today, _, trail = _alone(tmp_path, play, monkeypatch, [first])
    token._cancelled = False if stop is None else token.cancelled
    monkeypatch.setattr(ses, "_new_cancel_token", CancelToken)
    play(first)
    result = _call(session)
    assert result["second_pass"] == {
        "kept": False,
        "why": why,
        "stop_reason": reason,
        "iterations": 0,
        "evaluations": 0,
        "quality_before": None,
        "quality_after": None,
    }
    assert _without(result, "second_pass", "trail") == _without(
        today, "second_pass", "trail"
    )
    assert result["stop_reason"] == "converged"


@pytest.mark.parametrize(
    "first",
    [_r(evals=1000 - _N), _r(seconds=99.0)],
    ids=["N_evaluations", "one_second"],
)
def test_the_least_budget_starts_the_pass(session, play, first):
    """Mutation: one evaluation or one second more asked for."""
    player = play(first, _r())
    assert _call(session)["second_pass"]["kept"]
    assert player.measured == 1


@pytest.mark.parametrize(
    ("first", "light"),
    [
        # the measuring takes 5 of light's N
        (_r(evals=(1000 - 2 * _N) // 2), _r(evals=_N - 5)),
        (_r(seconds=49.0), _r(seconds=0.4)),
    ],
    ids=["2N_evaluations", "two_seconds"],
)
def test_light_leaves_firm_its_share(session, play, first, light):
    """Mutations: light takes 0.7 of what is left; 2 N or 2 s not enough."""
    player = play(first, first, light, _r())
    _staged(session)
    assert player.measured == 2
    left = 1000 - 2 * first.evals
    if left < 3 * _N:
        # 5 of the run's evaluations are the measuring's
        assert player.log[2].maxiter + 5 == left - _N
        assert player.log[3].maxiter + 5 == left - light.evals - 5


def test_firm_needs_n_evaluations(session, play):
    """Mutation: firm run with what only one step needs."""
    first = _r(evals=(1000 - 2 * _N) // 2)
    # the light run leaves N - 1 of the 2 N
    player = play(first, first, _r(evals=_N - 4), measures=None)
    assert len(_staged(session)["stages"]) == 3
    assert player.measured == 1, "the firm stage was begun"


def test_the_second_pass_gets_the_seconds_left(session, play):
    """Mutations: the seconds of the whole call; the measuring's not taken off."""
    player = play(_r(seconds=60.0), _r(), measures=[_m(took=3.0)])
    _call(session)
    assert player.log[1].max_seconds == pytest.approx(37.0)


def test_the_firm_stage_gets_the_seconds_left(session, play):
    """Mutation: the seconds of the light run, or of its measuring, not taken off."""
    first = _r(seconds=10.0)
    player = play(
        first, first, _r(seconds=20.0), _r(), measures=[_m(took=4.0), _m(took=6.0)]
    )
    _staged(session)
    # light: 0.7 of the 80 left; firm: what it and both measurings leave
    assert player.log[2].max_seconds == pytest.approx(0.7 * 80.0 - 4.0)
    assert player.log[3].max_seconds == pytest.approx(80.0 - 20.0 - 4.0 - 6.0)


@pytest.mark.parametrize(
    ("count", "starts"), [(5, True), (6, False)], ids=["n_plus_2", "one_less"]
)
def test_no_run_under_one_step_after_its_measuring(session, play, count, starts):
    """Mutation: a run started with less than n + 2 evaluations."""
    runs = [_r(evals=1000 - _N)] + ([_r()] if starts else [])
    player = play(*runs, measures=[_m(count)])
    second = _call(session)["second_pass"]
    if starts:
        assert player.log[1].maxiter == _COUNT + 2
    else:
        assert second["stop_reason"] == "max_iter"
        assert second["why"].startswith(_WHILE)


def test_a_light_run_that_cannot_start_ends_the_pass(session, play):
    """Mutation: the firm stage without the light one."""
    play(_r(), _r(), measures=[_m(990)])
    second = _staged(session)["second_pass"]
    assert (second["stop_reason"], second["evaluations"]) == ("max_iter", 990)


@pytest.mark.parametrize(
    ("kept", "seconds", "advice"),
    [
        (True, 100, ": call optimize again from here, or give more max_seconds"),
        (True, 300, ": call optimize again from here"),
        (False, 100, ": give more max_seconds"),
        (False, 300, ""),
    ],
)
def test_the_advice_after_a_measuring_that_took_it_all(
    session, play, kept, seconds, advice
):
    """Mutations: a colon without advice; "give more" at the most allowed."""
    play(_r(kept=kept), measures=[_m(took=400.0)])
    second = _call(session, max_seconds=seconds)["second_pass"]
    assert second["why"] == _WHILE + advice
    assert second["stop_reason"] == "time_budget"


# --- rule 6: which lens stands ---------------------------------------------------

_SHORT = "gap after surface 3"


@pytest.mark.parametrize("staged", [False, True], ids=["one_run", "two_stages"])
@pytest.mark.parametrize(
    ("kept", "first", "second", "stands", "why"),
    [
        (False, (1.0, None), (1.5, 7.0), True, "quality 8 -> 7"),
        (True, (2.0, 4.0), (2.0, 3.0), True, "quality 8 -> 3"),
        (True, (2.0, 4.0), (1.9, 3.0), True, f"the {_SHORT} is 1.9 mm, short"),
        (True, (2.0, 4.0), (1.5, 3.0), False, f"but its {_SHORT} is 1.5 mm, short"),
        (True, (1.9, 4.0), (2.0, 6.0), True, f"but the {_SHORT} was short"),
        (True, (2.0, 4.0), (2.0, 6.0), False, None),
    ],
    ids=["1", "2", "3_stands", "3_not", "4", "5"],
)
def test_which_lens_stands(session, play, staged, kept, first, second, stands, why):
    """Mutations: a row turned round; judged by the total merit; the limit left
    out, or asked of the first lens.
    """
    one = _r(_set(t3=first[0]), kept=kept, before=8.0, after=first[1])
    before = first[1] if kept else 8.0
    two = _r(_set(t3=second[0]), before=before, after=second[1])
    stages = 2 if staged else 1
    play(*[one] * stages, *[two] * stages)
    handle = _start(session)
    call = {"floors": FLOOR}
    if not staged:
        call.update(merit=None, operands=[{"name": "total_track", "target": 60.0}])
    result = _call(session, handle, **call)
    assert result["second_pass"]["kept"] is stands
    expected = second[0] if stands else first[0]
    assert _gap(session._get(handle), 3) == pytest.approx(expected)
    if why is not None:
        assert why in result["why"]
    if why is not None and _SHORT in why:
        # the floor first, then the images
        assert "floor of 2 mm you gave" in result["why"]
    assert result["quality_before"] == 8.0
    assert result["quality_after"] == (second[1] if stands else first[1])


def test_a_floor_held_lightly_and_far_short_is_named(session, play):
    """Mutation: "only lightly" said where a floor is over the limit."""
    one = _r(_set(t3=2.0), before=8.0, after=4.0)
    light = _r(_set(t3=1.5), before=4.0, after=3.0)
    play(one, one, light, _r(kept=False, before=4.0, after=3.5))
    result = _staged(session)
    assert not result["second_pass"]["kept"]
    assert f"its {_SHORT} is 1.5 mm, short" in result["second_pass"]["why"]


def test_an_image_that_cannot_be_read_leaves_the_first_lens(session, play):
    """Mutation: an unreadable image counted as no worse."""
    play(_r(_set(t6=BEST), before=8.0, after=4.0), _r(_set(t6=43.0), after=math.nan))
    handle = _start(session)
    second = _call(session, handle)["second_pass"]
    assert second["why"] == "the image merit could not be read"
    assert _gap(session._get(handle), 6) == pytest.approx(BEST)


@pytest.mark.parametrize("kept", [True, False], ids=["kept", "not_kept"])
def test_a_second_pass_without_a_step_leaves_the_first_answer(
    tmp_path, session, play, monkeypatch, kept
):
    """Mutation: the step not asked for."""
    first = _r(_set(t6=BEST), kept=kept)
    today, lens, trail = _alone(tmp_path, play, monkeypatch, [first])
    play(first, _r(_set(t6=43.0), steps=0))
    handle = _start(session)
    result = _call(session, handle)
    assert _without(result, *_COUNTS) == _without(today, *_COUNTS)
    assert session._get(handle).to_dict() == lens
    assert result["second_pass"]["why"] == "no step was accepted"
    if kept:
        own = ("run_time_s", "time")
        assert _without(_trail(session), *own) == _without(trail, *own)
    else:
        assert _trail(session) is None and trail is None


def test_default_floors_and_color_rows_are_held(session, play):
    """Mutations: floors capped again; their weight 100 times; rows made again."""

    def thinner(lens):
        _set(t3=0.6)(lens)
        lens.updater.set_radius(1.1 * _num(lens.surfaces[1].geometry.radius), 1)

    player = play(_r(thinner), _r())
    result = _call(session, floors="default", merit=WAVE)
    first, second = player.log
    assert second.floors == first.floors != []
    assert second.blocks == first.blocks != []
    assert result["second_pass"]["kept"]


@pytest.mark.parametrize(
    ("first", "second", "stands", "thickness"),
    [
        # the image better, a default floor broken by far: the second stands
        ((None, 4.0), (0.5, 3.0), True, 0.5),
        # the image worse, the floor the first broke repaired: the first stands
        ((0.5, 4.0), (1.0, 6.0), False, 0.5),
    ],
    ids=["second", "first"],
)
def test_default_floors_do_not_decide(session, play, first, second, stands, thickness):
    """Mutation: default floors judged as floors the caller gave."""
    thinned = None if first[0] is None else _set(t3=first[0])
    one = _r(thinned, before=8.0, after=first[1])
    two = _r(_set(t3=second[0]), before=first[1], after=second[1])
    play(one, two)
    handle = _start(session)
    result = _call(session, handle, floors="default", merit=WAVE)
    assert result["second_pass"]["kept"] is stands
    assert _gap(session._get(handle), 3) == pytest.approx(thickness)
    assert "floor_violation" in _heads(result)


def test_the_notes_are_of_the_build_that_stands(session, play, monkeypatch):
    """Mutation: the notes of the first build after the second's lens stands."""
    real, calls = DesignSession._build_optimize, []

    def build(self, *args, **kwargs):
        calls.append(1)
        made = real(self, *args, **kwargs)
        left_out = f"floor_left_out: build {len(calls)}"
        return replace(
            made,
            stale=[f"floor_heights_stale: build {len(calls)}"],
            start_notes=[*made.start_notes, left_out],
            left_out=left_out,
        )

    monkeypatch.setattr(DesignSession, "_build_optimize", build)
    play(_r(), _r())
    result = _call(session)
    assert result["second_pass"]["kept"]
    for head in ("floor_heights_stale", "floor_left_out"):
        assert _said(result, head) == [f"{head}: build 2"]


# --- rule 7: how a second pass can end -----------------------------------------


def _build_raises(monkeypatch, at):
    real, calls = DesignSession._build_optimize, []

    def build(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == at:
            raise RuntimeError("no problem")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(DesignSession, "_build_optimize", build)


_BROKE = "it could not start: RuntimeError: "
# second runs, measurings, then stop_reason, iterations, evaluations, kept, why
_ONE_RUN = {
    "no_progress": (
        [_r(kept=False, reason="no_progress", steps=0)],
        None,
        ("no_progress", 0, 15, False, "the stand-in says no"),
    ),
    "infeasible": (
        [_r(kept=False, reason="infeasible", steps=2)],
        None,
        ("infeasible", 2, 15, False, "the stand-in says no"),
    ),
    "stopped": (
        [_r(kept=False, reason="stopped")],
        None,
        ("stopped", 1, 15, False, "the stand-in says no"),
    ),
    "raises_inside": (
        [_r(how="raises_inside")],
        None,
        (None, None, None, False, "the optimizer raised"),
    ),
    "no_start": (
        [_r(how="no_start")],
        None,
        (None, None, None, False, "the starting merit is not finite"),
    ),
    "raise": (
        [_r(how="raise")],
        None,
        (None, 0, None, False, _BROKE + "no merit"),
    ),
    "stop_in_measuring": (
        [],
        [_m(stopped=True)],
        ("cancelled", 0, 5, False, "stopped"),
    ),
    "no_time_left": ([], [_m(took=200.0)], ("time_budget", 0, 5, False, _WHILE)),
    "none_left": ([], [_m(990)], ("max_iter", 0, 990, False, _WHILE)),
    # both are out: the time is what is said
    "neither_left": (
        [],
        [_m(990, took=200.0)],
        ("time_budget", 0, 990, False, _WHILE),
    ),
    "measuring_raises": (
        [],
        [_m(raises=True)],
        (None, 0, None, False, _BROKE + "no jacobian"),
    ),
    "build_raises": ([], [], (None, 0, None, False, _BROKE + "no problem")),
}
_TWO_STAGES = {
    "firm_build_raises": ([_r()], [_m()], ("converged", 1, 15, True, None)),
    "firm_measuring_raises": (
        [_r()],
        [_m(), _m(raises=True)],
        ("converged", 1, None, True, None),
    ),
    "stop_in_firm_measuring": (
        [_r()],
        [_m(), _m(stopped=True)],
        ("cancelled", 1, 20, True, None),
    ),
    "none_left_for_firm": (
        [_r()],
        [_m(), _m(990)],
        ("converged", 1, 1005, True, None),
    ),
    "firm_run_raises": (
        [_r(), _r(how="raise")],
        None,
        ("converged", 1, None, True, None),
    ),
    "firm_raises_inside": (
        [_r(), _r(how="raises_inside")],
        None,
        (None, 1, None, True, None),
    ),
}


@pytest.mark.parametrize("kept", [True, False], ids=["kept", "not_kept"])
@pytest.mark.parametrize("case", [*_ONE_RUN, *_TWO_STAGES])
def test_how_a_second_pass_can_end(session, play, token, monkeypatch, case, kept):
    """Mutations: the first lens lost; an exception passed on; null added up; a
    measuring not counted.
    """
    staged = case in _TWO_STAGES
    second, measures, expected = (_TWO_STAGES if staged else _ONE_RUN)[case]
    first = [_r(_set(t6=BEST, t3=2.0), kept=kept)] * (2 if staged else 1)
    if case.endswith("build_raises"):
        _build_raises(monkeypatch, 4 if staged else 2)
    play(*first, *second, measures=measures)
    handle = _start(session)
    result = (_staged if staged else _call)(session, handle)
    stop_reason, iterations, evaluations, stands, why = expected
    said = result["second_pass"]
    assert (said["stop_reason"], said["iterations"]) == (stop_reason, iterations)
    assert said["evaluations"] == evaluations
    total = None if evaluations is None else evaluations + 10 * len(first)
    assert result["evaluations"] == total
    assert said["kept"] is stands
    if why is not None:
        assert said["why"].startswith(why)
    if case == "raises_inside":
        assert isinstance(said["quality_before"], float)
    if stop_reason == "cancelled":
        assert result["stop_reason"] == "cancelled"
    elif not stands:
        assert result["stop_reason"] == "converged"
    if kept:
        assert result["verdict"] == "pass"
        assert _gap(session._get(handle), 6) == pytest.approx(BEST)


_TWO, _THREE = _r(seconds=2.0), _r(seconds=3.0)


@pytest.mark.parametrize(
    ("staged", "second", "measures", "total"),
    [
        (False, [_THREE], [_m(took=4.0)], 9.0),
        (False, [], [_m(took=200.0)], 202.0),
        (False, [], [_m(took=4.0, raises=True)], 6.0),
        (True, [_THREE, _THREE], [_m(took=4.0), _m(took=5.0)], 19.0),
        (True, [_THREE], [_m(took=4.0), _m(990, took=5.0)], 16.0),
        (True, [_THREE], [_m(took=4.0), _m(took=5.0, raises=True)], 16.0),
        (False, [_r(how="raise")], [_m(took=4.0)], 6.0),
        (False, [_r(how="no_start")], [_m(took=4.0)], 6.0),
        (True, [_r(how="raise")], [_m(took=4.0)], 8.0),
        (True, [_THREE, _r(how="raise")], [_m(took=4.0), _m(took=5.0)], 16.0),
    ],
    ids=[
        "one_run",
        "no_time",
        "raises",
        "two_stages",
        "no_firm",
        "firm_raises",
        "run_raises",
        "no_start",
        "light_run_raises",
        "firm_run_raises",
    ],
)
def test_every_second_of_both_passes_is_counted(
    session, play, staged, second, measures, total
):
    """Mutations: a measuring's seconds lost, with its run or without one."""
    play(*[_TWO] * (2 if staged else 1), *second, measures=measures)
    result = (_staged if staged else _call)(session)
    assert result["run_time_s"] == pytest.approx(total)


def test_a_refusal_in_the_second_pass_is_said_in_its_own_words(
    session, play, monkeypatch
):
    """Mutation: the name of the exception put before a refusal's text."""
    real, calls = DesignSession._build_optimize, []

    def build(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("[optic_refused] no merit here")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(DesignSession, "_build_optimize", build)
    play(_r())
    second = _call(session)["second_pass"]
    assert second["why"] == "it could not start: [optic_refused] no merit here"


@pytest.mark.parametrize(
    ("second", "measures"),
    [
        (_r(how="raise"), None),
        (_r(_set(t6=43.0), press="run", kept=False), None),
        (_r(_set(t6=43.0), before=4.0, after=6.0), None),
        (None, [_m(stopped=True)]),
    ],
    ids=["raises", "stopped", "worse", "stopped_measuring"],
)
def test_the_first_lens_is_not_touched(
    tmp_path, session, play, token, monkeypatch, second, measures
):
    """Mutation: the second pass works on the lens of the first."""
    first = _r(_set(t6=BEST), before=8.0, after=4.0)
    _, lens, _ = _alone(tmp_path, play, monkeypatch, [first])
    play(first, *([] if second is None else [second]), measures=measures)
    handle = _start(session)
    result = _call(session, handle)
    assert result["verdict"] == "pass" and not result["second_pass"]["kept"]
    assert session._get(handle).to_dict() == lens


# --- the joined answer ---------------------------------------------------------


@pytest.mark.parametrize("stop", [None, "run"], ids=["run", "stopped"])
def test_the_steps_of_a_first_pass_without_one(session, play, token, stop):
    """Mutations: "no step" said of the call; the steps thrown away in silence."""
    play(_r(steps=0), _r(kept=False, steps=2, press=stop))
    result = _call(session)
    assert "no_step" not in _heads(result)
    assert "no step was accepted" not in result["why"]
    if stop is None:
        assert "run_stopped" not in _heads(result)
    else:
        (note,) = _said(result, "run_stopped")
        assert "stopped in its second pass" in note


def test_a_stopped_second_pass_that_is_discarded(session, play, token):
    """Mutation: the steps of the first named as if the second had none."""
    play(_r(steps=3), _r(kept=False, steps=2, press="run"))
    (note,) = _said(_call(session), "run_stopped")
    assert "stopped in its second pass" in note


@pytest.mark.parametrize(
    ("second", "measures"),
    [
        (_r(steps=0, press="run"), None),
        (None, [_m(stopped=True)]),
        (None, [_m(late=True)]),
    ],
    ids=["in_its_run", "in_its_measuring", "after_its_measuring"],
)
def test_stop_before_the_second_pass_stepped(session, play, token, second, measures):
    """Mutations: "no step was accepted" instead of "stopped"; a run begun after
    a STOP that the measuring did not see.
    """
    play(_r(), *([] if second is None else [second]), measures=measures)
    result = _call(session)
    assert result["second_pass"]["why"] == "stopped"
    assert result["stop_reason"] == "cancelled"


def test_run_stopped_names_the_steps_of_both_passes(session, play, token):
    """Mutation: joined after the warnings were made."""
    play(_r(steps=2), _r(steps=3, press="run"))
    result = _call(session)
    assert result["iterations"] == 5
    (note,) = _said(result, "run_stopped")
    assert "is step 5," in note


def test_warnings_speak_from_the_calls_start(session, play):
    """Mutation: ``quality_worse`` and ``focal_length`` against the second's own."""

    def stronger(lens):
        lens.updater.set_radius(1.2 * _num(lens.surfaces[1].geometry.radius), 1)
        _set(t3=1.9)(lens)

    play(
        _r(stronger, before=8.0, after=10.0),
        _r(_set(t3=2.0), before=10.0, after=13.0),
    )
    handle = _start(session)
    start = _num(session._get(handle).paraxial.f2())
    result = _call(
        session,
        handle,
        floors=FLOOR,
        merit=None,
        operands=[{"name": "total_track", "target": 60.0}],
    )
    assert result["second_pass"]["kept"]
    assert "quality_worse" in _heads(result)
    (note,) = _said(result, "focal_length")
    assert f"from {start:.4g} to" in note


def test_one_trail_file_with_both_passes(session, play):
    """Mutations: a file per pass; the stages of one pass."""
    play(*[_r(_set(t6=BEST))] * 4)
    result = _staged(session)
    assert [stage["pass"] for stage in result["stages"]] == [1, 1, 2, 2]
    assert _trail(session)["stages"] == result["stages"]
    assert result["trail"] == "trail/001.json"


# --- the variables of the second pass --------------------------------------------


def _physical(variable):
    """The bounds of a variable in the lens."""
    scaler = variable.variable.scaler
    return [
        None if bound is None else _num(scaler.inverse_scale(bound))
        for bound in variable.bounds
    ]


def test_a_radius_keeps_to_its_side_and_is_scaled(session, play):
    """Mutations: ``_one_side`` left out; no curvature; not scaled."""
    variables = [{"type": "radius", "surface": 1, "min": -100.0, "max": 100.0}]
    player = play(_r(), _r(), measures="real")
    _call(session, variables=variables)
    first, second = (run.variables[0] for run in player.log)
    assert not isinstance(first.variable.scaler, CurvatureScaler)
    scaler = second.variable.scaler
    assert isinstance(scaler, opt._EffectScaler)
    assert isinstance(scaler.own, CurvatureScaler) and not scaler.own.negative
    low, high = _physical(second)
    # the side of 0 is the open end of the curvature
    assert low == pytest.approx(100.0) and high is None


def test_both_stages_of_the_second_pass_run_in_curvature(session, play):
    """Mutation: the firm stage's radii optimized as radii, or not scaled."""
    player = play(*[_r()] * 4, measures="real")
    _staged(session)
    for number, run in enumerate(player.log):
        scaler = run.variables[0].variable.scaler
        if number < 2:
            assert not isinstance(scaler, CurvatureScaler | opt._EffectScaler)
        else:
            assert isinstance(scaler, opt._EffectScaler)
            assert isinstance(scaler.own, CurvatureScaler)


def test_a_reciprocal_radius_keeps_its_bounds_across_0(session, play):
    """Mutations: a second ``CurvatureScaler`` on it; its bounds cut."""
    row = {"type": "reciprocal_radius", "surface": 2, "min": -0.01, "max": 0.01}
    handle = _start(session)
    session.set_surface(handle, 2, radius=5000.0)

    def across(lens):
        lens.updater.set_radius(-500.0, 2)

    player = play(_r(), _r(across), measures="real")
    result = _call(session, handle, variables=[row])
    second = player.log[1].variables[0]
    assert isinstance(second.variable.scaler, opt._EffectScaler)
    assert not isinstance(second.variable.scaler.own, CurvatureScaler)
    assert _physical(second) == pytest.approx([-0.01, 0.01])
    assert result["second_pass"]["kept"]
    assert result["readback"]["surfaces"][2]["radius"] == pytest.approx(-500.0)


def test_a_radius_that_ends_flat_loses_its_conic(session, play):
    """Mutation: the conic kept."""
    handle = _start(session)
    session.set_surface(handle, 2, conic=-0.5)

    def flat(lens):
        lens.updater.set_radius(math.inf, 2)

    # a flat surface spoils the real image; the stand-in says it got better
    play(_r(before=8.0, after=4.0), _r(flat, before=4.0, after=3.0))
    result = _call(session, handle, variables=[{"type": "radius", "surface": 2}])
    assert result["second_pass"]["kept"]
    assert _num(session._get(handle).surfaces[2].geometry.k) == 0.0


# --- the window ------------------------------------------------------------------

_OK = _r(steps=2)
_ODD = {how: _r(how=how) for how in ("raise", "no_start", "end_only")}
# staged, runs, measurings, build that raises, maxiter
_WINDOW = {
    "two_runs": (False, [_OK, _OK], None, None),
    "four_runs": (True, [_OK] * 4, None, None),
    "three_runs": (True, [_OK] * 3, [_m(), _m(990)], None),
    "no_budget": (False, [_r(evals=999)], None, None),
    "stop_between_passes": (False, [_r(press="check")], [], None),
    # exactly what the next run needs is left
    "n_left": (False, [_r(steps=2, evals=1000 - _N), _OK], None, None),
    "two_n_left": (
        True,
        # (its light run then leaves too little for its firm stage)
        [_r(steps=2, evals=(1000 - 2 * _N) // 2)] * 2 + [_OK],
        None,
        None,
    ),
    # the first pass takes 20, the measuring 5: N for the firm stage
    "n_left_for_the_second_firm": (
        True,
        [_OK, _OK, _r(steps=2, evals=1000 - 20 - 5 - _N), _OK],
        None,
        None,
    ),
    "second_build_raises": (False, [_OK], [], 2),
    "stop_in_measuring": (False, [_OK], [_m(stopped=True)], None),
    "nothing_left_to_run": (False, [_OK], [_m(990)], None),
    "measuring_raises": (False, [_OK], [_m(raises=True)], None),
    "first_firm_build_raises": (True, [_OK] * 3, None, 2),
    "second_firm_build_raises": (True, [_OK] * 3, None, 4),
    "stop_after_light": (True, [_r(press="check")], [], None),
    "stop_after_second_light": (
        True,
        [_OK, _OK, _r(press="check")],
        [_m()],
        None,
    ),
    **{
        f"first_firm_{how}": (
            True,
            # a firm run that returns nothing to go on from ends the call
            [_OK, odd] + ([] if how == "no_start" else [_OK, _OK]),
            None,
            None,
        )
        for how, odd in _ODD.items()
    },
    **{
        f"second_light_{how}": (
            True,
            [_OK, _OK, odd] + ([] if how == "raise" else [_OK]),
            None,
            None,
        )
        for how, odd in _ODD.items()
    },
    **{
        f"second_firm_{how}": (True, [_OK, _OK, _OK, odd], None, None)
        for how, odd in _ODD.items()
    },
}


@pytest.mark.parametrize("case", _WINDOW)
def test_the_window_sees_one_run(linked, play, monkeypatch, case):
    """Mutations: the offset of one run; "check" twice or never; the debt not
    handed on.
    """
    session, _viewer, sent = linked
    staged, runs, measures, build = _WINDOW[case]
    if build is not None:
        _build_raises(monkeypatch, build)
    player = play(*runs, measures=measures)
    handle = _start(session)
    sent.clear()
    (_staged if staged else _call)(session, handle)
    assert [e["state"] for e in _events(sent, "run")] == ["start", "check", "end"]
    assert len(_events(sent, "setup")) == 1
    steps = sum(run.steps for run in runs if run.how is None)
    assert [e["iter"] for e in _events(sent, "step")] == list(range(1, steps + 1))
    order = [e.get("state", e["event"]) for e in sent]
    if steps:
        assert order.index("check") > max(
            i for i, name in enumerate(order) if name == "step"
        )
    assert len(player.log) == len(runs)


@pytest.mark.parametrize("staged", [False, True], ids=["one_run", "firm"])
def test_a_run_that_raises_inside_says_no_check(linked, play, staged):
    """Mutation: the debt kept by a run that reached the optimizer."""
    session, _viewer, sent = linked
    inside = _r(how="raises_inside")
    # one run: the second pass raises; two stages: its firm stage does
    play(*([_OK] * 3 if staged else [_OK]), inside)
    handle = _start(session)
    sent.clear()
    (_staged if staged else _call)(session, handle)
    assert [e["state"] for e in _events(sent, "run")] == ["start", "end"]


def test_the_window_reads_the_image_in_every_stage(linked, play):
    """Mutation: the merit with the floor rows told in a run of the second pass."""
    session, _viewer, sent = linked
    player = play(*[_r()] * 4)
    handle = _start(session)  # its flint stands under the floor
    sent.clear()
    _staged(session, handle)
    told = [e["merit"] for e in _events(sent, "step")]
    assert told == pytest.approx([run.quality for run in player.log])
    for run in player.log:
        assert _num(run.problem.sum_squared()) > 1.0001 * run.quality


@pytest.mark.parametrize(
    ("kept", "second", "reason"),
    [
        (False, _r(before=8.0, after=3.0), "converged"),
        (True, _r(press="run", kept=False), "cancelled"),
    ],
    ids=["second_stands", "stopped"],
)
def test_the_end_of_the_run_speaks_of_the_call(linked, play, kept, second, reason):
    """Mutation: the window told the end of the first pass."""
    session, _viewer, sent = linked
    play(_r(kept=kept, before=8.0, after=8.0), second)
    handle = _start(session)
    sent.clear()
    result = _call(session, handle)
    end = _events(sent, "run")[-1]
    assert (end["state"], end["stop_reason"], end["kept"]) == ("end", reason, True)
    assert end["merit"] == pytest.approx(result["merit_after"])


@pytest.mark.parametrize(
    "first",
    [{"reason": "max_iter"}, {"evals": 999}],
    ids=["not_converged", "budget_used"],
)
def test_check_is_said_at_once_when_nothing_follows(linked, play, first):
    """Mutation: "check" held back until the lens is verified."""
    session, _viewer, sent = linked
    seen = []
    play(
        _r(
            **first,
            after_end=lambda: seen.extend(e["state"] for e in _events(sent, "run")),
        )
    )
    handle = _start(session)
    sent.clear()
    _call(session, handle)
    assert seen == ["start", "check"]


@pytest.mark.parametrize(
    ("runs", "measures"),
    [
        # the firm stage of the first pass ends the call
        ([_r(), _r(reason="max_iter")], None),
        # the light stage of the second pass leaves too few for its firm stage
        ([_r(), _r(), _r(evals=970)], [_m()]),
    ],
    ids=["first_firm", "second_light"],
)
def test_check_is_said_at_once_after_a_later_run(linked, play, runs, measures):
    """Mutations: "check" of that run held back until the lens is verified."""
    session, _viewer, sent = linked
    seen = []
    runs[-1].after_end = lambda: seen.extend(e["state"] for e in _events(sent, "run"))
    play(*runs, measures=measures)
    handle = _start(session)
    sent.clear()
    _staged(session, handle)
    assert seen == ["start", "check"]


def test_a_radius_of_0_is_refused_before_any_run(session):
    """A surface of radius 0 has no sag, so no ray passes it and neither pass
    starts. Caught: the start not checked.
    """
    handle = _start(session)
    session.set_surface(handle, 2, radius=0)
    before = session._get(handle).to_dict()
    with pytest.raises(ValueError, match="untraceable design"):
        _call(session, handle, variables=[{"type": "radius", "surface": 2}])
    assert session._get(handle).to_dict() == before


def test_the_windows_values_are_in_mm(linked, play):
    """Mutation: the curvature told instead of the radius."""
    session, _viewer, sent = linked
    play(_OK, _OK, measures="real")
    handle = _start(session)
    sent.clear()
    _call(session, handle, variables=[{"type": "radius", "surface": 1}])
    values = [e["values"][0] for e in _events(sent, "step")]
    assert len(values) == 4 and values == pytest.approx([values[0]] * 4)
    assert values[0] > 10.0


# --- on the real optimizer -------------------------------------------------------


def test_a_radius_crosses_flat_in_the_second_pass(session):
    """Mutation: the radius optimized as a radius in the second pass."""
    answers = {}
    for kind in ("radius", "reciprocal_radius"):
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        session.set_surface(handle, 2, radius=5000.0)
        answers[kind] = session.optimize(
            handle, [{"type": kind, "surface": 2}], COOKE_OPS, floors=None
        )
    by_radius = answers["radius"]
    assert by_radius["readback"]["surfaces"][2]["radius"] < 0
    assert by_radius["second_pass"]["kept"]
    stuck = by_radius["second_pass"]["quality_before"]
    assert answers["reciprocal_radius"]["merit_after"] < stuck / 100


@pytest.mark.usefixtures("set_test_backend")
def test_the_evaluations_of_two_real_passes(session, monkeypatch):
    """Mutations: a measuring or a run not counted."""
    counts, measured = [], []
    minimize, scale = opt.minimize, ses.scale_by_effect

    def counted(problem, method, **kwargs):
        result = minimize(problem, method, **kwargs)
        counts.append(result.n_evals)
        return result

    def measuring(*args, **kwargs):
        measured.append(scale(*args, **kwargs))
        return measured[-1]

    monkeypatch.setattr(opt, "minimize", counted)
    monkeypatch.setattr(ses, "scale_by_effect", measuring)
    result = _staged(session)
    assert len(counts) == 4 and len(measured) == 2
    used = [count for count, _ in measured]
    assert result["evaluations"] == sum(counts) + sum(used)
    assert result["second_pass"]["evaluations"] == sum(counts[2:]) + sum(used)
    assert [stage["pass"] for stage in result["stages"]] == [1, 1, 2, 2]
