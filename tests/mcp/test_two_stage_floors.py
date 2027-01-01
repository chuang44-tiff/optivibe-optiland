"""Floors given to ``optimize`` with a default merit run in two stages.

The first stage holds the floors lightly, the second firmly, and the lens that
stands is chosen by the image part of the merit and by the floors. The stages are
mostly played by a stand-in for ``optimize_and_verify`` that moves the lens as a
test says, so that the choice is read on real lenses with their real merits and
floors. Each test names the mutation it catches.
"""

from __future__ import annotations

import json
import math
import re
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mcp")

from optiland.optic import Optic  # noqa: E402
from optiland.optimization import CancelToken, OptimizationProblem  # noqa: E402

from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland import watch  # noqa: E402
from optivibe_optiland.design import optimize as opt  # noqa: E402
from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.design.optimize import (  # noqa: E402
    LateralColorBlock,
    OptimizeOutcome,
    optimize_and_verify,
)
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_watch_events import _await, _linked, _only  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SPOT = {"kind": "spot", "rings": 2}
WAVE = {"kind": "wavefront", "rings": 2}
VARS = [
    {"type": "radius", "surface": 1},
    {"type": "thickness", "surface": 1},
    {"type": "thickness", "surface": 3},
    {"type": "thickness", "surface": 6},
]
# the flint of the CookeTriplet is 1 mm thick: it starts half under this floor
FLOOR = {"min_center_glass": 2.0}
# the image gap that focuses the CookeTriplet best, and two worse ones
BEST, START, WORSE = 42.2, 44.0, 46.0


def _num(value) -> float:
    return float(np.ravel(value)[0])


def _start(session, image=START, **gaps) -> str:
    """A CookeTriplet defocused to ``image``; ``t3`` sets another gap."""
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.set_surface(handle, 6, thickness=image)
    for name, value in gaps.items():
        session.set_surface(handle, int(name[1:]), thickness=value)
    return handle


def _set(**gaps):
    """Set the gaps ``t<surface>`` of a lens."""

    def apply(lens):
        for name, value in gaps.items():
            lens.updater.set_thickness(value, int(name[1:]))

    return apply


def _gap(lens, surface) -> float:
    return _num(lens.surfaces[surface].thickness)


def _weights(problem) -> set:
    return {
        row.weight
        for row in problem.operands.operands
        if row.operand_type in ("center_thickness", "edge_thickness")
    }


def _blocks(problem) -> list:
    return [b for b in problem.residual_blocks if isinstance(b, LateralColorBlock)]


_UNSET = object()


def _stage(
    apply=None,
    *,
    kept=True,
    steps=1,
    reason="converged",
    evals=10,
    seconds=1.0,
    press=None,
    why="the stand-in says no; restored",
    quality_before=_UNSET,
    quality_after=_UNSET,
    slow=0.0,
    took=None,
    told=_UNSET,
    ends=True,
    verdict=None,
):
    """What one stage does: move the lens, step, press STOP, and report.

    ``slow`` seconds pass before the optimizer starts and ``took`` while it runs
    (``seconds``, its own count, when not given); ``told`` is the evaluation
    count the observers hear at the end, and ``ends`` whether they hear it.
    """
    return SimpleNamespace(**locals())


def _play(monkeypatch, *specs):
    """Stand in for ``optimize_and_verify``; return what each stage was given."""
    log = []
    clock = [1000.0]
    monkeypatch.setattr(
        ses,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0], sleep=time.sleep),
    )

    def fake(problem, lens, optimizer, **kwargs):
        spec = specs[len(log)]
        token = kwargs.get("cancel_token")
        seen = SimpleNamespace(
            problem=problem,
            lens=lens,
            maxiter=kwargs["maxiter"],
            max_seconds=kwargs["max_seconds"],
            weights=_weights(problem),
            gaps=[_gap(lens, i) for i in range(1, len(lens.surfaces) - 1)],
            fno=abs(_num(lens.paraxial.FNO())),
            heights=[s.semi_aperture for s in lens.surfaces],
            blocks=[
                (b.Hx, b.Hy, b.wavelength, b.axis, b.weight) for b in _blocks(problem)
            ],
        )
        log.append(seen)
        quality = kwargs["quality"]
        before, merit_before = quality(), _num(problem.sum_squared())
        if spec.apply is not None:
            spec.apply(lens)
        after, merit_after = quality(), _num(problem.sum_squared())
        clock[0] += spec.slow
        for observer in kwargs.get("observers") or []:
            observer.on_start(None)
            for _ in range(spec.steps):
                observer.on_step(None)
        if spec.press == "run":
            token.cancel()
        clock[0] += (spec.seconds or 0.0) if spec.took is None else spec.took
        told = spec.evals if spec.told is _UNSET else spec.told
        for observer in (kwargs.get("observers") or []) if spec.ends else []:
            observer.on_end(None, SimpleNamespace(n_evals=told))
        if spec.press == "check":
            token.cancel()
        if spec.quality_before is not _UNSET:
            before = spec.quality_before
        if spec.quality_after is not _UNSET:
            after = spec.quality_after
        notes = ("stop_frozen: a note of the run",)
        return OptimizeOutcome(
            spec.verdict or ("pass" if spec.kept else "fail"),
            "merit 1 -> 0.5; the lens verifies" if spec.kept else spec.why,
            merit_before,
            merit_after,
            True,
            "stub",
            (*notes, f"verify_note_{len(log)}: of its check") if spec.kept else notes,
            stop_reason="cancelled" if spec.press == "run" else spec.reason,
            iterations=spec.steps,
            stopped_at_start=spec.press == "run" and not spec.steps,
            run_time_s=spec.seconds,
            quality_before=before,
            quality_after=after,
            evaluations=spec.evals,
        )

    monkeypatch.setattr(ses, "optimize_and_verify", fake)
    # these tests are about the first pass; the second has test_second_pass.py
    monkeypatch.setattr(ses, "_second_budget", lambda *args, **kwargs: None)
    return log


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def token(monkeypatch):
    """The token of the run, in the test's hands."""
    token = CancelToken()
    monkeypatch.setattr(ses, "_new_cancel_token", lambda: token)
    return token


def _run(session, handle=None, *, floors=FLOOR, merit=SPOT, variables=VARS, **extra):
    handle = handle or _start(session)
    extra.setdefault("max_seconds", 100)
    extra.setdefault("maxiter", 1000)
    result = session.optimize(
        handle, variables, floors=floors, default_merit=merit, **extra
    )
    json.dumps(result, allow_nan=False)
    return result


def _said(result, prefix):
    return [w for w in result["warnings"] if w.startswith(prefix)]


def _light(result):
    return _said(result, "floors_light:")


def _quality(session, lens, merit=SPOT, target=None, weight=1.0) -> float:
    """The merit without floor rows of a lens, built as the tool builds it."""
    problem = OptimizationProblem(batching=False)
    if target is not None:
        problem.add_operand("f2", target, weight=weight, input_data={"optic": lens})
    problem.add_default_merit(lens, kind=merit["kind"], rings=merit["rings"])
    ses._color_rows(problem, lens, {**merit, "weight": 1.0})
    return _num(problem.sum_squared())


def _trail(session):
    folder = session.root / "trail"
    if not folder.exists():
        return None
    (file,) = folder.glob("*.json")
    return json.loads(file.read_text(encoding="utf-8"))["optivibe_run"]


def _tail(reason_text, stopped=False):
    ending = (
        "Run optimize again only if the person asks."
        if stopped
        else "Run optimize again from here to firm them."
    )
    return (
        f"floors_light: the firm stage {reason_text}, so the floors were held "
        f"lightly; see floor_violation. {ending}"
    )


# --- weights -----------------------------------------------------------------

# a row in small units: optimize takes any weight for it
HEAVY_SPOT = {
    "name": "rms_spot_size",
    "surface_number": -1,
    "Hx": 0.0,
    "Hy": 0.0,
    "num_rays": 12,
    "wavelength": 0.55,
    "distribution": "uniform",
    "target": 0.0,
    "weight": 2000.0,
}


@pytest.mark.parametrize(
    ("merit", "operands", "light"),
    [
        (SPOT, None, 1.0),
        (WAVE, None, 10.0),
        ({**SPOT, "weight": 3.0}, None, 3.0),
        (SPOT, [HEAVY_SPOT], 1.0),
    ],
)
def test_the_weights_of_the_two_stages(
    session, monkeypatch, merit, operands, light
):
    """Mutations: one weight for both; the weight grows with an operand's (L1)."""
    log = _play(monkeypatch, _stage(), _stage())
    _run(session, merit=merit, operands=operands)
    assert [seen.weights for seen in log] == [{light}, {100 * light}]


def test_a_dry_run_builds_once_with_the_firm_weight(session, monkeypatch):
    """Mutation: the dry run takes the light weight, or the old one."""
    seen = []
    real = ses._opt_gates

    def gates(problem, lens):
        seen.append(_weights(problem))
        return real(problem, lens)

    monkeypatch.setattr(ses, "_opt_gates", gates)
    result = _run(session, operands=[HEAVY_SPOT], dry_run=True)
    assert seen == [{100.0}]
    assert "stages" not in result


def _spy_weights(monkeypatch):
    seen = []
    real = OptimizationProblem.add_physical_constraints

    def spy(self, optic, **kwargs):
        seen.append(kwargs["weight"])
        return real(self, optic, **kwargs)

    monkeypatch.setattr(OptimizationProblem, "add_physical_constraints", spy)
    return seen


def test_without_a_default_merit_the_weight_is_as_before(session, monkeypatch):
    """Mutation: the staged weights without a default merit."""
    seen = _spy_weights(monkeypatch)
    result = _run(
        session,
        merit=None,
        operands=[{"name": "f2", "target": 50.0, "weight": 3.0}],
        maxiter=20,
    )
    assert seen == [300.0]
    assert "stages" not in result


def test_a_ramp_keeps_the_old_weight_in_its_preflight_and_steps(
    session, monkeypatch
):
    """Mutation: the ramp's preflight or steps run in stages."""
    seen = _spy_weights(monkeypatch)
    handle = _start(session, image=BEST)
    result = session.ramp_aperture(
        handle,
        10.3,
        VARS,
        [{"name": "f2", "target": 50.0, "weight": 3.0}],
        floors=FLOOR,
        default_merit=SPOT,
        step=0.3,
        maxiter=30,
        max_seconds=100,
    )
    json.dumps(result, allow_nan=False)
    assert len(seen) > 2 and set(seen) == {300.0}


# --- the choice ---------------------------------------------------------------


def _floor_dict(session, handle):
    return session._get(handle).to_dict()


def test_a_better_image_is_kept(session, monkeypatch):
    """Mutation: the lens of stage 1 stored although stage 2's stands (L5)."""
    handle = _start(session)
    q_start = _quality(session, session._get(handle))
    _play(monkeypatch, _stage(_set(t6=43.0)), _stage(_set(t6=BEST, t3=2.0)))
    result = _run(session, handle)
    lens = session._get(handle)
    assert result["verdict"] == "pass" and not result["restored"]
    assert _gap(lens, 6) == pytest.approx(BEST)
    assert result["merit_before"] == pytest.approx(q_start, rel=1e-9)
    assert result["merit_before"] == result["quality_before"]
    assert result["merit_after"] == result["quality_after"]
    assert result["merit_after"] == pytest.approx(_quality(session, lens), rel=1e-9)
    assert result["why"] == (
        f"quality {result['merit_before']:.6g} -> {result['merit_after']:.6g}; "
        "the lens verifies"
    )
    assert result["gain_pct"] > 0
    assert _light(result) == []
    assert [s["floors"] for s in result["stages"]] == ["light", "firm"]
    assert result["stages"][1] == {
        "pass": 1,
        "floors": "firm",
        "kept": True,
        "stop_reason": "converged",
        "iterations": 1,
        "quality_after": result["quality_after"],
    }
    assert _trail(session)["stages"] == result["stages"]
    assert result["iterations"] == 2 and result["run_time_s"] == 2.0


def test_the_firm_lens_goes_before_a_light_one_with_a_better_image(
    session, monkeypatch
):
    """Mutation: the choice takes the lens with the better image (L5)."""
    handle = _start(session)
    _play(monkeypatch, _stage(_set(t6=BEST)), _stage(_set(t6=43.0)))
    result = _run(session, handle)
    assert _gap(session._get(handle), 6) == pytest.approx(43.0)
    assert result["stages"][0]["quality_after"] < result["quality_after"]


def test_a_firm_stage_that_spoils_the_image_leaves_the_light_lens(
    session, monkeypatch
):
    """Mutation: only the last stage's lens is judged."""
    handle = _start(session)
    _play(monkeypatch, _stage(_set(t6=BEST)), _stage(_set(t6=WORSE)))
    result = _run(session, handle)
    lens = session._get(handle)
    assert result["verdict"] == "pass"
    assert _gap(lens, 6) == pytest.approx(BEST)
    assert _light(result) == [_tail("gave no better lens than the start")]
    assert result["iterations"] == 1
    # the light stage did not mend the floor: it is reported on the lens kept
    assert _said(result, "floor_violation:")


def test_a_worse_image_with_floors_held_at_the_start_is_restored(
    session, monkeypatch
):
    """Mutation: a candidate is kept whatever its image."""
    handle = _start(session)
    before = _floor_dict(session, handle)
    log = _play(monkeypatch, _stage(_set(t6=45.0)), _stage(_set(t6=WORSE)))
    result = _run(session, handle, floors={"min_center_glass": 0.5})
    assert result["verdict"] == "fail" and result["restored"]
    assert _floor_dict(session, handle) == before
    a, b = result["merit_before"], result["merit_after"]
    assert result["why"] == (
        f"neither the image (Q {a:.6g} -> {b:.6g}) nor the floors got better; restored"
    )
    # the candidate of the later stage
    assert b == result["stages"][1]["quality_after"]
    assert result["iterations"] == 2
    assert log[1].gaps[5] == pytest.approx(45.0)
    assert _light(result) == []
    assert _trail(session) is None
    assert _said(result, "verify_note") == []
    assert _said(result, "stop_frozen") == ["stop_frozen: a note of the run"]


@pytest.mark.parametrize("t3", [2.0, 1.5])
def test_a_repaired_floor_stands_although_the_image_is_worse(
    session, monkeypatch, t3
):
    """Mutations: only the image decides; "repaired" always; a kept lens said to
    be the one from before the call.
    """
    handle = _start(session)
    _play(monkeypatch, _stage(_set(t3=t3, t6=WORSE)), _stage(kept=False))
    result = _run(session, handle)
    assert result["verdict"] == "pass"
    assert _gap(session._get(handle), 3) == pytest.approx(t3)
    broken = _said(result, "floor_violation")
    # a kept lens is not the one from before the call
    assert all("run optimize again from here" in text for text in broken)
    assert bool(broken) == (t3 < FLOOR["min_center_glass"])
    how = "less broken" if broken else "repaired"
    assert result["why"] == (
        f"the floors are {how}, quality {result['merit_before']:.6g} -> "
        f"{result['merit_after']:.6g}; the lens verifies"
    )


def test_a_floor_made_worse_does_not_stand(session, monkeypatch):
    """Mutation: any change of the floors lets a lens stand."""
    handle = _start(session)
    _play(monkeypatch, _stage(_set(t3=0.8, t6=WORSE)), _stage(kept=False))
    result = _run(session, handle)
    assert result["verdict"] == "fail"
    assert _gap(session._get(handle), 3) == pytest.approx(0.99997)


def test_a_broken_floor_that_no_variable_moves_does_not_count(session, monkeypatch):
    """Mutation: F taken over every row."""
    handle = _start(session)
    variables = [v for v in VARS if v.get("surface") != 3]
    _play(monkeypatch, _stage(_set(t3=2.0, t6=WORSE)), _stage(kept=False))
    result = _run(session, handle, variables=variables)
    assert result["verdict"] == "fail"


@pytest.mark.parametrize(
    ("t3", "verdict"),
    [(1.99, "fail"), (1.97, "pass")],
)
def test_the_floor_tolerance_is_one_percent(session, monkeypatch, t3, verdict):
    """Mutation: F strict (0.995 of the floor counts), or wider than 1 %."""
    handle = _start(session, t3=t3)
    _play(monkeypatch, _stage(_set(t3=2.0, t6=WORSE)), _stage(kept=False))
    assert _run(session, handle)["verdict"] == verdict


def _unjudged(monkeypatch, marker):
    """A floor row of gap 1 cannot be judged while the image gap is ``marker``."""
    real = ses._floor_violation_note

    def note(operand, gap, kind, **kwargs):
        lens = operand.input_data["optic"]
        if gap == 1 and _gap(lens, 6) == pytest.approx(marker):
            raise ValueError("no value")
        return real(operand, gap, kind, **kwargs)

    monkeypatch.setattr(ses, "_floor_violation_note", note)


@pytest.mark.parametrize(("t3", "verdict"), [(2.0, "pass"), (1.5, "fail")])
def test_a_floor_without_a_value_at_the_start(session, monkeypatch, t3, verdict):
    """Mutation: an unjudged row counts 0, or any finite F stands against it."""
    _unjudged(monkeypatch, START)
    _play(monkeypatch, _stage(_set(t3=t3, t6=WORSE)), _stage(kept=False))
    assert _run(session)["verdict"] == verdict


def test_a_floor_without_a_value_on_the_result_does_not_stand_by_it(
    session, monkeypatch
):
    """Mutation: an unjudged row of X counts 0."""
    _unjudged(monkeypatch, WORSE)
    _play(monkeypatch, _stage(_set(t3=2.0, t6=WORSE)), _stage(kept=False))
    result = _run(session)
    assert result["verdict"] == "fail"


@pytest.mark.parametrize(
    ("q_start", "q_end", "verdict", "text"),
    [
        (None, 0.1, "fail", "Q not readable -> 0.1"),
        (0.1, None, "fail", "Q 0.1 -> not readable"),
        (0.1, math.inf, "fail", "Q 0.1 -> not readable"),
        (0.2, 0.1, "pass", "quality 0.2 -> 0.1"),
    ],
)
def test_an_image_number_that_cannot_be_read(
    session, monkeypatch, q_start, q_end, verdict, text
):
    """Mutation: a missing Q compares as 0, or the why is formatted from None."""
    spec = _stage(quality_before=q_start, quality_after=q_end)
    _play(monkeypatch, spec, spec)
    result = _run(session, floors={"min_center_glass": 0.5})
    assert result["verdict"] == verdict
    assert text in result["why"]


@pytest.mark.parametrize(
    ("q_start", "q_end", "verdict", "text"),
    [
        (None, 0.1, "pass", "quality not readable -> 0.1"),
        (0.1, None, "pass", "quality 0.1 -> not readable"),
    ],
)
def test_a_lens_stands_by_its_floors_without_an_image_number(
    session, monkeypatch, q_start, q_end, verdict, text
):
    """Mutation: a missing Q refuses the repaired floors too."""
    spec = _stage(_set(t3=2.0), quality_before=q_start, quality_after=q_end)
    _play(monkeypatch, spec, spec)
    result = _run(session)
    assert result["verdict"] == verdict
    assert result["why"] == f"the floors are repaired, {text}; the lens verifies"


def test_none_stands_with_the_start_judged_at_its_own_heights(
    session, monkeypatch
):
    """Mutation: the floor warnings of the rejected lens, or S judged released."""
    handle = session._store(_normalized())["handle"]
    floors = {"min_edge_glass": 3.0}
    before = _floor_dict(session, handle)
    lens = Optic.from_dict(before)
    expected = [
        w.replace(
            "; run optimize again from here, or change the floor",
            "; this is the lens from before the call",
        )
        for w in _floor_warnings_of(lens, floors)
    ]
    assert expected

    def thinner_edge_and_worse_image(lens):
        lens.updater.set_radius(25.0, 1)
        _set(t2=80.0)(lens)

    _play(monkeypatch, _stage(thinner_edge_and_worse_image), _stage(kept=False))
    variables = [
        {"type": "radius", "surface": 1},
        {"type": "thickness", "surface": 2},
    ]
    result = _run(session, handle, floors=floors, variables=variables)
    assert result["verdict"] == "fail"
    assert _said(result, "floor_violation:") == expected
    assert _floor_dict(session, handle) == before


def _normalized():
    lens = Optic()
    lens.surfaces.add(index=0, thickness=np.inf)
    lens.surfaces.add(
        index=1,
        radius=30.0,
        thickness=3.0,
        material="N-BK7",
        surface_type="chebyshev",
        coefficients=[[0.0, 0.0], [0.0, 0.0]],
        norm_x=10.0,
        norm_y=10.0,
    )
    lens.surfaces.add(index=2, radius=-30.0, thickness=40.0, is_stop=True)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 8.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.fields.add(y=15.0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _floor_warnings_of(lens, floors):
    """What the floors say of ``lens`` at the heights its run would start at."""
    ses._set_edge_heights(lens)
    problem = OptimizationProblem(batching=False)
    added = problem.add_physical_constraints(
        lens, **floors, mode="penalty", weight=1.0
    )
    return ses._floor_result_warnings([ses._FloorRows(lens, added, {2}, {1})])


# --- the four outcomes --------------------------------------------------------


def test_no_stage_stepped_and_the_start_stands(session, monkeypatch):
    """Mutations: a lens of a stage without a step is stored; floors_light."""
    handle = _start(session)
    held = session._get(handle)
    log = _play(
        monkeypatch,
        _stage(steps=0),
        _stage(steps=0, reason="no_progress"),
    )
    result = _run(session, handle)
    assert len(log) == 2
    assert session._get(handle) is held
    assert result["verdict"] == "pass" and not result["restored"]
    assert result["why"] == (
        f"no step was accepted; quality {result['quality_before']:.6g} -> "
        f"{result['quality_after']:.6g}; the lens verifies"
    )
    assert result["stop_reason"] == "no_progress" and result["iterations"] == 0
    (note,) = _said(result, "no_step:")
    assert "(no_progress). The lens is unchanged." in note
    assert _said(result, "verify_note") == ["verify_note_2: of its check"]
    assert _light(result) == []
    assert _trail(session) is None


def test_no_stage_stepped_and_the_last_was_not_kept(session, monkeypatch):
    """Mutation: outcome 4 says outcome 2's why, or takes the first stage's."""
    handle = _start(session)
    held = session._get(handle)
    _play(
        monkeypatch,
        _stage(steps=0),
        _stage(kept=False, steps=3, why="the merit got worse; restored"),
    )
    result = _run(session, handle)
    assert session._get(handle) is held
    assert result["verdict"] == "fail"
    assert result["why"] == "the merit got worse; restored"
    assert result["iterations"] == 3
    assert _light(result) == []


@pytest.mark.parametrize(
    ("second", "told"),
    [
        (_stage(steps=0, reason="converged"), None),
        (_stage(steps=0, reason="max_iter"), "made no step (max_iter)"),
        (_stage(steps=0, reason="no_progress"), "made no step (no_progress)"),
        (
            _stage(kept=False, why="the merit got worse; restored"),
            "was not kept: the merit got worse; restored",
        ),
    ],
    ids=["converged", "max_iter", "no_progress", "not_kept"],
)
def test_why_the_floors_are_held_lightly(session, monkeypatch, second, told):
    """Mutations: the reasons swapped; floors_light after a converged firm stage."""
    _play(monkeypatch, _stage(_set(t6=BEST)), second)
    result = _run(session)
    assert result["verdict"] == "pass"
    assert _light(result) == ([] if told is None else [_tail(told)])


@pytest.mark.parametrize(
    "second",
    [_stage(kept=False), _stage(_set(t6=WORSE)), _stage(_set(t6=BEST))],
    ids=["fails", "does_not_stand", "stands"],
)
def test_no_floors_light_without_a_light_lens(session, monkeypatch, second):
    """Mutation: floors_light although the light stage's lens is not the one."""
    _play(monkeypatch, _stage(steps=0), second)
    result = _run(session, floors={"min_center_glass": 0.5})
    assert _light(result) == []


def test_the_why_of_a_start_that_stands_without_a_number(session, monkeypatch):
    """Mutation: the why of outcome 3 formatted from None."""
    spec = _stage(steps=0, quality_before=None, quality_after=None)
    _play(monkeypatch, spec, spec)
    result = _run(session)
    assert result["why"] == (
        "no step was accepted; quality not readable -> not readable; "
        "the lens verifies"
    )


def test_a_light_stage_without_a_step_keeps_the_firm_lens_judged(
    session, monkeypatch
):
    """Mutation: a stage 1 without a step leaves stage 2 out."""
    _play(monkeypatch, _stage(steps=0), _stage(_set(t6=BEST)))
    result = _run(session)
    assert result["verdict"] == "pass" and len(result["stages"]) == 2
    assert _light(result) == []


def test_a_failed_light_stage_leaves_the_start_for_the_firm_one(
    session, monkeypatch
):
    """Mutation: stage 2 starts from a stage 1 lens that was not kept (L3)."""
    log = _play(monkeypatch, _stage(_set(t6=WORSE), kept=False), _stage())
    result = _run(session)
    assert log[1].gaps[5] == pytest.approx(START)
    assert result["stages"][0]["kept"] is False


def test_the_firm_stage_starts_from_the_light_lens(session, monkeypatch):
    """Mutation: stage 2 starts from the start lens."""
    log = _play(monkeypatch, _stage(_set(t6=BEST)), _stage())
    result = _run(session)
    assert log[1].gaps[5] == pytest.approx(BEST)
    assert result["verdict"] == "pass"


@pytest.mark.parametrize(
    "raised",
    ["build", "check"],
)
def test_a_firm_stage_that_cannot_start(session, monkeypatch, raised):
    """Mutation: the refusal of stage 2 leaves the call, losing stage 1."""
    real_check = ses._check_start
    real_build = DesignSession._build_optimize
    calls = {"check": 0, "build": 0}

    def check(problem):
        calls["check"] += 1
        if raised == "check" and calls["check"] == 2:
            raise ValueError("[optic_refused] the edge raises")
        real_check(problem)

    def build(self, *args, **kwargs):
        calls["build"] += 1
        if raised == "build" and calls["build"] == 2:
            raise ValueError("[optic_refused] the edge raises")
        return real_build(self, *args, **kwargs)

    monkeypatch.setattr(ses, "_check_start", check)
    monkeypatch.setattr(DesignSession, "_build_optimize", build)
    handle = _start(session)
    _play(monkeypatch, _stage(_set(t6=BEST)))
    result = _run(session, handle)
    assert result["verdict"] == "pass"
    assert _gap(session._get(handle), 6) == pytest.approx(BEST)
    assert _light(result) == [
        _tail("was left out: it cannot start: [optic_refused] the edge raises")
    ]
    assert len(result["stages"]) == 1


def test_a_firm_stage_whose_run_raises(session, monkeypatch):
    """Mutation: an exception of stage 2 loses the lens of stage 1."""
    handle = _start(session)
    log = _play(monkeypatch, _stage(_set(t6=BEST)))
    fake = ses.optimize_and_verify

    def run(*args, **kwargs):
        if log:
            raise RuntimeError("boom")
        return fake(*args, **kwargs)

    monkeypatch.setattr(ses, "optimize_and_verify", run)
    result = _run(session, handle)
    assert result["verdict"] == "pass"
    assert _light(result) == [
        _tail("was left out: it cannot start: RuntimeError: boom")
    ]


def test_a_reading_that_raises_between_the_stages_loses_nothing(
    session, monkeypatch
):
    """Mutation: the judgement of a lens is not guarded."""
    handle = _start(session)
    _play(monkeypatch, _stage(_set(t6=BEST)), _stage(_set(t6=BEST)))
    real = ses._floor_result_warnings
    calls = []

    def judge(groups, *args):
        calls.append(1)
        if len(calls) > 1:  # the first is the start's, before the run
            raise RuntimeError("boom")
        return real(groups, *args)

    monkeypatch.setattr(ses, "_floor_result_warnings", judge)
    result = _run(session, handle)
    assert result["verdict"] == "pass"
    assert _gap(session._get(handle), 6) == pytest.approx(BEST)
    assert _said(result, "floor_check_failed:")


def test_both_stages_fail_and_no_run_time(session, monkeypatch):
    """Mutations: a failed lens stored; a sum of no run times is 0."""
    handle = _start(session)
    held = session._get(handle)
    spec = _stage(_set(t6=BEST), kept=False, seconds=None)
    _play(monkeypatch, spec, spec)
    result = _run(session, handle)
    assert session._get(handle) is held
    assert result["verdict"] == "fail" and result["run_time_s"] is None
    assert [s["kept"] for s in result["stages"]] == [False, False]
    assert result["why"] == spec.why
    assert _light(result) == []


# --- the budget ---------------------------------------------------------------


def test_the_shares_of_the_budget(session, monkeypatch):
    """Mutations: stage 2 gets the whole budget, or the fixed 30 %."""
    log = _play(monkeypatch, _stage(evals=40, seconds=2.0), _stage())
    _run(session, maxiter=1000, max_seconds=100)
    assert (log[0].maxiter, log[0].max_seconds) == (700, pytest.approx(70.0))
    assert (log[1].maxiter, log[1].max_seconds) == (960, pytest.approx(98.0))


@pytest.mark.parametrize("stop", [False, True], ids=["run", "stopped"])
@pytest.mark.usefixtures("first_pass_alone")
def test_the_outcome_counts_the_optimizers_evaluations(
    session, monkeypatch, token, stop
):
    """Mutations: the count of a run, or of a stopped one, not reported."""
    counts, given, outcomes = [], [], []
    real_minimize, real_run = opt.minimize, ses.optimize_and_verify

    def minimize(problem, method, **kwargs):
        if stop:  # pressed at the first step: the run ends in the next
            kwargs["observers"] = [*(kwargs["observers"] or []), _Press(token)]
        result = real_minimize(problem, method, **kwargs)
        counts.append(result.n_evals)
        return result

    def run(problem, lens, optimizer, **kwargs):
        given.append(kwargs["maxiter"])
        outcomes.append(real_run(problem, lens, optimizer, **kwargs))
        return outcomes[-1]

    monkeypatch.setattr(opt, "minimize", minimize)
    monkeypatch.setattr(ses, "optimize_and_verify", run)
    _run(session, maxiter=200)
    assert outcomes[0].evaluations > 0
    if stop:
        assert outcomes[0].stop_reason == "cancelled" and len(outcomes) == 1
        assert outcomes[0].iterations == 1
    else:
        assert outcomes[0].evaluations == counts[0]
        assert given == [140, 200 - counts[0]]


@pytest.mark.parametrize("count", [True, np.bool_(True), 1.5, None])
def test_a_count_of_the_optimizer_that_is_no_int_is_none(
    session, monkeypatch, count
):
    """Mutation: a bool passes as an evaluation count."""
    outcomes = []
    real = ses.optimize_and_verify

    def run(*args, **kwargs):
        outcomes.append(real(*args, **kwargs))
        return outcomes[-1]

    result = SimpleNamespace(
        status=1, nit=0, message="stub", success=True, n_evals=count
    )
    monkeypatch.setattr(opt, "minimize", lambda *args, **kwargs: result)
    monkeypatch.setattr(ses, "optimize_and_verify", run)
    _run(session)
    assert [outcome.evaluations for outcome in outcomes] == [None, None]


class _Press:
    """Press STOP at the first accepted step."""

    def __init__(self, token):
        self.token = token

    def on_start(self, state):
        pass

    def on_step(self, state):
        self.token.cancel()

    def on_end(self, state, result):
        pass


def test_an_unknown_use_counts_as_the_whole_share(session, monkeypatch):
    """Mutation: None counts as nothing used."""
    log = _play(monkeypatch, _stage(evals=None, seconds=None, ends=False), _stage())
    result = _run(session, maxiter=1000, max_seconds=100)
    assert (log[1].maxiter, log[1].max_seconds) == (300, pytest.approx(30.0))
    assert result["run_time_s"] == 1.0


@pytest.mark.parametrize(
    ("maxiter", "max_seconds", "used", "runs"),
    [
        (1, 100, 1, 1),
        (1000, 1, 1, 1),
        (100 + len(VARS) + 1, 100, 100, 1),
        (100 + len(VARS) + 2, 100, 100, 2),
    ],
    ids=["maxiter_1", "max_seconds_1", "vars_plus_1", "vars_plus_2"],
)
def test_the_firm_stage_needs_a_budget(
    session, monkeypatch, maxiter, max_seconds, used, runs
):
    """Mutations: the bound is variables + 1; the second left in without time."""
    log = _play(monkeypatch, _stage(evals=used, seconds=0.5), _stage())
    result = _run(session, maxiter=maxiter, max_seconds=max_seconds)
    assert len(log) == runs
    assert log[0].maxiter >= 1
    assert len(result["stages"]) == runs
    if runs == 1:
        assert _light(result) == [_tail("was left out: no budget left")]


def test_a_light_stage_without_a_step_and_no_budget(session, monkeypatch):
    """Mutation: floors_light on a lens that is not the light stage's."""
    handle = _start(session)
    held = session._get(handle)
    _play(monkeypatch, _stage(steps=0, reason="max_iter"))
    result = _run(session, handle, maxiter=1)
    assert session._get(handle) is held
    assert result["verdict"] == "pass" and result["stop_reason"] == "max_iter"
    assert _light(result) == []


@pytest.mark.parametrize(
    ("first", "runs"),
    [
        # a slow reading before the optimizer is none of its time
        (_stage(slow=99.5), 2),
        # the end of the light stage decides, whatever its own count says later
        (_stage(seconds=99.5, took=1.0), 2),
        (_stage(seconds=1.0, took=99.5), 1),
    ],
    ids=["slow_before", "count_says_no", "end_says_no"],
)
def test_the_budget_of_the_firm_stage_is_decided_once(
    linked, monkeypatch, first, runs
):
    """Mutations: "check" and the firm stage decided apart; the time counted
    from before the optimizer's start."""
    session, _viewer, sent = linked
    handle = _start(session)
    sent.clear()
    log = _play(monkeypatch, first, _stage())
    _run(session, handle, max_seconds=100)
    assert len(log) == runs
    assert [e["state"] for e in _events(sent, "run")] == ["start", "check", "end"]


@pytest.mark.parametrize("told", [True, 1.5, "40", None])
def test_a_count_the_observer_cannot_use_is_unknown(session, monkeypatch, told):
    """Mutation: a bool or a fraction subtracted as a count."""
    log = _play(monkeypatch, _stage(told=told), _stage())
    _run(session, maxiter=1000)
    assert log[1].maxiter == 300


# --- STOP ---------------------------------------------------------------------


def _ends(session, monkeypatch):
    ended = []
    real = session._watch_run

    def run(tool, state, reason, merit=None, kept=None):
        ended.append((state, reason, merit, kept))
        real(tool, state, reason, merit, kept)

    monkeypatch.setattr(session, "_watch_run", run)
    return ended


def _stopped(result):
    return _said(result, "run_stopped:")


@pytest.mark.parametrize(
    ("first", "stops", "stored"),
    [
        (_stage(press="run", steps=0), "no step accepted", False),
        (_stage(_set(t6=BEST), press="run", steps=2), "is step 2", True),
        (_stage(_set(t6=BEST), press="check", steps=2), "is step 2", True),
        (_stage(_set(t6=WORSE), kept=False, press="check"), "is step 1", False),
    ],
    ids=["before_a_step", "after_a_step", "check_kept", "check_not_kept"],
)
def test_stop_in_the_light_stage(session, monkeypatch, token, first, stops, stored):
    """Mutations: the firm stage runs after a STOP; the stop not said."""
    ended = _ends(session, monkeypatch)
    handle = _start(session)
    held = session._get(handle)
    log = _play(monkeypatch, first, _stage())
    result = _run(session, handle)
    assert len(log) == 1 and len(result["stages"]) == 1
    assert result["stop_reason"] == "cancelled"
    assert result["iterations"] == first.steps
    own_reason = "cancelled" if first.press == "run" else "converged"
    assert result["stages"][0]["stop_reason"] == own_reason
    (note,) = _stopped(result)
    assert stops in note
    assert (session._get(handle) is not held) is stored
    assert _light(result) == (
        [_tail("was left out: stopped", stopped=True)] if stored else []
    )
    assert (_trail(session) is not None) is stored
    assert [row[0] for row in ended] == ["start", "end"]
    assert ended[1][1] == "cancelled"
    if stored:
        assert ended[1][2:] == (result["merit_after"], True)
    else:
        assert ended[1][3] is (result["verdict"] == "pass")


def test_a_stop_is_the_reason_before_the_budget(session, monkeypatch, token):
    """Mutation: a stopped call says it had no budget left."""
    _play(monkeypatch, _stage(_set(t6=BEST), press="check", evals=1000))
    result = _run(session, maxiter=1000)
    assert result["stop_reason"] == "cancelled"
    assert _light(result) == [_tail("was left out: stopped", stopped=True)]


@pytest.mark.parametrize("raises", [False, True], ids=["builds", "raises"])
def test_stop_in_the_build_of_the_firm_stage(
    session, monkeypatch, token, raises
):
    """Mutations: the token not asked after the build; "cannot start" on a STOP."""
    real = DesignSession._build_optimize
    calls = []

    def build(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            token.cancel()
            if raises:
                raise ValueError("[optic_refused] boom")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(DesignSession, "_build_optimize", build)
    log = _play(monkeypatch, _stage(_set(t6=BEST)), _stage())
    result = _run(session)
    assert len(log) == 1
    assert result["stop_reason"] == "cancelled"
    assert _light(result) == [_tail("was left out: stopped", stopped=True)]


@pytest.mark.parametrize(
    ("second", "gap", "iterations", "light"),
    [
        (
            _stage(press="run", steps=0),
            BEST,
            1,
            "made no step (cancelled)",
        ),
        (_stage(_set(t6=43.0), press="run", steps=2), 43.0, 3, None),
        (
            _stage(_set(t6=WORSE), press="run", steps=2, kept=False),
            BEST,
            1,
            "was not kept: the stand-in says no; restored",
        ),
    ],
    ids=["before_a_step", "after_kept", "after_not_kept"],
)
def test_stop_in_the_firm_stage(
    session, monkeypatch, token, second, gap, iterations, light
):
    """Mutations: a stopped firm stage without a step is stored; wrong counts."""
    ended = _ends(session, monkeypatch)
    handle = _start(session)
    _play(monkeypatch, _stage(_set(t6=BEST)), second)
    result = _run(session, handle)
    assert _gap(session._get(handle), 6) == pytest.approx(gap)
    assert result["stop_reason"] == "cancelled"
    assert result["iterations"] == iterations
    assert len(result["stages"]) == 2
    (note,) = _stopped(result)
    assert f"is step {iterations}" in note
    assert _light(result) == ([] if light is None else [_tail(light, stopped=True)])
    assert _trail(session) is not None
    assert [row[0] for row in ended] == ["start", "end"]


def test_stop_while_the_firm_stage_is_checked(session, monkeypatch, token):
    """Mutation: only a "cancelled" run ends the text for a STOP."""
    _play(
        monkeypatch,
        _stage(_set(t6=BEST)),
        _stage(_set(t6=WORSE), kept=False, press="check"),
    )
    result = _run(session)
    assert result["stop_reason"] == "converged"
    assert _light(result) == [
        _tail("was not kept: the stand-in says no; restored", stopped=True)
    ]


def test_stop_before_a_step_with_nothing_of_the_light_stage(
    session, monkeypatch, token
):
    """Mutation: a trail, or "as it was" not said, when the start stands."""
    handle = _start(session)
    held = session._get(handle)
    _play(
        monkeypatch,
        _stage(kept=False, steps=0),
        _stage(press="run", steps=0),
    )
    result = _run(session, handle)
    assert session._get(handle) is held
    (note,) = _stopped(result)
    assert note.endswith("The lens is as it was.")
    assert _trail(session) is None


# --- a start outside its bounds ------------------------------------------------


OUTSIDE = [{**VARS[0], "min": 22.1}, *VARS[1:]]


def test_a_start_outside_its_bounds_that_no_stage_stepped(session, monkeypatch):
    """Mutation: the move of stage 1 lost, so no trail and "unchanged"."""
    handle = _start(session)
    radius = 22.1

    def clip(lens):
        lens.updater.set_radius(radius, 1)
        lens.updater.set_thickness(BEST, 6)  # so that the move stands

    _play(
        monkeypatch,
        _stage(clip, steps=0),
        _stage(steps=0),
    )
    result = _run(session, handle, variables=OUTSIDE)
    assert _num(session._get(handle).surfaces[1].geometry.radius) == pytest.approx(
        radius
    )
    assert _trail(session) is not None
    (note,) = _said(result, "no_step:")
    assert "moved to the bound" in note and "unchanged" not in note


def test_a_start_outside_its_bounds_not_kept_and_stopped(
    session, monkeypatch, token
):
    """Mutation: the moved variable of a stage not kept counts for the start."""
    handle = _start(session)
    held = session._get(handle)
    _play(
        monkeypatch,
        _stage(kept=False, steps=0),
        _stage(press="run", steps=0),
    )
    _run(session, handle, variables=OUTSIDE)
    assert session._get(handle) is held
    assert _trail(session) is None


# --- the warnings of the firm stage --------------------------------------------


def _say_of_the_second_build(monkeypatch, stale="floor_heights_stale: stage 2"):
    real = DesignSession._build_optimize
    calls = []

    def build(self, *args, **kwargs):
        built = real(self, *args, **kwargs)
        calls.append(1)
        if len(calls) == 2:
            object.__setattr__(built, "stale", [stale])
            object.__setattr__(built, "left_out", "floor_left_out: stage 2")
        return built

    monkeypatch.setattr(DesignSession, "_build_optimize", build)


@pytest.mark.parametrize(
    ("first", "second", "said"),
    [
        (_stage(_set(t6=BEST)), _stage(_set(t6=43.0)), True),
        (_stage(_set(t6=BEST)), _stage(steps=0), True),
        (_stage(_set(t6=BEST)), _stage(steps=0, reason="max_iter"), False),
        (_stage(_set(t6=BEST)), _stage(kept=False), False),
        # S stays: nothing of the lens that was not taken
        (_stage(_set(t6=45.0)), _stage(steps=0), False),
    ],
    ids=["firm_stands", "converged", "max_iter", "not_kept", "start_stays"],
)
def test_the_warnings_of_the_firm_stage(
    session, monkeypatch, first, second, said
):
    """Mutations: stage 2's stale and left out never said, or always."""
    _say_of_the_second_build(monkeypatch)
    _play(monkeypatch, first, second)
    result = _run(session, floors={"min_center_glass": 0.5})
    expected = ["floor_heights_stale: stage 2", "floor_left_out: stage 2"]
    found = [w for w in result["warnings"] if w in expected]
    assert found == (expected if said else [])


def test_a_converged_firm_stage_that_left_a_floor_out_says_light(
    session, monkeypatch
):
    """Mutation: a converged firm stage is silent whatever its build left out."""
    _say_of_the_second_build(monkeypatch)
    _play(monkeypatch, _stage(_set(t6=BEST)), _stage(steps=0))
    result = _run(session)
    assert _light(result) == [_tail("made no step (converged)")]


def test_heights_of_the_firm_stage_are_those_of_the_light_lens(
    session, monkeypatch
):
    """Mutation: stage 2 takes the heights of the start (L4)."""
    handle = _start(session)
    log = _play(monkeypatch, _stage(_set(t1=8.0, t6=BEST)), _stage())
    _run(session, handle, floors={"min_edge_glass": 0.5})
    expected = design_verify.trace_beams(log[0].lens).radii
    got = {k: log[1].heights[k] for k in range(1, 7)}
    assert got == pytest.approx({k: expected[k] for k in range(1, 7)}, rel=1e-9)
    assert got[1] != pytest.approx(log[0].heights[1], rel=1e-6)


def test_center_floors_leave_explicit_heights_alone(session, monkeypatch):
    """Mutation: _store_heights without edge floors."""
    handle = _start(session)
    session._get(handle).surfaces[1].set_semi_aperture(9.5)
    _play(monkeypatch, _stage(_set(t6=BEST)), _stage(_set(t6=BEST)))
    result = _run(session, handle)
    assert result["verdict"] == "pass"
    assert session._get(handle).surfaces[1].semi_aperture == 9.5


# --- color rows ---------------------------------------------------------------


def _epd(session):
    handle = _start(session)
    lens = session._get(handle)
    assert lens.aperture.__class__.__name__ == "EPDAperture"
    return handle


def test_the_firm_stage_takes_the_color_rows_of_the_light_one(session, monkeypatch):
    """Mutation: stage 2 makes its color rows with its own F-number."""
    handle = _epd(session)
    log = _play(
        monkeypatch,
        _stage(lambda lens: lens.updater.set_radius(20.0, 1)),
        _stage(),
    )
    _run(session, handle, merit=WAVE)
    fnos = [seen.fno for seen in log]
    assert fnos[0] != pytest.approx(fnos[1], rel=1e-3)
    assert log[0].blocks and log[1].blocks == log[0].blocks


def test_no_color_row_stays_no_color_row(session, monkeypatch):
    """Mutation: an empty list of rows read as none given."""
    real = ses.operand_registry
    handle = _epd(session)

    def get(name):
        operand = real.get(name)

        def value(optic, **inputs):
            if _gap(optic, 6) == pytest.approx(START):
                return float("nan")
            return operand(optic=optic, **inputs)

        return value

    monkeypatch.setattr(ses, "operand_registry", SimpleNamespace(get=get))
    log = _play(monkeypatch, _stage(_set(t6=BEST)), _stage())
    _run(session, handle, merit=WAVE)
    assert log[0].blocks == [] and log[1].blocks == []


# --- the window ----------------------------------------------------------------


def _recording(session, monkeypatch):
    sent = []
    real = session._watch.publish

    def publish(event, *args, **kwargs):
        sent.append(json.loads(json.dumps(event)))
        return real(event, *args, **kwargs)

    monkeypatch.setattr(session._watch, "publish", publish)
    monkeypatch.setattr(watch, "STEP_INTERVAL", 0.0)
    return sent


@pytest.fixture
def linked(tmp_path, monkeypatch, token):
    session, viewer = _linked(tmp_path)
    sent = _recording(session, monkeypatch)
    yield session, viewer, sent
    session.close()
    viewer.close()


def _events(sent, name):
    return [e for e in sent if e["event"] == name]


TRIPLET = {
    "variables": [
        {"type": kind, "surface": k}
        for kind in ("radius", "thickness")
        for k in range(1, 7)
    ],
    "operands": [{"name": "f2", "target": 50.0, "weight": 1.0}],
    "floors": {"min_center_glass": 3.0, "min_center_air": 2.0, "min_edge_glass": 2.0},
    "default_merit": SPOT,
    "maxiter": 150,
}


@pytest.mark.parametrize(
    ("place", "at", "stages"),
    [("run", (1, 40), 1), ("check", None, 1), ("build", None, 1), ("run", (2, 10), 2)],
    ids=["light_stage", "light_check", "firm_build", "firm_stage"],
)
def test_stop_of_the_real_optimizer(
    linked, token, monkeypatch, place, at, stages
):
    """Mutation: the firm stage is deaf to STOP."""
    session, _viewer, sent = linked
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    before = str(session._get(handle).to_dict())
    monkeypatch.setattr(watch, "STEP_INTERVAL", 0.0)
    run, evals, builds = [0], [0], [0]

    def wrap(owner, name, first):
        real = getattr(owner, name)

        def wrapped(*args, **kwargs):
            first()
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, name, wrapped)

    def minimize():
        run[0], evals[0] = run[0] + 1, 0

    def evaluate():
        evals[0] += 1
        if place == "run" and (run[0], evals[0]) == at:
            token.cancel()

    def build():
        builds[0] += 1
        if place == "build" and builds[0] == 2:
            token.cancel()

    def check():
        if place == "check" and run[0] == 1:
            token.cancel()

    wrap(opt, "minimize", minimize)
    wrap(ses.OptimizationProblem, "update_optics", evaluate)
    wrap(ses.DesignSession, "_build_optimize", build)
    wrap(opt, "verify_system", check)
    result = session.optimize(handle, **TRIPLET)
    assert token.cancelled and len(result["stages"]) == stages
    assert result["stop_reason"] == "cancelled"
    states = [e["state"] for e in _events(sent, "run")]
    assert (states.count("start"), states.count("end"), states[-1]) == (1, 1, "end")
    steps = [e["iter"] for e in _events(sent, "step")]
    assert steps and all(a < b for a, b in zip(steps, steps[1:], strict=False))
    if result["restored"]:
        assert str(session._get(handle).to_dict()) == before
    else:
        assert session.verify_lens(handle)["verdict"] == "pass"


@pytest.mark.parametrize("first_kept", [True, False])
def test_the_window_sees_one_run_with_the_image_as_merit(
    linked, monkeypatch, first_kept
):
    """Mutations: a run per stage; numbers restart; the merit holds the floors."""
    session, viewer, sent = linked
    handle = _start(session)
    q_start = _quality(session, session._get(handle), target=50.0, weight=3.0)
    sent.clear()
    _play(
        monkeypatch,
        _stage(_set(t6=43.0), kept=first_kept, steps=3),
        _stage(_set(t6=BEST), steps=2),
    )
    own = {"name": "f2", "target": 50.0, "weight": 3.0}
    result = _run(session, handle, operands=[own])
    _await(viewer, "optimize")
    runs = [e["state"] for e in _events(sent, "run")]
    assert runs == ["start", "check", "end"]
    # "check" comes after the last step of the firm stage
    order = [e.get("state", e["event"]) for e in sent]
    assert order.index("check") > max(
        i for i, name in enumerate(order) if name == "step"
    )
    (setup,) = _events(sent, "setup")
    assert [(row["type"], row["weight"]) for row in setup["operands"][:1]] == [
        ("f2", 3.0)
    ]
    assert {row["weight"] for row in setup["operands"][1:]} == {100.0}
    assert setup["merit"] == pytest.approx(q_start, rel=1e-9)
    steps = _events(sent, "step")
    assert [e["iter"] for e in steps] == [1, 2, 3, 4, 5]
    assert steps[-1]["merit"] == pytest.approx(result["merit_after"], rel=1e-9)
    end = _events(sent, "run")[-1]
    assert (end["merit"], end["kept"]) == (result["merit_after"], True)


def test_the_numbers_rise_past_throttled_steps(linked, monkeypatch):
    """Mutation: the offset is the count of events sent."""
    session, viewer, sent = linked
    handle = _start(session)
    sent.clear()
    monkeypatch.setattr(watch, "STEP_INTERVAL", 3600.0)
    session._watch._last_step = None
    _play(
        monkeypatch,
        _stage(steps=10),
        _stage(steps=1),
    )
    real = ses._StepObserver.on_step
    seen = []

    def on_step(self, state):
        real(self, state)
        seen.append(self.iterations + self._offset)

    monkeypatch.setattr(ses._StepObserver, "on_step", on_step)
    _run(session, handle)
    assert seen[-1] == 11


@pytest.mark.parametrize(
    ("first", "maxiter", "checks"),
    [
        (_stage(), 1000, 1),
        (_stage(press="run", steps=0), 1000, 1),
        (_stage(evals=1000), 1000, 1),
    ],
    ids=["both", "stopped", "no_budget"],
)
def test_check_is_told_once(linked, monkeypatch, first, maxiter, checks):
    """Mutations: check after each stage; none when stage 2 is left out."""
    session, _viewer, sent = linked
    handle = _start(session)
    sent.clear()
    _play(monkeypatch, first, _stage())
    _run(session, handle, maxiter=maxiter)
    states = [e["state"] for e in _events(sent, "run")]
    assert states == ["start", *["check"] * checks, "end"]


@pytest.mark.parametrize(
    "specs",
    [
        (_stage(_set(t6=45.0)), _stage(_set(t6=WORSE))),
        (_stage(steps=0), _stage(steps=0)),
    ],
    ids=["outcome_2", "outcome_3"],
)
def test_the_end_says_whether_the_lens_stands(linked, monkeypatch, specs):
    """Mutation: kept taken from the last stage."""
    session, _viewer, sent = linked
    handle = _start(session)
    sent.clear()
    _play(monkeypatch, *specs)
    result = _run(session, handle, floors={"min_center_glass": 0.5})
    end = _events(sent, "run")[-1]
    assert end["kept"] is (result["verdict"] == "pass")
    assert end["merit"] == result["merit_after"]


_REFUSED = "outside the supported scope (a stand-in); restored"


@pytest.mark.parametrize("maxiter", [1000, 1], ids=["budget", "no_budget"])
def test_a_refused_light_stage_is_the_answer(linked, monkeypatch, maxiter):
    """Mutations: the firm stage run; no check, or two."""
    session, _viewer, sent = linked
    handle = _start(session)
    before = session._get(handle)
    sent.clear()
    light = _stage(kept=False, verdict="refused", why=_REFUSED)
    log = _play(monkeypatch, light, _stage(kept=False))
    result = _run(session, handle, maxiter=maxiter)
    assert len(log) == 1
    assert (result["verdict"], result["why"]) == ("refused", _REFUSED)
    assert [stage["floors"] for stage in result["stages"]] == ["light"]
    assert _light(result) == []
    assert session._get(handle) is before
    states = [e["state"] for e in _events(sent, "run")]
    assert states == ["start", "check", "end"]


def test_a_stop_goes_before_a_refused_light_stage(session, monkeypatch, token):
    """Mutation: the refusal asked before the STOP."""
    light = _stage(kept=False, verdict="refused", why=_REFUSED, press="check")
    _play(monkeypatch, light, _stage())
    result = _run(session)
    assert result["verdict"] == "refused"
    assert result["stop_reason"] == "cancelled"


def test_a_refusal_sends_no_run(linked, monkeypatch):
    """Mutation: the run opens before the start of stage 1 is checked."""
    session, _viewer, sent = linked
    handle = _start(session)
    sent.clear()

    def refuse(problem):
        raise ValueError("[optic_refused] no start")

    monkeypatch.setattr(ses, "_check_start", refuse)
    with pytest.raises(ValueError, match="no start"):
        _run(session, handle)
    assert _events(sent, "run") == []


# --- unchanged calls -----------------------------------------------------------


@pytest.mark.parametrize(
    ("floors", "merit"),
    [
        ("default", SPOT),
        (None, SPOT),
        (FLOOR, None),
    ],
    ids=["default", "none", "no_merit"],
)
@pytest.mark.usefixtures("first_pass_alone")
def test_other_calls_make_one_run_of_the_whole_budget(
    session, monkeypatch, floors, merit
):
    """Mutation: a call outside the case runs in stages."""
    log = []

    def run(problem, lens, optimizer, **kwargs):
        log.append((kwargs["maxiter"], kwargs["max_seconds"]))
        return optimize_and_verify(problem, lens, optimizer, **kwargs)

    monkeypatch.setattr(ses, "optimize_and_verify", run)
    operands = None if merit else [{"name": "f2", "target": 50.0}]
    result = _run(
        session,
        floors=floors,
        merit=merit,
        operands=operands,
        maxiter=30,
        max_seconds=50,
    )
    assert log == [(30, 50.0)]
    assert "stages" not in result
    assert "stages" not in (_trail(session) or {})


# --- a real run ----------------------------------------------------------------


def test_a_real_run_on_a_tessar_mends_floors_and_image(session, tmp_path):
    """The whole rule on the real optimizer; the trail's arguments run again."""
    handle = session.load_lens(sample="TessarLens")["handle"]
    lens = session._get(handle)
    f2 = _num(lens.paraxial.f2())
    floors = ses._default_floors(f2)  # shares of the EFL, as the caller's own
    stop = lens.surfaces.stop_index
    last = len(lens.surfaces) - 2
    variables = [
        {"type": "reciprocal_radius", "surface": k}
        for k in range(1, last + 1)
        if k != stop or math.isfinite(_num(lens.surfaces[k].geometry.radius))
    ]
    variables += [
        {
            "type": "thickness",
            "surface": k,
            "min": 0.001 * abs(f2),
            "max": 0.6 * abs(f2),
        }
        for k in range(1, last)
        if _gap(lens, k) > 0
    ]
    result = session.optimize(
        handle,
        variables,
        [{"name": "f2", "target": f2, "weight": 3.0}],
        floors=floors,
        default_merit={"kind": "spot", "weight": 0.3},
        maxiter=800,  # the evaluations end the run, so it repeats exactly
        max_seconds=300,
    )
    assert not result["budget_reached"]
    json.dumps(result, allow_nan=False)
    assert result["verdict"] == "pass", result["why"]
    assert _said(result, "floor_start:")
    assert result["quality_after"] < result["quality_before"]
    kept = session._get(handle)
    for surface in range(1, last + 1):
        air = kept.surfaces[surface].material_post.n(0.55) < 1.01
        floor = floors["min_center_air" if air else "min_center_glass"]
        assert _gap(kept, surface) >= 0.94 * floor, surface
    for text in _said(result, "floor_violation:"):  # the edge floors too
        value, floor = re.findall(r"(-?[\d.]+) mm", text)[:2]
        assert float(value) >= 0.94 * float(floor), text
    record = _trail(session)
    assert record["stages"] == result["stages"]
    again = session.load_lens(sample="TessarLens")["handle"]
    second = session.optimize(again, **record["arguments"])
    json.dumps(second, allow_nan=False)
    assert second["quality_after"] == pytest.approx(result["quality_after"], rel=1e-6)
