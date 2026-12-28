"""optimize says which floors the start breaks, and when the rest got worse.

``floor_start`` is judged on the lens a run begins with, over the floor rows that
stayed in the merit and that a variable can move. ``quality_worse`` compares the
merit without the floor rows before and after a kept run. Both only report.
"""

from __future__ import annotations

import dataclasses
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

import optiland.backend as be
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem
from optiland.optimization.operand.operand import Operand
from optiland.samples.objectives import CookeTriplet

pytest.importorskip("mcp")

import optivibe_optiland.design.optimize as opt  # noqa: E402
import optivibe_optiland.session as ses  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

COOKE_VARS = [{"type": "radius", "surface": s} for s in range(1, 7)] + [
    {"type": "thickness", "surface": s} for s in range(1, 7)
]
SPOT = {"kind": "spot", "rings": 2}
# a curvature, and the gap of the CookeTriplet that starts under its full default
# floor
CHEAP_VARS = [{"type": "radius", "surface": 1}, {"type": "thickness", "surface": 3}]
F2 = [{"name": "f2", "target": 100.0}]
CENTRE = {"min_center_glass": 3.0, "min_center_air": 1.0}
THREE_GAPS = [{"type": "thickness", "surface": s} for s in (1, 2, 3)]
TAIL = " The optimizer may give up image quality for them. "
GIVEN = "They are the floors you gave."
DEFAULT = (
    "They come from the focal length, not from you: give your own floors, or null."
)
STALE = "floor_heights_stale: boom; edge floors may use old beam heights"


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def full_floors(session, monkeypatch):
    """The "default" floors as a ramp takes them: the full shares, not lowered."""
    monkeypatch.setattr(session, "_full_floors", True)


def _num(value):
    return float(np.ravel(be.to_numpy(value))[0])


def _shape(lens):
    return json.dumps(lens.to_dict(), sort_keys=True, default=str)


def _text(k, m, gap, value, floor, hint=GIVEN, kind="centre"):
    return (
        f"floor_start: {k} of {m} floors were broken at the start, worst the gap "
        f"after surface {gap}: {value} mm against its {kind} floor of {floor} mm."
        f"{TAIL}{hint}"
    )


def _starts(result):
    json.dumps(result, allow_nan=False)
    return [w for w in result["warnings"] if w.startswith("floor_start:")]


def _worse(result):
    json.dumps(result, allow_nan=False)
    return [w for w in result["warnings"] if w.startswith("quality_worse:")]


def _lens(*rows):
    """An on-axis lens of ``rows`` (``surfaces.add`` keywords), stop on the first."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    for index, row in enumerate(rows, 1):
        lens.surfaces.add(index=index, is_stop=index == 1, **row)
    lens.surfaces.add(index=len(rows) + 1)
    lens.set_aperture("EPD", 10.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _doublet(first=2.0, air=0.4, third=5.0):
    """Two glass gaps (1, 3) and two air gaps (2, 4); gap 4 is 0.5 mm."""
    return _lens(
        {"radius": 60.0, "thickness": first, "material": "N-BK7"},
        {"radius": -300.0, "thickness": air},
        {"radius": 80.0, "thickness": third, "material": "N-BK7"},
        {"radius": -80.0, "thickness": 0.5},
        {"thickness": 90.0},
    )


def _dry(session, lens, variables=None, floors=CENTRE, operands=F2):
    handle = session._store(lens)["handle"]
    before = _shape(lens)
    result = session.optimize(
        handle,
        THREE_GAPS if variables is None else variables,
        operands,
        floors=floors,
        dry_run=True,
    )
    assert _shape(session._get(handle)) == before
    return result


def _fake_outcome(monkeypatch, **changes):
    """Run the real optimizer, then overwrite fields of what it reports."""
    real = ses.optimize_and_verify

    def run(*args, **kwargs):
        return dataclasses.replace(real(*args, **kwargs), **changes)

    monkeypatch.setattr(ses, "optimize_and_verify", run)


def _cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


def _cheap(session, handle, **extra):
    result = session.optimize(
        handle, CHEAP_VARS, default_merit=SPOT, maxiter=5, **extra
    )
    json.dumps(result, allow_nan=False)
    return result


# --- the text, the counts and the worst floor ---------------------------------


def test_the_start_names_the_worst_broken_floor_by_share(
    session, full_floors, monkeypatch, set_test_backend
):
    if be.get_backend() == "torch":
        # a hand-built lens in grad mode cannot take a thickness variable at all
        be.grad_mode.disable()
    monkeypatch.setattr(ses, "_default_floors", lambda efl: dict(CENTRE))
    result = _dry(session, _doublet(), floors="default")
    # gap 1 misses by 1 mm, a third of its floor; gap 2 by 0.6 mm, 60 % of its
    # floor; gap 3 holds; gap 4 is broken but no variable can move it
    assert _starts(result) == [_text(2, 3, 2, "0.4", "1", DEFAULT)]
    # ahead of the floor_violation of the dropped row
    assert result["warnings"][0].startswith("floor_start:")
    assert result["warnings"][1].startswith(
        "floor_violation: the gap after surface 4"
    )


def test_given_floors_are_said_to_be_given(session):
    assert _starts(_dry(session, _doublet())) == [_text(2, 3, 2, "0.4", "1")]


def test_a_zero_glass_gap_no_variable_moves_is_not_looked_at(session, monkeypatch):
    real = ses._drop_dummy_floor_rows
    stayed = []

    def drop(problem, group):
        notes = real(problem, group)
        stayed.extend(
            row.input_data.get("surface_number")
            for row in problem.operands.operands
            if row.operand_type == "center_thickness"
        )
        return notes

    monkeypatch.setattr(ses, "_drop_dummy_floor_rows", drop)
    variables = [{"type": "thickness", "surface": s} for s in (1, 2)]
    result = _dry(session, _doublet(third=0.0), variables)
    # its row stays in the merit
    assert stayed == [1, 2, 3]
    assert _starts(result) == [_text(2, 2, 2, "0.4", "1")]


def test_a_dropped_dummy_gap_is_not_looked_at(session):
    variables = [
        {"type": "thickness", "surface": 1},
        {"type": "radius", "surface": 2},
    ]
    floors = {"min_center_glass": 3.0, "min_edge_air": 1.0}
    result = _dry(session, _doublet(air=0.0), variables, floors)
    # a curvature could move the edge of gap 2, but its row was dropped
    assert _starts(result) == [_text(1, 1, 1, "2", "3")]


# --- ties, the tolerance, silence ---------------------------------------------


def test_the_first_row_wins_a_tie(session):
    result = _dry(session, _doublet(first=1.5, air=0.5))
    assert _starts(result) == [_text(2, 3, 1, "1.5", "3")]


@pytest.mark.parametrize(("share", "warned"), [(0.985, True), (0.995, False)])
def test_a_floor_is_broken_more_than_1_percent_under(session, share, warned):
    result = _dry(session, _doublet(first=4.0, air=share))
    assert bool(_starts(result)) is warned


def test_a_start_that_holds_every_floor_says_nothing(session):
    assert _starts(_dry(session, _doublet(first=4.0, air=2.0))) == []


def test_floors_of_null_say_nothing(session):
    assert _starts(_dry(session, _doublet(), floors=None)) == []


# --- gaps behind a mirror -----------------------------------------------------


def test_mirrored_gaps_are_judged_by_depth_and_printed_signed(session):
    lens = _lens(
        {"radius": -200.0, "thickness": -0.95, "material": "mirror"},
        {"thickness": -0.05},
        {"thickness": -40.0},
    )
    variables = [{"type": "thickness", "surface": s} for s in (1, 2)]
    result = _dry(session, lens, variables, {"min_center_air": 1.0})
    assert _starts(result) == [_text(2, 2, 2, "-0.05", "1")]


def _row(value, floor=None, *, cap=None, gap=1):
    return SimpleNamespace(
        operand_type="center_thickness",
        input_data={"surface_number": gap},
        value=value,
        min_val=floor,
        max_val=cap,
    )


def _note(*rows):
    problem = SimpleNamespace(operands=SimpleNamespace(operands=list(rows)))
    group = ses._FloorRows(CookeTriplet(), list(rows), set(range(1, 7)), set())
    return ses._floor_start_warning(problem, [group], default=False)


@pytest.mark.parametrize("value", [1.0, 1.2])
def test_a_crossed_mirrored_gap_is_broken(value):
    # its size is at or over the floor, on the wrong side
    share_of_one = _row(-0.05, cap=-1.0, gap=2)
    assert _note(share_of_one, _row(value, cap=-1.0)) == _text(
        2, 2, 1, f"{value:.4g}", "1"
    )


def test_a_value_of_minus_0_prints_as_0():
    assert _note(_row(-0.0, cap=-1.0)) == _text(1, 1, 1, "0", "1")


@pytest.mark.parametrize("floor", [0.0, -1.0, math.inf, math.nan])
def test_a_floor_that_is_not_a_positive_number_is_not_looked_at(floor):
    assert _note(_row(-5.0, floor)) is None
    assert _note(_row(5.0, cap=-floor)) is None
    assert _note(_row(-5.0, floor), _row(0.5, 1.0, gap=2)) == _text(
        1, 1, 2, "0.5", "1"
    )


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_a_value_that_is_not_finite_is_not_looked_at(value):
    assert _note(_row(value, 1.0), _row(0.5, 1.0, gap=2)) == _text(
        1, 1, 2, "0.5", "1"
    )


# --- rows that cannot be read -------------------------------------------------


@pytest.mark.parametrize("broken", ["raises", "nan"])
def test_a_row_that_cannot_be_read_is_left_out(session, monkeypatch, broken):
    real = Operand.value

    def value(self):
        if self.input_data.get("surface_number") == 2:
            if broken == "raises":
                raise RuntimeError("no value")
            return math.nan
        return real.fget(self)

    monkeypatch.setattr(Operand, "value", property(value))
    result = _dry(session, _doublet())
    assert [g["gate"] for g in result["gates"]][0] == "merit_finite"
    assert _starts(result) == [_text(1, 2, 1, "2", "3")]


# surfaces 1 and 3 are the fronts of the two glass gaps, 2 and 4 their backs
@pytest.mark.parametrize("missing", [(1, 3), (2, 4)], ids=["front", "back"])
def test_an_edge_without_a_beam_height_is_not_read(session, monkeypatch, missing):
    real = ses._drop_dummy_floor_rows

    def drop(problem, group):
        notes = real(problem, group)
        for index in missing:
            group.lens.surfaces[index].semi_aperture = None
        return notes

    monkeypatch.setattr(ses, "_drop_dummy_floor_rows", drop)
    floors = {**CENTRE, "min_edge_glass": 50.0}
    result = _dry(session, _doublet(), floors=floors)
    assert _starts(result) == [_text(2, 3, 2, "0.4", "1")]


# --- the dry run, and a run that is not kept ----------------------------------


def test_a_dry_run_and_a_restored_run_say_it(
    session, full_floors, monkeypatch
):
    handle = _cooke(session)
    (dry,) = _starts(_cheap(session, handle, dry_run=True))
    assert dry.startswith("floor_start: 1 of ")
    assert dry.endswith(DEFAULT)
    real = OptimizationProblem.sum_squared
    worse = {"now": False}

    def sum_squared(self):
        return be.array(1e6) if worse["now"] else real(self)

    def worsen(problem, method, **kwargs):
        worse["now"] = True
        return SimpleNamespace(nit=1, message="stub", success=True)

    monkeypatch.setattr(OptimizationProblem, "sum_squared", sum_squared)
    monkeypatch.setattr(opt, "minimize", worsen)
    result = _cheap(session, handle)
    assert result["restored"] is True
    assert _starts(result) == [dry]


def test_an_incomplete_restore_still_says_it(
    session, full_floors, monkeypatch
):
    _fake_outcome(monkeypatch, verdict="fail", restore_incomplete=True)
    result = _cheap(session, _cooke(session))
    assert len(_starts(result)) == 1
    assert any(w.startswith("floor_check_failed:") for w in result["warnings"])


def test_the_start_is_judged_before_the_run_moves_the_lens(session):
    handle = session._store(_doublet())["handle"]
    result = session.optimize(handle, THREE_GAPS, F2, floors=CENTRE, maxiter=200)
    assert result["verdict"] == "pass", result["why"]
    assert _num(session._get(handle).surfaces[2].thickness) > 0.9
    assert _starts(result) == [_text(2, 3, 2, "0.4", "1")]
    assert result["warnings"][0] == _text(2, 3, 2, "0.4", "1")
    assert result["warnings"][1].startswith("floor_violation:")


# --- a real run that gives up the image for the floors ------------------------


def test_a_run_that_gave_up_the_image_for_the_floors_says_so(session):
    handle = session.load_lens(sample="CementedAchromat")["handle"]
    lens = session._get(handle)
    last = len(lens.surfaces) - 2
    variables = [
        {"type": "reciprocal_radius", "surface": k}
        for k in range(1, last + 1)
        if math.isfinite(_num(lens.surfaces[k].geometry.radius))
    ]
    variables.append({"type": "thickness", "surface": last})
    result = session.optimize(
        handle,
        variables,
        [{"name": "f2", "target": _num(lens.paraxial.f2()), "weight": 3.0}],
        default_merit={"kind": "wavefront", "weight": 0.03},
        # the full shares as given floors: heavy, and not lowered to fit the lens
        floors=ses._default_floors(_num(lens.paraxial.f2())),
        maxiter=200,
        max_seconds=300,
    )
    assert result["verdict"] == "pass", result["why"]
    before, after = result["quality_before"], result["quality_after"]
    assert after > 100 * before > 0
    assert result["warnings"][-1] == (
        "quality_worse: the part of the merit without the floors got worse, from "
        f"{before:.4g} to {after:.4g}, while the run worked on the floors. The "
        "handle now holds this lens: check it against a saved copy or your earlier "
        "numbers before you rely on it. Tell the user."
    )
    assert len(_worse(result)) == 1


# --- one guard each, on faked quality numbers ---------------------------------


@pytest.mark.parametrize(
    ("before", "after", "warned"),
    [
        (1.0, 1.49, False),
        (1.0, 1.51, True),
        (0.0, 1.0, True),
        (1e-14, 1e-13, False),
        (0.0, 1e-11, True),
        (-1.0, 1.0, False),
        (None, 100.0, False),
        (1.0, None, False),
        (math.nan, 100.0, False),
        (1.0, math.nan, False),
        (1.0, math.inf, False),
        (math.inf, math.inf, False),
    ],
)
def test_the_limits_of_quality_worse(session, monkeypatch, before, after, warned):
    _fake_outcome(monkeypatch, quality_before=before, quality_after=after)
    result = _cheap(session, _cooke(session))
    assert result["verdict"] == "pass", result["why"]
    assert bool(_worse(result)) is warned


@pytest.mark.parametrize(
    "changes",
    [{"floors": None}, {"verdict": "fail"}, {"verdict": "refused"}],
    ids=["null", "fail", "refused"],
)
def test_quality_worse_needs_floors_and_a_pass(session, monkeypatch, changes):
    verdict = changes.get("verdict", "pass")
    _fake_outcome(
        monkeypatch, verdict=verdict, quality_before=1.0, quality_after=100.0
    )
    floors = changes.get("floors", "default")
    result = _cheap(session, _cooke(session), floors=floors)
    assert result["verdict"] == verdict
    assert _worse(result) == []


@pytest.mark.parametrize(
    ("before", "after"), [(0.0, math.inf), (1.0, math.inf), (math.nan, 1.0)]
)
def test_quality_that_is_not_finite_is_not_reported(before, after):
    assert ses._quality_worse_warning(before, after) is None


# --- the order of the warnings ------------------------------------------------


def test_the_two_warnings_have_their_places(
    session, full_floors, monkeypatch
):
    monkeypatch.setattr(ses, "_set_edge_heights", lambda lens: STALE)
    readings = iter([0.0, 100.0])
    monkeypatch.setattr(ses, "chief_ray_color_spread", lambda lens: next(readings))
    _fake_outcome(monkeypatch, quality_before=1.0, quality_after=100.0)
    handle = _cooke(session)
    dry = _cheap(session, handle, dry_run=True)["warnings"]
    assert dry[0] == STALE
    assert dry[1].startswith("floor_start:")
    warns = _cheap(session, handle)["warnings"]
    assert warns[0] == STALE
    assert warns[1] == dry[1]
    assert warns[-2].startswith("lateral_color:")
    assert warns[-1].startswith("quality_worse:")


# --- a ramp -------------------------------------------------------------------


def _ramp(session, handle, target):
    result = session.ramp_aperture(
        handle,
        target,
        COOKE_VARS,
        default_merit=SPOT,
        step=0.5,
        maxiter=50,
        max_seconds=300,
    )
    json.dumps(result, allow_nan=False)
    return result


@pytest.mark.parametrize(("target", "accepted"), [(10.5, 1), (11.0, 2)])
def test_a_ramp_says_the_start_once_and_no_quality(
    session, monkeypatch, target, accepted
):
    handle = _cooke(session)
    # the steps' checks are calibrated at paraxial aiming
    session._get(handle).ray_tracer.set_aiming("paraxial")
    # the ramp's start is judged against the full shares
    with monkeypatch.context() as patch:
        patch.setattr(session, "_full_floors", True)
        (start,) = _starts(
            session.optimize(
                handle, COOKE_VARS, default_merit=SPOT, maxiter=50, dry_run=True
            )
        )
    _fake_outcome(
        monkeypatch,
        quality_before=1.0,
        quality_after=100.0,
        warnings=("from_a_step",),
    )
    result = _ramp(session, handle, target)
    assert [row["outcome"] for row in result["steps"]] == ["accepted"] * accepted
    # the first step repaired the floor the start broke
    assert _num(session._get(handle).surfaces[3].thickness) > 1.48
    assert result["warnings"][0] == start
    assert "from_a_step" in result["warnings"]
    assert _starts(result) == [start]
    assert _worse(result) == []


def test_a_ramp_with_no_accepted_step_still_says_the_start(session, monkeypatch):
    # the dry run has a second warning, which the ramp does not hand on
    monkeypatch.setattr(ses, "_set_edge_heights", lambda lens: STALE)
    _fake_outcome(monkeypatch, verdict="fail")
    handle = _cooke(session)
    result = _ramp(session, handle, 10.5)
    assert {row["outcome"] for row in result["steps"]} == {"rejected"}
    assert result["warnings"] == _starts(result)
    assert len(result["warnings"]) == 1


def test_after_a_ramp_a_call_of_its_own_says_both_again(session, monkeypatch):
    handle = _cooke(session)
    _ramp(session, handle, 10.5)
    handle = _cooke(session)
    _fake_outcome(monkeypatch, quality_before=1.0, quality_after=100.0)
    # a given floor the Cooke starts under: a single call's own are lowered
    result = _cheap(session, handle, floors={"min_center_glass": 1.5})
    assert len(_starts(result)) == 1
    assert len(_worse(result)) == 1
