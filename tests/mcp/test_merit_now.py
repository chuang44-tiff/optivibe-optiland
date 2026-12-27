"""``optimize`` tells what each row reads and holds of the merit: ``merit_now``.

The rows are read on the lens under the handle when the call has answered, with
the default merit and without the tool's floors. The shares are worked out here
from that lens. Each test names the mutation it catches.
"""

from __future__ import annotations

import asyncio
import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mcp")

from optiland.optimization import OptimizationProblem  # noqa: E402
from optiland.optimization.operand.operand import Operand  # noqa: E402

from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design import optimize as opt  # noqa: E402
from optivibe_optiland.design.optimize import OptimizeOutcome  # noqa: E402
from optivibe_optiland.design.zoom import position_lens  # noqa: E402
from optivibe_optiland.server import create_server  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_merit_color_rows import _epd_zoom  # noqa: E402
from test_stop_inside_step import _stopping  # noqa: E402
from test_two_stage_floors import _play, _set, _stage  # noqa: E402
from test_watch_events import _FakeResult  # noqa: E402
from test_zoom import _bytes  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SHARE_OF = "your rows and the default merit, without floors"
SPOT = {"kind": "spot", "rings": 2}
WAVE = {"kind": "wavefront", "rings": 2}
RADIUS = [{"type": "radius", "surface": 1}]
THICK = [{"type": "thickness", "surface": s} for s in (1, 3, 5, 6)]
SKILL = Path(__file__).resolve().parents[2] / "skills" / "optiland-design"


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


def _num(value) -> float:
    return float(np.ravel(value)[0])


def _short(number, digits=6) -> float:
    return float(f"{number:.{digits}g}")


def _f2(lens) -> float:
    return _num(lens.paraxial.f2())


def _track(lens) -> float:
    return _num(lens.total_track)


def _run(session, handle, variables=RADIUS, operands=None, **kwargs):
    kwargs.setdefault("floors", None)
    kwargs.setdefault("maxiter", 40)
    kwargs.setdefault("max_seconds", 300)
    answer = session.optimize(handle, variables, operands, **kwargs)
    json.dumps(answer, allow_nan=False)
    return answer


def _keys(told):
    return [(row["index"], row.get("position")) for row in told["rows"]]


# --- the kept run ------------------------------------------------------------


def test_a_kept_run_tells_the_rows_of_the_lens_it_kept(session, cooke):
    """Mutations: the start lens read; share without the square; weight left out;
    the default merit's weight or arms left out.
    """
    lens = session._get(cooke)
    goal, limit = _f2(lens) * 1.3, _track(lens) * 0.9
    operands = [
        {"name": "f2", "target": goal, "weight": 3.0},
        {"name": "total_track", "max": limit, "weight": 0.5},
    ]
    merit = {**SPOT, "weight": 0.3, "arms": 4}
    answer = _run(session, cooke, operands=operands, default_merit=merit)
    assert answer["verdict"] == "pass", answer["why"]
    told = answer["merit_now"]
    assert told["lens"] == "kept" and told["share_of"] == SHARE_OF
    assert list(told) == ["lens", "share_of", "total", "rows", "default_merit_pct"]
    total = told["total"]
    assert total == _short(answer["quality_after"])
    lens = session._get(cooke)
    f2, track = _f2(lens), _track(lens)
    first, second = told["rows"]
    assert first == {
        "index": 0,
        "name": "f2",
        "value": _short(f2),
        "target": goal,
        "weight": 3.0,
        "share_pct": first["share_pct"],
    }
    assert list(second) == ["index", "name", "value", "max", "weight", "share_pct"]
    assert second["value"] == _short(track) and second["max"] == limit
    exact = answer["quality_after"]
    for row, error, weight in (
        (first, f2 - goal, 3.0),
        (second, max(0.0, track - limit), 0.5),
    ):
        share = 100 * (weight * error) ** 2 / exact
        assert share > 0
        assert row["share_pct"] == pytest.approx(share, rel=6e-3)
        assert row["share_pct"] == _short(row["share_pct"], 3)
    rows = (3.0 * (f2 - goal)) ** 2 + (0.5 * max(0.0, track - limit)) ** 2
    image = 100 * (exact - rows) / exact
    assert told["default_merit_pct"] == pytest.approx(image, rel=6e-3)


# --- restored ----------------------------------------------------------------


def test_a_restored_run_tells_the_lens_from_before_the_call(session, cooke):
    goal = _track(session._get(cooke)) * 0.2
    answer = _run(
        session,
        cooke,
        THICK,
        [{"name": "total_track", "target": goal}],
        maxiter=400,
    )
    assert answer["restored"] is True, answer["why"]
    told = answer["merit_now"]
    assert told["lens"] == "restored"
    assert told["total"] == _short(answer["quality_before"])
    assert told["rows"][0]["value"] == _short(_track(session._get(cooke)))
    assert "default_merit_pct" not in told


def test_a_restore_that_was_incomplete_still_tells_the_handles_lens(
    session, cooke, monkeypatch
):
    """Mutation: the run's copy read."""
    track = _track(session._get(cooke))

    def fake(problem, lens, optimizer, **kwargs):
        lens.updater.set_thickness(30.0, 6)  # bent, and not put back
        assert _track(lens) != pytest.approx(track)
        return OptimizeOutcome(
            "fail",
            "stub; restore_incomplete",
            1.0,
            None,
            False,
            "stub",
            (),
            restore_incomplete=True,
        )

    monkeypatch.setattr(ses, "optimize_and_verify", fake)
    answer = _run(session, cooke, operands=[{"name": "total_track", "target": 1.0}])
    told = answer["merit_now"]
    assert told["lens"] == "restored"
    assert told["rows"][0]["value"] == _short(track)


# --- dry run -----------------------------------------------------------------


def test_a_dry_run_tells_the_start_and_not_what_its_gates_left(tmp_path, monkeypatch):
    """Mutation: read from the run's problem."""
    session = DesignSession(tmp_path)

    def call(**kwargs):
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        operands = [{"name": "f2", "target": 60.0}, {"name": "total_track", "max": 9.0}]
        return _run(session, handle, operands=operands, default_merit=WAVE, **kwargs)

    plain = call(dry_run=True)["merit_now"]
    real = call()
    assert plain["lens"] == "start"
    assert plain["total"] == _short(real["quality_before"])

    gates = ses._opt_gates

    def bends(problem, lens, *more):
        found = gates(problem, lens, *more)
        lens.updater.set_thickness(30.0, 6)
        return found

    monkeypatch.setattr(ses, "_opt_gates", bends)
    assert call(dry_run=True)["merit_now"] == plain


# --- two stages --------------------------------------------------------------

#: the flint is 1 mm thick and its variable cannot pass 1.5: a floor of 2 stays
#: broken at the end
HELD = [
    {"type": "radius", "surface": 1},
    {"type": "thickness", "surface": 1},
    {"type": "thickness", "surface": 3, "max": 1.5},
    {"type": "thickness", "surface": 6},
]
OWN = {"name": "center_thickness", "surface_number": 1, "min": 10.0}


def test_two_stages_leave_the_floors_out(session, cooke):
    """Mutation: the floors in it."""
    answer = _run(
        session,
        cooke,
        HELD,
        [OWN],
        floors={"min_center_glass": 2.0},
        default_merit=SPOT,
        maxiter=200,
    )
    assert "stages" in answer and answer["verdict"] == "pass", answer["why"]
    assert any(w.startswith("floor_violation") for w in answer["warnings"])
    told = answer["merit_now"]
    assert told["total"] == _short(answer["quality_after"])
    assert told["total"] == _short(answer["merit_after"])
    assert [row["name"] for row in told["rows"]] == ["center_thickness"]
    lens = session._get(cooke)
    assert told["rows"][0]["value"] == _short(_num(lens.surfaces[1].thickness))


@pytest.mark.parametrize(
    ("light", "firm", "word"),
    [(True, False, "kept"), (False, False, "restored"), (True, True, "kept")],
)
def test_the_lens_the_stages_left_is_told(
    session, cooke, monkeypatch, light, firm, word
):
    """Mutation: the firm stage's lens always."""
    session.set_surface(cooke, 6, thickness=44.0)
    _play(
        monkeypatch,
        _stage(apply=_set(t6=42.2), kept=light),
        _stage(apply=_set(t6=46.0), kept=firm),
    )
    answer = _run(
        session,
        cooke,
        HELD,
        [{"name": "total_track", "max": 1.0}],
        floors={"min_center_glass": 2.0},
        default_merit=SPOT,
        maxiter=1000,
    )
    told = answer["merit_now"]
    assert told["lens"] == word
    assert told["rows"][0]["value"] == _short(_track(session._get(cooke)))


# --- wavefront ---------------------------------------------------------------


def test_the_color_rows_keep_the_weights_of_the_run(session, cooke):
    """Mutations: color rows weighted anew; color rows left out."""
    lens = session._get(cooke)
    fno = _num(lens.paraxial.FNO())
    answer = _run(
        session,
        cooke,
        [{"type": "radius", "surface": s} for s in (1, 2, 6)],
        [{"name": "f2", "target": _f2(lens) * 1.1, "weight": 3.0}],
        default_merit=WAVE,
        maxiter=200,
    )
    assert answer["verdict"] == "pass", answer["why"]
    assert abs(_num(session._get(cooke).paraxial.FNO()) / fno - 1) > 0.02
    assert answer["merit_now"]["total"] == _short(answer["quality_after"])


# --- zoom --------------------------------------------------------------------

ZOOM_VARS = [
    {"type": "radius", "surface": 1},
    {"type": "thickness", "surface": 2, "min": 1.0, "max": 30.0},
]


def _zoom_call(tmp_path, kind, **kwargs):
    session = DesignSession(tmp_path)
    handle = _epd_zoom(session)
    lenses = [session._position(handle, i)[0] for i in range(3)]
    operands = [
        {"name": "center_thickness", "surface_number": 2, "max": 10.0},
        {"name": "f2", "target": _f2(lenses[2]) * 1.08, "position": 2, "weight": 3.0},
        {"name": "f2", "target": _f2(lenses[0]) * 1.08, "position": 0, "weight": 3.0},
    ]
    kwargs.setdefault("maxiter", 60)
    answer = _run(
        session,
        handle,
        ZOOM_VARS,
        operands,
        default_merit={
            "kind": kind,
            "rings": 2,
            "arms": 4,
            "weight": 0.3,
            "position_weights": [1, 2, 0.5],
        },
        **kwargs,
    )
    return session, handle, answer


def _fnos(session, handle):
    return [_num(session._position(handle, i)[0].paraxial.FNO()) for i in range(3)]


def _expected_rows(session, handle):
    """The rows of the zoom under the handle, read on a lens of each position."""
    stored, table = session._get(handle), session._zooms[handle]
    views = [position_lens(stored, table, i) for i in range(3)]
    gap = [_num(view.surfaces[2].thickness) for view in views]
    return [
        (0, 0, gap[0]),
        (0, 1, gap[1]),
        (0, 2, gap[2]),
        (1, 2, _f2(views[2])),
        (2, 0, _f2(views[0])),
    ]


def _check_zoom_rows(session, handle, told):
    expected = _expected_rows(session, handle)
    assert _keys(told) == [(index, position) for index, position, _ in expected]
    assert [row["value"] for row in told["rows"]] == [
        _short(value) for *_, value in expected
    ]
    assert list(told["rows"][0])[:3] == ["index", "name", "position"]
    assert all("position" in row for row in told["rows"])


@pytest.mark.parametrize("kind", ["spot", "wavefront"])
def test_a_kept_zoom_tells_each_position(tmp_path, kind):
    """Mutations: color rows on position 0; ``if position:``; position order first;
    position 0 for all.
    """
    start = DesignSession(tmp_path)
    before = _fnos(start, _epd_zoom(start))
    session, handle, answer = _zoom_call(tmp_path, kind)
    assert answer["verdict"] == "pass", answer["why"]
    after = _fnos(session, handle)
    assert max(abs(b / a - 1) for a, b in zip(before, after, strict=True)) > 0.01
    told = answer["merit_now"]
    assert told["lens"] == "kept"
    assert told["total"] == _short(answer["quality_after"])
    _check_zoom_rows(session, handle, told)
    exact = answer["quality_after"]
    goals = [row["target"] for row in told["rows"][3:]]
    values = [value for *_, value in _expected_rows(session, handle)]
    rows = sum(max(0.0, gap - 10.0) ** 2 for gap in values[:3])
    rows += sum(
        (3.0 * (value - goal)) ** 2
        for value, goal in zip(values[3:], goals, strict=True)
    )
    image = 100 * (exact - rows) / exact
    assert told["default_merit_pct"] == pytest.approx(image, rel=6e-3)


def test_a_restored_zoom_tells_each_position(tmp_path, monkeypatch):
    def bends(problem, method, **kwargs):
        radius = problem.variables[0]
        radius.update(float(radius.value) * 0.3)
        problem.update_optics()
        return _FakeResult()

    monkeypatch.setattr(opt, "minimize", bends)
    session, handle, answer = _zoom_call(tmp_path, "wavefront")
    assert answer["restored"] is True, answer["why"]
    told = answer["merit_now"]
    assert told["lens"] == "restored"
    assert told["total"] == _short(answer["quality_before"])
    _check_zoom_rows(session, handle, told)


def test_a_zoom_dry_run_tells_each_position(tmp_path):
    session, handle, dry = _zoom_call(tmp_path, "wavefront", dry_run=True)
    told = dry["merit_now"]
    assert told["lens"] == "start"
    _check_zoom_rows(session, handle, told)
    real = _zoom_call(tmp_path, "wavefront")[2]
    assert told["total"] == _short(real["quality_before"])


def _bend(lens):
    lens.updater.set_radius(60.0, 1)


def test_a_zoom_dry_run_does_not_tell_what_its_gates_left(tmp_path, monkeypatch):
    """Mutation: position 0 of the run read."""
    gates = ses._opt_gates

    def bends(problem, lens, *more):
        found = gates(problem, lens, *more)
        _bend(lens)
        return found

    monkeypatch.setattr(ses, "_opt_gates", bends)
    session, handle, dry = _zoom_call(tmp_path, "spot", dry_run=True)
    _check_zoom_rows(session, handle, dry["merit_now"])


def test_a_zoom_restore_that_was_incomplete_tells_the_handles_lens(
    tmp_path, monkeypatch
):
    """Mutation: position 0 of the run read."""

    def fake(problem, lens, optimizer, **kwargs):
        _bend(lens)
        return OptimizeOutcome(
            "fail",
            "stub; restore_incomplete",
            1.0,
            None,
            False,
            "stub",
            (),
            restore_incomplete=True,
        )

    monkeypatch.setattr(ses, "optimize_and_verify", fake)
    session, handle, answer = _zoom_call(tmp_path, "spot")
    assert answer["merit_now"]["lens"] == "restored"
    _check_zoom_rows(session, handle, answer["merit_now"])


# --- rows --------------------------------------------------------------------


def _dry(session, handle, operands, **kwargs):
    return _run(session, handle, operands=operands, dry_run=True, **kwargs)["merit_now"]


def test_a_total_of_zero_gives_shares_of_zero(session, cooke):
    track = _track(session._get(cooke))
    told = _dry(session, cooke, [{"name": "total_track", "target": track}])
    assert told["total"] == 0.0
    assert told["rows"][0]["share_pct"] == 0.0
    assert "default_merit_pct" not in told


def test_no_operands_and_a_row_inside_its_limits(session, cooke):
    told = _dry(session, cooke, None, default_merit=SPOT)
    assert told["rows"] == [] and told["default_merit_pct"] == 100.0
    track = _track(session._get(cooke))
    told = _dry(
        session,
        cooke,
        [{"name": "total_track", "min": 1.0, "max": 500.0}],
        default_merit=SPOT,
    )
    assert told["rows"] == [
        {
            "index": 0,
            "name": "total_track",
            "value": _short(track),
            "min": 1.0,
            "max": 500.0,
            "weight": 1.0,
            "share_pct": 0.0,
        }
    ]


class _Reads:
    """``Operand.value`` stands in for a row once the residuals are read."""

    def __init__(self, monkeypatch, operand_type, give):
        self.after = False
        real_value = Operand.value
        real_residuals = OptimizationProblem.residual_vector
        real_helper = ses._merit_now
        inside = []

        def helper(*args, **kwargs):
            inside.append(True)
            try:
                return real_helper(*args, **kwargs)
            finally:
                inside.clear()
                self.after = False

        def residuals(problem):
            found = real_residuals(problem)
            self.after = bool(inside)
            return found

        def value(operand):
            if self.after and operand.operand_type == operand_type:
                return give()
            return real_value.fget(operand)

        monkeypatch.setattr(ses, "_merit_now", helper)
        monkeypatch.setattr(OptimizationProblem, "residual_vector", residuals)
        monkeypatch.setattr(Operand, "value", property(value))


def _raise():
    raise RuntimeError("this row cannot be read")


@pytest.mark.parametrize("give", [lambda: math.nan, _raise], ids=["nan", "raises"])
def test_one_value_that_cannot_be_read_is_null_alone(session, cooke, monkeypatch, give):
    """Mutations: one try around everything; no check for finite."""
    _Reads(monkeypatch, "total_track", give)
    told = _dry(
        session,
        cooke,
        [{"name": "total_track", "target": 9.0}, {"name": "f2", "target": 60.0}],
    )
    first, second = told["rows"]
    assert first["value"] is None and first["share_pct"] > 0
    assert second["value"] == _short(_f2(session._get(cooke)))


def test_minus_zero_is_told_as_zero(session, cooke, monkeypatch):
    """Mutation: no ``+ 0.0``."""
    _Reads(monkeypatch, "total_track", lambda: -0.0)
    told = _dry(session, cooke, [{"name": "total_track", "target": -0.0}])
    row = told["rows"][0]
    assert math.copysign(1, row["value"]) == 1
    assert math.copysign(1, row["target"]) == 1


@pytest.mark.parametrize(
    "broken",
    [
        _raise,
        lambda: np.array([math.nan]),
        lambda: np.array([1e200, 1e200]),
    ],
    ids=["raises", "nan", "overflows"],
)
def test_a_merit_that_cannot_be_read_is_null(session, cooke, monkeypatch, broken):
    """Mutations: no check for finite; no try."""
    operands = [{"name": "total_track", "target": 9.0}]
    plain = _run(session, cooke, operands=operands, dry_run=True)
    real_helper, real_residuals = ses._merit_now, OptimizationProblem.residual_vector

    def helper(*args, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(
                OptimizationProblem, "residual_vector", lambda problem: broken()
            )
            return real_helper(*args, **kwargs)

    monkeypatch.setattr(ses, "_merit_now", helper)
    answer = _run(session, cooke, operands=operands, dry_run=True)
    assert OptimizationProblem.residual_vector is real_residuals
    assert answer["merit_now"] is None
    assert answer == {**plain, "merit_now": None}


def _many(session, handle, count):
    """``count`` rows on the track, each missed by more than the one before."""
    track = _track(session._get(handle))
    return [
        {"name": "total_track", "target": track + 0.1 * (i + 1)} for i in range(count)
    ]


def test_forty_rows_are_all_told_and_of_41_one_is_left_out(session, cooke):
    told = _dry(session, cooke, _many(session, cooke, 40))
    assert [r["index"] for r in told["rows"]] == list(range(40))
    assert "rows_left_out" not in told
    told = _dry(session, cooke, _many(session, cooke, 41))
    assert [r["index"] for r in told["rows"]] == list(range(1, 41))
    assert told["rows_left_out"] == 1


@pytest.mark.parametrize(("side", "thickness"), [("max", 5.000001), ("min", 4.999999)])
def test_a_broken_row_is_told_however_small_its_share(session, cooke, side, thickness):
    """Mutations: the first 40; by share alone; broken judged on the rounded value;
    the min side not judged; the max side not judged.
    """
    session.set_surface(cooke, 1, thickness=thickness)
    operands = _many(session, cooke, 45)
    operands[3] = {"name": "center_thickness", "surface_number": 1, side: 5.0}
    told = _dry(session, cooke, operands)
    indices = [r["index"] for r in told["rows"]]
    assert indices == [3, *range(6, 45)]
    assert told["rows_left_out"] == 5
    assert told["rows"][0]["value"] == 5.0


def test_equal_shares_go_to_the_lower_index(session, cooke):
    told = _dry(session, cooke, [{"name": "total_track", "target": 9.0}] * 41)
    assert [r["index"] for r in told["rows"]] == list(range(40))


def test_more_broken_rows_than_forty_are_all_told(session, cooke):
    """Mutation: the broken rows cut at 40."""
    operands = _many(session, cooke, 45)
    for i in range(3, 45):
        operands[i] = {"name": "total_track", "max": 1.0 + i}
    told = _dry(session, cooke, operands)
    assert [r["index"] for r in told["rows"]] == list(range(3, 45))
    assert told["rows_left_out"] == 3
    told = _dry(session, cooke, [{"name": "total_track", "max": 1.0}] * 41)
    assert len(told["rows"]) == 41 and "rows_left_out" not in told


def test_a_row_without_a_value_counts_as_broken(session, cooke, monkeypatch):
    """Mutation: a null row ranked by its share."""
    _Reads(monkeypatch, "center_thickness", _raise)
    operands = _many(session, cooke, 45)
    operands[2] = {"name": "center_thickness", "surface_number": 1, "target": 6.0}
    operands[3] = {"name": "center_thickness", "surface_number": 1, "min": 0.1}
    told = _dry(session, cooke, operands)
    rows = {r["index"]: r for r in told["rows"]}
    assert rows[3]["value"] is None and rows[3]["share_pct"] == 0.0
    assert rows[2]["value"] is None
    assert len(rows) == 40


def test_the_square_ranks_the_rows_and_not_the_rounded_share(session, cooke):
    """Mutation: ranked by the rounded share."""
    track = _track(session._get(cooke))
    operands = [
        {"name": "total_track", "target": track + error}
        for error in (1.0, 1.0001, *[10.0] * 39)
    ]
    told = _dry(session, cooke, operands)
    total = 1.0 + 1.0001**2 + 39 * 100.0
    assert _short(100 / total, 3) == _short(100 * 1.0001**2 / total, 3)
    assert [r["index"] for r in told["rows"]] == list(range(1, 41))


def test_a_row_on_its_limit_is_not_broken(session, cooke):
    """Mutations: ``<=`` for under min; ``>=`` for over max."""
    session.set_surface(cooke, 1, thickness=5.0)
    gap = {"name": "center_thickness", "surface_number": 1}
    operands = [
        {**gap, "max": 5.0},
        {**gap, "min": 5.0},
        *_many(session, cooke, 40),
    ]
    told = _dry(session, cooke, operands)
    assert [r["index"] for r in told["rows"]] == list(range(2, 42))


def test_equal_shares_on_a_zoom_go_to_the_lower_position(tmp_path):
    """Mutation: the position reversed in the tie order."""
    session = DesignSession(tmp_path)
    handle = _epd_zoom(session)
    row = {"name": "center_thickness", "surface_number": 1, "target": 5.0}
    told = _dry(session, handle, [row] * 14)
    assert len({r["value"] for r in told["rows"]}) == 1
    everyone = [(index, position) for index in range(14) for position in range(3)]
    assert _keys(told) == everyone[:40]
    assert told["rows_left_out"] == 2


def test_shares_of_huge_residuals_stay_finite(session, cooke):
    """Mutation: ``100.0 * square / total``."""
    told = _dry(
        session,
        cooke,
        [
            {"name": "total_track", "target": 1.5e153},
            {"name": "total_track", "target": 2e153},
        ],
    )
    assert math.isfinite(told["total"]) and math.isinf(100.0 * told["total"])
    assert [r["share_pct"] for r in told["rows"]] == [36.0, 64.0]


def test_the_share_follows_the_residual_and_not_the_weight(session, cooke, monkeypatch):
    """Mutation: ``op.weight`` in place of the effective weight."""
    monkeypatch.setattr(
        Operand,
        "effective_weight",
        lambda self, optic=None: (
            self.weight if self.operand_type == "f2" else 4 * self.weight
        ),
    )
    lens = session._get(cooke)
    operands = [
        {"name": "f2", "target": _f2(lens) + 1},
        {"name": "total_track", "target": _track(lens) + 1},
    ]
    told = _dry(session, cooke, operands)
    assert told["total"] == pytest.approx(17.0)
    assert [r["share_pct"] for r in told["rows"]] == [5.88, 94.1]
    assert [r["weight"] for r in told["rows"]] == [1.0, 1.0]


# --- the handle's lens -------------------------------------------------------


def test_the_handles_lens_is_not_touched(session, cooke):
    """Mutation: without the copy. An edge row refreshes unset semi-apertures."""
    lens = session._get(cooke)
    for surface in lens.surfaces:
        surface.semi_aperture = None
    before = _bytes(lens)
    edge = {"name": "edge_thickness", "surface_number": 1, "min": 1.0}
    _dry(session, cooke, [edge])
    assert session._get(cooke) is lens
    assert _bytes(lens) == before


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry", "run"])
def test_an_own_edge_row_reads_the_stored_lens(session, cooke, dry_run):
    """Mutation: the run's heights."""
    edge = {"name": "edge_thickness", "surface_number": 1, "target": 1.0}
    answer = _run(
        session,
        cooke,
        operands=[edge, {"name": "f2", "target": 60.0}],
        floors={"min_edge_glass": 0.5},
        dry_run=dry_run,
    )
    stored = copy.deepcopy(session._get(cooke))
    problem = OptimizationProblem(batching=False)
    problem.add_operand(
        "edge_thickness", target=1.0, input_data={"optic": stored, "surface_number": 1}
    )
    value = _num(problem.operands.operands[0].value)
    told = answer["merit_now"]
    assert told["rows"][0]["value"] == _short(value)
    error = (value - 1.0) ** 2
    total = error + (_f2(stored) - 60.0) ** 2
    assert told["rows"][0]["share_pct"] == pytest.approx(100 * error / total, rel=6e-3)


# --- where it is not ---------------------------------------------------------


def _files(session):
    return [p.read_text(encoding="utf-8") for p in session.root.glob("trail/*.json")]


def test_a_ramp_and_the_trail_have_no_merit_now(session, cooke, monkeypatch):
    """Mutations: called in a step; the key in the record."""
    calls = []
    real = ses._merit_now

    def spy(which, *args, **kwargs):
        calls.append(which)
        return real(which, *args, **kwargs)

    monkeypatch.setattr(ses, "_merit_now", spy)
    start = abs(_num(session._get(cooke).paraxial.FNO()))
    answer = session.ramp_aperture(
        cooke,
        start - 0.2,
        RADIUS,
        default_merit=SPOT,
        floors=None,
        maxiter=20,
        max_seconds=120,
        max_steps=3,
    )
    assert answer["steps"] and "merit_now" not in answer
    assert calls == ["start"]
    assert len(_files(session)) == 1
    answer = _run(
        session, cooke, operands=[{"name": "f2", "target": 55.0}], default_merit=SPOT
    )
    assert answer["trail"] and len(_files(session)) == 2
    assert not any("merit_now" in text for text in _files(session))


def test_a_run_without_a_step_is_kept(session, cooke):
    answer = _run(session, cooke, operands=[{"name": "f2", "target": 55.0}], maxiter=1)
    assert answer["iterations"] == 0 and answer["verdict"] == "pass", answer["why"]
    assert answer["merit_now"]["lens"] == "kept"


def test_a_stop_after_a_step_is_kept(session, cooke, monkeypatch):
    _stopping(monkeypatch, step=1)
    answer = _run(
        session, cooke, operands=[{"name": "f2", "target": 55.0}], maxiter=200
    )
    assert answer["stop_reason"] == "cancelled" and answer["verdict"] == "pass"
    told = answer["merit_now"]
    assert told["lens"] == "kept"
    assert told["rows"][0]["value"] == _short(_f2(session._get(cooke)))


# --- the texts ---------------------------------------------------------------


def test_the_tool_and_the_guide_name_merit_now(tmp_path):
    assert ses._MERIT_SHARE_OF == SHARE_OF
    tools = asyncio.run(create_server(tmp_path).list_tools())
    (tool,) = [t for t in tools if t.name == "optimize"]
    text = " ".join(tool.description.split())
    assert "has ``merit_now``" in text
    assert "half the weight, a quarter" in text
    guide = (SKILL / "references" / "merit-and-optimization.md").read_text("utf-8")
    words = " ".join(guide.split())
    assert "Every answer of `optimize`, a dry run too, has `merit_now`" in words
    assert "The share alone does not say whether a weight is right" in words
    assert "If its value then hardly moves, weight is not the cause" in words
    assert words.index("**Weights: work around 1.**") < words.index("`merit_now`")
    assert words.index("`merit_now`") < words.index("On six sample lenses")
