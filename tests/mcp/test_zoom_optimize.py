"""optimize on a zoom lens: one merit over all positions.

The lens is the three groups of test_zoom.py at three positions, with moving
gaps after surfaces 2 and 4. The mutations these catch are named in each test.
Runs are bounded by maxiter wherever the end matters.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mcp")

from optiland.optimization import CancelToken, OptimizationProblem  # noqa: E402

from optiland.optimization.evaluators import FiniteDiffEvaluator  # noqa: E402
from optiland.surfaces import Surface  # noqa: E402
from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design import optimize as opt  # noqa: E402
from optivibe_optiland.design.zoom import position_lens  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_watch_events import (  # noqa: E402
    TIMEOUT,
    _answer_with_stop,
    _await,
    _FakeResult,
    _linked,
    _only,
    _stop_on_the_first_step,
)
from test_zoom import (  # noqa: E402
    GAPS,
    NAMES,
    NARROW,
    WIDE,
    _base,
    _bytes,
    _case_zoom,
    _positions,
    _put,
    _refused,
    _strict,
    _zoom,
)

pytestmark = pytest.mark.usefixtures("numpy_entry")

SPOT = {"kind": "spot"}
RADIUS_1 = {"type": "radius", "surface": 1}
GAP_2 = {"type": "thickness", "surface": 2, "min": 1.0, "max": 40.0}
TRACK = {"name": "total_track", "target": 0.0}
ZOOM_RUN = (
    "zoom_run: no thickness floors were applied: glass edges and air gaps were not "
    "held during the run, only judged at its end, and a run that fails there is not "
    "kept. Look at every position with verify_lens and evaluate. Tell the user."
)
ANSWER_KEYS = {
    "handle",
    "verdict",
    "why",
    "merit_before",
    "merit_after",
    "quality_before",
    "quality_after",
    "gain_pct",
    "stop_reason",
    "budget_reached",
    "iterations",
    "evaluations",
    "run_time_s",
    "optimizer_message",
    "floors",
    "warnings",
    "restored",
    "readback",
    "trail",
    "merit_now",
    "second_pass",
}
POSITION_KEYS = {
    "index",
    "name",
    "efl_before",
    "efl_after",
    "merit_before",
    "merit_after",
    "gaps_before",
    "gaps_after",
}


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _asphere_lens():
    """The three groups with an even asphere of two terms on surface 6."""
    lens = _base()
    lens.surfaces[6].geometry = _even(lens.surfaces[6].geometry, [0.0, 1e-7, 1e-10])
    lens.updater.update()
    return lens


def _even(geometry, coefficients):
    from optiland.geometries import EvenAsphere

    return EvenAsphere(
        geometry.cs, float(np.ravel(geometry.radius)[0]), 0.0, coefficients=coefficients
    )


def _run(session, handle, variables, **kwargs):
    kwargs.setdefault("floors", None)
    kwargs.setdefault("max_seconds", 300)
    return _strict(session.optimize(handle, variables, **kwargs))


def _capture(monkeypatch):
    """Record what session.optimize hands to optimize_and_verify."""
    seen = {}
    real = ses.optimize_and_verify

    def spy(problem, lens, optimizer, **kwargs):
        seen.update(problem=problem, lens=lens, kwargs=kwargs)
        return real(problem, lens, optimizer, **kwargs)

    monkeypatch.setattr(ses, "optimize_and_verify", spy)
    return seen


def _stub(monkeypatch, change):
    """Replace the dls call: ``change(problem)`` is the whole run."""

    def fake(problem, method, **kwargs):
        change(problem)
        problem.update_optics()
        return _FakeResult()

    monkeypatch.setattr(opt, "minimize", fake)


def _views(problem):
    """The position lenses of the run, told apart by the gap after surface 2."""
    optics = dict.fromkeys(o.input_data["optic"] for o in problem.operands.operands)
    return list(optics)


def _state(session, handle):
    return (
        _bytes(session._get(handle)),
        json.dumps(session.describe_lens(handle)["zoom"]),
    )


def _thickness(lens, surface):
    return float(np.ravel(lens.surfaces.get_thickness(surface))[0])


def _positions_of(session, handle):
    return [session._position(handle, i)[0] for i in range(3)]


def _merit_of(lenses, weights=(1.0, 1.0, 1.0)):
    """The spot merit of freshly built lenses, none of them linked."""
    problem = OptimizationProblem(batching=False)
    for lens, weight in zip(lenses, weights, strict=True):
        problem.add_default_merit(lens, kind="spot", weight=weight)
    return float(np.ravel(problem.sum_squared())[0])


# --- shared variable, every position follows -------------------------------------


def test_a_shared_radius_moves_every_position_of_the_stored_zoom(session):
    """Mutation: no weight-0 row, so positions keep their old shape in the run."""
    handle = _zoom(session)
    radius_before = float(np.ravel(session._get(handle).surfaces[1].geometry.radius)[0])
    answer = _run(session, handle, [RADIUS_1], default_merit=SPOT, maxiter=60)
    assert answer["verdict"] == "pass", answer["why"]
    stored = session._get(handle)
    radius = float(np.ravel(stored.surfaces[1].geometry.radius)[0])
    assert radius != radius_before
    plain = []
    for two, four in GAPS:
        lens = _base()
        lens.updater.set_radius(radius, 1)
        lens.updater.set_thickness(two, 2)
        lens.updater.set_thickness(four, 4)
        lens.updater.update()
        plain.append(lens)
    for built, lens in zip(_positions_of(session, handle), plain, strict=True):
        assert float(np.ravel(built.paraxial.f2())[0]) == pytest.approx(
            float(np.ravel(lens.paraxial.f2())[0]), rel=1e-9
        )
    assert answer["merit_after"] == pytest.approx(
        _merit_of(_positions_of(session, handle)), rel=1e-9
    )
    assert answer["merit_after"] == pytest.approx(_merit_of(plain), rel=1e-9)


# --- every kind of variable, through its links -----------------------------------


@pytest.mark.parametrize(
    "variable",
    [
        {"type": "radius", "surface": 1},
        {"type": "reciprocal_radius", "surface": 2},
        {"type": "conic", "surface": 3},
        {"type": "thickness", "surface": 3},
        {"type": "asphere_coeff", "surface": 6, "coeff": 1},
        {"type": "asphere_coeff", "surface": 6, "coeff": 2},
    ],
    ids=["radius", "reciprocal", "conic", "thickness", "coeff1", "coeff2"],
)
def test_a_shared_variable_moves_every_position(session, monkeypatch, variable):
    """Mutations: the link of one kind left out; coefficient number off by one."""
    handle = _put(session, _asphere_lens())
    session.set_zoom(handle, _positions())
    zoom = session._zooms[handle]
    seen = _capture(monkeypatch)
    _stub(monkeypatch, lambda problem: None)
    _run(session, handle, [variable], default_merit=SPOT)
    problem, lens = seen["problem"], seen["lens"]
    (var,) = problem.variables
    start = float(np.ravel(var.value)[0])
    step = 1e-5 * max(1.0, abs(start))
    run, truth = [], []
    for sign in (1, -1):
        var.update(start + sign * step)
        problem.update_optics()
        rows = np.ravel(problem.residual_vector())
        assert not rows[: len(problem.operands.operands)].any()
        run.append(rows[len(problem.operands.operands) :])
        fresh = [copy.deepcopy(lens)]
        fresh += [position_lens(copy.deepcopy(lens), zoom, i) for i in (1, 2)]
        truth.append(
            np.concatenate(
                [np.ravel(_residuals_of(view)) for view in fresh],
            )
        )
    column = (run[0] - run[1]) / (2 * step)
    wanted = (truth[0] - truth[1]) / (2 * step)
    each = len(wanted) // 3
    for i in range(3):
        part = slice(i * each, (i + 1) * each)
        assert np.linalg.norm(wanted[part]) > 0
        assert np.linalg.norm(column[part] - wanted[part]) <= 1e-4 * np.linalg.norm(
            wanted[part]
        ), f"position {i}"


def _residuals_of(lens):
    problem = OptimizationProblem(batching=False)
    problem.add_default_merit(lens, kind="spot")
    return problem.residual_vector()


# --- moving gaps -----------------------------------------------------------------


def test_a_moving_gap_is_one_variable_per_position_and_is_stored(session, monkeypatch):
    """Mutations: gaps stored from position 0; table not stored."""
    handle = _zoom(session)
    seen = _capture(monkeypatch)
    # each position has the track it is told to have, so its own gap
    tracks = [
        {"name": "total_track", "target": t, "position": i}
        for i, t in enumerate((90.0, 92.0, 94.0))
    ]
    answer = _run(session, handle, [GAP_2], operands=tracks, maxiter=200)
    assert answer["verdict"] == "pass", answer["why"]
    variables = seen["problem"].variables
    assert [v.kwargs["surface_number"] for v in variables] == [2, 2, 2]
    assert [v.min_val for v in variables] == [1.0] * 3
    assert [v.max_val for v in variables] == [40.0] * 3
    before = [p["gaps_before"]["2"] for p in answer["positions"]]
    after = [p["gaps_after"]["2"] for p in answer["positions"]]
    assert before == [8.0, 12.0, 20.0]
    assert after == pytest.approx([12.0, 18.0, 28.0], abs=1e-6)
    table = session.describe_lens(handle)["zoom"]
    assert [row["gaps"]["2"] for row in table] == pytest.approx(after, abs=1e-12)
    assert _thickness(session._get(handle), 2) == pytest.approx(after[0], abs=1e-12)


def test_a_position_in_a_variable_moves_that_position_alone(session, monkeypatch):
    """Mutation: the position of the row not read."""
    handle = _zoom(session)
    seen = _capture(monkeypatch)
    answer = _run(
        session, handle, [{**GAP_2, "position": 1}], default_merit=SPOT, maxiter=40
    )
    assert answer["verdict"] == "pass", answer["why"]
    assert len(seen["problem"].variables) == 1
    before = [p["gaps_before"]["2"] for p in answer["positions"]]
    after = [p["gaps_after"]["2"] for p in answer["positions"]]
    assert after[1] != before[1]
    assert [after[0], after[2]] == [before[0], before[2]]
    table = session.describe_lens(handle)["zoom"]
    assert [row["gaps"]["2"] for row in table] == pytest.approx(after, abs=1e-12)


# --- operands --------------------------------------------------------------------


def test_each_position_reaches_its_own_focal_length(session):
    """Mutation: the position of a row not read."""
    handle = _zoom(session)
    # at 4 mm the first element ends with an edge of -0.60 mm at tele, in the beam
    # that fills the stop, and the run is not kept
    session.set_surface(handle, 1, thickness=5.0)
    start = [session.first_order(handle, i)["EFL"] for i in range(3)]
    targets = [start[0] * 1.08, start[1] * 0.95, start[2] * 1.05]
    variables = [{"type": "radius", "surface": s} for s in (1, 2, 3, 4, 6, 7)]
    variables += [
        {"type": "thickness", "surface": s, "min": 1.0, "max": 60.0} for s in (2, 4)
    ]
    operands = [
        {"name": "f2", "target": t, "weight": 3.0, "position": i}
        for i, t in enumerate(targets)
    ]
    merit = {**SPOT, "weight": 0.3}  # to the f2 rows as 1 to 10
    answer = _run(
        session, handle, variables, operands=operands, default_merit=merit, maxiter=600
    )
    assert answer["verdict"] == "pass", answer["why"]
    for i, target in enumerate(targets):
        assert session.first_order(handle, i)["EFL"] == pytest.approx(target, rel=5e-3)
        assert answer["positions"][i]["efl_after"] == pytest.approx(target, rel=5e-3)


def test_a_run_with_an_edge_closed_only_in_the_full_beam_is_not_kept(session):
    """Mutation: the positions judged with the sizes of the paraxial aiming."""
    handle = _zoom(session)  # the first element stays at 4 mm
    start = [session.first_order(handle, i)["EFL"] for i in range(3)]
    targets = [start[0] * 1.08, start[1] * 0.95, start[2] * 1.05]
    variables = [{"type": "radius", "surface": s} for s in (1, 2, 3, 4, 6, 7)]
    variables += [
        {"type": "thickness", "surface": s, "min": 1.0, "max": 60.0} for s in (2, 4)
    ]
    operands = [
        {"name": "f2", "target": t, "weight": 3.0, "position": i}
        for i, t in enumerate(targets)
    ]
    before = _state(session, handle)
    merit = {**SPOT, "weight": 0.3}  # to the f2 rows as 1 to 10
    answer = _run(
        session, handle, variables, operands=operands, default_merit=merit, maxiter=600
    )
    assert answer["verdict"] == "fail", answer["why"]
    assert "edge thickness -" in answer["why"] and "surfaces 1-2" in answer["why"]
    assert answer["restored"] is True
    assert _state(session, handle) == before


def test_a_row_without_a_position_stands_on_every_position(session):
    """Mutation: a row without position on position 0 only."""
    handle = _zoom(session)
    answer = _run(
        session,
        handle,
        [RADIUS_1],
        operands=[{"name": "total_track", "target": 0.0}],
        maxiter=10,
    )
    merits = [p["merit_before"] for p in answer["positions"]]
    assert merits == pytest.approx([merits[0]] * 3, rel=1e-12)
    assert merits[0] > 0


# --- position_weights ------------------------------------------------------------


def test_position_weights_scale_each_positions_share(session):
    """Mutation: the weight not used."""
    handle = _zoom(session)
    plain = _run(session, handle, [RADIUS_1], default_merit=SPOT, maxiter=1)
    handle = _zoom(session)
    heavy = _run(
        session,
        handle,
        [RADIUS_1],
        default_merit={"kind": "spot", "weight": 2.0, "position_weights": [1, 2, 3]},
        maxiter=1,
    )
    for i, (one, other) in enumerate(
        zip(plain["positions"], heavy["positions"], strict=True)
    ):
        assert other["merit_before"] == pytest.approx(
            4.0 * (i + 1) ** 2 * one["merit_before"], rel=1e-9
        )


@pytest.mark.parametrize(
    "weights, code",
    [
        ([1.0, 1.0], "bad_input"),
        ([1.0, 1.0, 1.0, 1.0], "bad_input"),
        (1.0, "bad_input"),
        ([1.0, None, 1.0], "bad_input"),
        ([1.0, "1", 1.0], "bad_input"),
        ([1.0, True, 1.0], "bad_input"),
        ([1.0, 0.0, 1.0], "out_of_range"),
        ([1.0, -1.0, 1.0], "out_of_range"),
        ([1.0, math.inf, 1.0], "out_of_range"),
    ],
)
def test_bad_position_weights_are_refused(session, weights, code):
    handle = _zoom(session)
    before = _state(session, handle)
    text = _refused(
        lambda: session.optimize(
            handle,
            [RADIUS_1],
            floors=None,
            default_merit={"kind": "spot", "position_weights": weights},
        ),
        code,
    )
    assert "position_weights" in text
    assert _state(session, handle) == before


def test_position_weights_on_a_plain_lens_are_refused_unless_null(session):
    """Mutation: the key taken on a plain lens."""
    handle = _put(session)
    merit = {"kind": "spot", "position_weights": [1.0, 1.0, 1.0]}
    text = _refused(
        lambda: session.optimize(handle, [RADIUS_1], floors=None, default_merit=merit),
        "bad_input",
    )
    assert "position_weights" in text and "no zoom" in text
    answer = _run(
        session,
        handle,
        [RADIUS_1],
        default_merit={"kind": "spot", "position_weights": None},
        maxiter=1,
    )
    assert "positions" not in answer


# --- what is not kept ------------------------------------------------------------


def test_a_position_that_does_not_verify_keeps_lens_and_table(session, monkeypatch):
    """Mutation: position 0 only verified."""
    handle = _zoom(session)
    before = _state(session, handle)
    seen = _capture(monkeypatch)
    _stub(
        monkeypatch,
        lambda problem: _views(problem)[2].updater.set_thickness(-1.0, 2),
    )
    answer = _run(session, handle, [GAP_2], operands=[TRACK])
    assert seen
    assert answer["verdict"] == "fail"
    assert answer["why"].startswith("position tele does not verify (fail): ")
    assert answer["why"].endswith("; restored")
    assert answer["restored"] is True
    assert _state(session, handle) == before


def test_the_positions_are_judged_with_the_sizes_of_all(session, monkeypatch):
    """Mutation: each position judged with its own sizes."""
    handle = _case_zoom(session, NARROW, WIDE)
    before = _state(session, handle)
    _stub(monkeypatch, lambda problem: None)
    answer = _run(session, handle, [{"type": "radius", "surface": 1}], operands=[TRACK])
    assert answer["verdict"] == "fail"
    assert answer["why"].startswith("position p0 does not verify (fail): ")
    assert "semi-diameter" in answer["why"]
    assert _state(session, handle) == before


def test_gaps_that_ended_equal_are_not_kept(session):
    """Mutation: the text of after_run left out."""
    handle = _zoom(session)
    before = _state(session, handle)
    answer = _run(
        session,
        handle,
        [{"type": "thickness", "surface": 4, "min": 0.1}],
        operands=[TRACK],
        maxiter=400,
    )
    ends = [p["gaps_after"]["4"] for p in answer["positions"]]
    # one value at every position, on the bound and not under it
    assert len(set(ends)) == 1 and 0.1 <= ends[0] <= 0.1 + 1e-9, ends
    assert answer["verdict"] == "fail"
    assert answer["why"] == (
        "the result is no zoom: the gap after surface 4 ended equal at every "
        "position; restored"
    )
    assert _state(session, handle) == before


def test_gaps_that_ended_a_hair_apart_are_not_kept(session, monkeypatch):
    """Mutation: the gaps compared exactly."""
    handle = _zoom(session)
    before = _state(session, handle)

    def a_hair_apart(problem):
        views = _views(problem)
        gap = min(float(view.surfaces[4].thickness) for view in views)
        for i, view in enumerate(views):
            view.updater.set_thickness(gap + i * 1e-12, 4)

    _stub(monkeypatch, a_hair_apart)
    answer = _run(
        session,
        handle,
        [{"type": "thickness", "surface": 4, "min": 0.1}],
        operands=[TRACK],
    )
    ends = [p["gaps_after"]["4"] for p in answer["positions"]]
    assert len(set(ends)) > 1 and max(ends) - min(ends) <= 1e-9, ends
    assert answer["verdict"] == "fail"
    assert answer["why"] == (
        "the result is no zoom: the gap after surface 4 ended equal at every "
        "position; restored"
    )
    assert _state(session, handle) == before


def test_a_result_the_zoom_helper_refuses_is_not_kept(session, monkeypatch):
    """Mutation: the refusal of _make_zoom not turned into a text."""
    handle = _zoom(session)
    before = _state(session, handle)
    _stub(monkeypatch, lambda problem: None)

    def refuses(*args):
        raise ValueError("[bad_input] no. Fix: none")

    monkeypatch.setattr(ses, "_make_zoom", refuses)
    answer = _run(session, handle, [RADIUS_1], operands=[TRACK])
    assert answer["why"] == "the result is no zoom: [bad_input] no. Fix: none; restored"
    monkeypatch.undo()
    assert _state(session, handle) == before


def test_a_raise_while_the_result_is_read_keeps_lens_and_table(session, monkeypatch):
    """Mutation: a raise in after_run not caught."""
    handle = _zoom(session)
    before = _state(session, handle)
    _stub(monkeypatch, lambda problem: None)

    def raises(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr(ses, "_make_zoom", raises)
    answer = _run(session, handle, [RADIUS_1], operands=[TRACK])
    assert answer["verdict"] == "fail"
    assert answer["why"] == "the result could not be read: RuntimeError: boom; restored"
    monkeypatch.undo()
    assert _state(session, handle) == before


def test_a_gap_beside_the_stop_freed_at_one_position_frees_the_stop(
    session, monkeypatch
):
    """Mutation: _stop_frozen counts position 0 only."""
    handle = _zoom(session)
    _stub(monkeypatch, lambda problem: None)
    freed = _run(
        session,
        handle,
        [{"type": "thickness", "surface": 4, "position": 1}],
        operands=[TRACK],
    )
    assert not [w for w in freed["warnings"] if w.startswith("stop_frozen")]
    held = _run(session, handle, [RADIUS_1], operands=[TRACK])
    assert [w for w in held["warnings"] if w.startswith("stop_frozen")]


# --- what the answer tells -------------------------------------------------------


def test_a_run_not_kept_still_tells_what_it_reached(session, monkeypatch):
    """Mutations: after_run called after the restore; called only on a kept run."""
    handle = _zoom(session)
    efls = [session.first_order(handle, i)["EFL"] for i in range(3)]
    before = _state(session, handle)

    def worsen(problem):
        (var,) = problem.variables
        var.update(float(np.ravel(var.value)[0]) * 0.6)

    _stub(monkeypatch, worsen)
    answer = _run(session, handle, [RADIUS_1], default_merit=SPOT)
    assert answer["verdict"] == "fail" and "worse" in answer["why"]
    rows = answer["positions"]
    assert set(answer) == ANSWER_KEYS | {"positions"}
    assert all(set(row) == POSITION_KEYS for row in rows)
    assert [(row["index"], row["name"]) for row in rows] == list(enumerate(NAMES))
    for key in ("merit_before", "merit_after"):
        assert sum(row[key] for row in rows) == pytest.approx(answer[key], rel=1e-9)
    assert answer["merit_after"] > answer["merit_before"]
    assert [row["efl_before"] for row in rows] == pytest.approx(efls, rel=1e-12)
    assert all(abs(row["efl_after"] - row["efl_before"]) > 1e-3 for row in rows)
    assert [row["gaps_after"] for row in rows] == [row["gaps_before"] for row in rows]
    assert [session.first_order(handle, i)["EFL"] for i in range(3)] == efls
    assert _state(session, handle) == before


def test_a_run_that_raises_tells_nothing_it_reached(session, monkeypatch):
    handle = _zoom(session)

    def explode(problem):
        raise RuntimeError("boom")

    _stub(monkeypatch, explode)
    answer = _run(session, handle, [RADIUS_1], default_merit=SPOT)
    assert answer["verdict"] == "fail"
    for row in answer["positions"]:
        assert row["efl_after"] is None
        assert row["merit_after"] is None
        assert row["gaps_after"] is None
        assert row["efl_before"] is not None


def test_the_warnings_of_a_kept_and_of_a_lost_run(session, monkeypatch):
    """Mutations: zoom_run left out; the warnings of a lost run from _make_zoom."""
    lens = _base()
    lens.updater.set_thickness(30.0, 7)
    lens.updater.update()
    handle = _put(session, lens)
    session.set_zoom(handle, _positions([(8.0, 17.0), (12.0, 14.0), (20.0, 5.0)]))
    _stub(monkeypatch, lambda problem: None)
    kept = _run(session, handle, [RADIUS_1], operands=[TRACK])
    assert kept["verdict"] == "pass", kept["why"]
    assert kept["warnings"][0] == ZOOM_RUN
    assert any(w.startswith("track_moves: mid: ") for w in kept["warnings"])
    assert not [w for w in kept["warnings"] if w.startswith(("zoom: ", "focal_"))]

    def worsen(problem):
        (var,) = problem.variables
        var.update(float(np.ravel(var.value)[0]) * 0.6)

    _stub(monkeypatch, worsen)
    lost = _run(session, handle, [RADIUS_1], default_merit=SPOT)
    assert lost["restored"] is True and "worse" in lost["why"], lost["why"]
    assert lost["warnings"][0] == ZOOM_RUN
    assert not [w for w in lost["warnings"] if w.startswith("track_moves")]


def test_the_warnings_of_a_position_name_it(session, monkeypatch):
    """Mutation: the warnings of the verify without the position's name."""
    handle = _zoom(session)
    real = opt.verify_system

    def warns(lens, system=None, at_least=None, beams=None):
        report = real(lens, system, at_least, beams)
        object.__setattr__(report, "warnings", ("vig",))
        return report

    monkeypatch.setattr(opt, "verify_system", warns)
    _stub(monkeypatch, lambda problem: None)
    answer = _run(session, handle, [RADIUS_1], operands=[TRACK])
    assert answer["verdict"] == "pass"
    assert [w for w in answer["warnings"] if w.endswith("vig")] == [
        "wide: vig",
        "mid: vig",
        "tele: vig",
    ]


# --- a flat curvature ------------------------------------------------------------


def test_a_curvature_that_ended_flat_has_no_conic_in_the_zoom(session, monkeypatch):
    """Mutation: the conic cleared on the lens of the run, not on the stored one."""
    lens = _base()
    lens.updater.set_conic(-1.0, 2)
    handle = _put(session, lens)
    session.set_zoom(handle, _positions())
    _stub(monkeypatch, lambda p: p.variables[0].variable.update_value(0.0))
    answer = _run(
        session,
        handle,
        [{"type": "reciprocal_radius", "surface": 2}],
        operands=[TRACK],
    )
    assert answer["verdict"] == "pass", answer["why"]
    geometry = session._get(handle).surfaces[2].geometry
    assert math.isinf(float(np.ravel(geometry.radius)[0]))
    assert float(np.ravel(geometry.k)[0]) == 0.0


# --- refusals --------------------------------------------------------------------


def _with_pickup(session, handle):
    session._get(handle).pickups.add(3, "radius", 6, scale=-1.0)


def _with_solve(session, handle):
    session._get(handle).solves.add("marginal_ray_height", 8, height=0.0)


def _operand(**extra):
    return {"name": "f2", "target": 50.0, **extra}


REFUSALS = {
    "floors bogus": ({"floors": "bogus"}, "bad_input", "floors must be"),
    "position -1": (
        {"variables": [{**GAP_2, "position": -1}]},
        "out_of_range",
        "variables[0].position",
    ),
    "position 3": (
        {"variables": [{**GAP_2, "position": 3}]},
        "out_of_range",
        "variables[0].position",
    ),
    "position true": (
        {"variables": [{**GAP_2, "position": True}]},
        "bad_input",
        "variables[0].position",
    ),
    "position text": (
        {"variables": [{**GAP_2, "position": "1"}]},
        "bad_input",
        "variables[0].position",
    ),
    "position on a shared surface": (
        {"variables": [{**RADIUS_1, "position": 0}]},
        "bad_input",
        "variables[0].position is only for a gap that moves; surface 1 is shared "
        "by all positions",
    ),
    "a shared gap": (
        {"variables": [{"type": "thickness", "surface": 3, "position": 0}]},
        "bad_input",
        "only for a gap that moves; surface 3",
    ),
    "a radius on a moving surface": (
        {"variables": [{"type": "radius", "surface": 2, "position": 0}]},
        "bad_input",
        "only for a gap that moves; surface 2",
    ),
    "a bad position on a shared surface": (
        {"variables": [{**RADIUS_1, "position": 9}]},
        "out_of_range",
        "variables[0].position",
    ),
    "a gap twice": (
        {"variables": [GAP_2, {**GAP_2, "position": 1}]},
        "bad_input",
        "variables[1] repeats the variable",
    ),
    "a gap twice the other way": (
        {"variables": [{**GAP_2, "position": 1}, GAP_2]},
        "bad_input",
        "variables[1] repeats the variable",
    ),
    "f1 without position": (
        {"operands": [{"name": "f1", "target": 50.0}]},
        "bad_input",
        "operands[0] must give position: each position of a zoom has its own focal "
        "length",
    ),
    "f2 position null": (
        {"operands": [_operand(position=None)]},
        "bad_input",
        "operands[0] must give position",
    ),
    "operand position 3": (
        {"operands": [_operand(position=3)]},
        "out_of_range",
        "operands[0].position",
    ),
    "operand position true": (
        {"operands": [_operand(position=True)]},
        "bad_input",
        "operands[0].position",
    ),
    "a row is checked as today": (
        {"operands": [{"name": "total_track", "target": 0.0, "bogus": 1}]},
        "bad_input",
        "'total_track' does not take bogus; it takes no inputs.",
    ),
    "70 operands": (
        {"operands": [{"name": "total_track", "target": 0.0}] * 70},
        "out_of_range",
        "70 operands over 3 positions make 210, more than 200",
    ),
    "a pickup": (
        {"setup": _with_pickup},
        "unsupported_system",
        "optimize of a zoom sets links of its own, and this lens has a pickup or a "
        "solve",
    ),
    "a solve": (
        {"setup": _with_solve},
        "unsupported_system",
        "this lens has a pickup or a solve",
    ),
}


@pytest.mark.parametrize("case", REFUSALS)
def test_a_refusal_leaves_lens_and_table(session, case):
    """Mutations: a refusal dropped; checks in another order."""
    arguments, code, words = REFUSALS[case]
    arguments = dict(arguments)
    handle = _zoom(session)
    setup = arguments.pop("setup", None)
    if setup is not None:
        setup(session, handle)
    before = _state(session, handle)
    variables = arguments.pop("variables", [RADIUS_1])
    arguments.setdefault("floors", None)
    arguments.setdefault("default_merit", SPOT)
    text = _refused(lambda: session.optimize(handle, variables, **arguments), code)
    assert words in text, text
    assert _state(session, handle) == before


def test_58_rows_that_spread_to_62_are_refused(session):
    """Mutation: the limit on the rows as given only."""
    lens = _base()
    for surface in (1, 2, 3, 4, 6, 7):
        lens.surfaces[surface].geometry = _even(
            lens.surfaces[surface].geometry, [0.0] * 9
        )
    lens.updater.update()
    handle = _put(session, lens)
    session.set_zoom(handle, _positions())
    rows = [
        {"type": "asphere_coeff", "surface": s, "coeff": c}
        for s in (1, 2, 3, 4, 6, 7)
        for c in range(1, 9)
    ]
    rows += [{"type": "radius", "surface": s} for s in (1, 2, 3, 4)]
    rows += [{"type": "conic", "surface": s} for s in (1, 2, 3, 4)]
    rows += [GAP_2, {**GAP_2, "surface": 4}]
    assert len(rows) == 58
    text = _refused(
        lambda: session.optimize(handle, rows, floors=None, default_merit=SPOT),
        "out_of_range",
    )
    assert "58 variables over 3 positions make 62, more than 60" in text


def test_a_folded_lens_is_refused_as_by_set_zoom(session, monkeypatch):
    handle = _zoom(session)
    before = _state(session, handle)
    monkeypatch.setattr(ses, "fold_note", lambda lens: "it is turned")
    text = _refused(
        lambda: session.optimize(handle, [RADIUS_1], floors=None, default_merit=SPOT),
        "unsupported_system",
    )
    assert "it is turned" in text and ses.FOLD_FIX in text
    assert _state(session, handle) == before


@pytest.mark.parametrize("value", [0, -1, "1", True])
def test_a_position_on_a_plain_lens_is_refused(session, value):
    """Mutation: position ignored on a plain lens."""
    handle = _put(session)
    before = _bytes(session._get(handle))
    for arguments, where in (
        ({"variables": [{**GAP_2, "position": value}]}, "variables[0]"),
        ({"operands": [{**TRACK, "position": value}]}, "operands[0]"),
    ):
        arguments.setdefault("variables", [RADIUS_1])
        arguments.setdefault("operands", [TRACK])
        text = _refused(
            lambda: session.optimize(handle, floors=None, **arguments), "bad_input"
        )
        assert f"{where} gives position, but this lens is no zoom" in text
    assert _bytes(session._get(handle)) == before


def test_a_position_of_null_counts_as_left_out(session):
    """Mutation: null taken as a position."""
    plain = _put(session)
    answer = _run(
        session,
        plain,
        [{**RADIUS_1, "position": None}],
        operands=[{**TRACK, "position": None}],
        maxiter=1,
    )
    assert "positions" not in answer
    zoom = _zoom(session)
    answer = _run(
        session,
        zoom,
        [{**RADIUS_1, "position": None}],
        operands=[{**TRACK, "position": None}],
        maxiter=1,
    )
    assert len(answer["positions"]) == 3


# --- watching --------------------------------------------------------------------


def test_stop_ends_a_zoom_run_and_steps_show_position_0(tmp_path, monkeypatch):
    """Mutations: no setup; a step with another position; no values."""
    session, viewer = _linked(tmp_path, on_event=_answer_with_stop)
    try:
        handle = _zoom(session)
        _await(viewer, "set_zoom")
        viewer.reset()
        token = CancelToken()
        monkeypatch.setattr(ses, "_new_cancel_token", lambda: token)
        reached = _stop_on_the_first_step(monkeypatch, token)
        answer = _run(session, handle, [RADIUS_1], default_merit=SPOT, maxiter=100000)
        assert reached == [True]
        assert answer["stop_reason"] == "cancelled"
        assert answer["verdict"] == "pass", answer["why"]
        events = _await(viewer, "optimize")
        (setup,) = _only(events, "setup")
        assert [v["position"] for v in setup["variables"]] == [None]
        assert [e["state"] for e in _only(events, "run")] == ["start", "check", "end"]
        (step,) = _only(events, "step")
        assert len(step["values"]) == 1 and step["zoom"]["names"] == list(NAMES)
        surfaces = step["optic"]["surface_group"]["surfaces"]
        assert surfaces[2]["thickness"] == pytest.approx(GAPS[0][0])
        assert surfaces[4]["thickness"] == pytest.approx(GAPS[0][1])
        assert step["merit"] < answer["merit_before"]
        assert step["merit"] > 1.5 * answer["positions"][0]["merit_after"]
        assert answer["merit_after"] == pytest.approx(step["merit"], rel=1e-9)
    finally:
        session.close()
        viewer.close()


# --- a plain lens ----------------------------------------------------------------


def test_a_plain_lens_is_optimized_as_before(session, monkeypatch):
    """Mutation: the weight-0 row added on a plain lens too."""
    handle = _put(session)
    seen = _capture(monkeypatch)
    answer = _run(session, handle, [RADIUS_1], default_merit=SPOT, maxiter=10)
    assert set(answer) == ANSWER_KEYS
    assert [o.operand_type for o in seen["problem"].operands.operands] == []
    assert len(seen["problem"].variables) == 1
    assert "positions" not in seen["kwargs"] and "after_run" not in seen["kwargs"]
    assert not [w for w in answer["warnings"] if w.startswith("zoom")]


# --- the texts -------------------------------------------------------------------


def test_the_texts_ask_for_one_f2_row_per_position():
    """Mutations: a sentence of the docstring or of the skill left out."""
    doc = " ".join(DesignSession.optimize.__doc__.split())
    assert (
        "Give each position an f2 row with its target. Without them the positions "
        "can run to one design; their gaps then end equal and the run is not kept."
    ) in doc
    assert (
        "Add one total_track row with a target and without a position too: it "
        "holds the same track at every position. Without it the image plane moves "
        "between them, and track_moves says so."
    ) in doc
    assert (
        "``dry_run`` works on a zoom too and takes about as long as one step of the "
        "run, because every variable is tried once."
    ) in doc
    assert "A radius, reciprocal_radius, conic, asphere_coeff or thickness" in doc
    assert "does not work on a zoom" not in doc
    assert (
        "A zoom's dry run: the keys of a dry run and ``positions``, one per position "
        "with ``index``, ``name``, ``efl_before``, ``merit_before`` and "
        "``gaps_before``."
    ) in doc
    assert (
        "in a kept run what set_zoom warns of, ``lateral_color``, ``quality_worse`` "
        "and ``focal_length``."
    ) in doc
    skill = Path(__file__).parents[2] / "skills" / "optiland-design" / "SKILL.md"
    (row,) = [
        line
        for line in skill.read_text(encoding="utf-8").splitlines()
        if "| `set_zoom` |" in line
    ]
    assert "`optimize` works on all positions at once" in row
    assert (
        "with one f2 row per position and one total_track row with a target for all"
    ) in row


# --- optimize_and_verify with positions and after_run ----------------------------


def _design_problem(lenses):
    problem = OptimizationProblem(batching=False)
    problem.add_variable(lenses[0], "radius", surface_number=1)
    for lens in lenses:
        problem.add_operand("total_track", target=0, input_data={"optic": lens})
    return problem


@pytest.mark.parametrize("positions", ["empty", "another first"])
def test_positions_must_start_with_the_lens(positions):
    """Mutation: the check left out."""
    first, second = _base(), _base()
    named = {} if positions == "empty" else {"a": second, "b": first}
    with pytest.raises(ValueError, match="positions"):
        opt.optimize_and_verify(_design_problem([first]), first, "dls", positions=named)


def test_after_run_on_a_plain_lens_is_asked_once_and_its_text_restores(monkeypatch):
    """Mutations: after_run called twice, or not at all; its text ignored."""
    lens = _base()
    problem = _design_problem([lens])
    _stub(monkeypatch, lambda p: p.variables[0].variable.update_value(90.0))
    before = lens.to_dict()
    calls = []

    def after():
        calls.append(float(np.ravel(lens.surfaces[1].geometry.radius)[0]))
        return "no good"

    outcome = opt.optimize_and_verify(problem, lens, "dls", after_run=after)
    assert calls == [90.0]
    assert outcome.verdict == "fail"
    assert outcome.why == "no good; restored"
    assert lens.to_dict() == before


def test_after_run_is_not_asked_when_the_optimizer_raised(monkeypatch):
    lens = _base()
    calls = []

    def explode(problem):
        raise RuntimeError("boom")

    _stub(monkeypatch, explode)
    outcome = opt.optimize_and_verify(
        _design_problem([lens]), lens, "dls", after_run=lambda: calls.append(1)
    )
    assert outcome.verdict == "fail" and calls == []


def test_the_reasons_come_in_order_and_a_restore_compares_every_position(
    monkeypatch,
):
    """Mutations: after_run judged before the merit; the snapshot of the first
    lens only.
    """
    lenses = [_base(), _base()]
    named = {"a": lenses[0], "b": lenses[1]}
    problem = _design_problem(lenses)
    _stub(monkeypatch, lambda p: p.variables[0].variable.update_value(90.0))
    first = opt.optimize_and_verify(
        problem, lenses[0], "dls", positions=named, after_run=lambda: "text"
    )
    assert first.why == "text; restored"

    def spoil(p):
        lenses[1].updater.set_conic(2.0, 3)

    _stub(monkeypatch, spoil)
    outcome = opt.optimize_and_verify(
        problem, lenses[0], "dls", positions=named, after_run=lambda: "text"
    )
    assert outcome.restore_incomplete
    assert "restore incomplete: b lens" in outcome.why


def test_a_worse_merit_comes_before_the_text_of_after_run(monkeypatch):
    """Mutation: after_run judged before the merit."""
    lens = _base()
    problem = OptimizationProblem(batching=False)
    problem.add_variable(lens, "radius", surface_number=1)
    problem.add_operand(
        "f2", target=float(lens.paraxial.f2()), input_data={"optic": lens}
    )
    _stub(monkeypatch, lambda p: p.variables[0].variable.update_value(90.0))
    outcome = opt.optimize_and_verify(problem, lens, "dls", after_run=lambda: "text")
    assert outcome.why.startswith("the merit got worse")


# --- what a person watching sees of a run on a zoom ------------------------------

CHECK = {"event": "run", "state": "check", "tool": "optimize", "stop_reason": None}
SPHERE_PLUS = [
    {"type": "radius", "surface": 1, "min": 20.0, "max": 300.0},
    {"type": "thickness", "surface": 2, "min": 1.0, "max": 40.0},
    {"type": "thickness", "surface": 4, "position": 1},
    {"type": "asphere_coeff", "surface": 6, "coeff": 1},
]
ZOOM_KEYS = {"index", "name", "positions", "names", "surfaces", "gaps"}


def _no_seq(event):
    return {key: value for key, value in event.items() if key != "seq"}


def _thickness(view, surface):
    return float(np.ravel(view.surfaces[surface].thickness)[0])


def _unthrottled(monkeypatch, session):
    monkeypatch.setattr(session._watch, "step_due", lambda: True)


def _asphere_zoom(session):
    handle = _put(session, _asphere_lens())
    _strict(session.set_zoom(handle, _positions()))
    return handle


def _steps_of_the_run(monkeypatch, viewer, before=None):
    """Record every observer step, and hold the run until the viewer has it."""
    seen = {}
    real = ses._StepObserver.on_step

    def on_step(self, state):
        if before is not None:
            before(self)
        real(self, state)
        problem = self._problem
        seen[self.iterations] = [
            float(np.ravel(v.variable.get_value())[0]) for v in problem.variables
        ]
        if self.iterations <= 2:
            viewer.wait_for(
                lambda events: (
                    any(
                        e["event"] == "step" and e["iter"] >= self.iterations
                        for e in events
                    )
                    or (before is not None and self.iterations == 1)
                ),
                timeout=TIMEOUT,
            )

    monkeypatch.setattr(ses._StepObserver, "on_step", on_step)
    return seen


def test_a_run_on_a_zoom_tells_the_window_its_variables_and_every_step(
    tmp_path, monkeypatch
):
    """Mutations: no setup; the positions; values off; gaps of position 0."""
    session, viewer = _linked(tmp_path)
    try:
        handle = _asphere_zoom(session)
        _await(viewer, "set_zoom")
        viewer.reset()
        _unthrottled(monkeypatch, session)
        captured = _capture(monkeypatch)
        gaps_at = {}
        real = ses._StepObserver.on_step

        def keep(self, state):
            views = captured["kwargs"]["positions"].values()
            gaps_at[self.iterations + 1] = [
                [_thickness(view, k) for k in (2, 4)] for view in views
            ]
            real(self, state)

        monkeypatch.setattr(ses._StepObserver, "on_step", keep)
        values_at = _steps_of_the_run(monkeypatch, viewer)
        answer = _run(session, handle, SPHERE_PLUS, default_merit=SPOT, maxiter=40)
        assert answer["verdict"] == "pass", answer["why"]
        events = _await(viewer, "optimize")
    finally:
        session.close()
        viewer.close()
    (setup,) = _only(events, "setup")
    assert setup["variables"] == [
        {
            "type": "radius",
            "surface_number": 1,
            "min_val": 20.0,
            "max_val": 300.0,
            "position": None,
        },
        *(
            {
                "type": "thickness",
                "surface_number": 2,
                "min_val": 1.0,
                "max_val": 40.0,
                "position": name,
            }
            for name in NAMES
        ),
        {"type": "thickness", "surface_number": 4, "position": "mid"},
        {
            "type": "asphere_coeff",
            "surface_number": 6,
            "coeff_number": 1,
            "position": None,
        },
    ]
    assert setup["start"] == pytest.approx([80.0, 8.0, 12.0, 20.0, 13.0, 1e-7])
    assert setup["operands"] == [] and setup["zoom"] is True
    assert setup["surfaces"] == 9 and setup["default_merit"]["kind"] == "spot"
    assert setup["merit"] == pytest.approx(answer["merit_before"])
    steps = _only(events, "step")
    assert len(steps) >= 2
    for step in steps:
        zoom = step["zoom"]
        assert set(zoom) == ZOOM_KEYS
        assert (zoom["index"], zoom["name"], zoom["positions"]) == (0, "wide", 3)
        assert zoom["names"] == list(NAMES) and zoom["surfaces"] == [2, 4]
        assert step["values"] == pytest.approx(values_at[step["iter"]])
        for row, expected in zip(zoom["gaps"], gaps_at[step["iter"]], strict=True):
            assert row == pytest.approx(expected)
        surfaces = step["optic"]["surface_group"]["surfaces"]
        assert zoom["gaps"][0] == [surfaces[2]["thickness"], surfaces[4]["thickness"]]
    assert steps[-1]["zoom"]["gaps"][0] != steps[-1]["zoom"]["gaps"][2]
    kept = [e for e in _only(events, "lens") if e["handle"] == handle]
    for row, expected in zip(
        steps[-1]["zoom"]["gaps"], kept[-1]["zoom"]["gaps"], strict=True
    ):
        assert row == pytest.approx(expected)


@pytest.mark.parametrize("how", ["raises", "nan"])
def test_a_step_whose_gaps_cannot_be_read_is_not_sent(tmp_path, monkeypatch, how):
    """Mutations: the step sent without zoom; the run ended by the reading."""

    class _Gap:
        @property
        def thickness(self):
            if how == "raises":
                raise RuntimeError("no gap")
            return float("nan")

    unwatched = DesignSession(tmp_path)
    other = _zoom(unwatched)
    wanted = _run(unwatched, other, [RADIUS_1, GAP_2], default_merit=SPOT, maxiter=20)
    unwatched.close()
    session, viewer = _linked(tmp_path)
    try:
        handle = _zoom(session)
        _await(viewer, "set_zoom")
        viewer.reset()
        _unthrottled(monkeypatch, session)
        kept = {}

        def spoil(observer):
            views = observer._views
            if observer.iterations == 0:
                kept["view"] = views[1]
                views[1] = SimpleNamespace(surfaces=[_Gap()] * 9)
            elif observer.iterations == 1:
                views[1] = kept["view"]

        _steps_of_the_run(monkeypatch, viewer, before=spoil)
        answer = _run(
            session, handle, [RADIUS_1, GAP_2], default_merit=SPOT, maxiter=20
        )
        events = _await(viewer, "optimize")
    finally:
        session.close()
        viewer.close()
    iterations = [step["iter"] for step in _only(events, "step")]
    assert 1 not in iterations and 2 in iterations
    assert all("zoom" in step for step in _only(events, "step"))
    assert answer["merit_after"] == pytest.approx(wanted["merit_after"], rel=1e-12)


@pytest.mark.parametrize("lens", ["plain", "zoom"])
@pytest.mark.parametrize("stopped", [False, True])
def test_the_window_is_told_that_the_result_is_being_checked(
    tmp_path, monkeypatch, lens, stopped
):
    """Mutations: no check; before the last step; after the end; twice."""
    session, viewer = _linked(tmp_path, on_event=_answer_with_stop if stopped else None)
    try:
        handle = _zoom(session) if lens == "zoom" else _put(session)
        viewer.reset()
        token = CancelToken()
        monkeypatch.setattr(ses, "_new_cancel_token", lambda: token)
        if stopped:
            _stop_on_the_first_step(monkeypatch, token)
        answer = _run(session, handle, [RADIUS_1], default_merit=SPOT, maxiter=15)
        assert (answer["stop_reason"] == "cancelled") is stopped
        events = _await(viewer, "optimize")
    finally:
        session.close()
        viewer.close()
    kinds = [e["event"] if e["event"] != "run" else e["state"] for e in events]
    told = [k for k in kinds if k in ("start", "setup", "step", "check", "end")]
    assert told[0] == "start" and told[1] == "setup" and "step" in told
    assert told[-2:] == ["check", "end"] and told.count("check") == 1
    (check,) = [e for e in _only(events, "run") if e["state"] == "check"]
    assert _no_seq(check) == CHECK


def test_a_check_that_cannot_be_sent_changes_nothing(tmp_path, monkeypatch):
    """Mutation: the publish of the check not guarded."""
    session, viewer = _linked(tmp_path)
    try:
        handle = _zoom(session)
        viewer.reset()
        real = session._watch.publish
        refused = []

        def publish(event):
            if event.get("state") == "check":
                refused.append(event)
                raise RuntimeError("the link broke")
            real(event)

        monkeypatch.setattr(session._watch, "publish", publish)
        answer = _run(session, handle, [RADIUS_1], default_merit=SPOT, maxiter=15)
        events = _await(viewer, "optimize")
    finally:
        session.close()
        viewer.close()
    assert refused and answer["verdict"] == "pass", answer["why"]
    assert [e["state"] for e in _only(events, "run")] == ["start", "end"]


def test_a_ramp_tells_of_no_check(tmp_path):
    """Mutation: check sent for the steps of a ramp."""
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        viewer.reset()
        _strict(
            session.ramp_aperture(
                handle,
                target=10.5,
                variables=[{"type": "radius", "surface": 1}],
                default_merit=SPOT,
                floors=None,
            )
        )
        events = _await(viewer, "ramp_aperture")
    finally:
        session.close()
        viewer.close()
    assert _only(events, "setup") and _only(events, "step")  # its steps optimize
    assert [e["state"] for e in _only(events, "run")] == ["start", "end"]


def test_a_plain_run_sends_the_keys_it_sent_before(tmp_path, monkeypatch):
    """Mutations: position or zoom on a plain run."""
    session, viewer = _linked(tmp_path)
    try:
        handle = _put(session)
        viewer.reset()
        _unthrottled(monkeypatch, session)
        _run(session, handle, [RADIUS_1], default_merit=SPOT, maxiter=15)
        events = _await(viewer, "optimize")
    finally:
        session.close()
        viewer.close()
    (setup,) = _only(events, "setup")
    assert set(_no_seq(setup)) == {
        "event",
        "handle",
        "variables",
        "operands",
        "start",
        "merit",
        "surfaces",
        "default_merit",
    }
    assert setup["variables"] == [{"type": "radius", "surface_number": 1}]
    steps = _only(events, "step")
    assert steps
    for step in steps:
        assert set(_no_seq(step)) == {
            "event",
            "handle",
            "iter",
            "merit",
            "optic",
            "values",
            "evals",
        }


def test_a_robust_zoom_runs_iterative_and_aims_at_every_position(
    session, monkeypatch
):
    """Shared variables only. The traces spent on aiming show that the slopes
    aim again: an aim solve traces from surface 1 to the stop only, so they are
    the traces at surface 1 less those at the image surface.

    Mutations: only position 0 is switched; only position 0 is put back; the
    slopes reuse the aim, from the start or from the second Jacobian on.
    """
    handle = _put(session)
    session._get(handle).ray_tracer.set_aiming("robust")
    _strict(session.set_zoom(handle, _positions(GAPS[:2], NAMES[:2])))

    views: list = []
    seen = {"jacobian": [], "after_run": [], "verify": []}
    # the traces of each jacobian call, and those outside of all
    traces = {"inside": None, "columns": [], "outside": {}}

    def modes():
        return [view.ray_tracer.ray_aiming_config["mode"] for view in views]

    real_oav = ses.optimize_and_verify

    def spy(problem, lens, optimizer, **kwargs):
        views[:] = kwargs["positions"].values()
        after = kwargs["after_run"]

        def after_run():
            seen["after_run"].append(modes())
            return after()

        kwargs["after_run"] = after_run
        return real_oav(problem, lens, optimizer, **kwargs)

    real_verify = opt.verify_system

    def verify(lens, **kwargs):
        seen["verify"].append(modes())
        return real_verify(lens, **kwargs)

    real_jacobian = FiniteDiffEvaluator.jacobian

    def jacobian(self, *args, **kwargs):
        seen["jacobian"].append(modes())
        traces["inside"] = {}
        traces["columns"].append(traces["inside"])
        try:
            return real_jacobian(self, *args, **kwargs)
        finally:
            traces["inside"] = None

    real_trace = Surface.trace

    def trace(self, *args, **kwargs):
        count = traces["outside" if traces["inside"] is None else "inside"]
        count[id(self)] = count.get(id(self), 0) + 1
        return real_trace(self, *args, **kwargs)

    def aiming(count, view):
        first, image = view.surfaces[1], view.surfaces[-1]
        return count.get(id(first), 0) - count.get(id(image), 0)

    monkeypatch.setattr(ses, "optimize_and_verify", spy)
    monkeypatch.setattr(opt, "verify_system", verify)
    monkeypatch.setattr(FiniteDiffEvaluator, "jacobian", jacobian)
    monkeypatch.setattr(Surface, "trace", trace)

    answer = _run(session, handle, [RADIUS_1], default_merit=SPOT, maxiter=6)

    assert answer["verdict"] == "pass", answer["why"]
    assert len(seen["jacobian"]) >= 2
    assert all(found == ["iterative"] * 2 for found in seen["jacobian"])
    assert seen["after_run"] == [["robust"] * 2]
    assert seen["verify"] == [["robust"] * 2] * 2
    assert all(aiming(traces["outside"], view) > 0 for view in views)
    assert all(aiming(call, view) > 0 for call in traces["columns"] for view in views)
