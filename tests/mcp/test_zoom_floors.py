"""Thickness floors when a zoom is optimized.

The lens is the three groups of test_zoom.py at three positions: glass gaps after
surfaces 1, 3 and 6, moving air gaps after 2 and 4, a shared air gap after 5. The
mutations these catch are named in each test.
"""

from __future__ import annotations

import copy
import dataclasses
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mcp")

from optiland.paraxial import Paraxial  # noqa: E402
from test_edge_floors import _surface_1, _under, _wide  # noqa: E402
from test_zoom import NAMES, _refused, _zoom  # noqa: E402
from test_zoom_optimize import (  # noqa: E402
    SPOT,
    TRACK,
    ZOOM_RUN,
    _capture,
    _run,
    _state,
    _stub,
    _views,
)

from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design import optimize as opt  # noqa: E402
from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.design import zoom as zoom_module  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

ZOOM_RUN_FLOORS = (
    "zoom_run: look at every position with verify_lens and evaluate. Tell the user."
)
RADIUS_1 = {"type": "radius", "surface": 1}
# every air gap, so no centre row of one is dropped
AIR = [{"type": "thickness", "surface": s} for s in (2, 4, 5)]
EDGE = {"min_edge_glass": 0.5}
INNER = range(1, 8)


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _num(value):
    return float(np.ravel(value)[0])


def _heights(lens, inner=INNER):
    return [_num(lens.surfaces[k].semi_aperture) for k in inner]


def _floor_rows(problem):
    """``(position, operand type, surface, min_val, weight)`` of the floor rows."""
    views = _views(problem)
    return [
        (
            views.index(row.input_data["optic"]),
            row.operand_type,
            row.input_data["surface_number"],
            row.min_val,
            row.weight,
        )
        for row in problem.operands.operands
        if row.operand_type in ("center_thickness", "edge_thickness")
    ]


def _floor_warnings(answer):
    return [w for w in answer["warnings"] if w.startswith("floor_")]


def _largest(session, handle):
    sizes = session._zoom_sizes(handle)[0]
    return [sizes[k] for k in INNER]


def _start_heights(monkeypatch, inner=INNER):
    """Record the beam heights of position 0's copy before a floor row is read."""
    seen = []
    real = ses._zoom_floor_groups

    def spy(problem, views, *args):
        seen.append(_heights(views[0], inner))
        return real(problem, views, *args)

    monkeypatch.setattr(ses, "_zoom_floor_groups", spy)
    return seen


def _judged_heights(monkeypatch):
    """Record the beam heights of position 0's copy when the floors are judged."""
    seen = []
    real = ses._floor_result_warnings

    def spy(groups, *args):
        seen.append(_heights(groups[0].lens))
        return real(groups, *args)

    monkeypatch.setattr(ses, "_floor_result_warnings", spy)
    return seen


def _outcomes(monkeypatch):
    seen = []
    real = ses.optimize_and_verify

    def spy(*args, **kwargs):
        seen.append(real(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(ses, "optimize_and_verify", spy)
    return seen


def _efls(session, handle):
    return [abs(session.first_order(handle, i)["EFL"]) for i in range(3)]


# --- the rows in the problem -----------------------------------------------------


def test_the_rows_of_a_moving_gap_stand_at_each_position_and_the_rest_once(
    session, monkeypatch
):
    """Mutations: every row at every position; moving gaps at position 0 only."""
    handle = _zoom(session)
    seen = _capture(monkeypatch)
    _stub(monkeypatch, lambda problem: None)
    variables = [{"type": "thickness", "surface": s} for s in range(1, 7)]
    _run(session, handle, variables, operands=[TRACK], floors="default")
    rows = [row[:3] for row in _floor_rows(seen["problem"])]
    once = [(0, "center_thickness", s) for s in (1, 3, 5, 6)]
    once += [(0, "edge_thickness", s) for s in (1, 3, 6)]
    each = [(i, "center_thickness", s) for i in range(3) for s in (2, 4)]
    assert sorted(rows) == sorted(once + each)


# --- the beam heights -------------------------------------------------------------


def test_position_0s_edges_are_read_at_the_largest_beam_of_all(session, monkeypatch):
    """Mutations: position 0 read at its own heights; the heights set after the
    caps.
    """
    handle = _zoom(session)
    largest = _largest(session, handle)
    assert all(
        a < b for a, b in zip(_heights(session._get(handle)), largest, strict=True)
    )
    seen = _start_heights(monkeypatch)
    _stub(monkeypatch, lambda problem: None)
    answer = _run(session, handle, [RADIUS_1], operands=[TRACK], floors=EDGE)
    assert seen == [pytest.approx(largest, rel=1e-12)]
    assert not [w for w in answer["warnings"] if w.startswith("floor_heights")]


def test_the_floors_of_a_paraxial_zoom_stand_at_the_largest_real_beam(
    session, monkeypatch
):
    """Mutations: the own size of a position in the largest; position 0's alone; a
    height past the module's own lens's inner surfaces left as it was.
    """
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    session.set_zoom(
        handle,
        [{"name": n, "gaps": {"5": g}} for n, g in zip(NAMES, (16.369, 14.0, 12.0))],
    )
    own, real = [], []
    for index in range(3):
        lens = session._position(handle, index)[0]
        colors = [float(w) for w in lens.wavelengths.get_wavelengths()]
        for mode, sizes in (("paraxial", own), ("robust", real)):
            aimed = copy.deepcopy(lens)
            aimed.ray_tracer.set_aiming(mode)
            with ses.numpy_backend():
                traces = design_verify._trace_all(aimed, colors, colors[1])
            sizes.append(traces.radii)
    largest = design_verify.largest_semi_diameters(real)
    inner = range(1, len(session._get(handle).surfaces) - 1)
    assert list(inner) == list(range(1, 12))
    assert design_verify.largest_semi_diameters(own)[6] > 1.02 * largest[6]
    assert [largest[k] for k in inner] != pytest.approx([real[0][k] for k in inner])

    answer = session.verify_lens(handle)
    assert answer["largest_semi_diameters"] == pytest.approx(
        {str(k): size for k, size in largest.items()}
    )
    seen = _start_heights(monkeypatch, inner)
    _run(session, handle, [RADIUS_1], operands=[TRACK], floors=EDGE, dry_run=True)
    assert seen == [pytest.approx([largest[k] for k in inner], rel=1e-9)]


STALE = (
    "floor_heights_stale: the beam was not traced at every position; edge floors "
    "use the paraxial beam heights of wide"
)


@pytest.mark.parametrize(
    "lost, refresh, said",
    [
        ("position", None, STALE),
        ("surface", None, STALE),
        (
            "position",
            "boom",
            "floor_heights_stale: boom; edge floors may use old beam heights",
        ),
    ],
    ids=["position", "surface", "refresh fails"],
)
def test_without_every_size_the_paraxial_heights_are_used(
    session, monkeypatch, lost, refresh, said
):
    """Mutations: the sizes of the other positions used; no paraxial refresh."""
    handle = _zoom(session)
    paraxial = _heights(session._get(handle))
    for k in INNER:  # old heights, which the refresh is to replace
        session._get(handle).surfaces[k].set_semi_aperture(3.0)
    real = design_verify.trace_beams

    def trace(lens):
        beams = real(lens)
        if lost == "surface":
            radii = {k: r for k, r in beams.radii.items() if k != 3}
            return dataclasses.replace(beams, radii=radii)
        return None if _num(lens.surfaces[2].thickness) == 12.0 else beams

    monkeypatch.setattr(ses.design_verify, "trace_beams", trace)
    if refresh is not None:
        monkeypatch.setattr(ses, "_refresh_semi_diameters", lambda lens: refresh)
    seen = _start_heights(monkeypatch)
    _stub(monkeypatch, lambda problem: None)
    answer = _run(session, handle, [RADIUS_1], operands=[TRACK], floors=EDGE)
    wanted = [3.0] * len(INNER) if refresh else paraxial
    assert seen == [pytest.approx(wanted, rel=1e-12)]
    assert [w for w in answer["warnings"] if w.startswith("floor_heights")] == [said]


def test_centre_floors_alone_trace_no_sizes(session, monkeypatch):
    """Mutation: the sizes traced whatever the floors are."""
    handle = _zoom(session)
    calls = []
    real = DesignSession._zoom_sizes

    def sizes(self, name):
        calls.append(name)
        return real(self, name)

    monkeypatch.setattr(DesignSession, "_zoom_sizes", sizes)
    _stub(monkeypatch, lambda problem: None)
    answer = _run(
        session, handle, [RADIUS_1], operands=[TRACK], floors={"min_center_air": 0.5}
    )
    assert answer["verdict"] == "pass", answer["why"]
    assert calls == []


@pytest.mark.parametrize("refreshed", [True, False], ids=["refresh", "refresh fails"])
def test_a_floor_height_never_reaches_the_stored_lens(session, monkeypatch, refreshed):
    """Mutation: _make_zoom gets the copy with the floor heights.

    It gets a copy without any height and derives its own; when it cannot, the
    stored lens has none.
    """
    handle = _zoom(session)
    before = _heights(session._get(handle))
    assert _largest(session, handle) != pytest.approx(before)
    handed = []
    real = ses._make_zoom

    def make(lens, positions):
        handed.append([lens.surfaces[k].semi_aperture for k in INNER])
        with monkeypatch.context() as patch:
            if not refreshed:
                patch.setattr(zoom_module, "refresh_paraxial", lambda lens, warns: None)
            return real(lens, positions)

    monkeypatch.setattr(ses, "_make_zoom", make)
    _stub(monkeypatch, lambda problem: None)
    answer = _run(session, handle, [RADIUS_1], operands=[TRACK], floors=EDGE)
    assert answer["verdict"] == "pass", answer["why"]
    assert handed == [[None] * len(INNER)]
    if refreshed:
        assert _heights(session._get(handle)) == pytest.approx(before, rel=1e-12)
    else:
        stored = session._get(handle)
        assert [stored.surfaces[k].semi_aperture for k in INNER] == [None] * len(INNER)


# --- the values -------------------------------------------------------------------


def _capped_run(session, monkeypatch, gaps):
    handle = _zoom(session, gaps)
    efls = _efls(session, handle)
    seen = _capture(monkeypatch)
    _stub(monkeypatch, lambda problem: None)
    answer = _run(session, handle, AIR, operands=[TRACK], floors="default")
    air = [
        row[3]
        for row in _floor_rows(seen["problem"])
        if row[1] == "center_thickness" and row[2] in (2, 4, 5)
    ]
    assert len(air) == 7
    return efls, answer["floors"]["min_center_air"], air


def test_the_smallest_moving_gap_of_any_position_caps_every_row(session, monkeypatch):
    """Mutation: each group capped for itself."""
    efls, applied, air = _capped_run(
        session, monkeypatch, ((8.0, 17.0), (12.0, 0.5), (20.0, 5.0))
    )
    full = ses._default_floors(min(efls))["min_center_air"]
    wanted = max(0.8 * 0.5, full / 3)
    assert wanted < 0.5 < full
    assert applied == pytest.approx(wanted, rel=1e-12)
    assert air == pytest.approx([wanted] * 7, rel=1e-12)


def test_a_gap_of_0_gives_the_full_share_of_the_smallest_focal_length(
    session, monkeypatch
):
    """Mutations: each group capped for itself; D from position 0's f2."""
    efls, applied, air = _capped_run(
        session, monkeypatch, ((20.0, 0.5), (8.0, 17.0), (12.0, 0.0))
    )
    assert efls[1] < efls[2] and efls[1] < efls[0]
    full = ses._default_floors(efls[1])["min_center_air"]
    assert applied == pytest.approx(full, rel=1e-12)
    assert air == pytest.approx([full] * 7, rel=1e-12)


def test_floor_start_of_the_default_floors_says_where_they_come_from(
    session, monkeypatch
):
    """Mutation: the floors of a zoom never taken as the default ones."""
    handle = _zoom(session, ((20.0, 0.5), (8.0, 17.0), (12.0, 0.0)))
    _stub(monkeypatch, lambda problem: None)
    answer = _run(session, handle, AIR, operands=[TRACK], floors="default")
    (start,) = [w for w in answer["warnings"] if w.startswith("floor_start:")]
    assert start.endswith(
        "They come from the focal length, not from you: give your own floors, or null."
    )


def test_the_full_share_goes_by_the_size_of_a_negative_focal_length(session):
    """Mutation: the smallest value taken, not the smallest size."""
    zoom = zoom_module.Zoom(tuple(NAMES), (), ())
    views = [
        SimpleNamespace(paraxial=SimpleNamespace(f2=lambda efl=efl: efl))
        for efl in (-50.0, -20.0, 30.0)
    ]
    full = session._zoom_default_floors(views, zoom)
    assert full == ses._default_floors(20.0) != ses._default_floors(50.0)


@pytest.mark.parametrize("f2", [float("inf"), float("nan"), 0.0])
def test_a_position_without_a_focal_length_is_refused_by_name(session, monkeypatch, f2):
    """Mutation: only position 0's f2 is checked."""
    handle = _zoom(session)
    before = _state(session, handle)
    real = Paraxial.f2

    def some(self):
        if _num(self.optic.surfaces[2].thickness) == 12.0:
            return np.array(f2)
        return real(self)

    monkeypatch.setattr(Paraxial, "f2", some)
    text = _refused(
        lambda: _run(session, handle, AIR, operands=[TRACK], floors="default"),
        "optic_refused",
    )
    assert "the default floors need a finite, non-zero focal length" in text
    assert " mm at mid." in text
    monkeypatch.undo()
    assert _state(session, handle) == before


def test_a_focal_length_that_raises_is_refused_by_name(session, monkeypatch):
    """Mutation: the _fail_as of _zoom_default_floors left out."""
    handle = _zoom(session)
    before = _state(session, handle)
    real = Paraxial.f2

    def some(self):
        if _num(self.optic.surfaces[2].thickness) == 12.0:
            raise RuntimeError("no focal length")
        return real(self)

    monkeypatch.setattr(Paraxial, "f2", some)
    text = _refused(
        lambda: _run(session, handle, AIR, operands=[TRACK], floors="default"),
        "optic_refused",
    )
    assert "the default floors need the lens's focal length at mid" in text
    monkeypatch.undo()
    assert _state(session, handle) == before


# --- the weight -------------------------------------------------------------------


@pytest.mark.parametrize("floors", ["default", {"min_center_air": 0.5}], ids=str)
@pytest.mark.parametrize(
    "merit, weight",
    [
        ({"kind": "spot", "weight": 2.0}, 2.0),
        ({"kind": "wavefront", "weight": 2.0}, 20.0),
        (None, 300.0),
    ],
    ids=["spot", "wavefront", "none"],
)
def test_the_weight_of_the_rows(session, monkeypatch, floors, merit, weight):
    """Mutation: the plain lens's rule for given floors."""
    handle = _zoom(session)
    seen = _capture(monkeypatch)
    _stub(monkeypatch, lambda problem: None)
    _run(
        session,
        handle,
        AIR,
        operands=[{**TRACK, "weight": 3.0}],
        default_merit=merit,
        floors=floors,
    )
    weights = {row[4] for row in _floor_rows(seen["problem"])}
    assert weights == {weight}


# --- a moving gap at one position -------------------------------------------------


def test_a_gap_free_at_one_position_is_dropped_and_judged_at_the_others(
    session, monkeypatch
):
    """Mutations: free_gaps over all positions; a variable without a position."""
    handle = _zoom(session)
    seen = _capture(monkeypatch)
    _stub(monkeypatch, lambda problem: None)
    variables = [{"type": "thickness", "surface": 4, "position": 1}]
    answer = _run(
        session, handle, variables, operands=[TRACK], floors={"min_center_air": 6.0}
    )
    assert [row[:3] for row in _floor_rows(seen["problem"])] == [
        (1, "center_thickness", 4)
    ]
    assert _floor_warnings(answer) == [
        "floor_violation: the gap after surface 5 is 1 mm, under its centre floor "
        "6 mm, and no variable can change it",
        "floor_violation: the gap after surface 4 at tele is 5 mm, under its centre "
        "floor 6 mm, and no variable can change it",
    ]


def test_a_variable_without_a_position_frees_the_gap_at_every_one(session, monkeypatch):
    """Mutation: a variable without a position frees position 0 only."""
    handle = _zoom(session)
    seen = _capture(monkeypatch)
    _stub(monkeypatch, lambda problem: None)
    variables = [{"type": "thickness", "surface": 4}]
    _run(session, handle, variables, operands=[TRACK], floors={"min_center_air": 6.0})
    assert [row[:3] for row in _floor_rows(seen["problem"])] == [
        (i, "center_thickness", 4) for i in range(3)
    ]


def test_a_moving_gap_of_0_is_judged(session, monkeypatch):
    """Mutation: the dummy rule for a group of a position."""
    handle = _zoom(session, ((8.0, 17.0), (12.0, 13.0), (20.0, 0.0)))
    _stub(monkeypatch, lambda problem: None)
    answer = _run(
        session,
        handle,
        [RADIUS_1],
        operands=[TRACK],
        floors={"min_center_air": 0.5},
    )
    assert _floor_warnings(answer) == [
        "floor_violation: the gap after surface 4 at tele is 0 mm, under its centre "
        "floor 0.5 mm, and no variable can change it"
    ]


# --- the warnings -----------------------------------------------------------------


def test_the_order_of_the_warnings(session, monkeypatch):
    """Mutations: another order; the floor rows in the quality."""
    handle = _zoom(session, ((8.0, 17.0), (12.0, 14.0), (20.0, 5.0)))
    track = _num(session._get(handle).total_track)
    real_trace = design_verify.trace_beams

    def trace(lens):
        return None if _num(lens.surfaces[2].thickness) == 12.0 else real_trace(lens)

    def refresh(lens):
        lens.surfaces[1].set_semi_aperture(90.0)  # no sag on a radius of 80

    real_verify = opt.verify_system

    def verify(lens, system=None, at_least=None, beams=None):
        report = real_verify(lens, system, at_least, beams)
        object.__setattr__(report, "warnings", ("vig",))
        return report

    monkeypatch.setattr(ses.design_verify, "trace_beams", trace)
    monkeypatch.setattr(ses, "_refresh_semi_diameters", refresh)
    monkeypatch.setattr(opt, "verify_system", verify)
    _stub(monkeypatch, lambda p: p.variables[1].variable.update_value(1.6))
    answer = _run(
        session,
        handle,
        [RADIUS_1, {"type": "thickness", "surface": 5}],
        operands=[
            {"name": "total_track", "target": track, "position": 0, "weight": 3},
            {
                "name": "rms_spot_size",
                "target": 0.0,
                "surface_number": -1,
                "Hx": 0,
                "Hy": 0,
                "num_rays": 3,
                "wavelength": 0.5876,
                "weight": 1e-3,
            },
            # zero at the start and in small units, so that any weight is taken:
            # it keeps the floor rows heavy
            {
                "name": "real_y_intercept",
                "target": 0.0,
                "surface_number": -1,
                "Hx": 0,
                "Hy": 0,
                "Px": 0,
                "Py": 0,
                "wavelength": 0.5876,
                "weight": 1000,
            },
        ],
        floors={"min_center_air": 1.5, "min_center_glass": 5.0, **EDGE},
    )
    assert answer["verdict"] == "pass", answer["why"]
    warns = answer["warnings"]
    heads = [w.split(":")[0] for w in warns]
    assert heads == [
        "zoom_run",
        "floor_heights_stale",
        "spot_rows",
        "spot_pattern",
        "floor_start",
        "floor_left_out",
        "floor_violation",
        "floor_violation",
        "floor_violation",
        "wide",
        "mid",
        "tele",
        "track_moves",
        "stop_size",
        "quality_worse",
        "focal_length",
    ]
    assert warns[0] == ZOOM_RUN_FLOORS
    assert warns[3].startswith("spot_pattern: operands [1] name no ray pattern")
    assert warns[4] == (
        "floor_start: 1 of 1 floors were broken at the start, worst the gap after "
        "surface 5: 1 mm against its centre floor of 1.5 mm. The optimizer may give "
        "up image quality for them. They are the floors you gave."
    )
    assert warns[5] == (
        "floor_left_out: no floor holds these edges in this run, because they have "
        "no value at the beam height used: after surface 1 (90 mm). verify_lens "
        "judges glass edges and the air between elements at the traced beam size."
    )
    assert answer["quality_before"] < 1e-3 < answer["quality_after"]
    assert answer["quality_after"] < 1e6 < answer["merit_before"]


def test_floor_start_and_violation_name_the_position(session, monkeypatch):
    """Mutations: the name left out; one floor_start per group."""
    handle = _zoom(session, ((8.0, 17.0), (12.0, 13.0), (20.0, 0.5)))
    _stub(monkeypatch, lambda problem: None)
    answer = _run(
        session, handle, AIR[1:], operands=[TRACK], floors={"min_center_air": 1.5}
    )
    # the shared gap after surface 5 is 1 mm, the one after surface 4 0.5 mm at tele
    assert _floor_warnings(answer) == [
        "floor_start: 2 of 4 floors were broken at the start, worst the gap after "
        "surface 4 at tele: 0.5 mm against its centre floor of 1.5 mm. The "
        "optimizer may give up image quality for them. They are the floors you gave.",
        "floor_violation: the gap after surface 5 is 1 mm, under its centre floor "
        "1.5 mm; run optimize again from here, or change the floor",
        "floor_violation: the gap after surface 4 at tele is 0.5 mm, under its "
        "centre floor 1.5 mm; run optimize again from here, or change the floor",
    ]


class _Unreadable:
    operand_type = "center_thickness"
    input_data = {"surface_number": 1}

    @property
    def value(self):
        raise RuntimeError("boom")


@pytest.mark.parametrize("at", ["", " at tele"])
def test_a_row_that_cannot_be_judged_names_the_position(session, at):
    """Mutation: the name left out of floor_check_failed."""
    lens = session._get(_zoom(session))
    group = ses._FloorRows(lens, [_Unreadable()], set(), set(), at)
    assert ses._floor_result_warnings([group]) == [
        f"floor_check_failed: the gap after surface 1{at}, centre floor: "
        "RuntimeError: boom"
    ]


# --- the run ----------------------------------------------------------------------


def test_a_glass_under_a_given_floor_ends_with_it_held(session):
    """Mutation: the floor rows taken off the problem."""
    handle = _zoom(session)
    answer = _run(
        session,
        handle,
        [RADIUS_1, {"type": "thickness", "surface": 3}],
        default_merit={"kind": "spot", "rings": 2, "arms": 3},
        floors={"min_center_glass": 3.0},
        maxiter=60,
    )
    assert answer["verdict"] == "pass", answer["why"]
    assert _num(session._get(handle).surfaces[3].thickness) >= 0.99 * 3.0
    assert not [w for w in _floor_warnings(answer) if "floor_violation" in w]


# a limit nothing reaches: the merit is the floor rows alone
LONG = {"name": "total_track", "max": 1000.0}
GLASS_3 = {"type": "thickness", "surface": 3}


def _longer(problem):
    """A longer second element: surface 1 further from the stop, a larger beam."""
    problem.variables[0].variable.update_value(12.0)


@pytest.mark.parametrize("way", ["kept", "check", "after_run"])
def test_the_heights_the_floors_are_judged_at(session, monkeypatch, way):
    """Mutation: sizes handed out on every way."""
    handle = _zoom(session)
    before = _state(session, handle)
    ended = []

    def change(problem):
        _longer(problem)
        problem.update_optics()
        views = _views(problem)
        beams = [design_verify.trace_beams(copy.deepcopy(v)) for v in views]
        sizes = design_verify.largest_semi_diameters(b.radii for b in beams)
        ended.append([sizes[k] for k in INNER])

    if way == "check":
        real = opt.verify_system

        def fails(lens, system=None, at_least=None, beams=None):
            report = real(lens, system, at_least, beams)
            object.__setattr__(report, "verdict", "fail")
            return report

        monkeypatch.setattr(opt, "verify_system", fails)
    elif way == "after_run":

        def refuses(*args):
            raise ValueError("[bad_input] no. Fix: none")

        monkeypatch.setattr(ses, "_make_zoom", refuses)
    start = _start_heights(monkeypatch)
    judged = _judged_heights(monkeypatch)
    outcomes = _outcomes(monkeypatch)
    _stub(monkeypatch, change)
    answer = _run(session, handle, [GLASS_3], operands=[LONG], floors=EDGE)
    assert ended[0][0] > 1.01 * start[0][0]
    (outcome,) = outcomes
    if way == "kept":
        assert answer["verdict"] == "pass", answer["why"]
        assert judged == [pytest.approx(ended[0], rel=1e-9)]
        assert isinstance(outcome.sizes, MappingProxyType)
        assert [outcome.sizes[k] for k in INNER] == pytest.approx(ended[0], rel=1e-9)
    else:
        assert answer["restored"] is True and answer["why"].endswith("; restored")
        assert judged == [pytest.approx(start[0], rel=1e-12)]
        assert outcome.sizes is None
        monkeypatch.undo()
        assert _state(session, handle) == before


def _overwrite(problem):
    """A run during which position 0's beam heights are replaced."""
    for k in INNER:
        _views(problem)[0].surfaces[k].set_semi_aperture(3.0)


def test_a_run_not_kept_is_judged_at_the_starts_heights_again(session, monkeypatch):
    """Mutation: the heights of the start are not set again."""
    handle = _zoom(session)

    def refuses(*args):
        raise ValueError("[bad_input] no. Fix: none")

    monkeypatch.setattr(ses, "_make_zoom", refuses)
    start = _start_heights(monkeypatch)
    judged = _judged_heights(monkeypatch)
    _stub(monkeypatch, _overwrite)
    answer = _run(session, handle, [GLASS_3], operands=[LONG], floors=EDGE)
    assert answer["restored"] is True, answer["why"]
    assert judged == [pytest.approx(start[0], rel=1e-12)]


def test_a_surface_without_a_size_keeps_the_height_of_the_start(session, monkeypatch):
    """Mutation: every surface is taken from the sizes of the check."""
    handle = _zoom(session)
    real = ses.optimize_and_verify
    sizes = {}

    def partial(*args, **kwargs):
        outcome = real(*args, **kwargs)
        sizes.update({k: r for k, r in outcome.sizes.items() if k != 3})
        return dataclasses.replace(outcome, sizes=sizes)

    monkeypatch.setattr(ses, "optimize_and_verify", partial)
    start = _start_heights(monkeypatch)
    judged = _judged_heights(monkeypatch)
    _stub(monkeypatch, _overwrite)
    answer = _run(session, handle, [GLASS_3], operands=[LONG], floors=EDGE)
    assert answer["verdict"] == "pass", answer["why"]
    wanted = [sizes.get(k, start[0][k - 1]) for k in INNER]
    assert judged == [pytest.approx(wanted, rel=1e-12)]


def test_a_plain_lens_hands_out_the_sizes_of_its_report(session, monkeypatch):
    """Mutations: no sizes of a plain lens; sizes of a run not kept."""
    handle = _zoom(session)
    session.set_zoom(handle, None)
    outcomes = _outcomes(monkeypatch)
    _stub(monkeypatch, lambda problem: None)
    answer = _run(session, handle, [RADIUS_1], operands=[TRACK], floors=EDGE)
    assert answer["verdict"] == "pass", answer["why"]
    report = design_verify.verify_system(session._get(handle))
    assert dict(outcomes[0].sizes) == pytest.approx(dict(report.semi_diameters))

    def longer(problem):
        problem.variables[0].update(problem.variables[0].value + 1.0)

    _stub(monkeypatch, longer)
    gap = [{"type": "thickness", "surface": 5}]
    answer = _run(session, handle, gap, operands=[TRACK], floors=EDGE)
    assert answer["restored"] is True, answer["why"]
    assert outcomes[1].sizes is None


# --- what is taken ----------------------------------------------------------------


def test_min_edge_air_is_refused_before_anything_is_built(session, monkeypatch):
    """Mutations: min_edge_air taken; refused after the lenses are built."""
    handle = _zoom(session)
    before = _state(session, handle)

    def built(*args):
        raise AssertionError("a position was built")

    monkeypatch.setattr(ses, "position_lens", built)
    text = _refused(
        lambda: session.optimize(
            handle,
            [RADIUS_1],
            default_merit=SPOT,
            floors={"min_center_air": 0.5, "min_edge_air": 0.1},
        ),
        "unsupported_system",
    )
    assert text == (
        "[unsupported_system] min_edge_air does not work on a zoom yet. Fix: leave "
        "it out and give min_center_air; the run is kept only when verify_lens finds "
        "no touching elements"
    )
    monkeypatch.undo()
    assert _state(session, handle) == before


def test_floors_and_null_answer_each_in_their_way(session, monkeypatch):
    """Mutations: the text of zoom_run not changed; min_edge_air null refused."""
    handle = _zoom(session)
    seen = _capture(monkeypatch)
    _stub(monkeypatch, lambda problem: None)
    plain = _run(session, handle, AIR, operands=[TRACK])
    assert plain["floors"] is None
    assert plain["warnings"][0] == ZOOM_RUN
    assert _floor_rows(seen["problem"]) == []
    given = {"min_center_air": 2.0, "min_edge_air": None}
    floored = _run(session, handle, AIR, operands=[TRACK], floors=given)
    assert floored["floors"] == {"min_center_air": 2.0}
    assert floored["warnings"][0] == ZOOM_RUN_FLOORS
    assert floored["quality_before"] == pytest.approx(plain["merit_before"], rel=1e-9)
    assert floored["merit_before"] > plain["merit_before"] + 1.0
    assert [p["name"] for p in floored["positions"]] == list(NAMES)
    assert sum(p["merit_before"] for p in floored["positions"]) == pytest.approx(
        floored["merit_before"], rel=1e-9
    )


# --- an incomplete restore, two groups of rows, a run not kept --------------------


def _end_as(monkeypatch, **changes):
    """Run the real optimizer, then overwrite fields of what it reports."""
    real = ses.optimize_and_verify

    def run(*args, **kwargs):
        return dataclasses.replace(real(*args, **kwargs), **changes)

    monkeypatch.setattr(ses, "optimize_and_verify", run)


def test_an_incomplete_restore_keeps_the_notes_of_the_rows_taken_off(
    session, monkeypatch
):
    """Mutations: the branch of the incomplete restore left out; the notes of
    one group put in place of those before.
    """
    handle = _zoom(session)
    _end_as(monkeypatch, verdict="fail", restore_incomplete=True)

    def judged(*args):
        raise AssertionError("a row was judged")

    monkeypatch.setattr(ses, "_floor_result_warnings", judged)
    _stub(monkeypatch, lambda problem: None)
    variables = [{"type": "thickness", "surface": 4, "position": 1}]
    answer = _run(
        session, handle, variables, operands=[TRACK], floors={"min_center_air": 6.0}
    )
    assert _floor_warnings(answer) == [
        "floor_violation: the gap after surface 5 is 1 mm, under its centre floor "
        "6 mm, and no variable can change it",
        "floor_violation: the gap after surface 4 at tele is 5 mm, under its centre "
        "floor 6 mm, and no variable can change it",
        "floor_check_failed: the floors of the lens under the handle were not "
        "checked (restore incomplete)",
    ]


def test_the_quality_is_the_merit_without_the_rows_of_every_group(
    session, monkeypatch
):
    """Mutation: the rows of the group of the gaps that stay taken off alone."""
    handle = _zoom(session)
    _stub(monkeypatch, lambda problem: None)
    plain = _run(session, handle, AIR, operands=[TRACK])
    # the gap after surface 4 is 5 mm at tele: its own row costs the merit
    floored = _run(
        session, handle, AIR, operands=[TRACK], floors={"min_center_air": 6.0}
    )
    assert floored["quality_before"] == pytest.approx(plain["merit_before"], rel=1e-9)


def test_a_run_not_kept_gets_no_quality_worse(session, monkeypatch):
    """Mutation: quality_worse without asking whether the run was kept."""
    handle = _zoom(session)

    def refuses(*args):
        raise ValueError("[bad_input] no. Fix: none")

    monkeypatch.setattr(ses, "_make_zoom", refuses)
    _stub(monkeypatch, _longer)
    track = _num(session._get(handle).total_track)
    answer = _run(
        session,
        handle,
        [GLASS_3],
        operands=[{"name": "total_track", "target": track, "position": 0}],
        floors=EDGE,
    )
    assert answer["restored"] is True, answer["why"]
    assert answer["quality_after"] > 1.5 * answer["quality_before"]
    assert answer["quality_after"] > 1.0
    assert not [w for w in answer["warnings"] if w.startswith("quality_worse")]


# --- an edge without a value is judged at the traced sizes ----------------------


def _wide_zoom(session):
    """The wide-angle lens of test_edge_floors, its front group moving."""
    handle = session._store(_wide())["handle"]
    session.set_zoom(
        handle,
        [{"name": n, "gaps": {"2": g}} for n, g in zip(NAMES, (20.0, 18.0, 22.0))],
    )
    return handle


def _verified_rim(session, handle):
    """The edge of the front element as verify_lens names it at every position."""
    found = set()
    for position in session.verify_lens(handle)["positions"]:
        (why,) = [
            c["why"] for c in position["checks"] if c["name"] == "edge_thickness_s1"
        ]
        assert "with a flat rim on surface 2" in why
        found.add(float(why.split()[2]))
    (edge,) = found
    return edge


@pytest.mark.parametrize("surface", [1, 4], ids=["free", "fixed"])
@pytest.mark.parametrize("share", [2.0, 0.995, 0.9], ids=["above", "close", "under"])
def test_a_kept_zoom_judges_an_edge_without_a_value(
    session, monkeypatch, surface, share
):
    """Mutations: not judged; the sizes of position 0 alone."""
    handle = _wide_zoom(session)
    edge = _verified_rim(session, handle)
    floor = edge / share
    _stub(monkeypatch, lambda problem: None)
    answer = _run(
        session,
        handle,
        [{"type": "thickness", "surface": surface}],
        operands=[LONG],
        floors={"min_edge_glass": floor},
    )
    assert answer["verdict"] == "pass", answer["why"]
    free = surface == 1
    expected = _under(edge, "(flat rim on surface 2)", floor)
    if free:
        expected = expected.replace(
            ", and no variable can change it",
            "; run optimize again from here, or change the floor",
        )
    named = share == 0.9 or (share == 0.995 and not free)
    assert _surface_1(answer) == ([expected] if named else [])


def test_a_zoom_put_back_is_judged_at_its_traced_sizes(session, monkeypatch):
    """Mutation: the semi-apertures of the lens put back taken."""
    handle = _wide_zoom(session)
    edge = _verified_rim(session, handle)
    traced = _largest_of(session, handle)

    def refuses(*args):
        raise ValueError("[bad_input] no. Fix: none")

    def missing(handle):
        return {}, ["wide"], [], []

    monkeypatch.setattr(ses, "_make_zoom", refuses)
    # the start takes the paraxial heights of position 0
    monkeypatch.setattr(session, "_zoom_sizes", missing)
    start = _start_heights(monkeypatch, (1, 2))
    _stub(monkeypatch, lambda problem: None)
    answer = _run(
        session,
        handle,
        [{"type": "thickness", "surface": 1}],
        operands=[LONG],
        floors={"min_edge_glass": edge / 0.9},
    )
    assert answer["restored"] is True, answer["why"]
    assert start[0] != pytest.approx(traced, rel=1e-2)
    assert _surface_1(answer) == [
        _under(edge, "(flat rim on surface 2)", edge / 0.9).replace(
            ", and no variable can change it",
            "; this is the lens from before the call",
        )
    ]


def _largest_of(session, handle):
    """The traced sizes of surfaces 1 and 2 over all positions."""
    sizes = design_verify.largest_semi_diameters(
        design_verify.traced_semi_diameters(session._position(handle, i)[0])[0]
        for i in range(3)
    )
    return [sizes[1], sizes[2]]
