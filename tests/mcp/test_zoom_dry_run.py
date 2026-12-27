"""optimize on a zoom lens: the dry run and the warnings of a kept run.

The lens is the three groups of test_zoom.py at three positions, with moving
gaps after surfaces 2 and 4. The mutations these catch are named in each test.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

pytest.importorskip("mcp")

from test_watch_events import _await, _linked, _settle  # noqa: E402
from test_zoom import NAMES, _positions, _put, _zoom  # noqa: E402
from test_zoom_optimize import (  # noqa: E402
    GAP_2,
    RADIUS_1,
    SPOT,
    TRACK,
    ZOOM_RUN,
    _asphere_lens,
    _capture,
    _run,
    _state,
    _stub,
    _views,
)

from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design import optimize as opt  # noqa: E402
from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

DRY_KEYS = {
    "handle",
    "ready",
    "failing_gate",
    "gates",
    "floors",
    "warnings",
    "readback",
    "positions",
    "merit_now",
}
DRY_POSITION_KEYS = ("index", "name", "efl_before", "merit_before", "gaps_before")
ZOOM_RUN_FLOORS = (
    "zoom_run: look at every position with verify_lens and evaluate. Tell the user."
)
WAVE = 0.5876


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _num(value):
    return float(np.ravel(value)[0])


def _gap(lens):
    """The gap after surface 2, which tells the positions apart."""
    return round(_num(lens.surfaces[2].thickness))


def _lens_at(session, handle, index):
    return session._position(handle, index)[0]


def _stop_on_1(session):
    handle = _put(session)
    session.set_surface(handle, 1, is_stop=True)
    session.set_zoom(handle, _positions())
    return handle


def _said(answer, head):
    return [w for w in answer["warnings"] if w.startswith(f"{head}:")]


# --- the dry run -------------------------------------------------------------------


def test_a_dry_run_tells_each_position_and_stores_nothing(session, monkeypatch):
    """Mutations: the result stored; the readings taken after the gates."""
    handle = _zoom(session)
    lens, table = session._get(handle), session._zooms[handle]
    before = _state(session, handle)
    order = []
    for name in ("_position_readings", "_opt_gates"):
        real = getattr(ses, name)

        def spy(*args, _real=real, _name=name):
            order.append(_name)
            return _real(*args)

        monkeypatch.setattr(ses, name, spy)
    kwargs = {"operands": [TRACK], "default_merit": SPOT, "floors": "default"}
    dry = _run(session, handle, [RADIUS_1, GAP_2], dry_run=True, **kwargs)
    assert order == ["_position_readings", "_opt_gates"]
    assert set(dry) == DRY_KEYS
    assert dry["ready"] is True and dry["failing_gate"] is None
    assert [g["status"] for g in dry["gates"]] == ["pass", "pass", "warn"]
    assert not _said(dry, "zoom_run")
    assert session._get(handle) is lens and session._zooms[handle] is table
    assert _state(session, handle) == before
    assert dry["readback"] == ses._state(lens)
    real = _run(session, handle, [RADIUS_1, GAP_2], maxiter=3, **kwargs)
    assert dry["floors"] == real["floors"]
    assert dry["positions"] == [
        {key: row[key] for key in DRY_POSITION_KEYS} for row in real["positions"]
    ]
    assert [row["name"] for row in dry["positions"]] == list(NAMES)
    assert all(row["merit_before"] > 0 for row in dry["positions"])


def test_a_dry_run_publishes_call_only(tmp_path):
    """Mutation: a lens or a run event of a dry run."""
    session, viewer = _linked(tmp_path)
    try:
        handle = _zoom(session)
        _await(viewer, "set_zoom")
        _settle(viewer)
        viewer.reset()
        session.optimize(
            handle,
            [RADIUS_1],
            [TRACK],
            floors={"min_edge_glass": 0.5},
            dry_run=True,
        )
        events = _await(viewer, "optimize")
        assert [(e["event"], e["ok"]) for e in events] == [("call", True)]
    finally:
        session.close()
        viewer.close()


# --- the gates ---------------------------------------------------------------------


def test_a_start_that_cannot_be_evaluated_is_a_gate(session):
    """Mutation: the start check of a real run made before the dry run."""
    handle = _zoom(session)
    # a ray far outside the pupil misses the first sphere
    lost = {
        "name": "real_y_intercept",
        "surface_number": -1,
        "Hx": 0,
        "Hy": 0,
        "Px": 0,
        "Py": 50,
        "wavelength": WAVE,
        "target": 0.0,
        "position": 2,
    }
    dry = _run(session, handle, [RADIUS_1], operands=[lost], dry_run=True)
    assert dry["ready"] is False and dry["failing_gate"] == "merit_finite"
    assert [g["gate"] for g in dry["gates"]] == ["merit_finite", "stop_free"]
    merits = [row["merit_before"] for row in dry["positions"]]
    assert merits == [0.0, 0.0, None]


def test_an_inert_moving_gap_is_named_with_its_position(session):
    """Mutations: no name; every variable named by its lens; every thickness
    named; ready taken from the first gate alone.
    """
    handle = _zoom(session)
    variables = [
        RADIUS_1,
        {"type": "thickness", "surface": 2, "position": 0},
        {"type": "thickness", "surface": 4, "position": 1},
        {"type": "thickness", "surface": 7},
        {"type": "conic", "surface": 2},
    ]
    row = {"name": "f2", "target": 50.0, "position": 2}
    dry = _run(session, handle, variables, operands=[row], dry_run=True)
    assert dry["ready"] is False
    assert dry["failing_gate"] == "variables_move_merit"
    assert dry["gates"][1]["detail"] == (
        "no effect on the merit (inert, or its finite-difference step breaks the "
        "trace): thickness on surface 2 at wide, thickness on surface 4 at mid, "
        "thickness on surface 7, conic on surface 2"
    )


def test_a_gap_beside_the_stop_moving_at_one_position_frees_it(session):
    """Mutation: the positions not handed to _stop_frozen."""
    handle = _zoom(session)
    freed = _run(
        session,
        handle,
        [{"type": "thickness", "surface": 4, "position": 1}],
        operands=[TRACK],
        dry_run=True,
    )
    assert freed["gates"][-1] == {"gate": "stop_free", "status": "pass", "detail": None}
    held = _run(session, handle, [RADIUS_1], operands=[TRACK], dry_run=True)
    assert held["gates"][-1]["status"] == "warn"


# --- the warnings of a dry run ------------------------------------------------------


def test_the_warnings_of_a_dry_run_come_in_order(session, monkeypatch):
    """Mutations: another order; the floor rows left out; no stop warning."""
    handle = _stop_on_1(session)
    session.set_zoom(handle, _positions([(8.0, 17.0), (12.0, 14.0), (20.0, 5.0)]))
    real_trace = design_verify.trace_beams

    def trace(lens):
        return None if _gap(lens) == 12 else real_trace(lens)

    def refresh(lens):
        lens.surfaces[1].set_semi_aperture(90.0)  # no sag on a radius of 80

    monkeypatch.setattr(ses.design_verify, "trace_beams", trace)
    monkeypatch.setattr(ses, "_refresh_semi_diameters", refresh)
    spot = {
        "name": "rms_spot_size",
        "target": 0.0,
        "surface_number": -1,
        "Hx": 0,
        "Hy": 0,
        "num_rays": 3,
        "wavelength": WAVE,
    }
    kwargs = {
        "operands": [spot],
        "floors": {
            "min_center_air": 1.5,
            "min_center_glass": 5.0,
            "min_edge_glass": 0.5,
        },
    }
    variables = [RADIUS_1, {"type": "thickness", "surface": 5}]
    dry = _run(session, handle, variables, dry_run=True, **kwargs)
    heads = [w.split(":")[0] for w in dry["warnings"]]
    assert heads == [
        "floor_heights_stale",
        "spot_rows",
        "spot_pattern",
        "floor_start",
        "floor_left_out",
        "floor_violation",
        "floor_violation",
        "floor_violation",
        "design rule",
    ]
    assert dry["warnings"][-1] == ses._STOP_ON_SURFACE_1_WARNING
    _stub(monkeypatch, lambda problem: None)
    real = _run(session, handle, variables, **kwargs)
    assert dry["floors"] == real["floors"] == kwargs["floors"]


# --- lateral color -------------------------------------------------------------------


def _fake_spreads(monkeypatch, after):
    """A spread of 1.234 um on radius 80, else ``after`` by the gap after surface 2."""

    def read(lens):
        if _num(lens.surfaces[1].geometry.radius) == 80.0:
            return 1.234
        return after[_gap(lens)]

    monkeypatch.setattr(ses, "chief_ray_color_spread", read)


def _radius(value):
    """A run that sets the radius of surface 1."""
    return lambda problem: problem.variables[0].variable.update_value(value)


def _color_part(session, handle, index, spread):
    lens = _lens_at(session, handle, index)
    airy = 1.22 * WAVE * abs(_num(lens.paraxial.FNO()))
    return (
        f"{NAMES[index]} from 1.23 to {spread:.3g} um, by "
        f"{(spread - 1.234) / airy:.2g} Airy radii"
    )


@pytest.mark.parametrize(
    "after, grown, these",
    [
        ({8: 10.56, 12: 1.234, 20: 20.0}, {0: 10.56, 2: 20.0}, "these positions"),
        ({8: 1.234, 12: 1.234, 20: 20.0}, {2: 20.0}, "this position"),
        ({8: 1.234, 12: 1.234, 20: 1.234}, {}, None),
    ],
    ids=["two", "one", "none"],
)
def test_lateral_color_is_one_line_over_the_positions(
    session, monkeypatch, after, grown, these
):
    """Mutations: position 0 only; the lens before taken from those of the run;
    the spreads written with .4g.
    """
    handle = _zoom(session)
    _fake_spreads(monkeypatch, after)
    _stub(monkeypatch, _radius(75.0))
    answer = _run(session, handle, [RADIUS_1], operands=[TRACK])
    assert answer["verdict"] == "pass", answer["why"]
    wanted = []
    if grown:
        parts = "; ".join(_color_part(session, handle, i, grown[i]) for i in grown)
        wanted = [
            "lateral_color: the largest color spread of the chief ray grew at "
            f"{these}: {parts}. To hold it, add lateral_color or rms_wavefront_all "
            "rows to the merit. Tell the user."
        ]
    assert _said(answer, "lateral_color") == wanted


def test_a_run_not_kept_says_neither(session, monkeypatch):
    """Mutation: the warnings of the rejected lens."""
    handle = _zoom(session)
    _fake_spreads(monkeypatch, {8: 10.0, 12: 10.0, 20: 10.0})
    _stub(monkeypatch, _radius(70.0))
    row = {"name": "f2", "target": _f2s(session, handle, 80.0)[0], "position": 0}
    answer = _run(session, handle, [RADIUS_1], operands=[row])
    assert answer["restored"] is True, answer["why"]
    assert not _said(answer, "lateral_color") + _said(answer, "focal_length")


# --- focal length ------------------------------------------------------------------


def _f2s(session, handle, radius):
    """The f2 of every position with that radius on surface 1."""
    out = []
    for i in range(3):
        lens = copy.deepcopy(_lens_at(session, handle, i))
        lens.updater.set_radius(radius, 1)
        lens.updater.update()
        out.append(_num(lens.paraxial.f2()))
    return out


MOVED = "focal_length: the focal length moved where no f1 or f2 row sets it: "
HOLD = "To hold a finite one, give it an f2 row; if the change is wanted, ignore this. "


@pytest.mark.parametrize("rows", [(0,), (0, 1, 2)], ids=["one row", "a row each"])
def test_the_positions_without_a_row_are_named(session, monkeypatch, rows):
    """Mutations: a row's position not asked; f1 not counted; a row of another
    name counted.
    """
    handle = _zoom(session)
    old = _f2s(session, handle, 80.0)
    new = _f2s(session, handle, 70.0)
    assert all(abs(b - a) > 0.01 * abs(a) for a, b in zip(old, new, strict=True))
    # position 2 is held by f1, which is -f2 in air
    operands = [
        {"name": "f1", "target": -new[i], "position": i}
        if i == 2
        else {"name": "f2", "target": new[i], "position": i}
        for i in rows
    ]
    if rows == (0,):  # a row that sets no focal length: mid is still named
        operands.append({"name": "total_track", "target": 0.0, "position": 1})
    _stub(monkeypatch, _radius(70.0))
    answer = _run(session, handle, [RADIUS_1], operands=operands)
    assert answer["verdict"] == "pass", answer["why"]
    wanted = []
    if rows == (0,):
        parts = "; ".join(
            f"{NAMES[i]} from {old[i]:.4g} to {new[i]:.4g} mm" for i in (1, 2)
        )
        wanted = [f"{MOVED}{parts}. {HOLD}Tell the user."]
    assert _said(answer, "focal_length") == wanted


def test_a_gap_alone_moves_the_focal_length_of_its_position(session, monkeypatch):
    """Mutation: the lens before built with the gaps after the run."""
    handle = _zoom(session)
    old = _num(_lens_at(session, handle, 1).paraxial.f2())

    def change(problem):
        (var,) = problem.variables
        var.update(_num(var.value) - 0.8)  # 8 mm less

    _stub(monkeypatch, change)
    answer = _run(session, handle, [{**GAP_2, "position": 1}], operands=[TRACK])
    assert answer["verdict"] == "pass", answer["why"]
    new = _num(_lens_at(session, handle, 1).paraxial.f2())
    assert abs(new - old) > 0.01 * abs(old)
    assert _said(answer, "focal_length") == [
        f"{MOVED}{NAMES[1]} from {old:.4g} to {new:.4g} mm. {HOLD}Tell the user."
    ]


AFOCAL = (float("inf"), 50.0, True)
NEAR = (-0.0, 60.0, True)


@pytest.mark.parametrize(
    "moves, said, hold",
    [
        (
            {8: AFOCAL, 20: NEAR},
            "wide from inf to 50 mm; tele from 0 to 60 mm",
            "",
        ),
        (
            {8: AFOCAL, 12: (40.0, 60.0, False), 20: NEAR},
            "wide from inf to 50 mm; mid from 40 to 60 mm; tele from 0 to 60 mm",
            HOLD,
        ),
        ({8: (float("inf"), -0.0, True)}, "wide from inf to 0 mm", ""),
    ],
    ids=["all afocal", "mixed", "minus zero after"],
)
def test_holding_is_not_asked_of_a_start_that_was_afocal(
    session, monkeypatch, moves, said, hold
):
    """Mutations: the afocal start not asked; one position decides for all; a
    minus zero written as it is.
    """
    handle = _zoom(session)
    monkeypatch.setattr(
        ses, "_focal_length_move", lambda start, kept: moves.get(_gap(kept))
    )
    _stub(monkeypatch, lambda problem: None)
    answer = _run(session, handle, [RADIUS_1], operands=[TRACK])
    assert _said(answer, "focal_length") == [f"{MOVED}{said}. {hold}Tell the user."]


@pytest.mark.parametrize(
    "raising", ["_focal_length_move", "_color_growth", "position_lens"]
)
def test_a_position_that_raises_is_left_out_alone(session, monkeypatch, raising):
    """Mutations: one guard for all positions; the guard around
    ``_focal_length_move`` alone.
    """
    handle = _zoom(session)
    ran = []
    build = ses.position_lens

    def raises(name, at_mid):
        if name == raising and at_mid:
            raise RuntimeError("boom")

    def move(start, kept):
        raises("_focal_length_move", _gap(kept) == 12)
        return 40.0, 50.0, False

    def color(start, kept):
        raises("_color_growth", _gap(kept) == 12)
        return None

    def position(lens, zoom, index):
        raises("position_lens", bool(ran) and index == 1)
        return build(lens, zoom, index)

    monkeypatch.setattr(ses, "_focal_length_move", move)
    monkeypatch.setattr(ses, "_color_growth", color)
    monkeypatch.setattr(ses, "position_lens", position)
    _stub(monkeypatch, lambda problem: ran.append(1))
    answer = _run(session, handle, [RADIUS_1], operands=[TRACK])
    assert answer["verdict"] == "pass", answer["why"]
    assert _said(answer, "focal_length") == [
        f"{MOVED}wide from 40 to 50 mm; tele from 40 to 50 mm. {HOLD}Tell the user."
    ]


# --- order and zoom_run --------------------------------------------------------------


@pytest.mark.parametrize(
    "floors, first",
    [({"min_center_air": 0.5}, ZOOM_RUN_FLOORS), (None, ZOOM_RUN)],
    ids=["floors", "null"],
)
def test_the_order_at_the_end_and_zoom_run(session, monkeypatch, floors, first):
    """Mutations: another order; the old sentence on lateral color."""
    handle = _zoom(session)
    _fake_spreads(monkeypatch, {8: 10.0, 12: 10.0, 20: 10.0})
    monkeypatch.setattr(ses, "_quality_worse_warning", lambda *a: "quality_worse: x")
    _stub(monkeypatch, _radius(70.0))
    answer = _run(session, handle, [RADIUS_1], operands=[TRACK], floors=floors)
    assert answer["verdict"] == "pass", answer["why"]
    heads = [w.split(":")[0] for w in answer["warnings"]]
    wanted = ["lateral_color", "quality_worse", "focal_length"]
    if floors is None:
        wanted.remove("quality_worse")
    assert heads[-len(wanted) :] == wanted
    assert answer["warnings"][0] == first


# --- what a run not kept and integer coefficients do ---------------------------------


def test_a_run_not_kept_carries_no_verify_warnings(session, monkeypatch):
    """Mutation: the warnings of the positions added before the verdict."""
    handle = _zoom(session)
    real = opt.verify_system

    def warns(lens, system=None, at_least=None, beams=None):
        report = real(lens, system, at_least, beams)
        object.__setattr__(report, "warnings", ("vig",))
        return report

    def refuses(*args):
        raise ValueError("[bad_input] no. Fix: none")

    monkeypatch.setattr(opt, "verify_system", warns)
    monkeypatch.setattr(ses, "_make_zoom", refuses)
    _stub(monkeypatch, lambda problem: None)
    answer = _run(session, handle, [RADIUS_1], operands=[TRACK])
    assert answer["restored"] is True, answer["why"]
    assert not [w for w in answer["warnings"] if w.endswith("vig")]


def test_integer_coefficients_of_a_zoom_end_as_floats(session, monkeypatch):
    """Mutations: the float list not made on the lens of the run; made on
    position 0 alone.
    """
    handle = _put(session, _asphere_lens())
    session.set_zoom(handle, _positions())
    session._get(handle).surfaces[6].geometry.coefficients = np.zeros(3, dtype=int)
    seen = _capture(monkeypatch)
    _stub(monkeypatch, _radius(1e-6))
    # coeff 2 is r^6, the third entry of the geometry's coefficients
    variable = {"type": "asphere_coeff", "surface": 6, "coeff": 2}
    answer = _run(session, handle, [variable], operands=[TRACK])
    assert answer["verdict"] == "pass", answer["why"]
    coefficients = session._get(handle).surfaces[6].geometry.coefficients
    assert coefficients[2] == pytest.approx(1e-6, rel=1e-9)
    views = _views(seen["problem"])
    assert len(views) == 3
    for view in views:
        own = view.surfaces[6].geometry.coefficients
        assert own[2] == pytest.approx(1e-6, rel=1e-9)


def test_a_lost_run_with_the_stop_on_surface_1_keeps_that_warning(session, monkeypatch):
    """Mutation: no stop warning on a run that is not kept."""
    handle = _stop_on_1(session)

    def refuses(*args):
        raise ValueError("[bad_input] no. Fix: none")

    monkeypatch.setattr(ses, "_make_zoom", refuses)
    _stub(monkeypatch, lambda problem: None)
    answer = _run(session, handle, [RADIUS_1], operands=[TRACK])
    assert answer["restored"] is True, answer["why"]
    assert ses._STOP_ON_SURFACE_1_WARNING in answer["warnings"]
