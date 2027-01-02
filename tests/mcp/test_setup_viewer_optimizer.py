"""``setup_viewer_optimizer``, the session's side.

The tool builds its problem with the code of ``optimize``, so the first tests
pin what that code gives ``optimize``, its dry run and ``ramp_aperture``.
"""

from __future__ import annotations

import asyncio
import copy
import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace

import optiland.backend as be
import pytest
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.optimization import CancelToken
from optiland.optimization.operand.operand import operand_registry
from optiland.samples.objectives import (
    CookeTriplet,
    ReverseTelephoto,
    WideAngle100FOV,
)
from optiland.samples.telescopes import HubbleTelescope

pytest.importorskip("mcp")

from test_floor_left_out import (  # noqa: E402
    F2,
    GIVEN,
    RIM_F2,
    RIM_THICK,
    THICK,
    _lens,
    _rim_lens,
)
from test_get_viewer_lens import (  # noqa: E402
    TIMEOUT,
    _Answering,
    _cancelled_after,
    _events,
    _wait_call,
    _wire,
    token,  # noqa: F401
)
from watchfake import FakeViewer  # noqa: E402

import optivibe_optiland.session as ses  # noqa: E402
from optivibe_optiland.server import create_server  # noqa: E402
from optivibe_optiland.session import CALL_TOKEN, DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

#: GIVEN with a centre floor the 5 mm front element of the rim lens breaks
BROKEN = {**GIVEN, "min_center_glass": 5.5}
DRY_KEYS = [
    "failing_gate",
    "floors",
    "gates",
    "handle",
    "merit_now",
    "readback",
    "ready",
    "warnings",
]
RUN_KEYS = [
    "budget_reached",
    "evaluations",
    "floors",
    "gain_pct",
    "handle",
    "iterations",
    "merit_after",
    "merit_before",
    "merit_now",
    "optimizer_message",
    "quality_after",
    "quality_before",
    "readback",
    "restored",
    "run_time_s",
    "second_pass",
    "stop_reason",
    "trail",
    "verdict",
    "warnings",
    "why",
]
RAMP_KEYS = [
    "aperture_type",
    "ceiling",
    "final_value",
    "handle",
    "reached_target",
    "readback",
    "run_time_s",
    "start_value",
    "steps",
    "stop_reason",
    "target",
    "trail",
    "warnings",
]


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _published(monkeypatch, session):
    """What the session hands to ``publish``, with or without a window.

    The steps are left out: their number depends on time.
    """
    events: list = []
    monkeypatch.setattr(session._watch, "publish", events.append)
    return lambda: [
        (e["event"], e.get("tool"), e.get("state"))
        for e in events
        if e["event"] != "step"
    ]


def _heads(result):
    return [w.split(":")[0] for w in result["warnings"]]


_SETUP = ("setup", None, None)


def _events_of_a_run(tool, *inside):
    return [
        ("lens", tool, None),  # which lens the run is on
        ("run", tool, "start"),
        *inside,
        ("run", tool, "end"),
        ("lens", tool, None),
        ("call", tool, None),
    ]


# -- what the shared build gives optimize, its dry run and a ramp --------------


@pytest.mark.parametrize(
    ("floors", "heads"),
    [
        (BROKEN, ["floor_start", "floor_left_out"]),
        ("default", ["floor_left_out"]),
        (None, []),
    ],
    ids=["a broken floor", "default", "null"],
)
def test_a_dry_run_answers_as_before(session, monkeypatch, floors, heads):
    events = _published(monkeypatch, session)
    handle = session._store(_rim_lens())["handle"]
    result = session.optimize(
        handle, RIM_THICK, RIM_F2, floors=floors, maxiter=5, dry_run=True
    )
    json.dumps(result, allow_nan=False)
    assert sorted(result) == DRY_KEYS and _heads(result) == heads
    assert [gate["gate"] for gate in result["gates"]] == [
        "merit_finite",
        "variables_move_merit",
        "stop_free",
    ]
    assert events() == [("call", "optimize", None)]


@pytest.mark.parametrize(
    ("floors", "heads"),
    [
        (BROKEN, ["floor_start", "floor_left_out", "stop_frozen", "edge_rim"]),
        # these two starts are at their optimum: no step is accepted
        ("default", ["floor_left_out", "no_step", "stop_frozen", "edge_rim"]),
        (None, ["no_step", "stop_frozen", "edge_rim"]),
    ],
    ids=["a broken floor", "default", "null"],
)
def test_a_run_answers_as_before(session, monkeypatch, floors, heads):
    events = _published(monkeypatch, session)
    handle = session._store(_rim_lens())["handle"]
    result = session.optimize(handle, RIM_THICK, RIM_F2, floors=floors, maxiter=5)
    json.dumps(result, allow_nan=False)
    assert sorted(result) == RUN_KEYS and _heads(result) == heads
    check = ("run", "optimize", "check")
    assert events() == _events_of_a_run("optimize", _SETUP, check)


@pytest.mark.parametrize(
    ("floors", "heads"),
    [
        (GIVEN, ["floor_left_out", "stop_frozen", "edge_rim"]),
        (BROKEN, ["floor_start", "floor_left_out", "stop_frozen", "edge_rim"]),
    ],
    ids=["holding", "broken"],
)
def test_a_ramp_says_the_left_out_edge_of_its_steps(
    session, monkeypatch, floors, heads
):
    """The edge is dropped in each step, where no ``floor_start`` is said."""
    events = _published(monkeypatch, session)
    handle = session._store(_rim_lens())["handle"]
    result = session.ramp_aperture(
        handle,
        3.6,
        RIM_THICK,
        RIM_F2,
        floors=floors,
        step=0.3,
        maxiter=5,
        max_seconds=300,
    )
    json.dumps(result, allow_nan=False)
    assert sorted(result) == RAMP_KEYS and _heads(result) == heads
    assert [row["outcome"] for row in result["steps"]] == ["accepted"] * 2
    assert events() == _events_of_a_run("ramp_aperture", _SETUP, _SETUP)  # per step


def test_a_ramp_of_one_step_says_the_broken_start_once(session):
    """The one step starts on the broken floors and must not say so again."""
    handle = session._store(_rim_lens())["handle"]
    result = session.ramp_aperture(
        handle,
        3.6,
        RIM_THICK,
        RIM_F2,
        floors=BROKEN,
        step=0.6,
        maxiter=5,
        max_seconds=300,
    )
    assert [row["outcome"] for row in result["steps"]] == ["accepted"]
    assert _heads(result).count("floor_start") == 1


def test_optimize_has_no_limit_of_500_rows(session, monkeypatch):
    held: list[int] = []
    real = ses.optimize_and_verify

    def run(problem, *args, **kwargs):
        held.append(len(problem.operands.operands))
        return real(problem, *args, **kwargs)

    monkeypatch.setattr(ses, "optimize_and_verify", run)
    # the run below holds fewer than 500 rows: the limit is set below them
    monkeypatch.setattr(ses, "_MAX_SETUP_ROWS", 100)
    handle = session._store(CookeTriplet())["handle"]
    rows = [{"name": "f2", "target": 50.0 + i / 1000} for i in range(200)]
    result = session.optimize(
        handle,
        [{"type": "radius", "surface": 1}],
        rows,
        default_merit={"kind": "spot", "rings": 6, "arms": 6},
        maxiter=3,
        max_seconds=100,
    )
    assert result["verdict"] == "pass" and len(held) == 1 and held[0] > 100


# -- the tool: a window that answers ------------------------------------------


def _done(number: int, **fields) -> dict:
    return {"cmd": "reply", "id": number, "ok": True, **fields}


@pytest.fixture
def window(tmp_path):
    """A session and a fake window that answers with ``answer(number, viewer)``."""
    made = []

    def _make(answer=lambda number, _viewer: _done(number)):
        fake = _Answering(tmp_path, answer)
        session = DesignSession(tmp_path)
        made.append((session, fake))
        return session, fake

    yield _make
    for session, fake in made:
        session.close()
        fake.viewer.close()


def _setup(session, lens=None, variables=THICK, operands=F2, floors=GIVEN, handle=None):
    if handle is None:
        lens = _lens(r3=50.0) if lens is None else lens
        handle = session._store(lens)["handle"]
    result = session.setup_viewer_optimizer(handle, variables, operands, floors)
    json.dumps(result, allow_nan=False)
    return result


def _sent(fake) -> dict:
    """The one request the window got."""
    (request,) = fake.requests
    assert request["what"] == "setup"
    return request


def _floor_rows(request, own: int) -> list[dict]:
    """The rows behind the caller's ``own`` rows."""
    return request["setup"]["operands"][own:]


def _surfaces(rows, kind="edge_thickness") -> list[int]:
    return [row["input_data"]["surface_number"] for row in rows if row["type"] == kind]


def _edges(result) -> list[str]:
    return [w for w in result["warnings"] if w.startswith("window_edges:")]


def _named(result) -> str:
    """The edges a ``window_edges`` warning names."""
    (warning,) = _edges(result)
    head, rest = warning.split("traced beam: ", 1)
    assert head.startswith("window_edges: Run in the window does not watch these")
    named, tail = rest.split(". Tell the user before they press Run.", 1)
    assert "call get_viewer_lens and verify_lens" in tail
    return named


def _refusal(call, code: str) -> str:
    with pytest.raises(ValueError) as info:
        call()
    text = str(info.value)
    assert text.startswith(f"[{code}] ") and " Fix: " in text, text
    return text


# -- what is sent -------------------------------------------------------------


def _colors(*wavelengths) -> Optic:
    """An asphere with whole-number terms, a flat face, the object at infinity."""
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        surface_type="even_asphere",
        radius=40.0,
        thickness=4.0,
        material="N-BK7",
        is_stop=True,
        coefficients=[0, 0],
    )
    lens.surfaces.add(index=2, radius=be.inf, thickness=75.0)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 5.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.fields.add(y=5.0)
    for number, value in enumerate(wavelengths):
        lens.wavelengths.add(value, is_primary=number == len(wavelengths) // 2)
    return lens


def _spot(field, wavelength, **goal) -> dict:
    return {
        "name": "rms_spot_size",
        "surface_number": -1,
        "Hx": 0.0,
        "Hy": field,
        "num_rays": 3,
        "wavelength": wavelength,
        "distribution": "hexapolar",
        **goal,
    }


def test_the_request_holds_the_rows_the_window_can_take(window):
    session, fake = window()
    handle = session._store(_colors(0.48, 0.55, 0.65))["handle"]
    stored = session._get(handle)
    before = _wire(stored)
    variables = [
        {"type": "radius", "surface": 1, "min": 20.0, "max": 80.0},
        {"type": "thickness", "surface": 2},
        {"type": "asphere_coeff", "surface": 1, "coeff": 1},
    ]
    operands = [
        _spot(0.0, "all", target=0.0, weight=8.0),
        _spot(1.0, "all", target=0.01, weight=3.0),
        _spot(1.0, "all", max=0.05, weight=2.0),
        _spot(0.0, 0.55, target=0.0),
        _spot(0.0, "primary", target=0.0, weight=1.5),
        {"name": "f2", "target": 77.0},
    ]

    result = _setup(
        session,
        handle=handle,
        variables=variables,
        operands=operands,
        floors="default",
    )

    assert session._get(handle) is stored and _wire(stored) == before
    request = _sent(fake)
    setup = request["setup"]
    assert set(setup) == {"variables", "operands", "surfaces"}
    assert setup["surfaces"] == 4
    assert setup["variables"] == [
        {"type": "radius", "surface_number": 1, "min_val": 20.0, "max_val": 80.0},
        {"type": "thickness", "surface_number": 2},
        {"type": "asphere_coeff", "surface_number": 1, "coeff_number": 1},
    ]
    own = setup["operands"][:12]
    assert [row["type"] for row in own] == ["rms_spot_size"] * 11 + ["f2"]
    colors = [0.48, 0.55, 0.65]
    assert [row["input_data"]["wavelength"] for row in own[:11]] == [
        *colors,
        *colors,
        *colors,
        0.55,
        0.55,  # "primary", by its number
    ]
    third = math.sqrt(3)
    assert [row["weight"] for row in own] == pytest.approx(
        [8 / third] * 3 + [3.0] * 3 + [2.0] * 3 + [1.0, 1.5, 1.0]
    )
    assert [row.get("target") for row in own[:6]] == [0.0] * 3 + [0.01] * 3
    assert [row.get("max_val") for row in own[6:9]] == [0.05] * 3
    floors = _floor_rows(request, 12)
    assert floors and {row["type"] for row in floors} <= {
        "edge_thickness",
        "center_thickness",
    }
    # the floors outweigh the heaviest row as it is sent
    weights = [row["weight"] for row in floors]
    assert weights == pytest.approx(
        [ses._FLOOR_WEIGHT_FACTOR * 8 / third] * len(floors)
    )
    assert all("optic" not in row["input_data"] for row in setup["operands"])
    # the lens sent is the stored one, its variables not moved by the gates
    expected = copy.deepcopy(stored)
    ses._float_coefficients(expected)
    assert request["optic"] == _wire(expected)
    terms = request["optic"]["surface_group"]["surfaces"][1]["geometry"]
    assert [type(value) for value in terms["coefficients"]] == [float, float]
    assert result["sent"] is True and result["failing_gate"] is None
    assert result["rows"] == {
        "variables": 3,
        "operands": len(setup["operands"]),
        "floors": len(floors),
        "split": 3,
    }
    assert set(result) == {
        "handle",
        "sent",
        "gates",
        "floors",
        "warnings",
        "failing_gate",
        "rows",
    }


def test_the_floors_counted_are_those_kept(window, monkeypatch):
    added: list[int] = []
    real = ses.OptimizationProblem.add_physical_constraints

    def spy(self, *args, **kwargs):
        rows = real(self, *args, **kwargs)
        added.append(len(rows))
        return rows

    monkeypatch.setattr(ses.OptimizationProblem, "add_physical_constraints", spy)
    session, fake = window()
    # no variable moves a centre with a radius: those floor rows are dropped
    result = _setup(
        session,
        lens=_colors(0.55),
        variables=[{"type": "radius", "surface": 1}],
        operands=[{"name": "f2", "target": 77.0}],
        floors="default",
    )
    assert result["rows"]["floors"] == len(_floor_rows(_sent(fake), 1))
    assert result["rows"]["floors"] < added[0]


def test_primary_is_sent_as_its_number(window):
    lens = _colors(0.48, 0.55, 0.65)
    lens.wavelengths.wavelengths[1].is_primary = False
    lens.wavelengths.wavelengths[2].is_primary = True
    session, fake = window()
    result = _setup(
        session,
        lens=lens,
        variables=[{"type": "thickness", "surface": 2}],
        operands=[{**RAY, "wavelength": "primary"}],
        floors=None,
    )
    assert result["sent"] is True
    (row,) = _sent(fake)["setup"]["operands"]
    assert row["input_data"]["wavelength"] == 0.65


def test_one_wavelength_keeps_the_weight(window):
    session, fake = window()
    result = _setup(
        session,
        lens=_colors(0.55),
        variables=[{"type": "thickness", "surface": 2}],
        operands=[_spot(0.0, "all", target=0.0, weight=8.0)],
        floors=None,
    )
    (row,) = _sent(fake)["setup"]["operands"]
    assert (row["input_data"]["wavelength"], row["weight"]) == (0.55, 8.0)
    assert result["rows"]["split"] == 0 and result["floors"] is None


# -- limits, refusals and gates -----------------------------------------------


def _split_rows(rows_of_all: int, others: int) -> list[dict]:
    spots = [_spot(0.0, "all", target=0.0, weight=1.0) for _ in range(rows_of_all)]
    return [*spots, *({"name": "f2", "target": 77.0} for _ in range(others))]


def test_200_rows_after_the_split_are_sent(window):
    session, fake = window()
    result = _setup(
        session,
        lens=_colors(0.48, 0.55, 0.65),
        # the radius moves the edges, so the floor rows stay
        variables=[{"type": "radius", "surface": 1}],
        operands=_split_rows(66, 2),
        floors="default",
    )
    assert result["sent"] is True and result["rows"]["operands"] > 200
    assert len(_sent(fake)["setup"]["operands"]) == result["rows"]["operands"]


@pytest.mark.parametrize(("rows_of_all", "others"), [(67, 0), (66, 3)])
def test_201_rows_after_the_split_are_refused(window, rows_of_all, others):
    session, fake = window()
    text = _refusal(
        lambda: _setup(
            session,
            lens=_colors(0.48, 0.55, 0.65),
            variables=[{"type": "thickness", "surface": 2}],
            operands=_split_rows(rows_of_all, others),
        ),
        "out_of_range",
    )
    assert "201 rows" in text and fake.requests == []


#: an operand of this session's own, which the window does not know
OURS = {
    "name": "lateral_color",
    "Hx": 0.0,
    "Hy": 1.0,
    "wavelength": 0.65,
    "axis": "y",
    "target": 0.0,
}
RAY = {
    "name": "real_y_intercept",
    "surface_number": -1,
    "Hx": 0.0,
    "Hy": 0.0,
    "Px": 0.0,
    "Py": 1.0,
    "wavelength": "all",
    "target": 0.0,
}


@pytest.mark.parametrize(
    ("row", "says"),
    [
        (OURS, "rms_spot_size rows at the fields, f2"),
        (_spot(0.0, True, target=0.0), "one wavelength of the lens per row"),
        (_spot(0.0, 0, target=0.0), "one wavelength of the lens per row"),
        (_spot(0.0, -0.5, target=0.0), "one wavelength of the lens per row"),
        (_spot(0.0, math.nan, target=0.0), "one wavelength of the lens per row"),
        (_spot(0.0, ["all"], target=0.0), "one wavelength of the lens per row"),
        (RAY, "only an rms_spot_size row takes 'all'"),
    ],
    ids=["ours", "true", "zero", "negative", "nan", "a list", "all elsewhere"],
)
def test_a_row_the_window_cannot_hold_is_refused(window, row, says):
    session, fake = window()
    text = _refusal(
        lambda: _setup(session, operands=[*F2, row]),
        "bad_input",
    )
    assert says in text and "operands[1]" in text and fake.requests == []


def test_a_zoom_is_refused(window):
    session, fake = window()
    handle = session._store(_lens(r3=50.0))["handle"]
    session.set_zoom(
        handle,
        [{"name": "near", "gaps": {"2": 25.0}}, {"name": "far", "gaps": {"2": 30.0}}],
    )
    text = _refusal(lambda: _setup(session, handle=handle), "unsupported_system")
    assert "set_zoom" in text and "plain lens" in text and fake.requests == []


def test_a_failing_gate_sends_nothing(window):
    session, fake = window()
    # the thickness of the second element does not move the first one's centre
    result = _setup(
        session,
        variables=[{"type": "thickness", "surface": 3}],
        operands=[{"name": "center_thickness", "surface_number": 1, "target": 5.0}],
        floors=None,
    )
    assert fake.requests == []
    assert set(result) == {
        "handle",
        "sent",
        "gates",
        "floors",
        "warnings",
        "failing_gate",
        "rows",
    }
    assert result["sent"] is False
    assert result["failing_gate"] == "variables_move_merit"
    assert [gate["status"] for gate in result["gates"]][:2] == ["pass", "fail"]
    assert result["floors"] is None
    assert result["rows"] == {"variables": 1, "operands": 1, "floors": 0, "split": 0}


def test_the_spot_rows_advice_is_left_out(window):
    session, fake = window()
    handle = session._store(_colors(0.55))["handle"]
    variables = [{"type": "thickness", "surface": 2}]
    operands = [_spot(0.0, 0.55, target=0.0)]
    dry = session.optimize(handle, variables, operands, floors=None, dry_run=True)
    assert "spot_rows" in _heads(dry)
    result = _setup(
        session, handle=handle, variables=variables, operands=operands, floors=None
    )
    assert "spot_rows" not in _heads(result) and result["sent"] is True


# -- what the window answers --------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "code", "says"),
    [
        ({"ok": False, "why": "busy"}, "viewer_busy", "close the dialog"),
        ({"ok": False, "why": "pending"}, "viewer_busy", "press Apply or Discard"),
        ({"ok": False, "why": "edited"}, "viewer_edited", "call get_viewer_lens"),
        (
            {"ok": False, "why": "refused", "reason": "no room"},
            "viewer_failed",
            "refused the setup: no room.",
        ),
        (
            {"ok": False, "why": "failed"},
            "viewer_failed",
            "could not take the setup",
        ),
        ({"ok": False}, "viewer_failed", "could not take the setup"),
        ({"ok": "yes"}, "viewer_failed", "could not take the setup"),
    ],
    ids=["busy", "pending", "edited", "refused", "failed", "no why", "bad ok"],
)
def test_each_answer_of_the_window(window, reply, code, says):
    session, _ = window(lambda number, _v: {"cmd": "reply", "id": number, **reply})
    text = _refusal(lambda: _setup(session), code)
    assert says in text
    if code == "viewer_failed":
        assert "could not be set up in the window, and why" in text


@pytest.mark.parametrize(
    ("reason", "kept"),
    [
        (None, "the window gave no reason"),
        (5, "the window gave no reason"),
        ("", "the window gave no reason"),
        ("\x07\n\t", "the window gave no reason"),
        ("x\x1b[31my", "x[31my"),
        ("a" * 200 + "b" * 100, "a" * 200),
    ],
    ids=["missing", "no text", "empty", "control only", "control", "too long"],
)
def test_the_reason_of_a_refusal(window, reason, kept):
    fields = {"ok": False, "why": "refused"}
    if reason is not None:
        fields["reason"] = reason
    session, _ = window(lambda number, _v: {"cmd": "reply", "id": number, **fields})
    text = _refusal(lambda: _setup(session), "viewer_failed")
    assert f"refused the setup: {kept}." in text


def test_no_window_is_refused(tmp_path):
    session = DesignSession(tmp_path)
    try:
        _refusal(lambda: _setup(session), "no_viewer")
    finally:
        session.close()


def test_a_window_lost_while_waiting_is_refused(window, monkeypatch):
    monkeypatch.setattr(ses, "VIEWER_REPLY_TIMEOUT", 300.0)
    session, _ = window(lambda _n, viewer: viewer.close())
    _refusal(lambda: _setup(session), "no_viewer")


def test_a_silent_window_is_refused(window, monkeypatch):
    monkeypatch.setattr(ses, "VIEWER_REPLY_TIMEOUT", 0.5)
    session, _ = window(lambda _n, _v: None)
    _refusal(lambda: _setup(session), "viewer_no_answer")


def test_a_cancel_ends_the_wait(window, monkeypatch):
    monkeypatch.setattr(ses, "VIEWER_REPLY_TIMEOUT", 300.0)
    cancel = CancelToken()
    session, fake = window(lambda _n, _v: cancel.cancel())  # never answers
    errors: list[BaseException] = []
    ended = threading.Event()

    def work() -> None:
        CALL_TOKEN.set(cancel)
        try:
            _setup(session)
        except BaseException as exc:  # noqa: BLE001 - asserted below
            errors.append(exc)
        ended.set()

    threading.Thread(target=work, daemon=True).start()
    prompt = ended.wait(TIMEOUT)
    fake.viewer.close()
    assert prompt, "the wait went on towards the 300 s reply timeout"
    assert str(errors[0]).startswith("[cancelled] ")


def test_an_answer_counts_when_the_cancel_comes_after_it(
    window,
    token,  # noqa: F811
    monkeypatch,
):
    session, fake = window()
    _cancelled_after(monkeypatch, session._watch, "request", token)
    assert _setup(session)["sent"] is True
    assert token.cancelled and len(fake.requests) == 1


def test_a_cancel_before_the_request_sends_nothing(
    window,
    token,  # noqa: F811
    monkeypatch,
):
    session, fake = window()
    _cancelled_after(monkeypatch, ses, "_opt_gates", token)
    _refusal(lambda: _setup(session), "cancelled")
    token.reset()
    session.status()
    _wait_call(fake.viewer, "status")
    assert fake.requests == []


# -- a window that opens around the call ---------------------------------------


def test_a_window_opened_just_before_keeps_its_lens(window, tmp_path):
    session, first = window()
    handle = session._store(_lens(r3=50.0))["handle"]
    session.copy_lens(handle)  # a lens a new window would be greeted with
    _wait_call(first.viewer, "copy_lens")
    first.viewer.close()
    later = _Answering(tmp_path, lambda number, _v: _done(number))
    try:
        _setup(session, handle=handle)
        _wait_call(later.viewer, "setup_viewer_optimizer")
        assert _events(later.viewer, "lens") == []
        assert len(later.requests) == 1
    finally:
        session.close()
        later.viewer.close()


def test_a_window_opened_afterwards_is_greeted_as_before(window, tmp_path):
    session, first = window()
    handle = session._store(_lens(r3=50.0))["handle"]
    copied = session.copy_lens(handle)["handle"]
    _setup(session, handle=handle)
    first.viewer.close()
    later = FakeViewer(tmp_path)
    try:
        session.status()
        _wait_call(later, "status")
        assert [e["handle"] for e in _events(later, "lens")] == [copied]
        assert _events(later, "request") == []
    finally:
        session.close()
        later.close()


# -- the texts ----------------------------------------------------------------


def test_the_texts_say_when_to_use_the_tool(tmp_path):
    tools = asyncio.run(create_server(tmp_path).list_tools())
    (tool,) = [t for t in tools if t.name == "setup_viewer_optimizer"]
    text = " ".join(tool.description.split())
    for words in (
        "never on your own account",
        "replaces what their Optimization panel shows",
        "Nothing is run",
        "presses Run, and Apply when the run did not converge",
        "then call get_viewer_lens",
        '"distribution": "uniform", "num_rays": 12',
        "Run can then lower the merit and enlarge the spot",
    ):
        assert words in text, words
    root = Path(__file__).parents[2]
    skill = (root / "skills/optiland-design/SKILL.md").read_text(encoding="utf-8")
    section = skill.split("## The person wants to optimize by hand")[1]
    section = " ".join(section.split("\n## ")[0].split())
    for words in (
        "Only when the person asks",
        "`get_viewer_lens` first",
        "Damped Least Squares",
        "`window_edges`",
        "before they press Run",
        "Do not have them lower the number of iterations",
        "`verify_lens`",
        "lateral color",
        '`"distribution": "uniform", "num_rays": 12`',
        "`evaluate`'s `rms_spot_um` before and after",
        "tell the person when the spot grew although the merit fell",
    ):
        assert words in section, words


# -- what the window will read at an edge -------------------------------------


@pytest.fixture
def readings(monkeypatch):
    """Give ``edge_thickness`` a value of its own on the copy and in the window.

    ``readings[surface] = (on the run's copy, in the window)``; "real" leaves
    Optiland's own reading, "raises" raises. The copy is the lens the run's
    build turned to float coefficients, every other lens is the window's.
    """
    table: dict[int, tuple] = {}
    copies: list = []
    real_float = ses._float_coefficients

    def note(lens):
        copies.append(lens)
        real_float(lens)

    monkeypatch.setattr(ses, "_float_coefficients", note)
    real_get = operand_registry.get

    def get(name):
        metric = real_get(name)
        if name != "edge_thickness":
            return metric

        def read(optic, surface_number):
            if surface_number not in table:
                return metric(optic, surface_number)
            here = any(optic is lens for lens in copies)
            value = table[surface_number][0 if here else 1]
            if value == "real":
                return metric(optic, surface_number)
            if value == "raises":
                raise RuntimeError("no value")
            return value

        return read

    monkeypatch.setattr(operand_registry, "get", get)
    table_and_copies = SimpleNamespace(table=table, copies=copies)
    return table_and_copies


#: GIVEN's edge floor is 0.5 mm
@pytest.mark.parametrize(
    ("copy_reads", "window_reads", "kept"),
    [
        (1.0, 0.1, False),
        (0.1, 0.1, True),
        (1.0, math.nan, False),
        (1.0, "raises", False),
        (1.0, 0.5 - 5e-10, True),
        (1.0, 0.5 - 1e-8, False),
        ("raises", 0.1, False),
    ],
    ids=[
        "broken in the window only",
        "broken at both",
        "no value",
        "raises",
        "within the slack",
        "past the slack",
        "the copy cannot be read",
    ],
)
def test_an_edge_floor_is_judged_as_the_window_reads_it(
    window, readings, copy_reads, window_reads, kept
):
    readings.table[1] = (copy_reads, window_reads)
    session, fake = window()
    result = _setup(session)
    assert result["sent"] is True, result["gates"]
    edges = _surfaces(_floor_rows(_sent(fake), 1))
    assert edges == ([1, 3] if kept else [3])
    if kept:
        assert _edges(result) == []
    else:
        assert _named(result) == "after surface 1 (floor 0.5 mm)"
    assert result["rows"]["floors"] == len(_floor_rows(_sent(fake), 1))


def test_floors_left_out_are_named_in_row_order(window, readings):
    # the paraxial beam heights cannot be worked out: no edge can be read
    readings.table.update({1: (1.0, "raises"), 3: (1.0, "raises")})
    session, fake = window()
    result = _setup(session, operands=[*F2, *CENTRE_ROW])
    assert _named(result) == (
        "after surface 1 (floor 0.5 mm), after surface 3 (floor 0.5 mm)"
    )
    sent = _sent(fake)["setup"]["operands"]
    assert [row["type"] for row in sent[:2]] == ["f2", "center_thickness"]
    assert _surfaces(sent) == []
    assert "center_thickness" in [row["type"] for row in sent[2:]]


CENTRE_ROW = [{"name": "center_thickness", "surface_number": 1, "target": 8.0}]


def test_a_floor_without_a_value_in_the_window_is_left_out(window):
    # _lens(): the face after surface 3 ends inside the paraxial beam
    session, fake = window()
    result = _setup(session, lens=_lens())
    assert _named(result) == "after surface 3 (floor 0.5 mm)"
    assert _surfaces(_floor_rows(_sent(fake), 1)) == [1]


def test_a_lens_with_a_flat_face_keeps_its_good_floors(window):
    """The wire has infinity as text; the check reads it as the window does."""
    lens = _lens(r3=50.0)
    lens.updater.set_radius(be.inf, 2)
    session, fake = window()
    result = _setup(session, lens=lens)
    assert _edges(result) == [] and result["sent"] is True
    request = _sent(fake)
    assert request["optic"]["surface_group"]["surfaces"][0]["thickness"] == "Infinity"
    assert _surfaces(_floor_rows(request, 1)) == [1, 3]


def test_a_mirror_lens_keeps_its_good_floors(window):
    """Rebuilt from the wire's texts, Optiland finds no edge of these mirrors."""
    lens = HubbleTelescope()
    focal = float(be.to_numpy(lens.paraxial.f2()).ravel()[0])
    session, fake = window()
    result = _setup(
        session,
        lens=lens,
        variables=[{"type": "radius", "surface": 2}],
        operands=[{"name": "f2", "target": focal}],
        floors={"min_edge_air": 0.5},
    )
    assert _edges(result) == [] and result["sent"] is True
    assert result["rows"]["floors"] == len(_floor_rows(_sent(fake), 1)) >= 1
    assert _surfaces(_floor_rows(_sent(fake), 1)) != []


def test_a_copy_without_a_beam_height_is_not_read(window, readings, monkeypatch):
    real = ses._drop_dummy_floor_rows

    def drop(problem, group):
        notes = real(problem, group)
        group.lens.surfaces[1].semi_aperture = None
        return notes

    monkeypatch.setattr(ses, "_drop_dummy_floor_rows", drop)
    heights: list = []
    real_edges = ses._window_edges

    def edges(lens, *args):
        value = real_edges(lens, *args)
        heights.append(lens.surfaces[1].semi_aperture)
        return value

    monkeypatch.setattr(ses, "_window_edges", edges)
    # broken on the copy too, had it been read: the floor would then stay
    readings.table[1] = (0.1, 0.1)
    session, fake = window()
    result = _setup(session)
    assert _named(result) == "after surface 1 (floor 0.5 mm)"
    assert heights == [None]


def test_a_broken_centre_floor_is_kept_and_said(window):
    session, fake = window()
    floors = {**GIVEN, "min_center_glass": 10.0}
    result = _setup(session, floors=floors)
    assert "floor_start" in _heads(result) and _edges(result) == []
    centres = _surfaces(_floor_rows(_sent(fake), 1), "center_thickness")
    assert {1, 3} <= set(centres)


@pytest.mark.parametrize("window_reads", ["real", "raises"])
def test_rows_and_gates_are_those_of_what_is_sent(window, readings, window_reads):
    """Only the edge floor feels the variable; left out, nothing does."""
    readings.table[1] = ("real", window_reads)
    session, fake = window()
    result = _setup(
        session,
        variables=[{"type": "thickness", "surface": 1}],
        operands=[{"name": "center_thickness", "surface_number": 3, "target": 3.0}],
        floors={"min_edge_glass": 20.0},
    )
    if window_reads == "real":
        assert result["sent"] is True and result["rows"]["floors"] >= 1
        assert "floor_start" in _heads(result)
    else:
        assert result["sent"] is False and fake.requests == []
        assert result["failing_gate"] == "variables_move_merit"
        assert result["rows"]["floors"] == 0 and "floor_start" not in _heads(result)


EDGE_ROW = {"name": "edge_thickness", "surface_number": 1, "min": 0.5}


def test_the_callers_broken_edge_row_is_sent(window, readings):
    readings.table[1] = (1.0, 0.1)
    session, fake = window()
    _setup(session, operands=[*F2, EDGE_ROW])
    sent = _sent(fake)["setup"]["operands"]
    assert sent[1]["type"] == "edge_thickness" and sent[1]["min_val"] == 0.5
    assert _surfaces(sent[2:]) == [3]  # the floor on the same edge is left out


@pytest.mark.parametrize("window_reads", [math.nan, "raises"])
@pytest.mark.parametrize("floors", [GIVEN, None], ids=["floors", "no floors"])
def test_the_callers_edge_row_without_a_value_is_refused(
    window, readings, window_reads, floors
):
    readings.table[1] = (1.0, window_reads)
    session, fake = window()
    text = _refusal(
        lambda: _setup(session, operands=[*F2, EDGE_ROW], floors=floors),
        "bad_input",
    )
    assert "operands[1] (edge_thickness after surface 1)" in text
    assert "paraxial beam heights" in text and "verify_lens" in text
    assert fake.requests == []


@pytest.mark.parametrize("floors", [GIVEN, None], ids=["floors", "no floors"])
def test_a_lens_that_cannot_be_rebuilt_sends_nothing(window, monkeypatch, floors):
    monkeypatch.setattr(ses, "json_restore", lambda wire: {})
    session, fake = window()
    text = _refusal(lambda: _setup(session, floors=floors), "optic_refused")
    assert "could not be rebuilt" in text and fake.requests == []


# the limit of 500 rows: 200 operands and the floors of a lens with few gaps do
# not reach it, so the step is called with rows of its own


def _rows(plain: int, unread: int):
    """A problem of ``plain`` rows and ``unread`` floors without a value."""
    floors = [
        SimpleNamespace(
            operand_type="edge_thickness",
            input_data={"surface_number": 1},
            min_val=0.5,
            max_val=None,
        )
        for _ in range(unread)
    ]
    others = [SimpleNamespace(operand_type="f2") for _ in range(plain)]
    problem = SimpleNamespace(operands=SimpleNamespace(operands=[*others, *floors]))
    return problem, floors


@pytest.mark.parametrize(
    ("plain", "unread", "sent"),
    [(500, 0, True), (501, 0, False), (499, 6, True), (501, 6, False)],
)
def test_the_window_takes_500_rows(readings, plain, unread, sent):
    readings.table[1] = (1.0, "raises")
    lens = _lens(r3=50.0)
    problem, floors = _rows(plain, unread)

    def step():
        ses._window_edges(lens, ses.json_safe(lens.to_dict()), problem, floors, [])

    if sent:
        step()
        assert len(problem.operands.operands) == plain
    else:
        assert "500" in _refusal(step, "out_of_range")


def test_too_many_rows_are_refused_before_the_gates(window, monkeypatch):
    monkeypatch.setattr(ses, "_MAX_SETUP_ROWS", 3)
    gates: list = []
    monkeypatch.setattr(ses, "_opt_gates", lambda *a: gates.append(a))
    session, fake = window()
    _refusal(lambda: _setup(session), "out_of_range")
    assert gates == [] and fake.requests == []


@pytest.mark.parametrize(("window_value", "left_out"), [(-1.0, False), (-0.1, True)])
def test_a_mirrored_edge_is_judged_by_its_depth(readings, window_value, left_out):
    lens = _lens(r3=50.0)
    for surface in (1, 2):
        lens.surfaces[surface].set_semi_aperture(1.0)
    floor = SimpleNamespace(
        operand_type="edge_thickness",
        input_data={"surface_number": 1},
        min_val=None,
        max_val=-0.5,
        value=-1.0,
    )
    problem = SimpleNamespace(operands=SimpleNamespace(operands=[floor]))
    readings.table[1] = (-1.0, window_value)
    said = ses._window_edges(lens, ses.json_safe(lens.to_dict()), problem, [floor], [])
    if left_out:
        assert "after surface 1 (floor 0.5 mm)" in said
        assert problem.operands.operands == []
    else:
        assert said is None and problem.operands.operands == [floor]


# the measured lenses


def test_the_reverse_telephoto_keeps_the_edge_the_window_reads_as_good(window):
    """Floor 0.5 mm: after surface 1 it is broken at the beam (0.385 mm) and
    not at the paraxial heights, so it stays; after surface 2 the other way.
    """
    lens = ReverseTelephoto()
    focal = float(be.to_numpy(lens.paraxial.f2()).ravel()[0])
    session, fake = window()
    result = _setup(
        session,
        lens=lens,
        variables=[{"type": "thickness", "surface": s} for s in (1, 2)],
        operands=[{"name": "f2", "target": focal}],
        floors={"min_edge_glass": 0.5, "min_edge_air": 0.5},
    )
    assert _named(result) == "after surface 2 (floor 0.5 mm)"
    assert _surfaces(_floor_rows(_sent(fake), 1)) == [1]


def test_the_wide_angle_lens_loses_two_edges(window):
    lens = WideAngle100FOV()
    total = len(lens.surfaces)
    stop = lens.surfaces.stop_index
    variables = [
        {"type": "radius", "surface": s}
        for s in range(1, total - 1)
        if s != stop and math.isfinite(float(lens.surfaces[s].geometry.radius))
    ]
    focal = float(be.to_numpy(lens.paraxial.f2()).ravel()[0])
    colors = len(lens.wavelengths.wavelengths)
    fields = lens.fields.get_field_coords()
    operands = [{"name": "f2", "target": focal}] + [
        {
            **_spot(float(y), "all", target=0.0, weight=10.0),
            "Hx": float(x),
            "num_rays": 6,
        }
        for x, y in fields
    ]
    session, fake = window()
    result = _setup(
        session, lens=lens, variables=variables, operands=operands, floors="default"
    )
    floor = f"{result['floors']['min_edge_glass']:.4g}"
    assert _named(result) == (
        f"after surface 3 (floor {floor} mm), after surface 4 (floor {floor} mm)"
    )
    own = 1 + colors * len(fields)
    assert len(_surfaces(_floor_rows(_sent(fake), own))) == 8


def test_a_flat_surfaces_radius_is_refused_and_nothing_is_sent(window):
    """Mutation: the tool reads its variables past the check."""
    session, fake = window()
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    rows = [{"type": "radius", "surface": 4}]
    operands = [{"name": "f2", "target": 101.0}]
    text = _refusal(
        lambda: _setup(
            session, variables=rows, operands=operands, floors=None, handle=handle
        ),
        "optic_refused",
    )
    assert text == (
        "[optic_refused] a radius variable on surface 4: flat, or too weak for a "
        "radius variable. Fix: leave it out if the surface is to stay flat, or use "
        "type reciprocal_radius there, whose min and max are in 1/mm, not in mm"
    )
    assert fake.requests == []
    rows = [{"type": "reciprocal_radius", "surface": 4}]
    result = _setup(
        session, variables=rows, operands=operands, floors=None, handle=handle
    )
    assert result["sent"] is True
    (variable,) = _sent(fake)["setup"]["variables"]
    assert variable["type"] == "reciprocal_radius"


# -- the ray pattern, our own operands, the caller's edge row -----------------


def _pattern_row(**more) -> dict:
    """A spot row that names no ray pattern."""
    row = _spot(0.0, 0.55, target=0.0, **more)
    del row["distribution"]
    return row


@pytest.mark.parametrize(("given", "used"), [(1, 12), (11, 12), (13, 13), (20, 20)])
def test_setup_sends_a_row_without_a_pattern_filled(window, given, used):
    session, fake = window()
    rows = [{**_pattern_row(), "num_rays": given}]
    before = copy.deepcopy(rows)
    result = _setup(
        session,
        lens=_colors(0.55),
        variables=[{"type": "thickness", "surface": 2}],
        operands=rows,
        floors=None,
    )
    (row,) = _sent(fake)["setup"]["operands"]
    inputs = row["input_data"]
    assert (inputs["distribution"], inputs["num_rays"]) == ("uniform", used)
    assert rows == before and _heads(result).count("spot_pattern") == 1


def test_setup_names_the_rows_by_the_callers_numbers(window):
    session, fake = window()
    three = {**_pattern_row(), "wavelength": "all"}
    result = _setup(
        session,
        lens=_colors(0.48, 0.55, 0.65),
        variables=[{"type": "thickness", "surface": 2}],
        operands=[{"name": "f2", "target": 77.0}, three, _pattern_row()],
        floors=None,
    )
    (said,) = [w for w in result["warnings"] if w.startswith("spot_pattern:")]
    assert said.startswith("spot_pattern: operands [1, 2] name no ray pattern")
    sent = _sent(fake)["setup"]["operands"][1:]
    assert [row["input_data"]["distribution"] for row in sent] == ["uniform"] * 4


def test_our_own_operand_is_refused_before_its_inputs(window):
    session, fake = window()
    text = _refusal(
        lambda: _setup(session, operands=[{"name": "lateral_color"}]), "bad_input"
    )
    assert "operands[0]: the window does not know the operand 'lateral_color'" in text
    assert "rms_spot_size rows at the fields" in text and fake.requests == []


def test_a_misspelled_operand_keeps_its_hint(window):
    session, fake = window()
    text = _refusal(lambda: _setup(session, operands=[{"name": "f22"}]), "unknown_name")
    assert "f2" in text.split("'f22'", 1)[1] and fake.requests == []


@pytest.mark.parametrize(
    ("operands", "code"),
    [
        (["a row"], "bad_input"),
        ([{"name": 5}], "bad_input"),
        (None, "out_of_range"),
        (123, "out_of_range"),
        ([], "out_of_range"),
        ([OURS] * 201, "out_of_range"),
    ],
    ids=["no dict", "no text", "none", "a number", "empty", "too many"],
)
def test_the_other_refusals_of_operands_are_as_before(window, operands, code):
    session, fake = window()
    _refusal(lambda: _setup(session, operands=operands), code)
    assert fake.requests == []


@pytest.mark.parametrize("tool", ["optimize", "setup_viewer_optimizer"])
def test_a_row_with_type_and_no_name_is_told_which_key(tmp_path, tool):
    session = DesignSession(tmp_path)
    handle = session._store(_lens(r3=50.0))["handle"]
    call = getattr(session, tool)
    try:
        text = _refusal(
            lambda: call(handle, THICK, [{"type": "f2", "target": 100}]), "bad_input"
        )
        assert "operands[0] must give a name" in text
        assert text.endswith("Operands take name; type is for variables.")
        bare = _refusal(lambda: call(handle, THICK, [{"target": 100}]), "bad_input")
        assert "type is for variables" not in bare
        assert bare.endswith("Fix: correct the named argument and call again")
    finally:
        session.close()


@pytest.mark.parametrize("name", ["optimize", "setup_viewer_optimizer"])
def test_the_descriptions_say_how_a_spot_row_is_named(tmp_path, name):
    tools = asyncio.run(create_server(tmp_path).list_tools())
    (tool,) = [t for t in tools if t.name == name]
    text = " ".join(tool.description.split())
    assert "A row names its operand with ``name``; ``type`` is for variables." in text
    assert (
        "An rms_spot_size row needs ``surface_number`` (-1 is the image)." in text
    )


def _edge_setup(session, surface):
    spot = {**_pattern_row(), "wavelength": "all"}
    edge = {"name": "edge_thickness", "surface_number": surface, "min": 0.1}
    return _setup(
        session,
        lens=_colors(0.48, 0.55, 0.65),
        variables=[{"type": "thickness", "surface": 2}],
        operands=[spot, edge],
        floors=None,
    )


#: _colors() has 4 surfaces: the gaps start at 0 to 2, or -4 to -2
@pytest.mark.parametrize(
    "surface",
    ["bad", [1], True, 1.0, "x" * 60, -1, 3, 4, -5],
    ids=["text", "list", "bool", "float", "long", "-1", "image", "past", "before"],
)
def test_an_edge_row_that_starts_no_gap_is_refused(window, surface):
    session, fake = window()
    text = _refusal(lambda: _edge_setup(session, surface), "bad_input")
    assert "operands[1] (edge_thickness): surface_number " in text
    assert f"surface_number {repr(surface)[:40]} starts no gap" in text
    assert fake.requests == []


@pytest.mark.parametrize("surface", [0, 2, -2, -4])
def test_a_gap_of_the_lens_is_not_refused_by_that_rule(window, surface):
    session, _ = window()
    try:
        _edge_setup(session, surface)
    except ValueError as exc:
        assert "starts no gap" not in str(exc)


def test_an_edge_behind_an_ideal_lens_is_judged_with_its_power():
    """An ideal lens of 60 mm, the stop, a glass whose front has R = 40: the edge
    is read at the paraxial heights, about 3.28 mm with the ideal lens's power
    (edge 3.87 mm) and 4.79 mm without it (3.71 mm). Mutation: ``Optic.from_dict``
    in _window_edges.
    """
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=be.inf)
    add(index=1, surface_type="paraxial", f=60, thickness=10)
    add(index=2, thickness=15, is_stop=True)
    add(index=3, radius=40, thickness=4, material=IdealMaterial(1.5))
    add(index=4, thickness=80)
    add(index=5)
    lens.set_aperture("EPD", 8.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.fields.add(y=3)
    lens.wavelengths.add(0.55, is_primary=True)
    lens.updater.update_paraxial()
    read = operand_registry.get("edge_thickness")
    data = lens.to_dict()
    for surface in data["surface_group"]["surfaces"]:
        surface.pop("surface_type", None)  # as 0.7.1 writes it
    unnamed = Optic.from_dict(copy.deepcopy(data))
    assert float(be.to_numpy(read(optic=unnamed, surface_number=3))) < 3.8
    floor = SimpleNamespace(
        operand_type="edge_thickness",
        input_data={"surface_number": 3},
        min_val=3.8,
        max_val=None,
        value=float(be.to_numpy(read(optic=lens, surface_number=3))),
    )
    assert floor.value > 3.8
    problem = SimpleNamespace(operands=SimpleNamespace(operands=[floor]))
    said = ses._window_edges(lens, ses.json_safe(data), problem, [floor], [])
    assert said is None and problem.operands.operands == [floor]
