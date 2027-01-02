"""Tests of the events a ``DesignSession`` streams to the viewer.

A fake viewer -- a plain socket server on loopback that writes the port file
-- is linked to a real session, and what arrives on the wire is pinned: one
``lens`` event per lens-changing tool and none for a read-only one, a
refusal and a dry run as a ``call`` and nothing else -- including a call
refused at ``optimize``'s start check or at a ramp's preflight, and a ramp
whose preflight runs whatever STOP the viewer had already pressed -- one
``run`` pair per top-level ``optimize`` or ``ramp_aperture`` with the steps
between them, the stored lens published after a restore, a late viewer greeted
with the lens it missed, a STOP that ends a run with ``stop_reason``
``cancelled`` on both tools, a ramp that names the target over a STOP and a
STOP over its ceiling and its step cap, a step whose non-finite merit is sent
as null, steps no closer together than the throttle measured at the moment the
link queued them, and every line strict JSON.

The mutations these catch: the events of a tool called by another tool
(``ramp:trial`` would name itself); a dry run that opens a run or publishes a
lens; a refusal -- of any kind -- that publishes a lens or opens a run; a run
left open when the body raises; a cancelled run that keeps a worse lens; a step
observer that never reads the problem's own lens; a step that sends a merit the
wire cannot carry; the ramp's stop reasons in the wrong order; a preflight the
ramp skips because it was already stopped; and a link a vanished viewer can
break.
"""

from __future__ import annotations

import ast
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")

from optiland.optic import Optic  # noqa: E402
from optiland.optimization import CancelToken  # noqa: E402

import optivibe_optiland.design.optimize as opt  # noqa: E402
from optivibe_optiland import server as server_module  # noqa: E402
from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland._compat import json_safe  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402
from optivibe_optiland.session import (  # noqa: E402
    _opt_default_merit as opt_default_merit,
)
from optivibe_optiland.watch import STEP_INTERVAL  # noqa: E402

from watchfake import FakeViewer  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

TIMEOUT = 30.0
STEP_KEYS = {"event", "seq", "handle", "iter", "merit", "optic", "values", "evals"}
RMS = {
    "name": "rms_spot_size",
    "surface_number": -1,
    "Hx": 0.0,
    "Hy": 0.0,
    "num_rays": 5,
    "wavelength": 0.55,
    "distribution": "hexapolar",
    "target": 0.0,
}
ONE_RADIUS = [{"type": "radius", "surface": 1}]
SYSTEM = {
    "aperture_type": "EPD",
    "aperture_value": 5.0,
    "field_type": "angle",
    "fields": [0.0, 10.0],
    "wavelengths": [0.48, 0.55, 0.65],
    "primary_index": 1,
}
ROWS = [
    {"radius": 30.0, "thickness": 4.0, "material": "N-BK7"},
    {"radius": -50.0, "thickness": 1.0, "material": "air", "is_stop": True},
    {"radius": 60.0, "thickness": 6.0, "material": "N-BK7"},
    {"radius": -80.0, "thickness": 5.0, "material": "air"},
]
COOKE_RADIUS_1 = 22.01359
LENS_TOOLS = (
    "load_lens",
    "new_lens",
    "copy_lens",
    "set_system",
    "insert_surface",
    "remove_surface",
    "set_surface",
    "set_asphere",
    "image_solve",
    "scale_lens",
    "build_lens",
    "optimize",
    "ramp_aperture",
)


class _FakeResult:
    """What ``minimize`` answers, as far as the glue reads it."""

    def __init__(self, status=1, nit=1, message="stubbed run", success=True):
        """Carry the four fields the outcome is built from."""
        self.status = status
        self.nit = nit
        self.message = message
        self.success = success


class _Raises:
    """An object whose every read fails, to prove the observer swallows it."""

    def sum_squared(self):
        """Refuse to give a merit."""
        raise RuntimeError("the merit cannot be read")

    def to_dict(self):
        """Refuse to give a snapshot."""
        raise RuntimeError("the lens cannot be written out")


class _Merit:
    """A problem whose merit is exactly what a test says it is."""

    def __init__(self, value) -> None:
        """Remember the value ``sum_squared`` is to answer with."""
        self._value = value

    def sum_squared(self):
        """The merit the step observer is to read."""
        return self._value


def _stub_minimize(monkeypatch, *, steps=0, worse=False):
    """Replace the dls call with one that walks the observers and stops.

    Args:
        monkeypatch: The pytest monkeypatch fixture.
        steps: How many accepted steps to report to the observers.
        worse: Whether to leave the lens on a design whose merit is worse, so
            the tool restores it.
    """
    seen: dict[str, object] = {}

    def fake(problem, method, **kwargs):
        observers = kwargs.get("observers") or ()
        seen["observers"] = observers
        seen["token"] = kwargs.get("cancel_token")
        for observer in observers:
            observer.on_start(None)
            for _ in range(steps):
                observer.on_step(None)
            observer.on_end(None, _FakeResult())
        if worse:
            variable = problem.variables[0]
            variable.update(float(variable.value) * 1.6)
            problem.update_optics()
        return _FakeResult(nit=max(1, steps))

    monkeypatch.setattr(opt, "minimize", fake)
    return seen


def _wait_until_cancelled(token, timeout: float = 5.0) -> bool:
    """Wait for the run's token to be cancelled; True when it was."""
    if token is None:
        return False
    deadline = time.monotonic() + timeout
    while not token.cancelled and time.monotonic() < deadline:
        time.sleep(0.01)
    return token.cancelled


def _stop_on_the_first_step(monkeypatch, token):
    """Make the first reported step wait until the viewer's stop has landed.

    The run cannot outrun its own reporting: the optimizer is held inside the
    first step until the fake viewer has answered it with a ``stop``, which is
    what makes the two end-to-end STOP tests deterministic.
    """
    real = session_module._StepObserver.on_step
    reached: list[bool] = []

    def on_step(self, state):
        real(self, state)
        if self.iterations == 1:
            reached.append(_wait_until_cancelled(token))

    monkeypatch.setattr(session_module._StepObserver, "on_step", on_step)
    return reached


def _answer_with_stop(viewer, received) -> None:
    """The viewer's hook: press STOP as soon as a step event arrives."""
    if received.get("event") == "step":
        viewer.send({"cmd": "stop"})


def _inf_nan_hook(fields: dict) -> dict:
    """Turn the three JSON constant strings back into floats, as the GUI does."""
    for key, value in fields.items():
        if value == "Infinity":
            fields[key] = float("inf")
        elif value == "-Infinity":
            fields[key] = float("-inf")
        elif value == "NaN":
            fields[key] = float("nan")
    return fields


def _reject_constant(name: str):
    """Refuse a bare JSON constant, so the wire is proved strict."""
    raise ValueError(f"bare {name} on the wire")


def _encode(lens: Optic) -> dict:
    """The lens as it would go on the wire, decoded back to floats."""
    text = json.dumps(json_safe(lens.to_dict()))
    return json.loads(text, object_hook=_inf_nan_hook)


def _wire(lens: Optic) -> str:
    """The lens exactly as the link puts it on the wire, keys sorted."""
    return json.dumps(json_safe(lens.to_dict()), sort_keys=True)


def _shape(fields: dict) -> list:
    """The radii, thicknesses and materials a decoded ``to_dict`` carries."""
    rows = []
    for surface in fields["surface_group"]["surfaces"]:
        geometry = surface.get("geometry") or {}
        rows.append(
            (
                json.dumps(geometry.get("radius")),
                json.dumps(surface.get("thickness")),
                json.dumps(surface.get("material_post")),
            )
        )
    return rows


def _settle(viewer, quiet: float = 0.05, timeout: float = TIMEOUT) -> None:
    """Wait until the viewer has stopped receiving anything.

    The setup calls of a test publish their own events; a test that then
    clears the log must not race the viewer's reader thread, which may still
    be holding a line it has already been sent.
    """
    deadline = time.monotonic() + timeout
    seen = 0
    while time.monotonic() < deadline:
        time.sleep(quiet)
        count = len(viewer.lines)
        if count == seen:
            return
        seen = count


def _linked(tmp_path, **viewer_kwargs):
    """A session whose link is already open, and the viewer behind it.

    The opening call's own events are cleared, so what a test then waits for
    belongs to the call it is measuring and to nothing else.
    """
    session = DesignSession(tmp_path)
    viewer = FakeViewer(tmp_path, **viewer_kwargs)
    session.list_samples()  # the call that opens the link
    _await(viewer, "list_samples")
    _settle(viewer)
    viewer.reset()
    return session, viewer


def _await(viewer, tool: str) -> list[dict]:
    """Wait for the ``call`` event of ``tool`` and return every event so far."""
    return viewer.wait_for(
        lambda seen: any(
            event["event"] == "call" and event["tool"] == tool for event in seen
        ),
        timeout=TIMEOUT,
    )


def _wait_for(predicate, timeout: float = TIMEOUT, why: str = "") -> None:
    """Wait, within bounds, for ``predicate()`` to hold.

    A fixed sleep is a bet about how long the link's threads need; this is a
    verdict. Raises when the condition never came true rather than letting the
    next assertion wonder.

    Args:
        predicate: Called with no arguments until it answers truthily.
        timeout: How long to wait, in seconds.
        why: What to name in the failure, when it never holds.

    Raises:
        AssertionError: When ``predicate`` never holds within ``timeout``.
    """
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError(why or "the condition never came true")
        time.sleep(0.02)


def _only(events: list[dict], name: str) -> list[dict]:
    """The events of one kind, in the order they arrived."""
    return [event for event in events if event["event"] == name]


def _prepare(session: DesignSession, viewer, tool: str):
    """Set the lens the tool needs up, and return the call that is measured.

    A setup call is a tool call, so it leaves a ``call`` event of its own on
    the wire, and its ``lens`` event may still be travelling when it returns.
    The last one of them is waited for here: a test that then clears the
    viewer's log clears only work that has already been accounted for, and not
    a line the viewer's reader thread may still be holding.
    """
    if tool == "load_lens":
        return lambda: session.load_lens(sample="CookeTriplet")["handle"]
    if tool == "new_lens":
        return lambda: session.new_lens()["handle"]
    if tool == "copy_lens":
        source = session.load_lens(sample="CookeTriplet")["handle"]
        _await(viewer, "load_lens")
        return lambda: session.copy_lens(source)["handle"]
    if tool == "set_system":
        handle = session.new_lens()["handle"]
        _await(viewer, "new_lens")
        return lambda: (session.set_system(handle, **SYSTEM), handle)[1]
    if tool == "insert_surface":
        handle = session.new_lens()["handle"]
        _await(viewer, "new_lens")
        return lambda: (
            session.insert_surface(handle, 1, 20.0, 2.0, "N-BK7"),
            handle,
        )[1]
    if tool == "remove_surface":
        handle = session.new_lens()["handle"]
        session.insert_surface(handle, 1, 20.0, 2.0, "air")
        _await(viewer, "insert_surface")
        return lambda: (session.remove_surface(handle, 1), handle)[1]
    if tool == "set_surface":
        handle = session.new_lens()["handle"]
        session.build_lens(handle, ROWS, system=SYSTEM)
        _await(viewer, "build_lens")
        return lambda: (session.set_surface(handle, 1, radius=28.0), handle)[1]
    if tool == "set_asphere":
        handle = session.new_lens()["handle"]
        session.build_lens(handle, ROWS, system=SYSTEM)
        _await(viewer, "build_lens")
        return lambda: (session.set_asphere(handle, 1, [1e-6]), handle)[1]
    if tool == "image_solve":
        handle = session.new_lens()["handle"]
        session.build_lens(handle, ROWS, system=SYSTEM)
        _await(viewer, "build_lens")
        return lambda: (session.image_solve(handle), handle)[1]
    if tool == "scale_lens":
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        _await(viewer, "load_lens")
        return lambda: (session.scale_lens(handle, 30.0), handle)[1]
    if tool == "build_lens":
        handle = session.new_lens()["handle"]
        _await(viewer, "new_lens")
        return lambda: (session.build_lens(handle, ROWS, system=SYSTEM), handle)[1]
    if tool == "optimize":
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        session.set_surface(handle, 1, radius=COOKE_RADIUS_1 * 1.15)
        _await(viewer, "set_surface")
        return lambda: (
            session.optimize(handle, ONE_RADIUS, [RMS], floors=None, max_seconds=5),
            handle,
        )[1]
    if tool == "ramp_aperture":
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        _await(viewer, "load_lens")
        return lambda: (
            session.ramp_aperture(
                handle,
                10.5,
                ONE_RADIUS,
                default_merit={"kind": "spot"},
                floors=None,
                step=0.5,
                max_steps=1,
                max_seconds=30,
            ),
            handle,
        )[1]
    raise AssertionError(f"unknown tool {tool!r}")


# --- no viewer ----------------------------------------------------------------


def test_no_port_file_starts_no_thread_and_changes_no_tool(tmp_path):
    session = DesignSession(tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.set_surface(handle, 1, radius=20.0)  # warm the libraries up first
    before = set(threading.enumerate())
    variant = session.copy_lens(handle)["handle"]
    session.set_surface(variant, 1, thickness=3.0)
    session.status()
    assert session.status()["gui_viewer"] == {"connected": False}
    assert set(threading.enumerate()) == before
    assert list(tmp_path.iterdir()) == []  # the watch link writes nothing at all


def test_close_leaves_the_session_usable(tmp_path):
    session, viewer = _linked(tmp_path)
    try:
        handle = session.new_lens()["handle"]
        session.close()
        assert session.status()["gui_viewer"] == {"connected": False}
        assert session.new_lens()["handle"] != handle  # the tools still work
    finally:
        viewer.close()


def test_the_exit_path_never_waits_for_a_tool_still_running(tmp_path, monkeypatch):
    # What ``atexit`` runs must not be the locked ``close``: a tool holding the
    # session lock for its whole budget would make the interpreter sit out the
    # rest of it. The exit path is the unlocked one, and it ends the run.
    _stub_minimize(monkeypatch, steps=1)
    session, viewer = _linked(tmp_path)
    token = CancelToken()
    monkeypatch.setattr(session_module, "_new_cancel_token", lambda: token)
    released = threading.Event()
    inside = threading.Event()
    real = session_module._StepObserver.on_step

    def on_step(self, state):
        real(self, state)
        if self.iterations == 1:
            inside.set()
            released.wait(timeout=TIMEOUT)

    monkeypatch.setattr(session_module._StepObserver, "on_step", on_step)
    failed: list[BaseException] = []

    def run():
        try:
            session.optimize(handle, ONE_RADIUS, [RMS], floors=None)
        except BaseException as exc:  # noqa: BLE001 - asserted below
            failed.append(exc)

    handle = session.load_lens(sample="CookeTriplet")["handle"]
    worker = threading.Thread(target=run, daemon=True)
    try:
        worker.start()
        assert inside.wait(timeout=TIMEOUT)  # the run is under way
        assert session._watch.is_active()
        assert not session._lock.acquire(timeout=0.2)  # the worker holds the lock
        started = time.monotonic()
        session._shutdown_watch()
        assert time.monotonic() - started < 3.0
        assert session._watch.connected is False
        assert token.cancelled  # the run is told to end, not left streaming
        released.set()
        worker.join(timeout=TIMEOUT)
        assert not worker.is_alive()
        assert failed == []
    finally:
        released.set()
        worker.join(timeout=TIMEOUT)
        session.close()
        viewer.close()


# --- which calls publish a lens -----------------------------------------------


@pytest.mark.parametrize("tool", LENS_TOOLS)
def test_each_lens_tool_publishes_exactly_one_lens_event(tmp_path, tool, monkeypatch):
    _stub_minimize(monkeypatch)
    session, viewer = _linked(tmp_path)
    try:
        call = _prepare(session, viewer, tool)
        _settle(viewer)
        viewer.reset()
        handle = call()
        events = _await(viewer, tool)
        lenses = _only(events, "lens")
        if tool in ("optimize", "ramp_aperture"):  # a run says its lens first
            ran = lenses.pop(0)
            assert (ran["tool"], ran["handle"], ran["for_run"]) == (tool, handle, True)
        calls = _only(events, "call")
        assert [event["tool"] for event in lenses] == [tool]
        assert [event["handle"] for event in lenses] == [handle]
        assert set(lenses[0]) == {"event", "seq", "handle", "tool", "optic"}
        assert [(event["tool"], event["ok"], event["code"]) for event in calls] == [
            (tool, True, None)
        ]
        json.dumps(lenses[0]["optic"], allow_nan=False)  # a strict-JSON payload
    finally:
        session.close()
        viewer.close()


def test_a_lens_event_carries_the_lens_the_session_kept(tmp_path):
    session, viewer = _linked(tmp_path)
    try:
        handle = session.new_lens()["handle"]
        session.build_lens(handle, ROWS, system=SYSTEM)
        _await(viewer, "build_lens")
        _settle(viewer)
        viewer.reset()
        session.set_surface(handle, 1, radius=28.0)
        events = _await(viewer, "set_surface")
        (lens,) = _only(events, "lens")
        read = session.describe_lens(handle)["surface_group"]["surfaces"][1]
        assert lens["optic"]["surface_group"]["surfaces"][1]["thickness"] == read[
            "thickness"
        ]
        assert json.dumps(lens["optic"], sort_keys=True) == _wire(session._get(handle))
    finally:
        session.close()
        viewer.close()


def test_a_read_only_tool_publishes_no_lens(tmp_path):
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        _await(viewer, "load_lens")
        _settle(viewer)
        viewer.reset()
        read = session.describe_lens(handle)
        events = _await(viewer, "describe_lens")
        assert _only(events, "lens") == []
        assert _only(events, "run") == []
        assert _only(events, "step") == []
        assert _only(events, "call")[0]["ok"] is True
        assert read["surface_group"]["surfaces"]  # the read itself still answers
    finally:
        session.close()
        viewer.close()


def test_a_refused_call_publishes_its_code_and_no_lens(tmp_path):
    session, viewer = _linked(tmp_path)
    try:
        with pytest.raises(ValueError, match=r"^\[unknown_handle\]"):
            session.set_surface("lens-999", 1, radius=10.0)
        events = _await(viewer, "set_surface")
        (call,) = _only(events, "call")
        assert call["ok"] is False
        assert call["code"] == "unknown_handle"
        assert _only(events, "lens") == []
        assert _only(events, "run") == []
    finally:
        session.close()
        viewer.close()


def test_an_uncoded_value_error_has_a_null_code(tmp_path, monkeypatch):
    session, viewer = _linked(tmp_path)
    try:
        handle = session.new_lens()["handle"]
        session.build_lens(handle, ROWS, system=SYSTEM)
        _await(viewer, "build_lens")
        _settle(viewer)
        viewer.reset()

        def boom(*args, **kwargs):
            raise ValueError("not one of ours")

        monkeypatch.setattr(session_module, "_update_paraxial", boom)
        with pytest.raises(ValueError, match="not one of ours"):
            session.set_surface(handle, 1, radius=20.0)
        events = _await(viewer, "set_surface")
        (call,) = _only(events, "call")
        assert call["ok"] is False
        assert call["code"] is None
        assert _only(events, "lens") == []
    finally:
        session.close()
        viewer.close()


def test_a_dry_run_publishes_call_only(tmp_path):
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        _await(viewer, "load_lens")
        _settle(viewer)
        viewer.reset()
        result = session.optimize(handle, ONE_RADIUS, [RMS], floors=None, dry_run=True)
        events = _await(viewer, "optimize")
        assert result["ready"] is True
        assert _only(events, "lens") == []
        assert _only(events, "run") == []
        assert _only(events, "step") == []
        assert _only(events, "call")[0]["ok"] is True
    finally:
        session.close()
        viewer.close()


def _failing_gates(problem, lens):
    """The gates of a lens whose start cannot be evaluated."""
    return [
        {
            "gate": "merit_finite",
            "status": "fail",
            "detail": "the start is not a finite merit",
        }
    ]


def test_an_optimize_refused_at_the_start_check_publishes_call_only(
    tmp_path, monkeypatch
):
    """The start check is before the run: a refusal there is a ``call`` alone.

    Nothing is armed and no run is opened until the arguments, the problem and
    the start have all been accepted, so a viewer watching a refused call sees
    one event, with the code, and no lens it might be tempted by.
    """
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        _await(viewer, "load_lens")
        _settle(viewer)
        viewer.reset()

        def refuse_the_start(problem, residuals):
            raise session_module.ConfigurationError("the start cannot be traced")

        monkeypatch.setattr(session_module, "check_initial_point", refuse_the_start)
        with pytest.raises(ValueError, match=r"^\[optic_refused\]"):
            session.optimize(handle, ONE_RADIUS, [RMS], floors=None)
        events = _await(viewer, "optimize")
        assert [event["event"] for event in events] == ["call"]
        (call,) = _only(events, "call")
        assert call["tool"] == "optimize"
        assert call["ok"] is False
        assert call["code"] == "optic_refused"
        assert session._watch.is_active() is False
        assert session.status()["gui_viewer"] == {"connected": True}
    finally:
        session.close()
        viewer.close()


def test_a_ramp_refused_at_its_preflight_publishes_call_only(tmp_path, monkeypatch):
    """A ramp the preflight refuses opens no run and shows no lens."""
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        _await(viewer, "load_lens")
        before = _wire(session._get(handle))
        _settle(viewer)
        viewer.reset()
        monkeypatch.setattr(session_module, "_opt_gates", _failing_gates)
        with pytest.raises(ValueError, match=r"^\[optic_refused\]"):
            session.ramp_aperture(
                handle,
                11.0,
                ONE_RADIUS,
                default_merit={"kind": "spot"},
                floors=None,
                step=0.5,
                max_steps=2,
                max_seconds=60,
            )
        events = _await(viewer, "ramp_aperture")
        assert [event["event"] for event in events] == ["call"]
        (call,) = _only(events, "call")
        assert call["ok"] is False
        assert call["code"] == "optic_refused"
        assert session._watch.is_active() is False
        assert session._watch_ramp is None
        assert _wire(session._get(handle)) == before
    finally:
        session.close()
        viewer.close()


def test_a_ramp_refused_at_its_preflight_while_already_stopped(
    tmp_path, monkeypatch
):
    """A STOP that arrived early cannot skip the preflight.

    The dry run is the ramp's own proof that it could get going, so it is
    unconditional and it happens before there is a token to be stopped: a ramp
    that was cancelled from the viewer before it started is refused here for
    the same reason an unstopped one is, rather than quietly reporting a
    cancellation it never had to earn.
    """
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        _await(viewer, "load_lens")
        _settle(viewer)
        viewer.reset()
        token = CancelToken()
        token.cancel()  # the STOP arrived before the ramp got going
        monkeypatch.setattr(session_module, "_new_cancel_token", lambda: token)
        monkeypatch.setattr(session_module, "_opt_gates", _failing_gates)
        with pytest.raises(ValueError, match=r"^\[optic_refused\]"):
            session.ramp_aperture(
                handle,
                11.0,
                ONE_RADIUS,
                default_merit={"kind": "spot"},
                floors=None,
                step=0.5,
                max_steps=2,
                max_seconds=60,
            )
        events = _await(viewer, "ramp_aperture")
        assert [event["event"] for event in events] == ["call"]
        assert _only(events, "run") == []
        assert session._watch.is_active() is False
    finally:
        session.close()
        viewer.close()


# --- the run and its steps ----------------------------------------------------


def test_a_run_opens_and_closes_around_its_steps(tmp_path, monkeypatch):
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        session.set_surface(handle, 1, radius=COOKE_RADIUS_1 * 1.15)
        _await(viewer, "set_surface")
        _settle(viewer)
        viewer.reset()
        _stub_minimize(monkeypatch, steps=1)
        result = session.optimize(handle, ONE_RADIUS, [RMS], floors=None)
        first, *events = _await(viewer, "optimize")
        assert (first["event"], first["for_run"]) == ("lens", True)
        assert [event["event"] for event in events] == [
            "run",
            "setup",
            "step",
            "run",
            "run",
            "lens",
            "call",
        ]
        assert events[0]["state"] == "start"
        assert events[0]["stop_reason"] is None
        assert events[0]["tool"] == "optimize"
        assert events[3]["state"] == "check"
        assert events[4]["state"] == "end"
        assert events[4]["stop_reason"] == result["stop_reason"]
        assert result["verdict"] == "pass"
        assert events[2]["handle"] == handle
        assert events[2]["iter"] == 1
        assert isinstance(events[2]["merit"], float)
        assert set(events[2]) == STEP_KEYS
        seqs = [event["seq"] for event in (first, *events)]
        assert seqs == list(range(seqs[0], seqs[0] + len(seqs))), seqs
        assert events[4]["seq"] == events[0]["seq"] + 4
        assert events[5]["seq"] == events[0]["seq"] + 5
    finally:
        session.close()
        viewer.close()


def test_a_run_that_raises_still_closes_itself(tmp_path, monkeypatch):
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        _await(viewer, "load_lens")
        _settle(viewer)
        viewer.reset()

        def explode(*args, **kwargs):
            raise RuntimeError("the optimizer blew up")

        monkeypatch.setattr(session_module, "optimize_and_verify", explode)
        with pytest.raises(ValueError, match=r"^\[optic_refused\]"):
            session.optimize(handle, ONE_RADIUS, [RMS], floors=None)
        first, *events = _await(viewer, "optimize")
        assert (first["event"], first["for_run"]) == ("lens", True)
        kinds = [event["event"] for event in events]
        assert kinds == ["run", "setup", "run", "call"]
        assert events[0]["state"] == "start"
        assert events[2]["state"] == "end"
        assert events[2]["stop_reason"] is None  # the body never finished
        assert _only(events, "lens") == []
        assert _only(events, "call")[0]["ok"] is False
        assert session.status()["gui_viewer"] == {"connected": True}
    finally:
        session.close()
        viewer.close()


def _start_that_explodes(session_module, monkeypatch):
    """Make the ``run start`` publication raise; every other one still goes."""
    real = session_module.DesignSession._watch_run

    def explode(self, tool, state, stop_reason, merit=None, kept=None):
        if state == "start":
            raise RuntimeError("the run start could not be queued")
        real(self, tool, state, stop_reason, merit, kept)

    monkeypatch.setattr(session_module.DesignSession, "_watch_run", explode)
    return real


def test_a_run_start_that_cannot_be_sent_leaves_nothing_armed(tmp_path, monkeypatch):
    # The run pair must open and close together even when opening it fails: a
    # token left armed against a run that never started would make every later
    # STOP mean something it does not.
    _stub_minimize(monkeypatch, steps=1)
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        _await(viewer, "load_lens")
        _settle(viewer)
        viewer.reset()
        _start_that_explodes(session_module, monkeypatch)
        with pytest.raises(RuntimeError, match="run start"):
            session.optimize(handle, ONE_RADIUS, [RMS], floors=None)
        assert session._watch.is_active() is False
        first, *events = _await(viewer, "optimize")
        assert (first["event"], first["for_run"]) == ("lens", True)
        assert [event["event"] for event in events] == ["run", "call"]
        assert events[0]["state"] == "end"
        assert events[0]["stop_reason"] is None
        assert _only(events, "step") == []
        assert _only(events, "lens") == []  # the run never got to change anything
    finally:
        session.close()
        viewer.close()


def test_a_ramp_start_that_cannot_be_sent_leaves_nothing_armed(tmp_path, monkeypatch):
    _stub_minimize(monkeypatch, steps=1)
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        _await(viewer, "load_lens")
        _settle(viewer)
        viewer.reset()
        real = _start_that_explodes(session_module, monkeypatch)
        with pytest.raises(RuntimeError, match="run start"):
            session.ramp_aperture(
                handle,
                11.0,
                ONE_RADIUS,
                default_merit={"kind": "spot"},
                floors=None,
                step=0.5,
                max_steps=1,
                max_seconds=60,
            )
        assert session._watch_ramp is None
        assert session._watch.is_active() is False
        first, *events = _await(viewer, "ramp_aperture")
        assert (first["event"], first["for_run"]) == ("lens", True)
        assert [event["event"] for event in events] == ["run", "call"]
        assert events[0]["state"] == "end"
        # the session is still usable: the next ramp opens its run properly
        viewer.reset()
        monkeypatch.setattr(session_module.DesignSession, "_watch_run", real)
        result = session.ramp_aperture(
            handle,
            11.0,
            ONE_RADIUS,
            default_merit={"kind": "spot"},
            floors=None,
            step=0.5,
            max_steps=1,
            max_seconds=60,
        )
        runs = _only(_await(viewer, "ramp_aperture"), "run")
        assert [(run["state"], run["stop_reason"]) for run in runs] == [
            ("start", None),
            ("end", result["stop_reason"]),
        ]
    finally:
        session.close()
        viewer.close()


def test_a_restored_run_still_publishes_the_lens_kept(tmp_path, monkeypatch):
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        _await(viewer, "load_lens")
        before = _wire(session._get(handle))
        _settle(viewer)
        viewer.reset()
        _stub_minimize(monkeypatch, steps=1, worse=True)
        result = session.optimize(handle, ONE_RADIUS, [RMS], floors=None)
        events = _await(viewer, "optimize")
        assert result["restored"] is True
        assert result["verdict"] in ("fail", "refused")
        ran, lens = _only(events, "lens")
        assert ran["for_run"] is True
        assert lens["tool"] == "optimize"
        assert json.dumps(lens["optic"], sort_keys=True) == before
        assert _wire(session._get(handle)) == before
    finally:
        session.close()
        viewer.close()


def test_steps_are_throttled_to_four_a_second(tmp_path, monkeypatch):
    """Steps go out no closer together than the throttle, measured at send time.

    Both clocks here are the link's own: the moment it opened the step throttle
    and the moment it numbered and queued each line. Neither is when the
    viewer's reader thread got round to it -- a receive-side stamp measures the
    test's own scheduling as much as it measures the throttle, and can stretch
    two lines queued a second apart into a pair that looks far apart, or
    squeeze a real gap with a late wakeup.
    """
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        _await(viewer, "load_lens")
        _settle(viewer)
        viewer.reset()
        link = session._watch
        link.publish_log.clear()

        def crawl(problem, method, **kwargs):
            (observer,) = kwargs["observers"]
            for _ in range(7):
                time.sleep(0.09)
                observer.on_step(None)
            return _FakeResult(nit=7)

        monkeypatch.setattr(opt, "minimize", crawl)
        began = time.monotonic()
        session.optimize(handle, ONE_RADIUS, [RMS], floors=None)
        events = _await(viewer, "optimize")
        steps = [event for event in events if event["event"] == "step"]
        assert 2 <= len(steps) <= 7, steps
        sent = {seq: when for seq, kind, when in link.publish_log if kind == "step"}
        assert all(event["seq"] in sent for event in steps), steps
        at_send = [sent[event["seq"]] for event in steps]
        assert at_send == sorted(at_send), at_send  # numbered in the order sent
        opened = [when for _, kind, when in link.publish_log if kind == "step_due"]
        # The throttle opened at least twice, and every step that reached the
        # wire had its opening: under load a step may legitimately be
        # overwritten in the single slot before the writer takes it, so the
        # wire may show fewer steps than openings, never more.
        assert len(opened) >= 2, opened
        assert 1 <= len(steps) <= len(opened), (opened, steps)
        assert all(
            later - earlier >= STEP_INTERVAL - 0.05
            for earlier, later in zip(opened, opened[1:])
        ), opened
        assert [event["iter"] for event in steps] == sorted(
            event["iter"] for event in steps
        )
        assert max(event["iter"] for event in steps) <= 7
        assert time.monotonic() - began < TIMEOUT
    finally:
        session.close()
        viewer.close()


def test_a_step_observer_never_breaks_the_run_it_watches(tmp_path):
    session, viewer = _linked(tmp_path)
    try:
        handle = session.new_lens()["handle"]
        observer = session_module._StepObserver(
            session._watch, _Raises(), _Raises(), handle
        )
        assert observer.on_start(None) is None
        assert observer.on_step(None) is None  # the raise stays inside
        assert observer.on_end(None, None) is None
        assert observer.iterations == 1  # counted before the throttle was read
        _await(viewer, "new_lens")
        _settle(viewer)
        viewer.reset()
        # a merit this tool cannot read is null, and the step still goes out
        time.sleep(STEP_INTERVAL + 0.05)  # the link's step slot is free again
        good_lens = session._get(handle)
        observer = session_module._StepObserver(
            session._watch, _Raises(), good_lens, handle
        )
        observer.on_step(None)
        events = viewer.wait_for_count(1, timeout=TIMEOUT)
        assert events[0]["event"] == "step"
        assert events[0]["merit"] is None
        assert events[0]["handle"] == handle
    finally:
        session.close()
        viewer.close()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_merit_is_sent_as_null(tmp_path, value):
    """A merit that is not a number is reported as no merit.

    The optimizer can accept a step whose merit has gone non-finite; the person
    watching is shown a blank, never a bare ``NaN`` the strict JSON the wire
    owes would not carry, and never the string either: ``merit`` is null.
    """
    session, viewer = _linked(tmp_path)
    try:
        handle = session.new_lens()["handle"]
        _await(viewer, "new_lens")
        _settle(viewer)
        viewer.reset()
        observer = session_module._StepObserver(
            session._watch, _Merit(value), session._get(handle), handle
        )
        assert observer.on_step(None) is None
        events = viewer.wait_for_count(1, timeout=TIMEOUT)
        assert events[0]["event"] == "step"
        assert events[0]["merit"] is None
        assert events[0]["iter"] == 1
        assert events[0]["handle"] == handle
        assert set(events[0]) == STEP_KEYS
    finally:
        session.close()
        viewer.close()


# --- the ramp -----------------------------------------------------------------


def test_the_ramp_opens_one_run_and_never_names_its_trial_key(
    tmp_path, monkeypatch
):
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        _await(viewer, "load_lens")
        _settle(viewer)
        viewer.reset()
        _stub_minimize(monkeypatch, steps=2)
        result = session.ramp_aperture(
            handle,
            11.0,
            ONE_RADIUS,
            default_merit={"kind": "spot"},
            floors=None,
            step=0.5,
            max_steps=3,
            max_seconds=60,
        )
        events = _await(viewer, "ramp_aperture")
        runs = _only(events, "run")
        assert [(run["state"], run["tool"]) for run in runs] == [
            ("start", "ramp_aperture"),
            ("end", "ramp_aperture"),
        ]
        assert runs[1]["stop_reason"] == result["stop_reason"]
        ran, lens = _only(events, "lens")  # the run's, then the result
        assert (ran["for_run"], "for_run" in lens) == (True, False)
        assert lens["handle"] == handle
        assert len(_only(events, "call")) == 1
        for event in events:
            assert "ramp:trial" not in json.dumps(event)
            if "handle" in event:
                assert event["handle"] == handle
        assert len(result["steps"]) == 2  # 10.0 -> 10.5 -> 11.0 is the target
        assert result["stop_reason"] == "target"
        assert result["reached_target"] is True
    finally:
        session.close()
        viewer.close()


def test_a_stop_between_two_ramp_steps_stops_the_ramp(tmp_path, monkeypatch):
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        attempts = {"n": 0}
        tokens: list = []

        def fake(problem, method, **kwargs):
            (observer,) = kwargs["observers"]
            token = kwargs["cancel_token"]
            tokens.append(token)
            attempts["n"] += 1
            observer.on_step(None)
            if attempts["n"] == 1:
                token.cancel()  # the viewer pressed STOP as the step ended
            return _FakeResult(nit=1)

        monkeypatch.setattr(opt, "minimize", fake)
        result = session.ramp_aperture(
            handle,
            15.0,
            ONE_RADIUS,
            default_merit={"kind": "spot"},
            floors=None,
            step=1.0,
            max_steps=6,
            max_seconds=60,
        )
        events = _await(viewer, "ramp_aperture")
        assert result["stop_reason"] == "cancelled"
        assert result["reached_target"] is False
        assert len(result["steps"]) == 1  # it stopped, it did not carry on
        assert result["steps"][0]["outcome"] == "accepted"
        assert _only(events, "run")[1]["stop_reason"] == "cancelled"
        assert len(tokens) == 1
        assert tokens[0] is not None
    finally:
        session.close()
        viewer.close()


def _stop_in_every_attempt(monkeypatch, *, worse: bool = False) -> None:
    """Stub ``minimize`` so each attempt ends with STOP pressed inside it.

    Args:
        monkeypatch: The pytest monkeypatch fixture.
        worse: Whether the attempt leaves the lens on a worse design, so the
            tool restores it and the ramp counts the step as not verified.
    """

    def fake(problem, method, **kwargs):
        (observer,) = kwargs["observers"]
        observer.on_step(None)
        if worse:
            variable = problem.variables[0]
            variable.update(float(variable.value) * 1.6)
            problem.update_optics()
        kwargs["cancel_token"].cancel()  # the person watching pressed STOP
        return _FakeResult(nit=1)

    monkeypatch.setattr(opt, "minimize", fake)


def _ramp(session, handle: str, **kwargs) -> dict:
    """Walk a Cooke triplet's aperture with the shared arguments of these tests."""
    args = {
        "default_merit": {"kind": "spot"},
        "floors": None,
        "step": 1.0,
        "max_steps": 6,
        "max_seconds": 60,
    }
    args.update(kwargs)
    return session.ramp_aperture(handle, args.pop("target"), ONE_RADIUS, **args)


def test_the_ramp_reports_the_target_over_a_stop(tmp_path, monkeypatch):
    """A step that reaches the goal is a target, STOP pressed or not.

    ``target`` comes before ``cancelled``: the ramp did the walk
    it was asked for, and a STOP that landed on the step which finished it
    cannot take that away.
    """
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        _await(viewer, "load_lens")
        _stop_in_every_attempt(monkeypatch)
        result = _ramp(session, handle, target=11.0)
        assert result["stop_reason"] == "target"
        assert result["reached_target"] is True
        assert [step["outcome"] for step in result["steps"]] == ["accepted"]
        assert result["final_value"] == pytest.approx(11.0)
        runs = _only(_await(viewer, "ramp_aperture"), "run")
        assert [(run["state"], run["stop_reason"]) for run in runs] == [
            ("start", None),
            ("end", "target"),
        ]
    finally:
        session.close()
        viewer.close()


def test_the_ramp_reports_a_stop_over_its_ceiling(tmp_path, monkeypatch):
    """A step that failed while STOP was pressed is a stop, not a ceiling.

    The step is halved below ``min_step``, which would end the ramp as
    ``ceiling``; the person's STOP is judged first, because the ramp would have
    kept walking had the step verified and only the STOP can say otherwise.
    """
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        _await(viewer, "load_lens")
        _stop_in_every_attempt(monkeypatch, worse=True)
        result = _ramp(session, handle, target=12.0, min_step=1.0)
        assert result["stop_reason"] == "cancelled"
        assert result["ceiling"] is None
        assert result["reached_target"] is False
        assert [step["outcome"] for step in result["steps"]] == ["rejected"]
        assert result["final_value"] == result["start_value"]
        runs = _only(_await(viewer, "ramp_aperture"), "run")
        assert [(run["state"], run["stop_reason"]) for run in runs] == [
            ("start", None),
            ("end", "cancelled"),
        ]
    finally:
        session.close()
        viewer.close()


def test_the_ramp_reports_a_stop_over_its_step_cap(tmp_path, monkeypatch):
    """The last allowed step, cancelled, is a stop rather than ``max_steps``."""
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        _await(viewer, "load_lens")
        _stop_in_every_attempt(monkeypatch)
        result = _ramp(session, handle, target=12.0, max_steps=1)
        assert result["stop_reason"] == "cancelled"
        assert result["reached_target"] is False
        assert [step["outcome"] for step in result["steps"]] == ["accepted"]
        assert result["final_value"] == pytest.approx(11.0)
        runs = _only(_await(viewer, "ramp_aperture"), "run")
        assert [(run["state"], run["stop_reason"]) for run in runs] == [
            ("start", None),
            ("end", "cancelled"),
        ]
    finally:
        session.close()
        viewer.close()


def test_a_ramp_that_was_stopped_before_it_started_reports_cancelled(
    tmp_path, monkeypatch
):
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        _await(viewer, "load_lens")
        before = _wire(session._get(handle))
        _settle(viewer)
        viewer.reset()
        token = CancelToken()
        token.cancel()  # the STOP arrived before the ramp got going
        monkeypatch.setattr(session_module, "_new_cancel_token", lambda: token)
        result = session.ramp_aperture(
            handle,
            15.0,
            ONE_RADIUS,
            default_merit={"kind": "spot"},
            floors=None,
            max_steps=4,
        )
        events = _await(viewer, "ramp_aperture")
        assert result["stop_reason"] == "cancelled"
        assert result["steps"] == []
        assert result["final_value"] == result["start_value"]
        assert result["reached_target"] is False
        assert _only(events, "run") == []  # nothing ran, so no run is opened
        assert _only(events, "step") == []
        # the lens the handle still holds is published all the same
        (lens,) = _only(events, "lens")
        assert lens["tool"] == "ramp_aperture"
        assert json.dumps(lens["optic"], sort_keys=True) == before
        assert _only(events, "call")[0]["ok"] is True
    finally:
        session.close()
        viewer.close()


# --- STOP, end to end ---------------------------------------------------------


def _perturbed(session) -> str:
    """A Cooke triplet with room to improve, so a run takes several steps."""
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.set_surface(handle, 1, radius=COOKE_RADIUS_1 * 1.15)
    return handle


def test_a_stop_from_the_viewer_cancels_an_optimize_run(tmp_path, monkeypatch):
    token = CancelToken()
    monkeypatch.setattr(session_module, "_new_cancel_token", lambda: token)
    viewer = FakeViewer(tmp_path, on_event=_answer_with_stop)
    session = DesignSession(tmp_path)
    try:
        handle = _perturbed(session)
        reached = _stop_on_the_first_step(monkeypatch, token)
        began = time.monotonic()
        result = session.optimize(
            handle,
            ONE_RADIUS,
            [RMS],
            floors=None,
            maxiter=100000,
            max_seconds=60,
        )
        took = time.monotonic() - began
        assert reached == [True], "the viewer's stop never reached the run"
        assert result["stop_reason"] == "cancelled"
        assert took < 30.0, "the STOP, not the 60 s budget, ended the run"
        assert result["iterations"] is not None and result["iterations"] < 200
        assert result["verdict"] in ("pass", "fail")
        events = _await(viewer, "optimize")
        kinds = [event["event"] for event in events]
        assert kinds[0] == "hello"
        assert "step" in kinds and "stop_ack" in kinds
        states = [run["state"] for run in _only(events, "run")]
        assert states == ["start", "check", "end"]
        assert _only(events, "run")[2]["stop_reason"] == "cancelled"
        assert _only(events, "stop_ack")[0]["active"] is True
        assert _only(events, "call")[0]["ok"] is True
    finally:
        session.close()
        viewer.close()


def test_a_stop_from_the_viewer_cancels_a_ramp_and_keeps_its_step(
    tmp_path, monkeypatch
):
    token = CancelToken()
    monkeypatch.setattr(session_module, "_new_cancel_token", lambda: token)
    viewer = FakeViewer(tmp_path, on_event=_answer_with_stop)
    session = DesignSession(tmp_path)
    try:
        handle = _perturbed(session)
        reached = _stop_on_the_first_step(monkeypatch, token)
        result = session.ramp_aperture(
            handle,
            20.0,
            ONE_RADIUS,
            default_merit={"kind": "spot"},
            floors=None,
            step=2.0,
            max_steps=10,
            max_seconds=120,
        )
        assert reached == [True], "the viewer's stop never reached the ramp"
        assert result["stop_reason"] == "cancelled"
        assert result["reached_target"] is False
        assert len(result["steps"]) == 1
        assert result["steps"][0]["outcome"] == "accepted"
        assert result["steps"][0]["stop_reason"] == "cancelled"
        # the ramp kept the design the cancelled run had already earned
        assert result["final_value"] == pytest.approx(12.0)
        assert result["final_value"] != result["start_value"]
        events = _await(viewer, "ramp_aperture")
        assert [run["state"] for run in _only(events, "run")] == ["start", "end"]
        assert _only(events, "step")[0]["handle"] == handle
        assert _only(events, "lens")[0]["handle"] == handle
        assert "ramp:trial" not in json.dumps(events)
    finally:
        session.close()
        viewer.close()


def test_a_stop_with_no_run_running_says_it_is_not_active(tmp_path):
    session, viewer = _linked(tmp_path)
    try:
        viewer.send({"cmd": "stop"})
        events = viewer.wait_for(
            lambda seen: any(event["event"] == "stop_ack" for event in seen),
            timeout=TIMEOUT,
        )
        assert _only(events, "stop_ack")[0]["active"] is False
    finally:
        session.close()
        viewer.close()


def test_a_viewer_that_vanishes_mid_run_leaves_the_run_alone(tmp_path, monkeypatch):
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]

        def dropping(problem, method, **kwargs):
            (observer,) = kwargs["observers"]
            observer.on_step(None)  # the link is up: one step goes out
            viewer.close()  # the person shut the GUI mid-run
            _wait_for(
                lambda: session._watch.connected is False,
                why="the link never noticed the viewer had gone",
            )
            observer.on_step(None)  # and this one goes nowhere
            return _FakeResult(nit=2)

        monkeypatch.setattr(opt, "minimize", dropping)
        result = session.optimize(handle, ONE_RADIUS, [RMS], floors=None)
        assert result["verdict"] in ("pass", "fail")
        assert session.status()["gui_viewer"] == {"connected": False}
        # the session keeps working with no viewer at all
        assert session.set_surface(handle, 1, radius=21.0)["handle"] == handle
    finally:
        session.close()
        viewer.close()


# --- a late viewer ------------------------------------------------------------


def test_a_late_viewer_is_greeted_with_the_lens_it_missed(tmp_path):
    session = DesignSession(tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.set_surface(handle, 1, radius=20.0)
    assert session.status()["gui_viewer"] == {"connected": False}
    viewer = FakeViewer(tmp_path)
    try:
        session.list_samples()  # the call that finds the new port file
        events = _await(viewer, "list_samples")
        assert [event["event"] for event in events[:2]] == ["hello", "lens"]
        assert events[1]["handle"] == handle
        assert events[1]["tool"] == "set_surface"
        assert events[1]["seq"] == 1
        assert json.dumps(events[1]["optic"], sort_keys=True) == _wire(
            session._get(handle)
        )
    finally:
        session.close()
        viewer.close()


def test_a_late_viewer_is_left_blank_when_no_lens_exists_yet(tmp_path):
    session = DesignSession(tmp_path)
    viewer = FakeViewer(tmp_path)
    try:
        session.list_samples()
        events = _await(viewer, "list_samples")
        assert [event["event"] for event in events] == ["hello", "call"]
        assert session.status()["gui_viewer"] == {"connected": True}
    finally:
        session.close()
        viewer.close()


def test_a_late_viewer_of_a_gone_lens_gets_it_as_it_was_kept(tmp_path):
    session = DesignSession(tmp_path)
    handle = session.new_lens()["handle"]
    session._lenses.pop(handle)  # the kept event outlives the lens it named
    viewer = FakeViewer(tmp_path)
    try:
        session.list_samples()
        events = _await(viewer, "list_samples")
        assert [event["event"] for event in events] == ["hello", "lens", "call"]
        assert events[1]["handle"] == handle
    finally:
        session.close()
        viewer.close()


# --- the wire -----------------------------------------------------------------


def test_every_line_the_link_sends_is_strict_json(tmp_path, monkeypatch):
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        _stub_minimize(monkeypatch, steps=1)
        session.set_surface(handle, 1, radius=20.0)
        session.optimize(handle, ONE_RADIUS, [RMS], floors=None)
        with pytest.raises(ValueError, match=r"^\[no_effect\]"):
            session.set_surface(handle, 1, radius=20.0)
        viewer.wait_for(
            lambda seen: sum(event["event"] == "call" for event in seen) >= 4,
            timeout=TIMEOUT,
        )
        lines = list(viewer.lines)
    finally:
        session.close()
        viewer.close()
    assert len(lines) >= 7
    for line in lines:
        assert line.endswith(b"\n")
        json.loads(line.decode("utf-8"), parse_constant=_reject_constant)


def test_an_infinite_object_and_planar_surfaces_round_trip(tmp_path):
    session, viewer = _linked(tmp_path)
    try:
        handle = session.new_lens()["handle"]  # its object sits at infinity
        session.set_system(handle, **SYSTEM)
        session.insert_surface(handle, 1, float("inf"), 2.0, "N-BK7", conic=0.0)
        events = _await(viewer, "insert_surface")
        lenses = [
            event
            for event in _only(events, "lens")
            if event["tool"] == "insert_surface"
        ]
        assert len(lenses) == 1
        (lens_event,) = lenses
    finally:
        session.close()
        viewer.close()
    text = json.dumps(lens_event["optic"])
    assert "Infinity" in text  # the non-finite values travel as the three tokens
    decoded = json.loads(text, object_hook=_inf_nan_hook)
    try:  # Optiland's own GUI loader, when the extra is installed
        from optiland_gui.services.file_service import json_inf_nan_hook
    except Exception:  # pragma: no cover - the extra is optional
        json_inf_nan_hook = _inf_nan_hook
    assert json.loads(text, object_hook=json_inf_nan_hook) == decoded
    stored = _shape(_encode(session._get(handle)))
    assert _shape(decoded) == stored
    rebuilt = Optic.from_dict(decoded)
    assert _shape(_encode(rebuilt)) == stored


# --- the optimizer setup the window's panel shows ------------------------------


class _Variable:
    """A variable whose physical value is what a test says, or cannot be read."""

    def __init__(self, value=None) -> None:
        """Remember the value; ``None`` stands for a value that cannot be read."""
        self.variable = self
        self._value = value

    def get_value(self):
        """The value, or a raise."""
        if self._value is None:
            raise RuntimeError("the value cannot be read")
        return self._value


class _Problem(_Merit):
    """A problem with stand-in variables and no operands."""

    def __init__(self, *values) -> None:
        """One variable per value, over a merit of 1."""
        super().__init__(1.0)
        self.variables = [_Variable(value) for value in values]
        self.operands = type("Operands", (), {"operands": []})()


def _fresh(tmp_path):
    """A linked session holding a CookeTriplet, with a clean event log."""
    session, viewer = _linked(tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    _await(viewer, "load_lens")
    _settle(viewer)
    viewer.reset()
    return session, viewer, handle


def test_a_run_sends_its_whole_setup_and_physical_values(tmp_path, monkeypatch):
    session, viewer, handle = _fresh(tmp_path)
    try:
        session.set_surface(handle, 1, radius=COOKE_RADIUS_1 * 1.15)
        session.set_asphere(handle, 3, [1e-5, 1e-7])
        _await(viewer, "set_asphere")
        _settle(viewer)
        viewer.reset()
        floors: dict[str, int] = {}
        real = session_module._drop_dummy_floor_rows

        def spy(problem, group):
            notes, added = real(problem, group), group.added
            kept = {id(operand) for operand in problem.operands.operands}
            floors["added"] = len(added)
            floors["kept"] = sum(id(operand) in kept for operand in added)
            return notes

        monkeypatch.setattr(session_module, "_drop_dummy_floor_rows", spy)
        start = session._get(handle)
        physical = [
            float(start.surfaces.radii[1]),
            float(start.to_dict()["surface_group"]["surfaces"][2]["thickness"]),
            float(start.surfaces[3].geometry.coefficients[1]),
        ]
        surfaces = len(start.surfaces)
        result = session.optimize(
            handle,
            [
                {"type": "radius", "surface": 1, "min": 10.0, "max": 60.0},
                {"type": "thickness", "surface": 2},
                {"type": "asphere_coeff", "surface": 3, "coeff": 1},
            ],
            [
                RMS,
                {"name": "f2", "target": 50.0, "weight": 2.0},
                {"name": "total_track", "max": 100.0},
            ],
            default_merit={"kind": "spot"},
            maxiter=30,
        )
        events = _await(viewer, "optimize")
    finally:
        session.close()
        viewer.close()
    first, *events = events
    assert (first["event"], first["for_run"]) == ("lens", True)
    kinds = [event["event"] for event in events]
    steps = _only(events, "step")
    assert steps
    ran = ["run", "setup", *["step"] * len(steps)]
    assert kinds == [*ran, "run", "run", "lens", "call"]
    setup = events[1]
    assert setup["handle"] == handle
    assert setup["variables"] == [
        {"type": "radius", "surface_number": 1, "min_val": 10.0, "max_val": 60.0},
        {"type": "thickness", "surface_number": 2},
        {"type": "asphere_coeff", "surface_number": 3, "coeff_number": 1},
    ]
    rms = {key: value for key, value in RMS.items() if key not in ("name", "target")}
    assert setup["operands"][:3] == [
        {"type": "rms_spot_size", "weight": 1.0, "input_data": rms, "target": 0.0},
        {"type": "f2", "weight": 2.0, "input_data": {}, "target": 50.0},
        {"type": "total_track", "weight": 1.0, "input_data": {}, "max_val": 100.0},
    ]
    assert 0 < floors["kept"] < floors["added"]
    rows = setup["operands"][3:]
    assert len(rows) == floors["kept"]
    for row in rows:
        assert set(row) == {"type", "weight", "input_data", "min_val"}
        assert row["type"] in ("center_thickness", "edge_thickness")
        assert "optic" not in row["input_data"]
        assert type(row["input_data"]["surface_number"]) is int
        # default floors beside a spot merit weigh what that merit does
        assert row["weight"] == 1.0
    assert setup["start"] == pytest.approx(physical, rel=1e-12)
    assert setup["surfaces"] == surfaces
    assert setup["default_merit"] == opt_default_merit({"kind": "spot"})
    assert setup["merit"] == pytest.approx(result["merit_before"])
    for step in steps:
        optic = step["optic"]["surface_group"]["surfaces"]
        assert step["values"] == pytest.approx(
            [
                optic[1]["geometry"]["radius"],
                optic[2]["thickness"],
                optic[3]["geometry"]["coefficients"][1],
            ],
            rel=1e-9,
        )
        assert type(step["evals"]) is int and step["evals"] > 0
    end = _only(events, "run")[-1]
    assert result["verdict"] == "pass"
    assert end["kept"] is True
    assert end["merit"] == pytest.approx(result["merit_after"])


def test_a_ramp_sends_one_setup_per_attempt_under_the_callers_handle(
    tmp_path, monkeypatch
):
    session, viewer, handle = _fresh(tmp_path)
    try:
        _stub_minimize(monkeypatch, steps=1)
        result = session.ramp_aperture(
            handle,
            11.0,
            ONE_RADIUS,
            default_merit={"kind": "spot"},
            floors=None,
            step=0.5,
            max_steps=3,
            max_seconds=60,
        )
        events = _await(viewer, "ramp_aperture")
    finally:
        session.close()
        viewer.close()
    setups = _only(events, "setup")
    assert len(result["steps"]) == 2
    assert [setup["handle"] for setup in setups] == [handle, handle]
    end = _only(events, "run")[-1]
    assert (end["state"], end["merit"], end["kept"]) == ("end", None, None)


@pytest.mark.parametrize("how", ["dry_run", "refused_start"])
def test_no_setup_for_a_dry_run_or_a_refused_start(tmp_path, monkeypatch, how):
    session, viewer, handle = _fresh(tmp_path)
    try:

        def refuse_start(*args, **kwargs):
            raise session_module.ConfigurationError("no usable start")

        if how == "dry_run":
            session.optimize(handle, ONE_RADIUS, [RMS], floors=None, dry_run=True)
        else:
            monkeypatch.setattr(session_module, "check_initial_point", refuse_start)
            with pytest.raises(ValueError, match="no usable start"):
                session.optimize(handle, ONE_RADIUS, [RMS], floors=None)
        events = _await(viewer, "optimize")
    finally:
        session.close()
        viewer.close()
    assert [event["event"] for event in events] == ["call"]


def test_a_setup_that_cannot_be_built_does_not_end_the_run(tmp_path, monkeypatch):
    session, viewer, handle = _fresh(tmp_path)
    try:
        _stub_minimize(monkeypatch, steps=1)

        def broken(self, *args):
            raise RuntimeError("no setup today")

        monkeypatch.setattr(session_module._StepObserver, "publish_setup", broken)
        result = session.optimize(handle, ONE_RADIUS, [RMS], floors=None)
        events = _await(viewer, "optimize")
    finally:
        session.close()
        viewer.close()
    assert result["verdict"] == "pass"
    assert _only(events, "setup") == []
    assert [event["event"] for event in events][-3:] == ["run", "lens", "call"]


def test_unreadable_and_flat_values_are_null_and_end_nothing(tmp_path):
    session, viewer, handle = _fresh(tmp_path)
    try:
        lens = session._get(handle)
        problem = _Problem(float("inf"), None, 2.5)
        observer = session_module._StepObserver(session._watch, problem, lens, handle)
        rows = [{"surface": 1, "type": "radius", "coeff": None}]
        rows = [{**rows[0], "min": None, "max": None}] * 3
        observer.publish_setup(rows, None)
        observer.on_step(None)  # no optimizer state at all
        events = viewer.wait_for_count(2, timeout=TIMEOUT)
    finally:
        session.close()
        viewer.close()
    setup, step = events
    assert setup["start"] == [None, None, 2.5]
    assert setup["default_merit"] is None
    assert setup["merit"] == 1.0
    assert step["values"] == [None, None, 2.5]
    assert step["evals"] is None


class _BrokenVariable:
    """A variable that cannot even be asked for its value."""

    @property
    def variable(self):
        """Refuse."""
        raise RuntimeError("no behind to this variable")


class _NoMerit(_Problem):
    """A problem whose ``sum_squared`` cannot even be looked up."""

    sum_squared = property(_Raises.sum_squared)


class _NoCount:
    """An optimizer state whose evaluation count raises."""

    @property
    def n_evals(self):
        """Refuse."""
        raise RuntimeError("no count")


def test_one_bad_entry_gives_one_null_and_the_step_still_goes(tmp_path):
    session, viewer, handle = _fresh(tmp_path)
    try:
        problem = _NoMerit(1.5, 2.5)
        problem.variables.insert(1, _BrokenVariable())
        observer = session_module._StepObserver(
            session._watch, problem, session._get(handle), handle
        )
        assert observer.on_step(_NoCount()) is None
        (step,) = viewer.wait_for_count(1, timeout=TIMEOUT)
    finally:
        session.close()
        viewer.close()
    assert step["values"] == [1.5, None, 2.5]
    assert (step["merit"], step["evals"]) == (None, None)


@pytest.mark.parametrize("count", [True, 1.5])
def test_an_evaluation_count_that_is_not_an_int_is_null(tmp_path, count):
    session, viewer, handle = _fresh(tmp_path)
    try:
        observer = session_module._StepObserver(
            session._watch, _Problem(), session._get(handle), handle
        )
        observer.on_step(SimpleNamespace(n_evals=count))
        (step,) = viewer.wait_for_count(1, timeout=TIMEOUT)
    finally:
        session.close()
        viewer.close()
    assert step["evals"] is None


def test_a_setup_without_a_link_asks_no_merit(tmp_path):
    session = DesignSession(tmp_path)  # no viewer: no port file
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    asked: list[int] = []

    class Asked(_Problem):
        def sum_squared(self):
            asked.append(1)
            return 1.0

    session._watch.publish(
        {"event": "run", "state": "start", "tool": "optimize", "stop_reason": None}
    )
    observer = session_module._StepObserver(
        session._watch, Asked(), session._get(handle), handle
    )
    observer.publish_setup([], None)
    assert asked == []
    assert session._watch._kept_run["setup"]["merit"] is None
    session.close()


@pytest.mark.parametrize("how", ["kept", "restored", "raised"])
def test_the_run_end_says_whether_the_result_was_kept(tmp_path, monkeypatch, how):
    session, viewer, handle = _fresh(tmp_path)
    try:
        if how == "raised":

            def explode(*args, **kwargs):
                raise RuntimeError("the optimizer blew up")

            monkeypatch.setattr(session_module, "optimize_and_verify", explode)
            with pytest.raises(ValueError, match=r"^\[optic_refused\]"):
                session.optimize(handle, ONE_RADIUS, [RMS], floors=None)
            result = None
        else:
            _stub_minimize(monkeypatch, steps=1, worse=how == "restored")
            result = session.optimize(handle, ONE_RADIUS, [RMS], floors=None)
        events = _await(viewer, "optimize")
    finally:
        session.close()
        viewer.close()
    runs = _only(events, "run")
    checked = [] if how == "raised" else ["check"]  # no run, nothing to check
    assert [run["state"] for run in runs] == ["start", *checked, "end"]
    start, end = runs[0], runs[-1]
    assert "kept" not in start and "merit" not in start
    if how == "raised":
        assert (end["merit"], end["kept"]) == (None, None)
    else:
        assert end["kept"] is (how == "kept")
        assert end["merit"] == result["merit_after"]
        assert type(end["merit"]) is float


# --- the server's exit hook and the watch owner --------------------------------


def test_the_server_registers_the_unlocked_exit_path(tmp_path, monkeypatch):
    registered: list = []

    def register(func, *args, **kwargs):
        registered.append((func, args, kwargs))
        return func

    # the module's name only: the process keeps its real atexit
    monkeypatch.setattr(server_module, "atexit", SimpleNamespace(register=register))
    server_module.create_server(tmp_path)
    ((func, args, kwargs),) = [
        call
        for call in registered
        if isinstance(getattr(call[0], "__self__", None), DesignSession)
    ]
    assert func.__func__ is DesignSession._shutdown_watch
    assert (args, kwargs) == ((), {})


def test_the_session_never_calls_ramp_aperture_itself():
    tree = ast.parse(Path(session_module.__file__).read_text(encoding="utf-8"))
    lines = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr == "ramp_aperture"
    ]
    assert lines == [], (
        f"session.py reaches ramp_aperture at lines {lines}: it arms its cancel token"
        " without asking _watch_owner, so such a call must not arm a token of its"
        " own; see how optimize does it"
    )


# --- the zoom position a lens event carries ------------------------------------

POSITIONS = [
    {"name": "wide", "gaps": {"2": 1.0}},
    {"name": "mid", "gaps": {"2": 2.0}},
    {"name": "tele", "gaps": {"2": 3.0}},
]
LENS_KEYS = {"event", "seq", "handle", "tool", "optic"}


def _zoom_of(*gaps: float, names=("wide", "mid", "tele")) -> dict:
    return {
        "index": 0,
        "name": names[0],
        "positions": len(names),
        "names": list(names),
        "surfaces": [2],
        "gaps": [[gap] for gap in gaps],
    }


def _lens_of(viewer, tool: str, action):
    """Run ``action`` and return its result and the one ``lens`` event of it."""
    viewer.reset()
    result = action()
    (event,) = _only(_await(viewer, tool), "lens")
    return result, event


def test_every_lens_event_of_a_zoom_says_which_position_it_is(tmp_path):
    session, viewer = _linked(tmp_path)
    late = None
    try:
        handle = session.new_lens()["handle"]
        _await(viewer, "new_lens")  # its lens event must not land later
        session.build_lens(handle, ROWS, system=SYSTEM)
        _await(viewer, "build_lens")
        _, event = _lens_of(
            viewer, "set_zoom", lambda: session.set_zoom(handle, POSITIONS)
        )
        assert event["zoom"] == _zoom_of(1.0, 2.0, 3.0)
        assert set(event) == LENS_KEYS | {"zoom"}
        two = [{**POSITIONS[2], "name": "near"}, POSITIONS[0]]
        _, event = _lens_of(viewer, "set_zoom", lambda: session.set_zoom(handle, two))
        near = ("near", "wide")
        assert event["zoom"] == _zoom_of(3.0, 1.0, names=near)
        _, event = _lens_of(
            viewer, "set_surface", lambda: session.set_surface(handle, 1, radius=31.0)
        )
        assert event["zoom"] == _zoom_of(3.0, 1.0, names=near)
        copied, event = _lens_of(
            viewer, "copy_lens", lambda: session.copy_lens(handle)
        )
        assert event["handle"] == copied["handle"]
        assert event["zoom"] == _zoom_of(3.0, 1.0, names=near)
        session.save_lens(handle, "zoom.json")
        _, event = _lens_of(
            viewer, "load_lens", lambda: session.load_lens(path="zoom.json")
        )
        assert event["zoom"] == _zoom_of(3.0, 1.0, names=near)
        viewer.close()
        _wait_for(lambda: not session._watch.connected, why="the link never ended")
        late = FakeViewer(tmp_path)
        session.list_samples()  # the call that finds the new port file
        (event,) = _only(_await(late, "list_samples"), "lens")
        assert event["zoom"] == _zoom_of(3.0, 1.0, names=near)
    finally:
        session.close()
        viewer.close()
        if late is not None:
            late.close()


def test_the_gaps_of_a_lens_event_stand_in_the_order_of_its_surfaces(tmp_path):
    session, viewer = _linked(tmp_path)
    try:
        handle = session.new_lens()["handle"]
        _await(viewer, "new_lens")
        session.build_lens(handle, ROWS, system=SYSTEM)
        _await(viewer, "build_lens")
        positions = [
            {"name": "a", "gaps": {"4": 5.0, "2": 1.0}},
            {"name": "b", "gaps": {"4": 4.0, "2": 2.0}},
        ]
        _, event = _lens_of(
            viewer, "set_zoom", lambda: session.set_zoom(handle, positions)
        )
        assert event["zoom"]["surfaces"] == [2, 4]
        assert event["zoom"]["gaps"] == [[1.0, 5.0], [2.0, 4.0]]
    finally:
        session.close()
        viewer.close()


def test_a_lens_event_of_a_plain_lens_has_no_zoom_key(tmp_path):
    session, viewer = _linked(tmp_path)
    try:
        handle = session.new_lens()["handle"]
        _await(viewer, "new_lens")  # its lens event must not land later
        _, event = _lens_of(
            viewer,
            "build_lens",
            lambda: session.build_lens(handle, ROWS, system=SYSTEM),
        )
        assert set(event) == LENS_KEYS
        session.set_zoom(handle, POSITIONS)
        _await(viewer, "set_zoom")
        _, event = _lens_of(
            viewer, "set_zoom", lambda: session.set_zoom(handle, None)
        )
        assert set(event) == LENS_KEYS
    finally:
        session.close()
        viewer.close()


@pytest.mark.parametrize("mode", ["robust", "paraxial"])
def test_a_step_carries_the_lens_s_own_aiming(tmp_path, monkeypatch, mode):
    """A run may hold another aiming while a step is read; the window gets the
    config the lens had when the observer was made.

    Mutations: the step carries what the lens holds at that moment; it always
    says one mode; the whole ``ray_tracer`` dict is replaced.
    """
    session, viewer = _linked(tmp_path)
    try:
        handle = session.new_lens()["handle"]
        _await(viewer, "new_lens")
        _settle(viewer)
        viewer.reset()
        lens = session._get(handle)
        lens.ray_tracer.set_aiming(mode, max_iter=7)
        own = dict(lens.ray_tracer.ray_aiming_config)
        write = lens.to_dict

        def with_a_sibling():
            data = write()
            data["ray_tracer"]["sibling"] = 1
            return data

        monkeypatch.setattr(lens, "to_dict", with_a_sibling)
        start = json.loads(_wire(lens))
        observer = session_module._StepObserver(
            session._watch, _Merit(1.0), lens, handle
        )
        lens.ray_tracer.set_aiming("iterative")
        observer.on_step(None)
        (event,) = viewer.wait_for_count(1, timeout=TIMEOUT)
        assert event["optic"] == start
        assert Optic.from_dict(event["optic"]).ray_tracer.ray_aiming_config == own
    finally:
        session.close()
        viewer.close()
