"""A run says first which lens it is on.

A ``lens`` event marked ``for_run`` goes out directly before the ``start`` of
every run that is announced, so that the window watching shows the lens that
runs, not the one some other call left there. A fake viewer stands for the
window.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("mcp")

from optiland.optimization import CancelToken  # noqa: E402
from optiland.tolerancing.monte_carlo import MonteCarlo  # noqa: E402

from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland import watch  # noqa: E402

from test_watch_events import (  # noqa: E402
    ONE_RADIUS,
    POSITIONS,
    RMS,
    ROWS,
    SYSTEM,
    TIMEOUT,
    _await,
    _linked,
    _only,
    _settle,
    _stub_minimize,
    _wire,
    _zoom_of,
)
from watchfake import FakeViewer  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

TOOLS = (
    "optimize",
    "ramp_aperture",
    "tolerance_sensitivity",
    "tolerance_monte_carlo",
    "tolerance_inverse",
)
SPOT = [{"type": "rms_spot_size", "Hx": 0.0, "Hy": 0.0}]
TABLE = {"thickness": 0.02}


def _run(session, tool: str, handle: str):
    """One short run of ``tool`` on ``handle``."""
    if tool == "optimize":
        return session.optimize(handle, ONE_RADIUS, [RMS], floors=None)
    if tool == "ramp_aperture":
        return session.ramp_aperture(
            handle,
            11.0,
            ONE_RADIUS,
            default_merit={"kind": "spot"},
            floors=None,
            step=0.5,
            max_steps=1,
            max_seconds=60,
        )
    if tool == "tolerance_sensitivity":
        return session.tolerance_sensitivity(handle, SPOT, table=TABLE)
    if tool == "tolerance_monte_carlo":
        return session.tolerance_monte_carlo(handle, SPOT, table=TABLE, trials=5)
    return session.tolerance_inverse(handle, SPOT, [0.1], table=TABLE)


def _two_lenses(session, viewer) -> tuple[str, str]:
    """Load two lenses and forget what their loading sent."""
    first = session.load_lens(sample="CookeTriplet")["handle"]
    second = session.load_lens(sample="DoubleGauss")["handle"]
    _await_count(viewer, "load_lens", 2)
    _settle(viewer)
    viewer.reset()
    return first, second


def _await_count(viewer, tool: str, count: int) -> None:
    viewer.wait_for(
        lambda seen: sum(e["event"] == "call" and e["tool"] == tool for e in seen)
        >= count,
        timeout=TIMEOUT,
    )


def _states(events: list[dict]) -> list[str]:
    return [event["state"] for event in _only(events, "run")]


def _marked(events: list[dict]) -> list[dict]:
    return [event for event in events if event.get("for_run") is True]


@pytest.mark.parametrize("which", ["the first", "the last"])
@pytest.mark.parametrize("tool", TOOLS)
def test_a_run_says_first_which_lens_it_is_on(tmp_path, monkeypatch, tool, which):
    _stub_minimize(monkeypatch, steps=1)
    session, viewer = _linked(tmp_path)
    try:
        handles = _two_lenses(session, viewer)
        handle = handles[which == "the last"]
        before = _wire(session._get(handle))
        _run(session, tool, handle)
        events = _await(viewer, tool)
        (start,) = [
            i
            for i, e in enumerate(events)
            if e["event"] == "run" and e["state"] == "start"
        ]
        (end,) = [
            i
            for i, e in enumerate(events)
            if e["event"] == "run" and e["state"] == "end"
        ]
        lens = events[start - 1]
        assert lens["event"] == "lens", [e["event"] for e in events]
        assert (lens["handle"], lens["tool"]) == (handle, tool)
        assert lens["for_run"] is True
        assert json.dumps(lens["optic"], sort_keys=True) == before
        assert _only(events[start:end], "lens") == []
        assert _marked(events) == [lens]
        named = {e["handle"] for e in events if e.get("handle") is not None}
        assert named == {handle}
    finally:
        session.close()
        viewer.close()


@pytest.mark.parametrize("tool", ["optimize", "tolerance_sensitivity"])
def test_the_lens_of_a_zoom_run_has_its_table(tmp_path, tool):
    session, viewer = _linked(tmp_path)
    try:
        handle = session.new_lens()["handle"]
        session.build_lens(handle, ROWS, system=SYSTEM)
        session.set_zoom(handle, POSITIONS)
        _await(viewer, "set_zoom")
        _settle(viewer)
        viewer.reset()
        _run(session, tool, handle)
        events = _await(viewer, tool)
        (lens,) = _marked(events)
        assert lens["zoom"] == _zoom_of(1.0, 2.0, 3.0)
        after = events[events.index(lens) + 1]
        assert (after["event"], after.get("state")) == ("run", "start")
    finally:
        session.close()
        viewer.close()


def test_a_window_that_comes_during_a_run_gets_its_lens(tmp_path, monkeypatch):
    monkeypatch.setattr(watch, "LOOK_INTERVAL", 0.01)
    session = session_module.DesignSession(tmp_path)
    viewers: list = []
    seen: list = []
    real = MonteCarlo.run

    def run(self, *args, **kwargs):
        viewers.append(FakeViewer(tmp_path))
        seen.extend(viewers[0].wait_for_count(3, timeout=TIMEOUT))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(MonteCarlo, "run", run)
    try:
        first = session.load_lens(sample="CookeTriplet")["handle"]
        session.load_lens(sample="DoubleGauss")
        session._watch.follow()
        _run(session, "tolerance_monte_carlo", first)
        assert [e["event"] for e in seen[:3]] == ["hello", "lens", "run"]
        assert (seen[1]["handle"], seen[1].get("for_run")) == (first, True)
    finally:
        session.close()
        for viewer in viewers:
            viewer.close()


def test_a_window_that_comes_after_a_run_gets_its_lens(tmp_path):
    session = session_module.DesignSession(tmp_path)
    viewer = None
    try:
        first = session.load_lens(sample="CookeTriplet")["handle"]
        session.load_lens(sample="DoubleGauss")
        _run(session, "tolerance_monte_carlo", first)
        viewer = FakeViewer(tmp_path)
        session.list_samples()  # the call that finds the port file
        (lens,) = _only(_await(viewer, "list_samples"), "lens")
        assert (lens["handle"], lens.get("for_run")) == (first, True)
    finally:
        session.close()
        if viewer is not None:
            viewer.close()


def test_a_dry_run_sends_no_lens_and_no_start(tmp_path):
    session, viewer = _linked(tmp_path)
    try:
        first, _ = _two_lenses(session, viewer)
        session.optimize(first, ONE_RADIUS, [RMS], floors=None, dry_run=True)
        events = _await(viewer, "optimize")
        assert [e["event"] for e in events] == ["call"]
    finally:
        session.close()
        viewer.close()


@pytest.mark.parametrize("tool", ["optimize", "tolerance_monte_carlo"])
def test_a_run_inside_another_tool_sends_no_lens_and_no_start(
    tmp_path, monkeypatch, tool
):
    _stub_minimize(monkeypatch, steps=1)
    session, viewer = _linked(tmp_path)
    try:
        first, _ = _two_lenses(session, viewer)
        with monkeypatch.context() as patch:
            patch.setattr(session, "_watch_depth", 1)  # as if a tool called it
            _run(session, tool, first)
        session.list_samples()
        events = _await(viewer, "list_samples")
        assert _marked(events) == []
        assert _only(events, "lens") == []
        assert _only(events, "run") == []
    finally:
        session.close()
        viewer.close()


@pytest.mark.parametrize(
    "tool", ["optimize", "ramp_aperture", "tolerance_monte_carlo"]
)
def test_the_lens_goes_out_before_the_link_is_armed(tmp_path, monkeypatch, tool):
    _stub_minimize(monkeypatch, steps=1)
    session, viewer = _linked(tmp_path)
    try:
        first, _ = _two_lenses(session, viewer)
        armed: list = []
        publish = session._watch.publish

        def record(event):
            if event.get("for_run"):
                armed.append(session._watch.is_active())
            publish(event)

        monkeypatch.setattr(session._watch, "publish", record)
        _run(session, tool, first)
        assert armed == [False]
    finally:
        session.close()
        viewer.close()


def test_a_lens_of_a_tool_is_not_marked(tmp_path, monkeypatch):
    _stub_minimize(monkeypatch, steps=1)
    session, viewer = _linked(tmp_path)
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        (loaded,) = _only(_await(viewer, "load_lens"), "lens")
        assert "for_run" not in loaded
        _settle(viewer)
        viewer.reset()
        _run(session, "optimize", handle)
        lenses = _only(_await(viewer, "optimize"), "lens")
        assert [lens.get("for_run") for lens in lenses] == [True, None]
    finally:
        session.close()
        viewer.close()


@pytest.mark.parametrize("tool", ["optimize", "tolerance_monte_carlo"])
def test_a_lens_that_cannot_be_written_out_still_runs(tmp_path, monkeypatch, tool):
    _stub_minimize(monkeypatch, steps=1)
    session, viewer = _linked(tmp_path)
    try:
        first, _ = _two_lenses(session, viewer)
        written: list = []

        def broken(handle, *args, **kwargs):
            written.append(handle)
            raise RuntimeError("the lens cannot be written out")

        monkeypatch.setattr(session, "_watch_lens", broken)
        assert _run(session, tool, first)["handle"] == first
        # no ``call`` event is waited for: optimize's own lens after the run
        # is broken too, and takes its ``call`` with it
        events = viewer.wait_for(
            lambda seen: "end" in _states(seen), timeout=TIMEOUT
        )
        assert written[0] == first
        assert _states(events)[0] == "start" and _states(events)[-1] == "end"
    finally:
        session.close()
        viewer.close()


def test_a_stop_before_the_ramp_runs_sends_no_lens(tmp_path, monkeypatch):
    token = CancelToken()
    token.cancel()
    monkeypatch.setattr(session_module, "_new_cancel_token", lambda: token)
    session, viewer = _linked(tmp_path)
    try:
        first, _ = _two_lenses(session, viewer)
        result = _run(session, "ramp_aperture", first)
        assert result["stop_reason"] == "cancelled"
        events = _await(viewer, "ramp_aperture")
        assert _only(events, "run") == []
        assert _marked(events) == []
    finally:
        session.close()
        viewer.close()
