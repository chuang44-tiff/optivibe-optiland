"""The real halves: a real ``DesignSession`` streams to a real viewer.

No fakes of either side: the session's own ``WatchLink`` dials the viewer's
own ``QTcpServer`` over the port file they share under one root, and the
person's STOP is a real click on the real dock button. Session calls run on
worker threads while the test pumps the Qt loop (the link needs the loop to
be accepted, and the apply needs the timer to fire). The STOP run is made
deterministic: the step observer's first step holds the optimizer until the
token — the one the click's ``stop`` line cancels — is cancelled, so the run
is always still in flight when the button is pressed.
"""

from __future__ import annotations

import json
import math
import threading
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")

from optiland.optimization import CancelToken  # noqa: E402
from optiland.optimization.operand.operand import METRIC_DICT  # noqa: E402
from optiland.samples.objectives import WideAngle100FOV  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

TIMEOUT = 60.0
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


def _start(action):
    """Run ``action`` on a worker thread; return the thread and its result box."""
    box: dict = {}

    def work() -> None:
        try:
            box["value"] = action()
        except BaseException as exc:  # noqa: BLE001 - reported by the test
            box["error"] = exc

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    return worker, box


def _join(pump_until, worker) -> None:
    """Pump the Qt loop until the session worker is done, then join it."""
    assert pump_until(lambda: not worker.is_alive(), TIMEOUT), (
        "the session call never finished"
    )
    worker.join(5)


def _shape(fields: dict) -> list:
    """The radii, thicknesses and materials a ``to_dict`` carries."""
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


def _build(session) -> str:
    """Walk the session's own build tools; return the handle they filled."""
    handle = session.new_lens()["handle"]
    session.build_lens(handle, ROWS, system=SYSTEM)
    return handle


def _perturb(session) -> str:
    """A Cooke triplet with room to improve, so a run takes many steps."""
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.set_surface(handle, 1, radius=COOKE_RADIUS_1 * 1.15)
    return handle


def test_the_watched_window_follows_a_lens_the_session_built(
    tmp_path, make_viewer, pump_until, watch_window
):
    viewer = make_viewer(tmp_path)  # writes the port file the link will find
    session = DesignSession(tmp_path)
    try:
        worker, box = _start(lambda: _build(session))
        _join(pump_until, worker)
        assert "error" not in box, box.get("error")
        handle = box["value"]
        assert pump_until(lambda: viewer.connected, TIMEOUT), (
            "the session's link never greeted the viewer"
        )
        wanted = _shape(session._get(handle).to_dict())
        assert pump_until(
            lambda: _shape(watch_window.connector.get_optic().to_dict()) == wanted,
            TIMEOUT,
        ), "the window never showed the lens the agent built"
        assert len(wanted) == len(ROWS) + 2  # the rows and object and image
    finally:
        session.close()


def test_a_dock_stop_cancels_a_real_run_and_the_dock_goes_idle(
    tmp_path, make_viewer, pump_until, watch_window, monkeypatch
):
    viewer = make_viewer(tmp_path)
    session = DesignSession(tmp_path)
    token = CancelToken()
    monkeypatch.setattr(session_module, "_new_cancel_token", lambda: token)
    real_on_step = session_module._StepObserver.on_step
    reached: list[bool] = []

    def on_step(self, state):
        real_on_step(self, state)
        if self.iterations == 1:
            deadline = time.monotonic() + 30.0
            while not token.cancelled and time.monotonic() < deadline:
                time.sleep(0.01)
            reached.append(token.cancelled)

    monkeypatch.setattr(session_module._StepObserver, "on_step", on_step)
    try:
        worker, box = _start(lambda: _perturb(session))
        _join(pump_until, worker)
        assert "error" not in box, box.get("error")
        handle = box["value"]

        def run():
            return session.optimize(
                handle,
                ONE_RADIUS,
                [RMS],
                floors=None,
                maxiter=100000,
                max_seconds=60,
            )

        worker, result_box = _start(run)
        # The dock is the witness: the run started (the button is live) and
        # its first step has reached the dock (the observer's gate is now
        # holding the optimizer inside that first step, waiting for the
        # cancel this click is about to cause).
        assert pump_until(
            lambda: (
                viewer.stop_button.isEnabled()
                and viewer.iteration_label.text() == "iteration: 1"
            ),
            TIMEOUT,
        ), "the dock never reported a running run at its first step"
        assert viewer.run_state == "running"
        viewer.stop_button.click()
        assert viewer.run_state == "stopping"
        _join(pump_until, worker)
        assert "error" not in result_box, result_box.get("error")
        result = result_box["value"]
        assert reached == [True], "the optimizer's first step never saw the stop"
        assert result["stop_reason"] == "cancelled"
        assert pump_until(lambda: viewer.run_state == "idle", TIMEOUT), (
            "the dock never returned to idle after the cancelled run"
        )
        assert not viewer.stop_button.isEnabled()
        assert viewer.connected  # the link survived its own run
    finally:
        # The unlocked exit first: a failed assert mid-run must not make the
        # teardown sit out the rest of the budget waiting on the worker's
        # session lock.
        session._shutdown_watch()
        session.close()


def test_the_window_says_which_zoom_position_it_shows(
    tmp_path, make_viewer, pump_until, watch_window
):
    viewer = make_viewer(tmp_path)
    session = DesignSession(tmp_path)
    positions = [
        {"name": name, "gaps": {"2": gap}}
        for name, gap in (("wide", 1.0), ("mid", 2.0), ("tele", 3.0))
    ]
    said = "zoom position wide (1 of 3)"  # the panel holds the table

    def call(action):
        worker, box = _start(action)
        _join(pump_until, worker)
        assert "error" not in box, box.get("error")
        return box["value"]

    def done(tool: str) -> None:
        assert pump_until(
            lambda: viewer.call_label.text() == f"tool: {tool} (ok)", TIMEOUT
        ), viewer.call_label.text()

    try:
        handle = call(lambda: _build(session))
        done("build_lens")
        call(lambda: session.set_zoom(handle, positions))
        assert pump_until(lambda: viewer.zoom_label.text() == said, TIMEOUT), (
            viewer.zoom_label.text()
        )
        assert not viewer.zoom_label.isHidden()
        call(lambda: session.evaluate(handle, ["efl_mm"], position=2))
        done("evaluate")
        assert viewer.zoom_label.text() == said
        assert not viewer.zoom_label.isHidden()
        gap = watch_window.connector.get_optic().surfaces[2].thickness
        assert float(np.ravel(gap)[0]) == 1.0  # still the wide position
        call(lambda: session.set_zoom(handle, None))
        done("set_zoom")
        assert pump_until(viewer.zoom_label.isHidden, TIMEOUT)
    finally:
        session.close()


def test_the_persons_change_on_another_column_comes_back_as_a_zoom(
    tmp_path, make_viewer, pump_until, watch_window
):
    # set_zoom, the four columns appear, a click on the third, a gap typed into
    # the Lens Data Editor, and get_viewer_lens gives a zoom with that gap
    viewer = make_viewer(tmp_path)
    session = DesignSession(tmp_path)
    connector = watch_window.connector
    positions = [
        {"name": name, "gaps": {"2": gap, "4": 5.0 + gap}}
        for name, gap in (("one", 1.0), ("two", 2.0), ("three", 3.0), ("four", 4.0))
    ]

    def call(action):
        worker, box = _start(action)
        _join(pump_until, worker)
        assert "error" not in box, box.get("error")
        return box["value"]

    def efl(handle: str, position: int) -> float:
        values = call(lambda: session.evaluate(handle, ["efl_mm"], position=position))
        return values["rows"][0]["value"]

    try:
        handle = call(lambda: _build(session))
        call(lambda: session.set_zoom(handle, positions))
        panel = viewer._panel
        assert pump_until(lambda: panel._grid.columnCount() == 4, TIMEOUT)
        assert panel.table().names == ("one", "two", "three", "four")
        header = panel._grid.horizontalHeader()
        where = header.sectionViewportPosition(2) + header.sectionSize(2) // 2
        point = header.viewport().rect().center()
        point.setX(where)
        QTest.mouseClick(header.viewport(), Qt.MouseButton.LeftButton, pos=point)
        QTest.mouseDClick(header.viewport(), Qt.MouseButton.LeftButton, pos=point)
        QTest.mouseRelease(header.viewport(), Qt.MouseButton.LeftButton, pos=point)
        assert panel.active() == 2
        assert viewer.zoom_label.text() == "zoom position three (3 of 4)"
        connector.set_surface_data(2, connector.COL_THICKNESS, "9.0")

        taken = call(session.get_viewer_lens)
        assert taken["source"] == "edited"
        rows = [(row["name"], row["gaps"]) for row in taken["zoom"]]
        wanted = [(p["name"], dict(p["gaps"])) for p in positions]
        wanted[2][1]["2"] = 9.0
        assert rows == wanted
        assert not [w for w in taken["warnings"] if w.startswith("zoom_not_taken")]
        new = taken["handle"]
        assert efl(new, 2) != pytest.approx(efl(handle, 2))
        assert efl(new, 0) == pytest.approx(efl(handle, 0))

        def unchanged() -> bool:
            return call(session.get_viewer_lens)["source"] == "unchanged"

        assert unchanged()  # the hand-over was confirmed: nothing is new
        assert panel.active() == 2 and panel.table().gaps[2] == (9.0, 8.0)
    finally:
        session.close()


def test_the_window_follows_a_run_on_a_zoom(
    tmp_path, make_viewer, pump_until, watch_window, monkeypatch
):
    # set_zoom, a click on column 2, optimize with a gap free at every position:
    # the monitor, the table and the lens move while the run is on, column 2
    # stays, and an edit made in between is kept
    viewer = make_viewer(tmp_path)
    session = DesignSession(tmp_path)
    connector = watch_window.connector
    monitor = watch_window.panel_manager.optimization_panel.monitor
    release = threading.Event()
    held: list = []
    real_on_step = session_module._StepObserver.on_step

    def on_step(self, state):
        real_on_step(self, state)
        if self.iterations == 1:
            held.append(release.wait(60.0))

    monkeypatch.setattr(session_module._StepObserver, "on_step", on_step)
    positions = [
        {"name": name, "gaps": {"2": gap}}
        for name, gap in (("wide", 1.0), ("mid", 2.0), ("tele", 3.0))
    ]

    def call(action):
        worker, box = _start(action)
        _join(pump_until, worker)
        assert "error" not in box, box.get("error")
        return box["value"]

    try:
        handle = call(lambda: _build(session))
        call(lambda: session.set_zoom(handle, positions))
        panel = viewer._panel
        assert pump_until(lambda: panel._grid.columnCount() == 3, TIMEOUT)
        header = panel._grid.horizontalHeader()
        point = header.viewport().rect().center()
        point.setX(header.sectionViewportPosition(1) + header.sectionSize(1) // 2)
        QTest.mouseClick(header.viewport(), Qt.MouseButton.LeftButton, pos=point)
        QTest.mouseDClick(header.viewport(), Qt.MouseButton.LeftButton, pos=point)
        QTest.mouseRelease(header.viewport(), Qt.MouseButton.LeftButton, pos=point)
        assert panel.active() == 1
        before = panel.table().gaps
        # each position a length of its own, so that it stays a zoom
        tracks = [
            {"name": "total_track", "target": track, "position": i, "weight": 3.0}
            for i, track in enumerate((17.0, 20.0, 23.0))
        ]

        def run():
            return session.optimize(
                handle,
                [{"type": "thickness", "surface": 2, "min": 0.5, "max": 12.0}],
                default_merit={"kind": "spot", "weight": 0.3},
                floors=None,
                operands=tracks,
                maxiter=200,
                max_seconds=120,
            )

        worker, box = _start(run)
        assert pump_until(lambda: panel.table().gaps != before, TIMEOUT), box
        assert monitor.lblStatus.text() == "Running"
        labels = [monitor.tblVars.item(row, 0).text() for row in range(3)]
        assert labels[2] == "S2 thickness (tele)"
        assert monitor.tblVars.item(1, 2).text() != monitor.tblVars.item(1, 1).text()
        assert panel.active() == 1
        screen = float(np.ravel(connector.get_optic().surfaces[2].thickness)[0])
        assert screen == panel.table().gaps[1][0] != before[1][0]
        connector.set_surface_data(3, connector.COL_RADIUS, "61.0")
        release.set()
        _join(pump_until, worker)
        assert held == [True]
        answer = box["value"]
        assert answer["verdict"] == "pass", answer["why"]
        kept = [row["gaps_after"]["2"] for row in answer["positions"]]
        assert pump_until(
            lambda: (
                viewer.run_state == "idle"
                and [row[0] for row in panel.table().gaps] == pytest.approx(kept)
            ),
            TIMEOUT,
        ), panel.table().gaps
        assert panel.active() == 1
        assert monitor.lblStatus.text() == "Finished"
        taken = call(session.get_viewer_lens)
        assert taken["source"] == "edited"
        surfaces = session._get(taken["handle"]).surfaces
        assert float(np.ravel(surfaces[3].geometry.radius)[0]) == 61.0
    finally:
        release.set()
        session.close()


# -- the person's own Run on the agent's setup --------------------------------

RUN_TIMEOUT = 300.0


def _first(value) -> float:
    return float(np.ravel(np.asarray(value))[0])


def _spots(fields, weight: float) -> list[dict]:
    return [
        {
            "name": "rms_spot_size",
            "surface_number": -1,
            "Hx": float(x),
            "Hy": float(y),
            "num_rays": 6,
            "wavelength": "all",
            "distribution": "hexapolar",
            "target": 0.0,
            "weight": weight,
        }
        for x, y in fields
    ]


def _merit(optic, rows) -> float:
    """The merit of the caller's rows, read on ``optic``."""
    total = 0.0
    for row in rows:
        inputs = {k: v for k, v in row.items() if k not in ("name", "target", "weight")}
        if row["name"] == "f2":
            value = optic.paraxial.f2()
        else:
            value = METRIC_DICT[row["name"]](optic=optic, **inputs)
        total += (row.get("weight", 1.0) * (_first(value) - row["target"])) ** 2
    return total


def _cooke(session) -> tuple:
    """A Cooke triplet with one radius 5 % off, and what is asked of it."""
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.set_surface(handle, 1, radius=COOKE_RADIUS_1 * 1.05)
    variables = [{"type": "radius", "surface": s} for s in range(1, 7)]
    variables += [{"type": "thickness", "surface": s} for s in (2, 4)]
    rows = [{"name": "f2", "target": 50.0, "weight": 1.0}]
    rows += _spots([(0.0, 0.0), (0.0, 0.7), (0.0, 1.0)], 10.0)
    return handle, variables, rows


def _wide(session) -> tuple:
    """A 100 degree lens two of whose edges the window cannot judge."""
    lens = WideAngle100FOV()
    stop = lens.surfaces.stop_index
    variables = [
        {"type": "radius", "surface": s}
        for s in range(1, len(lens.surfaces) - 1)
        if s != stop and math.isfinite(_first(lens.surfaces[s].geometry.radius))
    ]
    rows = [{"name": "f2", "target": _first(lens.paraxial.f2()), "weight": 1.0}]
    rows += _spots(lens.fields.get_field_coords(), 10.0)
    return session._store(lens)["handle"], variables, rows


@pytest.mark.parametrize(
    ("build", "settings"),
    [(_cooke, {"maxiter": 1000}), (_wide, {"maxiter": 400})],
    ids=["cooke", "wide angle"],
)
def test_the_persons_run_works_on_the_agents_setup(
    tmp_path, make_viewer, pump_until, watch_window, build, settings
):
    make_viewer(tmp_path)
    session = DesignSession(tmp_path)
    connector = watch_window.connector
    service = connector.optimization_service

    def call(action):
        worker, box = _start(action)
        _join(pump_until, worker)
        assert "error" not in box, box.get("error")
        return box["value"]

    try:
        handle, variables, rows = call(lambda: build(session))
        answer = call(
            lambda: session.setup_viewer_optimizer(handle, variables, rows, "default")
        )
        assert answer["sent"] is True, answer
        if build is _wide:
            (edges,) = [w for w in answer["warnings"] if w.startswith("window_edges:")]
            assert "after surface 3 (floor" in edges
        start = _merit(connector.get_optic(), rows)
        optimizer = dict(service.get_optimizer_catalog())[
            "Damped Least Squares (native)"
        ]
        ended: list = []
        failed: list = []
        service.run(
            optimizer,
            dict(settings),
            on_finished=ended.append,
            on_error=failed.append,
        )
        assert pump_until(lambda: bool(ended or failed), RUN_TIMEOUT)
        assert failed == []
        if service.has_candidate:
            assert service.apply_candidate()
        after = _merit(connector.get_optic(), rows)
        if build is _cooke:
            assert after < start
        else:
            assert after <= start
        taken = call(session.get_viewer_lens)
        assert taken["source"] == "edited", taken
        assert _merit(session._get(taken["handle"]), rows) == pytest.approx(after)
    finally:
        if service.is_running:
            service.stop()
            pump_until(lambda: not service.is_running, TIMEOUT)
        service.discard_candidate()
        service.restore(None)
        session.close()
