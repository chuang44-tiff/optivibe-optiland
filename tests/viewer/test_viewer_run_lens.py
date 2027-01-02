"""The window shows the lens a run is on, and never over the person's changes.

A ``lens`` event marked ``for_run`` is the lens of a run. A fake agent stands
for the session; the last group has a real one.
"""

from __future__ import annotations

import json
import threading

import pytest

pytest.importorskip("PySide6")

from optiland.tolerancing.monte_carlo import MonteCarlo  # noqa: E402

from optivibe_optiland import viewer as viewer_module  # noqa: E402
from optivibe_optiland._compat import json_safe  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402
from test_viewer_pull import (  # noqa: E402
    KEPT_NOTE,
    TIMEOUT,
    _call,
    _optic,
    _raise_once,
    rig,  # noqa: F401
)
from test_viewer_zoom import NAMES, ROWS, _event, _lens  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

RUN_NOTE = "The agent's run uses its own lens, without the changes you made on screen."
BAD = {"event": "lens", "optic": {"nonsense": 1}}
ONE_RADIUS = [{"type": "radius", "surface": 1}]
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


def _plain(radius: float, **more) -> dict:
    return {"event": "lens", "optic": _optic(radius), **more}


def _marked(event: dict) -> dict:
    return {**event, "for_run": True}


def _run_lens(radius: float) -> dict:
    return _marked(_plain(radius))


@pytest.fixture
def post(rig, pump_until):  # noqa: F811
    """Send events in one packet and wait until they have been dealt with."""
    sent: list = []

    def _post(*events: dict) -> None:
        sent.append(None)
        tool = f"sync-{len(sent)}"
        done = {"event": "call", "tool": tool, "ok": True, "code": None}
        lines = "".join(json.dumps(e) + "\n" for e in (*events, done))
        rig.agent.send_raw(lines.encode())
        assert pump_until(
            lambda: (
                rig.viewer.call_label.text() == f"tool: {tool} (ok)"
                and not rig.viewer._queue
            ),
            TIMEOUT,
        )

    return _post


def _held(rig, watch_window) -> dict:  # noqa: F811
    """Everything of the window's that a run's lens must leave alone."""
    viewer, connector = rig.viewer, rig.connector
    return {
        "optic": connector.get_optic(),
        "undo": list(connector._undo_redo_manager._undo_stack),
        "optimizer": connector.optimization_service.capture(),
        "tolerancing": viewer._panel_service("tolerancing_service").capture(),
        "materials": viewer._panel_service("materials_service").capture(),
        "kept": list(viewer._kept),
        "applies": viewer._applies,
        "failed": viewer._apply_failed,
        "base": viewer._base,
    }


def _line(rig) -> str:  # noqa: F811
    return rig.viewer.status_label.text()


def test_a_run_lens_other_than_the_one_on_screen_is_shown(rig, post):  # noqa: F811
    rig.start()
    post(_plain(40.0))
    post(_run_lens(50.0))
    assert rig.shown() == 50.0
    assert rig.note() == "" and _line(rig) == ""
    assert rig.pull() == ("unchanged", 50.0, 0)


@pytest.mark.parametrize("kind", ["plain", "zoom"])
def test_the_lens_on_screen_is_not_loaded_again(
    rig, post, watch_window, kind  # noqa: F811
):
    rig.start()
    event = _plain(40.0) if kind == "plain" else _event()
    post(event)
    if kind == "zoom":
        assert rig.viewer._panel.activate(2)
    # a line of an earlier run, and no edit any more
    radius = float(rig.connector.get_optic().surfaces.radii[1])
    rig.connector.get_optic().updater.set_radius(25.0, 1)
    rig.connector.notify_change()
    post(_run_lens(60.0))
    assert _line(rig) == RUN_NOTE
    rig.connector.get_optic().updater.set_radius(radius, 1)
    rig.connector.notify_change()
    before = _held(rig, watch_window)
    post(_marked(event))
    assert _held(rig, watch_window) == before
    assert _line(rig) == ""
    if kind == "zoom":
        assert rig.viewer._panel.state.active == 2


def test_the_lens_on_screen_leaves_another_line(rig, post):  # noqa: F811
    rig.start()
    post(_plain(40.0))
    post({"event": "setup"})  # a setup that cannot be shown
    assert _line(rig) == viewer_module.BAD_SETUP_NOTE
    optic = rig.connector.get_optic()
    post(_run_lens(40.0))
    assert rig.connector.get_optic() is optic
    assert _line(rig) == viewer_module.BAD_SETUP_NOTE


def test_a_zoom_with_a_gap_of_minus_zero_is_not_loaded_again(
    rig, post  # noqa: F811
):
    rig.start()
    event = _event(gaps=[[-0.0, ROWS[0][1]], *ROWS[1:]])
    post(event)
    assert rig.viewer._panel.table() is not None
    optic = rig.connector.get_optic()
    post(_marked(event))
    assert rig.connector.get_optic() is optic


def test_the_persons_changes_stay_on_screen(rig, post, watch_window):  # noqa: F811
    rig.start()
    post(_plain(40.0))
    rig.edit(41.0)
    rig.viewer.dock.hide()
    before = _held(rig, watch_window)
    post(_run_lens(50.0))
    assert _held(rig, watch_window) == before
    assert _line(rig) == RUN_NOTE
    assert not rig.viewer.dock.isHidden()
    assert rig.note() == ""
    assert rig.pull(take=False) == ("edited", 41.0, 0)
    rig.edit(40.0)  # the person takes the edit back
    assert rig.pull() == ("unchanged", 40.0, 0)


def test_the_next_lens_replaces_the_edit_and_ends_the_line(rig, post):  # noqa: F811
    rig.start()
    post(_plain(40.0))
    rig.edit(41.0)
    post(_run_lens(50.0))
    assert _line(rig) == RUN_NOTE
    post(_plain(60.0))
    assert rig.shown() == 60.0
    assert rig.note() == KEPT_NOTE
    assert _line(rig) == ""
    assert rig.pull() == ("edited", 41.0, 0)


def test_a_run_lens_behind_a_waiting_lens_leaves_the_edit(rig, post):  # noqa: F811
    rig.start()
    post(_plain(40.0))
    rig.edit(41.0)
    post(_plain(50.0), _run_lens(60.0))
    assert rig.shown() == 41.0
    assert _line(rig) == RUN_NOTE


def test_a_step_in_the_same_burst_is_shown(rig, post):  # noqa: F811
    rig.start()
    post(_plain(40.0))
    rig.edit(41.0)
    step = {"event": "step", "iter": 1, "merit": 1.0, "optic": _optic(60.0)}
    post(_run_lens(50.0), step)
    assert rig.shown() == 60.0
    assert rig.note() == KEPT_NOTE


def test_a_fresh_window_shows_the_run_lens(rig, post):  # noqa: F811
    rig.start()
    post(_run_lens(50.0))
    assert rig.shown() == 50.0
    assert _line(rig) == ""


def test_a_change_of_the_start_up_lens_stays(rig, post, pump):  # noqa: F811
    rig.start()
    pump(0.05)  # one turn of the loop
    rig.edit(41.0)
    rig.viewer.dock.hide()
    post(_run_lens(50.0))
    assert rig.shown() == 41.0
    assert _line(rig) == RUN_NOTE
    assert not rig.viewer.dock.isHidden()


def test_a_window_that_cannot_be_read_takes_it_as_any_lens(
    rig, post, monkeypatch  # noqa: F811
):
    rig.start()
    post(_plain(40.0))
    rig.edit(41.0)
    _raise_once(monkeypatch, rig.viewer, "_state")
    post(_run_lens(50.0))
    assert rig.shown() == 50.0
    assert rig.note() == KEPT_NOTE


def test_the_start_up_lens_itself_is_not_loaded_again(rig, post):  # noqa: F811
    rig.start()
    optic = rig.connector.get_optic()
    wire = json.loads(json.dumps(json_safe(optic.to_dict())))
    rig.viewer._base = None  # nothing agreed yet
    post(_marked({"event": "lens", "optic": wire}))
    assert rig.connector.get_optic() is optic
    assert rig.viewer._base is not None


def test_a_base_that_could_not_be_read_is_no_edit(
    rig, post, monkeypatch  # noqa: F811
):
    rig.start()
    post(_plain(40.0))
    rig.viewer._base = None
    _raise_once(monkeypatch, rig.viewer, "_state")  # inside _ensure_base()
    post(_run_lens(50.0))
    assert rig.shown() == 50.0
    assert _line(rig) == ""


@pytest.mark.parametrize("way", ["plain then zoom", "zoom then plain"])
def test_a_zoom_and_its_first_position_are_not_the_same(rig, post, way):  # noqa: F811
    rig.start()
    plain = {"event": "lens", "optic": _lens(row=ROWS[0])}
    first, then = (plain, _event()) if way == "plain then zoom" else (_event(), plain)
    post(first)
    optic = rig.connector.get_optic()
    post(_marked(then))
    assert rig.connector.get_optic() is not optic
    table = rig.viewer._panel.table()
    assert (table is not None) is (way == "plain then zoom")


def test_a_zoom_that_differs_in_another_position_is_shown(rig, post):  # noqa: F811
    rig.start()
    post(_event())
    newer = [ROWS[0], ROWS[1], [9.0, ROWS[2][1]]]
    post(_marked(_event(gaps=newer)))
    assert [list(row) for row in rig.viewer._panel.table().gaps] == newer
    assert list(rig.viewer._panel.table().names) == NAMES


def test_a_run_lens_that_cannot_be_read_is_a_missed_lens(rig, post):  # noqa: F811
    rig.start()
    post(_plain(40.0))
    post(_marked(BAD))
    assert _line(rig) == viewer_module.BAD_LENS_NOTE
    assert rig.viewer._apply_failed is True
    assert rig.reply(rig.ask())["why"] == "failed"
    optic = rig.connector.get_optic()
    post(_run_lens(40.0))
    assert rig.connector.get_optic() is optic
    assert _line(rig) == ""
    assert rig.viewer._apply_failed is False
    assert rig.pull() == ("unchanged", 40.0, 0)


@pytest.mark.parametrize("mark", [1, "yes"])
def test_only_true_is_the_mark(rig, post, mark):  # noqa: F811
    rig.start()
    post(_plain(40.0))
    rig.edit(41.0)
    post(_plain(50.0, for_run=mark))
    assert rig.shown() == 50.0
    assert rig.note() == KEPT_NOTE


# -- a real session and a real window -----------------------------------------


@pytest.fixture
def together(tmp_path, make_viewer, pump_until, watch_window, monkeypatch):
    """A real session and window, and a Monte Carlo that waits to be let go."""
    watch_window.connector.new_system()
    viewer = make_viewer(tmp_path)
    session = DesignSession(tmp_path)
    connector = watch_window.connector
    running, go = threading.Event(), threading.Event()
    real = MonteCarlo.run

    def held(self, *args, **kwargs):
        running.set()
        assert go.wait(TIMEOUT)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(MonteCarlo, "run", held)

    class Together:
        def __init__(self) -> None:
            self.viewer = viewer
            self.session = session
            self.connector = connector

        def call(self, action):
            return _call(pump_until, action)

        def count(self) -> int:
            return len(connector.get_optic().surfaces)

        def radius(self) -> float:
            return float(connector.get_optic().surfaces.radii[1])

        def wait(self, predicate) -> None:
            assert pump_until(predicate, TIMEOUT)

        def load(self, sample: str) -> str:
            handle = self.call(lambda: session.load_lens(sample=sample))["handle"]
            count = len(session._get(handle).surfaces)
            radius = float(session._get(handle).surfaces.radii[1])
            self.wait(lambda: (self.count(), self.radius()) == (count, radius))
            return handle

        def edit(self, radius: float) -> None:
            connector.get_optic().updater.set_radius(radius, 1)
            connector.notify_change()

        def tolerance(self, handle: str, seen) -> None:
            """Run on ``handle``; ``seen()`` must hold while it runs and after."""
            running.clear()
            go.clear()
            worker = threading.Thread(
                target=lambda: session.tolerance_monte_carlo(
                    handle,
                    [{"type": "rms_spot_size", "Hx": 0.0, "Hy": 0.0}],
                    table={"thickness": 0.02},
                    trials=5,
                ),
                daemon=True,
            )
            worker.start()
            try:
                self.wait(lambda: running.is_set() and viewer.run_state == "running")
                self.wait(lambda: not viewer._queue and seen())
            finally:
                go.set()
            self.wait(lambda: not worker.is_alive() and viewer.run_state == "idle")
            self.wait(lambda: not viewer._queue)
            assert seen()

    yield Together()
    go.set()
    session.close()


def test_the_window_shows_the_lens_that_runs(together):
    first = together.load("CookeTriplet")
    together.load("DoubleGauss")
    count = len(together.session._get(first).surfaces)
    together.tolerance(first, lambda: together.count() == count)


def test_a_run_on_another_lens_leaves_an_edited_one(together):
    first = together.load("CookeTriplet")
    second = together.load("DoubleGauss")
    count = len(together.session._get(second).surfaces)
    together.edit(77.0)
    together.tolerance(
        first,
        lambda: (
            (together.count(), together.radius()) == (count, 77.0)
            and together.viewer.status_label.text() == RUN_NOTE
        ),
    )


def test_a_run_on_the_edited_lens_says_the_edit_is_not_in_it(together):
    together.load("DoubleGauss")
    first = together.load("CookeTriplet")
    together.edit(23.0)
    together.tolerance(
        first,
        lambda: (
            together.radius() == 23.0
            and together.viewer.status_label.text() == RUN_NOTE
        ),
    )
    result = together.call(together.session.get_viewer_lens)
    assert result["source"] == "edited"
    handle = result["handle"]
    assert float(together.session._get(handle).surfaces.radii[1]) == 23.0


def test_a_run_on_the_handed_over_edit_shows_it(together):
    together.load("CookeTriplet")
    together.edit(23.0)
    together.load("DoubleGauss")  # the edit is kept
    third = together.call(together.session.get_viewer_lens)["handle"]
    assert together.radius() != 23.0
    together.tolerance(third, lambda: together.radius() == 23.0)


def test_a_run_after_a_setup_shows_its_own_lens(together):
    first = together.load("CookeTriplet")
    second = together.load("DoubleGauss")
    done = together.call(
        lambda: together.session.setup_viewer_optimizer(
            first, ONE_RADIUS, [RMS], floors=None
        )
    )
    assert done["sent"]
    count = len(together.session._get(first).surfaces)
    together.wait(lambda: together.count() == count)
    count = len(together.session._get(second).surfaces)
    together.tolerance(second, lambda: together.count() == count)
