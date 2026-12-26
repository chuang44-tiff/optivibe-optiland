"""The window's Optimization panel follows the agent's run.

A fake agent sends ``setup``, ``step``, ``run`` and ``lens`` events to a real
viewer on the shared window; what Optiland's own panel, monitor and
optimization service hold afterwards is what is pinned.
"""

from __future__ import annotations

import contextlib
import functools
import json
import sys
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

import optiland.backend as be  # noqa: E402
from optiland import operand_registry  # noqa: E402
from optiland.optic import Optic  # noqa: E402
from optiland.optimization.operand.operand import METRIC_DICT  # noqa: E402

from optivibe_optiland import viewer as viewer_module  # noqa: E402
from optivibe_optiland._compat import json_safe  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

TIMEOUT = 20.0
NOTHING = "Optimization panel: nothing from the agent yet"
AGENTS = "Optimization panel: the agent's setup."
DEFAULT_MERIT = (
    " The default merit is part of this run and has no row there, so Run would"
    " not repeat it."
)
NOT_KEPT = " The result was not kept."
YOURS = "Optimization panel: your setup."
BAD_SETUP = "viewer: the agent's optimizer setup could not be shown"
NAN = float("nan")
BIG = 10**400


def _emptied(count: int, kept: bool = True) -> str:
    text = f"Optimization panel: emptied, the lens now has {count} surfaces."
    return text + (" Your setup is kept." if kept else "")


def _made_for(then: int, now: int) -> str:
    return (
        f"{YOURS} Made for {then} surfaces, this lens has {now}:"
        " check the surface numbers."
    )


# --- helpers -------------------------------------------------------------------


@pytest.fixture(scope="module")
def lenses(tmp_path_factory) -> dict:
    """Wire-shaped lenses by number of surfaces, and one more of 8 surfaces."""
    session = DesignSession(tmp_path_factory.mktemp("lenses"))

    def wire(handle):
        lens = session._get(handle)  # with what a Run needs
        lens.wavelengths.add(value=0.55, is_primary=True)
        lens.set_aperture("EPD", 4.0)
        lens.fields.set_type("angle")
        lens.fields.add(y=0.0)
        lens.surfaces.stop_index = 2
        lens.updater.update()  # solves; beam heights are not part of the dict
        return json.loads(json.dumps(json_safe(lens.to_dict())))

    try:
        made = {}
        for count in (5, 7, 8, 9):
            handle = session.new_lens()["handle"]
            for i in range(count - 2):
                session.insert_surface(handle, 1 + i, 40.0 + 3 * i, 2.0, "N-BK7")
            made[count] = wire(handle)
        session.set_surface(handle, 1, radius=31.0)
        handle = session.new_lens()["handle"]
        for i in range(6):
            session.insert_surface(handle, 1 + i, 70.0 + 3 * i, 2.0, "N-BK7")
        made["other"] = wire(handle)
    finally:
        session.close()
    return made


@pytest.fixture
def rig(tmp_path, make_viewer, make_agent, pump_until, watch_window, lenses):
    """A linked viewer over an 8-surface lens, empty tables, a finished monitor."""
    connector = watch_window.connector
    connector.load_optic_from_object(Optic.from_dict(lenses[8]))
    connector.set_modified(False)
    service = connector.optimization_service
    service.restore(None)
    monitor = watch_window.panel_manager.optimization_panel.monitor
    monitor.begin_run(["sentinel"], [0.0])
    monitor.finish("finished")
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    agent.hello()
    rig = Rig(viewer, agent, connector, service, monitor, pump_until, lenses)
    rig.send()
    yield rig
    service.restore(None)


class Rig:
    """One viewer, its fake agent and what they are checked against."""

    def __init__(self, viewer, agent, connector, service, monitor, until, lenses):
        self.viewer = viewer
        self.agent = agent
        self.connector = connector
        self.service = service
        self.monitor = monitor
        self.pump_until = until
        self.lenses = lenses
        self.count = 0

    def post(self, *events) -> None:
        """Send events in one packet and wait until the viewer has read them."""
        self.count += 1
        tool = f"sync-{self.count}"
        done = {"event": "call", "tool": tool, "ok": True, "code": None}
        lines = [json.dumps(event) + "\n" for event in (*events, done)]
        self.agent.send_raw("".join(lines).encode())
        assert self.pump_until(
            lambda: self.viewer.call_label.text() == f"tool: {tool} (ok)", TIMEOUT
        ), "the viewer never read the packet"

    def send(self, *events) -> None:
        """Post events and wait until nothing is left waiting."""
        self.post(*events)
        assert self.pump_until(lambda: not self.viewer._queue, TIMEOUT)

    def lens(self, key) -> dict:
        return {"event": "lens", "handle": "lens-1", "optic": self.lenses[key]}

    def tables(self) -> tuple[list, list]:
        data = self.service.capture()
        return data["variables"], data["operands"]

    def person(self, surface: int = 6, maxiter: int = 77) -> dict:
        """Put a setup of the person's own into the panel; what it captures."""
        self.service.restore(
            {
                "variables": [
                    {
                        "type": "radius",
                        "surface_number": surface,
                        "min_val": 5.0,
                        "max_val": 500.0,
                    }
                ],
                "operands": [
                    {
                        "type": "rms_spot_size",
                        "category": "Ray",
                        "target": 0.0,
                        "weight": 3.0,
                        "input_data": {"surface_number": -1, "Hx": 0.0, "Hy": 1.0},
                    }
                ],
                "optimizer": "LeastSquares",
                "settings": {"maxiter": maxiter, "tol": 1e-5},
            }
        )
        return self.service.capture()

    def click(self) -> None:
        self.viewer.bring_back_button.click()

    def label(self) -> str:
        return self.viewer.setup_label.text()

    def cell(self, row: int, column: int) -> str:
        return self.monitor.tblVars.item(row, column).text()


def _setup(surfaces: int = 8, **changes) -> dict:
    """A ``setup`` event as the session sends it."""
    return {
        "event": "setup",
        "handle": "lens-1",
        "variables": [
            {"type": "radius", "surface_number": 1, "min_val": 10.0, "max_val": 90.0},
            {"type": "thickness", "surface_number": 2},
            {"type": "asphere_coeff", "surface_number": 3, "coeff_number": 1},
        ],
        "operands": [
            {"type": "f2", "weight": 2.0, "target": 50.0, "input_data": {}},
            {
                "type": "center_thickness",
                "weight": 200.0,
                "min_val": 1.0,
                "input_data": {"surface_number": 1},
            },
        ],
        "start": [40.0, 2.0, 0.0],
        "merit": 4.0,
        "surfaces": surfaces,
        "default_merit": None,
        **changes,
    }


def _step(**changes) -> dict:
    return {
        "event": "step",
        "handle": "lens-1",
        "iter": 3,
        "merit": 2.0,
        "optic": None,
        "values": [41.0, 2.5, 0.001],
        "evals": 12,
        **changes,
    }


def _end(**changes) -> dict:
    return {
        "event": "run",
        "state": "end",
        "tool": "optimize",
        "stop_reason": "converged",
        "merit": 1.25,
        "kept": True,
        **changes,
    }


START = {"event": "run", "state": "start", "tool": "optimize", "stop_reason": None}


def _raised(monkeypatch) -> list:
    """Collect what a Qt slot raised."""
    seen: list = []
    monkeypatch.setattr(sys, "excepthook", lambda *args: seen.append(args[1]))
    return seen


def _agent_tables(rig) -> None:
    variables, operands = rig.tables()
    assert [v["type"] for v in variables] == ["radius", "thickness", "asphere_coeff"]
    assert [o["type"] for o in operands] == ["f2", "center_thickness"]


# --- an agent lens -------------------------------------------------------------


@pytest.mark.parametrize("which", ["good", "bad"])
def test_an_agent_lens_keeps_the_whole_setup(rig, which):
    before = rig.person()
    assert before["optimizer"] == "LeastSquares"
    assert before["settings"]["maxiter"] == 77
    bad = {"event": "lens", "optic": {"nonsense": 1}}
    rig.send(rig.lens("other") if which == "good" else bad)
    assert rig.service.capture() == before
    assert rig.viewer._kept_setups == []
    assert rig.label() == NOTHING


@pytest.mark.parametrize("count, surface", [(5, 6), (7, 1), (9, 6)])
def test_another_number_of_surfaces_empties_and_keeps_the_persons_setup(
    rig, count, surface, monkeypatch
):
    raised = _raised(monkeypatch)
    before = rig.person(surface)
    rig.send(rig.lens(count))
    after = rig.service.capture()
    assert (after["variables"], after["operands"]) == ([], [])
    assert after["optimizer"] == before["optimizer"]
    assert after["settings"] == before["settings"]
    assert rig.label() == _emptied(count)
    assert not rig.viewer.bring_back_button.isHidden()
    rig.click()
    assert rig.service.capture() == before
    assert rig.label() == _made_for(8, count)
    assert rig.viewer.bring_back_button.isHidden()
    assert raised == []


def test_another_number_of_surfaces_drops_an_agents_setup(rig):
    rig.send(_setup())
    rig.send(rig.lens(9))
    assert rig.tables() == ([], [])
    assert rig.viewer._kept_setups == []
    assert rig.viewer.bring_back_button.isHidden()
    assert rig.label() == _emptied(9, kept=False)


def test_empty_tables_leave_the_label_as_it_was(rig):
    assert rig.label() == NOTHING
    rig.send(rig.lens(9))
    assert rig.label() == NOTHING
    rig.person(1)
    rig.send(rig.lens(7))
    rig.send(rig.lens(5))
    assert rig.label() == _emptied(7)


def test_a_setup_that_came_before_its_lens_stays(rig):
    rig.send(_setup(surfaces=9))
    rig.send(_step(optic=rig.lenses[9]))
    assert rig.connector.get_surface_count() == 9
    _agent_tables(rig)


# --- the agent's setup and the button --------------------------------------------


def test_the_button_brings_back_exactly_the_persons_setup(rig):
    before = rig.person()
    rig.send(_setup())
    _agent_tables(rig)
    shown = rig.service.capture()
    assert shown["optimizer"] == before["optimizer"]
    assert shown["settings"] == before["settings"]
    assert shown["operands"][0]["category"] == "Paraxial"
    assert shown["variables"][0]["max_val"] == 90.0
    rig.click()
    assert rig.service.capture() == before
    assert rig.label() == YOURS
    assert rig.viewer.bring_back_button.isHidden()


def _kept_surfaces(rig) -> list:
    return [
        tables["variables"][0]["surface_number"]
        for tables, _count in rig.viewer._kept_setups
    ]


def test_kept_setups_rotate_without_duplicates(rig):
    for surface in (1, 2):
        rig.person(surface)
        rig.send(_setup())
    assert _kept_surfaces(rig) == [2, 1]
    rig.person(3)
    rig.click()
    assert rig.tables()[0][0]["surface_number"] == 2
    assert _kept_surfaces(rig) == [1, 3]
    rig.person(3)  # equal to a kept one: it moves, it is not doubled
    rig.send(_setup())
    assert _kept_surfaces(rig) == [3, 1]


def test_the_ninth_kept_setup_drops_the_oldest_and_the_button_loses_none(rig):
    for surface in range(11, 20):
        rig.person(surface)
        rig.send(_setup())
    assert viewer_module.MAX_KEPT == 8
    assert _kept_surfaces(rig) == [19, 18, 17, 16, 15, 14, 13, 12]
    rig.person(2)
    rig.click()
    assert rig.tables()[0][0]["surface_number"] == 19
    assert _kept_surfaces(rig) == [18, 17, 16, 15, 14, 13, 12, 2]


def test_a_kept_setup_remembers_its_surfaces_over_a_second_round(rig):
    rig.person()
    rig.send(rig.lens(9))
    rig.click()
    assert rig.label() == _made_for(8, 9)
    rig.send(_setup(surfaces=9))
    rig.click()
    assert rig.label() == _made_for(8, 9)


def test_a_setup_brought_back_stays_through_a_lens_of_the_same_count(rig):
    before = rig.person()
    rig.send(rig.lens(9))
    rig.click()
    assert rig.label() == _made_for(8, 9)
    rig.send(rig.lens(9))
    assert rig.service.capture() == before


def test_an_agent_setup_that_cannot_be_put_in_changes_nothing(rig, monkeypatch):
    before = rig.person()

    def refuse(data):
        raise ValueError("Malformed optimization setup.")

    monkeypatch.setattr(rig.service, "restore", refuse)
    rig.send(_setup())
    assert rig.viewer._kept_setups == []
    assert rig.viewer.bring_back_button.isHidden()
    assert rig.label() == NOTHING
    assert "ValueError" in rig.viewer.status_label.text()
    assert rig.service.capture() == before


def test_a_setup_that_cannot_be_brought_back_stays_in_front(rig, monkeypatch):
    for surface in (1, 2):
        rig.person(surface)
        rig.send(_setup())
    tables = rig.tables()

    def refuse(data):
        raise ValueError("Malformed optimization setup.")

    monkeypatch.setattr(rig.service, "restore", refuse)
    rig.click()
    assert _kept_surfaces(rig) == [2, 1]
    assert rig.tables() == tables
    assert "ValueError" in rig.viewer.status_label.text()
    assert rig.label() == AGENTS


@pytest.mark.parametrize("why", ["optimizer", "dialog"])
def test_the_button_does_nothing_while_the_window_is_busy(
    rig, why, watch_window, monkeypatch
):
    from PySide6.QtWidgets import QDialog

    rig.person()
    rig.send(_setup())
    dialog = QDialog(watch_window)
    if why == "optimizer":
        monkeypatch.setattr(rig.connector, "is_optimization_running", lambda: True)
    else:
        dialog.setModal(True)
        dialog.show()
        assert rig.pump_until(rig.viewer._modal_open, TIMEOUT)
    try:
        rig.click()
    finally:
        dialog.close()
    _agent_tables(rig)
    assert _kept_surfaces(rig) == [6]


def test_only_an_edited_agent_setup_is_kept(rig):
    rig.send(_setup())
    rig.send(_setup(variables=[{"type": "conic", "surface_number": 1}], start=None))
    assert rig.viewer._kept_setups == []
    rig.connector.add_optimization_variable({"type": "radius", "surface_number": 4})
    rig.send(_setup())
    assert [len(t["variables"]) for t, _n in rig.viewer._kept_setups] == [2]


def test_a_setup_and_the_button_leave_the_window_as_it_was(rig, watch_window):
    rig.person()
    rig.connector.set_modified(False)
    dock = watch_window.panel_manager.optimization_dock

    def state():
        return (
            rig.connector.is_modified(),
            rig.connector._undo_redo_manager.can_undo(),
            dock.isHidden(),
            dock.visibleRegion().isEmpty(),
        )

    before = state()
    for act in (lambda: rig.send(_setup()), rig.click):
        act()
        assert state() == before
        rig.send({"event": "request", "id": rig.count, "what": "lens"})
        assert rig.pump_until(lambda: bool(rig.agent.received_lines()), TIMEOUT)
        assert json.loads(rig.agent.received_lines()[-1])["source"] == "unchanged"


def test_extra_wire_fields_do_not_reach_the_panel(rig):
    rig.send(
        _setup(
            variables=_variable(mine=1),
            operands=_operand(mine=2, input_data={"optic": "x", "Hx": 0.0}),
        )
    )
    variables, operands = rig.tables()
    assert variables == [{"type": "radius", "surface_number": 1}]
    assert operands == [
        {"type": "f2", "input_data": {"Hx": 0.0}, "category": "Paraxial"}
    ]


def test_an_operand_of_no_known_kind_has_an_empty_category(rig):
    rig.send(_setup(operands=_operand(type="no_such_operand")))
    assert rig.tables()[1][0]["category"] == ""


def test_a_persons_setup_of_operands_only_is_kept(rig):
    operand = {"type": "f2", "category": "Paraxial", "target": 9.0, "weight": 1.0}
    rig.service.restore({"variables": [], "operands": [operand]})
    before = rig.service.capture()
    rig.send(rig.lens(9))
    assert rig.label() == _emptied(9)
    rig.click()
    assert rig.service.capture() == before


def test_the_setup_the_panel_already_holds_is_not_kept_again(rig):
    rig.person()
    rig.send(_setup())
    rig.person()
    rig.click()
    assert rig.viewer._kept_setups == []
    assert rig.viewer.bring_back_button.isHidden()


def test_a_list_valued_setup_brought_back_keeps_its_surfaces(rig):
    rig.service.add_variable(
        {"type": "radius", "surface_number": 1, "coeff_index": [0, 1]}
    )
    rig.send(rig.lens(9))
    rig.click()
    rig.send(_setup(surfaces=9))
    assert [count for _tables, count in rig.viewer._kept_setups] == [8]


def test_a_lens_that_fails_after_its_load_leaves_the_setup(rig, monkeypatch):
    before = rig.person()
    real, calls = viewer_module._lens_text, []

    def second_fails(optic):
        calls.append(optic)
        if len(calls) == 2:  # the loaded lens, read back after the load
            raise ValueError("this lens cannot be read")
        return real(optic)

    monkeypatch.setattr(viewer_module, "_lens_text", second_fails)
    rig.send(rig.lens("other"))
    assert rig.viewer.status_label.text() == viewer_module.BAD_LENS_NOTE
    assert rig.service.capture() == before


# --- the monitor -----------------------------------------------------------------


def test_setup_step_and_end_in_one_packet_reach_the_monitor(rig):
    rig.send(START, _setup(), _step(optic=rig.lenses["other"]), _end(kept=False))
    assert [rig.cell(row, 0) for row in range(3)] == [
        "S1 radius",
        "S2 thickness",
        "S3 asphere_coeff[1]",
    ]
    assert [rig.cell(0, column) for column in (1, 2)] == ["40", "41"]
    assert rig.monitor.lblStatus.text() == "Finished"
    assert rig.monitor.lblMerit.text() == "1.25"
    assert rig.monitor.lblChange.text() == "-68.8 % vs start"
    assert rig.monitor.lblProgress.text().startswith("12 evals")
    assert rig.label() == AGENTS + NOT_KEPT
    _agent_tables(rig)


def test_a_cancelled_run_shows_stopped(rig):
    rig.send(START, _setup(), _end(stop_reason="cancelled", merit=None, kept=None))
    assert rig.monitor.lblStatus.text() == "Stopped"
    assert rig.label() == AGENTS


@pytest.mark.parametrize("how", ["lost", "listen_off", "dropped", "stop_ack"])
def test_a_run_nobody_will_end_shows_stopped(rig, how, monkeypatch):
    rig.send(START, _setup())
    assert rig.monitor.lblStatus.text() == "Running"
    if how == "lost":
        rig.agent.close()
    elif how == "listen_off":
        rig.viewer.listen_button.click()
    elif how == "dropped":
        monkeypatch.setattr(viewer_module, "MAX_VIEWER_LINE_BYTES", 10)
        rig.agent.send_raw(b"x" * 100 + b"\n")
    else:
        rig.agent.send({"event": "stop_ack", "active": False})
    assert rig.pump_until(lambda: rig.monitor.lblStatus.text() == "Stopped", TIMEOUT)


@pytest.mark.parametrize("signal", ["stateChanged", "failed"])
def test_the_persons_own_run_takes_the_monitor(rig, signal, monkeypatch):
    rig.send(START, _setup())
    getattr(rig.service, signal).emit("running")
    status = rig.monitor.lblStatus.text()
    rig.send(_step(), _end(merit=0.5))
    assert rig.cell(0, 2) == "40"
    assert rig.monitor.lblMerit.text() == "4"
    assert rig.monitor.lblStatus.text() == status
    rig.monitor.begin_run(["mine"], [1.0])
    monkeypatch.setattr(rig.connector, "is_optimization_running", lambda: True)
    rig.post(_setup(), _step())
    assert rig.monitor.tblVars.rowCount() == 1
    assert rig.cell(0, 2) == "1"


def test_the_persons_run_is_not_shown_as_stopped(rig):
    rig.send(START, _setup())
    rig.service.stateChanged.emit("running")
    assert rig.monitor.lblStatus.text() == "Running"


def test_a_step_shows_the_time_since_the_setup(rig, monkeypatch):
    now = [1000.0]

    class Clock:
        """The viewer's ``time``, with a ``monotonic`` the test sets."""

        def monotonic(self):
            return now[0]

        def __getattr__(self, name):
            return getattr(time, name)

    # the name in the viewer only: the waits here keep the real clock
    monkeypatch.setattr(viewer_module, "time", Clock())
    rig.send(START, _setup(merit=None))
    now[0] = 1002.5
    rig.send(_step())
    assert rig.monitor.lblProgress.text().endswith(" 2.5 s")


@pytest.mark.parametrize(
    "values", [[41.0, 2.5], [41.0, None, 1.0], [41.0, "2", 1.0], None, [BIG, 1, 1]]
)
def test_a_bad_values_list_is_left_and_the_rest_counts(rig, values, monkeypatch):
    raised = _raised(monkeypatch)
    rig.send(START, _setup(), _step(values=values))
    assert [rig.cell(row, 2) for row in range(3)] == ["40", "2", "0"]
    assert rig.monitor.lblMerit.text() == "2"
    assert raised == []


@pytest.mark.parametrize("evals", [None, True, -1, 2**53 + 1, BIG, "12", 1.5])
def test_bad_evals_are_left_and_the_rest_counts(rig, evals, monkeypatch):
    raised = _raised(monkeypatch)
    rig.send(START, _setup(), _step(evals=evals))
    assert "evals" not in rig.monitor.lblProgress.text()
    assert rig.monitor.lblMerit.text() == "2"
    assert rig.cell(0, 2) == "41"
    assert raised == []


@pytest.mark.parametrize("merit", [None, "2", True, NAN, BIG])
def test_a_bad_merit_is_left_and_the_rest_counts(rig, merit, monkeypatch):
    raised = _raised(monkeypatch)
    rig.send(START, _setup(), _step(merit=merit), _end(merit=merit))
    assert rig.monitor.lblMerit.text() == "4"
    assert rig.cell(0, 2) == "41"
    assert rig.monitor.lblStatus.text() == "Finished"
    assert raised == []


def test_a_start_that_cannot_be_read_shows_a_dash(rig, monkeypatch):
    raised = _raised(monkeypatch)
    rig.send(START, _setup(start=["a", BIG, 2.0], merit=BIG))
    assert [rig.cell(row, 1) for row in range(3)] == ["—", "—", "2"]
    assert rig.monitor.lblMerit.text() == "—"
    rig.send(_setup(start=[1.0]))
    assert [rig.cell(row, 1) for row in range(3)] == ["—", "—", "—"]
    _agent_tables(rig)
    assert raised == []


# --- the queue -------------------------------------------------------------------


def test_a_busy_window_holds_the_newest_setup_behind_the_lens(rig, monkeypatch):
    busy = [True]
    monkeypatch.setattr(rig.connector, "is_optimization_running", lambda: busy[0])
    first = _setup(variables=[{"type": "conic", "surface_number": 1}], start=None)
    rig.post(first, rig.lens(9), _setup())
    assert rig.tables() == ([], [])
    assert [item[0] for item in rig.viewer._queue] == ["optic", "setup"]
    rig.post({"event": "request", "id": 5, "what": "lens"})
    assert rig.pump_until(lambda: bool(rig.agent.received_lines()), TIMEOUT)
    assert json.loads(rig.agent.received_lines()[-1])["why"] == "busy"
    busy[0] = False
    assert rig.pump_until(lambda: not rig.viewer._queue, TIMEOUT)
    assert rig.connector.get_surface_count() == 9
    _agent_tables(rig)


def test_a_setup_alone_waits_while_the_window_is_busy(rig, monkeypatch):
    busy = [True]
    monkeypatch.setattr(rig.connector, "is_optimization_running", lambda: busy[0])
    rig.post(_setup(), {"event": "request", "id": 5, "what": "lens"})
    assert rig.pump_until(lambda: bool(rig.agent.received_lines()), TIMEOUT)
    assert json.loads(rig.agent.received_lines()[-1])["why"] == "busy"
    assert rig.tables() == ([], [])
    assert [item[0] for item in rig.viewer._queue] == ["setup"]
    busy[0] = False
    assert rig.pump_until(lambda: not rig.viewer._queue, TIMEOUT)
    _agent_tables(rig)


# --- a bad setup -----------------------------------------------------------------


def _variable(**changes) -> list:
    return [{"type": "radius", "surface_number": 1, **changes}]


def _operand(**changes) -> list:
    return [{"type": "f2", "input_data": {}, **changes}]


BAD = {
    "variables not a list": {"variables": 5},
    "no variable": {"variables": []},
    "61 variables": {"variables": _variable() * 61},
    "variable not a dict": {"variables": ["radius"]},
    "variable type": {"variables": _variable(type=5)},
    "variable without surface": {"variables": [{"type": "radius"}]},
    "coeff bool": {"variables": _variable(coeff_number=True)},
    "coeff null": {"variables": _variable(coeff_number=None)},
    "input huge": {"operands": _operand(input_data={"a": BIG})},
    "surface text": {"variables": _variable(surface_number="1")},
    "surface bool": {"variables": _variable(surface_number=True)},
    "coeff float": {"variables": _variable(coeff_number=1.5)},
    "variable min text": {"variables": _variable(min_val="1")},
    "variable max bool": {"variables": _variable(max_val=True)},
    "variable max huge": {"variables": _variable(max_val=BIG)},
    "operands not a list": {"operands": 5},
    "501 operands": {"operands": _operand() * 501},
    "operand not a dict": {"operands": [3]},
    "operand type": {"operands": _operand(type=None)},
    "target null": {"operands": _operand(target=None)},
    "weight nan": {"operands": _operand(weight=NAN)},
    "operand min bool": {"operands": _operand(min_val=False)},
    "operand max inf": {"operands": _operand(max_val=float("inf"))},
    "input not a dict": {"operands": _operand(input_data=[1])},
    "input missing": {"operands": [{"type": "f2"}]},
    "input nan": {"operands": _operand(input_data={"a": [{"b": NAN}]})},
    "surfaces bool": {"surfaces": True},
    "surfaces float": {"surfaces": 8.0},
}


@pytest.mark.parametrize("name", list(BAD))
def test_a_bad_setup_changes_nothing_but_the_note(rig, name, monkeypatch):
    raised = _raised(monkeypatch)
    rig.person()
    rig.send(START, _setup())
    tables, kept = rig.service.capture(), list(rig.viewer._kept_setups)
    rig.send(_setup(**BAD[name]))
    assert rig.viewer.status_label.text() == BAD_SETUP
    assert rig.service.capture() == tables
    assert rig.viewer._kept_setups == kept
    assert rig.label() == AGENTS
    assert rig.monitor.lblStatus.text() == "Stopped"
    assert rig.monitor.tblVars.rowCount() == 3
    assert raised == []


# --- the label, and a window that lacks a part -------------------------------------


def test_the_added_sentences_go_with_the_next_setup_and_the_button(rig):
    from PySide6.QtCore import Qt

    assert rig.viewer.setup_label.textFormat() == Qt.TextFormat.PlainText
    rig.person()
    rig.send(START, _setup(default_merit={"kind": "spot"}), _end(kept=False))
    assert rig.label() == AGENTS + DEFAULT_MERIT + NOT_KEPT
    rig.send(_setup())
    assert rig.label() == AGENTS
    rig.send(_end(kept=True))
    assert rig.label() == AGENTS
    rig.send(_end(kept=False))  # that run's end was dealt with
    assert rig.label() == AGENTS
    rig.send(_setup(), _end(kept=False))
    assert rig.label() == AGENTS + NOT_KEPT
    rig.send(_end(kept=False))  # said once
    assert rig.label() == AGENTS + NOT_KEPT
    rig.send(_setup(default_merit="spot"))  # not a dict: no sentence
    assert rig.label() == AGENTS
    rig.click()
    assert rig.label() == YOURS
    rig.send(_end(kept=False))
    assert rig.label() == YOURS


@pytest.mark.parametrize("missing", ["panel", "service"])
def test_a_window_without_a_part_still_follows(rig, watch_window, missing, monkeypatch):
    raised = _raised(monkeypatch)
    with monkeypatch.context() as patch:
        if missing == "panel":
            patch.setattr(watch_window.panel_manager, "optimization_panel", None)
        else:
            patch.setattr(
                type(rig.connector), "optimization_service", property(lambda _: None)
            )
        # the setup last: a lens applied after it would clear whatever a note said
        step = _step(optic=rig.lenses["other"])
        rig.send(START, rig.lens("other"), step, _setup(), _end())
        assert rig.viewer.status_label.text() == ""
    if missing == "panel":
        _agent_tables(rig)
    assert raised == []


def test_a_window_without_the_service_is_not_asked_about_its_own_run(rig, monkeypatch):
    raised = _raised(monkeypatch)

    def no_service():
        raise AttributeError("this window has no optimization service")

    with monkeypatch.context() as patch:
        patch.setattr(
            type(rig.connector), "optimization_service", property(lambda _: None)
        )
        patch.setattr(rig.connector, "is_optimization_running", no_service)
        rig.post(START, _setup())
        assert rig.monitor.tblVars.rowCount() == 3
    assert raised == []


def test_the_queue_moves_on_a_window_without_the_service(rig, monkeypatch):
    def no_service():
        raise AttributeError("this window has no optimization service")

    with monkeypatch.context() as patch:
        patch.setattr(
            type(rig.connector), "optimization_service", property(lambda _: None)
        )
        patch.setattr(rig.connector, "is_optimization_running", no_service)
        request = {"event": "request", "id": 5, "what": "lens"}
        rig.send(START, _setup(), rig.lens("other"), request)
        assert rig.pump_until(lambda: bool(rig.agent.received_lines()), TIMEOUT)
        assert json.loads(rig.agent.received_lines()[-1])["ok"] is True
        assert rig.connector.get_optic().surfaces.radii[1] == 70.0
        assert rig.viewer.status_label.text() == ""


def test_a_lens_goes_in_without_a_note_on_a_window_without_the_service(
    rig, monkeypatch
):
    notes: list[str] = []
    real = rig.viewer._show_lens

    def show(optic):
        notes.append(rig.viewer.status_label.text())  # before the load ends
        real(optic)

    monkeypatch.setattr(rig.viewer, "_show_lens", show)
    with monkeypatch.context() as patch:
        patch.setattr(
            type(rig.connector), "optimization_service", property(lambda _: None)
        )
        rig.send(rig.lens("other"))
    assert notes == [""]


def test_a_viewer_is_built_on_a_window_without_the_service(
    rig, make_viewer, tmp_path, monkeypatch
):
    root = tmp_path / "second"
    root.mkdir()
    with monkeypatch.context() as patch:
        patch.setattr(
            type(rig.connector), "optimization_service", property(lambda _: None)
        )
        assert make_viewer(root).path.exists()


def test_a_monitor_that_goes_away_mid_run_is_left_alone(rig, watch_window, monkeypatch):
    raised = _raised(monkeypatch)
    rig.send(START, _setup())
    with monkeypatch.context() as patch:
        patch.setattr(watch_window.panel_manager, "optimization_panel", None)
        rig.send(_step(optic=rig.lenses["other"]))
        rig.send(_end())
        assert rig.viewer.run_state == "idle"
    assert raised == []


@pytest.mark.parametrize("end", ["shutdown", "_abort_start_up"])
def test_after_the_viewer_is_gone_signals_and_button_do_nothing(rig, end):
    rig.person()
    rig.send(START, _setup())
    getattr(rig.viewer, end)()
    rig.viewer._following = True
    with contextlib.suppress(Exception):
        rig.service.stateChanged.emit("running")
    rig.service.failed.emit("x")
    assert rig.viewer._following is True
    rig.click()
    _agent_tables(rig)
    assert _kept_surfaces(rig) == [6]


# --- operands only the agent can evaluate --------------------------------------


def _only_agent(names: str) -> str:
    return (
        f" It uses {names}, which only the agent can evaluate: the panel shows Error"
        " there, and Run would fail."
    )


def _of_types(*types: str) -> list:
    """One operand row of each type, as a ``setup`` event carries them."""
    return [
        {"type": name, "weight": 1.0, "target": 0.0, "input_data": {}} for name in types
    ]


def _lateral(**changes) -> dict:
    """A setup with ``lateral_color`` twice and ``f2``."""
    rows = _of_types("lateral_color", "lateral_color", "f2")
    return _setup(operands=rows, **changes)


@pytest.mark.parametrize("how", ["same-packet", "after-the-setup"])
def test_an_operand_of_the_agents_own_is_named_before_not_kept(rig, how):
    # catches: a name said twice, and the sentences in another order
    setup = _lateral(default_merit={"kind": "spot"})
    if how == "same-packet":
        rig.send(START, setup, _end(kept=False))
    else:
        rig.send(START, setup)
        said = AGENTS + DEFAULT_MERIT + _only_agent("lateral_color")
        assert rig.label() == said
        rig.send(_end(kept=False))
    assert rig.label() == (
        AGENTS + DEFAULT_MERIT + _only_agent("lateral_color") + NOT_KEPT
    )


def test_optilands_own_operands_are_not_named(rig):
    rig.send(_setup(operands=_of_types(*METRIC_DICT)))
    assert [o["type"] for o in rig.tables()[1]] == list(METRIC_DICT)
    assert rig.label() == AGENTS


def test_an_operand_registered_in_this_process_is_still_the_agents(rig, monkeypatch):
    # catches: asking the registry of this process, or where a function comes
    # from; the window's Run happens in a process that knows neither
    def own(**_inputs) -> float:
        return 0.0

    @functools.wraps(METRIC_DICT["f2"])
    def wrapper(**inputs) -> float:
        return METRIC_DICT["f2"](**inputs)

    # the registry has no public way out again: the patch restores its dict
    with monkeypatch.context() as patch:
        for name, func in (
            ("own_fn", own),
            ("own_f2", METRIC_DICT["f2"]),
            ("own_wrap", wrapper),
        ):
            patch.setitem(operand_registry._registry, name, func)
        assert wrapper.__module__.startswith("optiland")
        # the names are read at import: read them again, with these registered
        patch.setattr(viewer_module, "_METRIC_NAMES", viewer_module._metric_names())
        rig.send(_setup(operands=_of_types("own_fn", "own_f2", "own_wrap")))
        assert rig.label() == AGENTS + _only_agent("own_fn, own_f2, own_wrap")


@pytest.mark.parametrize(
    "types, names",
    [
        (["x\n<b>y</b>", "a" * 41, "aa", "bb", "cc"], "?, aa, bb and 1 more"),
        ([""], "?"),
        (["aa\n"], "?"),
        (["a" * 40], "a" * 40),
        (["\u00e9"], "?"),
        (["1a"], "?"),
        (["_A1"], "_A1"),
        (["aa", "bb", "aa"], "aa, bb"),
    ],
    ids=[
        "five",
        "empty",
        "newline-at-the-end",
        "forty",
        "not-ascii",
        "leading-digit",
        "underscore-and-capital",
        "apart-repeats",
    ],
)
def test_a_name_from_the_wire_is_bounded(rig, types, names):
    from PySide6.QtCore import Qt

    rig.send(_setup(operands=_of_types(*types)))
    assert rig.label() == AGENTS + _only_agent(names)
    assert rig.viewer.setup_label.textFormat() == Qt.TextFormat.PlainText


def test_the_sentence_goes_with_the_next_setup(rig):
    rig.send(_lateral())
    assert rig.label() == AGENTS + _only_agent("lateral_color")
    rig.send(_setup())
    assert rig.label() == AGENTS


def test_the_sentence_goes_with_the_button(rig):
    rig.person()
    rig.send(_lateral())
    assert rig.label() == AGENTS + _only_agent("lateral_color")
    rig.click()
    assert rig.label() == YOURS


def test_names_that_cannot_be_read_name_nothing(rig, monkeypatch):
    monkeypatch.setattr(viewer_module, "_METRIC_NAMES", None)
    rig.send(_lateral())
    assert rig.label() == AGENTS
    assert rig.viewer.status_label.text() == ""
    assert [o["type"] for o in rig.tables()[1]] == ["lateral_color"] * 2 + ["f2"]


def test_the_names_are_optilands_or_none(monkeypatch):
    assert viewer_module._metric_names() == frozenset(METRIC_DICT)
    name = "optiland.optimization.operand.operand"
    with monkeypatch.context() as patch:
        patch.setattr(sys.modules[name], "METRIC_DICT", None)  # not a dict
        assert viewer_module._metric_names() is None
    monkeypatch.setitem(sys.modules, name, None)  # its import now fails
    assert viewer_module._metric_names() is None


@pytest.mark.usefixtures("numpy_entry")
def test_a_real_run_with_lateral_color_is_named(
    tmp_path, make_viewer, pump_until, watch_window
):
    viewer = make_viewer(tmp_path)
    session = DesignSession(tmp_path)

    def call(action):
        box: dict = {}

        def work() -> None:
            try:
                box["value"] = action()
            except BaseException as exc:  # noqa: BLE001 - reported below
                box["error"] = exc

        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        assert pump_until(lambda: not worker.is_alive(), 60.0), "call never ended"
        assert "error" not in box, box.get("error")
        return box["value"]

    try:
        handle = call(lambda: session.load_lens(sample="CookeTriplet"))["handle"]
        assert pump_until(lambda: viewer.connected, TIMEOUT)
        call(
            lambda: session.optimize(
                handle,
                [{"type": "radius", "surface": 1}],
                [
                    {
                        "name": "lateral_color",
                        "Hx": 0.0,
                        "Hy": 1.0,
                        "wavelength": 0.65,
                        "target": 0.0,
                    }
                ],
                floors=None,
                maxiter=3,
            )
        )
        said = AGENTS + _only_agent("lateral_color")
        assert pump_until(
            lambda: viewer.setup_label.text().startswith(said), TIMEOUT
        ), viewer.setup_label.text()
    finally:
        session.close()
        watch_window.connector.optimization_service.restore(None)


# --- the tolerancing and glass setups ------------------------------------------

BUTTON = "Bring back my tolerancing setup"
TOL_YOURS = "Tolerancing: your setup."
LISTS = ("rows", "criteria", "compensators")


def _taken_out(then: int, now: int) -> str:
    return (
        f"Tolerancing: your setup was made for {then} surfaces, so it was taken out"
        f" when the lens got {now}. It is kept: use the button below."
    )


def _tol_made_for(then: int, now: int) -> str:
    return (
        f"{TOL_YOURS} Made for {then} surfaces, this lens has {now}:"
        " check the surface numbers."
    )


def _tolerancing(surface: int = 1, trials: int = 55, lists: bool = True) -> dict:
    """A tolerancing setup with no default in any field."""
    filled = {
        "rows": [
            {
                "uid": f"r{surface}",
                "type": "radius",
                "target": {"surface_number": surface},
                "minus": -0.1,
                "plus": 0.2,
            }
        ],
        "criteria": [
            {
                "uid": f"c{surface}",
                "operand_type": "f2",
                "input_data": {},
                "label": "EFL",
                "budget": 0.5,
            }
        ],
        "compensators": [
            {
                "uid": f"k{surface}",
                "variable_type": "thickness",
                "kwargs": {"surface_number": surface},
                "min_val": 1.0,
                "max_val": 9.0,
            }
        ],
    }
    return {
        **(filled if lists else {name: [] for name in LISTS}),
        "quick_focus": False,
        "quick_focus_kwargs": {"tol": 0.001},
        "compensator_method": "least_squares",
        "compensator_tol": 1e-4,
        "test_wavelength": 0.55,
        "mc": {"trials": trials, "seed": 7, "workers": 2},
        "display_units": {"length": "um"},
    }


def _materials(catalog: str = "schott", results: int = 7) -> dict:
    """A glass setup with no default in any field."""
    from optiland_gui.services.materials_model import Palette

    return {
        "palette": Palette.from_dict({"catalogs": [catalog]}).to_dict(),
        "compensation": "raw",
        "strip_visible": True,
        "finder": {"max_results": results, "surfaces": [1, 3]},
        "vary": {"1": "model", "3": "substitute"},
    }


class Kept:
    """The rig plus the window's tolerancing and materials services."""

    def __init__(self, rig, panels):
        self.rig = rig
        self.viewer = rig.viewer
        self.send = rig.send
        self.panels = panels
        self.tol = panels.tolerancing_service
        self.mat = panels.materials_service

    def fill(self, **changes) -> tuple[dict, dict]:
        """The person's three setups go in; what tolerancing and glass capture."""
        self.rig.person()
        self.tol.restore(_tolerancing(**changes))
        self.mat.restore(_materials())
        self.rig.connector.set_modified(False)
        return self.tol.capture(), self.mat.capture()

    def press(self) -> None:
        self.viewer.bring_back_tolerancing_button.click()

    def label(self) -> str:
        return self.viewer.tolerance_label.text()

    def quiet(self) -> bool:
        """Whether neither the button nor the label shows."""
        return (
            self.viewer.bring_back_tolerancing_button.isHidden()
            and self.viewer.tolerance_label.isHidden()
        )

    def surfaces(self) -> list:
        """The surface of each kept tolerancing setup, first first."""
        return [
            lists["rows"][0]["target"]["surface_number"]
            for lists, _count in self.viewer._kept_tolerancing
        ]

    def status(self) -> str:
        return self.viewer.status_label.text()


def _lists(data: dict) -> dict:
    return {name: data[name] for name in LISTS}


@pytest.fixture
def kept(rig, watch_window):
    panels = watch_window.panel_manager
    services = (panels.tolerancing_service, panels.materials_service)
    for service in services:
        service.restore(None)
    yield Kept(rig, panels)
    for service in services:
        service.restore(None)


def test_the_filled_setups_have_no_default_left(kept):
    defaults = kept.tol.capture(), kept.mat.capture()
    for filled, default in zip(kept.fill(), defaults, strict=True):
        assert set(filled) == set(default)
        assert [key for key in filled if filled[key] == default[key]] == []
    mc = kept.tol.capture()["mc"]
    assert [key for key in mc if mc[key] == defaults[0]["mc"][key]] == []


def test_an_agent_lens_keeps_the_tolerancing_and_glass_setups(kept):
    tolerancing, materials = kept.fill()
    optimizer = kept.rig.service.capture()
    kept.send(kept.rig.lens("other"))
    assert kept.rig.connector.get_optic().surfaces.radii[1] == 70.0
    assert kept.tol.capture() == tolerancing
    assert kept.mat.capture() == materials
    assert kept.rig.service.capture() == optimizer
    assert not kept.rig.connector.is_modified()
    assert not kept.rig.connector._undo_redo_manager.can_undo()
    assert kept.quiet()
    assert kept.status() == ""


def _restores(kept, monkeypatch) -> list:
    """What the viewer restores: the load's own empties (None) left out."""
    calls: list = []
    for service in (kept.tol, kept.mat):
        real = service.restore

        def spy(data, real=real, name=service.name):
            if data is not None:
                calls.append(name)
            real(data)

        monkeypatch.setattr(service, "restore", spy)
    return calls


def test_a_lens_that_fails_before_its_load_touches_neither_setup(kept, monkeypatch):
    before = kept.fill()
    calls = _restores(kept, monkeypatch)
    kept.send({"event": "lens", "optic": {"nonsense": 1}})
    assert calls == []
    assert (kept.tol.capture(), kept.mat.capture()) == before


def test_a_lens_that_fails_after_its_load_keeps_both_setups(kept, monkeypatch):
    before = kept.fill()
    real, seen = viewer_module._lens_text, []

    def second_fails(optic):
        seen.append(optic)
        if len(seen) == 2:
            raise ValueError("this lens cannot be read")
        return real(optic)

    monkeypatch.setattr(viewer_module, "_lens_text", second_fails)
    kept.send(kept.rig.lens("other"))
    assert kept.status() == viewer_module.BAD_LENS_NOTE
    assert (kept.tol.capture(), kept.mat.capture()) == before


@pytest.mark.parametrize("count", [5, 7, 9])
def test_another_count_takes_out_what_names_surfaces(kept, count, monkeypatch):
    raised = _raised(monkeypatch)
    tolerancing, materials = kept.fill()
    kept.send(kept.rig.lens(count))
    assert kept.mat.capture() == {
        **materials,
        "vary": {},
        "finder": {"max_results": 7},
    }
    assert kept.tol.capture() == {**tolerancing, **{name: [] for name in LISTS}}
    assert kept.viewer._kept_tolerancing == [(_lists(tolerancing), 8)]
    assert kept.label() == _taken_out(8, count)
    assert not kept.viewer.tolerance_label.isHidden()
    assert not kept.viewer.bring_back_tolerancing_button.isHidden()
    assert kept.status() == ""
    assert raised == []


def test_settings_without_lists_are_carried_and_nothing_is_said(kept):
    tolerancing, _materials_before = kept.fill(lists=False)
    kept.send(kept.rig.lens(9))
    assert kept.tol.capture() == tolerancing
    assert kept.viewer._kept_tolerancing == []
    assert kept.quiet()


def test_the_label_stays_while_the_setup_is_still_set_aside(kept):
    kept.fill()
    kept.send(kept.rig.lens(9))
    kept.tol.restore(_tolerancing(trials=99, lists=False))
    changed = kept.tol.capture()
    kept.send(kept.rig.lens(9))
    assert kept.tol.capture() == changed
    assert kept.label() == _taken_out(8, 9)
    assert not kept.viewer.tolerance_label.isHidden()
    kept.send(kept.rig.lens("other"))  # 8 again, with the lists still set aside
    assert kept.tol.capture() == changed
    assert not kept.viewer.tolerance_label.isHidden()
    assert len(kept.viewer._kept_tolerancing) == 1


def test_a_setup_brought_back_remembers_the_surfaces_it_was_made_for(kept):
    tolerancing, _materials_before = kept.fill()
    kept.send(kept.rig.lens(9))
    kept.press()
    assert kept.label() == _tol_made_for(8, 9)
    kept.send(kept.rig.lens(7))
    assert kept.label() == _taken_out(8, 7)
    kept.press()
    assert kept.label() == _tol_made_for(8, 7)
    assert kept.tol.capture() == tolerancing


def test_a_setup_brought_back_stays_on_its_count_and_on_the_loaded_one(kept):
    tolerancing, _materials_before = kept.fill()
    kept.send(kept.rig.lens(9))
    kept.press()
    kept.send(kept.rig.lens(9))  # the count before the load
    assert kept.tol.capture() == tolerancing
    assert kept.label() == _tol_made_for(8, 9)
    assert not kept.viewer.tolerance_label.isHidden()
    kept.send(kept.rig.lens("other"))  # 8: the count it was made for
    assert kept.tol.capture() == tolerancing
    assert kept.viewer.tolerance_label.isHidden()
    assert kept.viewer._kept_tolerancing == []


def test_the_button_brings_back_the_lists_and_nothing_else(kept):
    first, _materials_before = kept.fill()
    assert kept.viewer.bring_back_tolerancing_button.text() == BUTTON
    assert kept.quiet()
    kept.send(kept.rig.lens(9))
    kept.tol.restore(_tolerancing(surface=2, trials=99))
    second = kept.tol.capture()
    kept.rig.connector.set_modified(False)
    kept.press()
    assert kept.tol.capture() == {**second, **_lists(first)}
    assert kept.viewer._kept_tolerancing == [(_lists(second), 9)]
    assert kept.label() == _tol_made_for(8, 9)
    assert not kept.rig.connector.is_modified()
    assert not kept.rig.connector._undo_redo_manager.can_undo()
    kept.press()
    assert kept.tol.capture() == second
    assert kept.viewer._kept_tolerancing == [(_lists(first), 8)]
    assert kept.label() == TOL_YOURS
    assert not kept.viewer.tolerance_label.isHidden()


def _set_aside(kept, surface: int) -> None:
    """The person's lists for ``surface`` are taken out by an agent lens."""
    kept.tol.restore(_tolerancing(surface=surface))
    other = 9 if kept.rig.connector.get_surface_count() != 9 else 7
    kept.send(kept.rig.lens(other))


def test_kept_tolerancing_setups_are_kept_once_and_at_most_eight(kept):
    for surface in (1, 2, 1):
        _set_aside(kept, surface)
    assert kept.surfaces() == [1, 2]
    for surface in range(11, 20):
        _set_aside(kept, surface)
    assert kept.surfaces() == [19, 18, 17, 16, 15, 14, 13, 12]
    kept.tol.restore(_tolerancing(surface=2))
    kept.press()
    assert kept.surfaces() == [18, 17, 16, 15, 14, 13, 12, 2]
    kept.press()
    assert kept.surfaces() == [17, 16, 15, 14, 13, 12, 2, 19]


def test_the_lists_already_there_are_not_kept_again(kept):
    kept.fill()
    kept.send(kept.rig.lens(9))
    kept.tol.restore(_tolerancing())
    kept.press()
    assert kept.viewer._kept_tolerancing == []
    assert kept.viewer.bring_back_tolerancing_button.isHidden()


@pytest.mark.parametrize("why", ["optimizer", "dialog", "tolerancing", "shutdown"])
def test_the_tolerancing_button_waits_for_its_turn(
    kept, why, watch_window, monkeypatch
):
    from PySide6.QtWidgets import QDialog

    kept.fill()
    kept.send(kept.rig.lens(9))
    before = kept.tol.capture()
    dialog = QDialog(watch_window)
    if why == "optimizer":
        monkeypatch.setattr(kept.rig.connector, "is_optimization_running", lambda: True)
    elif why == "dialog":
        dialog.setModal(True)
        dialog.show()
        assert kept.rig.pump_until(kept.viewer._modal_open, TIMEOUT)
    elif why == "tolerancing":
        monkeypatch.setattr(type(kept.tol), "state", property(lambda _: "running"))
    else:
        kept.viewer.shutdown()
    try:
        kept.press()
    finally:
        dialog.close()
    assert kept.tol.capture() == before
    assert kept.surfaces() == [1]


def test_a_tolerancing_setup_that_cannot_be_brought_back_stays_first(kept, monkeypatch):
    for surface in (1, 2):
        _set_aside(kept, surface)
    before = kept.tol.capture()

    def refuse(data):
        raise ValueError("Tolerancing setup must be a mapping.")

    monkeypatch.setattr(kept.tol, "restore", refuse)
    kept.press()
    assert kept.surfaces() == [2, 1]
    assert kept.tol.capture() == before
    assert kept.status() == "viewer error: ValueError"


def test_the_tolerancing_button_sits_below_the_optimizers(kept):
    from PySide6.QtCore import Qt

    viewer = kept.viewer
    layout = viewer.bring_back_button.parentWidget().layout()
    order = [
        layout.indexOf(widget)
        for widget in (
            viewer.bring_back_button,
            viewer.tolerance_label,
            viewer.bring_back_tolerancing_button,
        )
    ]
    assert order == list(range(order[0], order[0] + 3))
    assert viewer.tolerance_label.textFormat() == Qt.TextFormat.PlainText
    assert viewer.tolerance_label.wordWrap()


def test_the_setups_held_are_the_ones_of_each_lens(kept):
    kept.send(kept.rig.lens("other"))  # nothing of the person's yet
    kept.fill()
    changed = ()
    for turn, key in enumerate((8, "other", 8, "other", 8)):
        if turn == 2:
            kept.tol.restore(_tolerancing(trials=123))
            kept.mat.restore(_materials(catalog="ohara", results=3))
            changed = kept.tol.capture(), kept.mat.capture()
        kept.send(kept.rig.lens(key))
    assert (kept.tol.capture(), kept.mat.capture()) == changed
    assert changed[0]["mc"]["trials"] == 123


SERVICES = ("tolerancing_service", "materials_service")


@pytest.mark.parametrize(
    "missing",
    [
        "tolerancing-none",
        "tolerancing-gone",
        "materials-none",
        "materials-gone",
        "panels-none",
        "panels-gone",
        "optimizer",
    ],
)
def test_the_other_parts_work_on_a_window_without_one(
    kept, watch_window, missing, monkeypatch
):
    raised = _raised(monkeypatch)
    tolerancing, materials = kept.fill()
    optimizer = kept.rig.service.capture()
    kind, _, how = missing.partition("-")
    with monkeypatch.context() as patch:
        if kind == "optimizer":
            patch.setattr(
                type(kept.rig.connector),
                "optimization_service",
                property(lambda _: None),
            )
        elif kind == "panels":
            bare = SimpleNamespace(setWindowTitle=watch_window.setWindowTitle)
            if how == "none":
                bare.panel_manager = None
            patch.setattr(kept.viewer, "_window", bare)
        elif how == "none":
            patch.setattr(kept.panels, f"{kind}_service", None)
        else:
            patch.delattr(kept.panels, f"{kind}_service")
        kept.send(kept.rig.lens("other"))
        assert kept.status() == ""
        if kind != "optimizer":
            kept.press()  # nothing kept, or no service: nothing happens
    assert kept.rig.connector.get_optic().surfaces.radii[1] == 70.0
    if kind not in ("tolerancing", "panels"):
        assert kept.tol.capture() == tolerancing
    if kind not in ("materials", "panels"):
        assert kept.mat.capture() == materials
    if kind != "optimizer":
        assert kept.rig.service.capture() == optimizer
    assert raised == []


def test_the_button_does_nothing_without_the_tolerancing_service(kept, monkeypatch):
    raised = _raised(monkeypatch)
    kept.fill()
    kept.send(kept.rig.lens(9))
    with monkeypatch.context() as patch:
        patch.setattr(kept.panels, "tolerancing_service", None)
        kept.press()
        assert kept.status() == ""
    assert kept.surfaces() == [1]
    assert raised == []


@pytest.mark.parametrize("method", ["capture", "restore"])
@pytest.mark.parametrize("which", SERVICES)
def test_a_service_that_raises_leaves_the_lens_and_the_other_setup(
    kept, which, method, monkeypatch
):
    tolerancing, materials = kept.fill()
    optimizer = kept.rig.service.capture()
    service = getattr(kept.panels, which)
    real = getattr(service, method)

    def refuse(*args):
        if args == (None,):  # the load's own emptying goes through
            return real(None)
        raise ValueError("this service cannot")

    with monkeypatch.context() as patch:
        patch.setattr(service, method, refuse)
        kept.send(kept.rig.lens("other"))
        assert kept.status() == "viewer error: ValueError"
    assert kept.rig.connector.get_optic().surfaces.radii[1] == 70.0
    assert kept.rig.service.capture() == optimizer
    if which == "tolerancing_service":
        assert kept.mat.capture() == materials
    else:
        assert kept.tol.capture() == tolerancing


def test_an_unreadable_surface_count_never_stops_the_lens(kept, monkeypatch):
    kept.fill()

    def refuse():
        raise ValueError("no count")

    with monkeypatch.context() as patch:
        patch.setattr(kept.rig.connector, "get_surface_count", refuse)
        kept.viewer._apply(kept.rig.lenses["other"])
        assert kept.status() == "viewer error: ValueError"
    assert kept.rig.connector.get_optic().surfaces.radii[1] == 70.0


def _only(name: str, surface: int) -> dict:
    """A tolerancing setup with ``name`` as its only list that has an entry."""
    data = _tolerancing(surface=surface)
    return {**data, **{other: [] for other in LISTS if other != name}}


@pytest.mark.parametrize("name", ["criteria", "compensators"])
def test_a_setup_of_one_list_is_kept_by_the_carry_and_the_button(kept, name):
    kept.tol.restore(_only(name, 1))
    first = _lists(kept.tol.capture())
    kept.send(kept.rig.lens(9))
    assert kept.viewer._kept_tolerancing == [(first, 8)]
    assert kept.label() == _taken_out(8, 9)
    kept.tol.restore(_only(name, 2))
    second = _lists(kept.tol.capture())
    kept.press()
    assert _lists(kept.tol.capture()) == first
    assert kept.viewer._kept_tolerancing == [(second, 9)]


def test_a_lens_over_default_setups_restores_neither(kept, monkeypatch):
    calls = _restores(kept, monkeypatch)
    kept.send(kept.rig.lens("other"))
    assert kept.rig.connector.get_optic().surfaces.radii[1] == 70.0
    assert calls == []


def test_lists_made_again_by_hand_are_for_the_lens_they_were_made_on(kept):
    kept.fill()
    kept.send(kept.rig.lens(9))
    kept.press()
    kept.send(kept.rig.lens(7))
    assert kept.label() == _taken_out(8, 7)
    kept.tol.restore(_tolerancing())  # the same lists, by hand, on 7
    kept.send(kept.rig.lens(5))
    assert kept.label() == _taken_out(7, 5)


def test_a_capture_that_fails_after_the_bring_back_loses_nothing(kept, monkeypatch):
    first, _materials_before = kept.fill()
    kept.send(kept.rig.lens(9))
    kept.tol.restore(_tolerancing(surface=2))
    second = kept.tol.capture()
    restore, capture, restored = kept.tol.restore, kept.tol.capture, []

    def mark(data):
        restore(data)
        restored.append(data)

    def refuse():
        if restored:
            raise ValueError("this service cannot")
        return capture()

    with monkeypatch.context() as patch:
        patch.setattr(kept.tol, "restore", mark)
        patch.setattr(kept.tol, "capture", refuse)
        kept.press()
        assert kept.status() == "viewer error: ValueError"
    assert _lists(kept.tol.capture()) == _lists(first)
    assert kept.viewer._kept_tolerancing == [(_lists(second), 9)]
    assert not kept.viewer.bring_back_tolerancing_button.isHidden()
    assert kept.label() == _tol_made_for(8, 9)
    kept.send(kept.rig.lens("other"))  # 8, the count the lists were made for
    assert _lists(kept.tol.capture()) == _lists(first)


# --- the setup of a run on a zoom ----------------------------------------------

ZOOM_NOTE = (
    "Optimization panel: follows the agent's run on the zoom. Its tables are left"
    " as they are; they cannot hold a value per configuration."
)
NOT_KEPT_NOTE = " The result was not kept."


def _zoom_setup(position="tele", **changes) -> dict:
    """A zoom's ``setup``: three variables, as many as a step has values."""
    return _setup(
        variables=[
            {"type": "radius", "surface_number": 1, "position": None},
            {"type": "thickness", "surface_number": 2, "position": "wide"},
            {"type": "thickness", "surface_number": 2, "position": position},
        ],
        operands=[],
        default_merit={"kind": "spot"},
        **{"zoom": True, **changes},
    )


@pytest.mark.parametrize("kept", [True, False])
def test_a_run_on_a_zoom_leaves_every_table_as_it_was(rig, kept):
    rig.person(1)
    rig.send(_setup())  # the agent's, from before: the person's is kept
    before = rig.service.capture()
    held = list(rig.viewer._kept_setups)
    rig.send(START, _zoom_setup(), _step())
    rig.send(_end(kept=kept))  # the note is on screen when the end comes
    assert rig.service.capture() == before
    assert rig.viewer._kept_setups == held
    assert rig.label() == ZOOM_NOTE + ("" if kept else NOT_KEPT_NOTE)
    assert rig.monitor.lblStatus.text() == "Finished"
    # the agent's tables are still remembered as the agent's
    rig.send(rig.lens(9))
    assert rig.label() == _emptied(9, kept=False)
    assert [count for _tables, count in rig.viewer._kept_setups] == [8]


def test_a_persons_setup_stays_theirs_through_a_zoom_run(rig):
    before = rig.person()
    rig.send(START, _zoom_setup(), _end())
    rig.send(rig.lens(9))
    assert rig.label() == _emptied(9)
    rig.click()
    assert rig.service.capture() == before


@pytest.mark.parametrize("kept", [True, False])
def test_a_zoom_setup_waits_in_the_queue_and_drops_a_plain_one(rig, monkeypatch, kept):
    before = rig.person()
    busy = [True]
    monkeypatch.setattr(rig.connector, "is_optimization_running", lambda: False)
    rig.send(START)
    monkeypatch.setattr(rig.viewer, "_busy", lambda: busy[0])
    rig.post(_setup(), _zoom_setup(), _end(kept=kept))
    assert [item[0] for item in rig.viewer._queue] == ["setup"]
    busy[0] = False
    assert rig.pump_until(lambda: not rig.viewer._queue, TIMEOUT)
    assert rig.service.capture() == before
    assert rig.label() == ZOOM_NOTE + ("" if kept else NOT_KEPT_NOTE)


def test_a_window_without_the_service_shows_the_zoom_note(rig, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(
            type(rig.connector), "optimization_service", property(lambda _: None)
        )
        rig.send(START, _zoom_setup(), _end(kept=False))
        assert rig.label() == ZOOM_NOTE + NOT_KEPT_NOTE


@pytest.mark.parametrize("own_run_ends", ["before the agent's", "after it"])
def test_the_persons_own_run_keeps_every_note(rig, monkeypatch, own_run_ends):
    rig.send(START, _setup(), _end())  # an earlier run that was kept
    earlier = rig.label()
    assert earlier == AGENTS
    busy = [True]
    monkeypatch.setattr(rig.connector, "is_optimization_running", lambda: busy[0])
    rig.post(START, _zoom_setup())
    if own_run_ends == "before the agent's":
        busy[0] = False
        assert rig.pump_until(lambda: not rig.viewer._queue, TIMEOUT)
    rig.post(_end(kept=False))
    busy[0] = False
    assert rig.pump_until(lambda: not rig.viewer._queue, TIMEOUT)
    assert rig.label() == earlier
    rig.send(START, _zoom_setup())  # the next one is followed
    rig.send(_end(kept=False))  # its note is on screen when the end comes
    assert rig.label() == ZOOM_NOTE + NOT_KEPT_NOTE


def test_a_plain_setup_shown_after_the_persons_run_says_not_kept(rig, monkeypatch):
    busy = [True]
    monkeypatch.setattr(rig.connector, "is_optimization_running", lambda: busy[0])
    rig.post(START, _setup())
    busy[0] = False
    assert rig.pump_until(lambda: not rig.viewer._queue, TIMEOUT)
    assert rig.label() == AGENTS  # the note on screen is of this run
    rig.send(_end(kept=False))
    assert rig.label() == AGENTS + NOT_KEPT_NOTE


@pytest.mark.parametrize("second", ["no service", "no setup", "a bad setup"])
def test_a_run_that_wrote_no_note_adds_to_none(rig, monkeypatch, second):
    with monkeypatch.context() as patch:
        if second == "no service":
            patch.setattr(
                type(rig.connector), "optimization_service", property(lambda _: None)
            )
        rig.send(START, _zoom_setup(), _end())  # an earlier run that was kept
        later = {"no service": [_setup()], "no setup": []}
        rig.send(START, *later.get(second, [_setup(variables=5)]))
        rig.send(_end(kept=False))  # whatever this run had to show is shown
        assert rig.label() == ZOOM_NOTE


@pytest.mark.parametrize("run", ["the next one has begun", "it has not"])
def test_a_waiting_setup_takes_the_not_kept_of_its_own_run_alone(rig, monkeypatch, run):
    busy = [True]
    monkeypatch.setattr(rig.connector, "is_optimization_running", lambda: False)
    monkeypatch.setattr(rig.viewer, "_busy", lambda: busy[0])
    if run == "the next one has begun":
        rig.post(START, _setup(), _end())
        rig.post(START, _end(kept=False))  # it has no setup
        said = AGENTS
    else:
        rig.post(START, _setup(), _end(kept=False))
        said = AGENTS + NOT_KEPT_NOTE
    assert [item[0] for item in rig.viewer._queue] == ["setup"]
    busy[0] = False
    assert rig.pump_until(lambda: not rig.viewer._queue, TIMEOUT)
    assert rig.label() == said
    # shown after the next run began, it is still not that run's note
    rig.send(_end(kept=False))
    assert rig.label() == said


@pytest.mark.parametrize("position", [3, "x" * 33, "a\nb", "  ", ""])
def test_a_bad_position_makes_a_bad_setup(rig, position):
    before = rig.person()
    rig.send(START, _zoom_setup(position))
    assert rig.viewer.status_label.text() == BAD_SETUP
    assert rig.service.capture() == before and rig.label() == NOTHING


def test_a_zoom_variable_without_a_position_makes_a_bad_setup(rig):
    before = rig.person()
    setup = _zoom_setup()
    del setup["variables"][0]["position"]
    rig.send(START, setup)
    assert rig.viewer.status_label.text() == BAD_SETUP
    assert rig.service.capture() == before and rig.label() == NOTHING


@pytest.mark.parametrize("zoom", [1, "true", None])
def test_a_zoom_that_is_no_bool_makes_a_bad_setup(rig, zoom):
    before = rig.person()
    rig.send(START, _zoom_setup(zoom=zoom))
    assert rig.viewer.status_label.text() == BAD_SETUP
    assert rig.service.capture() == before and rig.label() == NOTHING


def test_the_longest_position_is_still_a_name(rig):
    rig.send(START, _zoom_setup("x" * 32))
    assert rig.cell(2, 0) == f"S2 thickness ({'x' * 32})"


def test_a_plain_setup_may_say_that_it_is_none_of_a_zoom(rig):
    rig.send(START, _setup(zoom=False))
    _agent_tables(rig)
    assert rig.label() == AGENTS


# --- the agent sets the optimizer up on request ----------------------------------

ASKED = (
    "Optimization panel: set up by the agent, nothing has run. Look at the rows,"
    " then press Run."
)
ALL_WAVELENGTHS = (
    " Some rows use all wavelengths together, and the panel runs one wavelength per"
    " row. To optimize here, ask the agent to set the panel up for you."
)
ASKED_VARIABLES = [
    {"type": "radius", "surface_number": 1, "min_val": 10.0, "max_val": 90.0},
    {"type": "thickness", "surface_number": 2},
]
ASKED_OPERANDS = [
    {"type": "f2", "weight": 2.0, "target": 50.0, "input_data": {}},
    {
        "type": "edge_thickness",
        "weight": 200.0,
        "min_val": 1.0,
        "input_data": {"surface_number": 1},
    },
]


def _asked(number: int, optic, surfaces: int, **setup) -> dict:
    """The request of ``setup_viewer_optimizer``."""
    return {
        "event": "request",
        "id": number,
        "what": "setup",
        "optic": optic,
        "setup": {
            "variables": ASKED_VARIABLES,
            "operands": ASKED_OPERANDS,
            "surfaces": surfaces,
            **setup,
        },
    }


def _ask(rig, key=8, *, optic=None, surfaces=None, what="setup", **setup) -> dict:
    """Send one request for the lens ``key`` and return the reply to it."""
    rig.count += 1
    number = 1000 + rig.count
    if what == "lens":
        request = {"event": "request", "id": number, "what": "lens"}
    else:
        wire = rig.lenses[key] if optic is None else optic
        count = surfaces or (8 if key == "other" else key)
        request = _asked(number, wire, count, **setup)
    rig.send(request)

    def replies():
        lines = map(json.loads, rig.agent.received_lines())
        return [line for line in lines if line.get("id") == number]

    assert rig.pump_until(lambda: bool(replies()), TIMEOUT)
    (reply,) = replies()
    del reply["id"], reply["cmd"]
    return reply


def _undo_entry(rig) -> None:
    """Put an entry on the undo history without editing the lens."""
    state = {"optic": rig.connector._capture_optic_state(), "gui": {}}
    rig.connector._undo_redo_manager.add_state(state)


def _can_undo(rig) -> bool:
    return rig.connector._undo_redo_manager.can_undo()


def _loads(rig, monkeypatch) -> list:
    """Note every load of a lens into the window."""
    seen: list = []
    real = rig.connector.load_optic_from_object

    def load(optic):
        seen.append(optic)
        real(optic)

    monkeypatch.setattr(rig.connector, "load_optic_from_object", load)
    return seen


def _stands(rig) -> tuple:
    """What a refused request must leave as it was."""
    return (
        rig.service.capture(),
        list(rig.viewer._kept_setups),
        rig.label(),
        rig.viewer.status_label.text(),
        rig.connector.get_optic(),
        _can_undo(rig),
    )


def test_a_requested_setup_fills_the_panel(rig, watch_window):
    rig.send(START, _setup(), _step(), _end())  # an earlier run on the monitor
    person = rig.person()
    dock = watch_window.panel_manager.optimization_dock

    def seen():
        monitor = rig.monitor
        rows = range(monitor.tblVars.rowCount())
        return (
            monitor.lblStatus.text(),
            monitor.lblMerit.text(),
            [monitor.tblVars.item(row, 0).text() for row in rows],
            dock.isHidden(),
            dock.visibleRegion().isEmpty(),
        )

    before = seen()
    assert _ask(rig) == {"ok": True}
    assert rig.label() == ASKED
    data = rig.service.capture()
    assert data["variables"] == ASKED_VARIABLES
    assert [row["type"] for row in data["operands"]] == ["f2", "edge_thickness"]
    assert [row["category"] for row in data["operands"]] == ["Paraxial", "Lens"]
    assert data["optimizer"] == person["optimizer"]
    assert data["settings"] == person["settings"]
    assert seen() == before
    rig.send(_end(kept=False))  # a later end says nothing of this note
    rig.send(START, _end(kept=False))
    assert rig.label() == ASKED
    rig.click()
    assert rig.service.capture() == person


def test_a_queued_lens_goes_in_before_the_setup_is_judged(rig, monkeypatch):
    rig.send(rig.lens(8))
    loads = _loads(rig, monkeypatch)
    number = 4000
    rig.send(rig.lens("other"), _asked(number, rig.lenses["other"], 8))

    def replies():
        lines = map(json.loads, rig.agent.received_lines())
        return [line for line in lines if line.get("id") == number]

    assert rig.pump_until(lambda: bool(replies()), TIMEOUT)
    assert [line["ok"] for line in replies()] == [True]
    # the queued lens was loaded, and the setup found it on the screen
    assert len(loads) == 1 and rig.label() == ASKED


@pytest.mark.parametrize(
    ("state", "why"),
    [
        ("a dialog", "busy"),
        ("the person's own run", "busy"),
        ("a result to apply", "pending"),
        ("an edited lens", "edited"),
        ("a kept edit", "edited"),
    ],
)
def test_a_window_the_person_holds_takes_no_setup(
    rig, watch_window, monkeypatch, state, why
):
    from PySide6.QtWidgets import QDialog

    rig.person()
    rig.send(rig.lens(8))
    edit = Optic.from_dict(rig.lenses["other"])
    dialog = QDialog(watch_window)
    if state in ("an edited lens", "a kept edit"):
        rig.connector.load_optic_from_object(edit)
    if state == "a kept edit":
        rig.send(rig.lens(8))  # the agent's lens replaces it on screen
        assert rig.viewer._kept
    before = _stands(rig)
    try:
        if state == "a dialog":
            dialog.setModal(True)
            dialog.show()
            assert rig.pump_until(rig.viewer._modal_open, TIMEOUT)
        elif state == "the person's own run":
            monkeypatch.setattr(rig.connector, "is_optimization_running", lambda: True)
        elif state == "a result to apply":
            waits = property(lambda _: True)
            monkeypatch.setattr(type(rig.service), "has_candidate", waits)
        assert _ask(rig, 5) == {"ok": False, "why": why}
    finally:
        dialog.close()
    assert _stands(rig) == before


def _variables(**first) -> list:
    return [{**ASKED_VARIABLES[0], **first}]


def _inputs(name: str, value) -> list:
    return [{**ASKED_OPERANDS[0], "input_data": {name: value}}]


LONG = "k" * 100  # quoted in a reason: at most 40 characters of it


REFUSED = {
    "no lens": ({"optic": 5}, "lens cannot be rebuilt"),
    "no variables": ({"variables": []}, "fields"),
    "a zoom": ({"zoom": True, "variables": _variables(position=None)}, "fields"),
    "surfaces text": ({"surfaces": "8"}, "fields"),
    "another surface count": ({"surfaces": 7}, "surface count"),
    "an operand of ours": (
        {"operands": [{"type": "lateral_color", "input_data": {}}]},
        "not an operand of Optiland's: lateral_color",
    ),
    "a variable Optiland has not": (
        {"variables": _variables(type="bogus")},
        "cannot build",
    ),
    "a value not finite": (
        {"variables": [{"type": "radius", "surface_number": 7}]},
        "value of variable 1",
    ),
    "bounds the wrong way": (
        {"variables": _variables(min_val=50.0, max_val=40.0)},
        "bounds of variable 1",
    ),
    "equal bounds": (
        {"variables": _variables(min_val=50.0, max_val=50.0)},
        "bounds of variable 1",
    ),
    "no operands": ({"operands": []}, "no operands"),
    "a variable with an axis": (
        {"variables": _variables(axis="y")},
        "field axis, which the panel cannot hold",
    ),
    "a variable with a wavelength": (
        {"variables": _variables(wavelength=0.55)},
        "field wavelength, which the panel cannot hold",
    ),
    "a variable with a coefficient index": (
        {"variables": _variables(coeff_index=[1, 0])},
        "field coeff_index, which the panel cannot hold",
    ),
    "a variable with a long key": (
        {"variables": _variables(**{LONG: 1})},
        f"field {LONG[:40]}, which",
    ),
    "a list in input_data": (
        {"operands": _inputs("Hy", [0.0, 1.0])},
        "operand input Hy is a list or a dict",
    ),
    "a dict under a long key": (
        {"operands": _inputs(LONG, {"a": 1})},
        f"operand input {LONG[:40]} is a list",
    ),
}


@pytest.mark.parametrize("name", list(REFUSED))
def test_a_setup_the_window_cannot_take_is_refused(rig, monkeypatch, name):
    changes, reason = REFUSED[name]
    rig.person()
    rig.send(rig.lens(8))
    _undo_entry(rig)
    changes = dict(changes)
    optic = changes.pop("optic", rig.lenses["other"])  # another lens: would load
    surfaces = changes.pop("surfaces", 8)
    before, loads = _stands(rig), _loads(rig, monkeypatch)
    rig.count += 1
    request = _asked(5000 + rig.count, optic, 8, **changes)
    request["setup"]["surfaces"] = surfaces
    rig.send(request)
    assert rig.pump_until(lambda: bool(rig.agent.received_lines()), TIMEOUT)
    reply = json.loads(rig.agent.received_lines()[-1])
    assert (reply["ok"], reply["why"]) == (False, "refused")
    assert reason in reply["reason"], reply["reason"]
    assert LONG[:41] not in reply["reason"]
    assert loads == [] and _stands(rig) == before


@pytest.mark.parametrize("missing", ["service", "metric names"])
def test_a_window_that_cannot_judge_a_setup_refuses_it(rig, monkeypatch, missing):
    rig.person()
    rig.send(rig.lens(8))
    before = _stands(rig)

    with monkeypatch.context() as patch:
        if missing == "service":
            patch.setattr(
                type(rig.connector), "optimization_service", property(lambda _: None)
            )
            reason = "no optimization service"
        else:
            patch.setattr(viewer_module, "_METRIC_NAMES", None)
            reason = "cannot read"
        reply = _ask(rig, "other")
    assert reply["why"] == "refused" and reason in reply["reason"], reply
    assert _stands(rig) == before


def test_the_lens_on_screen_is_not_loaded_again(rig, monkeypatch):
    rig.send(rig.lens(8))
    _undo_entry(rig)
    loads = _loads(rig, monkeypatch)
    assert _ask(rig) == {"ok": True}
    assert loads == [] and _can_undo(rig)


def test_a_setup_of_the_lens_on_screen_clears_an_earlier_miss(rig):
    rig.send(rig.lens(8))
    rig.send({"event": "lens", "optic": {"bad": 1}})
    assert rig.viewer.status_label.text() == viewer_module.BAD_LENS_NOTE
    assert _ask(rig, what="lens") == {"ok": False, "why": "failed"}
    assert _ask(rig) == {"ok": True}
    assert rig.viewer.status_label.text() == ""
    assert _ask(rig, what="lens")["source"] == "unchanged"


@pytest.mark.parametrize("on_screen", ["another lens", "a zoom"])
def test_another_lens_is_loaded_once(rig, monkeypatch, on_screen):
    first = rig.lenses["other"] if on_screen == "another lens" else rig.lenses[8]
    event = {"event": "lens", "optic": first}
    if on_screen == "a zoom":
        gap = Optic.from_dict(first).surfaces.surfaces[2].thickness
        event["zoom"] = {
            "index": 0,
            "name": "a",
            "positions": 2,
            "names": ["a", "b"],
            "surfaces": [2],
            "gaps": [[float(gap)], [float(gap) + 1.0]],
        }
    rig.send(event)
    panel = rig.viewer._panel
    assert (panel.state.table is not None) == (on_screen == "a zoom")
    _undo_entry(rig)
    loads = _loads(rig, monkeypatch)
    assert _ask(rig) == {"ok": True}
    assert len(loads) == 1 and not _can_undo(rig)
    assert panel.state.table is None and rig.label() == ASKED
    reply = _ask(rig, what="lens")
    assert (reply["source"], reply["zoom"]) == ("unchanged", None)


def test_a_lens_of_another_size_keeps_the_persons_setup_once(rig):
    person = rig.person()
    assert _ask(rig, 9) == {"ok": True}
    assert rig.connector.get_surface_count() == 9
    assert [count for _tables, count in rig.viewer._kept_setups] == [8]
    assert rig.service.capture()["variables"] == ASKED_VARIABLES
    rig.click()
    assert rig.tables() == (person["variables"], person["operands"])


def test_the_other_panels_setups_are_carried_over_the_load(kept):
    tol, mat = kept.fill()
    assert _ask(kept.rig, "other") == {"ok": True}
    assert kept.tol.capture() == tol and kept.mat.capture() == mat


@pytest.mark.parametrize("how", ["raises", "changes nothing"])
def test_a_load_that_fails_sets_nothing_up(rig, monkeypatch, how):
    rig.person()
    rig.send(rig.lens(8))
    before = _stands(rig)

    def load(optic):
        if how == "raises":
            raise RuntimeError("no load")

    with monkeypatch.context() as patch:
        patch.setattr(rig.connector, "load_optic_from_object", load)
        assert _ask(rig, "other") == {"ok": False, "why": "failed"}
    assert _stands(rig) == before
    assert _ask(rig, what="lens")["source"] == "unchanged"


def test_tables_the_service_refuses_leave_the_persons(rig, monkeypatch):
    person = rig.person()
    rig.send(rig.lens(8))
    real = rig.service.restore

    def restore(data):
        if data and data.get("variables") == ASKED_VARIABLES:
            raise ValueError("Malformed optimization setup.")
        real(data)

    monkeypatch.setattr(rig.service, "restore", restore)
    before = rig.connector.get_optic()
    assert _ask(rig, "other") == {"ok": False, "why": "failed"}
    assert rig.service.capture() == person and rig.viewer._kept_setups == []
    assert rig.connector.get_optic() is not before  # the lens is the handle's own
    assert _ask(rig, what="lens")["source"] == "unchanged"


# --- what a run's note says and keeps -------------------------------------------------


def _spot(wavelength) -> dict:
    where = {"surface_number": -1, "Hx": 0.0, "Hy": 1.0, "wavelength": wavelength}
    return {"type": "rms_spot_size", "target": 0.0, "weight": 1.0, "input_data": where}


@pytest.mark.parametrize("kept", [True, False])
@pytest.mark.parametrize("ours", [True, False])
def test_a_runs_note_says_that_all_wavelengths_would_fail(rig, ours, kept):
    own = [{"type": "lateral_color", "input_data": {}}] if ours else []
    operands = [_spot("all"), _spot("all"), *own]
    rig.send(START, _setup(operands=operands), _end(kept=kept))
    said = AGENTS + (_only_agent("lateral_color") if ours else "") + ALL_WAVELENGTHS
    assert rig.label() == said + ("" if kept else NOT_KEPT)


@pytest.mark.parametrize("wavelength", ["primary", 0.55])
def test_a_runs_note_says_nothing_of_one_wavelength(rig, wavelength):
    rig.send(START, _setup(operands=[_spot(wavelength)]), _end())
    assert rig.label() == AGENTS


def test_a_setup_that_cannot_be_shown_leaves_the_earlier_note(rig, monkeypatch):
    rig.send(START, _setup(), _end())
    assert rig.label() == AGENTS

    def refuse(data):
        raise ValueError("Malformed optimization setup.")

    monkeypatch.setattr(rig.service, "restore", refuse)
    rig.send(START, _setup())
    rig.send(_end(kept=False))
    assert rig.label() == AGENTS


def test_an_answer_to_stop_before_the_end_leaves_the_run_its_note(rig):
    rig.send(START, _setup(), {"event": "stop_ack", "active": False})
    assert rig.viewer.run_state == "idle"
    rig.send(_end(kept=False))
    assert rig.label() == AGENTS + NOT_KEPT


def test_a_run_of_a_lost_link_takes_no_end(rig, make_agent):
    rig.send(START, _setup())
    rig.agent.close()
    assert rig.pump_until(lambda: rig.viewer._link is None, TIMEOUT)
    rig.agent = make_agent(rig.viewer)
    rig.agent.hello()
    rig.send(_end(kept=False))
    assert rig.label() == AGENTS


# --- what the check does and does not do -----------------------------------------


def _around_the_check(rig, monkeypatch, before=lambda: None, after=lambda: None):
    """Run ``before`` and ``after`` around the viewer's check of a request."""
    real = rig.viewer._check_request

    def check(event):
        before()
        try:
            return real(event)
        finally:
            after()

    monkeypatch.setattr(rig.viewer, "_check_request", check)


def _rows_with_one_without_a_value() -> list:
    bad = _spot(0.55)
    bad["input_data"]["surface_number"] = 99  # reading it raises
    return [_spot(0.55), bad]


def test_the_check_traces_no_ray_and_builds_the_lens_once(rig, monkeypatch):
    from optiland.optimization import OptimizationProblem

    rig.send(rig.lens(8))
    inside = []
    calls: list = []

    def spy(owner, name):
        real = getattr(owner, name)

        def call(*args, **kwargs):
            if inside:
                calls.append(name)
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, name, call)

    spy(OptimizationProblem, "residual_vector")
    spy(Optic, "trace")
    spy(Optic, "trace_generic")
    spy(Optic, "from_dict")
    _around_the_check(
        rig, monkeypatch, lambda: inside.append(True), lambda: inside.clear()
    )
    assert _ask(rig, operands=_rows_with_one_without_a_value()) == {"ok": True}
    assert calls == ["from_dict"]
    assert rig.label() == ASKED


@pytest.mark.parametrize("taken", [True, False])
def test_the_check_runs_on_numpy_and_gives_the_backend_back(rig, monkeypatch, taken):
    pytest.importorskip("torch")
    from optiland_gui.services import optimization_jobs

    rig.send(rig.lens(8))
    built: list = []
    given_back: list = []
    real = optimization_jobs.build_problem

    def build(*args, **kwargs):
        built.append(be.get_backend())
        return real(*args, **kwargs)

    def after():
        given_back.append(be.get_backend())
        be.set_backend("numpy")

    monkeypatch.setattr(optimization_jobs, "build_problem", build)
    _around_the_check(rig, monkeypatch, lambda: be.set_backend("torch"), after)
    variables = ASKED_VARIABLES if taken else _variables(type="bogus")
    try:
        assert _ask(rig, variables=variables)["ok"] is taken
    finally:
        be.set_backend("numpy")
    assert built == ["numpy"] and given_back == ["torch"]


# --- the length of a type, a run's list input, a request during a run -----------------


@pytest.mark.parametrize("kind", ["variables", "operands"])
def test_a_type_of_200_characters_is_read_and_201_is_not(kind):
    def read(length: int):
        setup = _setup()
        setup[kind] = [{**setup[kind][0], "type": "t" * length}]
        if kind == "variables":
            setup["start"] = [1.0]
        return viewer_module._read_setup(setup)

    assert read(200)[kind][0]["type"] == "t" * 200
    assert read(201) is None


def test_a_runs_setup_with_a_list_input_is_shown_as_before(rig):
    operands = [{**ASKED_OPERANDS[0], "input_data": {"extra": [1.0, 2.0]}}]
    rig.send(START, _setup(operands=operands), _end())
    assert rig.label() == AGENTS
    assert rig.tables()[1][0]["input_data"] == {"extra": [1.0, 2.0]}


def test_a_request_during_a_run_keeps_its_note_at_the_runs_end(rig):
    rig.send(START, _setup())  # no end yet
    assert _ask(rig) == {"ok": True}
    rig.send(_end(kept=False))
    assert rig.label() == ASKED
