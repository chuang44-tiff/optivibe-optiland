"""Every window test ends the calculation processes it started.

A stand-in worker answers the protocol of Optiland's calculation process, and a
stand-in window holds a connector made of Optiland's own job services, so no
real window and no real worker starts here.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("optiland_gui")

import shiboken6  # noqa: E402
from optiland_gui.services.calculation_jobs import (  # noqa: E402
    CalculationJobs,
    DocumentState,
)
from optiland_gui.services.tolerancing_lane import TolerancingLane  # noqa: E402
from PySide6.QtCore import QCoreApplication, QEvent, QProcess  # noqa: E402
from PySide6.QtWidgets import QWidget  # noqa: E402

WORKER = """
import pickle, struct, sys

def send(message):
    payload = pickle.dumps(message, protocol=5)
    sys.stdout.buffer.write(struct.pack("!I", len(payload)) + payload)
    sys.stdout.buffer.flush()

send({"event": "ready"})
while len(head := sys.stdin.buffer.read(4)) == 4:
    message = pickle.loads(sys.stdin.buffer.read(struct.unpack("!I", head)[0]))
    if message["command"] == "shutdown":
        break
    if message["command"] == "run":
        send({"event": "result", "job_id": message["job_id"],
              "status": "succeeded", "data": None})
"""


class _Connector:
    """A connector's two job services, with the stand-in worker."""

    def __init__(self, command: list[str]) -> None:
        self.document_state = DocumentState()
        self.calculation_jobs = CalculationJobs(
            self.document_state, worker_command=command
        )
        self.tolerancing_lane = TolerancingLane(
            self.document_state, worker_command=command
        )

    def services(self) -> tuple:
        return self.calculation_jobs, self.tolerancing_lane.jobs


@pytest.fixture(scope="module")
def command(tmp_path_factory) -> list[str]:
    script = tmp_path_factory.mktemp("guard") / "worker.py"
    script.write_text(WORKER, encoding="utf-8")
    return [sys.executable, "-u", str(script)]


@pytest.fixture
def helper(request) -> object:
    """The module of this folder's conftest, as pytest loaded it."""
    path = Path(__file__).with_name("conftest.py")
    module = request.config.pluginmanager.get_plugin(str(path))
    assert module is not None
    return module


def _run(jobs, pump_until) -> list:
    """Start the process of ``jobs`` and return how it ends, once it has."""
    done, ended = [], []
    jobs.finished.connect(done.append)
    jobs.submit("guard", "optiland_gui.stand_in:none", None, {})
    assert pump_until(lambda: done)
    assert done[0].status == "succeeded" and jobs._process is not None
    jobs._process.finished.connect(lambda code, how: ended.append((code, how)))
    return ended


NORMAL = [(0, QProcess.ExitStatus.NormalExit)]


def test_the_helper_ends_a_process_without_a_kill(helper, pump_until, command):
    connector = _Connector(command)
    ended = _run(connector.calculation_jobs, pump_until)
    helper.close_processes([connector], pump_until)
    assert connector.calculation_jobs._process is None
    assert ended == NORMAL


def test_the_helper_closes_several_at_once(helper, pump_until, command):
    running, both, idle, shut = (_Connector(command) for _ in range(4))
    ends = [
        _run(running.calculation_jobs, pump_until),
        _run(both.calculation_jobs, pump_until),
        _run(both.tolerancing_lane.jobs, pump_until),
    ]
    shut.calculation_jobs.shutdown()
    helper.close_processes([running, idle, shut, both], pump_until)
    for connector in (running, both, idle, shut):
        assert all(jobs._process is None for jobs in connector.services())
    assert ends == [NORMAL] * 3


@pytest.mark.parametrize("gone", ["calculation_jobs", "tolerancing_lane", "none"])
def test_a_deleted_service_is_passed_over(helper, pump_until, command, gone):
    first, second = _Connector(command), _Connector(command)
    ended = _run(second.calculation_jobs, pump_until)
    if gone == "none":
        first.calculation_jobs = first.tolerancing_lane = None
    else:
        getattr(first, gone).deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert not shiboken6.isValid(getattr(first, gone))
    helper.close_processes([first, second], pump_until)
    assert second.calculation_jobs._process is None and ended == NORMAL


def test_processes_that_stay_are_an_error(helper, pump_until, monkeypatch):
    class _Stuck:
        _process = object()

        def shutdown(self) -> None:
            pass

    lane = SimpleNamespace(jobs=_Stuck(), shutdown=lambda: None)
    connector = SimpleNamespace(calculation_jobs=_Stuck(), tolerancing_lane=lane)
    monkeypatch.setattr(helper, "CLOSE_TIMEOUT", 0.2)
    with pytest.raises(AssertionError, match="^2 calculation processes"):
        helper.close_processes([connector], pump_until)


# -- the fixtures -------------------------------------------------------------


def _none_left(made: list) -> None:
    assert made, "the stand-in was not used"
    for connector in made:
        assert all(jobs._process is None for jobs in connector.services())


@pytest.fixture
def stubs(monkeypatch, command) -> list:
    """Stand-ins for Optiland's window and connector; returns what was made."""
    from optiland_gui import main_window, optiland_connector

    made = []

    def connector() -> _Connector:
        made.append(_Connector(command))
        return made[-1]

    def window() -> SimpleNamespace:
        panels = SimpleNamespace(activate_workspace=lambda name: None)
        return SimpleNamespace(connector=connector(), panel_manager=panels)

    monkeypatch.setattr(main_window, "MainWindow", window)
    monkeypatch.setattr(optiland_connector, "OptilandConnector", connector)
    return made


@pytest.mark.parametrize("name", ["make_connector", "make_window"])
def test_a_factory_closes_what_it_made(request, stubs, pump_until, name):
    request.addfinalizer(lambda: _none_left(stubs))  # runs after the factory's
    make = request.getfixturevalue(name)
    for made in (make(), make()):
        connector = getattr(made, "connector", made)
        assert connector in stubs
        for jobs in connector.services():
            _run(jobs, pump_until)


@pytest.fixture(scope="module")
def left_behind():
    """Looks at the shared window's processes once the module is over."""
    made: list = []
    yield made
    _none_left(made)


def test_the_shared_window_is_closed_with_the_module(
    left_behind, request, stubs, pump_until
):
    window = request.getfixturevalue("watch_window")
    assert window.connector in stubs
    left_behind.append(window.connector)
    for jobs in window.connector.services():
        _run(jobs, pump_until)


# -- the loop pumped by hand --------------------------------------------------


def test_pump_carries_out_a_deferred_deletion(pump):
    widget = QWidget()
    widget.deleteLater()
    pump(0)  # one turn is enough
    assert not shiboken6.isValid(widget)


def test_pump_until_sees_a_deferred_deletion(pump_until):
    widget = QWidget()
    widget.deleteLater()
    assert pump_until(lambda: not shiboken6.isValid(widget), timeout=0.2)


# -- nobody else makes one ----------------------------------------------------


def _makers(node, owner: str = ""):
    """The functions under ``node`` that call a window's or a connector's class."""
    for child in ast.iter_child_nodes(node):
        inside = getattr(child, "name", owner)
        here = inside if isinstance(child, ast.FunctionDef) else owner
        if isinstance(child, ast.Call):
            called = getattr(child.func, "id", getattr(child.func, "attr", None))
            if called in ("MainWindow", "OptilandConnector"):
                yield here
        yield from _makers(child, here)


def test_only_the_fixtures_make_a_window_or_a_connector():
    allowed = ("test_multiconfig.py", "test_the_state_keeps_no_connector_alive")
    found = [
        (path.name, owner)
        for path in sorted(Path(__file__).parent.glob("*.py"))
        if path.name != "conftest.py"
        for owner in _makers(ast.parse(path.read_text(encoding="utf-8")))
    ]
    assert found == [allowed]
