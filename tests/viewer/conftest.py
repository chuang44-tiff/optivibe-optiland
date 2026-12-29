"""Fixtures for the viewer tests: one QApplication, one MainWindow, pumping.

PySide6 is the optional extra these tests need: the modules skip without it,
but every check runs them with ``optiland[gui]`` installed. A ``MainWindow``
takes seconds to build, so exactly one is shared per module and each test gets
a fresh ``WatchViewer`` against it; only a test that needs a window of its own
makes one, with ``make_window``. The event loop is pumped by hand — these tests
use no pytest-qt — always bounded by a wall-clock deadline, never by a loop
count.

A connector starts calculation processes of some 600 MB each. Whoever makes
a window or a connector gets it from a fixture here, which ends them.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QCoreApplication, QEvent  # noqa: E402

TIMEOUT = 20.0
#: How long :func:`close_processes` waits for the processes to end.
CLOSE_TIMEOUT = 15.0


def close_processes(connectors, pump_until) -> None:
    """End the calculation processes of ``connectors``.

    All are told to shut down first; then the event loop runs once for all,
    since Optiland ends a process only while it turns.

    Raises:
        AssertionError: When processes are left after :data:`CLOSE_TIMEOUT`.
    """
    from shiboken6 import isValid

    def usable(thing) -> bool:
        return thing is not None and isValid(thing)

    waiting = []
    for connector in connectors:
        jobs = getattr(connector, "calculation_jobs", None)
        if usable(jobs):
            jobs.shutdown()
            waiting.append(jobs)
        lane = getattr(connector, "tolerancing_lane", None)
        jobs = getattr(lane, "jobs", None)
        if usable(lane) and usable(jobs):
            lane.shutdown()
            waiting.append(jobs)

    def left() -> int:
        return sum(1 for j in waiting if isValid(j) and j._process is not None)

    pump_until(lambda: not left(), CLOSE_TIMEOUT)
    if left():
        raise AssertionError(f"{left()} calculation processes are still running")


@pytest.fixture(scope="session", autouse=True)
def compiled_tracing() -> None:
    """Have numba compile Optiland's ray tracing before any test waits for it.

    On a fresh machine the first drawing compiles it in the window's calculation
    process, while the test's deadline runs: on a slow machine that can take
    longer than the deadline. Compiled here, it comes from numba's cache on disk.
    """
    import optiland.backend as be
    from optiland.samples.objectives import CookeTriplet

    pupil = be.linspace(-1.0, 1.0, 3)
    CookeTriplet().trace_generic(0.0, 1.0, Px=be.zeros(3), Py=pupil, wavelength=0.55)


@pytest.fixture(scope="module")
def qapp():
    """The one ``QApplication`` of this module, made once and kept."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def quitting(qapp, monkeypatch):
    """A stand-in whose ``aboutToQuit`` the viewers built in this test listen to.

    A program sends that signal once. A test that sends the application's own by
    hand sends it to everything else in the process too: with QtWebEngine in the
    process the second time is a segmentation fault in Qt. Only the viewer gets
    the stand-in; ``QApplication.instance`` itself is left alone.
    """
    from PySide6.QtCore import QObject, Signal

    from optivibe_optiland import viewer as viewer_module

    class Quitting(QObject):
        aboutToQuit = Signal()

    class Application:
        def instance(self):
            return stand_in

        def __getattr__(self, name):
            return getattr(gui.QApplication, name)

    stand_in = Quitting()
    gui = viewer_module._load_gui()
    seen = SimpleNamespace(**{**vars(gui), "QApplication": Application()})
    monkeypatch.setattr(viewer_module, "_load_gui", lambda: seen)
    yield stand_in


def drain_recovery(window) -> None:
    """End the window's scan for recovery files, before anything deletes it.

    A ``MainWindow`` starts that scan in its constructor. Wait for its end
    here: deleting a window while the scan runs hangs. A test's window may be
    deleted by the test, or by Python once the test drops it; neither closes it
    first.
    """
    recovery = getattr(window, "recovery", None)
    if recovery is not None:
        recovery.shutdown(10_000)


@pytest.fixture(scope="module")
def watch_window(qapp, pump_until):
    """The one shared ``MainWindow``: seconds to build, one per module.

    The window is deliberately never closed: its close is a two-phase
    asynchronous shutdown (``closeEvent`` in ``main_window.py``), and the
    module-scoped ``QApplication`` outlives the tests anyway. Its calculation
    processes are ended once the module is over.
    """
    from optiland_gui.main_window import MainWindow

    window = MainWindow()
    drain_recovery(window)
    window.panel_manager.activate_workspace("design")  # as the viewer's main() does
    yield window
    close_processes([window.connector], pump_until)


@pytest.fixture
def make_window(qapp, pump_until):
    """Make ``MainWindow``s of a test's own; their processes end after it."""
    made = []

    def _make():
        from optiland_gui.main_window import MainWindow

        window = MainWindow()
        drain_recovery(window)
        made.append(window.connector)
        return window

    yield _make
    close_processes(made, pump_until)


@pytest.fixture
def make_connector(qapp, pump_until):
    """Make ``OptilandConnector``s; their processes end after the test."""
    made = []

    def _make():
        from optiland_gui.optiland_connector import OptilandConnector

        made.append(OptilandConnector())
        return made[-1]

    yield _make
    close_processes(made, pump_until)


@pytest.fixture
def pump(pump_until):
    """Drain the Qt event loop for a bounded wall-clock span, one turn at least."""

    def _pump(seconds: float = 0.05) -> None:
        pump_until(lambda: False, seconds)

    return _pump


@pytest.fixture(scope="module")
def pump_until(qapp):
    """Drain the event loop until ``predicate()`` holds, within bounds.

    Each turn also carries out the delayed deletions (``deleteLater``), as the
    real loop does between turns; ``processEvents`` alone does not, and the
    widgets given up would pile up from test to test. Not to be called from
    inside a slot: there Qt would delete too early.

    Returns:
        True when the predicate came true, False when the timeout ran out;
        the caller turns a False into a failure naming what it waited for.
    """

    def _until(predicate, timeout: float = TIMEOUT) -> bool:
        deadline = time.monotonic() + timeout
        while True:
            qapp.processEvents()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            if predicate():
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.005)

    return _until


@pytest.fixture
def activate(qapp, pump, pump_until):
    """Activate a window, after another one was the active one.

    On Windows, offscreen, Qt's record of the focus window can be stale: it names
    a window while no window is active, and ``activateWindow`` on that window
    then changes nothing. Nothing is asserted here: the caller's own wait judges.
    """
    from PySide6.QtWidgets import QWidget

    def _activate(window) -> None:
        small = QWidget()
        try:
            small.show()
            small.activateWindow()
            was_active = pump_until(lambda: qapp.activeWindow() is small, 2.0)
            window.activateWindow()
            if was_active:
                pump_until(lambda: qapp.activeWindow() is window, 2.0)
        finally:
            small.close()
            small.deleteLater()
            pump()

    return _activate


@pytest.fixture
def make_viewer(watch_window):
    """Build ``WatchViewer``s on the shared window, shut down after the test."""
    from optivibe_optiland.viewer import WatchViewer

    built = []

    def _make(root) -> WatchViewer:
        viewer = WatchViewer(root, watch_window.connector, watch_window)
        built.append(viewer)
        return viewer

    yield _make
    for viewer in reversed(built):
        viewer.shutdown()


@pytest.fixture
def make_agent():
    """Connect ``FakeAgent``s to a viewer's port, closed after the test."""
    from fakeagent import FakeAgent

    agents = []

    def _make(viewer) -> FakeAgent:
        agent = FakeAgent(viewer.port, viewer.token)
        agents.append(agent)
        return agent

    yield _make
    for agent in agents:
        agent.close()
