"""Python's cyclic collection runs on the main thread only.

No test here switches automatic collection on in its own process: what does so
runs in a process of its own.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

from optivibe_optiland import main_thread_gc
from optivibe_optiland import viewer as viewer_module

BUSY, QUIET = 2000, 1999
TICK = ["disable"]
YOUNG = ["disable", "young"]
FULL = ["disable", "full"]


class FakeGc:
    """What ``main_thread_gc`` uses of ``gc``, noting what it is asked."""

    def __init__(self, log=None, enabled=True):
        """Say that collection is ``enabled``, and note in ``log``."""
        self.log = [] if log is None else log
        self.enabled = enabled
        self.count = 0
        self.during = None  # called inside the next collection, once

    def isenabled(self):
        """What the test set."""
        return self.enabled

    def get_count(self):
        """The new objects the test set."""
        return (self.count, 0, 0)

    def disable(self):
        """Note it."""
        self.log.append("disable")

    def enable(self):
        """Note it."""
        self.log.append("enable")

    def freeze(self):
        """Note it."""
        self.log.append("freeze")

    def unfreeze(self):
        """Note it."""
        self.log.append("unfreeze")

    def collect(self, generation=2):
        """Note a young or a full collection."""
        self.log.append({0: "young", 2: "full"}[generation])
        during, self.during = self.during, None
        if during is not None:
            during()


@pytest.fixture
def fake(monkeypatch):
    """A stand-in for the name ``gc`` in the module, not for ``gc`` itself."""
    fake = FakeGc()
    monkeypatch.setattr(main_thread_gc, "gc", fake)
    return fake


def _tick(collector, fake, count) -> list:
    """One tick with ``count`` new objects; what it asked of ``gc``."""
    fake.count = count
    del fake.log[:]
    collector.tick()
    return list(fake.log)


# -- switch_off and tick -------------------------------------------------------


def test_switch_off_disables_collects_and_freezes(fake):
    main_thread_gc.switch_off()
    assert fake.log == ["disable", "full", "freeze"]


def test_switch_off_leaves_a_process_that_had_collection_off(fake):
    fake.enabled = False
    main_thread_gc.switch_off()
    assert fake.log == []


def test_a_tick_is_busy_from_2000_new_objects(fake):
    collector = main_thread_gc.MainThreadCollector()
    assert _tick(collector, fake, 1999) == TICK
    assert _tick(collector, fake, 2000) == YOUNG


@pytest.mark.parametrize("quiet_between", [False, True], ids=["in a row", "spaced"])
def test_the_40th_busy_tick_since_a_full_one_is_full(fake, quiet_between):
    collector = main_thread_gc.MainThreadCollector()
    for _ in range(39):
        assert _tick(collector, fake, BUSY) == YOUNG
        if quiet_between:
            assert _tick(collector, fake, QUIET) == TICK
    assert _tick(collector, fake, BUSY) == FULL
    assert _tick(collector, fake, BUSY) == YOUNG  # the count starts again


def test_8_quiet_ticks_after_a_busy_one_collect_all_once(fake):
    collector = main_thread_gc.MainThreadCollector()
    _tick(collector, fake, BUSY)
    ticks = [_tick(collector, fake, QUIET) for _ in range(20)]
    assert ticks == [TICK] * 7 + [FULL] + [TICK] * 12


def test_the_full_collection_of_the_40th_leaves_nothing_for_a_pause(fake):
    collector = main_thread_gc.MainThreadCollector()
    for _ in range(40):
        _tick(collector, fake, BUSY)
    assert [_tick(collector, fake, QUIET) for _ in range(8)] == [TICK] * 8


def test_a_busy_tick_starts_the_pause_again(fake):
    collector = main_thread_gc.MainThreadCollector()
    _tick(collector, fake, BUSY)
    for _ in range(7):
        _tick(collector, fake, QUIET)
    assert _tick(collector, fake, BUSY) == YOUNG
    assert [_tick(collector, fake, QUIET) for _ in range(8)] == [TICK] * 7 + [FULL]


def test_a_tick_within_a_tick_does_nothing(fake):
    collector = main_thread_gc.MainThreadCollector()
    fake.during = collector.tick  # a finalizer that turns the event loop
    assert _tick(collector, fake, BUSY) == YOUNG
    assert _tick(collector, fake, BUSY) == YOUNG


def test_the_tick_after_one_that_raised_works(fake):
    def boom():
        msg = "a callback of the collection"
        raise RuntimeError(msg)

    collector = main_thread_gc.MainThreadCollector()
    for _ in range(39):
        _tick(collector, fake, BUSY)
    fake.during = boom
    with pytest.raises(RuntimeError):
        _tick(collector, fake, BUSY)  # the full one
    assert _tick(collector, fake, BUSY) == YOUNG  # not full a second time


def test_a_tick_on_another_thread_does_nothing(fake):
    collector = main_thread_gc.MainThreadCollector()
    fake.count = BUSY
    thread = threading.Thread(target=collector.tick)
    thread.start()
    thread.join(20)
    assert not thread.is_alive() and fake.log == []


# -- the viewer's main ---------------------------------------------------------


class Application:
    """An application that ends at once."""

    def exec(self):
        """Return at once."""
        return 0


class Program:
    """``viewer.main`` over stand-ins; ``log`` notes what happened, in order."""

    def __init__(self, monkeypatch, tmp_path):
        """Put the stand-ins in place; the root is ``tmp_path``."""
        self.log: list = []
        self.gc = FakeGc(self.log)
        self.timers: list = []
        self.running: list = []  # whether the timer ran when MainWindow was built
        self.fails = None  # the step that raises
        self.on_made = None  # told of the timer and of the application
        self.argv = ["--root", str(tmp_path)]
        self.monkeypatch = monkeypatch
        monkeypatch.setattr(main_thread_gc, "gc", self.gc)
        monkeypatch.setattr(viewer_module, "_load_gui", self._gui)
        monkeypatch.setattr(viewer_module, "WatchViewer", self._viewer)

    def _step(self, name):
        self.log.append(name)
        if self.fails == name:
            msg = f"{name} failed"
            raise RuntimeError(msg)

    def _gui(self):
        program = self

        class Timer:
            def __init__(self):  # no arguments: a timer without a parent
                self.slots: list = []
                self.interval = None
                self.running = False
                self.timeout = SimpleNamespace(connect=self.slots.append)
                if program.on_made:
                    program.on_made(self, "timer")
                else:
                    program.timers.append(self)  # which keeps it alive

            def start(self, milliseconds):
                self.interval, self.running = milliseconds, True

            def stop(self):
                self.running = False

        return SimpleNamespace(
            create_application=self._application,
            MainWindow=self._window,
            QTimer=Timer,
        )

    def _application(self, argv):
        self._step("create_application")
        app = Application()
        if self.on_made:
            self.on_made(app, "application")
        return app

    def _window(self):
        self.running = [timer.running for timer in self.timers]
        self._step("MainWindow")
        nothing = lambda: None  # noqa: E731
        return SimpleNamespace(connector=object(), show=nothing, hide=nothing)

    def _viewer(self, *args):
        if self.fails == "refused":
            raise viewer_module.ViewerRefused("refused after the gate")
        self._step("WatchViewer")

    def run(self):
        """Call ``main``; its exit code."""
        return viewer_module.main(self.argv)


@pytest.fixture
def program(monkeypatch, tmp_path):
    return Program(monkeypatch, tmp_path)


def test_main_switches_off_before_the_window_and_runs_the_timer(program):
    assert program.run() == 0
    assert program.log == [
        "disable",
        "full",
        "freeze",
        "create_application",
        "MainWindow",
        "WatchViewer",
    ]
    (timer,) = program.timers
    assert timer.interval == 250
    assert program.running == [True] and not timer.running
    (tick,) = timer.slots
    del program.log[:]
    program.gc.count = BUSY
    tick()
    assert program.log == YOUNG


@pytest.mark.parametrize("fails", ["refused", "MainWindow", "WatchViewer"])
def test_the_timer_is_stopped_on_every_way_out(program, fails):
    program.fails = fails
    if fails == "refused":
        assert program.run() == 2
    else:
        with pytest.raises(RuntimeError, match=f"{fails} failed"):
            program.run()
    (timer,) = program.timers
    assert program.running == [True] and not timer.running
    assert "enable" not in program.log and "unfreeze" not in program.log


def test_the_timer_goes_before_the_application(program):
    # asked as "does it go while main still runs": which local of a returning
    # function goes first differs between Python versions
    gone: list = []

    def note(name):
        frame, running = sys._getframe(), []
        while frame is not None:
            running.append(frame.f_code)
            frame = frame.f_back
        gone.append((name, viewer_module.main.__code__ in running))

    program.on_made = lambda made, name: weakref.finalize(made, note, name)
    assert program.run() == 0
    assert ("timer", True) in gone and ("application", False) in gone


def test_an_application_that_cannot_be_made_is_reported_as_itself(program):
    program.fails = "create_application"
    with pytest.raises(RuntimeError, match="create_application failed"):
        program.run()


@pytest.mark.parametrize("refusal", ["arguments", "gate"])
def test_a_refused_start_up_leaves_collection_as_it_was(program, refusal):
    if refusal == "arguments":
        program.argv = []
    else:
        program.monkeypatch.setattr(viewer_module, "_startup_blocker", lambda _: "no")
    assert program.run() == 2
    assert program.log == []


# -- the real window -------------------------------------------------------------

_REAL_MAIN = """
import faulthandler, gc, os, sys, threading, time
tests, root = sys.argv[1:]
faulthandler.enable()
faulthandler.dump_traceback_later(60, exit=True)
main_thread = threading.main_thread().ident
started = []

def note(phase, info):
    if phase == "start":
        started.append(threading.get_ident())
        if started[-1] != main_thread:
            os.write(1, b"COLLECTED OFF THE MAIN THREAD\\n")

gc.callbacks.append(note)
gc.set_threshold(200)
sys.path.insert(0, tests)
from isolate import isolate_settings
isolate_settings()
from PySide6.QtCore import QRunnable, QThreadPool, QTimer
from optivibe_optiland import viewer

shared, done, window, keep = [], [], [], []

def allocate():
    for i in range(50000):
        shared.append([i])
    done.append(True)

class Task(QRunnable):
    def run(self):
        allocate()

def finish(collected):
    print("the timer collected on the main thread after exec began:", collected,
          len(done), flush=True)
    keep[0].stop()
    window[0].close()

def begin():
    del started[:]  # what follows is after exec began
    QThreadPool.globalInstance().start(Task())
    threading.Thread(target=allocate).start()
    limit = []

    def look():
        if len(done) < 2:
            return
        limit.append(time.monotonic() + 10)
        if main_thread in started:
            finish(True)
        elif time.monotonic() > limit[0]:
            finish(False)

    keep.append(QTimer())
    keep[0].timeout.connect(look)
    keep[0].start(20)

real_load_gui = viewer._load_gui

def load_gui():
    gui = real_load_gui()
    real_window, real_application = gui.MainWindow, gui.create_application

    def make_window():
        window.append(real_window())
        return window[-1]

    def make_application(argv):
        app = real_application(argv)
        real_exec = app.exec

        def run():
            QTimer.singleShot(0, begin)
            return real_exec()

        app.exec = run
        return app

    gui.MainWindow, gui.create_application = make_window, make_application
    return gui

viewer._load_gui = load_gui
sys.exit(viewer.main(["--root", root]))
"""


def test_the_real_window_is_collected_on_its_main_thread_only(tmp_path):
    script, root = tmp_path / "window.py", tmp_path / "root"
    script.write_text(_REAL_MAIN, encoding="utf-8")
    root.mkdir()
    done = subprocess.run(
        [sys.executable, str(script), str(Path(__file__).parent), str(root)],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen", "MPLBACKEND": "Agg"},
        check=False,
    )
    said = f"{done.stdout[-1500:]}\n{done.stderr[-3000:]}"
    assert "OFF THE MAIN THREAD" not in done.stdout, said
    assert "after exec began: True 2" in done.stdout, said
    assert done.returncode == 0, said


# -- the hook of tests/conftest.py -----------------------------------------------

_LOAD_CONFTEST = """
import importlib.util, sys
{first}
spec = importlib.util.spec_from_file_location("under_test", {path!r})
under_test = importlib.util.module_from_spec(spec)
spec.loader.exec_module(under_test)
pytest_runtest_teardown = under_test.pytest_runtest_teardown
"""

_COLLECTED_BY_THE_HOOK = """
import gc, weakref
import pytest

seen = {}

class Cycle:
    def __init__(self):
        self.me = self

@pytest.fixture
def holds_a_cycle():
    cycle = Cycle()
    seen["held"] = weakref.ref(cycle)
    yield

@pytest.fixture
def switches_on():
    yield
    seen["on at teardown"] = gc.isenabled()
    gc.enable()

def test_holds(holds_a_cycle):
    assert not gc.isenabled()

def test_the_cycle_is_gone():
    assert seen["held"]() is None

def test_an_old_cycle():
    cycle = Cycle()
    gc.collect()
    gc.collect()
    seen["old"] = weakref.ref(cycle)

def test_no_young_collection_takes_it():
    assert seen["old"]() is not None

@pytest.mark.parametrize("number", range(16))
def test_fills(number):
    pass

def test_the_20th_took_it():
    assert seen["old"]() is None

def test_switches_it_on(switches_on):
    gc.enable()

def test_it_was_off_and_is_off_again():
    assert seen["on at teardown"] is False
    assert not gc.isenabled()
"""

_LEFT_ON = """
import gc

def test_on():
    assert gc.isenabled()

def test_still_on():
    assert gc.isenabled()
"""


def _inner_run(tmp_path, tests: str, first: str = "") -> str:
    """A pytest run of its own, with the hook of this repository's conftest."""
    conftest = Path(__file__).parents[1] / "conftest.py"
    (tmp_path / "conftest.py").write_text(
        _LOAD_CONFTEST.format(first=first, path=str(conftest)), encoding="utf-8"
    )
    (tmp_path / "test_inner.py").write_text(tests, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:xdist",
            "-p",
            "no:cacheprovider",
            f"--rootdir={tmp_path}",
            "test_inner.py",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        check=False,
    )
    assert done.returncode == 0, f"{done.stdout[-3000:]}\n{done.stderr[-1000:]}"
    return done.stdout


def test_the_tests_are_collected_between_them(tmp_path):
    assert "23 passed" in _inner_run(tmp_path, _COLLECTED_BY_THE_HOOK)


def test_without_the_gui_extra_collection_stays_on(tmp_path):
    hidden = 'sys.modules["PySide6"] = None  # as if it were not installed'
    assert "2 passed" in _inner_run(tmp_path, _LEFT_ON, first=hidden)
