"""A window that is opened while the agent works: what is kept, and the looking.

Where time decides, the link's clock is injected and ``_look`` is called
directly; a thread is waited for on an event or a condition with a wide bound.
A dial that has to hang is a replaced ``create_connection`` that waits for an
event.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402
from optiland.optimization import CancelToken, OptimizationProblem  # noqa: E402
from optiland.tolerancing.monte_carlo import MonteCarlo  # noqa: E402

import optivibe_optiland.design.optimize as opt  # noqa: E402
from optivibe_optiland import server as server_module  # noqa: E402
from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland import watch  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402
from optivibe_optiland.watch import WatchLink  # noqa: E402

from test_get_viewer_lens import _Answering, _ok, _sample_optic, _wire  # noqa: E402
from test_watch import _RefusingOs  # noqa: E402
from test_watch_events import (  # noqa: E402
    COOKE_RADIUS_1,
    ONE_RADIUS,
    RMS,
    ROWS,
    SYSTEM,
    _answer_with_stop,
    _FakeResult,
    _wait_until_cancelled,
)
from watchfake import FakeViewer, dead_port  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

WIDE = 30.0
# for a call that must return while a dial is held
PROMPT = 2.0

LENS = {"event": "lens", "handle": "lens-1", "tool": "load_lens", "optic": {}}
START = {"event": "run", "state": "start", "tool": "optimize", "stop_reason": None}
CHECK = {**START, "state": "check"}
END = {**START, "state": "end"}
SETUP = {"event": "setup", "handle": "lens-1", "merit": None}
MARK = {"event": "call", "tool": "mark", "ok": True, "code": None}
ZOOM = [{"name": "near", "gaps": {"2": 1.0}}, {"name": "far", "gaps": {"2": 2.0}}]


def _until(predicate, what: str) -> None:
    deadline = time.monotonic() + WIDE
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.01)


def _start(call) -> threading.Thread:
    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    return thread


def _join(thread: threading.Thread, bound: float = WIDE) -> None:
    thread.join(bound)
    assert not thread.is_alive(), "it did not return"


def _following(link: WatchLink) -> list[threading.Thread]:
    return [
        thread
        for thread in threading.enumerate()
        if getattr(thread, "_target", None) == link._follow
    ]


def _all_following() -> set[threading.Thread]:
    return {
        thread
        for thread in threading.enumerate()
        if getattr(getattr(thread, "_target", None), "__func__", None)
        is WatchLink._follow
    }


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value


class _Dials:
    """The link's dials: counted, held while ``hold`` is clear, then made."""

    def __init__(self, monkeypatch) -> None:
        self.count = 0
        self.socks: list = []
        self.hold = threading.Event()
        self.hold.set()
        self.under_way = threading.Event()
        self.before = None
        self.error: Exception | None = None
        self._real = socket.create_connection
        names = ("SHUT_RDWR", "SOL_SOCKET", "SO_SNDBUF")
        stand = SimpleNamespace(**{name: getattr(socket, name) for name in names})
        stand.create_connection = self._dial
        monkeypatch.setattr(watch, "socket", stand)

    def _dial(self, address, timeout):
        self.count += 1
        self.under_way.set()
        if self.before is not None:
            self.before()
        assert self.hold.wait(WIDE), "a dial was never let go"
        if self.error is not None:
            raise self.error
        sock = self._real(address, timeout=timeout)
        self.socks.append(sock)
        return sock


@pytest.fixture
def dials(monkeypatch):
    record = _Dials(monkeypatch)
    yield record
    record.hold.set()


class _Window:
    """A window on a real port file that records each connection's events.

    With ``one`` it keeps the first link and closes every later one while that
    one lasts, as the real window does.
    """

    def __init__(self, root, one: bool = False) -> None:
        self.one = one
        self.links: list[list[dict]] = []
        self.ended: list[bool] = []
        self.refused = 0
        self._holder: socket.socket | None = None
        self._conns: list[socket.socket] = []
        self._cond = threading.Condition()
        self.viewer = FakeViewer(root, accept=False)
        _start(self._accept)

    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self.viewer._server.accept()
            except OSError:
                return
            with self._cond:
                if self.one and self._holder is not None:
                    self.refused += 1
                    conn.close()
                    self._cond.notify_all()
                    continue
                self._holder = conn
                self._conns.append(conn)
                index = len(self.links)
                self.links.append([])
                self.ended.append(False)
                self._cond.notify_all()
            _start(lambda conn=conn, index=index: self._read(conn, index))

    def _read(self, conn: socket.socket, index: int) -> None:
        with contextlib.suppress(OSError, ValueError):
            for line in conn.makefile("rb"):
                with self._cond:
                    self.links[index].append(json.loads(line))
                    self._cond.notify_all()
        with self._cond:
            self.ended[index] = True
            if self._holder is conn:
                self._holder = None
            self._cond.notify_all()

    def wait(self, predicate, what: str) -> None:
        with self._cond:
            assert self._cond.wait_for(predicate, WIDE), f"{what}: {self.links}"

    def events(self, count: int, index: int = 0) -> list[dict]:
        self.wait(
            lambda: len(self.links) > index and len(self.links[index]) >= count,
            f"{count} events",
        )
        return list(self.links[index])

    def close(self) -> None:
        for conn in self._conns:
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)
            conn.close()
        self.viewer.close()


@pytest.fixture
def made():
    """Links and windows to be closed after the test, in any order."""
    things: list = []
    yield things
    for thing in things:
        if isinstance(thing, WatchLink):
            thing.unfollow()
        if isinstance(thing, DesignSession):
            thing._shutdown_watch()
        else:
            thing.close()


def _link(made, root, **kwargs) -> WatchLink:
    link = WatchLink(root, **kwargs)
    made.append(link)
    return link


def _window(made, root, **kwargs) -> _Window:
    window = _Window(root, **kwargs)
    made.append(window)
    return window


def _session(made, root) -> DesignSession:
    session = DesignSession(root)
    made.append(session)
    return session


def _dead_window(root) -> None:
    FakeViewer(root, port=dead_port(), accept=False).close()


def _kinds(events: list[dict]) -> list[str]:
    return [
        f"run:{e['state']}" if e["event"] == "run" else e["event"] for e in events
    ]


# --- 1 to 4: what a late window is greeted with --------------------------------


def test_a_window_in_the_middle_of_a_run_is_greeted_before_any_step(made, tmp_path):
    link = _link(made, tmp_path)
    for event in (LENS, START, SETUP):
        link.publish(event)
    window = _window(made, tmp_path)
    link.poll()
    link.publish({"event": "step", "iter": 1})
    events = window.events(5)
    assert _kinds(events) == ["hello", "lens", "run:start", "setup", "step"]
    assert [event["seq"] for event in events[1:]] == [1, 2, 3, 4]


def _greeting(made, link: WatchLink, root) -> list[dict]:
    """What a new window is greeted with, between its hello and a mark."""
    window = _window(made, root)
    link.poll()
    link.publish(MARK)
    window.wait(
        lambda: window.links and MARK["tool"] in str(window.links[0]), "the mark"
    )
    link.close()
    return [{k: v for k, v in e.items() if k != "seq"} for e in window.links[0][1:-1]]


def test_what_is_kept_of_a_run(made, tmp_path):
    link = _link(made, tmp_path)
    link.publish(LENS)
    for event in (SETUP, CHECK):  # no run: not kept
        link.publish(event)
    for event in ("step", "call", "stop_ack", "request", "taken"):
        link.publish({"event": event})
    assert _greeting(made, link, tmp_path) == [LENS]

    link.publish(START)
    link.publish({**SETUP, "step": 1})
    link.publish({**SETUP, "step": 2})  # the next step of a ramp
    for event in ("step", "call", "request", "taken"):
        link.publish({"event": event})
    link.publish(CHECK)
    ramp = [LENS, START, {**SETUP, "step": 2}, CHECK]
    assert _greeting(made, link, tmp_path) == ramp

    link.publish(END)
    assert _greeting(made, link, tmp_path) == [LENS]

    link.publish(START)
    link.publish(SETUP)
    link.publish(START)  # a new start forgets the old setup
    assert _greeting(made, link, tmp_path) == [LENS, START]


def test_an_event_published_during_the_dial_arrives_once(made, tmp_path, dials):
    link = _link(made, tmp_path)
    dials.before = lambda: link.publish(START)
    window = _window(made, tmp_path)
    link.poll()
    link.publish(MARK)
    assert _kinds(window.events(3)) == ["hello", "run:start", "call"]


@pytest.mark.parametrize("way", ["_shutdown_watch", "close"])
def test_a_dial_that_hangs_holds_nobody_up(
    made, tmp_path, dials, monkeypatch, way
):
    monkeypatch.setattr(watch, "LOOK_INTERVAL", 0.01)
    session = _session(made, tmp_path)
    link = session._watch
    window = _window(made, tmp_path)
    dials.hold.clear()
    token = CancelToken()
    link.arm(token)
    link.follow()
    assert dials.under_way.wait(WIDE)

    def meanwhile() -> None:
        link.arm(token)
        for number in range(50):
            link.publish({"event": "step", "iter": number})
        link.disarm()
        getattr(session, way)()

    done = threading.Event()
    _start(lambda: (meanwhile(), done.set()))
    assert done.wait(PROMPT), "a call waited for the dial"
    assert not dials.socks  # still held
    dials.hold.set()
    _until(
        lambda: dials.socks and (dials.socks[0].fileno() == -1 or link.connected),
        "the end of the attempt",
    )
    assert link.connected is False
    assert dials.socks[0].fileno() == -1
    window.wait(lambda: window.ended == [True], "the end of the connection")
    assert window.links == [[]]  # nothing was sent


# --- 5 to 7: when it dials -----------------------------------------------------


class _CountedOs:
    """``os`` as the link sees it, counting the ``lstat``."""

    def __init__(self) -> None:
        self.lstats = 0

    def __getattr__(self, name):
        return getattr(os, name)

    def lstat(self, path):
        self.lstats += 1
        return os.lstat(path)


def test_nothing_to_show_costs_nothing(made, tmp_path, dials, monkeypatch):
    counted = _CountedOs()
    monkeypatch.setattr(watch, "os", counted)
    link = _link(made, tmp_path)
    _window(made, tmp_path)
    link._look(threading.Event())
    assert (counted.lstats, dials.count) == (0, 0)


def test_without_a_run_the_window_is_left_alone_for_a_while(made, tmp_path, dials):
    clock = _Clock()
    link = _link(made, tmp_path, clock=clock)
    _window(made, tmp_path)
    link.keep(LENS)
    for moment, expected in ((0.0, 0), (2.9, 0), (3.0, 1)):
        clock.value = moment
        link._look(threading.Event())
        assert dials.count == expected, moment
    assert link.connected


def test_with_a_run_the_first_look_dials(made, tmp_path, dials):
    link = _link(made, tmp_path, clock=_Clock())
    _window(made, tmp_path)
    link.arm(CancelToken())
    link._look(threading.Event())
    assert dials.count == 1
    assert link.connected


def test_the_patience_starts_again(made, tmp_path, dials):
    clock = _Clock()
    link = _link(made, tmp_path, clock=clock)
    link.keep(LENS)
    window = _window(made, tmp_path)

    def look(moment: float) -> int:
        clock.value = moment
        link._look(threading.Event())
        return dials.count

    assert look(0.0) == 0
    window.viewer.write_port_file()  # a new version of the file
    assert look(3.1) == 0
    assert look(6.0) == 0
    away = tmp_path / "away"
    window.viewer.path.rename(away)  # the same version comes back later
    assert look(6.5) == 0
    away.rename(window.viewer.path)
    assert look(10.0) == 0
    assert look(13.0) == 1


def _turned_away(made, tmp_path):
    """A link with a lens that has tried a window nobody answers."""
    clock = _Clock()
    link = _link(made, tmp_path, clock=clock)
    link.keep(LENS)
    _dead_window(tmp_path)

    def look() -> None:
        link._look(threading.Event())

    look()
    clock.value = 3.0
    look()
    return link, look


def test_a_version_that_was_tried_is_left_alone(made, tmp_path, dials):
    _link_, look = _turned_away(made, tmp_path)
    look()
    assert dials.count == 1


def test_arm_grants_one_more_dial_to_the_thread(made, tmp_path, dials):
    link, look = _turned_away(made, tmp_path)
    link.arm(CancelToken())
    link.poll()
    assert dials.count == 1  # not poll's
    link.disarm()  # a short run has ended before the thread looked
    look()
    assert dials.count == 2
    look()
    assert dials.count == 2


def test_arm_with_an_open_link_grants_nothing(made, tmp_path, dials):
    link = _link(made, tmp_path)
    _window(made, tmp_path)
    link.poll()
    link.arm(CancelToken())
    link.close()
    link._look(threading.Event())
    assert dials.count == 1


def test_arm_before_there_was_a_file_grants_nothing(made, tmp_path, dials):
    link = _link(made, tmp_path)
    link.arm(CancelToken())
    _dead_window(tmp_path)
    link.poll()  # a tool call tries it first
    link._look(threading.Event())
    assert dials.count == 1


def test_a_grant_is_for_one_version_only(made, tmp_path, dials):
    link, look = _turned_away(made, tmp_path)
    link.arm(CancelToken())
    _dead_window(tmp_path)  # replaced before the look
    link.poll()  # a tool call tries the new version first
    look()
    assert dials.count == 2


def test_an_open_link_looks_at_no_file(made, tmp_path, monkeypatch):
    link = _link(made, tmp_path)
    link.keep(LENS)
    _window(made, tmp_path)
    link.poll()
    counted = _CountedOs()
    monkeypatch.setattr(watch, "os", counted)
    link._look(threading.Event())
    assert counted.lstats == 0


def test_retry_takes_the_grant(made, tmp_path, dials):
    link, look = _turned_away(made, tmp_path)
    link.arm(CancelToken())
    link.retry()
    link.poll()
    look()
    assert dials.count == 2


def test_a_look_that_finds_no_file_takes_the_grant(made, tmp_path, dials):
    link, look = _turned_away(made, tmp_path)
    link.arm(CancelToken())
    away = tmp_path / "away"
    link.path.rename(away)
    look()
    away.rename(link.path)  # the same version comes back
    link.poll()
    look()
    assert dials.count == 2


def test_a_link_opened_by_poll_takes_the_grant(made, tmp_path, dials):
    link, look = _turned_away(made, tmp_path)
    link.arm(CancelToken())
    older = tmp_path / "older"
    link.path.rename(older)
    _window(made, tmp_path)
    link.poll()
    assert link.connected
    link.close()
    link.path.unlink()
    older.rename(link.path)  # the version the grant was for comes back
    link.poll()
    look()
    assert dials.count == 3


def test_an_empty_port_file_is_not_noted(made, tmp_path, dials):
    link = _link(made, tmp_path)
    link.arm(CancelToken())
    link.path.write_bytes(b"")
    link._look(threading.Event())
    assert dials.count == 0
    assert (link._seen, link._attempted) == (None, None)


@pytest.mark.parametrize("when", ["before the look", "at the dial lock"])
def test_a_thread_told_to_end_dials_nothing(made, tmp_path, dials, when):
    link, look = _turned_away(made, tmp_path)
    link.arm(CancelToken())
    signal = threading.Event()
    if when == "before the look":
        signal.set()
        link._look(signal)
    else:
        link._dial = lock = _WaitedLock()
        with lock:
            thread = _start(lambda: link._look(signal))
            assert lock.waiting.wait(WIDE), "the look did not wait"
            signal.set()
        _join(thread)
    assert dials.count == 1
    look()  # the grant is still there for the next thread
    assert dials.count == 2


def test_the_next_window_of_a_run_is_greeted_in_full(made, tmp_path):
    link = _link(made, tmp_path)
    link.arm(CancelToken())
    for event in (LENS, START, SETUP):
        link.publish(event)
    greeting = ["hello", "lens", "run:start", "setup"]
    for _ in range(2):
        window = _window(made, tmp_path)
        link._look(threading.Event())
        assert _kinds(window.events(4)) == greeting
        window.close()
        _until(lambda: not link.connected, "the dead window")


def test_a_file_that_changes_under_the_look_waits_for_the_next(
    made, tmp_path, dials
):
    window = _window(made, tmp_path)
    changes = [window.viewer.write_port_file]

    def clock() -> float:  # read between the lstat and the dial
        if changes:
            changes.pop()()
        return 0.0

    link = _link(made, tmp_path, clock=clock)
    link.arm(CancelToken())
    link._look(threading.Event())
    assert dials.count == 0
    link._look(threading.Event())
    assert dials.count == 1


# --- 8: the thread -------------------------------------------------------------


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(watch, "LOOK_INTERVAL", 0.01)


def test_follow_twice_is_one_thread_and_unfollow_ends_it(made, tmp_path, quick):
    link = _link(made, tmp_path)
    link.follow()
    link.follow()
    (thread,) = _following(link)
    link.unfollow()
    _join(thread)


def test_a_thread_told_to_end_installs_nothing(made, tmp_path, dials, quick):
    link = _link(made, tmp_path)
    window = _window(made, tmp_path)
    link.arm(CancelToken())
    dials.hold.clear()
    link.follow()
    assert dials.under_way.wait(WIDE)
    link.unfollow()
    link.follow()
    dials.hold.set()
    _until(lambda: len(_following(link)) == 1 and link.connected, "the second")
    assert dials.socks[0].fileno() == -1
    assert link._sock is dials.socks[1]
    window.wait(lambda: len(window.links) == 2, "both connections")
    assert window.links[0] == []


def test_a_look_that_raises_is_not_the_last(made, tmp_path, quick, monkeypatch):
    link = _link(made, tmp_path)
    again = threading.Event()
    looks = []

    def look(signal):
        looks.append(signal)
        if len(looks) == 1:
            raise RuntimeError("one bad look")
        again.set()

    monkeypatch.setattr(link, "_look", look)
    link.follow()
    assert again.wait(WIDE)


def test_a_refused_thread_is_no_error(made, tmp_path, monkeypatch):
    link = _link(made, tmp_path)
    real = threading.Thread.start

    def start(self):
        if getattr(self, "_target", None) == link._follow:
            raise RuntimeError("refused")
        real(self)

    monkeypatch.setattr(threading.Thread, "start", start)
    link.follow()
    assert _following(link) == []
    monkeypatch.undo()
    link.follow()  # nothing was left in force
    assert len(_following(link)) == 1


# --- 9: poll beside the thread -------------------------------------------------


class _WaitedLock:
    """A lock that says when somebody has to wait for it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.waiting = threading.Event()

    def __enter__(self) -> None:
        if not self._lock.acquire(blocking=False):
            self.waiting.set()
            assert self._lock.acquire(timeout=WIDE)

    def __exit__(self, *exc) -> None:
        self._lock.release()


def _poll_beside_a_first_attempt(link, dials) -> None:
    """Hold the thread's dial, let a poll come to wait for it, then let go."""
    link._dial = lock = _WaitedLock()
    link.arm(CancelToken())
    dials.hold.clear()
    thread = _start(lambda: link._look(threading.Event()))
    assert dials.under_way.wait(WIDE)
    poll = _start(link.poll)
    assert lock.waiting.wait(WIDE), "poll did not wait"
    dials.hold.set()
    _join(thread)
    _join(poll)


def test_poll_waits_for_the_first_attempt_and_does_not_dial(made, tmp_path, dials):
    link = _link(made, tmp_path)
    _window(made, tmp_path)
    _poll_beside_a_first_attempt(link, dials)
    assert dials.count == 1
    assert link._sock is dials.socks[0]


def test_the_waiting_poll_does_not_dial_a_window_that_closed_at_once(
    made, tmp_path, dials
):
    link = _link(made, tmp_path)
    link._on_link = link.close  # gone before the attempt is over
    _window(made, tmp_path)
    _poll_beside_a_first_attempt(link, dials)
    assert dials.count == 1


def test_poll_does_not_wait_for_a_granted_attempt(made, tmp_path, dials):
    link = _link(made, tmp_path)
    _dead_window(tmp_path)
    link.poll()
    link.arm(CancelToken())
    dials.under_way.clear()
    dials.hold.clear()
    thread = _start(lambda: link._look(threading.Event()))
    assert dials.under_way.wait(WIDE)
    _join(_start(link.poll), PROMPT)
    assert dials.count == 2
    dials.hold.set()
    _join(thread)


def test_the_thread_leaves_a_link_that_poll_opened(made, tmp_path, dials):
    old = _window(made, tmp_path)
    port, older, newer = old.viewer.path, tmp_path / "older", tmp_path / "newer"
    port.rename(older)
    new = _window(made, tmp_path)
    opened: list = []

    def clock() -> float:  # read between the look's lstat and its attempt
        if not opened:  # a poll that had read the older file comes through
            opened.append(None)
            port.rename(newer)
            older.rename(port)
            link.poll()
            opened.append(link._sock)
            port.unlink()
            newer.rename(port)
        return 0.0

    link = _link(made, tmp_path, clock=clock)
    link.arm(CancelToken())
    link._look(threading.Event())
    assert link.connected
    assert link._sock is opened[1]
    assert (dials.count, new.links) == (1, [])


def test_poll_connects_after_an_attempt_given_up(made, tmp_path, dials, quick):
    link = _link(made, tmp_path)
    _window(made, tmp_path)
    link.arm(CancelToken())
    dials.hold.clear()
    link.follow()
    assert dials.under_way.wait(WIDE)
    (thread,) = _following(link)
    link.unfollow()
    dials.hold.set()
    _join(thread)
    assert not link.connected
    link.poll()
    assert link.connected


def test_retry_waits_for_an_attempt_under_way(made, tmp_path, dials):
    link = _link(made, tmp_path)
    link._dial = lock = _WaitedLock()
    _dead_window(tmp_path)
    dials.hold.clear()
    first = _start(link.poll)
    assert dials.under_way.wait(WIDE)
    retry = _start(link.retry)
    assert lock.waiting.wait(WIDE), "retry did not wait"
    dials.hold.set()
    _join(first)
    _join(retry)
    link.poll()
    assert dials.count == 2


def test_an_attempt_that_fails_in_any_way_counts(made, tmp_path, dials):
    link = _link(made, tmp_path)
    _dead_window(tmp_path)
    dials.error = RuntimeError("not an OSError")
    link.poll()
    link.poll()
    assert dials.count == 1


class _WaitedRLock:
    """The lock under the link's condition; says when somebody has to wait."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.waiting = threading.Event()
        for name in ("release", "_release_save", "_acquire_restore", "_is_owned"):
            setattr(self, name, getattr(self._lock, name))

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        return self._lock.acquire(blocking, timeout)

    def locked(self) -> bool:  # Condition asks for it from Python 3.14 on
        return self._lock.locked()

    def __enter__(self) -> None:
        if not self._lock.acquire(blocking=False):
            self.waiting.set()
            assert self._lock.acquire(timeout=WIDE)

    def __exit__(self, *exc) -> None:
        self._lock.release()


def test_a_close_while_the_reader_starts_waits_and_joins_both(
    made, tmp_path, monkeypatch
):
    link = _link(made, tmp_path)
    lock = _WaitedRLock()
    link._cond = threading.Condition(lock)
    _window(made, tmp_path)
    closed = threading.Event()
    closers: list = []
    threads: list = []  # the reader and the writer, as they are started
    held: list = []  # at each start: does the starting thread hold the lock
    waited: list = []  # at each start: is the close still waiting for it
    joined: list = []  # what the closing thread joins
    real = threading.Thread.start
    real_join = threading.Thread.join

    def close() -> None:
        link.close()
        closed.set()

    def start(self):
        target = getattr(self, "_target", None)
        if target == link._read_loop:  # the close tries first
            closers.append(_start(close))
            _until(lambda: lock.waiting.is_set() or closed.is_set(), "the close")
        if target in (link._read_loop, link._write_loop):
            threads.append(self)
            held.append(lock._is_owned())
            waited.append(lock.waiting.is_set() and not closed.is_set())
        real(self)

    def join(self, timeout=None):
        if threading.current_thread() in closers:
            joined.append(self)
        real_join(self, timeout)

    monkeypatch.setattr(threading.Thread, "start", start)
    monkeypatch.setattr(threading.Thread, "join", join)
    link.poll()
    _join(closers[0])
    assert held == [True, True], "a thread was started outside the lock"
    assert waited == [True, True], "the close did not wait for the lock"
    assert joined == threads, "the close did not join both threads"
    assert [thread.is_alive() for thread in threads] == [False, False]


# --- 10: what is kept ----------------------------------------------------------


@pytest.mark.parametrize("way", ["publish", "keep"])
def test_a_lens_that_cannot_be_sent_leaves_the_one_before(made, tmp_path, way):
    link = _link(made, tmp_path)
    link.keep(LENS)
    optic: dict = {}
    optic["self"] = optic
    getattr(link, way)({**LENS, "handle": "lens-2", "optic": optic})
    assert link._kept_lens == LENS


def test_what_is_kept_is_a_copy(made, tmp_path):
    link = _link(made, tmp_path)
    radii, gaps = [1.0], np.array([1.0])
    event = {**LENS, "optic": {"radius": 1.0, "radii": radii, "gaps": gaps}}
    link.keep(event)
    event["optic"]["radius"] = 2.0
    radii[0] = 2.0
    gaps[0] = 2.0
    assert link._kept_lens["optic"] == {"radius": 1.0, "radii": [1.0], "gaps": [1.0]}


# --- 11 and 12: a session with the live thread ---------------------------------


def _stub_a_run_that_a_window_joins(monkeypatch, root, made) -> dict:
    """``minimize`` during which a window appears; it steps once and waits."""
    box: dict = {}

    def fake(problem, method, **kwargs):
        observers, token = kwargs.get("observers") or (), kwargs.get("cancel_token")
        for observer in observers:
            observer.on_start(None)
        if token is not None and "viewer" not in box:
            box["viewer"] = FakeViewer(root, on_event=_answer_with_stop)
            made.append(box["viewer"])
            box["viewer"].wait_for_count(4, timeout=WIDE)
            for observer in observers:
                observer.on_step(None)
            box["stopped"] = _wait_until_cancelled(token, WIDE)
        for observer in observers:
            observer.on_end(None, _FakeResult())
        return _FakeResult()

    monkeypatch.setattr(opt, "minimize", fake)
    return box


@pytest.mark.parametrize("tool", ["optimize", "ramp_aperture"])
def test_a_window_joins_a_running_job_and_stops_it(
    made, tmp_path, monkeypatch, quick, tool
):
    session = _session(made, tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    if tool == "optimize":
        session.set_surface(handle, 1, radius=COOKE_RADIUS_1 * 1.15)
    box = _stub_a_run_that_a_window_joins(monkeypatch, tmp_path, made)
    session._watch.follow()

    if tool == "optimize":
        result = session.optimize(handle, ONE_RADIUS, [RMS], floors=None)
    else:
        result = session.ramp_aperture(
            handle,
            12.0,
            ONE_RADIUS,
            default_merit={"kind": "spot"},
            floors=None,
            step=0.5,
            max_steps=2,
            max_seconds=30,
        )

    assert box["stopped"]
    assert result["stop_reason"] == "cancelled"
    events = box["viewer"].wait_for_count(5, timeout=WIDE)
    assert _kinds(events[:5]) == ["hello", "lens", "run:start", "setup", "step"]
    assert events[2]["tool"] == tool
    assert events[3]["merit"] is None  # built before there was a window


def test_a_window_joins_a_tolerance_run_and_stops_it(
    made, tmp_path, monkeypatch, quick
):
    session = _session(made, tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    token = CancelToken()
    monkeypatch.setattr(session_module, "_new_cancel_token", lambda: token)
    box: dict = {}
    real = MonteCarlo.run

    def run(self, *args, **kwargs):
        viewer = box["viewer"] = FakeViewer(tmp_path)
        made.append(viewer)
        viewer.wait_for_count(3, timeout=WIDE)
        viewer.send({"cmd": "stop"})
        box["stopped"] = _wait_until_cancelled(token, WIDE)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(MonteCarlo, "run", run)
    session._watch.follow()

    result = session.tolerance_monte_carlo(
        handle,
        tolerances=[{"type": "radius", "surface": 1, "limit": 0.05}],
        operands=[{"type": "rms_spot_size", "Hx": 0.0, "Hy": 0.0}],
        trials=20,
    )

    assert box["stopped"]
    assert result["stop_reason"] == "cancelled"
    events = box["viewer"].wait_for_count(3, timeout=WIDE)
    assert _kinds(events[:3]) == ["hello", "lens", "run:start"]
    assert events[2]["tool"] == "tolerance_monte_carlo"


@pytest.mark.parametrize("last", ["load_lens", "set_zoom", "get_viewer_lens"])
def test_a_window_that_appears_while_nothing_runs_gets_the_lens(
    made, tmp_path, monkeypatch, quick, last
):
    monkeypatch.setattr(watch, "LOOK_PATIENCE", 0.05)
    session = _session(made, tmp_path)
    if last == "load_lens":
        handle = session.load_lens(sample="CookeTriplet")["handle"]
    elif last == "set_zoom":
        handle = session.new_lens()["handle"]
        session.build_lens(handle, ROWS, system=SYSTEM)
        session.set_zoom(handle, ZOOM)
    else:
        session.new_lens()
        optic = _wire(_sample_optic())
        first = _Answering(tmp_path, lambda number, _v: _ok(number, optic))
        made.append(first.viewer)
        handle = session.get_viewer_lens()["handle"]
        first.viewer.close()
        _until(lambda: not session._watch.connected, "the first window to go")
    window = _window(made, tmp_path)
    session._watch.follow()

    lens = window.events(2)[1]
    assert (lens["event"], lens["handle"], lens["tool"]) == ("lens", handle, last)
    assert ("zoom" in lens) is (last == "set_zoom")


@pytest.mark.parametrize("tool", ["get_viewer_lens", "setup_viewer_optimizer"])
@pytest.mark.parametrize("linked", [False, True])
def test_a_window_tool_sends_its_window_no_lens(made, tmp_path, tool, linked):
    session = _session(made, tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    optic = _wire(_sample_optic())

    def answer(number, _viewer):
        if tool == "get_viewer_lens":
            return _ok(number, optic)
        return {"cmd": "reply", "id": number, "ok": True}

    fake = _Answering(tmp_path, answer)
    made.append(fake.viewer)
    session._viewer_process = SimpleNamespace()  # a window that is waited for
    if linked:  # the greeting of this poll holds the kept lens
        session._watch.poll()
        fake.viewer.wait_for_count(2, timeout=WIDE)
        fake.viewer.reset()

    if tool == "get_viewer_lens":
        session.get_viewer_lens()
    else:
        done = session.setup_viewer_optimizer(handle, ONE_RADIUS, [RMS], floors=None)
        assert done["sent"]

    events = fake.viewer.wait_for(
        lambda seen: any(e["event"] == "call" for e in seen), timeout=WIDE
    )
    assert "lens" not in _kinds(events)
    assert session._viewer_process is None  # a window is here


# --- 13 to 16 ------------------------------------------------------------------


def _without_times(value):
    if isinstance(value, dict):
        return {k: _without_times(v) for k, v in value.items() if "time" not in k}
    if isinstance(value, list):
        return [_without_times(item) for item in value]
    return value


def test_without_a_window_nothing_changes(made, tmp_path, dials, monkeypatch, quick):
    asked: list = []
    real = OptimizationProblem.sum_squared

    def sum_squared(self):
        asked.append(None)
        return real(self)

    monkeypatch.setattr(OptimizationProblem, "sum_squared", sum_squared)

    def run(follow: bool):
        asked.clear()
        root = tmp_path / str(follow)  # each run writes its own trail
        root.mkdir()
        session = _session(made, root)
        setups: list = []
        publish = session._watch.publish

        def record(event):
            if event["event"] == "setup":
                setups.append(event)
            publish(event)

        monkeypatch.setattr(session._watch, "publish", record)
        if follow:
            session._watch.follow()
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        session.set_surface(handle, 1, radius=COOKE_RADIUS_1 * 1.15)
        result = session.optimize(
            handle, ONE_RADIUS, [RMS], floors=None, maxiter=10, max_seconds=60
        )
        assert [setup["merit"] for setup in setups] == [None]
        return _without_times(result), len(asked)

    assert run(False) == run(True)
    assert dials.count == 0


def test_the_thread_lives_while_the_server_serves(tmp_path):
    before = _all_following()
    server = server_module.create_server(tmp_path)
    assert _all_following() - before == set()

    async def serve():
        async with Client(server) as client:
            await client.list_tools()
            return _all_following() - before

    (thread,) = asyncio.run(serve())
    _join(thread)


@pytest.mark.parametrize("first", ["the one that runs", "the other"])
def test_two_sessions_on_one_folder(made, tmp_path, first):
    running = _session(made, tmp_path)
    running.load_lens(sample="CookeTriplet")
    other = _session(made, tmp_path)
    other.new_lens()
    clock = _Clock()
    running._watch._clock = other._watch._clock = clock
    window = _window(made, tmp_path, one=True)
    running._watch.arm(CancelToken())

    def look(session) -> None:
        session._watch._look(threading.Event())

    links = [running, other]
    for session in links if first == "the one that runs" else links[::-1]:
        look(session)
    assert window.events(2)[1]["tool"] == "load_lens"

    clock.value = 3.0
    look(other)  # turned away
    window.wait(lambda: window.refused == 1, "the refusal")
    _until(lambda: not other._watch.connected, "the closed link")
    running._watch.disarm()
    running.close()  # the holder ends
    window.wait(lambda: window.ended[0], "the holder's end")
    look(other)
    assert not other._watch.connected
    other._watch.arm(CancelToken())  # its next run
    look(other)
    assert window.events(2, index=1)[1]["tool"] == "new_lens"


def test_an_observer_that_cannot_be_made_leaves_nothing_armed(
    made, tmp_path, monkeypatch
):
    session = _session(made, tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]

    def broken(*args, **kwargs):
        raise RuntimeError("no observer")

    monkeypatch.setattr(session_module, "_StepObserver", broken)
    with pytest.raises(RuntimeError, match="no observer"):
        session.optimize(handle, ONE_RADIUS, [RMS], floors=None)
    assert not session._watch.is_active()


# --- a refused read of the port file -------------------------------------------


def _refusing(monkeypatch, call: str = "open", times: int = 0, on_refuse=None):
    stand = _RefusingOs(call, times, on_refuse)
    monkeypatch.setattr(watch, "os", stand)
    return stand


def _a_window_joins_a_tolerance_run(made, tmp_path, monkeypatch) -> None:
    """A window appears inside a tolerance run, is greeted and stops the run."""
    session = _session(made, tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    token = CancelToken()
    monkeypatch.setattr(session_module, "_new_cancel_token", lambda: token)
    box: dict = {}
    real = MonteCarlo.run

    def run(self, *args, **kwargs):
        viewer = box["viewer"] = FakeViewer(tmp_path)
        made.append(viewer)
        viewer.wait_for_count(3, timeout=WIDE)
        viewer.send({"cmd": "stop"})
        box["stopped"] = _wait_until_cancelled(token, WIDE)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(MonteCarlo, "run", run)
    session._watch.follow()

    result = session.tolerance_monte_carlo(
        handle,
        tolerances=[{"type": "radius", "surface": 1, "limit": 0.05}],
        operands=[{"type": "rms_spot_size", "Hx": 0.0, "Hy": 0.0}],
        trials=20,
    )

    assert box["stopped"]
    assert result["stop_reason"] == "cancelled"
    events = box["viewer"].wait_for_count(3, timeout=WIDE)
    assert _kinds(events[:3]) == ["hello", "lens", "run:start"]
    assert events[2]["tool"] == "tolerance_monte_carlo"


def test_a_window_whose_file_is_refused_once_joins_the_run(
    made, tmp_path, monkeypatch, quick
):
    refusing = _refusing(monkeypatch, times=1)
    _a_window_joins_a_tolerance_run(made, tmp_path, monkeypatch)
    assert refusing.refusals == 1


@pytest.mark.parametrize("call", ["open", "fstat", "read"])
def test_a_look_whose_read_is_refused_dials_at_the_next(
    made, tmp_path, dials, monkeypatch, call
):
    refusing = _refusing(monkeypatch, call, times=1)
    link = _link(made, tmp_path)
    _window(made, tmp_path)
    link.arm(CancelToken())
    link._look(threading.Event())
    assert refusing.refusals == 1
    assert (dials.count, link.connected) == (0, False)
    link._look(threading.Event())
    assert (dials.count, link.connected) == (1, True)


def test_a_refused_read_does_not_start_the_patience_again(
    made, tmp_path, dials, monkeypatch
):
    clock = _Clock()
    link = _link(made, tmp_path, clock=clock)
    link.keep(LENS)
    _window(made, tmp_path)
    refusing = _refusing(monkeypatch, times=1)
    link._look(threading.Event())
    clock.value = 3.0
    link._look(threading.Event())
    assert (refusing.refusals, dials.count) == (1, 0)
    link._look(threading.Event())
    assert dials.count == 1


def test_a_file_that_is_gone_at_the_open_was_not_tried(made, tmp_path, dials):
    _window(made, tmp_path)
    away = tmp_path / "away"
    moves = [lambda: link.path.rename(away)]

    def clock() -> float:  # read between the lstat and the open
        if moves:
            moves.pop()()
        return 0.0

    link = _link(made, tmp_path, clock=clock)
    link.arm(CancelToken())
    link._look(threading.Event())
    assert (moves, dials.count) == ([], 0)
    away.rename(link.path)  # the same version comes back
    link._look(threading.Event())
    assert dials.count == 1


def test_a_granted_try_that_is_refused_is_still_to_be_made(
    made, tmp_path, dials, monkeypatch
):
    link, look = _turned_away(made, tmp_path)
    link.arm(CancelToken())
    refusing = _refusing(monkeypatch, times=1)
    look()
    assert (refusing.refusals, dials.count) == (1, 1)
    link.poll()
    assert dials.count == 1  # not poll's
    look()
    assert dials.count == 2
    look()
    assert dials.count == 2


def test_the_grant_of_a_refused_try_is_there_for_the_next_thread(
    made, tmp_path, dials, monkeypatch
):
    link, look = _turned_away(made, tmp_path)
    link.arm(CancelToken())
    signal = threading.Event()
    refusing = _refusing(monkeypatch, times=1, on_refuse=signal.set)
    link._look(signal)
    assert (refusing.refusals, signal.is_set()) == (1, True)
    link.poll()
    assert dials.count == 1
    look()  # the next thread
    assert dials.count == 2


def test_a_first_attempt_that_is_refused_makes_no_grant(
    made, tmp_path, dials, monkeypatch
):
    link = _link(made, tmp_path)
    link.arm(CancelToken())
    _dead_window(tmp_path)
    refusing = _refusing(monkeypatch, times=1)
    link._look(threading.Event())
    assert (refusing.refusals, dials.count) == (1, 0)
    link.poll()
    assert dials.count == 1
    link._look(threading.Event())
    assert dials.count == 1


def test_a_file_that_goes_while_the_granted_try_is_refused_takes_the_grant(
    made, tmp_path, dials, monkeypatch
):
    link, look = _turned_away(made, tmp_path)
    link.arm(CancelToken())
    away = tmp_path / "away"

    def gone() -> None:
        link.path.rename(away)
        link.poll()

    refusing = _refusing(monkeypatch, times=1, on_refuse=gone)
    look()
    assert (refusing.refusals, dials.count) == (1, 1)
    away.rename(link.path)  # the same version comes back
    link.poll()
    assert dials.count == 2
    look()
    assert dials.count == 2


@pytest.mark.parametrize("way", ["look", "poll"])
def test_a_file_that_stays_refused_is_opened_once_a_time(
    made, tmp_path, dials, monkeypatch, way
):
    refusing = _refusing(monkeypatch, times=1000)
    link = _link(made, tmp_path)
    _window(made, tmp_path)
    link.arm(CancelToken())

    def once() -> None:
        if way == "look":
            link._look(threading.Event())
        else:
            link._poll_once()  # what poll would swallow is raised here

    for number in range(1, 6):
        once()
        assert (refusing.lstats, refusing.opens) == (number, number)
    assert (dials.count, link.connected) == (0, False)
    refusing.left = 0
    once()
    assert (dials.count, link.connected) == (1, True)


def test_a_malformed_file_is_read_once(made, tmp_path, dials, monkeypatch):
    refusing = _refusing(monkeypatch)
    link = _link(made, tmp_path)
    link.path.write_bytes(b"not json")
    link.arm(CancelToken())
    for _ in range(5):
        link._look(threading.Event())
    assert (refusing.opens, refusing.reads, dials.count) == (1, 1, 0)


@pytest.mark.skipif(os.name != "nt", reason="Windows refuses a file being renamed")
def test_a_window_whose_file_the_system_refuses_joins_the_run(
    made, tmp_path, monkeypatch, quick
):
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    refusing = _refusing(monkeypatch)  # refuses nothing: it watches the system

    own = tmp_path / "own"  # with no handle on it the same open goes through
    own.mkdir()
    FakeViewer(own, accept=False).close()
    info = os.lstat(own / watch.PORT_FILE_NAME)
    identity = (info.st_mtime_ns, info.st_size, info.st_ino)
    assert watch._read_port_file(own / watch.PORT_FILE_NAME, identity) is not None
    assert not refusing.refused.is_set()

    real = os.replace
    held: list = []

    def replace(source, target, **kwargs):
        if os.path.basename(target) != watch.PORT_FILE_NAME:
            return real(source, target, **kwargs)
        # DELETE and SYNCHRONIZE, shared with everybody, on an existing file:
        # the handle the rename itself holds, taken before it
        handle = kernel.CreateFileW(str(source), 0x00110000, 7, None, 3, 0, None)
        assert handle != wintypes.HANDLE(-1).value, ctypes.get_last_error()
        try:
            real(source, target, **kwargs)
            assert refusing.refused.wait(WIDE), "the open was not refused"
            held.append(target)
        finally:
            kernel.CloseHandle(handle)

    monkeypatch.setattr(os, "replace", replace)
    _a_window_joins_a_tolerance_run(made, tmp_path, monkeypatch)
    assert len(held) == 1
