"""``open_viewer``: the window is started with a stand-in child, never Optiland's.

The child is a small script that serves the watch protocol, ends at once or
only waits. A window that is there already is a socket server in this process.
Every child is ended after its test, and every wait is on a condition.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import os
import runpy
import socket
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from optiland.optimization import CancelToken  # noqa: E402

from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland import watch  # noqa: E402
from optivibe_optiland.session import CALL_TOKEN, DesignSession  # noqa: E402

from watchfake import PORT_FILE_NAME, FakeViewer  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

TIMEOUT = 30.0
EXTRAS = ("optiland_gui", "PySide6")
GUI_FIX = (
    'ask the person to install this server with its "gui" extra, or go on without '
    "the window"
)
START_FIX = "tell the person, and go on without the window"
CLOSED_FIX = (
    "another window may be open on this folder and serve another session, or "
    "this machine has no screen: ask the person, or go on without the window"
)

CHILD = textwrap.dedent(
    """
    import json
    import pathlib
    import sys
    import time

    mode, root, box, fakes = sys.argv[1:]
    root, box = pathlib.Path(root), pathlib.Path(box)
    print("SECRET-OUT", root, flush=True)
    print("SECRET-ERR", root, file=sys.stderr, flush=True)
    if mode == "exit":
        sys.exit(2)
    if mode == "window":
        sys.path.insert(0, fakes)
        from watchfake import FakeViewer

        def on_event(viewer, event):
            with open(box / "events", "a", encoding="utf-8") as handle:
                handle.write(json.dumps(event) + "\\n")
            if event["event"] == "request":
                reply = {"cmd": "reply", "id": event["id"], "ok": False}
                viewer.send({**reply, "why": "busy"})

        viewer = FakeViewer(root, on_event=on_event)
    end = time.monotonic() + 60
    while not (box / "quit").exists() and time.monotonic() < end:
        if (box / "ping").exists():
            (box / "ping").unlink()
            (box / "pong").write_text("")
        time.sleep(0.02)
    (box / "ended").write_text("")
    """
)


def _until(predicate, what: str) -> None:
    deadline = time.monotonic() + TIMEOUT
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.02)


class _Window:
    """A window that is there already and takes every dial.

    ``behave`` is "answer" (it replies), "mute" (it reads and says nothing),
    "drop" (a window of another session: the link ends at the request) or "shut"
    (the same, ending the link at its first line).
    """

    def __init__(self, root, behave="answer", on_request=None):
        self.behave = behave
        self.on_request = on_request
        self.viewer = FakeViewer(root, accept=False)
        self._conns: list[socket.socket] = []
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                conn, _ = self.viewer._server.accept()
            except OSError:
                return
            self._conns.append(conn)
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        with contextlib.suppress(OSError, ValueError):
            for line in conn.makefile("rb"):
                event = json.loads(line)
                if self.behave == "shut":
                    conn.shutdown(socket.SHUT_RDWR)
                    return
                if event["event"] != "request":
                    continue
                if self.on_request is not None:
                    self.on_request()
                if self.behave == "drop":
                    conn.shutdown(socket.SHUT_RDWR)
                    return
                if self.behave == "answer":
                    reply = {"cmd": "reply", "id": event["id"], "ok": False}
                    conn.sendall((json.dumps(reply) + "\n").encode())

    def close(self):
        for conn in self._conns:
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)
            conn.close()
        self.viewer.close()


class _Stand:
    """The session, its stand-in child and every process it started."""

    def __init__(self, tmp_path, monkeypatch):
        self.root = tmp_path / "root"
        self.box = tmp_path / "box"
        self.root.mkdir()
        self.box.mkdir()
        self.script = tmp_path / "child.py"
        self.script.write_text(CHILD, encoding="utf-8")
        self.procs: list[subprocess.Popen] = []
        self.windows: list[_Window] = []
        self.on_spawn = None
        self.session = DesignSession(self.root)
        real = subprocess.Popen

        def spy(*args, **kwargs):
            process = real(*args, **kwargs)
            self.procs.append(process)
            if self.on_spawn is not None:
                self.on_spawn()
            return process

        monkeypatch.setattr(session_module.subprocess, "Popen", spy)
        self.use("hang")

    def command(self, mode):
        fakes = str(Path(__file__).parent)
        return [
            sys.executable,
            str(self.script),
            mode,
            str(self.session.root),
            str(self.box),
            fakes,
        ]

    def use(self, mode):
        self.session._viewer_command = lambda: self.command(mode)

    def window(self, behave="answer", on_request=None):
        self.windows.append(_Window(self.root, behave, on_request))
        return self.windows[-1]

    def events(self, kind):
        path = self.box / "events"
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        events = [json.loads(line) for line in lines if line.endswith("\n")]
        return [event for event in events if event["event"] == kind]

    def open(self):
        """``open_viewer``, its result checked to be strict JSON."""
        result = self.session.open_viewer()
        json.dumps(result, allow_nan=False)
        return result

    def refused(self, code, fix=None) -> str:
        with pytest.raises(ValueError) as info:
            self.session.open_viewer()
        text = str(info.value)
        assert text.startswith(f"[{code}] "), text
        if fix is not None:
            assert text.endswith(f" Fix: {fix}"), text
        assert "SECRET" not in text
        assert str(self.session.root) not in text and str(self.root) not in text
        json.dumps(text, allow_nan=False)
        return text

    def end(self):
        (self.box / "quit").write_text("")
        for process in self.procs:
            try:
                process.wait(10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(10)
        for window in self.windows:
            window.close()
        self.session.close()


@pytest.fixture(autouse=True)
def extras_found(monkeypatch):
    """Both halves of the GUI extra are found, installed or not."""
    real = importlib.util.find_spec

    def find_spec(name, *args):
        return object() if name in EXTRAS else real(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    return real


@pytest.fixture
def stand(tmp_path, monkeypatch):
    made = _Stand(tmp_path, monkeypatch)
    try:
        yield made
    finally:
        made.end()


@pytest.fixture
def token():
    made = CancelToken()
    reset = CALL_TOKEN.set(made)
    yield made
    CALL_TOKEN.reset(reset)


def test_it_opens_a_window_that_greets_with_the_last_lens(stand):
    handle = stand.session.load_lens(sample="CookeTriplet")["handle"]
    stand.use("window")

    assert stand.open() == {"connected": True, "started": True}

    (lens,) = stand.events("lens")
    assert (lens["handle"], lens["tool"]) == (handle, "load_lens")
    assert stand.open() == {"connected": True, "started": False}
    assert len(stand.procs) == 1
    assert stand.events("taken") == []


def test_a_window_that_drops_is_not_taken_for_an_answer(stand):
    stand.window("drop")
    stand.use("exit")

    text = stand.refused("viewer_failed", CLOSED_FIX)

    assert "the window closed at once." in text
    assert len(stand.procs) == 1


def test_the_same_window_free_again_is_linked(stand):
    window = stand.window("drop")
    stand.use("exit")
    stand.refused("viewer_failed", CLOSED_FIX)
    window.behave = "answer"  # the port file is the same one

    assert stand.open() == {"connected": True, "started": False}
    assert len(stand.procs) == 1


def test_a_first_dial_that_fails_is_repeated(stand, monkeypatch):
    real = socket.create_connection
    dials = []

    def create_connection(*args, **kwargs):
        dials.append(args)
        if len(dials) == 1:
            raise OSError("not listening yet")
        return real(*args, **kwargs)

    monkeypatch.setattr(watch.socket, "create_connection", create_connection)
    monkeypatch.setattr(session_module, "VIEWER_START_TIMEOUT", 20.0)
    stand.use("window")

    assert stand.open() == {"connected": True, "started": True}
    assert len(dials) == 2


@pytest.mark.parametrize("missing", EXTRAS)
def test_without_the_gui_extra_nothing_starts(stand, monkeypatch, missing):
    found = importlib.util.find_spec

    def find_spec(name, *args):
        return None if name == missing else found(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)

    text = stand.refused("viewer_failed", GUI_FIX)

    assert "the window needs the GUI extra, which is not installed." in text
    assert stand.procs == []


def test_a_command_that_cannot_start_is_refused(stand, tmp_path):
    stand.session._viewer_command = lambda: [str(tmp_path / "no-such-program")]

    text = stand.refused("viewer_failed", START_FIX)

    assert "the window could not be started." in text
    assert str(tmp_path) not in text


def test_a_child_that_ends_at_once_is_refused(stand):
    stand.use("exit")

    stand.refused("viewer_failed", CLOSED_FIX)
    stand.refused("viewer_failed", CLOSED_FIX)  # the ended one is not waited for

    assert len(stand.procs) == 2


def test_a_second_call_while_the_child_starts_starts_none(stand, monkeypatch):
    monkeypatch.setattr(session_module, "VIEWER_START_TIMEOUT", 0.5)

    assert stand.open() == {"connected": False, "started": True}
    assert stand.open() == {"connected": False, "started": False}
    assert len(stand.procs) == 1


def test_a_child_linked_by_another_poll_is_not_waited_for(stand, monkeypatch):
    monkeypatch.setattr(session_module, "VIEWER_START_TIMEOUT", 0.5)
    stand.open()
    window = stand.window()
    assert stand.session.status()["gui_viewer"]["connected"]  # no lens loaded
    window.viewer.drop_port_file()  # the person switched Listen off
    assert not stand.session.status()["gui_viewer"]["connected"]

    assert stand.open() == {"connected": False, "started": True}
    assert len(stand.procs) == 2


def test_a_window_that_stops_listening_is_not_waited_for(stand, monkeypatch):
    stand.use("window")
    assert stand.open() == {"connected": True, "started": True}
    (stand.root / PORT_FILE_NAME).unlink()  # the person switched Listen off
    assert not stand.session.status()["gui_viewer"]["connected"]
    stand.use("hang")
    monkeypatch.setattr(session_module, "VIEWER_START_TIMEOUT", 0.5)

    assert stand.open() == {"connected": False, "started": True}

    first, second = stand.procs
    assert first.poll() is None and second.poll() is None


def test_cancel_while_asking_a_window_that_is_there(stand, token):
    stand.window("mute", on_request=token.cancel)

    stand.refused("cancelled")

    assert stand.procs == []


def test_cancel_before_the_start_starts_none(stand, monkeypatch, token):
    found = importlib.util.find_spec

    def find_spec(name, *args):
        token.cancel()
        return found(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)

    stand.refused("cancelled")

    assert stand.procs == []


def test_cancel_while_asking_the_new_window_leaves_it(stand, token):
    stand.on_spawn = lambda: stand.window("mute", on_request=token.cancel)

    stand.refused("cancelled")

    (process,) = stand.procs
    assert process.poll() is None


def test_cancel_between_two_polls(stand, monkeypatch, token):
    real = stand.session._watch.poll
    polls = []

    def poll():
        real()
        polls.append(None)
        if len(polls) == 4:  # step 1's, then three of step 4
            token.cancel()

    monkeypatch.setattr(stand.session._watch, "poll", poll)

    stand.refused("cancelled")

    assert len(polls) == 4
    (process,) = stand.procs
    assert process.poll() is None


@pytest.mark.parametrize("way_out", ["time over", "cancelled", "closed"])
def test_every_way_out_without_a_link_lets_the_next_call_dial(
    stand, monkeypatch, token, way_out
):
    real = socket.create_connection
    refusing = [True]
    dials = []

    def create_connection(*args, **kwargs):
        dials.append(args)
        if refusing[0]:
            if way_out == "cancelled":
                token.cancel()
            if way_out == "closed":
                (stand.box / "quit").write_text("")
                stand.procs[0].wait(TIMEOUT)
            raise OSError("not listening yet")
        return real(*args, **kwargs)

    monkeypatch.setattr(watch.socket, "create_connection", create_connection)
    limit = 0.5 if way_out == "time over" else 20.0
    monkeypatch.setattr(session_module, "VIEWER_START_TIMEOUT", limit)
    stand.on_spawn = stand.window

    if way_out == "time over":
        started = time.monotonic()
        assert stand.open() == {"connected": False, "started": True}
        assert time.monotonic() - started >= limit
    else:
        stand.refused("cancelled" if way_out == "cancelled" else "viewer_failed")

    refusing[0] = False
    fresh = CALL_TOKEN.set(CancelToken())
    try:
        assert stand.session.status()["gui_viewer"]["connected"]
    finally:
        CALL_TOKEN.reset(fresh)


def test_the_command_the_streams_and_the_flags(tmp_path, monkeypatch):
    calls = []

    def popen(*args, **kwargs):
        calls.append((args, kwargs))
        raise OSError("not in this test")

    monkeypatch.setattr(session_module.subprocess, "Popen", popen)
    session = DesignSession(tmp_path)
    try:
        with pytest.raises(ValueError, match=r"^\[viewer_failed\] "):
            session.open_viewer()
    finally:
        session.close()

    ((args, kwargs),) = calls
    root = str(session.root)
    module = "optivibe_optiland.viewer"
    command = [sys.executable, "-P", "-m", module, "--root", root]
    assert args == (command,)
    if sys.platform == "win32":
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        platform = {"creationflags": flags}
    else:
        platform = {"start_new_session": True}
    null = subprocess.DEVNULL
    assert kwargs == {"stdin": null, "stdout": null, "stderr": null, **platform}


@pytest.mark.parametrize("way", ["a window that drops", "mute", "between polls"])
def test_a_cancelled_wait_still_knows_its_child(stand, monkeypatch, token, way):
    if way == "between polls":
        real = stand.session._watch.poll
        polls = []

        def poll():
            real()
            polls.append(None)
            if len(polls) == 4:
                token.cancel()

        monkeypatch.setattr(stand.session._watch, "poll", poll)
        stand.on_spawn = lambda: stand.window("drop")
    else:
        behave = "mute" if way == "mute" else "drop"
        stand.on_spawn = lambda: stand.window(behave, on_request=token.cancel)
    stand.refused("cancelled")
    if way == "mute":  # that window goes, so the next call cannot be answered
        stand.windows[0].viewer.drop_port_file()

    monkeypatch.setattr(session_module, "VIEWER_START_TIMEOUT", 0.5)
    fresh = CALL_TOKEN.set(CancelToken())
    try:
        assert stand.open() == {"connected": False, "started": False}
    finally:
        CALL_TOKEN.reset(fresh)
    assert len(stand.procs) == 1


def test_a_window_too_busy_to_reply_counts_as_connected(stand, monkeypatch):
    monkeypatch.setattr(session_module, "VIEWER_REPLY_TIMEOUT", 0.2)
    monkeypatch.setattr(session_module, "VIEWER_START_TIMEOUT", 0.5)
    stand.window("mute")

    assert stand.open() == {"connected": True, "started": False}
    assert stand.procs == []


def test_a_window_an_earlier_call_gave_up_on_is_dialled_again(stand):
    window = stand.window("shut")
    stand.session.status()
    _until(lambda: not stand.session._watch.connected, "the dropped link")
    window.behave = "answer"  # the port file is the same one

    assert stand.open() == {"connected": True, "started": False}
    assert stand.procs == []


def test_the_exit_code_of_an_ended_child_is_collected(stand):
    stand.use("exit")

    process = stand.session._start_viewer()

    # returncode only reads: poll() or wait() here would collect it themselves
    _until(lambda: process.returncode is not None, "the exit code")
    assert process.returncode == 2


@pytest.mark.parametrize("own", [None, "mine"])
def test_the_window_keeps_the_current_folder_off_its_import_paths(
    monkeypatch, capsys, own
):
    monkeypatch.setenv("PYTHONSAFEPATH", "mine")  # so that it is restored
    if own is None:
        monkeypatch.delenv("PYTHONSAFEPATH")
    monkeypatch.setattr(sys, "argv", ["viewer"])

    with pytest.raises(SystemExit) as info:
        runpy.run_module("optivibe_optiland.viewer", run_name="__main__")

    assert info.value.code == 2
    assert os.environ["PYTHONSAFEPATH"] == (own or "1")


def test_the_child_outlives_the_session(stand, monkeypatch):
    monkeypatch.setattr(session_module, "VIEWER_START_TIMEOUT", 0.5)
    stand.open()

    stand.session.close()
    stand.session._shutdown_watch()

    (stand.box / "ping").write_text("")
    _until((stand.box / "pong").exists, "the child's answer")
    assert stand.procs[0].poll() is None


SERVER = textwrap.dedent(
    """
    import importlib.util
    import sys

    from optivibe_optiland.server import create_server
    from optivibe_optiland.session import DesignSession

    root, command = sys.argv[1], sys.argv[2:]
    real = importlib.util.find_spec
    importlib.util.find_spec = lambda name, *args: (
        object() if name in ("optiland_gui", "PySide6") else real(name, *args)
    )
    DesignSession._viewer_command = lambda self: command
    create_server(root).run()
    """
)


def test_over_stdio_it_is_listed_called_and_the_server_goes_on(stand, tmp_path):
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server = tmp_path / "server.py"
    server.write_text(SERVER, encoding="utf-8")
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(server), str(stand.root), *stand.command("window")],
    )

    async def run():
        with anyio.fail_after(60):
            async with (
                stdio_client(params) as (read, write),
                ClientSession(read, write) as client,
            ):
                await client.initialize()
                try:
                    names = [tool.name for tool in (await client.list_tools()).tools]
                    opened = await client.call_tool("open_viewer", {})
                    after = await client.call_tool("status", {})
                finally:
                    # end the child while the server still holds it
                    (stand.box / "quit").write_text("")
                    with anyio.fail_after(10):
                        while not (stand.box / "ended").exists():
                            await anyio.sleep(0.02)
        return names, opened, after

    names, opened, after = asyncio.run(run())
    assert "open_viewer" in names
    assert not opened.is_error, opened
    assert opened.structured_content == {"connected": True, "started": True}
    assert not after.is_error
    assert after.structured_content["gui_viewer"] == {"connected": True}
