"""Tests for the watch viewer: start-up gates, port file, link, dock, STOP and quit.

The agent half here is a plain socket client (``fakeagent.FakeAgent``), not
a session — the real halves meet in ``test_viewer_live.py``. One shared
``QApplication`` and one shared ``MainWindow`` drive a fresh ``WatchViewer``
per test. The gates pinned: missing extra and bad ``--root`` and a
port-file path that is a link or a directory and a live rival each exit 2
with nothing touched and without ever building the GUI; a rival that starts
inside the start-up gap gets the viewer's own refusal, message and exit 2,
and a half-built viewer leaves no listener and no dock; a stale file is
replaced; the file that appears carries a 32-hex token and the listening
port; hello, the two-second hello window, the wrong token, the wrong proto
(in any shape), the second client, the oversized line and the 4 KiB
pre-hello budget each behave; a lens with planar surfaces and
an infinite object shows its radii and leaves the document unmodified; a
step applies its lens and shows its merit; three lenses in one burst cost
exactly one apply, and a busy stream is never starved; a malformed optic
keeps the previous lens and says so; a modal-deferred apply lands after
the modal closes; dock fields are plain text, cut and type-checked; STOP
walks idle / running / stopping / idle on the dock button and sends
exactly one line; a normal disconnect
still lets an armed lens land; quit removes its own port file and keeps a
foreign one, a link (symlink, or a junction where the OS refuses symlinks)
and a directory at the path; and a GUI edit sends nothing to the agent.
"""

from __future__ import annotations

import builtins
import copy
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from optiland.optic import Optic  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402
from optiland_gui.services.file_service import json_inf_nan_hook  # noqa: E402
from optiland_gui.services.job_records import JobRequest, JobResult  # noqa: E402
from PySide6.QtCore import SIGNAL, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QGuiApplication  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QDialog,
    QDockWidget,
    QLabel,
    QLineEdit,
    QMenuBar,
)

from fakeagent import TOKEN, dead_port, write_json  # noqa: E402
from test_viewer_mcp import (  # noqa: E402
    _ROUND,
    _design_layouts,
    _front,
    _go,
    _mcp_menus,
    _save_layouts,
    shown_window,  # noqa: F401
)
from optivibe_optiland import viewer as viewer_module  # noqa: E402
from optivibe_optiland import viewer_dock  # noqa: E402
from optivibe_optiland import watch  # noqa: E402
from optivibe_optiland._compat import json_safe  # noqa: E402
from optivibe_optiland.multiconfig import (  # noqa: E402
    ConfigurationTable,
    configuration_state,
)
from optivibe_optiland.multiconfig_panel import (  # noqa: E402
    MultiConfigurationPanel,
)
from optivibe_optiland.session import DesignSession  # noqa: E402
from optivibe_optiland.watch import PORT_FILE_NAME, PROTOCOL  # noqa: E402
from optivibe_optiland.viewer import (  # noqa: E402
    BAD_LENS_NOTE,
    HELLO_TIMEOUT_MS,
    STOP_HINT,
    WATCH_ONLY_NOTE,
    WINDOW_TITLE,
    _NO_PENDING,
)

TIMEOUT = 20.0
SYSTEM = {
    "aperture_type": "EPD",
    "aperture_value": 5.0,
    "field_type": "angle",
    "fields": [0.0, 10.0],
    "wavelengths": [0.48, 0.55, 0.65],
    "primary_index": 1,
}


# --- helpers -------------------------------------------------------------------


def _read_port_file_text(root: Path) -> dict:
    """The port file of ``root`` as a parsed dict."""
    text = (root / PORT_FILE_NAME).read_text(encoding="utf-8")
    return json.loads(text)


def _decoded(optic: dict) -> dict:
    """The optic as it is after the viewer's hook turns the tokens to floats."""
    return json.loads(json.dumps(optic), object_hook=json_inf_nan_hook)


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


def _planar_infinite_optic(root: Path) -> dict:
    """A wire-shaped optic whose object sits at infinity and with a planar face.

    Built by a real ``DesignSession`` under its own root (no port file
    there, so this construction never dials the viewer under test) and
    encoded exactly as the link puts a lens on the wire. Surface 1 is the
    planar one (a ``Plane`` geometry, whose radius is infinite by definition
    and cannot be re-curved by editing the dict), surface 2 is a curved
    ``StandardGeometry`` surface tests override a radius on.
    """
    root.mkdir(parents=True, exist_ok=True)
    session = DesignSession(root)
    try:
        handle = session.new_lens()["handle"]  # its object sits at infinity
        session.set_system(handle, **SYSTEM)
        session.insert_surface(handle, 1, float("inf"), 2.0, "N-BK7", conic=0.0)
        session.insert_surface(handle, 2, 55.0, 3.0, "air", conic=0.0)
        return json.loads(json.dumps(json_safe(session._get(handle).to_dict())))
    finally:
        session.close()


def _wide_optic(root: Path, surfaces: int) -> dict:
    """The planar-infinite optic with ``surfaces`` extra curved surfaces.

    A wire-fat lens: one line of it passes the 4 KiB a pending connection
    may spend before its hello, so the hello budget is proved to end at
    the hello and not to strangle the link that greets and then sends
    the window its current lens.
    """
    root.mkdir(parents=True, exist_ok=True)
    session = DesignSession(root)
    try:
        handle = session.new_lens()["handle"]  # its object sits at infinity
        session.set_system(handle, **SYSTEM)
        session.insert_surface(handle, 1, float("inf"), 2.0, "N-BK7", conic=0.0)
        for i in range(surfaces):
            session.insert_surface(handle, 2, 90.0 + i * 0.1, 1.5, "N-BK7", conic=0.0)
        session.insert_surface(handle, 2 + surfaces, 55.0, 3.0, "air", conic=0.0)
        return json.loads(json.dumps(json_safe(session._get(handle).to_dict())))
    finally:
        session.close()


def _lens_event(optic: dict, seq: int = 1) -> dict:
    """A ``lens`` event line the agent would send for ``optic``."""
    return {
        "event": "lens",
        "seq": seq,
        "handle": "lens-1",
        "tool": "build_lens",
        "optic": optic,
    }


def _link(tmp_path: Path, make_viewer, make_agent):
    """A viewer with one authenticated fake agent on ``tmp_path``."""
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    agent.hello()
    return viewer, agent


def _make_link(path: Path, target: Path) -> None:
    """Put a symbolic link, or on Windows a junction, at ``path``.

    Symlinks to a directory need a privilege Windows does not grant every
    test run; a junction needs none, and both are non-regular files to
    ``os.lstat``, which the viewer's check of the port file refuses.
    """
    try:
        os.symlink(str(target), str(path), target_is_directory=True)
    except (OSError, NotImplementedError):
        assert os.name == "nt", "POSIX always makes symlinks"
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(path), str(target)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr


# --- the start-up gates ----------------------------------------------------------


def test_a_missing_extra_names_the_gui_install(monkeypatch, capsys, tmp_path):
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name.split(".")[0] in ("PySide6", "optiland_gui"):
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    # even the missing-extra gate must never reach the GUI stack — the real
    # modules' entry points are rigged to raise, so a start-up that asked for
    # them fails here
    import optiland_gui.main_window
    import optiland_gui.run_gui

    calls: list = []

    def boom(name):
        calls.append(name)
        msg = f"{name} was reached by the missing-extra gate"
        raise AssertionError(msg)

    monkeypatch.setattr(
        optiland_gui.run_gui,
        "create_application",
        lambda argv: boom("create_application"),
    )
    monkeypatch.setattr(
        optiland_gui.main_window,
        "MainWindow",
        lambda: boom("MainWindow"),
    )
    monkeypatch.setattr(builtins, "__import__", blocked)
    assert viewer_module.main(["--root", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert 'pip install "optiland[gui]"' in err
    assert err.count("\n") == 1  # one line
    assert calls == []


def test_a_bad_root_exits_2(tmp_path, capsys):
    assert viewer_module.main([]) == 2  # no --root at all
    assert viewer_module.main(["--root", str(tmp_path / "nowhere")]) == 2
    a_file = tmp_path / "a-file"
    a_file.write_text("not a directory", encoding="utf-8")
    assert viewer_module.main(["--root", str(a_file)]) == 2
    err = capsys.readouterr().err
    assert "--root" in err


def test_a_link_at_the_port_file_path_exits_2_untouched(tmp_path, capsys):
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "keep.txt").write_text("keep", encoding="utf-8")
    path = tmp_path / PORT_FILE_NAME
    _make_link(path, target)
    assert viewer_module.main(["--root", str(tmp_path)]) == 2
    assert "not a regular file" in capsys.readouterr().err
    assert os.path.lexists(path)  # the viewer refused to touch the path
    assert (target / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert not [p for p in tmp_path.iterdir() if p.suffix == ".tmp"]


def test_a_directory_at_the_port_file_path_exits_2_untouched(tmp_path, capsys):
    path = tmp_path / PORT_FILE_NAME
    path.mkdir()
    inner = path / "keep.txt"
    inner.write_text("keep", encoding="utf-8")
    assert viewer_module.main(["--root", str(tmp_path)]) == 2
    assert "not a regular file" in capsys.readouterr().err
    assert inner.read_text(encoding="utf-8") == "keep"


def test_a_live_port_file_means_exit_2(tmp_path, capsys):
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    path = tmp_path / PORT_FILE_NAME
    try:
        write_json(path, {"port": port, "token": TOKEN, "proto": PROTOCOL})
        assert viewer_module.main(["--root", str(tmp_path)]) == 2
        assert "another viewer is watching this root" in capsys.readouterr().err
        assert _read_port_file_text(tmp_path)["token"] == TOKEN  # untouched
    finally:
        listener.close()


@pytest.mark.parametrize(
    "gate", ["no-root", "file-root", "link", "directory", "live-rival"]
)
def test_no_start_up_gate_touches_the_gui(tmp_path, gate, monkeypatch):
    # every gate decides before a QApplication or a MainWindow
    # exists — if one of them ever reached the GUI stack, the patched
    # constructors below raise and the test goes red
    if gate == "file-root":
        (tmp_path / "not-a-dir").write_text("x", encoding="utf-8")
    elif gate == "link":
        target = tmp_path / "elsewhere"
        target.mkdir()
        _make_link(tmp_path / PORT_FILE_NAME, target)
    elif gate == "directory":
        (tmp_path / PORT_FILE_NAME).mkdir()
    listener = None
    if gate == "live-rival":
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        write_json(
            tmp_path / PORT_FILE_NAME,
            {"port": listener.getsockname()[1], "token": TOKEN, "proto": PROTOCOL},
        )
    calls: list = []

    def boom(name):
        calls.append(name)
        msg = f"{name} was reached by a start-up gate"
        raise AssertionError(msg)

    monkeypatch.setattr(
        viewer_module,
        "_load_gui",
        lambda: SimpleNamespace(
            create_application=lambda argv: boom("create_application"),
            MainWindow=lambda: boom("MainWindow"),
        ),
    )
    try:
        if gate == "no-root":
            argv: list = []
        elif gate == "file-root":
            argv = ["--root", str(tmp_path / "not-a-dir")]
        else:
            argv = ["--root", str(tmp_path)]
        assert viewer_module.main(argv) == 2
    finally:
        if listener is not None:
            listener.close()
    assert calls == []


def test_a_refused_start_up_leaves_no_listener_and_no_dock(
    tmp_path, watch_window, pump, monkeypatch
):
    # the gate ran before the window existed; a rival that
    # appeared in the gap gets a ViewerRefused, and the half-built viewer
    # closes its server and removes its dock again
    message = "another viewer is watching this root: arrived"
    monkeypatch.setattr(viewer_module, "_startup_blocker", lambda root: message)
    half_built: list = []
    real_init = viewer_module.WatchViewer.__init__

    def spy_init(self, *args, **kwargs):
        half_built.append(self)
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(viewer_module.WatchViewer, "__init__", spy_init)
    with pytest.raises(viewer_module.ViewerRefused, match="arrived"):
        viewer_module.WatchViewer(tmp_path, watch_window.connector, watch_window)
    refused = half_built[0]
    assert refused._server is None
    assert refused._shutdown_done is True
    assert not (tmp_path / PORT_FILE_NAME).exists()  # never published
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.settimeout(2.0)
    try:
        with pytest.raises(OSError):
            probe.connect(("127.0.0.1", refused.port))  # the port is given up
    finally:
        probe.close()
    pump(0.2)
    # the asserts below do not lean on that pump: deleteLater only destroys
    # when the app truly returns to exec() (processEvents never processes
    # DeferredDelete), while removeDockWidget and hide take effect right
    # away — so the dock must be gone from the window here and now, and be
    # explicitly hidden
    assert (
        watch_window.dockWidgetArea(refused.dock) == Qt.DockWidgetArea.NoDockWidgetArea
    ), "_abort_start_up must removeDockWidget the half-built dock"
    assert refused.dock.isHidden()


def test_a_failure_right_after_the_listen_still_gives_the_port_up(
    tmp_path, watch_window, monkeypatch
):
    # the cleanup must cover every raise after
    # the listen succeeded — not only the ones after the dock was built;
    # here the very next object the start-up creates (the apply timer) dies
    real_load_gui = viewer_module._load_gui

    def patched_load_gui():
        gui = real_load_gui()
        assert gui is not None

        class _BoomTimer:
            def __init__(self, *args, **kwargs):
                msg = "QTimer refused to exist"
                raise RuntimeError(msg)

        gui.QTimer = _BoomTimer
        return gui

    monkeypatch.setattr(viewer_module, "_load_gui", patched_load_gui)
    half_built: list = []
    real_init = viewer_module.WatchViewer.__init__

    def spy_init(self, *args, **kwargs):
        half_built.append(self)
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(viewer_module.WatchViewer, "__init__", spy_init)
    with pytest.raises(RuntimeError, match="QTimer refused to exist"):
        viewer_module.WatchViewer(tmp_path, watch_window.connector, watch_window)
    broken = half_built[0]
    assert broken._server is None  # the listener is gone, not abandoned
    assert broken._shutdown_done is True
    assert broken._apply_timer is None  # died before it existed; abort coped
    assert not (tmp_path / PORT_FILE_NAME).exists()  # never published
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.settimeout(2.0)
    try:
        with pytest.raises(OSError):
            probe.connect(("127.0.0.1", broken.port))  # the port is given up
    finally:
        probe.close()


def test_main_exits_2_when_a_rival_appears_after_the_gate(
    tmp_path, capsys, monkeypatch, qapp, watch_window
):
    # the first _startup_blocker call (the gate) passes; the second (the
    # viewer's own re-check) finds a rival that started in the
    # gap — main must still exit 2 with that message. The GUI stack is
    # routed to this module's shared QApplication and MainWindow: a process
    # may hold only one QApplication, and a window takes seconds to build, so
    # this module shares one, but every line of main's own path still runs
    gate_runs = {"n": 0}
    message = "another viewer is watching this root: meanwhile"

    def flaky_blocker(root):
        gate_runs["n"] += 1
        return None if gate_runs["n"] == 1 else message

    monkeypatch.setattr(viewer_module, "_startup_blocker", flaky_blocker)
    real_load_gui = viewer_module._load_gui

    def patched_load_gui():
        gui = real_load_gui()
        gui.create_application = lambda argv: qapp
        gui.MainWindow = lambda: watch_window
        return gui

    monkeypatch.setattr(viewer_module, "_load_gui", patched_load_gui)
    assert viewer_module.main(["--root", str(tmp_path)]) == 2
    assert gate_runs["n"] == 2  # the gate ran, then the re-check refused
    assert "another viewer is watching this root: meanwhile" in capsys.readouterr().err
    assert not (tmp_path / PORT_FILE_NAME).exists()


def test_main_gives_create_application_the_program_name(tmp_path, monkeypatch):
    # argv is the argument list without the program name, but
    # QApplication wants one with it
    seen: dict = {}

    class _App:
        def exec(self) -> int:
            return 0

    def create_application(argv):
        seen["argv"] = list(argv)
        return _App()

    window = SimpleNamespace(connector=object(), show=lambda: None)
    monkeypatch.setattr(
        viewer_module,
        "_load_gui",
        lambda: SimpleNamespace(
            create_application=create_application,
            MainWindow=lambda: window,
            QTimer=lambda: SimpleNamespace(
                timeout=SimpleNamespace(connect=lambda slot: None),
                start=lambda milliseconds: None,
                stop=lambda: None,
            ),
        ),
    )
    monkeypatch.setattr(
        viewer_module,
        "WatchViewer",
        lambda *args: seen.setdefault("viewer", args),
    )
    argv = ["--root", str(tmp_path)]
    assert viewer_module.main(argv) == 0
    assert seen["argv"][0] == sys.argv[0]
    assert seen["argv"][1:] == argv


# --- the port file ----------------------------------------------------------------


def test_an_unusable_port_file_is_no_blocker(tmp_path):
    # None of these files may stop the start-up — the viewer
    # walks on and replaces the file. (The gates themselves, including the
    # live listener, are pinned by the tests above.)
    path = tmp_path / PORT_FILE_NAME
    quiet = dead_port()  # a port this machine has just refused to hand out
    for payload in (
        "",  # empty file
        "{not json",  # garbage
        json.dumps({"port": "8080", "token": TOKEN, "proto": PROTOCOL}),  # str port
        json.dumps({"port": True, "token": TOKEN, "proto": PROTOCOL}),  # bool is no int
        json.dumps(
            {"port": 99999999, "token": TOKEN, "proto": PROTOCOL}
        ),  # out of range
        json.dumps(
            {"port": quiet, "token": TOKEN, "proto": PROTOCOL}
        ),  # nobody listens
        json.dumps({"port": quiet, "token": "xyz", "proto": PROTOCOL}),  # bad token
        json.dumps({"port": quiet, "token": TOKEN, "proto": 2}),  # wrong proto
        json.dumps({"port": quiet, "token": TOKEN}),  # no proto at all
    ):
        path.write_text(payload, encoding="utf-8")
        assert viewer_module._startup_blocker(tmp_path) is None
    path.write_bytes(b"\xff\xfe")  # not even UTF-8
    assert viewer_module._startup_blocker(tmp_path) is None
    path.write_text("x" * 5000, encoding="utf-8")  # over the 4 KiB cap
    assert viewer_module._startup_blocker(tmp_path) is None


def test_a_stale_port_file_is_replaced(tmp_path, make_viewer):
    write_json(
        tmp_path / PORT_FILE_NAME,
        {"port": dead_port(), "token": TOKEN, "proto": PROTOCOL},
    )
    viewer = make_viewer(tmp_path)
    assert _read_port_file_text(tmp_path) == {
        "port": viewer.port,
        "token": viewer.token,
        "proto": PROTOCOL,
    }


def test_the_port_file_names_the_port_and_a_32_hex_token(tmp_path, make_viewer):
    viewer = make_viewer(tmp_path)
    saved = _read_port_file_text(tmp_path)
    assert re.fullmatch(r"[0-9a-f]{32}", saved["token"])
    assert saved == {"port": viewer.port, "token": viewer.token, "proto": PROTOCOL}
    probe = socket.create_connection(("127.0.0.1", viewer.port), timeout=5.0)
    probe.close()  # the port it names really answers


# --- the link's manners -------------------------------------------------------------


def test_a_wrong_token_is_closed(tmp_path, make_viewer, make_agent, pump, pump_until):
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    agent.hello(token="f" * 32)
    assert pump_until(lambda: agent.is_closed, TIMEOUT)
    pump(0.1)  # the close is processed, not merely queued
    assert not viewer.connected
    weird = make_agent(viewer)  # a token outside ASCII is wrong, not fatal
    weird.hello(token="é" * 32)
    assert pump_until(lambda: weird.is_closed, TIMEOUT)
    pump(0.1)
    assert not viewer.connected


@pytest.mark.parametrize("proto", [2, True, "1"])
def test_a_hello_with_a_wrong_proto_is_closed(
    tmp_path, make_viewer, make_agent, pump, pump_until, proto
):
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    # proto must be the one int this protocol speaks: 2, True and "1"
    # each say "not a version 1 peer" and cost the connection
    agent.send({"event": "hello", "token": viewer.token, "proto": proto})
    assert pump_until(lambda: agent.is_closed, TIMEOUT)
    pump(0.1)
    assert not viewer.connected


def test_a_non_hello_line_still_leaves_the_hello_window_open(
    tmp_path, make_viewer, make_agent, pump, pump_until
):
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    assert pump_until(lambda: viewer._pending is not None, TIMEOUT)
    # lines that are not a hello say nothing about who is dialling: they
    # are ignored and the 2 s hello window keeps running, so
    # the greeting that follows within it must still authenticate
    event = {"event": "lens", "seq": 1, "handle": "lens-1", "tool": "x", "optic": {}}
    lines = json.dumps(event).encode() + b"\n42\n"  # 42: not even an event object
    agent.send_raw(lines)
    assert pump_until(
        lambda: (
            viewer._pending is None
            or viewer._consumed.get(viewer._pending, 0) >= len(lines)
        ),
        TIMEOUT,
    )
    pump(0.3)  # both lines are in the viewer's hands before we ask
    assert not viewer.connected  # still pending, and still alive
    assert viewer._pending is not None  # pending on purpose, not unheard-of
    agent.hello()
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    assert not agent.is_closed


def test_no_hello_within_two_seconds_is_closed(
    tmp_path, make_viewer, make_agent, pump, pump_until
):
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)  # connected, never greets
    began = time.monotonic()
    assert pump_until(lambda: agent.is_closed, TIMEOUT)
    assert time.monotonic() - began >= HELLO_TIMEOUT_MS / 1000 - 0.5
    pump(0.1)
    assert not viewer.connected


def test_a_second_pending_connection_is_rejected(
    tmp_path, make_viewer, make_agent, pump_until
):
    viewer = make_viewer(tmp_path)
    first = make_agent(viewer)
    second = make_agent(viewer)  # a second un-greeted connection is one too many
    assert pump_until(lambda: second.is_closed, TIMEOUT)
    assert not first.is_closed  # the one pending connection stands
    first.hello()
    assert pump_until(lambda: viewer.connected, TIMEOUT)


def test_a_second_client_is_rejected_while_linked(
    tmp_path, make_viewer, make_agent, pump_until
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    rival = make_agent(viewer)
    rival.hello()
    assert pump_until(lambda: rival.is_closed, TIMEOUT)
    assert viewer.connected  # the linked agent is undisturbed
    agent.close()
    assert pump_until(lambda: not viewer.connected, TIMEOUT)
    successor = make_agent(viewer)  # the slot freed by the loss is usable
    successor.hello()
    assert pump_until(lambda: viewer.connected, TIMEOUT)


def test_an_oversized_line_drops_the_client(
    tmp_path, make_viewer, make_agent, pump, pump_until
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    giant = {"event": "lens", "optic": {"pad": "x" * (17 * 1024 * 1024)}}
    sender = threading.Thread(target=lambda: agent.send(giant), daemon=True)
    sender.start()
    assert pump_until(lambda: agent.is_closed, TIMEOUT)
    sender.join(TIMEOUT)
    pump(0.1)
    assert not viewer.connected


def test_a_pending_flood_beyond_the_hello_budget_is_closed(
    tmp_path, make_viewer, make_agent, pump, pump_until
):
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    # no newline in sight and more than 4 KiB undispatched: no hello can
    # start in time any more, so the connection is not this protocol
    agent.send_raw(b"x" * (viewer_module.HELLO_MAX_BYTES + 2048))
    assert pump_until(lambda: agent.is_closed, TIMEOUT)
    pump(0.1)
    assert not viewer.connected


def test_a_pending_hello_line_longer_than_the_budget_is_closed(
    tmp_path, make_viewer, make_agent, pump, pump_until
):
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    hello = json.dumps({"event": "hello", "token": viewer.token, "proto": PROTOCOL})
    # a valid hello, padded with JSON whitespace so it still parses, whose
    # one terminated line is longer than the 4 KiB hello budget
    padded = hello + " " * (viewer_module.HELLO_MAX_BYTES + 16) + "\n"
    agent.send_raw(padded.encode("utf-8"))
    assert pump_until(lambda: agent.is_closed, TIMEOUT)
    pump(0.1)
    assert not viewer.connected


def test_a_hello_starting_beyond_the_hello_budget_is_closed(
    tmp_path, make_viewer, make_agent, pump, pump_until
):
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    # One junk line that fills the budget exactly and ends in a newline
    # inside it (so the flood check lets it be), then a perfectly valid
    # hello that starts at byte 4097: too late. Only the cursor check in
    # _dispatch_lines can refuse this one.
    junk = b"x" * (viewer_module.HELLO_MAX_BYTES) + b"\n"
    hello = (
        json.dumps({"event": "hello", "token": viewer.token, "proto": PROTOCOL}).encode(
            "utf-8"
        )
        + b"\n"
    )
    agent.send_raw(junk + hello)
    assert pump_until(lambda: agent.is_closed, TIMEOUT)
    pump(0.1)
    assert not viewer.connected


def test_one_ready_read_turn_dispatches_at_most_one_line_batch(
    tmp_path, make_viewer, make_agent, pump_until, monkeypatch
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    sock = viewer._link
    shown: list[object] = []
    original_show = viewer._show_step
    monkeypatch.setattr(
        viewer, "_show_step", lambda event: (shown.append(event), original_show(event))
    )
    # hold back the self-scheduled continuations so that exactly the one
    # turn this test calls is the one that dispatches
    hold = [True]
    original_continue = viewer._continue_later
    monkeypatch.setattr(
        viewer,
        "_continue_later",
        lambda s: None if hold[0] else original_continue(s),
    )
    total = 3 * viewer_module._LINE_BATCH
    burst = b"".join(
        json.dumps({"event": "step", "iter": n, "merit": 1.0}).encode("utf-8") + b"\n"
        for n in range(total)
    )
    # Preload the line buffer directly: waiting for a socket to
    # deliver a whole burst depends on TCP segmentation, and a second
    # readyRead would dispatch lines mid-wait.
    viewer._buffers[sock] += burst
    before = len(shown)
    viewer._on_ready_read(sock)  # exactly one turn
    assert len(shown) - before == viewer_module._LINE_BATCH
    hold[0] = False
    viewer._on_ready_read(sock)  # now let the continuations run
    assert pump_until(lambda: len(shown) >= total, TIMEOUT), "lines were lost"
    assert len(shown) == total


def test_hello_and_a_large_lens_in_one_burst_are_both_taken(
    tmp_path, make_viewer, make_agent, pump_until, watch_window
):
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    optic = _wide_optic(tmp_path / "agent-oneburst", 60)
    optic["surface_group"]["surfaces"][-2]["geometry"]["radius"] = 77.25
    payload = (
        json.dumps({"event": "hello", "token": viewer.token, "proto": PROTOCOL}).encode(
            "utf-8"
        )
        + b"\n"
        + json.dumps(_lens_event(optic)).encode("utf-8")
        + b"\n"
    )
    # far past the 4 KiB the pending half may spend: a budget that counted
    # bytes received rather than bytes before the hello would drop the
    # real agent here, because our own link queues a late viewer's lens
    # immediately behind the hello
    assert len(payload) > viewer_module.HELLO_MAX_BYTES
    # from a thread so this test never sits in a blocking sendall (the
    # megabyte-line lesson of test_dock_fields_are_plain_text...)
    sender = threading.Thread(target=lambda: agent.send_raw(payload), daemon=True)
    sender.start()
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    sender.join(TIMEOUT)
    assert not sender.is_alive()
    wanted = _shape(_decoded(optic))
    assert pump_until(
        lambda: _shape(watch_window.connector.get_optic().to_dict()) == wanted,
        TIMEOUT,
    ), "the lens behind the hello never landed"


def test_a_burst_beyond_the_line_batch_still_drains(
    tmp_path, make_viewer, make_agent, pump_until, watch_window
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    burst = b"".join(
        json.dumps({"event": "no-such-event", "seq": n}).encode("utf-8") + b"\n"
        for n in range(100)
    )
    optic = _planar_infinite_optic(tmp_path / "agent-batch")
    optic["surface_group"]["surfaces"][2]["geometry"]["radius"] = 88.5
    burst += json.dumps(_lens_event(optic, seq=101)).encode("utf-8") + b"\n"
    agent.send_raw(burst)  # far more whole lines than one turn dispatches
    wanted = _shape(_decoded(optic))
    assert pump_until(
        lambda: _shape(watch_window.connector.get_optic().to_dict()) == wanted,
        TIMEOUT,
    ), "the tail of a bounded batch must continue via QTimer.singleShot"


def test_a_malformed_line_and_an_unknown_event_are_ignored(
    tmp_path, make_viewer, make_agent, pump_until, watch_window
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    agent.send_raw(b"{not json\n")
    agent.send_raw(b'"just a string"\n')
    agent.send_raw(b"[" * 2000 + b"]" * 2000 + b"\n")  # too deep to parse
    agent.send_raw(b"\xff\xfe\n")  # not UTF-8 at all
    agent.send({"event": "no-such-event", "seq": 3})
    optic = _planar_infinite_optic(tmp_path / "agent-ignored")
    optic["surface_group"]["surfaces"][2]["geometry"]["radius"] = 71.5
    agent.send(_lens_event(optic))
    wanted = _shape(_decoded(optic))
    assert pump_until(
        lambda: _shape(watch_window.connector.get_optic().to_dict()) == wanted,
        TIMEOUT,
    )
    assert viewer.status_label.text() == ""
    assert viewer.connected


# --- applying lenses ------------------------------------------------------------------


def test_a_sent_lens_shows_its_radii_and_is_not_modified(
    tmp_path, make_viewer, make_agent, pump_until, watch_window
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    watch_window.connector.set_modified(True)  # the apply must clear this
    optic = _planar_infinite_optic(tmp_path / "agent-sent")
    # a radius no other test of this module shows, on the curved surface
    # (a Plane geometry's radius is infinite by definition), so the wait
    # below cannot be satisfied by a lens an earlier test left in the window
    optic["surface_group"]["surfaces"][2]["geometry"]["radius"] = 31.5
    agent.send(_lens_event(optic))
    wanted = _shape(_decoded(optic))
    assert pump_until(
        lambda: _shape(watch_window.connector.get_optic().to_dict()) == wanted,
        TIMEOUT,
    )
    assert "Infinity" in json.dumps(optic)  # the tokens really were sent
    assert watch_window.connector.is_modified() is False
    assert watch_window.windowTitle() == WINDOW_TITLE
    assert viewer.status_label.text() == ""


def test_three_lenses_in_quick_succession_show_the_last(
    tmp_path, make_viewer, make_agent, pump_until, watch_window
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    base = _planar_infinite_optic(tmp_path / "agent-trailing")
    for radius in (21.0, 22.0, 23.0):
        optic = copy.deepcopy(base)
        optic["surface_group"]["surfaces"][2]["geometry"]["radius"] = radius
        agent.send(_lens_event(optic, seq=int(radius)))
    assert pump_until(
        lambda: (
            json.dumps(
                watch_window.connector.get_optic().to_dict()["surface_group"][
                    "surfaces"
                ][2]["geometry"]["radius"]
            )
            == json.dumps(23.0)
        ),
        TIMEOUT,
    )
    assert viewer.status_label.text() == ""  # the last of the three was shown


def test_a_malformed_optic_keeps_the_previous_lens(
    tmp_path, make_viewer, make_agent, pump_until, watch_window
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    good = _planar_infinite_optic(tmp_path / "agent-malformed")
    good["surface_group"]["surfaces"][2]["geometry"]["radius"] = 33.0
    agent.send(_lens_event(good))
    wanted = _shape(_decoded(good))
    assert pump_until(
        lambda: _shape(watch_window.connector.get_optic().to_dict()) == wanted,
        TIMEOUT,
    )
    assert viewer.status_label.text() == ""  # the good one really landed
    agent.send(_lens_event({"nope": True}, seq=2))  # not a lens at all
    assert pump_until(lambda: viewer.status_label.text() == BAD_LENS_NOTE, TIMEOUT)
    assert _shape(watch_window.connector.get_optic().to_dict()) == wanted
    assert watch_window.windowTitle() == WINDOW_TITLE  # the good one still stands


def test_a_lens_event_without_an_optic_says_bad_lens(
    tmp_path, make_viewer, make_agent, pump_until, watch_window
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    good = _planar_infinite_optic(tmp_path / "agent-nooptic")
    good["surface_group"]["surfaces"][2]["geometry"]["radius"] = 61.5
    agent.send(_lens_event(good))
    wanted = _shape(_decoded(good))
    assert pump_until(
        lambda: _shape(watch_window.connector.get_optic().to_dict()) == wanted,
        TIMEOUT,
    )
    assert viewer.status_label.text() == ""  # the good one really landed
    agent.send({"event": "lens", "seq": 2, "handle": "lens-1", "tool": "x"})
    assert pump_until(lambda: viewer.status_label.text() == BAD_LENS_NOTE, TIMEOUT)
    assert _shape(watch_window.connector.get_optic().to_dict()) == wanted


@pytest.mark.focus
def test_a_modal_deferred_apply_lands_after_the_modal_closes(
    tmp_path,
    make_viewer,
    make_agent,
    pump,
    pump_until,
    qapp,
    watch_window,
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    optic = _planar_infinite_optic(tmp_path / "agent-modal")
    optic["surface_group"]["surfaces"][2]["geometry"]["radius"] = 41.5
    wanted = _shape(_decoded(optic))
    dialog = QDialog(watch_window)
    dialog.setModal(True)
    dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
    line_edit = QLineEdit(dialog)
    try:
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        qapp.setActiveWindow(dialog)
        line_edit.setFocus(Qt.FocusReason.OtherFocusReason)
        # not a blind sleep: the deferral is only real once the modal is
        # genuinely the active modal widget
        assert pump_until(lambda: qapp.activeModalWidget() is not None, TIMEOUT)
        before = _shape(watch_window.connector.get_optic().to_dict())
        assert before != wanted
        agent.send(_lens_event(optic))
        # the negative below proves nothing unless the viewer demonstrably
        # holds the optic it refuses to apply while the modal is up
        assert pump_until(lambda: viewer._pending_optic is not _NO_PENDING, TIMEOUT)
        pump(0.6)  # past the trailing-edge interval: nothing may have landed
        assert _shape(watch_window.connector.get_optic().to_dict()) == before
    finally:
        dialog.close()
        dialog.deleteLater()
    # the modal must really have left the modal list, or the apply timer
    # would keep deferring and this test would time out for the wrong reason
    assert pump_until(lambda: qapp.activeModalWidget() is None, TIMEOUT)
    assert pump_until(
        lambda: _shape(watch_window.connector.get_optic().to_dict()) == wanted,
        TIMEOUT,
    )
    assert viewer.status_label.text() == ""  # the deferred apply landed cleanly
    assert viewer.run_state == "idle"


def test_a_gui_edit_on_the_connector_sends_nothing(
    tmp_path, make_viewer, make_agent, pump, pump_until, watch_window
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    before = watch_window.connector.get_optic()
    person = _planar_infinite_optic(tmp_path / "agent-edit")
    person["surface_group"]["surfaces"][2]["geometry"]["radius"] = 51.5
    watch_window.connector.set_modified(True)
    watch_window.connector.load_optic_from_object(Optic.from_dict(_decoded(person)))
    assert watch_window.connector.get_optic() is not before  # the edit landed
    assert watch_window.connector.is_modified() is True  # unsaved work shows
    pump(0.5)  # no apply is pending; no STOP was pressed; nothing goes out
    assert agent.received_lines() == []
    assert viewer.run_state == "idle"


def test_a_step_event_applies_its_lens_and_shows_its_merit(
    tmp_path, make_viewer, make_agent, pump_until, watch_window
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    before = watch_window.connector.get_optic()
    optic = _planar_infinite_optic(tmp_path / "agent-step-apply")
    optic["surface_group"]["surfaces"][2]["geometry"]["radius"] = 91.5
    agent.send(
        {
            "event": "step",
            "seq": 1,
            "handle": "lens-1",
            "iter": 4,
            "merit": 0.125,
            "optic": optic,
        }
    )
    wanted = _shape(_decoded(optic))
    assert pump_until(
        lambda: _shape(watch_window.connector.get_optic().to_dict()) == wanted,
        TIMEOUT,
    ), "a step event never applied its lens"
    assert watch_window.connector.get_optic() is not before  # a new object
    assert viewer.iteration_label.text() == "iteration: 4"
    assert viewer.merit_label.text() == "merit: 0.125"  # the number, shown
    assert viewer.status_label.text() == ""


def test_three_rapid_lenses_cost_exactly_one_apply(
    tmp_path, make_viewer, make_agent, pump, pump_until, watch_window, monkeypatch
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    applies: list = []
    connector = watch_window.connector
    real_load = connector.load_optic_from_object

    def spy(optic):
        applies.append(optic)
        return real_load(optic)

    monkeypatch.setattr(connector, "load_optic_from_object", spy)
    base = _planar_infinite_optic(tmp_path / "agent-coalesce")
    burst = b""
    # radii no other test of this module shows, so the wait below cannot be
    # satisfied by a lens an earlier test left in the window
    for radius in (131.0, 132.0, 133.0):
        optic = copy.deepcopy(base)
        optic["surface_group"]["surfaces"][2]["geometry"]["radius"] = radius
        burst += json.dumps(_lens_event(optic, seq=int(radius))).encode("utf-8") + b"\n"
    agent.send_raw(burst)  # one segment: all three land before any apply fires
    assert pump_until(
        lambda: (
            json.dumps(
                connector.get_optic().to_dict()["surface_group"]["surfaces"][2][
                    "geometry"
                ]["radius"]
            )
            == json.dumps(133.0)
        ),
        TIMEOUT,
    )
    pump(0.6)  # a second trailing-edge interval: the burst costs one apply
    assert len(applies) == 1, "three rapid lenses must coalesce into one apply"


def test_a_fast_lens_stream_still_applies_repeatedly(
    tmp_path, make_viewer, make_agent, pump, pump_until, watch_window, monkeypatch
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    applies: list = []
    connector = watch_window.connector
    real_load = connector.load_optic_from_object

    def spy(optic):
        applies.append(optic)
        return real_load(optic)

    monkeypatch.setattr(connector, "load_optic_from_object", spy)
    base = _planar_infinite_optic(tmp_path / "agent-starve")
    # a bounded wait, not a fixed span: two applies, or 5 s
    stop_at = time.monotonic() + 5.0
    radius = 40.0
    while len(applies) < 2 and time.monotonic() < stop_at:
        optic = copy.deepcopy(base)
        radius += 1.0
        optic["surface_group"]["surfaces"][2]["geometry"]["radius"] = radius
        agent.send(_lens_event(optic))
        pump(0.05)  # a lens every 50 ms for a second, the loop always awake
    assert len(applies) >= 2, "a trailing-edge apply must never starve a busy stream"


def test_dock_fields_are_plain_text_cut_and_type_checked(
    tmp_path, make_viewer, make_agent, pump_until
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    for label in (
        viewer.call_label,
        viewer.run_label,
        viewer.iteration_label,
        viewer.merit_label,
        viewer.status_label,
        viewer.note_label,
        viewer.stop_hint_label,
    ):
        assert label.textFormat() == Qt.TextFormat.PlainText
    html = '<b>bold</b> <img src="x" onerror="alert(1)">'
    giant = html * (1024 * 1024 // len(html) + 1)  # over a megabyte of markup
    assert len(giant) > 1024 * 1024
    # the megabyte lines go from a helper thread: the agent socket is
    # blocking, and a 1 MB sendall from this thread would fill the loopback
    # buffers before the pump below could drain them (the oversized-line
    # lesson, test_an_oversized_line_drops_the_client)
    call1 = {"event": "call", "seq": 1, "tool": giant, "ok": False, "code": giant}
    sender = threading.Thread(target=lambda: agent.send(call1), daemon=True)
    sender.start()
    expected = f"tool: {giant[:120]} (refused: {giant[:120]})"
    assert pump_until(lambda: viewer.call_label.text() == expected, TIMEOUT)
    sender.join(TIMEOUT)
    assert not sender.is_alive()
    agent.send({"event": "call", "seq": 2, "tool": 7, "ok": False, "code": {"a": 1}})
    assert pump_until(
        lambda: viewer.call_label.text() == "tool: ? (refused: ?)", TIMEOUT
    )
    step3 = {
        "event": "step",
        "seq": 3,
        "handle": "lens-1",
        "iter": "many",
        "merit": giant,
    }
    sender = threading.Thread(target=lambda: agent.send(step3), daemon=True)
    sender.start()
    assert pump_until(lambda: viewer.iteration_label.text() == "iteration: -", TIMEOUT)
    assert viewer.merit_label.text() == "merit: -"
    sender.join(TIMEOUT)
    assert not sender.is_alive()
    agent.send({"event": "step", "seq": 4, "handle": "lens-1", "iter": 9, "merit": 2})
    assert pump_until(lambda: viewer.iteration_label.text() == "iteration: 9", TIMEOUT)
    assert viewer.merit_label.text() == "merit: 2"


def test_a_load_that_shows_nothing_never_marks_the_document_saved(
    tmp_path, make_agent, pump_until, watch_window
):
    # set_modified(False), the cleared note and the
    # title are claims that the swap is a fact — a connector that holds no
    # optic and a loader that publishes nothing must confirm nothing and claim
    # nothing
    class _StubConnector:
        def __init__(self):
            self.saved: list = []

        def get_optic(self):
            return None  # before the load and after it: nothing changed

        def is_optimization_running(self):
            return False

        def load_optic_from_object(self, optic):
            pass  # a loader that publishes nothing

        def set_modified(self, flag):
            self.saved.append(flag)

    stub = _StubConnector()
    viewer = viewer_module.WatchViewer(tmp_path, stub, watch_window)
    try:
        agent = make_agent(viewer)
        agent.hello()
        assert pump_until(lambda: viewer.connected, TIMEOUT)
        optic = _planar_infinite_optic(tmp_path / "agent-silent")
        optic["surface_group"]["surfaces"][2]["geometry"]["radius"] = 151.0
        agent.send(_lens_event(optic))
        assert pump_until(
            lambda: viewer.status_label.text() == BAD_LENS_NOTE, TIMEOUT
        ), "a load that published nothing must be called out"
        assert stub.saved == []  # the person was never told it is saved
    finally:
        viewer.shutdown()


def test_a_lens_followed_at_once_by_a_disconnect_is_shown(
    tmp_path, make_viewer, make_agent, pump, pump_until, watch_window
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    optic = _planar_infinite_optic(tmp_path / "agent-lastword")
    optic["surface_group"]["surfaces"][2]["geometry"]["radius"] = 113.0
    agent.send(_lens_event(optic))
    agent.close()  # the agent dies before the trailing-edge apply could fire
    wanted = _shape(_decoded(optic))
    assert pump_until(
        lambda: _shape(watch_window.connector.get_optic().to_dict()) == wanted,
        TIMEOUT,
    ), "an armed apply must survive a normal disconnect"
    pump(0.2)
    assert not viewer.connected
    assert viewer.status_label.text() == ""


# --- the dock and STOP -----------------------------------------------------------------


def test_the_dock_shows_the_call_the_step_and_the_note(
    tmp_path, make_viewer, make_agent, pump_until
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    assert viewer.dock.windowTitle() == "MCP"
    assert viewer.note_label.text() == WATCH_ONLY_NOTE
    agent.send(
        {"event": "call", "seq": 1, "tool": "build_lens", "ok": True, "code": None}
    )
    agent.send(
        {
            "event": "call",
            "seq": 2,
            "tool": "set_surface",
            "ok": False,
            "code": "unknown_handle",
        }
    )
    optic = _planar_infinite_optic(tmp_path / "agent-dock")
    agent.send(
        {
            "event": "step",
            "seq": 3,
            "handle": "lens-1",
            "iter": 7,
            "merit": None,
            "optic": optic,
        }
    )
    assert pump_until(lambda: "unknown_handle" in viewer.call_label.text(), TIMEOUT)
    assert "refused" in viewer.call_label.text()
    assert pump_until(lambda: "7" in viewer.iteration_label.text(), TIMEOUT)
    assert viewer.merit_label.text() == "merit: -"
    agent.send(
        {"event": "call", "seq": 4, "tool": "image_solve", "ok": True, "code": None}
    )
    assert pump_until(lambda: "image_solve" in viewer.call_label.text(), TIMEOUT)
    assert viewer.call_label.text().endswith("(ok)")


def test_stop_button_walks_its_states_and_sends_one_line(
    tmp_path, make_viewer, make_agent, pump, pump_until
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    assert viewer.run_state == "idle"
    assert not viewer.stop_button.isEnabled()
    agent.send(
        {
            "event": "run",
            "seq": 1,
            "state": "start",
            "tool": "optimize",
            "stop_reason": None,
        }
    )
    assert pump_until(lambda: viewer.stop_button.isEnabled(), TIMEOUT)
    assert viewer.run_state == "running"
    viewer.stop_button.click()
    assert viewer.run_state == "stopping"
    assert not viewer.stop_button.isEnabled()
    viewer.stop_button.click()  # a second click cannot double the line
    agent.send(
        {
            "event": "run",
            "seq": 2,
            "state": "end",
            "tool": "optimize",
            "stop_reason": "cancelled",
        }
    )
    assert pump_until(lambda: viewer.run_state == "idle", TIMEOUT)
    assert not viewer.stop_button.isEnabled()
    pump(0.3)
    assert agent.received_lines() == [b'{"cmd": "stop"}\n']


def test_stop_ack_with_nothing_active_returns_to_idle_at_once(
    tmp_path, make_viewer, make_agent, pump_until
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    agent.send({"event": "run", "seq": 1, "state": "start", "tool": "optimize"})
    assert pump_until(lambda: viewer.stop_button.isEnabled(), TIMEOUT)
    viewer.stop_button.click()
    assert viewer.run_state == "stopping"
    agent.send({"event": "stop_ack", "seq": 2, "active": False})
    assert pump_until(lambda: viewer.run_state == "idle", TIMEOUT)


def test_link_loss_returns_to_idle(tmp_path, make_viewer, make_agent, pump_until):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    agent.send({"event": "run", "seq": 1, "state": "start", "tool": "optimize"})
    assert pump_until(lambda: viewer.stop_button.isEnabled(), TIMEOUT)
    viewer.stop_button.click()
    assert viewer.run_state == "stopping"
    agent.close()  # the agent vanishes mid-stop
    assert pump_until(lambda: viewer.run_state == "idle", TIMEOUT)
    assert not viewer.stop_button.isEnabled()


def test_stop_ack_with_active_true_leaves_the_dock_stopping(
    tmp_path, make_viewer, make_agent, pump_until
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    agent.send({"event": "run", "seq": 1, "state": "start", "tool": "optimize"})
    assert pump_until(lambda: viewer.stop_button.isEnabled(), TIMEOUT)
    viewer.stop_button.click()
    assert viewer.run_state == "stopping"
    agent.send({"event": "stop_ack", "seq": 2, "active": True})
    # an ack alone proves nothing about having been parsed; this witness
    # line behind it does, because lines are taken strictly in order: when
    # the witness shows, the ack showed too and left the state alone
    agent.send({"event": "call", "seq": 3, "tool": "witness", "ok": True, "code": None})
    assert pump_until(lambda: "witness" in viewer.call_label.text(), TIMEOUT)
    assert viewer.run_state == "stopping", "active=true must not end the stop"
    assert not viewer.stop_button.isEnabled()


def test_a_run_arms_the_dock_stop_and_one_press_sends_one_line(
    tmp_path, make_viewer, make_agent, pump, pump_until, watch_window
):
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    # the dock sits right
    assert (
        watch_window.dockWidgetArea(viewer.dock)
        == Qt.DockWidgetArea.RightDockWidgetArea
    )
    assert viewer.stop_button.text() == "STOP"
    assert viewer.run_state == "idle"
    assert viewer.stop_hint_label.text() == STOP_HINT  # idle says when it works
    assert not viewer.stop_button.isEnabled()
    agent.send(
        {
            "event": "run",
            "seq": 1,
            "state": "start",
            "tool": "optimize",
            "stop_reason": None,
        }
    )
    assert pump_until(lambda: viewer.stop_button.isEnabled(), TIMEOUT), (
        "run start must enable the button"
    )
    assert viewer.stop_hint_label.text() == ""
    viewer.stop_button.click()
    assert viewer.run_state == "stopping"
    assert not viewer.stop_button.isEnabled()
    viewer.stop_button.click()  # disabled: cannot double the line
    agent.send(
        {
            "event": "run",
            "seq": 2,
            "state": "end",
            "tool": "optimize",
            "stop_reason": "cancelled",
        }
    )
    assert pump_until(lambda: viewer.run_state == "idle", TIMEOUT)
    pump(0.3)
    assert agent.received_lines() == [b'{"cmd": "stop"}\n']  # exactly one
    assert viewer.stop_hint_label.text() == STOP_HINT


# --- quitting -------------------------------------------------------------------------


def test_quit_removes_its_own_port_file(tmp_path, make_viewer, qapp, quitting):
    # a program sends the signal once: these tests send a stand-in's, since a
    # second one by hand is a segmentation fault once QtWebEngine runs
    real: list = []

    def spy():
        real.append(True)

    qapp.aboutToQuit.connect(spy)
    try:
        make_viewer(tmp_path)
        assert (tmp_path / PORT_FILE_NAME).exists()
        quitting.aboutToQuit.emit()  # the cleanup is connected here
        assert not (tmp_path / PORT_FILE_NAME).exists()
        assert real == []
    finally:
        qapp.aboutToQuit.disconnect(spy)


def test_quit_keeps_a_port_file_with_a_foreign_token(tmp_path, make_viewer, quitting):
    make_viewer(tmp_path)
    write_json(
        tmp_path / PORT_FILE_NAME, {"port": 1, "token": "ab" * 16, "proto": PROTOCOL}
    )
    quitting.aboutToQuit.emit()
    assert _read_port_file_text(tmp_path)["token"] == "ab" * 16


def test_quit_keeps_a_link_at_the_port_file_path(tmp_path, make_viewer, quitting):
    # when the OS refuses symlinks, the test falls back to a junction,
    # another link kind with the same "not a regular file to os.lstat"
    # property that the viewer's guards key on, rather than skipping
    # (mirrors _make_link above)
    viewer = make_viewer(tmp_path)
    own_bytes = (tmp_path / PORT_FILE_NAME).read_text(encoding="utf-8")
    path = tmp_path / PORT_FILE_NAME
    os.unlink(path)
    target = tmp_path / "elsewhere"
    # the target is created only after its link kind has won: a failed
    # symlink must leave nothing behind for the junction branch to trip on
    try:
        os.symlink(str(target), str(path))  # may dangle until the else: below
    except (OSError, NotImplementedError):  # Windows without symlink rights
        assert os.name == "nt", "POSIX always makes a symbolic link here"
        target.mkdir()
        (target / "port.json").write_text(own_bytes, encoding="utf-8")
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(path), str(target)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
    else:
        target.write_text(own_bytes, encoding="utf-8")  # fills the dangling link
    # the target holds the viewer's own token: a quit that follows the
    # link instead of refusing it would delete somebody's real file
    quitting.aboutToQuit.emit()
    assert os.path.lexists(path)  # the link stands, untouched
    if target.is_dir():  # the junction variant keeps its content behind it
        kept = (target / "port.json").read_text(encoding="utf-8")
    else:
        kept = target.read_text(encoding="utf-8")
    assert json.loads(kept)["token"] == viewer.token


def test_quit_keeps_a_directory_at_the_port_file_path(tmp_path, make_viewer, quitting):
    make_viewer(tmp_path)
    path = tmp_path / PORT_FILE_NAME
    os.unlink(path)
    path.mkdir()
    inner = path / "keep.txt"
    inner.write_text("keep", encoding="utf-8")
    quitting.aboutToQuit.emit()
    assert path.is_dir()
    assert inner.read_text(encoding="utf-8") == "keep"


#: A program of its own that quits as a program does, and never calls ``shutdown``.
_REAL_QUIT = """
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, sys.argv[1])
from isolate import isolate_settings

isolate_settings()
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMainWindow

from optivibe_optiland.viewer import WatchViewer
from optivibe_optiland.watch import PORT_FILE_NAME

app = QApplication([])
window = QMainWindow()
root = Path(sys.argv[2])
viewer = WatchViewer(root, SimpleNamespace(get_optic=lambda: None), window)
port = root / PORT_FILE_NAME
print("before", port.exists(), flush=True)
QTimer.singleShot(0, app.quit)
code = app.exec()
print("after", port.exists(), "exec", code, flush=True)
"""


def test_a_real_quit_removes_the_port_file(tmp_path):
    done = subprocess.run(
        [sys.executable, "-c", _REAL_QUIT, str(Path(__file__).parent), str(tmp_path)],
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    said = done.stdout.splitlines()
    assert "before True" in said, done.stdout
    assert "after False exec 0" in said, done.stdout
    assert not (tmp_path / PORT_FILE_NAME).exists()


# --- the pre-hello budget and the last look ---------------------------------------


def _quiet_pending(viewer, agent, pump_until):
    """Wait for the viewer to accept ``agent``, then silence the hello timer.

    With the 2 s hello window stopped, only the byte budget can close the
    connection, so a test that sees it closed has proved the budget.
    """
    assert pump_until(lambda: viewer._pending is not None, TIMEOUT)
    viewer._hello_timer.stop()


def test_a_leading_newline_does_not_widen_the_hello_budget(
    tmp_path, make_viewer, make_agent, pump, pump_until
):
    # the budget is the total through the hello line's newline
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    _quiet_pending(viewer, agent, pump_until)
    hello = json.dumps({"event": "hello", "token": viewer.token, "proto": PROTOCOL})
    padded = (
        b"\n"
        + hello.encode("utf-8")
        + b" " * (viewer_module.HELLO_MAX_BYTES + 16)
        + b"\n"
    )
    agent.send_raw(padded)  # one write; the hello's own line ends past 4 KiB
    assert pump_until(lambda: agent.is_closed, TIMEOUT)
    pump(0.1)
    assert not viewer.connected


def test_the_hello_budget_counts_what_earlier_turns_consumed(
    tmp_path, make_viewer, make_agent, pump_until
):
    # 4000 bytes + newline were dispatched; 200 unterminated more
    # can never end a hello inside the budget, so the drop is prompt (the
    # hello timer is stopped: only the budget can close this connection)
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    _quiet_pending(viewer, agent, pump_until)
    agent.send_raw(b"x" * 4000 + b"\n")
    assert pump_until(lambda: viewer._consumed.get(viewer._pending, 0) >= 4001, TIMEOUT)
    # 200 < 4096, so only the consumed-aware limit (95 left) can drop this
    agent.send_raw(b"y" * 200)
    assert pump_until(lambda: agent.is_closed, TIMEOUT), "the budget ignored history"
    assert not viewer.connected


def test_a_leading_newline_with_a_huge_tail_in_one_write_is_dropped_at_once(
    tmp_path, make_viewer, make_agent, pump_until
):
    # the tail left behind by the dispatch pass is judged in that turn
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    _quiet_pending(viewer, agent, pump_until)
    # from a thread so this test never sits in a blocking sendall while the
    # viewer, on this same thread, cannot read
    sender = threading.Thread(
        target=lambda: agent.send_raw(b"\n" + b"x" * 1_000_000), daemon=True
    )
    sender.start()
    assert pump_until(lambda: agent.is_closed, TIMEOUT), "the tail waited for a timer"
    assert not viewer.connected
    sender.join(TIMEOUT)
    assert not sender.is_alive()


def test_a_leading_newline_with_a_small_tail_in_one_write_is_dropped_at_once(
    tmp_path, make_viewer, make_agent, pump_until
):
    # the whole tail is read in the first turn, so only the re-check
    # after the dispatch pass can see that no hello fits any more
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    _quiet_pending(viewer, agent, pump_until)
    agent.send_raw(b"\n" + b"x" * 8192)
    assert pump_until(lambda: agent.is_closed, TIMEOUT), "no re-check after dispatch"
    assert not viewer.connected


def test_a_budget_split_over_two_turns_is_one_budget(
    tmp_path, make_viewer, make_agent, pump_until
):
    # 3001 bytes consumed, then 1095 + a hello: the hello ends at byte 4096+
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    _quiet_pending(viewer, agent, pump_until)
    agent.send_raw(b"x" * 3000 + b"\n")
    assert pump_until(lambda: viewer._consumed.get(viewer._pending, 0) == 3001, TIMEOUT)
    hello = json.dumps({"event": "hello", "token": viewer.token, "proto": PROTOCOL})
    agent.send_raw(b"x" * 1094 + b"\n" + hello.encode("utf-8") + b"\n")
    assert pump_until(lambda: agent.is_closed, TIMEOUT), "the budget reset per turn"
    assert not viewer.connected


def test_a_hello_one_byte_past_the_budget_is_dropped(
    tmp_path, make_viewer, make_agent, pump_until
):
    # the budget is HELLO_MAX_BYTES through the newline; one more is out
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    _quiet_pending(viewer, agent, pump_until)
    hello = json.dumps({"event": "hello", "token": viewer.token, "proto": PROTOCOL})
    pad = " " * (viewer_module.HELLO_MAX_BYTES - len(hello))
    line = (hello + pad + "\n").encode("utf-8")
    assert len(line) == viewer_module.HELLO_MAX_BYTES + 1
    agent.send_raw(line)
    assert pump_until(lambda: agent.is_closed, TIMEOUT)
    assert not viewer.connected


def test_exactly_the_budget_of_unterminated_bytes_is_dropped(
    tmp_path, make_viewer, make_agent, pump_until
):
    # HELLO_MAX_BYTES bytes with no newline can never end a hello inside
    # the budget; the hello timer is stopped, so only the budget can close this
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    _quiet_pending(viewer, agent, pump_until)
    agent.send_raw(b"x" * viewer_module.HELLO_MAX_BYTES)
    assert pump_until(lambda: agent.is_closed, TIMEOUT), "the boundary byte was spared"
    assert not viewer.connected


def _junk_then_padded_hello(viewer, newline_at):
    """One write: an 11-byte junk line, then a hello whose newline is byte ``newline_at``."""
    junk = b"x" * 10 + b"\n"
    hello = json.dumps({"event": "hello", "token": viewer.token, "proto": PROTOCOL})
    pad = b" " * (newline_at - len(junk) - len(hello) - 1)
    data = junk + hello.encode("utf-8") + pad + b"\n"
    assert len(data) == newline_at
    return data


def test_a_junk_line_then_a_hello_ending_one_byte_past_the_budget_is_dropped(
    tmp_path, make_viewer, make_agent, pump_until
):
    # the junk line passes the read check; only the dispatch cut-off at
    # HELLO_MAX_BYTES minus what earlier lines took can refuse the hello
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    _quiet_pending(viewer, agent, pump_until)
    agent.send_raw(_junk_then_padded_hello(viewer, viewer_module.HELLO_MAX_BYTES + 1))
    assert pump_until(lambda: agent.is_closed, TIMEOUT)
    assert not viewer.connected


def test_a_junk_line_then_a_hello_ending_exactly_at_the_budget_is_taken(
    tmp_path, make_viewer, make_agent, pump_until
):
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    agent.send_raw(_junk_then_padded_hello(viewer, viewer_module.HELLO_MAX_BYTES))
    assert pump_until(lambda: viewer.connected, TIMEOUT)


def test_a_hello_that_fits_the_budget_exactly_is_taken(
    tmp_path, make_viewer, make_agent, pump_until
):
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    hello = json.dumps({"event": "hello", "token": viewer.token, "proto": PROTOCOL})
    pad = " " * (viewer_module.HELLO_MAX_BYTES - len(hello) - 1)
    line = (hello + pad + "\n").encode("utf-8")
    assert len(line) == viewer_module.HELLO_MAX_BYTES
    agent.send_raw(line)
    assert pump_until(lambda: viewer.connected, TIMEOUT)


def test_a_hello_and_a_lens_then_an_instant_disconnect_still_lands(
    tmp_path, make_viewer, make_agent, pump_until, watch_window
):
    # the last look keeps dispatching while whole lines remain
    viewer = make_viewer(tmp_path)
    # build the optic before the hello timer starts, so slow set-up
    # cannot let the 2 s window drop the socket
    optic = _planar_infinite_optic(tmp_path / "agent-instant")
    agent = make_agent(viewer)
    assert pump_until(lambda: viewer._pending is not None, TIMEOUT)
    sock = viewer._pending
    sock.readyRead.disconnect()  # only the disconnect path may read the bytes
    optic["surface_group"]["surfaces"][2]["geometry"]["radius"] = 167.0
    hello = {"event": "hello", "token": viewer.token, "proto": PROTOCOL}
    agent.send_raw(
        json.dumps(hello).encode("utf-8")
        + b"\n"
        + json.dumps(_lens_event(optic)).encode("utf-8")
        + b"\n"
    )
    agent.close()
    wanted = _shape(_decoded(optic))
    assert pump_until(
        lambda: _shape(watch_window.connector.get_optic().to_dict()) == wanted,
        TIMEOUT,
    ), "the lens behind the hello was lost at the disconnect"


# --- a load that shows nothing, a dropped client, the read cap, the labels ------------


def test_a_load_that_shows_nothing_with_a_real_previous_optic_is_not_saved(
    tmp_path, make_agent, pump_until, watch_window
):
    # previous is a real Optic and the loader changes nothing
    held = Optic.from_dict(_planar_infinite_optic(tmp_path / "agent-held"))

    class _StubConnector:
        def __init__(self):
            self.saved: list = []

        def get_optic(self):
            return held  # the same object before and after the load

        def is_optimization_running(self):
            return False

        def load_optic_from_object(self, optic):
            pass

        def set_modified(self, flag):
            self.saved.append(flag)

    stub = _StubConnector()
    viewer = viewer_module.WatchViewer(tmp_path, stub, watch_window)
    try:
        agent = make_agent(viewer)
        agent.hello()
        assert pump_until(lambda: viewer.connected, TIMEOUT)
        optic = _planar_infinite_optic(tmp_path / "agent-silent2")
        agent.send(_lens_event(optic))
        assert pump_until(lambda: viewer.status_label.text() == BAD_LENS_NOTE, TIMEOUT)
        assert stub.saved == []
    finally:
        viewer.shutdown()


def test_dropping_the_client_discards_an_armed_pending_optic(
    tmp_path, make_viewer, make_agent, pump_until, monkeypatch
):
    # a protocol violation forfeits the lens it was streaming
    monkeypatch.setattr(viewer_module, "APPLY_INTERVAL_MS", 60_000)
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    agent.send({"event": "lens", "optic": {"x": 1}})
    assert pump_until(lambda: viewer._pending_optic is not _NO_PENDING, TIMEOUT)
    assert viewer._apply_timer.isActive()
    viewer._drop_client(viewer._link)
    assert viewer._pending_optic is _NO_PENDING
    assert not viewer._apply_timer.isActive()


def test_the_client_socket_carries_the_read_buffer_cap(
    tmp_path, make_viewer, make_agent, pump_until
):
    # the cap is on the accepted socket, pending and linked alike
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    assert viewer._link.readBufferSize() == viewer_module._SOCKET_READ_BUFFER_BYTES


def test_the_connection_root_and_port_labels_are_plain_text(tmp_path, make_viewer):
    viewer = make_viewer(tmp_path)
    for label in (viewer.connection_label, viewer.root_label, viewer.port_label):
        assert label.textFormat() == Qt.TextFormat.PlainText


# --- the zoom position of the agent's lens -------------------------------------

ZOOM = "lens from the agent: zoom position "
WIDE = ZOOM + "wide (1 of 3)"


class _ZoomRig:
    """A linked viewer, fresh lenses told apart by one radius, and their loads."""

    def __init__(self, viewer, agent, window, pump_until, optic, monkeypatch) -> None:
        self.viewer = viewer
        self.agent = agent
        self.connector = window.connector
        self.pump_until = pump_until
        self.optic = optic
        self.radius = 100.0
        self.syncs = 0
        self.loads: list = []
        real = self.connector.load_optic_from_object

        def load(lens):
            self.loads.append(lens)
            real(lens)

        monkeypatch.setattr(self.connector, "load_optic_from_object", load)

    def lens(self, **more) -> dict:
        """A ``lens`` event of a lens not sent before, with ``more`` keys."""
        self.radius += 1.0
        optic = copy.deepcopy(self.optic)
        optic["surface_group"]["surfaces"][2]["geometry"]["radius"] = self.radius
        return {**_lens_event(optic), **more}

    def zoomed(self, name="wide", index=0, positions=3) -> dict:
        zoom = {"index": index, "name": name, "positions": positions}
        return self.lens(zoom=zoom)

    def step(self, **more) -> dict:
        event = self.lens(**more)
        return {**event, "event": "step", "iter": 1, "merit": 1.0}

    def post(self, *events) -> None:
        """Send the events in one packet and wait until they are read."""
        self.syncs += 1
        tool = f"sync-{self.syncs}"
        done = {"event": "call", "tool": tool, "ok": True, "code": None}
        lines = [json.dumps(event) + "\n" for event in (*events, done)]
        payload = "".join(lines).encode()
        # from a thread: the viewer reads on this one, so a big packet sent
        # from here would block for ever where the loopback buffers are small
        sender = threading.Thread(
            target=lambda: self.agent.send_raw(payload), daemon=True
        )
        sender.start()
        assert self.pump_until(
            lambda: self.viewer.call_label.text() == f"tool: {tool} (ok)", TIMEOUT
        ), "the viewer never read the packet"
        sender.join(TIMEOUT)
        assert not sender.is_alive()

    def send(self, *events) -> None:
        """Post the events and wait until nothing is left waiting."""
        self.post(*events)
        assert self.pump_until(lambda: not self.viewer._queue, TIMEOUT)

    def on_screen(self) -> float:
        return float(self.connector.get_optic().surfaces.radii[2])

    def said(self) -> str | None:
        """The line as the person sees it, None while it is hidden."""
        label = self.viewer.zoom_label
        return None if label.isHidden() else label.text()

    def start(self) -> None:
        """A zoom is on screen and its line shows."""
        self.send(self.zoomed())
        assert self.said() == WIDE
        assert self.on_screen() == self.radius


@pytest.fixture
def zoom_rig(tmp_path, make_viewer, make_agent, pump_until, watch_window, monkeypatch):
    optic = _planar_infinite_optic(tmp_path / "zoomed")
    viewer, agent = _link(tmp_path, make_viewer, make_agent)
    return _ZoomRig(viewer, agent, watch_window, pump_until, optic, monkeypatch)


def test_the_zoom_line_shows_for_a_zoom_and_goes_with_a_plain_lens(zoom_rig):
    rig = zoom_rig
    assert rig.said() is None
    layout = rig.viewer.zoom_label.parentWidget().layout()
    below = layout.indexOf(rig.viewer.call_label) + 1
    assert layout.indexOf(rig.viewer.zoom_label) == below
    assert rig.viewer.zoom_label.wordWrap()
    assert rig.viewer.zoom_label.textFormat() == Qt.TextFormat.PlainText
    rig.start()
    rig.send(rig.zoomed("tele", index=2))
    assert rig.said() == ZOOM + "tele (3 of 3)"
    rig.send(rig.lens())
    assert rig.said() is None


@pytest.mark.parametrize("zoomed", [False, True])
def test_a_step_says_its_zoom_position_as_a_lens_does(zoom_rig, zoomed):
    rig = zoom_rig
    rig.start()
    zoom = {"index": 0, "name": "wide", "positions": 3}
    rig.send(rig.step(**({"zoom": zoom} if zoomed else {})))
    assert rig.on_screen() == rig.radius
    assert rig.said() == (ZOOM + "wide (1 of 3)" if zoomed else None)


@pytest.mark.parametrize("kind", ["zoom", "plain"])
def test_a_lens_that_does_not_load_leaves_the_line(zoom_rig, kind):
    rig = zoom_rig
    rig.start()
    shown = rig.radius
    event = rig.zoomed("tele", positions=5) if kind == "zoom" else rig.lens()
    rig.send({**event, "optic": {"nonsense": 1}})
    assert rig.viewer.status_label.text() == BAD_LENS_NOTE
    assert rig.on_screen() == shown
    assert rig.said() == WIDE


@pytest.mark.parametrize("kind", ["zoom", "plain"])
def test_the_line_is_right_for_a_lens_whose_text_cannot_be_read(
    zoom_rig, kind, monkeypatch
):
    rig = zoom_rig
    rig.start()
    real, calls = viewer_module._lens_text, []

    def second_fails(optic):
        calls.append(optic)
        if len(calls) == 2:  # the loaded lens, read back after the load
            raise ValueError("this lens cannot be read")
        return real(optic)

    monkeypatch.setattr(viewer_module, "_lens_text", second_fails)
    rig.send(rig.zoomed("tele") if kind == "zoom" else rig.lens())
    assert rig.viewer.status_label.text() == BAD_LENS_NOTE
    assert rig.on_screen() == rig.radius
    assert rig.said() == (ZOOM + "tele (1 of 3)" if kind == "zoom" else None)


@pytest.mark.parametrize("last", ["zoom", "plain"])
def test_the_line_of_a_burst_is_the_one_of_the_lens_applied(zoom_rig, last):
    rig = zoom_rig
    rig.start()
    first = rig.zoomed("mid", index=1)
    second = rig.zoomed("tele", index=2) if last == "zoom" else rig.lens()
    before = len(rig.loads)
    rig.send(first, second)
    assert len(rig.loads) == before + 1
    assert rig.on_screen() == rig.radius
    assert rig.said() == (ZOOM + "tele (3 of 3)" if last == "zoom" else None)


def test_a_waiting_lens_does_not_change_the_line_yet(zoom_rig, pump, monkeypatch):
    rig = zoom_rig
    rig.start()
    shown = rig.radius
    busy = [True]
    monkeypatch.setattr(rig.connector, "is_optimization_running", lambda: busy[0])
    rig.post(rig.zoomed("tele", index=2))
    assert rig.viewer._pending_optic is not _NO_PENDING
    pump(0.6)  # past the trailing-edge interval: nothing may have landed
    assert rig.on_screen() == shown
    assert rig.said() == WIDE
    busy[0] = False
    assert rig.pump_until(lambda: not rig.viewer._queue, TIMEOUT)
    assert rig.said() == ZOOM + "tele (3 of 3)"


def _zoom_field(**changes) -> dict:
    return {"index": 0, "name": "tele", "positions": 3, **changes}


BAD_ZOOMS = {
    "null": None,
    "a list": [0, 3],
    "a text": "tele",
    "a number": 3,
    "no index": {"name": "tele", "positions": 3},
    "no positions": {"index": 0, "name": "tele"},
    "index true": _zoom_field(index=True),
    "index false": _zoom_field(index=False),
    "positions true": _zoom_field(positions=True),
    "index float": _zoom_field(index=0.0),
    "positions float": _zoom_field(positions=3.0),
    "index text": _zoom_field(index="0"),
    "positions text": _zoom_field(positions="3"),
    "index negative": _zoom_field(index=-1),
    "index at the end": _zoom_field(index=3),
    "too many positions": _zoom_field(positions=1001),
}


@pytest.mark.parametrize("case", list(BAD_ZOOMS))
def test_a_bad_zoom_field_shows_the_lens_and_no_line(zoom_rig, case):
    rig = zoom_rig
    rig.start()
    rig.send(rig.lens(zoom=BAD_ZOOMS[case]))
    assert rig.on_screen() == rig.radius
    assert rig.said() is None
    assert rig.viewer.status_label.text() == ""


@pytest.mark.parametrize(
    ("zoom", "text"),
    [
        (_zoom_field(other={"a": [1]}), "tele (1 of 3)"),
        (_zoom_field(index=999, positions=1000), "tele (1000 of 1000)"),
        (_zoom_field(positions=1), "tele (1 of 1)"),
    ],
    ids=["an unknown key", "the most positions", "one position"],
)
def test_a_zoom_field_at_its_limits_is_shown(zoom_rig, zoom, text):
    rig = zoom_rig
    rig.send(rig.lens(zoom=zoom))
    assert rig.said() == ZOOM + text


NAMES = {
    "markup": ("<b>x</b>", "<b>x</b>"),
    "a newline": ("wide\ntele", "wide tele"),
    "blanks around and inside": ("  wide \t  angle ", "wide angle"),
    "a bidi control": ("a\u202eb\x00c", "abc"),
    "200 characters": ("x" * 200, "x" * 120),
    "a megabyte": ("y" * (1 << 20), "y" * 120),
    "cut before cleaned": (" " * 130 + "wide", None),
    "blanks only": ("   ", None),
    "empty": ("", None),
    "a number": (5, None),
    "null": (None, None),
    "Infinity": ("Infinity", None),
}


@pytest.mark.parametrize("case", list(NAMES))
def test_a_zoom_name_from_the_wire_is_plain_and_short(zoom_rig, case):
    name, shown = NAMES[case]
    rig = zoom_rig
    rig.send(rig.zoomed(name))
    assert rig.on_screen() == rig.radius
    where = "1 of 3" if shown is None else f"{shown} (1 of 3)"
    assert rig.said() == ZOOM + where


def test_a_disconnect_leaves_the_zoom_line(zoom_rig):
    rig = zoom_rig
    rig.start()
    rig.agent.close()
    assert rig.pump_until(lambda: not rig.viewer.connected, TIMEOUT)
    assert rig.said() == WIDE


@pytest.mark.focus
def test_the_zoom_line_changes_nothing_else_in_the_window(
    zoom_rig, qapp, pump, watch_window
):
    rig = zoom_rig
    inspector = watch_window.panel_manager.surface_inspector_dock
    line_edit = QLineEdit(watch_window)

    def state() -> tuple:
        return (
            watch_window.windowTitle(),
            rig.connector.is_modified(),
            qapp.focusWidget() is line_edit,
            rig.viewer.dock.visibleRegion().isEmpty(),
            inspector.visibleRegion().isEmpty(),
        )

    watch_window.panel_manager.clear_saved_auto_layouts()
    watch_window.show()
    try:
        pump(0.3)
        line_edit.show()
        watch_window.activateWindow()
        qapp.setActiveWindow(watch_window)
        line_edit.setFocus(Qt.FocusReason.OtherFocusReason)
        rig.start()
        before = state()
        assert before == (WINDOW_TITLE, False, True, True, False)
        for event in (rig.zoomed("tele"), rig.lens(), rig.zoomed("mid")):
            loads = len(rig.loads)
            rig.send(event)
            pump(0.1)
            assert len(rig.loads) == loads + 1
            assert state() == before
    finally:
        line_edit.hide()
        line_edit.deleteLater()
        watch_window.hide()
        watch_window.panel_manager.clear_saved_auto_layouts()


def _edit_and_ask(rig, number: int, radius: float | None = 77.0) -> dict:
    """The person edits (unless ``radius`` is None) and the agent asks."""
    if radius is not None:
        rig.connector.get_optic().updater.set_radius(radius, 2)
        rig.connector.notify_change()
    before = len(rig.agent.received_lines())
    rig.send({"event": "request", "id": number, "what": "lens"})
    assert rig.pump_until(lambda: len(rig.agent.received_lines()) > before, TIMEOUT)
    reply = json.loads(rig.agent.received_lines()[-1])
    assert reply["source"] == "edited"
    return reply


def test_the_line_goes_when_the_agent_takes_the_persons_lens(zoom_rig):
    rig = zoom_rig
    rig.start()
    _edit_and_ask(rig, 1)
    assert rig.said() == WIDE  # asked for, not yet taken
    rig.send({"event": "taken", "id": 1})
    assert rig.said() is None


def test_the_line_stays_when_the_agent_takes_a_kept_edit(zoom_rig):
    rig = zoom_rig
    rig.start()
    rig.connector.get_optic().updater.set_radius(77.0, 2)
    rig.connector.notify_change()
    rig.send(rig.zoomed("tele"))  # replaces the edit, which is kept
    assert len(rig.viewer._kept) == 1
    _edit_and_ask(rig, 1, radius=None)
    rig.send({"event": "taken", "id": 1})
    assert rig.viewer._kept == []
    assert rig.said() == ZOOM + "tele (1 of 3)"


def test_the_line_stays_when_a_lens_came_before_the_taken(zoom_rig):
    rig = zoom_rig
    rig.start()
    _edit_and_ask(rig, 1)
    rig.send(rig.zoomed("tele"))
    rig.send({"event": "taken", "id": 1})
    assert rig.said() == ZOOM + "tele (1 of 3)"


@pytest.mark.parametrize("kind", ["zoom", "plain"])
def test_a_load_that_does_nothing_leaves_the_line(zoom_rig, kind, monkeypatch):
    rig = zoom_rig
    rig.start()
    shown = rig.radius
    monkeypatch.setattr(rig.connector, "load_optic_from_object", lambda lens: None)
    rig.send(rig.zoomed("tele") if kind == "zoom" else rig.lens())
    assert rig.viewer.status_label.text() == BAD_LENS_NOTE
    assert rig.on_screen() == shown
    assert rig.said() == WIDE
    assert rig.viewer._arriving_zoom_line == ""  # nothing is left for a later one


# --- the order of the dock: STOP under the status line --------------------------


def test_stop_stands_directly_under_the_status_line(tmp_path, make_viewer):
    viewer = make_viewer(tmp_path)
    layout = viewer.stop_button.parentWidget().layout()
    names = [
        "connection_label",
        "stop_button",
        "root_label",
        "port_label",
        "listen_button",
        "call_label",
        "zoom_label",
        "run_label",
        "iteration_label",
        "merit_label",
        "status_label",
        "kept_label",
        "setup_label",
        "bring_back_button",
        "tolerance_label",
        "bring_back_tolerancing_button",
        "note_label",
        "stop_hint_label",
    ]
    widgets = [layout.itemAt(i).widget() for i in range(layout.count())]
    assert widgets == [getattr(viewer, name) for name in names]
    for name in ("connection_label", "root_label", "port_label"):
        label = getattr(viewer, name)
        assert label.textFormat() == Qt.TextFormat.PlainText, name
        assert label.wordWrap(), name
    # the tab key follows the order seen
    met: list = []
    widget = viewer.connection_label
    for _ in range(layout.count() * 4):
        widget = widget.nextInFocusChain()
        if widget in (viewer.stop_button, viewer.listen_button):
            met.append(widget)
        if len(met) == 2:
            break
    assert met == [viewer.stop_button, viewer.listen_button]


# -- the dock of the configurations -------------------------------------------

_CONFIGURATIONS = "optivibe_multiconfig"
_AGENT = "optivibeAgentDock"
_TOGGLES = {"Toggle MCP", "Toggle Multi-Configuration"}


def _docks(window, name=_CONFIGURATIONS) -> list:
    """The docks of ours that carry ``name``; a removed dock has none."""
    return window.findChildren(QDockWidget, name)


def _keys(node) -> set:
    """Every dock key a workspace layout names."""
    if isinstance(node, str):
        return {node}
    if hasattr(node, "keys"):
        return set(node.keys)
    return set().union(*(_keys(child) for _, child in node.children))


def _designs(panels) -> list:
    return [_keys(layout) for layout in _design_layouts(panels)]


def _toggle_texts(window) -> list:
    menu = viewer_dock.find_view_menu(SimpleNamespace(QMenuBar=QMenuBar), window)
    return [a.text() for a in menu.actions() if a.text() in _TOGGLES]


def _state(window):
    return configuration_state(window.connector)


def _hooks(window) -> tuple:
    state = _state(window)
    return state.on_change, state.before_notify, state.on_foreign_change


def _settled(viewer, pump_until) -> None:
    """Wait out a zero timer started now, and every queued look at a dock."""
    fired: list = []
    QTimer.singleShot(0, lambda: fired.append(1))
    assert pump_until(
        lambda: fired
        and not viewer._settle_queued
        and not (viewer._panel_tab and viewer._panel_tab.settle_queued),
        TIMEOUT,
    )


def _wait_behind(window, dock, host, pump, pump_until, where) -> None:
    """``dock`` is a tab behind ``host``, and stays one."""
    assert pump_until(lambda: host in window.tabifiedDockWidgets(dock), TIMEOUT), where
    pump(0.2)
    assert not dock.isHidden(), where
    assert host in window.tabifiedDockWidgets(dock), where
    assert _front(host) and not _front(dock), where


def test_the_configurations_have_a_dock_of_their_own(
    tmp_path, make_viewer, watch_window
):
    viewer = make_viewer(tmp_path)
    (dock,) = _docks(watch_window)
    panels = watch_window.panel_manager
    assert dock.windowTitle() == "Multi-Configuration"
    assert dock.widget() is viewer._panel
    assert type(dock) is type(panels.lens_editor_dock)
    assert viewer._panel.state is _state(watch_window)
    assert viewer._panel._zoom.view is panels.viewer_panel.viewer2D
    assert None not in _hooks(watch_window)


def test_the_configurations_are_a_tab_behind_the_lens_editor_in_every_size(
    tmp_path, make_viewer, shown_window, pump, pump_until
):
    panels = shown_window.panel_manager
    editor = panels.lens_editor_dock
    make_viewer(tmp_path)
    (dock,) = _docks(shown_window)
    for keys in _designs(panels):
        assert {_CONFIGURATIONS, "optivibe_mcp"} <= keys
    _wait_behind(shown_window, dock, editor, pump, pump_until, "start")
    for size in _ROUND:
        _go(shown_window, pump, pump_until, size)
        _wait_behind(shown_window, dock, editor, pump, pump_until, size)
    panels.activate_workspace("analysis")
    pump(0.2)
    panels.activate_workspace("design")
    _wait_behind(shown_window, dock, editor, pump, pump_until, "back in design")


def test_closed_configurations_stay_closed(
    tmp_path, make_viewer, shown_window, pump, pump_until
):
    viewer = make_viewer(tmp_path)
    (dock,) = _docks(shown_window)
    editor = shown_window.panel_manager.lens_editor_dock
    _wait_behind(shown_window, dock, editor, pump, pump_until, "start")
    dock.toggleViewAction().trigger()
    assert dock.isHidden()
    _settled(viewer, pump_until)
    for size in _ROUND:
        _go(shown_window, pump, pump_until, size)
        _settled(viewer, pump_until)
        assert dock.isHidden(), size


def test_configurations_shown_before_the_first_tabbing_stay_in_front(
    tmp_path, make_viewer, shown_window, pump, pump_until
):
    viewer = make_viewer(tmp_path)
    (dock,) = _docks(shown_window)
    viewer._panel_tab.show()  # before the loop turns
    pump(0.2)
    _settled(viewer, pump_until)
    assert _front(dock) and not dock.isHidden()


@pytest.mark.parametrize("closed", [_AGENT, _CONFIGURATIONS])
def test_one_dock_closed_leaves_the_other_alone(
    tmp_path, make_viewer, shown_window, pump, pump_until, closed
):
    panels = shown_window.panel_manager
    hosts = {
        _AGENT: panels.surface_inspector_dock,
        _CONFIGURATIONS: panels.lens_editor_dock,
    }
    viewer = make_viewer(tmp_path)
    docks = {name: _docks(shown_window, name)[0] for name in hosts}
    for name, host in hosts.items():
        _wait_behind(shown_window, docks[name], host, pump, pump_until, name)
    docks[closed].toggleViewAction().trigger()
    _settled(viewer, pump_until)
    (other,) = set(hosts) - {closed}

    def check(where):
        _wait_behind(shown_window, docks[other], hosts[other], pump, pump_until, where)
        _settled(viewer, pump_until)
        assert docks[closed].isHidden(), where

    _go(shown_window, pump, pump_until, "compact")
    check("compact")
    panels.activate_workspace("analysis")
    pump(0.2)
    panels.activate_workspace("design")
    check("back in design")


def test_both_docks_have_a_view_toggle_and_leave_nothing_behind(
    tmp_path, make_viewer, shown_window, pump, pump_until
):
    panels = shown_window.panel_manager
    before, listed = _design_layouts(panels), list(panels.all_docks)
    viewer = make_viewer(tmp_path)
    (agent,), (dock,) = _docks(shown_window, _AGENT), _docks(shown_window)
    editor = panels.lens_editor_dock
    _wait_behind(shown_window, dock, editor, pump, pump_until, "start")
    assert sorted(_toggle_texts(shown_window)) == sorted(_TOGGLES)
    (menu,) = _mcp_menus(shown_window)
    assert [a.text() for a in menu.menu().actions()] == ["Show MCP panel"]
    dock.toggleViewAction().trigger()
    assert dock.isHidden() and not agent.isHidden()
    dock.toggleViewAction().trigger()
    assert pump_until(lambda: _front(dock), TIMEOUT)
    agent.toggleViewAction().trigger()
    assert agent.isHidden() and not dock.isHidden()
    viewer.shutdown()
    pump(0.2)
    assert _toggle_texts(shown_window) == []
    assert dock.isHidden() and agent.isHidden()
    assert _docks(shown_window) == []
    assert _design_layouts(panels) == before and panels.all_docks == listed


@pytest.mark.parametrize("missing", ["gui_state", "gui_state None", "manager", "host"])
def test_without_what_it_needs_there_is_no_configurations_dock(
    tmp_path, make_viewer, watch_window, monkeypatch, missing
):
    panels = watch_window.panel_manager
    if missing == "gui_state":
        monkeypatch.delattr(watch_window.connector, "gui_state")
    elif missing == "gui_state None":
        monkeypatch.setattr(watch_window.connector, "gui_state", None)
    elif missing == "manager":
        monkeypatch.setattr(watch_window, "panel_manager", None)
    else:
        monkeypatch.setattr(panels, "lens_editor_dock", None)
    viewer = make_viewer(tmp_path)
    assert _docks(watch_window) == [] and viewer._panel is None
    assert (tmp_path / PORT_FILE_NAME).exists()
    if missing != "manager":
        for keys in _designs(panels):
            assert "optivibe_mcp" in keys and _CONFIGURATIONS not in keys


def test_without_a_layout_view_the_panel_has_none(
    tmp_path, make_viewer, watch_window, monkeypatch
):
    monkeypatch.setattr(watch_window.panel_manager, "viewer_panel", None)
    viewer = make_viewer(tmp_path)
    assert len(_docks(watch_window)) == 1
    assert viewer._panel._zoom.view is None


def test_after_shutdown_the_state_is_free_for_the_next_viewer(
    tmp_path, make_viewer, watch_window
):
    watch_window.connector.load_optic_from_object(CookeTriplet())
    first = make_viewer(tmp_path)
    first.shutdown()
    assert _hooks(watch_window) == (None, None, None)
    second = make_viewer(tmp_path)
    gaps = tuple(
        float(watch_window.connector.get_optic().surfaces[k].thickness)
        for k in (2, 4)
    )
    rows = (gaps, (gaps[0] + 2, gaps[1]))
    second._panel.set_table(ConfigurationTable(("a", "b"), (2, 4), rows))
    assert second._panel.activate(1)
    assert second._panel._line.text() == "Configuration 2 of 2: b"
    second._panel.clear()


def test_a_viewer_leaves_a_newer_panels_hooks(tmp_path, make_viewer, watch_window):
    viewer = make_viewer(tmp_path)
    newer = MultiConfigurationPanel(watch_window.connector)
    hooks = _hooks(watch_window)
    viewer.shutdown()
    assert _hooks(watch_window) == hooks and None not in hooks
    newer.detach()


@pytest.mark.parametrize("where", ["refused", "attaching", "port file"])
def test_an_aborted_start_leaves_no_configurations_behind(
    tmp_path, shown_window, pump, monkeypatch, where
):
    panels = shown_window.panel_manager
    before, listed = _design_layouts(panels), list(panels.all_docks)
    built: list = []
    real_init = viewer_module.WatchViewer.__init__

    def spy_init(self, *args, **kwargs):
        built.append(self)
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(viewer_module.WatchViewer, "__init__", spy_init)
    if where == "refused":
        monkeypatch.setattr(viewer_module, "_startup_blocker", lambda root: "rival")
    elif where == "attaching":
        real_find = viewer_dock.find_view_menu
        calls: list = []

        def second_fails(gui, window):
            calls.append(1)
            if len(calls) == 2:  # after register_dock of the second dock
                raise RuntimeError("no menu")
            return real_find(gui, window)

        monkeypatch.setattr(viewer_dock, "find_view_menu", second_fails)
    else:

        def refuse(self):
            raise RuntimeError("no port file")

        monkeypatch.setattr(viewer_module.WatchViewer, "_write_port_file", refuse)
    with pytest.raises((RuntimeError, viewer_module.ViewerRefused)):
        viewer_module.WatchViewer(tmp_path, shown_window.connector, shown_window)
    pump(0.2)
    assert not (tmp_path / PORT_FILE_NAME).exists()
    assert _docks(shown_window) == [] and _docks(shown_window, _AGENT) == []
    assert _toggle_texts(shown_window) == []
    assert _hooks(shown_window) == (None, None, None)
    assert _design_layouts(panels) == before and panels.all_docks == listed
    if where == "refused":
        assert built[0]._panel is None  # a refused start never made one


def test_a_look_queued_before_shutdown_shows_no_removed_dock(
    tmp_path, make_viewer, shown_window, pump, pump_until
):
    panels = shown_window.panel_manager
    viewer = make_viewer(tmp_path)
    (dock,) = _docks(shown_window)
    editor = panels.lens_editor_dock
    _wait_behind(shown_window, dock, editor, pump, pump_until, "start")
    tab = viewer._panel_tab
    try:
        panels.set_size_class("compact")
        assert tab.settle_queued  # a look waits for the event loop
        viewer.shutdown()
        assert pump_until(lambda: not tab.settle_queued, TIMEOUT)
        pump(0.2)
        assert dock.isHidden()
        area = shown_window.dockWidgetArea(dock)
        assert area == Qt.DockWidgetArea.NoDockWidgetArea
    finally:
        panels.set_size_class("regular")


@pytest.mark.focus
def test_the_new_dock_takes_no_focus(
    tmp_path, make_viewer, shown_window, activate, qapp, pump, pump_until
):
    edit = QLineEdit(shown_window)
    edit.setGeometry(5, 5, 80, 20)
    edit.show()
    activate(shown_window)
    edit.setFocus()
    try:
        assert pump_until(lambda: qapp.focusWidget() is edit, TIMEOUT), (
            f"focusWindow={QGuiApplication.focusWindow()}, "
            f"activeWindow={qapp.activeWindow()}, "
            f"applicationState={qapp.applicationState()}"
        )
        viewer = make_viewer(tmp_path)
        (dock,) = _docks(shown_window)
        editor = shown_window.panel_manager.lens_editor_dock
        _wait_behind(shown_window, dock, editor, pump, pump_until, "start")
        _settled(viewer, pump_until)
        assert qapp.focusWidget() is edit
    finally:
        edit.setParent(None)


def test_importing_the_viewer_modules_loads_no_gui():
    code = (
        "import sys, optivibe_optiland.viewer_dock, optivibe_optiland.viewer; "
        "bad = [n for n in sys.modules if n.split('.')[0] in "
        "('PySide6', 'shiboken6', 'optiland_gui')]; "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


def test_the_dock_module_leaves_the_saved_layouts_to_optiland(
    tmp_path, make_viewer, shown_window, pump, pump_until, monkeypatch
):
    panels = shown_window.panel_manager
    modules = (viewer_module.__file__, viewer_dock.__file__)
    ours = []
    for name in (
        "save_current_auto_layout",
        "restore_auto_layout",
        "clear_saved_auto_layouts",
    ):
        real = getattr(panels, name)

        def spy(*args, _real=real, _name=name, **kwargs):
            if sys._getframe(1).f_code.co_filename in modules:
                ours.append(_name)
            return _real(*args, **kwargs)

        monkeypatch.setattr(panels, name, spy)
    _save_layouts(shown_window, pump, pump_until)
    viewer = make_viewer(tmp_path)
    pump(0.2)
    for size in _ROUND:
        _go(shown_window, pump, pump_until, size)
        _settled(viewer, pump_until)
    viewer.shutdown()
    assert ours == []


# --- a drawing that was not finished -------------------------------------------


class _View:
    """A layout view as the viewer sees it: visible or not, with its own job."""

    def __init__(self, target: str) -> None:
        self.asked = 0
        self.visible = True
        self.layout_job = SimpleNamespace(target=target, request=self._ask)

    def _ask(self) -> None:
        self.asked += 1

    def isVisible(self) -> bool:  # noqa: N802
        return self.visible


def _jobs_listeners(connector) -> int:
    return connector.calculation_jobs.receivers(SIGNAL("finished(PyObject)"))


def _job_result(
    connector,
    view: _View,
    status: str = "failed",
    *,
    infrastructure: bool = True,
    revision: int = 0,
    target: str | None = None,
) -> JobResult:
    """A terminal result for ``view``, of the document ``revision`` steps on."""
    token = connector.document_state.token
    token = type(token)(token.document_id, token.revision + revision)
    request = JobRequest(
        job_id=-1,
        document=token,
        target=target or view.layout_job.target,
        generation=0,
        handler="stand-in",
        snapshot=None,
        parameters={},
        context={"key": (token, None, b"")},
    )
    return JobResult(request, status, infrastructure_error=infrastructure)


@pytest.fixture
def redraws(tmp_path, make_viewer, watch_window, monkeypatch, pump):
    """A viewer whose window has a stand-in 2D and 3D view; ``end`` emits."""
    panel = watch_window.panel_manager.viewer_panel
    two, three = _View("layout-2d-stand-in"), _View("layout-3d-stand-in")
    monkeypatch.setattr(panel, "viewer2D", two)
    monkeypatch.setattr(panel, "viewer3D", three)
    connector = watch_window.connector
    before = _jobs_listeners(connector)
    viewer = make_viewer(tmp_path)

    def end(view, status="failed", **kwargs) -> None:
        connector.calculation_jobs.finished.emit(
            _job_result(connector, view, status, **kwargs)
        )
        pump(0.02)

    return SimpleNamespace(
        viewer=viewer,
        connector=connector,
        panel=panel,
        two=two,
        three=three,
        end=end,
        before=before,
    )


@pytest.mark.parametrize("name", ["two", "three"])
def test_a_drawing_is_asked_for_again_after_the_signal(redraws, pump, name):
    view = getattr(redraws, name)
    redraws.connector.calculation_jobs.finished.emit(
        _job_result(redraws.connector, view)
    )
    assert view.asked == 0  # never inside Optiland's own signal
    pump(0.05)
    assert view.asked == 1
    other = redraws.three if view is redraws.two else redraws.two
    assert other.asked == 0


@pytest.mark.parametrize(
    "change",
    [
        {"infrastructure": False},
        {"status": "cancelled"},
        {"status": "succeeded"},
        {"target": "analysis-spot"},
    ],
    ids=["a failed calculation", "cancelled", "succeeded", "another target"],
)
def test_what_is_no_broken_process_is_left_alone(redraws, change):
    redraws.end(redraws.two, **change)
    assert (redraws.two.asked, redraws.three.asked) == (0, 0)


def test_three_requests_for_one_state_of_the_lens(redraws):
    two = redraws.two
    for _ in range(4):
        redraws.end(two)
    assert two.asked == 3
    for _ in range(4):
        redraws.end(two, revision=1)  # another lens: three again
    assert two.asked == 6
    redraws.end(two, "succeeded", revision=1, infrastructure=False)
    for _ in range(4):
        redraws.end(two, revision=1)  # the same lens, drawn once since
    assert two.asked == 9


def test_each_view_has_its_own_count(redraws):
    two, three = redraws.two, redraws.three
    for _ in range(3):
        redraws.end(two)
    for _ in range(4):
        redraws.end(three)
    assert (two.asked, three.asked) == (3, 3)
    redraws.end(three, "succeeded", infrastructure=False)
    redraws.end(two)
    redraws.end(three)
    assert (two.asked, three.asked) == (3, 4)


def test_a_hidden_view_is_not_asked_and_not_counted(redraws, pump):
    two = redraws.two
    two.visible = True
    redraws.connector.calculation_jobs.finished.emit(
        _job_result(redraws.connector, two)
    )
    two.visible = False  # hidden before the timer runs
    pump(0.05)
    for _ in range(4):
        redraws.end(two)
    assert two.asked == 0
    two.visible = True
    for _ in range(4):
        redraws.end(two)
    assert two.asked == 3


def test_shutdown_takes_the_listener_back(redraws, pump):
    """Mutations: connected twice; not disconnected at shutdown."""
    connector = redraws.connector
    # three of ours: this one, the configurations' panel, and a failed opening
    assert _jobs_listeners(connector) == redraws.before + 3
    redraws.end(redraws.two)
    assert redraws.two.asked == 1
    connector.calculation_jobs.finished.emit(_job_result(connector, redraws.two))
    redraws.viewer.shutdown()  # with a request already queued
    assert _jobs_listeners(connector) == redraws.before
    pump(0.05)
    assert redraws.two.asked == 1


@pytest.mark.parametrize("step", ["_startup_blocker", "_write_port_file"])
def test_an_aborted_start_leaves_no_listener(tmp_path, watch_window, monkeypatch, step):
    def fail(*_args):
        raise OSError("not today")

    owner = viewer_module if step == "_startup_blocker" else viewer_module.WatchViewer
    monkeypatch.setattr(owner, step, fail)
    before = _jobs_listeners(watch_window.connector)
    with pytest.raises(OSError, match="not today"):
        viewer_module.WatchViewer(tmp_path, watch_window.connector, watch_window)
    assert _jobs_listeners(watch_window.connector) == before


@pytest.mark.parametrize("three", [None, SimpleNamespace()], ids=["none", "no job"])
def test_the_2d_view_is_asked_without_a_3d_one(redraws, monkeypatch, pump, three):
    monkeypatch.setattr(redraws.panel, "viewer3D", three)
    # called directly: what it raises would be lost inside the signal
    redraws.viewer._on_drawing_ended(_job_result(redraws.connector, redraws.two))
    pump(0.05)
    assert redraws.two.asked == 1


def test_a_window_without_layout_views_is_passed_over(redraws, monkeypatch, pump):
    result = _job_result(redraws.connector, redraws.two)
    redraws.viewer._on_drawing_ended(result)
    # gone before the timer runs: each view is looked up at that moment
    monkeypatch.setattr(redraws.viewer._window.panel_manager, "viewer_panel", None)
    pump(0.05)
    redraws.viewer._on_drawing_ended(result)
    pump(0.05)
    assert redraws.two.asked == 0


def test_a_connector_without_calculation_jobs_is_taken(tmp_path, watch_window):
    connector = SimpleNamespace(get_optic=lambda: None)
    viewer = viewer_module.WatchViewer(tmp_path, connector, watch_window)
    viewer.shutdown()
    assert not (tmp_path / PORT_FILE_NAME).exists()


def test_the_dock_says_nothing_about_the_retries(redraws):
    labels = redraws.viewer.dock.findChildren(QLabel)
    before = [(label.text(), label.isHidden()) for label in labels]
    for _ in range(4):
        redraws.end(redraws.two)
    assert redraws.two.asked == 3
    assert [(label.text(), label.isHidden()) for label in labels] == before


# A process of its own: one application, one window, and a calculation process
# that ends at once the first time it is started.
_LATE_WORKER = """
import pathlib, runpy, sys
marker = pathlib.Path(sys.argv.pop(1))
if not marker.exists():
    marker.write_text("ended once")
    sys.exit(1)
runpy.run_module(
    "optiland_gui.services.calculation_worker", run_name="__main__", alter_sys=True
)
"""
_REAL_WINDOW = """
import gc, json, os, sys, time
gc.disable()
tests, root, worker, marker = sys.argv[1:]
sys.path.insert(0, tests)
from isolate import isolate_settings
isolate_settings()
from PySide6.QtWidgets import QApplication
app = QApplication([])
from optiland.samples.objectives import CookeTriplet
from optiland_gui.main_window import MainWindow
from optivibe_optiland.viewer import WatchViewer

def until(ready, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end and not ready():
        app.processEvents()
        time.sleep(0.01)
    return ready()

window = MainWindow()
window.panel_manager.activate_workspace("design")
jobs = window.connector.calculation_jobs
jobs._command = [sys.executable, "-u", worker, marker]
view = window.panel_manager.viewer_panel.viewer2D
seen = []

def note(result):
    if result.request.target == view.layout_job.target:
        seen.append({
            "status": result.status,
            "infrastructure": result.infrastructure_error,
            "document": repr(result.request.document),
        })

jobs.finished.connect(note)
viewer = WatchViewer(root, window.connector, window)
window.connector.load_optic_from_object(CookeTriplet())
window.show()
until(lambda: any(r["status"] == "succeeded" for r in seen), 80)
drawn = len(view.ax.patches) + len(view.ax.lines)
print("SAW " + json.dumps({"results": seen, "drawn": drawn}), flush=True)
viewer.shutdown()
stopped = []
jobs.stopped.connect(lambda: stopped.append(1))
jobs.shutdown()
print("STOPPED " + str(until(lambda: stopped, 20)), flush=True)
os._exit(0)
"""


def test_a_real_window_draws_after_a_process_that_ended(tmp_path):
    worker, script = tmp_path / "worker.py", tmp_path / "window.py"
    worker.write_text(_LATE_WORKER, encoding="utf-8")
    script.write_text(_REAL_WINDOW, encoding="utf-8")
    root = tmp_path / "root"
    root.mkdir()
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "MPLBACKEND": "Agg"}
    here = str(Path(__file__).parent)
    done = subprocess.run(
        [
            sys.executable,
            str(script),
            here,
            str(root),
            str(worker),
            str(tmp_path / "ended"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        check=False,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("SAW ")]
    assert lines, done.stderr[-2000:]
    saw = json.loads(lines[0][4:])
    results = saw["results"]
    broken = [r for r in results if r["status"] == "failed" and r["infrastructure"]]
    drawn = [r for r in results if r["status"] == "succeeded"]
    assert broken and drawn, results
    assert drawn[0]["document"] == broken[0]["document"]
    assert results.index(broken[0]) < results.index(drawn[0])
    assert saw["drawn"] > 0
    assert "STOPPED [1]" in done.stdout, done.stdout[-500:]
