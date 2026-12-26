"""``open_viewer`` opens the real window, in a process of its own, offscreen.

The child is the viewer's ``main`` behind ``isolate_settings``, so that it
never writes the person's settings. It and every process it started are ended
after the test.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("mcp")

from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

TIMEOUT = 120.0
CHILD = textwrap.dedent(
    """
    import sys

    sys.path.insert(0, sys.argv[1])
    from isolate import isolate_settings

    isolate_settings()
    from optivibe_optiland import viewer

    sys.exit(viewer.main(["--root", sys.argv[2]]))
    """
)


def _prescription(session, handle) -> list:
    """The radius, thickness and glass of every surface, as text."""
    return [
        json.dumps(
            [
                row.get("geometry", {}).get("radius"),
                row.get("thickness"),
                row.get("material_post"),
            ]
        )
        for row in session.describe_lens(handle)["surface_group"]["surfaces"]
    ]


def _end_tree(process) -> None:
    """End the child and every process it started."""
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            capture_output=True,
            check=False,
        )
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    process.wait(30)


def test_the_tool_opens_the_window_and_it_holds_the_lens(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    for name in ("TMPDIR", "TEMP", "TMP"):  # the child's settings folder
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setattr(session_module, "VIEWER_START_TIMEOUT", TIMEOUT)
    root = tmp_path / "root"
    root.mkdir()
    script = tmp_path / "window.py"
    script.write_text(CHILD, encoding="utf-8")
    real = subprocess.Popen
    started = []

    def spy(*args, **kwargs):
        process = real(*args, **kwargs)
        started.append(process)
        return process

    session = DesignSession(root)
    session._viewer_command = lambda: [
        sys.executable,
        str(script),
        str(Path(__file__).parent),
        str(session.root),
    ]
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        wanted = _prescription(session, handle)
        with monkeypatch.context() as patch:
            patch.setattr(session_module.subprocess, "Popen", spy)
            opened = session.open_viewer()
        assert opened == {"connected": True, "started": True}

        deadline = time.monotonic() + TIMEOUT
        while True:  # the window applies the greeting in its own time
            taken = session.get_viewer_lens()
            shown = _prescription(session, taken["handle"])
            if shown == wanted:
                break
            assert time.monotonic() < deadline, f"the window shows {shown}"
            time.sleep(0.2)
    finally:
        session.close()
        for process in started:
            _end_tree(process)
