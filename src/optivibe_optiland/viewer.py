"""The watch viewer: Optiland's own window, reading one agent session live.

``python -m optivibe_optiland.viewer --root DIR`` opens ``optiland_gui``'s
main window as a watch window for the agent session that
:mod:`optivibe_optiland.watch` serves from ``DIR``: the person watches the
lens change while the agent builds or optimises it, and can press the "MCP"
dock's STOP button to end a running ``optimize`` or ``ramp_aperture``.
The person's edits stay in the window until the agent asks for them:
the viewer writes to the socket only the stop request and one
reply to each request. An edit that an agent lens replaces on screen is kept,
in memory, until the agent has taken it. The "MCP" dock, a tab behind the
Surface Inspector which the MCP and View menus can show again, also says
whether the viewer is listening, which root and port it serves and since when
an agent has been
connected, and its Listen button turns the
listener (and the port file) off and on.

While ``optimize`` or ``ramp_aperture`` runs, Optiland's own Optimization panel
shows the agent's variables, operands and progress. The person's own
setup is kept, and the dock has a button that brings it back.

The GUI stack is imported lazily: every PySide6 and
``optiland_gui`` import lives inside :func:`_load_gui`, so importing this
module never needs the optional ``optiland[gui]`` extra — and neither does
importing ``server``, ``session`` or ``watch``, which never import this
module at all. The wire format, the port-file checks and the ``hello`` are
the ones :mod:`optivibe_optiland.watch` defines; this half reuses its
constants rather than copying numbers.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import math
import os
import re
import secrets
import socket
import stat
import sys
import tempfile
import textwrap
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import optiland.backend as be

from optivibe_optiland import main_thread_gc, watch
from optivibe_optiland._compat import json_safe
from optivibe_optiland.design.links import (
    gaps_from_positions,
    lens_from_data,
    name_ideal_lenses,
)
from optivibe_optiland.design.result import numpy_backend
from optivibe_optiland.multiconfig import (
    ConfigurationTable,
    opened_note,
    zoom_file_note,
)
from optivibe_optiland.viewer_dock import TabbedDock, join_design_workspace

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from optiland.optic import Optic
    from optiland_gui.main_window import MainWindow
    from optiland_gui.optiland_connector import OptilandConnector
    from PySide6.QtCore import QTimer
    from PySide6.QtNetwork import QTcpServer, QTcpSocket
    from PySide6.QtWidgets import QDockWidget

    from optivibe_optiland.multiconfig_panel import MultiConfigurationPanel
    from optivibe_optiland.multiconfig_switch import ConfigurationSwitch

__all__ = ["WatchViewer", "ViewerRefused", "main"]

# What the window says it is, what the dock promises about edits, and what
# the dock says when a lens update could not be shown.
WINDOW_TITLE = "Optiland — watching agent"
WATCH_ONLY_NOTE = "Your edits stay here until you ask the agent to pick them up."
# Shown while replaced edits are kept, and added once the oldest has gone.
KEPT_NOTE = (
    "Your edits were replaced on screen. They are kept: ask the agent to pick them up."
)
DROPPED_NOTE = " The oldest was dropped: at most 8 are kept."
MAX_KEPT = 8
BAD_LENS_NOTE = "bad lens update"
#: Said when the lens of a run is not shown, so that the person's changes stay.
RUN_LENS_NOTE = (
    "The agent's run uses its own lens, without the changes you made on screen."
)
_ANOTHER_NAME = " Use Save As with another name."
# Optiland cuts a longer text of a toast unless it comes broken into lines
_TOAST_LINE_CHARS = 30
PLAIN_NOTE = (
    "The agent now shows a plain lens, not the zoom from before, so there is no "
    "table. Ask it for the zoom to get the table back."
)
# What the dock says about the Optimization panel's setup.
SETUP_NOTHING = "Optimization panel: nothing from the agent yet"
SETUP_AGENTS = "Optimization panel: the agent's setup."
SETUP_DEFAULT_MERIT = (
    " The default merit is part of this run and has no row there, so Run would"
    " not repeat it."
)
SETUP_NOT_KEPT = " The result was not kept."
SETUP_ZOOM = (
    "Optimization panel: follows the agent's run on the zoom. Its tables are left"
    " as they are; they cannot hold a value per configuration."
)
SETUP_ONLY_AGENT = (
    " It uses {}, which only the agent can evaluate: the panel shows Error there,"
    " and Run would fail."
)
# An operand's type is wire text: shown only when it reads as a name.
_OPERAND_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,39}")
_NAMES_SHOWN = 3
SETUP_YOURS = "Optimization panel: your setup."
SETUP_ASKED = (
    "Optimization panel: set up by the agent, nothing has run. Look at the rows,"
    " then press Run."
)
SETUP_ALL_WAVELENGTHS = (
    " Some rows use all wavelengths together, and the panel runs one wavelength per"
    " row. To optimize here, ask the agent to set the panel up for you."
)
BAD_SETUP_NOTE = "viewer: the agent's optimizer setup could not be shown"
# What the dock says about the person's tolerancing setup. The first names
# the count of the lens that took the setup out, so a later lens cannot date it.
TOLERANCE_TAKEN_OUT = (
    "Tolerancing: your setup was made for {} surfaces, so it was taken out when"
    " the lens got {}. It is kept: use the button below."
)
TOLERANCE_YOURS = "Tolerancing: your setup."
# The parts of a tolerancing setup that name surfaces; the rest are settings.
_TOLERANCE_LISTS = ("rows", "criteria", "compensators")
# The viewer's own bounds: a pending
# connection has 2 s to greet itself and no more than the link's own 4 KiB
# line budget to do it in — a real hello is far smaller, so a connection
# that fills 4 KiB before its hello line terminates is not this protocol.
# One inbound line may not exceed 16 MiB; the line cap is the viewer's:
# unlike the link's 4 KiB inbound cap, the viewer must be able to take a
# whole lens in one line. Applies coalesce to one per 0.25 s, trailing-edge.
# One readyRead turn reads at most 1 MiB in 64 KiB slices and
# dispatches at most 64 whole lines before handing the event loop back.
HELLO_TIMEOUT_MS = 2000
APPLY_INTERVAL_MS = 250
MAX_VIEWER_LINE_BYTES = 16 * 1024 * 1024
HELLO_MAX_BYTES = 4096
_SOCKET_READ_BUFFER_BYTES = 1 << 20
_READ_CHUNK_BYTES = 64 * 1024
_READ_BUDGET_BYTES = 1 << 20
_LINE_BATCH = 64
# The dock never quotes an agent-supplied string longer than this, and only
# ever as plain text.
MAX_DOCK_TEXT_CHARS = 120
# A zoom said to have more positions than this is not believed.
_MAX_ZOOM_POSITIONS = 1000
# What the dock tells the person about STOP while no run is running.
STOP_HINT = "STOP is available while optimize or ramp_aperture runs"
# The line the viewer sends when STOP is pressed. Its only other lines are the
# replies to the agent's requests.
STOP_LINE = b'{"cmd": "stop"}\n'
# On Windows a link reader (or Defender, or the search indexer) can hold
# the port file open for a moment; the publish and the quit unlink retry for
# about a second before giving up rather than failing the viewer over a
# transient lock.
_FILE_RETRIES = 20
_FILE_RETRY_WAIT = 0.05
# The "no optic is waiting" mark. A ``lens`` or ``step`` event may offer
# any JSON value as its ``optic`` — even none at all — and each of those
# must reach ``from_dict``, because the dock note may appear
# only for an exception from ``from_dict``/``load``; "nothing pending"
# therefore needs its own object, not ``None``.
_NO_PENDING = object()
_MAX_ZOOM_NAME = 32  # the session's own limit for a position's name
_MAX_TYPE = 200  # characters of a variable's or an operand's type in a setup
_QUOTED = 40  # characters of a request a refusal of it quotes at most
# The keys of a variable that the Optimization panel takes.
_VARIABLE_KEYS = frozenset(
    {"type", "surface_number", "coeff_number", "min_val", "max_val"}
)
_GAP_TOLERANCE = 1e-9  # mm between a lens's thickness and a table's
_AGENT_LINE = "lens from the agent: "


def _load_gui() -> SimpleNamespace | None:
    """Import the optional GUI stack; ``None`` when the extra is absent.

    Every PySide6 and ``optiland_gui`` import in this module happens inside
    this function, so importing the module works with or without
    ``optiland[gui]`` and the decision of what to do about its absence is
    left to :func:`main`.

    Returns:
        A namespace of the imported classes and helpers, or ``None`` when
        PySide6 or ``optiland_gui`` cannot be imported.
    """
    try:
        from optiland_gui.main_window import MainWindow
        from optiland_gui.panel_manager import Split, Tabs
        from optiland_gui.run_gui import create_application
        from optiland_gui.services.file_service import json_inf_nan_hook
        from optiland_gui.widgets.custom_dock_widget import CustomDockWidget
        from optiland_gui.widgets.toast import ToastWidget
        from PySide6.QtCore import Qt, QTimer
        from PySide6.QtNetwork import QHostAddress, QTcpServer
        from PySide6.QtWidgets import (
            QApplication,
            QFrame,
            QGraphicsOpacityEffect,
            QLabel,
            QMenuBar,
            QPushButton,
            QScrollArea,
            QVBoxLayout,
            QWidget,
        )

        from optivibe_optiland.equal_sizes import EqualSizes
        from optivibe_optiland.multiconfig_panel import MultiConfigurationPanel
        from optivibe_optiland.multiconfig_switch import (
            ConfigurationSwitch,
            literal_text,
        )
    except ImportError:
        return None
    return SimpleNamespace(
        Qt=Qt,
        QTimer=QTimer,
        QHostAddress=QHostAddress,
        QTcpServer=QTcpServer,
        QApplication=QApplication,
        CustomDockWidget=CustomDockWidget,
        QFrame=QFrame,
        QGraphicsOpacityEffect=QGraphicsOpacityEffect,
        ToastWidget=ToastWidget,
        QLabel=QLabel,
        QMenuBar=QMenuBar,
        QPushButton=QPushButton,
        QScrollArea=QScrollArea,
        QVBoxLayout=QVBoxLayout,
        QWidget=QWidget,
        MainWindow=MainWindow,
        Split=Split,
        Tabs=Tabs,
        create_application=create_application,
        json_inf_nan_hook=json_inf_nan_hook,
        MultiConfigurationPanel=MultiConfigurationPanel,
        ConfigurationSwitch=ConfigurationSwitch,
        literal_text=literal_text,
        EqualSizes=EqualSizes,
    )


def _shown(value: Any) -> str:
    """One agent-supplied dock field as display text.

    The dock quotes what the agent calls its tools, but a field that is
    not a ``str`` (a number, a dict, ``None``) is not a name, and a huge
    one would stretch the dock across the screen. Anything that is not a
    string shows as ``?`` and any string is cut to
    :data:`MAX_DOCK_TEXT_CHARS`; the labels are plain text, so
    what is left is shown verbatim, markup included and rendered as
    nothing.

    Args:
        value: The field exactly as it came off the wire.

    Returns:
        The string, cut to the cap, or ``"?"`` for a non-string.
    """
    if not isinstance(value, str):
        return "?"
    return value[:MAX_DOCK_TEXT_CHARS]


def _zoom_line(zoom: Any) -> str:
    """The dock's line on the zoom position an agent lens is, or ``""``.

    Args:
        zoom: The ``zoom`` field of a ``lens`` event, exactly as it came off the
            wire.

    Returns:
        The line, with the position's name when it has a usable one; ``""``
        when the field does not say which of how many positions the lens is.
    """
    if not isinstance(zoom, dict):
        return ""
    index, positions = zoom.get("index"), zoom.get("positions")
    if not (type(index) is int and type(positions) is int):
        return ""
    if not 0 <= index < positions <= _MAX_ZOOM_POSITIONS:
        return ""
    name = zoom.get("name")
    if isinstance(name, str):
        kept = (" " if c.isspace() else c for c in _shown(name))
        name = " ".join("".join(c for c in kept if c.isprintable()).split())
    if isinstance(name, str) and name:
        where = f"{name} ({index + 1} of {positions})"
    else:
        where = f"{index + 1} of {positions}"
    return f"{_AGENT_LINE}zoom position {where}"


def _event_table(zoom: Any) -> ConfigurationTable | None:
    """The table of positions an agent lens comes with, or None.

    Args:
        zoom: The ``zoom`` field of a ``lens`` event, exactly as it came off the
            wire.

    Returns:
        The table when ``names``, ``surfaces`` and ``gaps`` are lists that make
        one and the event's lens is its first position.
    """
    if not isinstance(zoom, dict):
        return None
    names, surfaces, gaps = (zoom.get(key) for key in ("names", "surfaces", "gaps"))
    index, positions = zoom.get("index"), zoom.get("positions")
    if not all(isinstance(value, list) for value in (names, surfaces, gaps)):
        return None
    if not (type(index) is int and index == 0):
        return None
    if not (type(positions) is int and positions == len(names)):
        return None
    if not all(
        isinstance(name, str) and name.isprintable() and len(name) <= _MAX_ZOOM_NAME
        for name in names
    ):
        return None
    try:  # it refuses whatever is no row of finite numbers
        return ConfigurationTable(names, surfaces, gaps)
    except ValueError:
        return None


def _gaps_of(optic: Optic, surfaces: Sequence[int]) -> list[float]:
    """The thicknesses ``optic`` has at ``surfaces``."""
    return [
        float(np.ravel(be.to_numpy(optic.surfaces[k].thickness))[0]) for k in surfaces
    ]


def _holds(optic: Optic, surfaces: Sequence[int], gaps: Sequence[float]) -> bool:
    """Whether ``optic`` has these thicknesses; a NaN never counts."""
    held = _gaps_of(optic, surfaces)
    return all(abs(a - b) <= _GAP_TOLERANCE for a, b in zip(held, gaps, strict=True))


def _give_gaps(optic: Optic, surfaces: Sequence[int], gaps: Sequence[float]) -> bool:
    """Set the thicknesses as a switch does; whether ``optic`` then holds them.

    A pickup that drives one of them, or a lens that folds, may not.

    Args:
        optic: The lens to change.
        surfaces: The surface numbers.
        gaps: One thickness in mm per surface.
    """
    for surface, gap in zip(surfaces, gaps, strict=True):
        optic.updater.set_thickness(gap, surface)
    optic.updater.update()
    return _holds(optic, surfaces, gaps)


def _finite(value: Any) -> bool:
    """Whether ``value`` is an int or float, not a bool, and finite as a float."""
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an int no float can hold
        return False


def _finite_inside(value: Any) -> bool:
    """Whether every number at any depth of ``value`` is finite."""
    waiting = [value]
    while waiting:  # a loop, not recursion: the wire sets the depth
        item = waiting.pop()
        if isinstance(item, dict):
            waiting.extend(item.values())
        elif isinstance(item, list):
            waiting.extend(item)
        elif type(item) in (int, float) and not _finite(item):
            return False
    return True


def _read_setup(event: dict[str, Any]) -> dict[str, Any] | None:
    """A ``setup`` event as new dicts of checked fields only, None when bad.

    Every field is untrusted: a wrong type would raise later inside the panel's
    own slots.

    Args:
        event: The event as it came off the wire.

    Returns:
        ``variables``, ``operands``, ``start``, ``merit``, ``surfaces``,
        ``default_merit`` (whether there is one) and ``zoom`` (whether the run
        is on a zoom; its variables then have a ``position``), or None.
    """
    zoom = event.get("zoom", False)
    if type(zoom) is not bool:
        return None
    variables, operands = event.get("variables"), event.get("operands")
    if not (
        isinstance(variables, list)
        and 1 <= len(variables) <= 60
        and isinstance(operands, list)
        and len(operands) <= 500
        and type(event.get("surfaces")) is int
    ):
        return None
    rows: dict[str, list] = {"variables": [], "operands": []}
    for key, items, numbers in (
        ("variables", variables, ("min_val", "max_val")),
        ("operands", operands, ("target", "min_val", "max_val", "weight")),
    ):
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("type"), str):
                return None
            if len(item["type"]) > _MAX_TYPE:
                return None
            if not all(_finite(item[name]) for name in numbers if name in item):
                return None
            row = {name: item[name] for name in ("type", *numbers) if name in item}
            if key == "variables":
                for name in ("surface_number", "coeff_number"):
                    if name == "surface_number" or name in item:
                        if type(item.get(name)) is not int:
                            return None
                        row[name] = item[name]
                if zoom and "position" not in item:
                    return None
                position = item.get("position") if zoom else None
                if position is not None:
                    if not (
                        isinstance(position, str)
                        and position.strip()
                        and position.isprintable()
                        and len(position) <= _MAX_ZOOM_NAME
                    ):
                        return None
                    row["position"] = position
            else:
                inputs = item.get("input_data")
                if not isinstance(inputs, dict) or not _finite_inside(inputs):
                    return None
                row["input_data"] = {k: v for k, v in inputs.items() if k != "optic"}
            rows[key].append(row)
    start = event.get("start")
    if not isinstance(start, list) or len(start) != len(variables):
        start = [None] * len(variables)
    merit = event.get("merit")
    return {
        **rows,
        "start": [value if _finite(value) else None for value in start],
        "merit": merit if _finite(merit) else None,
        "surfaces": event["surfaces"],
        "default_merit": isinstance(event.get("default_merit"), dict),
        "zoom": zoom,
    }


def _variable_label(variable: dict[str, Any]) -> str:
    """What the monitor calls a variable, such as ``S3 thickness (tele)``."""
    label = f"S{variable['surface_number']} {variable['type']}"
    if "coeff_number" in variable:
        label += f"[{variable['coeff_number']}]"
    if "position" in variable:
        label += f" ({variable['position']})"
    return label


def _metric_names() -> frozenset[str] | None:
    """The operand names Optiland itself knows, None when they cannot be read.

    The panel's values and its Run come from a separate process that imports
    only Optiland, which knows exactly these names.
    """
    try:
        from optiland.optimization.operand.operand import METRIC_DICT

        return frozenset(METRIC_DICT)
    except Exception:  # noqa: BLE001 - the viewer starts without the sentence
        return None


_METRIC_NAMES = _metric_names()


def _only_agent_note(operands: list[dict[str, Any]]) -> str:
    """The label's sentence on operands the window cannot evaluate, or ``""``.

    Args:
        operands: The operand rows of a setup :func:`_read_setup` checked.
    """
    if _METRIC_NAMES is None:
        return ""
    names = list(
        dict.fromkeys(
            row["type"] if _OPERAND_NAME.fullmatch(row["type"]) else "?"
            for row in operands
            if row["type"] not in _METRIC_NAMES
        )
    )
    if not names:
        return ""
    text = ", ".join(names[:_NAMES_SHOWN])
    if len(names) > _NAMES_SHOWN:
        text += f" and {len(names) - _NAMES_SHOWN} more"
    return SETUP_ONLY_AGENT.format(text)


def _tables(data: dict[str, Any]) -> dict[str, list]:
    """The variables and operands of a captured setup."""
    return {"variables": data["variables"], "operands": data["operands"]}


def _tolerance_lists(data: dict[str, Any]) -> dict[str, list]:
    """The three lists of a captured tolerancing setup."""
    return {name: data[name] for name in _TOLERANCE_LISTS}


def _put_kept(
    kept: list[tuple[dict, int]], setup: dict, count: int, *, front: bool
) -> list[tuple[dict, int]]:
    """``kept`` with ``setup`` in it once, at most :data:`MAX_KEPT` long.

    Args:
        kept: The kept setups, each with the number of surfaces it is for.
        setup: The one to keep.
        count: The number of surfaces it is for.
        front: Whether it goes first, to be brought back next.
    """
    rest = [entry for entry in kept if entry[0] != setup]
    rest.insert(0 if front else len(rest), (setup, count))
    return rest[:MAX_KEPT]


def _made_for_note(count: int, now: int) -> str:
    """The sentence on a setup made for another number of surfaces, or ``""``."""
    if count == now:
        return ""
    return (
        f" Made for {count} surfaces, this lens has {now}: check the surface numbers."
    )


def _positive_zero(value: Any) -> Any:
    """``value`` with every ``-0.0`` inside it written as ``0.0``."""
    if isinstance(value, dict):
        return {key: _positive_zero(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_positive_zero(item) for item in value]
    if isinstance(value, float) and value == 0.0:
        return 0.0
    return value


def _lens_text(optic: Optic) -> str:
    """One canonical text per lens: equal texts mean nothing was edited.

    Args:
        optic: The lens.

    Returns:
        Its ``to_dict`` as strict JSON with sorted keys.
    """
    return json.dumps(
        _positive_zero(json_safe(optic.to_dict())),
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )


def _window_text(lens: Optic, table: dict[str, list] | None) -> str:
    """The text of a lens and its table of positions, as ``_state`` gives it.

    Args:
        lens: The lens; with a table, at its first position.
        table: The ``names``, ``surfaces`` and ``gaps``, or None.

    Returns:
        ``{"optic": ..., "zoom": ...}`` as strict JSON.
    """
    zoom = "null"
    if table is not None:
        zoom = json.dumps(table, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return f'{{"optic":{_lens_text(lens)},"zoom":{zoom}}}'


def _arriving_text(optic: Any, table: ConfigurationTable | None) -> str:
    """The :func:`_window_text` of a lens that came over the wire.

    Args:
        optic: The ``optic`` field of the event.
        table: The positions it is the first of, when it is a zoom.

    Returns:
        The text.

    Raises:
        Exception: What rebuilding or reading the lens raises.
    """
    rows = None
    if table is not None:
        names, surfaces = list(table.names), list(table.surfaces)
        gaps = _positive_zero([list(row) for row in table.gaps])
        rows = {"names": names, "surfaces": surfaces, "gaps": gaps}
    return _window_text(lens_from_data(optic), rows)


def _startup_blocker(root: Path) -> str | None:
    """Why this root refuses a new viewer, or ``None`` when it is free.

    The port file belongs to the viewer that wrote it: a path that exists
    but is a link, a junction, a directory or anything else that is not a
    plain regular file stops the start-up with nothing touched, and a valid
    port file whose port still answers a connect names a live rival.
    Everything else — no file at all, an unreadable or invalid one, a file
    whose port nobody answers — is a stale file waiting to be replaced.

    Args:
        root: The directory the viewer would publish its port file in.

    Returns:
        A one-line message for stderr when starting must be refused, or
        ``None`` when the viewer may go on and write the file.
    """
    path = root / watch.PORT_FILE_NAME
    try:
        info = os.lstat(path)
    except OSError:
        # Missing, or there but un-stat-able (a denied ReadAttributes ACL,
        # say): go on unless it is demonstrably a non-regular file or a live
        # rival, and the viewer replaces the file. Only what the lstat really
        # saw can refuse us.
        return None
    if not stat.S_ISREG(info.st_mode):
        return f"{path} exists and is not a regular file; refusing to touch it"
    # The same validation the agent's own reader applies to this file, with
    # the very lstat identity this function acted on; a file
    # this reader gives up on is a file the viewer will simply replace.
    fields = watch._read_port_file(path, (info.st_mtime_ns, info.st_size, info.st_ino))
    if fields is not None and _port_is_live(fields[0]):
        return f"another viewer is watching this root: {path}"
    return None


def _port_is_live(port: int) -> bool:
    """Whether a connect to the loopback ``port`` is answered within bounds.

    Args:
        port: The port an existing port file named.

    Returns:
        True when something accepts on that port within
        :data:`optivibe_optiland.watch.CONNECT_TIMEOUT` — a live viewer —
        and False when the connect is refused or times out — a stale file.
    """
    try:
        probe = socket.create_connection(
            ("127.0.0.1", port), timeout=watch.CONNECT_TIMEOUT
        )
    except OSError:
        return False
    probe.close()
    return True


class ViewerRefused(RuntimeError):
    """Why this root turned the viewer away between the gate and the file.

    :func:`main` checks the root once before any ``QApplication`` or
    ``MainWindow`` exists; a rival viewer can still start in
    that gap, and a link or a directory can appear at the port-file path.
    :class:`WatchViewer` therefore runs :func:`_startup_blocker` again
    immediately before publishing its own file and raises this so
    :func:`main` prints the message and exits 2.
    """


class WatchViewer:
    """The viewer half of the GUI bridge: one watched root, one agent link.

    The viewer listens on loopback only, publishes
    ``<root>/.optivibe-watch.json`` with a fresh token, accepts at most one
    authenticated agent link plus one connection still to greet itself, and
    shows what that link streams — lens, steps, calls and runs — in the
    shared ``MainWindow`` and its "MCP" dock. The dock's STOP button writes
    one stop line per press; the only other writes are the replies to requests.
    The socket and state logic lives here so tests can drive a viewer
    against one shared ``MainWindow`` with a fake agent.

    A second dock, "Multi-Configuration", is a tab behind the Lens Data
    Editor; it needs the connector's ``gui_state`` and a panel manager with
    that editor, and without them the viewer works without it. There can be
    only one live viewer per window at a time, as the program starts it: a
    second one would register the same dock names and Design workspace, and
    that holds too for one whose start is then refused.

    A :class:`QApplication` must exist before a viewer is built; the Qt
    classes come from :func:`_load_gui`, so building one without the extra
    raises. A program that builds one itself should call
    :func:`~optivibe_optiland.main_thread_gc.switch_off` before its window and
    run a :class:`~optivibe_optiland.main_thread_gc.MainThreadCollector` from a
    timer of its main thread, as :func:`main` does.

    Args:
        root: The session root: the directory this viewer publishes its port
            file in.
        connector: The window's ``OptilandConnector``: the watched lens is
            loaded into it and read back from it.
        window: The ``MainWindow`` this viewer shows: it hosts the dock and
            carries the watching title.
    """

    def __init__(
        self,
        root: str | Path,
        connector: OptilandConnector,
        window: MainWindow,
    ) -> None:
        """Listen on loopback, publish the port file and build the dock.

        Raises:
            RuntimeError: When the GUI extra is missing, when no
                ``QApplication`` exists to own the timers and sockets, or
                when the loopback listen fails.
        """
        gui = _load_gui()
        if gui is None:
            msg = 'the watch viewer needs the GUI extra: pip install "optiland[gui]"'
            raise RuntimeError(msg)
        app = gui.QApplication.instance()
        if app is None:
            msg = "a QApplication must exist before a WatchViewer is built"
            raise RuntimeError(msg)
        self._gui = gui
        self._app = app
        self._root = Path(root)
        self._path = self._root / watch.PORT_FILE_NAME
        self._connector = connector
        self._window = window
        self._token = secrets.token_hex(16)
        self._server: QTcpServer | None = None
        self._port = 0
        self._link: QTcpSocket | None = None
        self._pending: QTcpSocket | None = None
        self._buffers: dict[QTcpSocket, bytearray] = {}
        # bytes of a pending connection already dispatched as whole lines:
        # the hello line must start within :data:`HELLO_MAX_BYTES` of them
        self._consumed: dict[QTcpSocket, int] = {}
        # sockets with a QTimer.singleShot(0, ...) continuation already queued
        self._scheduled: set[QTcpSocket] = set()
        self._dock: QDockWidget | None = None
        self._panel: MultiConfigurationPanel | None = None
        self._panel_tab: TabbedDock | None = None
        self._switch: ConfigurationSwitch | None = None  # in the title bar
        self._equal_sizes: Any = None
        # What touches the lens or the optimizer setup, in arrival order:
        # ("optic", optic, zoom line, table), ("setup", setup),
        # ("request", socket, id, event), ("taken", socket, id, event) and
        # ("closed", socket), which ends that link's hand-over in its turn.
        self._queue: deque[tuple] = deque()
        self._draining = False
        self._drain_scheduled = False
        # The person's edits. ``_base`` is the lens text both sides agree
        # on; ``_kept`` holds replaced edits, newest first; ``_offer`` is the
        # one hand-over not yet confirmed, (socket, id, text, from the window,
        # ``_applies`` then). ``_applies`` counts agent lenses, shown or not.
        self._base: str | None = None
        self._kept: list[str] = []
        self._dropped_kept = False
        self._offer: tuple[QTcpSocket, int, str, bool, int] | None = None
        self._applies = 0
        self._apply_failed = False
        self._arriving_zoom_line = ""  # of the lens being applied
        self._arriving_table: ConfigurationTable | None = None  # likewise
        # The zoom line. ``_agent_line`` is what the agent's lens said of
        # itself while there is no table; ``_zoom_links`` the (signal, slot) to
        # undo.
        self._agent_line = ""
        self._zoom_links: list[tuple[Any, Any]] = []
        self._run_state = "idle"
        # The Optimization panel. While ``_following`` the monitor shows
        # the agent's run; ``_followed`` is (number of variables, start time).
        # ``_agent_setup`` is the tables right after the agent's went in,
        # ``_made_for`` the tables last put in and the number of surfaces they
        # are for, ``_kept_setups`` the replaced ones so paired, newest first.
        self._following = False
        self._followed = (0, 0.0)
        # the setup of the agent's run that is on; the end of a run adds to the
        # note only when its own setup wrote it
        self._run_setup: dict[str, Any] | None = None
        self._agent_setup: dict[str, list] | None = None
        self._made_for: tuple[dict[str, list], int] | None = None
        self._kept_setups: list[tuple[dict[str, list], int]] = []
        # The same two for the person's tolerancing lists; the number is
        # noted when they are brought back.
        self._tolerance_made_for: tuple[dict[str, list], int] | None = None
        self._kept_tolerancing: list[tuple[dict[str, list], int]] = []
        self._own_run_signals: tuple = ()
        # per layout view, the document asked for again and how often
        self._redraws: dict[str, tuple[Any, int]] = {}
        self._shutdown_done = False
        self._listening = True
        self._connected_since = ""
        self._mcp_menu: Any = None
        self._menu_bar: Any = None
        #: Gives Optiland's Design workspace its own descriptions back.
        self._design_specs: Callable[[], None] | None = None
        self._tabbed: TabbedDock | None = None
        self._apply_timer: QTimer | None = None
        self._hello_timer: QTimer | None = None
        failure = self._open_server()
        if failure is not None:
            msg = f"cannot listen on the loopback interface: {failure}"
            raise RuntimeError(msg)
        server = self._server
        # Everything from the connection wiring on is built on
        # top of a live listener; any raise from here re-raises only after
        # _abort_start_up has given the port and the dock back
        try:
            server.newConnection.connect(self._on_new_connection)
            self._apply_timer = gui.QTimer()
            self._apply_timer.setSingleShot(True)
            self._apply_timer.timeout.connect(self._apply_pending)
            self._hello_timer = gui.QTimer()
            self._hello_timer.setSingleShot(True)
            self._hello_timer.timeout.connect(self._on_hello_timeout)
            self._build_dock()
            self._watch_own_runs()
            self._show_link_state()
            window.setWindowTitle(WINDOW_TITLE)
            # The start-up gate ran before this window existed.
            # Whatever the last seconds did to this root — a rival viewer,
            # a link or a directory at the port-file path — is checked
            # again here, immediately before this viewer's own file goes
            # up, and refuses the start-up on the spot.
            blocker = _startup_blocker(self._root)
            if blocker is not None:
                raise ViewerRefused(blocker)
            # only now, so that a refused start never touches the lens or panel
            signal = getattr(connector, "opticLoaded", None)
            if signal is not None:  # first, so that our panels see the gaps
                signal.connect(self._take_gaps)
                self._zoom_links.append((signal, self._take_gaps))
            self._build_configurations()
            self._join_built_docks()
            self._refresh_zoom_line()  # the window may hold a table already
            self._write_port_file()
            # the start-up lens, once the window has had a turn of the loop
            gui.QTimer.singleShot(0, self._dock, self._ensure_base)
        except BaseException:
            # A half-built viewer must not leave a listener on
            # the abandoned port or a stranded dock on the window.
            self._abort_start_up()
            raise
        app.aboutToQuit.connect(self.shutdown)
        jobs = getattr(connector, "calculation_jobs", None)
        if jobs is not None:
            jobs.finished.connect(self._on_drawing_ended)

    # -- what the tests and the window ask ------------------------------------

    @property
    def path(self) -> Path:
        """The port file this viewer published, directly under the root."""
        return self._path

    @property
    def port(self) -> int:
        """The loopback port the server is (or was) listening on."""
        return self._port

    @property
    def token(self) -> str:
        """The 32-hex token only this viewer's own port file carries."""
        return self._token

    @property
    def connected(self) -> bool:
        """Whether an authenticated agent link is open right now."""
        return self._link is not None

    @property
    def run_state(self) -> str:
        """The run's state: ``idle``, ``running``, ``stopping`` or ``checking``."""
        return self._run_state

    @property
    def dock(self) -> QDockWidget:
        """The "MCP" dock this viewer attached to the window."""
        return self._dock

    def _abort_start_up(self) -> None:
        """Undo a half-built viewer: server closed, dock removed.

        :meth:`__init__` calls this when it fails after the listen
        succeeded, so a refused or broken start-up leaves neither a
        listener on the abandoned port nor a stranded dock on the window.
        No port file is touched: this viewer never got to write one, so
        whatever stands at the path is somebody else's.
        """
        self._shutdown_done = True
        self._unwatch_own_runs()
        if self._apply_timer is not None:
            self._apply_timer.stop()
        if self._hello_timer is not None:
            self._hello_timer.stop()
        if self._server is not None:
            self._server.close()
            self._server = None
        self._teardown_dock()

    def shutdown(self) -> None:
        """Stop listening, drop the clients and remove this viewer's file.

        Connected to ``app.aboutToQuit`` when the viewer is built,
        and safe to call directly and to call twice. The port file
        goes only when it still carries this viewer's own token and the
        lstat checks still pass; a timer never fires into a shut-down viewer,
        and here — unlike a plain disconnect — an armed apply is dropped with
        the rest.
        """
        if self._shutdown_done:
            return
        self._shutdown_done = True
        with contextlib.suppress(RuntimeError):
            self._app.aboutToQuit.disconnect(self.shutdown)
        jobs = getattr(self._connector, "calculation_jobs", None)
        if jobs is not None:
            with contextlib.suppress(RuntimeError):
                jobs.finished.disconnect(self._on_drawing_ended)
        self._unwatch_own_runs()
        if self._apply_timer is not None:
            self._apply_timer.stop()
        if self._hello_timer is not None:
            self._hello_timer.stop()
        for sock in (self._link, self._pending):
            if sock is not None:
                self._close_socket(sock)
        self._link = None
        self._pending = None
        self._buffers.clear()
        self._consumed.clear()
        self._scheduled.clear()
        self._queue.clear()
        self._offer = None
        if self._server is not None:
            self._server.close()
            self._server = None
        self._remove_port_file()
        self._teardown_dock()

    # -- a drawing that was not finished ---------------------------------------

    def _on_drawing_ended(self, result: Any) -> None:
        """Ask again, later, for a layout drawing whose process did not finish.

        A process that did not start in time, or that ended before its drawing
        was done, leaves the view empty; the drawing is asked for again.
        """
        for name in ("viewer2D", "viewer3D"):
            job = self._layout_view(name)[1]
            if job is None or job.target != result.request.target:
                continue
            if result.status == "succeeded":
                self._redraws.pop(name, None)
            elif result.status == "failed" and result.infrastructure_error:
                document = result.request.document
                # never a request inside the signal of the job that ended
                self._gui.QTimer.singleShot(
                    0, self._dock, functools.partial(self._ask_again, name, document)
                )

    def _ask_again(self, name: str, document: Any) -> None:
        """Request the drawing of a visible view, three times per document."""
        view, job = self._layout_view(name)
        if self._shutdown_done or job is None or not view.isVisible():
            return  # showing a view asks by itself
        asked_for, count = self._redraws.get(name, (None, 0))
        if asked_for != document:
            count = 0
        if count < 3:
            self._redraws[name] = (document, count + 1)
            job.request()

    def _layout_view(self, name: str) -> tuple[Any, Any]:
        """The window's view ``name`` and its layout job; None for a missing one."""
        view = getattr(self._panel_service("viewer_panel"), name, None)
        return view, getattr(view, "layout_job", None)

    # -- the Listen toggle -------------------------------------------------------

    def _open_server(self) -> str | None:
        """Listen on loopback port 0 and remember the server and its port.

        Returns:
            ``None`` on success, or Qt's error text when the listen failed.
        """
        server = self._gui.QTcpServer()
        if not server.listen(self._gui.QHostAddress.SpecialAddress.LocalHost, 0):
            return str(server.errorString())
        self._server = server
        self._port = int(server.serverPort())
        return None

    def _on_listen_clicked(self, checked: bool) -> None:
        """The person pressed Listen: turn the listener on or off."""
        if self._shutdown_done:
            return
        if checked:
            self._start_listening()
        else:
            self._stop_listening()

    def _stop_listening(self) -> None:
        """Listen off: end the link, close the server, remove the port file.

        The authenticated link and any pending connection are closed, the
        server stops, this viewer's own port file goes through the same
        safe path as quit, an undelivered optic is dropped and the run
        state returns to idle (STOP disabled). The window keeps showing the
        last lens.
        """
        if not self._listening:
            return
        self._listening = False
        self._apply_timer.stop()
        self._hello_timer.stop()
        link = self._link
        for sock in (self._link, self._pending):
            if sock is not None:
                self._close_socket(sock)
        self._link = None
        self._pending = None
        self._buffers.clear()
        self._consumed.clear()
        self._scheduled.clear()
        self._forget_queued(link)
        if self._server is not None:
            self._server.close()
            self._server.deleteLater()
            self._server = None
        self._remove_port_file()
        self._set_run_state("idle")
        self.listen_button.setChecked(False)
        self._show_link_state()

    def _start_listening(self) -> None:
        """Listen on: re-check the root, listen again, publish a new token.

        If the root is blocked now (another viewer owns it, or a link or a
        directory sits at the port-file path) the viewer stays off, the
        button unchecks and the blocker message is the status line.
        """
        if self._listening:
            return
        blocker = _startup_blocker(self._root)
        failure = None
        if blocker is None:
            failure = self._open_server()
            if failure is not None:
                blocker = f"cannot listen on the loopback interface: {failure}"
        if blocker is not None:
            self.listen_button.setChecked(False)
            self._show_link_state(blocker)
            return
        self._server.newConnection.connect(self._on_new_connection)
        self._token = secrets.token_hex(16)  # the old token is never reused
        try:
            self._write_port_file()
        except RuntimeError as exc:
            self._server.close()
            self._server.deleteLater()
            self._server = None
            self.listen_button.setChecked(False)
            self._show_link_state(str(exc))
            return
        self._listening = True
        self.listen_button.setChecked(True)
        self._show_link_state()

    def _show_link_state(self, message: str | None = None) -> None:
        """Refresh the dock's status, root and port lines.

        Args:
            message: A blocker text to show instead of the plain state when
                a Listen attempt was refused.
        """
        if message is not None:
            text = message
        elif not self._listening:
            text = "Not listening"
        elif self._link is not None:
            text = f"Agent connected since {self._connected_since}"
        else:
            text = "Waiting for agent..."
        self.connection_label.setText(text)
        self.port_label.setText(f"Port: {self._port if self._listening else '-'}")

    # -- the port file ---------------------------------------------------------

    def _write_port_file(self) -> None:
        """Publish the port file atomically: temp file beside it, then one
        ``os.replace``.

        ``tempfile.mkstemp`` gives the file 0600 on POSIX, so another user
        cannot read the token; the fields are the three the link expects,
        with this viewer's freshly minted token.
        """
        payload = {
            "port": self._port,
            "token": self._token,
            "proto": watch.PROTOCOL,
        }
        self._atomic_replace(self._path, json.dumps(payload))

    def _atomic_replace(self, path: Path, text: str) -> None:
        """Put ``text`` at ``path`` in one step, over a bounded retry.

        Args:
            path: Where the file is to stand when this returns.
            text: The whole content.

        Raises:
            RuntimeError: When the replace kept failing (a Windows lock held
                by a reader that would not let go within the retries).
        """
        last: OSError | None = None
        for _ in range(_FILE_RETRIES):
            temp = None
            try:
                fd, temp = tempfile.mkstemp(dir=str(self._root), suffix=".tmp")
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(text)
                os.replace(temp, path)
                return
            except OSError as exc:
                last = exc
                time.sleep(_FILE_RETRY_WAIT)
            finally:
                if temp is not None:
                    with contextlib.suppress(OSError):
                        os.unlink(temp)
        msg = f"cannot publish {path}: {last}"
        raise RuntimeError(msg)

    def _remove_port_file(self) -> None:
        """Unlink the port file only when it is still this viewer's own.

        The quit path reads the file exactly the way the link reads a port
        file: a fresh ``os.lstat`` judged by the link's own validator
        — regular, never a link, size cap, POSIX owner — and then
        :func:`optivibe_optiland.watch._read_port_file` with that lstat
        identity: opened by descriptor, re-checked by ``fstat`` against the
        identity acted on, hard-capped. That reader answers ``None`` to a
        malformed file and to a transient lock alike, so a ``None`` here
        costs only the same bounded retry the unlink gets — a file that
        will not speak is left, never truncated, and a symlink or directory
        at the path is never touched. The unlink itself happens only for
        a file that still names this viewer's own token.
        """
        for _ in range(_FILE_RETRIES):
            try:
                info = os.lstat(self._path)
            except OSError:
                return
            if not watch.WatchLink._usable(info):
                return
            fields = watch._read_port_file(
                self._path, (info.st_mtime_ns, info.st_size, info.st_ino)
            )
            if fields is None:
                time.sleep(_FILE_RETRY_WAIT)  # locked open, or nonsense
                continue  # bytes: give the file its bounded second
            if fields[1] != self._token:
                return
            try:
                self._path.unlink()
            except FileNotFoundError:
                return
            except OSError:
                time.sleep(_FILE_RETRY_WAIT)
                continue
            return

    # -- the agent link ---------------------------------------------------------

    def _on_new_connection(self) -> None:
        """Take one pending connection; refuse a second of either kind.

        At most one authenticated link and one not-yet-greeted connection
        are ever open: anything newer is closed at once, without
        being read and without disturbing what is already linked.
        """
        if self._shutdown_done or self._server is None:
            return
        while self._server.hasPendingConnections():
            sock = self._server.nextPendingConnection()
            # Cap what Qt will hold unread for us, so a flooding
            # peer costs bounded memory and one turn of the slot takes
            # bounded work — every accepted socket gets the cap, even one
            # we are about to refuse.
            sock.setReadBufferSize(_SOCKET_READ_BUFFER_BYTES)
            if self._link is not None or self._pending is not None:
                self._close_socket(sock)
                continue
            self._pending = sock
            self._buffers[sock] = bytearray()
            self._consumed[sock] = 0
            sock.readyRead.connect(functools.partial(self._on_ready_read, sock))
            sock.disconnected.connect(functools.partial(self._on_disconnected, sock))
            self._hello_timer.start(HELLO_TIMEOUT_MS)
            self._on_ready_read(sock)  # the hello may already have arrived

    def _on_ready_read(self, sock: QTcpSocket) -> None:
        """Take what arrived on one socket and dispatch the whole lines.

        One turn of this slot takes bounded work and bounded memory:
        it dispatches at most :data:`_LINE_BATCH` whole
        lines in a cursor scan that deletes the consumed prefix once
        after the loop — partitioning the buffer per line made every line
        pay for copying everything behind it — and it reads slices of at
        most :data:`_READ_CHUNK_BYTES` up to :data:`_READ_BUDGET_BYTES`
        per call. Whatever is left over, whole lines queued or bytes
        still in Qt's capped buffer, is carried to the next turn of the
        event loop by :meth:`_continue_later`, because Qt does not wake a
        socket again for data it has already buffered.

        Args:
            sock: The socket that woke, or a continuation's. A socket this
                viewer has already forgotten is left alone; the guards are
                pure Python, so they never touch a possibly-deleted C++
                peer and a stale continuation is a safe no-op.
        """
        if self._shutdown_done:
            return
        if sock is not self._link and sock is not self._pending:
            return
        self._scheduled.discard(sock)
        buffer = self._buffers.setdefault(sock, bytearray())
        count, ended = self._dispatch_lines(sock, buffer)
        if ended:
            return  # a line, or a bound, ended this client
        if count >= _LINE_BATCH and buffer.find(b"\n") >= 0:
            self._continue_later(sock)  # more lines wait for the next turn
            return
        dropped, stalled = self._read_slices(sock, buffer)
        if dropped:
            return  # over a bound; the client has been dropped
        if sock is not self._link and sock is not self._pending:
            return  # a hello promoted, or a refusal ended, this client
        # a stall (Qt says bytes are there but read() gives nothing) waits
        # for the next real wake-up instead of spinning continuations
        if buffer.find(b"\n") >= 0 or (not stalled and int(sock.bytesAvailable()) > 0):
            self._continue_later(sock)

    def _read_slices(self, sock: QTcpSocket, buffer: bytearray) -> tuple[bool, bool]:
        """Append what the socket holds, in bounded slices.

        Args:
            sock: The socket to drain, up to :data:`_READ_BUDGET_BYTES`
                this call; the rest waits in Qt's capped buffer.
            buffer: This socket's line buffer, grown in place.

        Returns:
            ``(dropped, stalled)`` — ``dropped`` is True when a bound was
            passed and the client was removed: an unterminated line past
            :data:`MAX_VIEWER_LINE_BYTES`, or a pending connection holding
            more than :data:`HELLO_MAX_BYTES` of undispatched bytes with no
            hello line terminating inside them. ``stalled`` is True when
            Qt said bytes were there but ``read`` returned nothing: the
            caller must wait for a real wake-up rather than keep polling.
        """
        taken = 0
        while taken < _READ_BUDGET_BYTES:
            available = int(sock.bytesAvailable())
            if available <= 0:
                return False, False
            chunk = sock.read(min(available, _READ_CHUNK_BYTES))
            data = bytes(chunk.data()) if chunk is not None else b""
            if not data:
                return False, True  # EOF or an error: nothing more this turn
            buffer += data
            taken += len(data)
            if sock is self._pending:
                if self._pending_over_budget(sock, buffer):
                    self._drop_client(sock)
                    return True, False
            else:
                # The buffer holds only the unterminated line right now
                # (every whole line ahead of it was dispatched this turn),
                # so this is exactly the moment it grows past the cap.
                tail = len(buffer) - (buffer.rfind(b"\n") + 1)
                if tail > MAX_VIEWER_LINE_BYTES:
                    self._drop_client(sock)
                    return True, False
        return False, False

    def _dispatch_lines(self, sock: QTcpSocket, buffer: bytearray) -> tuple[int, bool]:
        """Dispatch the whole lines at the front of ``buffer``.

        The scan walks an index cursor from newline to newline and
        deletes the consumed prefix once, after the loop. At most
        :data:`_LINE_BATCH` lines go per turn. A pending connection stops
        at the line that authenticates it: from that hello on, the bytes
        belong to the link and its 16 MiB line rule, not to the 4 KiB
        hello budget — and a line starting beyond that budget is a client
        that sent too much before it ever said who it was.

        Args:
            sock: The socket the buffer belongs to.
            buffer: The bytes received on it, whole lines at the front.

        Returns:
            ``(lines, ended)`` — how many lines were dispatched, and
            whether the client is gone (it broke the protocol or its
            hello budget), so the caller must touch nothing further.
        """
        was_pending = sock is self._pending
        base = self._consumed.get(sock, 0)
        # a pending peer's lines must end inside the hello budget; a newline
        # beyond it is not seen, and the budget check below drops the peer
        stop = max(HELLO_MAX_BYTES - base, 0) if was_pending else None
        cursor = 0
        count = 0
        while count < _LINE_BATCH:
            index = buffer.find(b"\n", cursor, stop)
            if index < 0:
                break
            line = bytes(buffer[cursor:index])
            cursor = index + 1
            count += 1
            if len(line) > MAX_VIEWER_LINE_BYTES:
                self._drop_client(sock)  # a line this big is not this protocol
                return count, True
            self._on_line(sock, line)
            if sock is not self._link and sock is not self._pending:
                return count, True  # the line itself ended this client
            if was_pending and sock is self._link:
                break  # the hello authenticated it; the rest waits, link-rule
        del buffer[:cursor]
        if was_pending and sock is self._pending:
            self._consumed[sock] = base + cursor
            if self._pending_over_budget(sock, buffer):
                self._drop_client(sock)
                return count, True
        return count, False

    def _pending_over_budget(self, sock: QTcpSocket, buffer: bytearray) -> bool:
        """Say whether a pending peer can no longer greet within its budget.

        The one rule for the pre-hello budget: a
        pending peer may send at most :data:`HELLO_MAX_BYTES` bytes,
        counted from its first byte through the newline that ends its
        hello line. Exactly that many is accepted, one more is not, and
        any earlier line counts against the same budget. ``buffer`` starts
        at the byte just after what was already consumed.

        Args:
            sock: The pending socket.
            buffer: Its undispatched bytes.

        Returns:
            True when no newline can still end a line inside the budget.
        """
        limit = HELLO_MAX_BYTES - self._consumed.get(sock, 0)
        if limit < 0:
            return True
        return buffer.find(b"\n", 0, limit) < 0 and len(buffer) >= limit

    def _continue_later(self, sock: QTcpSocket) -> None:
        """Finish this socket's queued bytes on the next event loop turn.

        Qt wakes a socket for data as it arrives, not for data a reader
        took and has not finished with, so a slot that leaves work behind
        schedules its own continuation. The flag keeps a fresh
        ``readyRead`` and a running continuation from stacking timers on
        one socket.

        Args:
            sock: The socket with more work queued.
        """
        if sock in self._scheduled:
            return
        self._scheduled.add(sock)
        self._gui.QTimer.singleShot(0, functools.partial(self._on_ready_read, sock))

    def _on_line(self, sock: QTcpSocket, line: bytes) -> None:
        """Parse one line and route it; a broken line is ignored.

        Parsing is Optiland's own convention — the file service's
        ``json_inf_nan_hook`` turns the three float tokens back into floats —
        and a line that is not JSON at all, or JSON too deep to parse, costs
        nothing but the line.

        Args:
            sock: The socket the line arrived on.
            line: The bytes before the newline.
        """
        try:
            event = json.loads(
                line.decode("utf-8"), object_hook=self._gui.json_inf_nan_hook
            )
        except (ValueError, RecursionError):
            return
        if sock is self._pending:
            self._try_hello(sock, event)
            return
        if not isinstance(event, dict):
            return
        kind = event.get("event")
        if kind == "lens":
            self._note_optic(event)
        elif kind == "step":
            self._show_step(event)
            self._follow_step(event)
            self._note_optic(event)
        elif kind == "setup":
            self._note_setup(event)
        elif kind in ("request", "taken"):
            self._note_message(kind, sock, event)
        elif kind == "call":
            self._show_call(event)
        elif kind == "run":
            self._show_run(event)
        elif kind == "stop_ack":
            self._show_stop_ack(event)
        # any other event is unknown and ignored

    def _try_hello(self, sock: QTcpSocket, event: Any) -> None:
        """Judge one line of a pending connection.

        Only a ``hello`` decides anything this early: a ``hello`` naming a
        wrong token or proto ends the connection at once, a good one
        authenticates it. Any other line — an event of another kind, a
        bare JSON value, even garbage already discarded by the parser —
        says nothing about who is dialling, so the connection stays
        pending and the 2 s hello window keeps running: the greeting may
        still come.

        Args:
            sock: The connection still to greet.
            event: One parsed line from it.
        """
        if not isinstance(event, dict) or event.get("event") != "hello":
            return
        token = event.get("token")
        proto = event.get("proto")
        if (
            type(proto) is int
            and proto == watch.PROTOCOL
            and isinstance(token, str)
            # compare_digest demands ASCII for str and the token is
            # whatever the peer typed, so both sides go to bytes first:
            # a non-ASCII token must cost the client its connection,
            # not cost this slot an exception.
            and secrets.compare_digest(
                token.encode("utf-8"), self._token.encode("utf-8")
            )
        ):
            self._hello_timer.stop()
            self._pending = None
            self._consumed.pop(sock, None)  # the 4 KiB budget is spent
            self._link = sock
            self._connected_since = time.strftime("%H:%M:%S")
            self._show_link_state()
        else:
            self._drop_client(sock)

    def _on_hello_timeout(self) -> None:
        """Drop a pending connection that never greeted us."""
        if self._pending is not None:
            self._drop_client(self._pending)

    def _on_disconnected(self, sock: QTcpSocket) -> None:
        """The peer ended a connection: drain it, then forget it.

        A normal parting is not a verdict on work already done: the final
        drain takes whatever whole lines the peer managed to send before it
        died, and an armed apply — the pending optic and its trailing-edge
        timer — survives, so the last lens the agent offered still lands.
        Losing the link does end a stop in progress, because nobody is left
        reporting the run to.

        Args:
            sock: The socket whose peer went away. A socket this viewer
                has already forgotten ends nothing.
        """
        if sock is self._link or sock is self._pending:
            buffer = self._buffers.setdefault(sock, bytearray())
            # Whatever Qt still holds goes through the same bounded,
            # capped read as the live path; a nonsense tail here drops
            # the client exactly as it would have while connected, and
            # what that decision decided is then final.
            dropped, _stalled = self._read_slices(sock, buffer)
            if not dropped:
                for _ in range(_LINE_BATCH):  # a bounded last look
                    count, ended = self._dispatch_lines(sock, buffer)
                    if ended or (count < _LINE_BATCH and buffer.find(b"\n") < 0):
                        break
        self._buffers.pop(sock, None)
        self._consumed.pop(sock, None)
        self._scheduled.discard(sock)
        if sock is self._link:
            self._link = None
            self._end_hand_over(sock)
            self._set_run_state("idle")
            self._show_link_state()
        elif sock is self._pending:
            self._pending = None
            self._hello_timer.stop()
        with contextlib.suppress(RuntimeError):
            sock.deleteLater()

    def _drop_client(self, sock: QTcpSocket) -> None:
        """Close one client for breaking the protocol, with its state.

        A protocol violation forfeits more than a good-bye does: the
        half-received lens goes with the client, because bytes
        from a peer that just spoke nonsense are not worth applying.

        Args:
            sock: The client to end; whichever half of the link it is.
        """
        if sock is self._link:
            self._link = None
            self._apply_timer.stop()
            self._forget_queued(sock)
            self._set_run_state("idle")
            self._show_link_state()
        elif sock is self._pending:
            self._pending = None
            self._hello_timer.stop()
        self._close_socket(sock)

    def _forget_queued(self, sock: QTcpSocket | None) -> None:
        """Drop the waiting lenses and requests, but no ``taken``.

        A ``taken`` that had arrived still counts.

        Args:
            sock: The link that is being ended, ``None`` when there was none.
        """
        self._queue = deque(
            item for item in self._queue if item[0] in ("taken", "closed")
        )
        if sock is not None:
            self._end_hand_over(sock)
        if self._queue:
            self._schedule_drain()

    def _end_hand_over(self, sock: QTcpSocket) -> None:
        """Forget the offer made on ``sock``, after any ``taken`` still queued.

        Its run is forgotten too: no ``end`` of it will come.

        Args:
            sock: The socket that closed.
        """
        self._run_setup = None
        if any(item[0] == "taken" and item[1] is sock for item in self._queue):
            self._queue.append(("closed", sock))
            self._schedule_drain()
        elif self._offer is not None and self._offer[0] is sock:
            self._offer = None

    def _close_socket(self, sock: QTcpSocket) -> None:
        """Shut one socket down without raising, and forget its state."""
        self._buffers.pop(sock, None)
        self._consumed.pop(sock, None)
        self._scheduled.discard(sock)
        for signal in (sock.readyRead, sock.disconnected):
            with contextlib.suppress(RuntimeError):
                signal.disconnect()
        with contextlib.suppress(OSError, RuntimeError):
            sock.abort()
        # The C++ socket stays a child of the server until the event loop
        # honours this; an agent that redials repeatedly must not stack one
        # dead socket per attempt.
        with contextlib.suppress(RuntimeError):
            sock.deleteLater()

    # -- applying what the link streams ----------------------------------------

    @property
    def _pending_optic(self) -> Any:
        """The newest optic still waiting, or the "none is waiting" mark."""
        for item in reversed(self._queue):
            if item[0] == "optic":
                return item[1]
        return _NO_PENDING

    def _note_optic(self, event: dict[str, Any]) -> None:
        """Queue the newest optic and arm the trailing-edge apply timer.

        Args:
            event: A ``lens`` or ``step`` event. Its ``optic`` is the newest
                design the agent has offered; it replaces the last item of the
                queue when that is an optic too, so a burst of steps costs one
                apply, of the newest design. An optic ahead of a
                ``request`` or ``taken`` is never replaced. An ``optic`` that
                is not a dict is kept like any other: the apply is where it
                fails, as an exception from ``from_dict``, so the dock note
                never appears without one.
        """
        zoom = event.get("zoom")  # the zoom position the optic is, if any
        marked = event.get("for_run") is True
        table = _event_table(zoom)
        item = ("optic", event.get("optic"), _zoom_line(zoom), table, marked)
        if self._queue and self._queue[-1][0] == "optic":
            self._queue[-1] = item
        else:
            self._queue.append(item)
        if len(self._queue) > 1:
            self._schedule_drain()
        elif not self._apply_timer.isActive():
            self._apply_timer.start(APPLY_INTERVAL_MS)

    def _note_message(self, kind: str, sock: QTcpSocket, event: dict[str, Any]) -> None:
        """Queue a ``request`` or ``taken`` behind what arrived before it.

        Args:
            kind: ``"request"`` or ``"taken"``.
            sock: The socket the line arrived on.
            event: The event; without an ``int`` id it is ignored.
        """
        number = event.get("id")
        if type(number) is not int:
            return
        self._queue.append((kind, sock, number, event))
        self._schedule_drain()

    def _schedule_drain(self) -> None:
        """Drain the queue on the next turn of the loop, not inside dispatch."""
        if not self._drain_scheduled:
            self._drain_scheduled = True
            self._gui.QTimer.singleShot(0, self._dock, self._drain_now)

    def _drain_now(self) -> None:
        """The zero timer's slot."""
        self._drain_scheduled = False
        self._drain()

    def _apply_pending(self) -> None:
        """The apply timer's slot: take what is waiting."""
        self._drain()

    def _busy(self) -> bool:
        """Whether a dialog or the window's own optimizer holds the lens."""
        return self._modal_open() or (
            self._service() is not None and self._connector.is_optimization_running()
        )

    def _drain(self) -> None:
        """Handle the queue strictly in arrival order.

        While the window is busy every waiting request is answered "busy" at
        once, and optics and a setup wait for the apply timer to try again. An item that
        raises is noted and left behind; while items wait, the apply timer is
        left running.
        """
        if self._shutdown_done or self._draining:
            return
        self._draining = True
        try:
            while self._queue:
                try:
                    busy = self._busy()
                except Exception as exc:  # noqa: BLE001 - try again later
                    self._note_error(exc)
                    break
                if busy:
                    self._refuse_requests()
                    if not self._queue or self._queue[0][0] in ("optic", "setup"):
                        break  # an optic or a setup waits
                item = self._queue.popleft()
                try:
                    self._handle(item)
                except Exception as exc:  # noqa: BLE001 - the rest still counts
                    self._note_error(exc)
        finally:
            self._draining = False
            if not self._queue:
                self._apply_timer.stop()
            elif not self._shutdown_done:
                self._apply_timer.start(APPLY_INTERVAL_MS)  # deferred

    def _handle(self, item: tuple) -> None:
        """Act on one item of the queue."""
        if item[0] == "optic":
            self._apply(*item[1:])
        elif item[0] == "setup":
            self._show_setup(item[1])
        elif item[0] == "request":
            self._answer(*item[1:])
        elif item[0] == "taken":
            self._confirm(item[1], item[2])
        elif self._offer is not None and self._offer[0] is item[1]:
            self._offer = None  # "closed"

    def _note_error(self, exc: Exception) -> None:
        """Say in the dock that something went wrong; never raise."""
        with contextlib.suppress(Exception):
            self.status_label.setText(f"viewer error: {type(exc).__name__}")

    def _apply(
        self,
        optic: Any,
        zoom_line: str = "",
        table: ConfigurationTable | None = None,
        for_run: bool = False,
    ) -> None:
        """Show one agent lens without losing the person's setups over it.

        Args:
            optic: The ``optic`` field as it came off the wire.
            zoom_line: What the dock says once this lens is on screen.
            table: The positions it is the first of, when it is a zoom.
            for_run: Whether it is the lens of a run, which never takes the
                place of the person's changes.
        """
        if for_run and self._leaves_screen(optic, table):
            return
        held = self._hold_setup()
        panels = self._hold_panel_setups()
        self._arriving_zoom_line, self._arriving_table = zoom_line, table
        try:
            self._show_lens(optic)
        finally:
            self._arriving_zoom_line, self._arriving_table = "", None
            self._carry_setup(held)
            self._carry_panel_setups(*panels)

    def _leaves_screen(self, optic: Any, table: ConfigurationTable | None) -> bool:
        """Deal with the lens of a run that is not to be loaded.

        The lens on screen stays when the person has changed it, which the dock
        then says, and when it is the arriving one already.

        Args:
            optic: The ``optic`` field as it came off the wire.
            table: The positions it is the first of, when it is a zoom.

        Returns:
            False when the lens is to be shown as any other: also when either
            lens cannot be read, or no lens is agreed yet.
        """
        self._ensure_base()
        try:
            window = self._state()
            edited = window != self._base
            same = not edited and window == _arriving_text(optic, table)
        except Exception:  # noqa: BLE001 - shown, or missed, as any lens
            return False
        if self._base is None or not (edited or same):
            return False
        if edited:
            self.status_label.setText(RUN_LENS_NOTE)
            self._show_dock()
        elif self._apply_failed or self.status_label.text() == RUN_LENS_NOTE:
            self._apply_failed = False
            self.status_label.setText("")
        return True

    def _show_lens(self, optic: Any) -> None:
        """Show one agent lens, keeping the person's edit it replaces.

        The apply is Optic's own ``from_dict`` into the connector's
        ``load_optic_from_object``; ``set_modified(False)`` and the
        window title follow only once the swap is confirmed,
        because marking a document saved that was never replaced would
        lie to the person. Any exception, and a load that published nothing
        new, leaves the previous lens standing and puts
        :data:`BAD_LENS_NOTE` in the dock. An apply does not need
        the link to still be open: the bytes already made it here, so
        the lens still lands after a normal disconnect.

        With a table (``_arriving_table``) the lens is loaded once, at the
        column that was on screen if the table before had the same names and
        surfaces (:meth:`_place_table`), and the table is set after the load.

        Args:
            optic: The ``optic`` field as it came off the wire.
        """
        previous = before = None
        had_zoom = self._panel is not None and (
            self._panel.table() is not None or self._panel.empty_text == PLAIN_NOTE
        )
        try:
            self._ensure_base()
            previous = self._connector.get_optic()
            if previous is not None:
                before = self._state()
            rebuilt = lens_from_data(optic)
            rebuilt, table, column = self._place_table(rebuilt, self._arriving_table)
            self._connector.load_optic_from_object(rebuilt)
        except Exception:  # noqa: BLE001 - a bad update is a note
            self._apply_missed()
            return
        current = self._connector.get_optic()
        if current is None or current is previous:
            # The load never raises; the swap counts as published only when
            # the connector now holds an optic that is not the one it held
            # before — the very same object, or none at all, says nothing
            # was published (the None/None case, where
            # nothing was published, must not be reported as a clean swap either)
            self._apply_missed()
            return
        self._connector.set_modified(False)  # only now: the swap is a fact
        line = self._arriving_zoom_line
        if table is not None:
            try:
                self._panel.set_table(table, column)
            except Exception:  # noqa: BLE001 - the lens is shown without it
                shown = {"index": column, "name": table.names[column]}
                line = _zoom_line({**shown, "positions": len(table.names)})
        self._show_zoom(line)
        # the agent's plain lens took the place of a zoom: say where it went
        if had_zoom and not line and self._panel.table() is None:
            self._panel.set_empty_text(PLAIN_NOTE)
        self._window.setWindowTitle(WINDOW_TITLE)
        edited = before is not None and before != self._base
        try:
            agreed = self._state()  # read before the old base is replaced
        except Exception:  # noqa: BLE001 - a lens that cannot be read is missed
            self._apply_missed()
        else:
            self.status_label.setText("")
            self._applies += 1
            self._apply_failed = False
            self._base = agreed
        if edited:
            self._keep(before)

    def _place_table(
        self, lens: Optic, table: ConfigurationTable | None
    ) -> tuple[Optic, ConfigurationTable | None, int]:
        """Which lens to load for an arriving one, with what table and column.

        Args:
            lens: The arriving lens, rebuilt.
            table: The table it came with, or None.

        Returns:
            The lens to load, the table that describes it (None when it does
            not, or the window has no panel), and the column it is at: the one
            on screen before, with its new gaps, when the table before fitted
            and had the same names and surfaces and the lens takes them, else
            the first.
        """
        if table is None or self._panel is None:
            return lens, None, 0
        try:
            if table.surfaces[-1] > len(lens.surfaces) - 2 or not _holds(
                lens, table.surfaces, table.gaps[0]
            ):
                return lens, None, 0
        except Exception:  # noqa: BLE001 - a gap that cannot be read
            return lens, None, 0
        state = self._panel.state
        before, column = state.table, state.active
        if (
            before is not None
            and state.fits
            and column
            and (before.names, before.surfaces) == (table.names, table.surfaces)
        ):
            with contextlib.suppress(Exception):
                copy = lens_from_data(lens.to_dict())
                if _give_gaps(copy, table.surfaces, table.gaps[column]):
                    return copy, table, column
        return lens, table, 0

    def _show_zoom(self, line: str) -> None:
        """Take what an agent lens says of itself; a table says it instead."""
        self._agent_line = line
        self._refresh_zoom_line()

    def _refresh_zoom_line(self) -> None:
        """Say which zoom position the lens on screen is; hide an empty line.

        With a table it is the active column, whoever made the table, or
        nothing once the table no longer fits; a table ends the agent's words.
        """
        state = self._panel.state if self._panel is not None else None
        line = self._agent_line
        if state is not None and state.table is not None:
            self._agent_line = line = ""
            if state.fits:
                names = state.table.names
                shown = {"index": state.active, "name": names[state.active]}
                line = _zoom_line({**shown, "positions": len(names)})
                line = line.removeprefix(_AGENT_LINE)
        self.zoom_label.setText(line)
        self.zoom_label.setVisible(bool(line))

    def _take_gaps(self) -> None:
        """Name the ideal lenses of the lens that just came in, and set its gaps."""
        lens = self._connector.get_optic()
        name_ideal_lenses(lens)
        # Older files hold no thickness, and the first edit would close the other
        # gaps. This can go when Optiland's ``Optic.from_dict`` does it. Also: a
        # near object must keep its distance, which Optiland does not see to yet.
        gaps_from_positions(lens)

    def _on_optic_loaded(self) -> None:
        """Another lens: the agent's words are not about it.

        The viewer's own loads come here too; their words are set afterwards.
        """
        self._agent_line = ""
        self._refresh_zoom_line()
        if self._panel is not None:
            self._panel.set_empty_text("")
        if self._connector.get_current_filepath():
            # an undo marks the document as modified only after this signal, and
            # what Optiland says of an opening comes after it too
            self._gui.QTimer.singleShot(0, self._dock, self._note_file)

    def _note_file(self) -> None:
        """Say what the file of the lens on screen holds and the window does not."""
        if self._shutdown_done:
            return
        path = self._connector.get_current_filepath()
        note = opened_note(path) if path else ""
        if not note:
            return
        self._panel.set_empty_text(note)
        # a lens just opened is not modified; after an undo it is
        if not self._connector.is_modified():
            text = textwrap.fill(note + _ANOTHER_NAME, _TOAST_LINE_CHARS)
            self._toast(text, "warning")

    def _on_file_job_ended(self, result: Any) -> None:
        """Name a zoom file that the window could not open."""
        request = result.request
        if request.target != "file-open" or result.status != "failed":
            return
        note = zoom_file_note(request.context.path)
        if note:
            self._toast(textwrap.fill(note, _TOAST_LINE_CHARS), "error")

    def _apply_missed(self) -> None:
        """Note an agent lens that could not be shown."""
        self.status_label.setText(BAD_LENS_NOTE)
        self._applies += 1
        self._apply_failed = True

    # -- the Optimization panel ---------------------------------------------------

    def _service(self) -> Any:
        """Optiland's optimization service, or None on a window without one."""
        return getattr(self._connector, "optimization_service", None)

    def _monitor(self) -> Any:
        """The Optimization panel's run monitor, or None without one."""
        panels = getattr(self._window, "panel_manager", None)
        panel = getattr(panels, "optimization_panel", None)
        return getattr(panel, "monitor", None)

    def _watch_own_runs(self) -> None:
        """Hear when the person's own optimizer takes the monitor."""
        service = self._service()
        if service is not None:
            self._own_run_signals = (service.stateChanged, service.failed)
            for signal in self._own_run_signals:
                signal.connect(self._on_own_run)

    def _unwatch_own_runs(self) -> None:
        """Disconnect what :meth:`_watch_own_runs` connected."""
        for signal in self._own_run_signals:
            with contextlib.suppress(RuntimeError):
                signal.disconnect(self._on_own_run)
        self._own_run_signals = ()

    def _on_own_run(self, *_args: Any) -> None:
        """The monitor shows the person's run now: leave it alone."""
        self._following = False

    def _note_setup(self, event: dict[str, Any]) -> None:
        """Feed the monitor at once and queue the tables behind the lenses.

        Args:
            event: A ``setup`` event. A bad one changes nothing but the note.
        """
        setup = _read_setup(event)
        if setup is None:
            self.status_label.setText(BAD_SETUP_NOTE)
            self._finish_following("stopped")
            return
        self._follow_setup(setup)
        self._run_setup = setup
        self._queue = deque(item for item in self._queue if item[0] != "setup")
        self._queue.append(("setup", setup))
        self._schedule_drain()

    def _follow_setup(self, setup: dict[str, Any]) -> None:
        """Begin the agent's run in the monitor, unless the person's own runs."""
        monitor = self._monitor()
        # a window without the service has no run of its own to ask about
        own = self._service() is not None and self._connector.is_optimization_running()
        if own and setup["zoom"]:
            setup["silent"] = True  # no note on a run the monitor does not show
        if monitor is None or own:
            return
        labels = [_variable_label(variable) for variable in setup["variables"]]
        monitor.begin_run(labels, setup["start"])
        if setup["merit"] is not None:
            monitor.update_progress(
                {"merit": setup["merit"], "evaluations": 0, "elapsed": 0.0}
            )
        self._following = True
        self._followed = (len(labels), time.monotonic())

    def _follow_step(self, event: dict[str, Any]) -> None:
        """Give the monitor what of one step can be shown."""
        monitor = self._monitor()
        if not self._following or monitor is None:
            return
        count, began = self._followed
        details: dict[str, Any] = {"elapsed": time.monotonic() - began}
        merit, evals = event.get("merit"), event.get("evals")
        values = event.get("values")
        if _finite(merit):
            details["merit"] = merit
        if type(evals) is int and 0 <= evals <= 2**53:
            details["evaluations"] = evals
        if (
            isinstance(values, list)
            and len(values) == count
            and all(_finite(value) for value in values)
        ):
            details["variables"] = values
        monitor.update_progress(details)

    def _finish_following(self, status: str, merit: float | None = None) -> None:
        """End the followed run in the monitor, when there is one.

        Args:
            status: ``"finished"`` or ``"stopped"``.
            merit: The final merit, when the run told it.
        """
        if self._following:
            self._following = False
            monitor = self._monitor()
            if monitor is not None:
                monitor.finish(status, merit)

    def _end_followed_run(self, event: dict[str, Any]) -> None:
        """Take a ``run`` end: close the monitor's run, say if it was not kept."""
        merit = event.get("merit")
        cancelled = event.get("stop_reason") == "cancelled"
        self._finish_following(
            "stopped" if cancelled else "finished",
            merit if _finite(merit) else None,
        )
        setup = self._run_setup
        if event.get("kept") is not False or setup is None:
            return
        for item in self._queue:
            if item[0] == "setup":
                item[1]["not_kept"] = True  # said when its tables go in
                return
        if not setup.get("noted"):
            return  # the note on screen is of an earlier run
        text = self.setup_label.text()
        notes = (SETUP_AGENTS, SETUP_ZOOM)
        if text.startswith(notes):
            self.setup_label.setText(text + SETUP_NOT_KEPT)

    def _held(self, data: dict[str, Any]) -> tuple[dict[str, list], bool, int]:
        """What the panel holds: its tables, whether they are the person's, and
        the number of surfaces they are for."""
        tables = _tables(data)
        rows = bool(tables["variables"] or tables["operands"])
        if self._made_for is not None and tables == self._made_for[0]:
            count = self._made_for[1]
        else:
            count = self._connector.get_surface_count()
        return tables, rows and tables != self._agent_setup, count

    def _hold_setup(self) -> tuple | None:
        """The setup as it stands before a lens is loaded."""
        service = self._service()
        if service is None:
            return None
        try:
            data = service.capture()
            before = self._connector.get_surface_count()
            return service, data, *self._held(data), before
        except Exception as exc:  # noqa: BLE001 - the lens still goes in
            self._note_error(exc)
            return None

    def _carry_setup(self, held: tuple | None) -> None:
        """Put the setup back after a load, as far as it still fits the lens.

        With another number of surfaces the surface numbers may mean other
        surfaces: the tables stay empty, and the person's are kept.

        Args:
            held: What :meth:`_hold_setup` returned before the load.
        """
        if held is None:
            return
        service, data, tables, persons, made_for, before = held
        try:
            count = self._connector.get_surface_count()
            if count in (before, made_for):
                service.restore(data)
                return
            if persons:
                self._keep_setup(tables, made_for, front=True)
            service.restore({**data, "variables": [], "operands": []})
            self._agent_setup = self._made_for = None
            if tables["variables"] or tables["operands"]:
                text = f"Optimization panel: emptied, the lens now has {count}"
                kept = " Your setup is kept." if persons else ""
                self.setup_label.setText(f"{text} surfaces.{kept}")
        except Exception as exc:  # noqa: BLE001 - the apply still counts
            self._note_error(exc)

    def _show_setup(self, setup: dict[str, Any]) -> None:
        """Put the agent's setup into the panel, keeping the person's.

        The tables hold one value per variable, so for a run on a zoom they are
        left as they are and only the note says so.

        Args:
            setup: What :func:`_read_setup` returned; with ``asked`` it is that
                of a request, and no run's.
        """
        if setup["zoom"]:
            if not setup.get("silent"):
                text = SETUP_ZOOM + (SETUP_NOT_KEPT if setup.get("not_kept") else "")
                self.setup_label.setText(text)
                setup["noted"] = True
            return
        service = self._service()
        if service is None:
            return
        data = service.capture()
        tables, persons, count = self._held(data)
        categories = service.OPERAND_CATEGORIES.items()
        operands = [
            {
                **row,
                "category": next(
                    (name for name, types in categories if row["type"] in types), ""
                ),
            }
            for row in setup["operands"]
        ]
        only_agent = _only_agent_note(setup["operands"])
        all_wavelengths = any(
            row["input_data"].get("wavelength") == "all" for row in setup["operands"]
        )
        service.restore({**data, "variables": setup["variables"], "operands": operands})
        if persons:
            self._keep_setup(tables, count, front=True)
        self._agent_setup = _tables(service.capture())
        self._made_for = (self._agent_setup, setup["surfaces"])
        if setup.get("asked"):  # nothing has run, and every row is Optiland's
            self.setup_label.setText(SETUP_ASKED)
            return
        text = SETUP_AGENTS
        if setup["default_merit"]:
            text += SETUP_DEFAULT_MERIT
        text += only_agent
        if all_wavelengths:
            text += SETUP_ALL_WAVELENGTHS
        if setup.get("not_kept"):
            text += SETUP_NOT_KEPT
        self.setup_label.setText(text)
        setup["noted"] = True

    def _keep_setup(self, tables: dict[str, list], count: int, *, front: bool) -> None:
        """Keep a replaced setup, once, and show the button that brings it back.

        Args:
            tables: Its variables and operands.
            count: The number of surfaces it is for.
            front: Whether it goes first, to be brought back next.
        """
        self._kept_setups = _put_kept(self._kept_setups, tables, count, front=front)
        self.bring_back_button.setVisible(True)

    def _on_bring_back(self) -> None:
        """The person pressed the button: put the first kept setup back."""
        service = self._service()
        if (
            self._shutdown_done
            or service is None
            or not self._kept_setups
            or self._busy()
        ):
            return
        tables, count = self._kept_setups.pop(0)
        try:
            data = service.capture()
            held, persons, held_count = self._held(data)
            service.restore({**data, **tables})
        except Exception as exc:  # noqa: BLE001 - it stays kept
            self._kept_setups.insert(0, (tables, count))
            self._note_error(exc)
            return
        if persons and held != tables:
            self._keep_setup(held, held_count, front=False)
        self._agent_setup = None
        self._made_for = (_tables(service.capture()), count)
        self.bring_back_button.setVisible(bool(self._kept_setups))
        now = self._connector.get_surface_count()
        self.setup_label.setText(SETUP_YOURS + _made_for_note(count, now))

    # -- the tolerancing and glass setups -----------------------------------------

    def _panel_service(self, name: str) -> Any:
        """A service of the window's panel manager, or None without it."""
        return getattr(getattr(self._window, "panel_manager", None), name, None)

    def _hold_panel_setups(self) -> tuple[list[tuple], list[Exception]]:
        """The tolerancing and glass setups before a lens is loaded.

        Returns:
            What :meth:`_carry_panel_setups` needs: per setup held, how it is
            carried, its service, its data and the number of surfaces; and
            what could not be read, to be said after a lens that is shown.
        """
        held: list[tuple] = []
        errors: list[Exception] = []
        for name, carry in (
            ("tolerancing_service", self._carry_tolerancing),
            ("materials_service", self._carry_materials),
        ):
            try:
                service = self._panel_service(name)
                if service is not None:
                    data = service.capture()
                    before = self._connector.get_surface_count()
                    held.append((carry, service, data, before))
            except Exception as exc:  # noqa: BLE001 - the lens still goes in
                errors.append(exc)
        return held, errors

    def _carry_panel_setups(self, held: list[tuple], errors: list[Exception]) -> None:
        """Carry each held setup that the load changed, each on its own.

        Args:
            held: From :meth:`_hold_panel_setups`.
            errors: From the same.
        """
        if self.status_label.text() != BAD_LENS_NOTE:  # a missed lens says more
            for exc in errors:
                self._note_error(exc)
        for carry, service, data, before in held:
            try:
                if service.capture() != data:
                    carry(service, data, before)
            except Exception as exc:  # noqa: BLE001 - the apply still counts
                self._note_error(exc)

    def _carry_materials(self, service: Any, data: dict, before: int) -> None:
        """Put the glass setup back, without surface numbers on another count.

        Args:
            service: Optiland's materials service.
            data: Its setup before the load.
            before: The number of surfaces before the load.
        """
        if self._connector.get_surface_count() != before:
            finder = {k: v for k, v in data["finder"].items() if k != "surfaces"}
            data = {**data, "vary": {}, "finder": finder}
        service.restore(data)

    def _tolerancing_count(self, lists: dict[str, list], otherwise: int) -> int:
        """The number of surfaces tolerancing lists are for.

        Args:
            lists: The three lists.
            otherwise: The number when they are not as last brought back.
        """
        note = self._tolerance_made_for
        if note is not None and lists == note[0]:
            return note[1]
        return otherwise

    def _carry_tolerancing(self, service: Any, data: dict, before: int) -> None:
        """Put the tolerancing setup back, as far as it still fits the lens.

        With another number of surfaces the three lists stay empty and are
        kept; the settings go back either way.

        Args:
            service: Optiland's tolerancing service.
            data: Its setup before the load.
            before: The number of surfaces before the load.
        """
        lists = _tolerance_lists(data)
        filled = any(lists.values())
        made_for = self._tolerancing_count(lists, before)
        count = self._connector.get_surface_count()
        if count in (before, made_for):
            service.restore(data)
            if filled and count == made_for:
                self.tolerance_label.setVisible(False)
            return
        if filled:
            self._keep_tolerancing(lists, made_for, front=True)
            self.tolerance_label.setText(TOLERANCE_TAKEN_OUT.format(made_for, count))
            self.tolerance_label.setVisible(True)
        self._tolerance_made_for = None
        service.restore({**data, **{name: [] for name in _TOLERANCE_LISTS}})

    def _keep_tolerancing(
        self, lists: dict[str, list], count: int, *, front: bool
    ) -> None:
        """Keep replaced tolerancing lists and show the button for them."""
        self._kept_tolerancing = _put_kept(
            self._kept_tolerancing, lists, count, front=front
        )
        self.bring_back_tolerancing_button.setVisible(True)

    def _on_bring_back_tolerancing(self) -> None:
        """The person pressed the button: put the first kept lists back."""
        service = self._panel_service("tolerancing_service")
        if (
            self._shutdown_done
            or service is None
            or not self._kept_tolerancing
            or self._busy()
        ):
            return
        lists, count = self._kept_tolerancing[0]
        try:
            if service.state == "running":  # a restore would cancel that run
                return
            data = service.capture()
            held = _tolerance_lists(data)
            now = self._connector.get_surface_count()
            held_count = self._tolerancing_count(held, now)
            service.restore({**data, **lists})
        except Exception as exc:  # noqa: BLE001 - it stays first
            self._note_error(exc)
            return
        self._kept_tolerancing.pop(0)
        if any(held.values()) and held != lists:
            self._keep_tolerancing(held, held_count, front=False)
        self.bring_back_tolerancing_button.setVisible(bool(self._kept_tolerancing))
        self.tolerance_label.setText(TOLERANCE_YOURS + _made_for_note(count, now))
        self.tolerance_label.setVisible(True)
        try:  # last: the lists are in, whatever this says
            self._tolerance_made_for = (_tolerance_lists(service.capture()), count)
        except Exception as exc:  # noqa: BLE001
            self._tolerance_made_for = (lists, count)  # what just went in
            self._note_error(exc)

    # -- the person's edits -------------------------------------------------------

    def _state(self) -> str:
        """One canonical text for what the window holds: equal means unedited.

        ``{"optic": ..., "zoom": null or {"names", "surfaces", "gaps"}}``. With
        a table that fits, the gaps on screen are those of the active column,
        and ``optic`` is a copy of the lens at the first one, so that the text
        does not say which column is on screen.

        Returns:
            The text; with no table, or one the lens does not take, ``optic``
            is the lens as it is and ``zoom`` null.

        Raises:
            Exception: What reading the lens raises.
        """
        lens, table = self._connector.get_optic(), None
        with contextlib.suppress(Exception):
            held = self._first_position(lens)
            if held is not None:
                table, lens = held
        return _window_text(lens, table)

    def _first_position(self, lens: Optic) -> tuple[dict[str, list], Optic] | None:
        """The table as it stands and a copy of ``lens`` at its first position.

        Args:
            lens: The lens on screen; it is not changed.

        Returns:
            The table with the gaps on screen in the active column, and the
            copy; None without a table that fits, with a gap on screen that is
            not finite, or when the copy does not hold the first row.
        """
        state = self._panel.state if self._panel is not None else None
        table = state.table if state is not None else None
        if table is None or not state.fits:
            return None
        screen = _gaps_of(lens, table.surfaces)
        if not all(math.isfinite(gap) for gap in screen):
            return None
        rows = [list(row) for row in table.gaps]
        rows[state.active] = screen
        rows = _positive_zero(rows)
        copy = lens_from_data(lens.to_dict())
        if not _give_gaps(copy, table.surfaces, rows[0]):
            return None
        names, surfaces = list(table.names), list(table.surfaces)
        return {"names": names, "surfaces": surfaces, "gaps": rows}, copy

    def _ensure_base(self) -> None:
        """Take the window's lens as the agreed one, when none is agreed yet."""
        if self._base is None and not self._shutdown_done:
            with contextlib.suppress(Exception):
                self._base = self._state()

    def _keep(self, text: str) -> None:
        """Keep a replaced edit, say so and bring the panel to the front."""
        self._kept = [text, *(kept for kept in self._kept if kept != text)]
        if len(self._kept) > MAX_KEPT:
            del self._kept[MAX_KEPT:]
            self._dropped_kept = True
        self._show_kept()
        self._show_dock()

    def _show_kept(self) -> None:
        """Show the note about kept edits while there are any."""
        if not self._kept:
            self._dropped_kept = False
            self.kept_label.setText("")
        else:
            extra = DROPPED_NOTE if self._dropped_kept else ""
            self.kept_label.setText(KEPT_NOTE + extra)
        self.kept_label.setVisible(bool(self._kept))

    def _current(self, sock: QTcpSocket) -> bool:
        """Whether ``sock`` is still the live link of a running viewer."""
        return not self._shutdown_done and sock is self._link

    def _refuse_requests(self) -> None:
        """Answer every waiting request "busy", touching nothing else."""
        waiting = [item for item in self._queue if item[0] == "request"]
        self._queue = deque(item for item in self._queue if item[0] != "request")
        for _, sock, number, _event in waiting:
            try:
                if self._current(sock):
                    reply = {"ok": False, "why": "busy"}
                    sock.write(self._reply_line(number, reply))
            except Exception as exc:  # noqa: BLE001 - the others still get one
                self._note_error(exc)

    @staticmethod
    def _reply_line(number: int, reply: dict[str, Any]) -> bytes:
        """The line that answers request ``number``, newline included."""
        payload = {"cmd": "reply", "id": number, **reply}
        return (json.dumps(payload, allow_nan=False) + "\n").encode("utf-8")

    def _answer(self, sock: QTcpSocket, number: int, event: dict[str, Any]) -> None:
        """Answer one request; any earlier hand-over is forgotten.

        A lens is offered, in this order, as the window's own when it was
        edited, else the newest kept edit, else (unless the last agent lens
        could not be shown) the window's lens as "unchanged". For it the window,
        its undo history and its modified mark are not touched. A ``setup``
        request puts the agent's rows into the Optimization panel instead.

        Args:
            sock: The socket the request arrived on.
            number: The request's id.
            event: The request; its ``what`` is ``"lens"`` or ``"setup"``.
        """
        if not self._current(sock):
            return
        self._offer = None
        reply: dict[str, Any] = {"ok": False, "why": "failed"}
        offered: tuple[str, bool] | None = None
        what = event.get("what")
        if what == "lens":
            with contextlib.suppress(Exception):
                reply, offered = self._choose_lens()
        elif what == "setup":
            with contextlib.suppress(Exception):
                reply = self._take_setup(event)
        line = self._reply_line(number, reply)
        if len(line) - 1 > watch.MAX_LINE_BYTES:
            line, offered = (
                self._reply_line(number, {"ok": False, "why": "failed"}),
                None,
            )
        if not self._current(sock):
            return
        sock.write(line)
        if offered is not None:
            self._offer = (sock, number, *offered, self._applies)

    def _choose_lens(self) -> tuple[dict[str, Any], tuple[str, bool] | None]:
        """The reply to a lens request, and what it hands over.

        Returns:
            The reply's fields, and ``(text, from the window)`` for an edited
            lens, else ``None``.
        """
        self._ensure_base()
        window = self._state()
        text, from_window, source = window, False, "unchanged"
        if window != self._base:
            from_window, source = True, "edited"
        elif self._kept:
            text, source = self._kept[0], "edited"
        elif self._apply_failed:
            return {"ok": False, "why": "failed"}, None
        reply = {
            "ok": True,
            **json.loads(text),  # "optic" and "zoom"
            "source": source,
            "kept_left": sum(kept != text for kept in self._kept),
        }
        return reply, (text, from_window) if source == "edited" else None

    def _take_setup(self, event: dict[str, Any]) -> dict[str, Any]:
        """Put a requested setup into the panel, nothing of the person's lost.

        All is checked before anything changes. The lens is loaded only when it
        is not the one on screen. Nothing is run.

        Args:
            event: A ``request`` for ``"setup"``, with ``optic`` and ``setup``.

        Returns:
            The reply's fields: ``ok``, else ``why`` and, when refused,
            ``reason``.

        Raises:
            Exception: What reading the window or putting the tables in raises.
        """
        service = self._service()
        if service is not None and service.has_candidate:
            return {"ok": False, "why": "pending"}
        self._ensure_base()
        window = self._state()
        if window != self._base or self._kept:
            return {"ok": False, "why": "edited"}
        try:
            setup, lens = self._check_request(event)
        except Exception as exc:  # noqa: BLE001 - the reason goes to the agent
            return {"ok": False, "why": "refused", "reason": str(exc)}
        if f'{{"optic":{lens},"zoom":null}}' != window:
            missed = self._apply_failed, self.status_label.text()
            self._apply(event["optic"])
            if self._apply_failed:
                if self._state() == window:  # as if it had not been tried
                    self._apply_failed = missed[0]
                    self.status_label.setText(missed[1])
                return {"ok": False, "why": "failed"}
        elif self._apply_failed:  # the lens on screen is the agent's after all
            self._apply_failed = False
            self.status_label.setText("")
        self._show_setup({**setup, "asked": True})
        return {"ok": True}

    def _check_request(self, event: dict[str, Any]) -> tuple[dict[str, Any], str]:
        """Read a setup request and see that the panel can take it.

        No ray is traced: the session has checked that the rows have values, and
        reading them here would hold the window for as long as they take.

        Args:
            event: The request; every field is untrusted.

        Returns:
            What :func:`_read_setup` returned, and :func:`_lens_text` of the
            request's lens.

        Raises:
            Exception: Why the panel cannot take it.
        """
        service = self._service()
        if service is None:
            raise ValueError("this window has no optimization service")
        fields = event.get("setup")
        setup = _read_setup(fields) if isinstance(fields, dict) else None
        if setup is None or setup["zoom"]:
            raise ValueError("the setup's fields cannot be used")
        if not setup["operands"]:
            raise ValueError("the setup has no operands")
        for variable in fields["variables"]:
            for key in variable:
                if key not in _VARIABLE_KEYS:
                    raise ValueError(
                        f"a variable has the field {str(key)[:_QUOTED]}, which the "
                        "panel cannot hold"
                    )
        for operand in setup["operands"]:
            for name, value in operand["input_data"].items():
                if isinstance(value, dict | list):
                    raise ValueError(
                        f"the operand input {str(name)[:_QUOTED]} is a list or a dict"
                    )
        if _METRIC_NAMES is None:
            raise ValueError("the window cannot read Optiland's operand names")
        for row in setup["operands"]:
            if row["type"] not in _METRIC_NAMES:
                raise ValueError(f"not an operand of Optiland's: {row['type']}")
        from optiland_gui.services.optimization_jobs import build_problem

        with numpy_backend():
            try:
                lens = lens_from_data(event.get("optic"))
                text = _lens_text(lens)
            except Exception as exc:
                name = type(exc).__name__
                raise ValueError(f"the lens cannot be rebuilt ({name})") from exc
            if setup["surfaces"] != len(lens.surfaces):
                raise ValueError("the surface count does not match the lens")
            try:
                # the lens is not used again: its text is taken already
                problem = build_problem(
                    lens,
                    setup["variables"],
                    setup["operands"],
                    service.OPERAND_METADATA,
                )
                for number, variable in enumerate(problem.variables, 1):
                    if not np.all(np.isfinite(be.to_numpy(variable.value))):
                        raise ValueError(f"value of variable {number} is not finite")
                    low, high = variable.min_val, variable.max_val
                    if low is not None and high is not None and not low < high:
                        raise ValueError(f"bounds of variable {number} are not apart")
            except Exception as exc:
                raise ValueError(f"Optiland cannot build the problem: {exc}") from exc
        return setup, text

    def _confirm(self, sock: QTcpSocket, number: int) -> None:
        """The agent has stored the lens offered under this id.

        Args:
            sock: The socket the ``taken`` arrived on.
            number: Its id.
        """
        if (
            self._offer is None
            or self._offer[0] is not sock
            or self._offer[1] != number
        ):
            return
        _, _, text, from_window, applies = self._offer
        self._offer = None
        self._kept = [kept for kept in self._kept if kept != text]
        if from_window and applies == self._applies:
            self._base = text
            self._apply_failed = False
            self._show_zoom("")  # the agent's lens is now the person's, and plain
        self._show_kept()

    def _modal_open(self) -> bool:
        """Whether a modal dialog currently owns the application."""
        return self._gui.QApplication.activeModalWidget() is not None

    def _show_step(self, event: dict[str, Any]) -> None:
        """Show one optimizer step's iteration and merit.

        ``iter`` must be an ``int`` and ``merit`` an ``int`` or a
        ``float``; anything else — a null, a string, a bool, a missing
        field — shows as ``-``, because the dock quotes numbers, not
        whatever the wire happened to carry.
        """
        iteration = event.get("iter")
        if type(iteration) is int:
            self.iteration_label.setText(f"iteration: {iteration}")
        else:
            self.iteration_label.setText("iteration: -")
        merit = event.get("merit")
        if type(merit) in (int, float):
            self.merit_label.setText(f"merit: {merit}")
        else:
            self.merit_label.setText("merit: -")

    def _show_call(self, event: dict[str, Any]) -> None:
        """Show the last tool and whether it succeeded or which code refused it.

        ``tool`` and ``code`` are shown only as themselves when they
        really are strings; anything else renders as ``?`` and any string
        is cut to :data:`MAX_DOCK_TEXT_CHARS`.
        """
        tool = _shown(event.get("tool"))
        ok = event.get("ok") is True
        code = event.get("code")
        if ok:
            verdict = "ok"
        elif code is None:
            verdict = "refused"
        else:
            verdict = f"refused: {_shown(code)}"
        self.call_label.setText(f"tool: {tool} ({verdict})")

    def _show_run(self, event: dict[str, Any]) -> None:
        """Open or close a run: STOP means something only inside one."""
        state = event.get("state")
        if state == "start":
            self._run_setup = None
            self._set_run_state("running")
        elif state == "check":
            if self._run_state in ("running", "stopping"):
                self._set_run_state("checking")
        elif state == "end":
            self._end_followed_run(event)  # before idle, which means stopped
            self._run_setup = None  # its end is dealt with
            self._set_run_state("idle")

    def _show_stop_ack(self, event: dict[str, Any]) -> None:
        """An ack that nothing is running ends the stopping state at once.

        While the result is checked the ``end`` of the run is still to come.
        """
        if event.get("active") is False and self._run_state != "checking":
            self._set_run_state("idle")

    def _set_run_state(self, state: str) -> None:
        """Move the STOP button through the states.

        The states walk idle / running / stopping / idle, with ``checking``
        before the last once the optimizer has ended; the button is
        enabled only while a run is running and a link is open to ask
        about. While idle the dock also says when STOP will mean something
        again.

        Args:
            state: ``"idle"``, ``"running"``, ``"stopping"`` or ``"checking"``.
        """
        said = state
        if state == "checking":
            said = "checking the lens"
            if self._run_state == "stopping":
                said = f"stopped, {said}"
        self._run_state = state
        if self._equal_sizes is not None:
            self._equal_sizes.set_agent_running(state != "idle")
        self.run_label.setText(f"run: {said}")
        enabled = state == "running" and self._link is not None
        self.stop_button.setEnabled(enabled)
        self.stop_hint_label.setText("" if state != "idle" else STOP_HINT)
        if state == "idle":
            self._finish_following("stopped")  # nobody will end that run

    def _on_stop_clicked(self) -> None:
        """Send the stop line, exactly once per press.

        The button is disabled before the socket is touched, so a second
        press is impossible while the first is still waiting for its run
        to end; a press with no run, or with no link, sends nothing.
        """
        if self._shutdown_done or self._run_state != "running" or self._link is None:
            return
        self._set_run_state("stopping")
        self._link.write(STOP_LINE)

    # -- the MCP dock -----------------------------------------------------------

    def _build_dock(self) -> None:
        """Attach the "MCP" dock: link, STOP, root, port, Listen, call, run.

        The top of the dock shows the connection status and directly under it
        STOP, white on red only while enabled, so it is in sight in a low dock
        too; then the absolute root, the port and a checkable Listen button
        (checked at start). The call, run and step labels come below them. The
        menus of :meth:`_add_menu_entry` show it again. The contents sit in
        a scroll area, so the dock never forces its neighbours to grow. The
        dock is registered with the panel manager, so a workspace switch or
        a pane arrangement places it like Optiland's own panels; the start
        names it in the Design workspace (:meth:`_join_built_docks`).

        The dock says once, in its note label, that edits made here stay here
        until the agent is asked to pick them up, and in
        another while replaced edits are kept; and while no run is running it says
        when STOP will mean something; it starts as a tab behind the
        Surface Inspector (on a window without one: docked right), and it is
        removed again at :meth:`shutdown`. Every label is plain text:
        the agent's own words are quoted verbatim and never
        rendered as markup.
        """
        gui = self._gui
        dock = gui.CustomDockWidget("MCP", self._window)  # Optiland's own title bar
        dock.setObjectName("optivibeAgentDock")
        body = gui.QWidget()
        layout = gui.QVBoxLayout(body)
        self.connection_label = gui.QLabel("")
        self.root_label = gui.QLabel(f"Root: {os.path.abspath(self._root)}")
        self.port_label = gui.QLabel("")
        self.listen_button = gui.QPushButton("Listen")
        self.listen_button.setCheckable(True)
        self.listen_button.setChecked(True)
        self.listen_button.clicked.connect(self._on_listen_clicked)
        self.call_label = gui.QLabel("tool: —")
        self.zoom_label = gui.QLabel("")
        self.zoom_label.setVisible(False)
        self.run_label = gui.QLabel("run: idle")
        self.iteration_label = gui.QLabel("iteration: —")
        self.merit_label = gui.QLabel("merit: —")
        self.status_label = gui.QLabel("")
        self.kept_label = gui.QLabel("")
        self.kept_label.setVisible(False)
        self.setup_label = gui.QLabel(SETUP_NOTHING)
        self.bring_back_button = gui.QPushButton("Bring back my optimizer setup")
        self.bring_back_button.setVisible(False)
        self.bring_back_button.clicked.connect(self._on_bring_back)
        self.tolerance_label = gui.QLabel("")
        self.tolerance_label.setVisible(False)
        self.bring_back_tolerancing_button = gui.QPushButton(
            "Bring back my tolerancing setup"
        )
        self.bring_back_tolerancing_button.setVisible(False)
        self.bring_back_tolerancing_button.clicked.connect(
            self._on_bring_back_tolerancing
        )
        self.note_label = gui.QLabel(WATCH_ONLY_NOTE)
        self.stop_hint_label = gui.QLabel(STOP_HINT)
        self.stop_button = gui.QPushButton("STOP")
        self.stop_button.setEnabled(False)
        # red only while there is a run to stop; disabled keeps the theme's grey
        self.stop_button.setStyleSheet(
            "QPushButton { font-weight: bold; }"
            " QPushButton:enabled { color: white; background: red; }"
        )
        self.stop_button.clicked.connect(self._on_stop_clicked)
        for label in (
            self.connection_label,
            self.root_label,
            self.port_label,
        ):
            label.setTextFormat(gui.Qt.TextFormat.PlainText)
            label.setWordWrap(True)
        # added from top to bottom, so that the tab key follows the order seen
        layout.addWidget(self.connection_label)
        layout.addWidget(self.stop_button)
        layout.addWidget(self.root_label)
        layout.addWidget(self.port_label)
        layout.addWidget(self.listen_button)
        for label in (
            self.call_label,
            self.zoom_label,
            self.run_label,
            self.iteration_label,
            self.merit_label,
            self.status_label,
            self.kept_label,
            self.setup_label,
            self.tolerance_label,
            self.note_label,
            self.stop_hint_label,
        ):
            label.setTextFormat(gui.Qt.TextFormat.PlainText)
            label.setWordWrap(True)
            layout.addWidget(label)
        below = layout.indexOf(self.setup_label) + 1
        layout.insertWidget(below, self.bring_back_button)
        below = layout.indexOf(self.tolerance_label) + 1
        layout.insertWidget(below, self.bring_back_tolerancing_button)
        scroll = gui.QScrollArea(dock)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(gui.QFrame.Shape.NoFrame)
        scroll.setWidget(body)
        body.setAutoFillBackground(False)  # setWidget turned it on; keep the theme's
        dock.setWidget(scroll)
        self._dock = dock
        self._tabbed = TabbedDock(
            gui,
            self._window,
            dock,
            "optivibe_mcp",
            "surface_inspector_dock",
            "Toggle MCP",
            # looked up when called, so the viewer's own names stay in charge
            settle=lambda: self._settle(),
            put_back=lambda host: self._put_back(host),
        )
        self._add_menu_entry()

    @property
    def _watched(self) -> list[tuple[Any, Any]]:
        """The dock's connections to undo, as ``(signal, slot)``."""
        return [] if self._tabbed is None else self._tabbed.watched

    @property
    def _settle_queued(self) -> bool:
        """Whether a look at the dock waits for the event loop."""
        return self._tabbed is not None and self._tabbed.settle_queued

    def _settle(self) -> None:
        """Run :meth:`TabbedDock.settle` for the "MCP" dock."""
        self._tabbed.settle()

    def _put_back(self, host: QDockWidget) -> None:
        """Run :meth:`TabbedDock.put_back` for the "MCP" dock."""
        self._tabbed.put_back(host)

    def _build_configurations(self) -> None:
        """Attach the "Multi-Configuration" dock behind the Lens Data Editor.

        Without ``gui_state`` on the connector, or a panel manager with that
        editor, there is no such dock. The panel is stored before its dock is
        made, so that a failure on the way still takes its hooks back.
        """
        panels = getattr(self._window, "panel_manager", None)
        if (
            getattr(self._connector, "gui_state", None) is None
            or getattr(panels, "lens_editor_dock", None) is None
        ):
            return
        gui = self._gui
        layout_view = getattr(panels, "viewer_panel", None)
        view = getattr(layout_view, "viewer2D", None)
        self._panel = gui.MultiConfigurationPanel(self._connector, view=view)
        # the glasses of a zoom keep one size in that view's drawing
        self._equal_sizes = gui.EqualSizes(self._connector, view, self._panel)
        # the STOP button's line follows table and lens; a failed opening is named
        for signal, slot in (
            (self._panel.tableChanged, self._refresh_zoom_line),
            (self._connector.opticLoaded, self._on_optic_loaded),
            (self._connector.calculation_jobs.finished, self._on_file_job_ended),
        ):
            signal.connect(slot)
            self._zoom_links.append((signal, slot))
        dock = gui.CustomDockWidget("Multi-Configuration", self._window)
        dock.setObjectName("optivibe_multiconfig")
        dock.setWidget(self._panel)
        self._panel_tab = TabbedDock(
            gui,
            self._window,
            dock,
            "optivibe_multiconfig",
            "lens_editor_dock",
            "Toggle Multi-Configuration",
        )
        self._add_switch()

    def _add_switch(self) -> None:
        """Put the configuration switch at the top right of the title bar.

        It stands before the settings button; the file name stays clear of it.
        A window without that title bar has none.
        """
        bar = getattr(self._window, "custom_title_bar_widget", None)
        layout = None if bar is None else bar.layout()
        settings_button = getattr(bar, "settings_button", None)
        if layout is None or settings_button is None:
            return
        at = layout.indexOf(settings_button)
        if at < 0:
            return
        self._switch = self._gui.ConfigurationSwitch(
            self._panel, tell=self._toast_refusal
        )
        layout.insertWidget(at, self._switch)
        self._switch.keep_clear(bar)

    def _toast_refusal(self, reason: str) -> None:
        """Say in Optiland's own toast why a switch was refused."""
        self._toast(reason, "info")

    def _toast(self, text: str, severity: str) -> None:
        """Show ``text``, as it reads, in Optiland's own toast."""
        toasts = getattr(self._connector, "toast_manager", None)
        if toasts is None:
            return
        older = self._window.findChildren(self._gui.ToastWidget)
        toasts.notify(self._gui.literal_text(text), severity)
        # Optiland ends the fading in of a toast when another comes, and one
        # left invisible still takes the clicks
        for toast in older:
            effect = toast.graphicsEffect()
            if isinstance(effect, self._gui.QGraphicsOpacityEffect):
                effect.setOpacity(1.0)

    def _remove_switch(self) -> None:
        """Take the switch out of the title bar again; safe at any point."""
        switch, self._switch = self._switch, None
        if switch is None:
            return
        switch.detach()
        # Qt may have deleted the title bar, and the switch with it
        with contextlib.suppress(RuntimeError):
            parent = switch.parentWidget()
            if parent is not None:  # None when it could not be put in the bar
                parent.layout().removeWidget(switch)
            switch.hide()
            switch.setParent(None)
            switch.deleteLater()

    def _join_built_docks(self) -> None:
        """Name the docks that were built in the Design workspace."""
        panels = getattr(self._window, "panel_manager", None)
        if getattr(panels, "register_dock", None) is None:
            return
        pairs = [("inspector", "optivibe_mcp")]
        if self._panel_tab is not None:
            pairs.append(("lens", "optivibe_multiconfig"))
        self._join_design_workspace(panels, pairs)

    def _join_design_workspace(
        self,
        panels: Any,
        pairs: Sequence[tuple[str, str]] = (("inspector", "optivibe_mcp"),),
    ) -> None:
        """Put docks into the Design workspace, each as a tab of its host.

        Args:
            panels: The window's panel manager.
            pairs: ``(host key, dock key)`` for each dock; the "MCP" dock
                alone if not given.
        """
        self._design_specs = join_design_workspace(self._gui, panels, pairs)

    def _show_dock(self) -> None:
        """Show the dock in front; after shutdown it does nothing."""
        if not self._shutdown_done:
            self._tabbed.show()

    def _add_menu_entry(self) -> None:
        """Add the top-level "&MCP" menu with "Show MCP panel".

        It goes last on the menu bar with the most menus. The View menu's
        "Toggle MCP" is the dock's own (:class:`TabbedDock`).
        """
        bars = [self._window.menuBar(), *self._window.findChildren(self._gui.QMenuBar)]
        self._menu_bar = max(bars, key=lambda bar: len(bar.actions()))
        self._mcp_menu = self._menu_bar.addMenu("&MCP")
        self._mcp_menu.addAction("Show MCP panel", self._show_dock)

    def _teardown_dock(self) -> None:
        """Take the menu, the docks and their places in Design away again.

        It works at any point of a start that failed. The panel takes back
        only the hooks that are still its own.
        """
        self._remove_switch()  # before the panel it follows
        if self._mcp_menu is not None:
            # the menu bar is a child of the title bar Qt may have deleted
            with contextlib.suppress(RuntimeError):
                self._menu_bar.removeAction(self._mcp_menu.menuAction())
                self._mcp_menu.deleteLater()
            self._mcp_menu = None
        for signal, slot in self._zoom_links:
            # the window, and the panel with it, may be gone already
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(slot)
        self._zoom_links = []
        if self._equal_sizes is not None:
            self._equal_sizes.detach()
        if self._panel is not None:
            self._panel.detach()
        for tabbed in (self._tabbed, self._panel_tab):
            if tabbed is not None:
                tabbed.remove()
        if self._design_specs is not None:
            self._design_specs()
            self._design_specs = None


def main(argv: list[str] | None = None) -> int:
    """Run the watch viewer for one agent root.

    Start-up order, all of it before any ``QApplication`` or ``MainWindow``
    exists: a missing extra, a missing or non-directory
    ``--root``, a port-file path that is not a regular file, and a port
    file naming a viewer that still answers, each end the run with a
    message on stderr and exit code 2. Everything else — no file, an
    invalid file, a file whose port nobody answers — may go on; a stale
    file is replaced.

    Args:
        argv: The command-line arguments without the program name; ``None``
            takes ``sys.argv``.

    Returns:
        The process exit code.
    """
    gui = _load_gui()
    if gui is None:
        print(
            'the watch viewer needs the GUI extra: pip install "optiland[gui]"',
            file=sys.stderr,
        )
        return 2
    parser = argparse.ArgumentParser(
        prog="python -m optivibe_optiland.viewer",
        description=(
            "Open Optiland's own window as a watch viewer for the agent session"
            " rooted at DIR. Nothing here changes the agent's lenses; your edits"
            " wait until the agent asks."
        ),
    )
    parser.add_argument(
        "--root",
        metavar="DIR",
        help="the agent's root directory; the viewer's port file lives there",
    )
    args = parser.parse_args(argv)
    root = args.root
    if not root or not os.path.isdir(root):
        print(f"--root must name an existing directory, not {root!r}", file=sys.stderr)
        return 2
    blocker = _startup_blocker(Path(root))
    if blocker is not None:
        print(blocker, file=sys.stderr)
        return 2
    argv_list = [sys.argv[0], *argv] if argv is not None else list(sys.argv)
    main_thread_gc.switch_off()  # before the first window and its threads
    app = gui.create_application(argv_list)
    collector = main_thread_gc.MainThreadCollector()
    timer = gui.QTimer()
    timer.timeout.connect(collector.tick)
    timer.start(main_thread_gc.TICK_MS)
    try:
        window = gui.MainWindow()
        # Optiland starts on its Home page (or where the last session ended), and
        # a person opens this window to watch the lens. Before the viewer is
        # built: a later workspace switch would park the "MCP" dock out of sight.
        panels = getattr(window, "panel_manager", None)
        if panels is not None:
            panels.activate_workspace("design")
        # Shown before the viewer is built, so that the size class of the first
        # show is settled: a change of class makes Optiland save the old class's
        # layout, which must not have the viewer's loose dock in it.
        window.show()
        # the underscore keeps the reference (and its port file) alive for the
        # whole session without reading as an unused local
        try:
            _viewer = WatchViewer(root, window.connector, window)
        except ViewerRefused as exc:
            # The root turned against us while the window was being
            # built — a rival started, or a link or directory appeared at the
            # port-file path. Same verdict as the gate: message, exit 2.
            window.hide()
            print(str(exc), file=sys.stderr)
            return 2
        except BaseException:
            window.hide()  # it was shown for a viewer that does not exist
            raise
        return int(app.exec())
    finally:
        timer.stop()  # collection stays off: the window's threads may live on
        del timer  # before the application goes


if __name__ == "__main__":
    # The window starts Python processes of its own, and the current folder can
    # hold the person's files: none of them is to be imported from there.
    os.environ.setdefault("PYTHONSAFEPATH", "1")
    sys.exit(main())
