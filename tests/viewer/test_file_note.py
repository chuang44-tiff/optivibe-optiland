"""What the window says of a file whose configurations it does not take.

The notes of :mod:`optivibe_optiland.multiconfig`, and when the watch window
shows them: the panel's line and Optiland's toasts.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("PySide6")

from optiland.fileio.optiland_handler import OptilandEncoder  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402
from optiland_gui.services.file_operations import LoadOperation  # noqa: E402
from optiland_gui.services.job_records import JobRequest, JobResult  # noqa: E402
from optiland_gui.widgets import toast as toast_module  # noqa: E402
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtGui import Qt as QtGuiQt  # noqa: E402
from PySide6.QtGui import QTextDocument  # noqa: E402
from PySide6.QtWidgets import QGraphicsOpacityEffect  # noqa: E402

from optivibe_optiland import viewer as viewer_module  # noqa: E402
from optivibe_optiland.multiconfig import (  # noqa: E402
    ConfigurationTable,
    opened_note,
    zoom_file_note,
)
from optivibe_optiland.session import DesignSession  # noqa: E402
from test_viewer_mcp import shown_window  # noqa: E402, F401

pytestmark = pytest.mark.usefixtures("numpy_entry")

TIMEOUT = 20.0
OPEN_TIMEOUT = 90.0
ONE = "One configuration."
FOUR = (
    "Opened from a file with 4 configurations; the window shows only one of "
    "them. Saving over that file deletes the others."
)
TABLE = (
    "Opened from a file with Optiland's own table of configurations, which "
    "this window does not read. Saving over that file deletes that table."
)
ADVICE = " Use Save As with another name."
NO_GUI = object()


def _theirs(entries=4) -> dict:
    """Optiland's own section of a lens file."""
    return {"schema": 1, "configurations": [{}] * entries}


def _gui(**sections) -> dict:
    return {"schema": 1, **sections}


def _gaps() -> tuple[float, float]:
    lens = CookeTriplet()
    return float(lens.surfaces[2].thickness), float(lens.surfaces[4].thickness)


def _ours() -> dict:
    """Our table of two configurations, fitting the sample lens."""
    a, b = _gaps()
    return {
        "schema": 1,
        "names": ["wide", "tele"],
        "surfaces": [2, 4],
        "gaps": [[a, b], [a + 1.0, b]],
        "active": 0,
        "fits": True,
    }


def _write(folder, gui=NO_GUI, name="theirs.json"):
    data = CookeTriplet().to_dict()
    if gui is not NO_GUI:
        data["gui"] = gui
    path = folder / name
    path.write_text(json.dumps(data, cls=OptilandEncoder), encoding="utf-8")
    return path


def _zoom_file(folder, name="zoom.json", positions=4):
    """A zoom of the sample lens, as our ``save_lens`` writes it."""
    # a root of its own: a session in the viewer's root shows it its lenses
    folder = folder / "zoomed"
    folder.mkdir()
    _write(folder, name="start.json")
    session = DesignSession(folder)
    handle = session.load_lens(path="start.json")["handle"]
    a, b = _gaps()
    rows = [
        {"name": f"p{i}", "gaps": {"2": a + i, "4": b + i}} for i in range(positions)
    ]
    session.set_zoom(handle, rows)
    session.save_lens(handle, name)
    return folder / name


def _unreadable(folder) -> list:
    text = folder / "text.json"
    text.write_text("{ no json", encoding="utf-8")
    listed = folder / "list.json"
    listed.write_text('["gui", "configurations", "optivibe_zoom"]', encoding="utf-8")
    bytes_ = folder / "bytes.json"
    bytes_.write_bytes(b"\xff\xfe\x00{")
    deep = folder / "deep.json"
    deep.write_text("[" * 100_000, encoding="utf-8")
    return [text, listed, bytes_, deep, folder / "missing.json", folder]


# -- the notes ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("gui", "note"),
    [
        (_gui(configurations=_theirs()), FOUR),
        (_gui(configurations=_theirs(2)), FOUR.replace("4", "2")),
        (_gui(configurations=_theirs(1)), TABLE),
        (_gui(configurations={"schema": 1, "other": 7}), TABLE),
        (_gui(configurations={"schema": 1, "configurations": 7}), TABLE),
        (_gui(configurations=_theirs(), multi_configuration=_ours()), TABLE),
        (_gui(configurations=_theirs(), multi_configuration=None), FOUR),
        (_gui(configurations=_theirs(), multi_configuration=[1]), FOUR),
        (_gui(configurations=_theirs(), multi_configuration={"schema": 1}), FOUR),
        (_gui(configurations={}), ""),
        (_gui(configurations={"schema": 1}), ""),
        (_gui(configurations=[1]), ""),
        (_gui(configurations=None), ""),
        (_gui(multi_configuration=_ours()), ""),
        (NO_GUI, ""),
        (None, ""),
        ([1], ""),
    ],
)
def test_the_note_of_an_opened_file(tmp_path, gui, note):
    """Mutations: the text whenever the key is there; no check of ``gui``; ours
    asked for by its key only; ours not asked for.
    """
    assert opened_note(str(_write(tmp_path, gui))) == note


def test_no_note_of_an_opened_file_that_cannot_be_read(tmp_path):
    for path in [*_unreadable(tmp_path), _zoom_file(tmp_path)]:
        assert opened_note(str(path)) == "", path


def test_the_note_of_a_zoom_file(tmp_path):
    """Mutations: each of the two keys not asked for; the count from any list."""
    path = _zoom_file(tmp_path)
    start = "zoom.json is a zoom file"
    end = ", and this window cannot open it. Ask the agent to load it."
    assert zoom_file_note(str(path)) == f"{start} with 4 configurations{end}"
    saved = json.loads(path.read_text(encoding="utf-8"))
    mark, entries = saved["optivibe_zoom"], saved["configurations"]
    for data, note in (
        ({**saved, "configurations": entries[:2]}, " with 2 configurations"),
        ({**saved, "configurations": entries[:1]}, ""),
        ({**saved, "configurations": 7}, ""),
        ({**saved, "configurations": {"a": 1, "b": 2}}, ""),
    ):
        path.write_text(json.dumps(data), encoding="utf-8")
        assert zoom_file_note(str(path)) == f"{start}{note}{end}"
    for data in ({"configurations": entries}, {"optivibe_zoom": mark}):
        path.write_text(json.dumps(data), encoding="utf-8")
        assert zoom_file_note(str(path)) == "", list(data)
    theirs = _write(tmp_path, _gui(configurations=_theirs()))
    for path in [theirs, *_unreadable(tmp_path)]:
        assert zoom_file_note(str(path)) == "", path


# -- in the window ------------------------------------------------------------


def _shown(text: str) -> str:
    """What a toast reads that was given ``text``."""
    if not QtGuiQt.mightBeRichText(text):
        return text
    document = QTextDocument()
    document.setHtml(text)
    return document.toPlainText()


def _words(text: str) -> str:
    """:func:`_shown` with its line breaks taken as spaces."""
    return _shown(text).replace("\n", " ")


@pytest.fixture
def no_toasts(watch_window, pump, monkeypatch):
    """The shared window without the toasts of the tests before."""
    # with reduced motion a toast has no opacity, and the checks would say nothing
    monkeypatch.setattr(toast_module, "is_reduce_motion", lambda: False)
    for widget in list(watch_window.toast_manager._stack):
        watch_window.toast_manager._dismiss(widget, animated=False)
    pump()  # Qt deletes them


@pytest.fixture
def rig(tmp_path, make_viewer, watch_window, pump_until, no_toasts, monkeypatch):
    """A viewer on the shared window, and every toast the window is told."""
    connector = watch_window.connector
    toasts = connector.toast_manager
    real = toasts.notify
    said: list[tuple[str, str]] = []

    def notify(message, severity="info", *args, **kwargs):
        said.append((severity, message))
        real(message, severity, *args, **kwargs)

    # a slow machine must not see a toast go away before it has looked at it
    stays = int((OPEN_TIMEOUT + TIMEOUT) * 1000)
    monkeypatch.setattr(toast_module, "_AUTO_DISMISS_MS", stays)
    connector.new_system()

    class Rig:
        def __init__(self) -> None:
            self.connector = connector
            self.said = said
            self.viewer = make_viewer(tmp_path)
            monkeypatch.setattr(toasts, "notify", notify)

        def turn(self) -> None:
            """Wait for what was asked for one turn later."""
            done: list = []
            QTimer.singleShot(0, lambda: done.append(True))
            assert pump_until(lambda: bool(done), TIMEOUT)

        def opaque(self) -> None:
            """Every toast that stays is, once the newest has come in."""
            newest = toasts._stack[-1]

            def of(widget) -> float:
                return widget.graphicsEffect().opacity()

            assert pump_until(lambda: of(newest) == 1.0, TIMEOUT)
            # one that is going away is in the window still, not in the stack
            found = [
                of(widget)
                for widget in toasts._stack
                if isinstance(widget.graphicsEffect(), QGraphicsOpacityEffect)
            ]
            assert len(found) >= 2 and set(found) == {1.0}, found

        def open(self, path) -> None:
            """Open a file as File > Open does, to its end and one turn on."""
            done: list = []

            def completed() -> None:
                done.append(True)

            signal = connector.file_operations.completed
            signal.connect(completed)
            try:
                connector.file_operations.request_load(str(path))
                assert pump_until(lambda: bool(done), OPEN_TIMEOUT)
            finally:
                signal.disconnect(completed)
            self.turn()

        def ours(self) -> list:
            marks = ("Opened from a file", "zoom file")
            read = [(severity, _words(text)) for severity, text in said]
            return [s for s in read if any(mark in s[1] for mark in marks)]

        def line(self) -> str:
            return self.viewer._panel.empty_text

        def gap(self) -> float:
            return float(connector.get_optic().surfaces[2].thickness)

        def edit(self) -> None:
            value = self.gap() + 0.5
            connector.set_surface_data(2, connector.COL_THICKNESS, repr(value))
            assert self.gap() == value

        def undo(self) -> None:
            before = self.gap()
            connector.undo()
            assert self.gap() != before and connector.is_modified()
            self.turn()

        def finished(self, path, status="failed", target="file-open") -> None:
            """Send ``calculation_jobs.finished`` by hand."""
            state = connector.document_state
            operation = LoadOperation("x", str(path), "optiland", state.edit_token)
            request = JobRequest(
                -1, state.token, target, 0, "", None, {}, context=operation
            )
            connector.calculation_jobs.finished.emit(
                JobResult(request, status, error="by hand")
            )

    return Rig()


def test_a_file_with_optilands_table_is_said_once(
    rig,
    shown_window,  # noqa: F811
    tmp_path,
):
    """Mutations: no toast; no line; no breaks; the note in the slot; the older
    toasts left as they are.
    """
    path = _write(tmp_path, _gui(configurations=_theirs()))
    before = path.read_bytes()
    rig.open(path)
    assert rig.ours() == [("warning", FOUR + ADVICE)]
    severity, message = rig.said[-1]
    assert (severity, _words(message)) == ("warning", FOUR + ADVICE)
    assert max(map(len, _shown(message).split("\n"))) <= 30
    assert any(text.startswith("Opened \u2014") for _, text in rig.said[:-1])
    assert rig.line() == FOUR
    assert path.read_bytes() == before
    rig.opaque()


def test_the_line_is_there_after_a_table_of_ours(rig, tmp_path):
    rig.connector.load_optic_from_object(CookeTriplet())
    a, b = _gaps()
    table = ConfigurationTable(("wide", "tele"), (2, 4), ((a, b), (a + 1.0, b)))
    rig.viewer._panel.set_table(table)
    rig.open(_write(tmp_path, _gui(configurations=_theirs())))
    assert rig.viewer._panel.table() is None
    assert rig.line() == FOUR


def test_an_undo_brings_the_line_back_without_a_toast(rig, tmp_path):
    """Mutations: ``is_modified`` not asked; asked in the slot."""
    path = _write(tmp_path, _gui(configurations=_theirs()))
    original = path.read_bytes()
    rig.open(path)
    rig.edit()
    rig.undo()
    assert rig.ours() == [("warning", FOUR + ADVICE)]
    assert rig.line() == FOUR

    rig.open(path)
    rig.edit()
    rig.connector.save_optic_to_file(str(path))
    assert not rig.connector.is_modified()
    path.write_bytes(original)
    rig.said.clear()
    rig.undo()
    assert rig.ours() == []
    assert rig.line() == FOUR


def test_an_undo_after_a_save_over_the_file_says_nothing(rig, tmp_path):
    """Mutation: the note kept from the opening."""
    path = _write(tmp_path, _gui(configurations=_theirs()))
    rig.open(path)
    rig.connector.save_optic_to_file(str(path))
    assert opened_note(str(path)) == ""
    rig.said.clear()
    rig.edit()
    rig.undo()
    assert rig.ours() == []
    assert rig.line() == ONE


def test_beside_a_table_of_ours_optilands_is_said(rig, tmp_path):
    both = _gui(configurations=_theirs(), multi_configuration=_ours())
    rig.open(_write(tmp_path, both))
    assert rig.viewer._panel.table().names == ("wide", "tele")
    assert rig.ours() == [("warning", TABLE + ADVICE)]
    rig.said.clear()
    rig.open(_write(tmp_path, _gui(multi_configuration=_ours()), "ours.json"))
    assert rig.viewer._panel.table().names == ("wide", "tele")
    assert [severity for severity, _ in rig.said] == ["info"]  # Optiland's


def test_a_lens_without_a_path_is_not_asked_about(rig, tmp_path, monkeypatch):
    """Mutation: the last path remembered."""
    rig.open(_write(tmp_path, _gui(configurations=_theirs())))
    asked: list = []

    def counted(path):
        asked.append(path)
        return opened_note(path)

    monkeypatch.setattr(viewer_module, "opened_note", counted)
    rig.said.clear()
    rig.connector.load_optic_from_object(CookeTriplet())
    rig.turn()
    assert asked == [] and rig.ours() == []
    assert rig.line() == ONE
    plain = _write(tmp_path, name="plain.json")
    rig.said.clear()
    rig.open(plain)
    assert asked == [str(plain)]
    assert [severity for severity, _ in rig.said] == ["info"]  # Optiland's
    assert rig.line() == ONE


def test_a_plain_file_after_one_with_optilands_table(rig, tmp_path):
    """Mutation: the line emptied only when there is no path."""
    rig.open(_write(tmp_path, _gui(configurations=_theirs())))
    assert rig.line() == FOUR
    rig.said.clear()
    rig.open(_write(tmp_path, name="plain.json"))
    assert [severity for severity, _ in rig.said] == ["info"]  # Optiland's
    assert rig.line() == ONE


def test_a_zoom_file_that_does_not_open_is_named(
    rig,
    shown_window,  # noqa: F811
    tmp_path,
):
    """Mutations: ``literal_text`` left out; no slot."""
    rig.open(_write(tmp_path, _gui(configurations=_theirs())))
    name = "a&lt;b.json"
    path = _zoom_file(tmp_path, name)
    optic, current = rig.connector.get_optic(), rig.connector.get_current_filepath()
    rig.said.clear()
    rig.open(path)
    assert len(rig.said) > 1
    severity, message = rig.said[-1]
    assert severity == "error"
    assert rig.ours() == [(severity, _words(message))]
    assert _words(message) == (
        f"{name} is a zoom file with 4 configurations, and this window cannot "
        "open it. Ask the agent to load it."
    )
    assert max(map(len, _shown(message).split("\n"))) <= 30
    rig.opaque()  # Optiland's own, with the traceback, too
    assert rig.connector.get_optic() is optic
    assert rig.connector.get_current_filepath() == current
    assert rig.line() == FOUR

    broken = tmp_path / "broken.json"
    broken.write_text("{ no json", encoding="utf-8")
    rig.said.clear()
    rig.open(broken)
    assert [severity for severity, _ in rig.said] == ["error"]
    assert rig.ours() == []


def test_a_long_name_is_broken_and_reads_whole(rig, tmp_path):
    """Mutation: ``break_long_words=False``."""
    name = "a_zoom_lens_with_a_rather_long_name.json"
    rig.finished(_zoom_file(tmp_path, name))
    ((_, message),) = rig.said
    lines = _shown(message).split("\n")
    assert max(map(len, lines)) <= 30
    assert name in "".join(lines)


@pytest.mark.parametrize(
    ("status", "target"),
    [("cancelled", "file-open"), ("succeeded", "file-open"), ("failed", "other")],
)
def test_only_a_failed_opening_names_a_zoom_file(rig, tmp_path, status, target):
    """Mutations: each of the two conditions left out."""
    path = _zoom_file(tmp_path)
    rig.finished(path, status, target)
    rig.turn()
    assert rig.ours() == []
    rig.finished(path)  # the signal sent by hand does arrive
    rig.turn()
    assert [severity for severity, _ in rig.ours()] == ["error"]


def test_a_viewer_taken_down_says_nothing(rig, tmp_path, monkeypatch):
    """Mutations: the connection not in ``_zoom_links``; ``_shutdown_done`` not
    asked.
    """
    theirs = _write(tmp_path, _gui(configurations=_theirs()))
    zoom = _zoom_file(tmp_path)
    asked: list = []
    for name in ("opened_note", "zoom_file_note"):
        monkeypatch.setattr(viewer_module, name, lambda p: asked.append(p) or "")
    rig.viewer.shutdown()
    rig.open(zoom)
    rig.open(theirs)
    rig.viewer._note_file()  # one that waited for its turn
    assert asked == [] and rig.ours() == []


def test_a_refusal_of_the_switch_leaves_the_other_toast_to_be_seen(
    rig,
    shown_window,  # noqa: F811
):
    """Mutation: ``_toast_refusal`` past the shared method."""
    rig.connector.toast_manager.notify("another", "error")
    reason = "A reason longer than one line of a toast, <b>as it is</b>."
    rig.viewer._toast_refusal(reason)
    severity, message = rig.said[-1]
    assert (severity, _shown(message)) == ("info", reason)
    rig.opaque()


def test_with_reduced_motion_a_toast_of_ours_goes_out(
    rig,
    shown_window,  # noqa: F811
    monkeypatch,
):
    """Mutation: the ``isinstance`` question in ``_toast`` left out."""
    monkeypatch.setattr(toast_module, "is_reduce_motion", lambda: True)
    toasts = rig.connector.toast_manager
    toasts.notify("another", "error")
    rig.viewer._toast_refusal("ours")
    assert len(toasts._stack) == 2
    for widget in toasts._stack:
        assert widget.isVisible()
        assert not isinstance(widget.graphicsEffect(), QGraphicsOpacityEffect)
