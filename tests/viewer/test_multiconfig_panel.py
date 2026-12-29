"""The panel of configurations: what it shows, what a click does, the axes.

Most tests use a connector of their own and a panel without a window. The
marks are measured under the window's theme, and the last tests wait for real
drawings of the 2D layout.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import (  # noqa: E402
    SIGNAL,
    QCoreApplication,
    QEvent,
    QObject,
    QPoint,
    Qt,
)
from PySide6.QtGui import QColor  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QDialog,
    QDialogButtonBox,
    QLabel,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)
from picture import picture  # noqa: E402
from shiboken6 import isValid  # noqa: E402

from optiland.optic import Optic  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402

from optivibe_optiland.multiconfig import (  # noqa: E402
    ConfigurationTable,
    configuration_state,
)
from optivibe_optiland.multiconfig_panel import (  # noqa: E402
    MultiConfigurationPanel,
)

SURFACES = (2, 4)
NAMES = ("wide", "middle", "tele")
TIMEOUT = 60.0


def _gap(connector, surface):
    return float(connector.get_optic().surfaces[surface].thickness)


def _screen(connector):
    return tuple(_gap(connector, k) for k in SURFACES)


def _table(connector, far=4.0):
    a, b = _screen(connector)
    return ConfigurationTable(NAMES, SURFACES, ((a, b), (a + 2, b), (a + far, b + 1)))


def _type_gap(connector, surface, value):
    connector.set_surface_data(surface, connector.COL_THICKNESS, str(value))


def _delete(widget):
    """Delete a widget as ``deleteLater`` does, now."""
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture
def connector(make_connector):
    made = make_connector()
    made.load_optic_from_object(CookeTriplet())
    return made


@pytest.fixture
def panel(connector):
    made = MultiConfigurationPanel(connector)
    made.set_table(_table(connector))
    yield made
    made.detach()


def _line(panel):
    return panel._line.text()


def _heads(panel):
    grid = panel._grid
    return [grid.horizontalHeaderItem(c).text() for c in range(grid.columnCount())]


def _cells(panel):
    grid = panel._grid
    return [
        [grid.item(r, c).text() for c in range(grid.columnCount())]
        for r in range(grid.rowCount())
    ]


def _signals(panel):
    seen = []
    panel.activated.connect(lambda i: seen.append(("activated", i)))
    panel.tableChanged.connect(lambda: seen.append(("changed", panel.active())))
    return seen


def _click(panel, column, *, header, double=False):
    grid = panel._grid
    if header:
        head = grid.horizontalHeader()
        point = QPoint(head.sectionViewportPosition(column) + 8, head.height() // 2)
        target = head.viewport()
    else:
        point = grid.visualRect(grid.model().index(1, column)).center()
        target = grid.viewport()
    QTest.mouseClick(target, Qt.MouseButton.LeftButton, pos=point)
    if double:  # and let go again, or Qt believes the button is still down
        QTest.mouseDClick(target, Qt.MouseButton.LeftButton, pos=point)
        QTest.mouseRelease(target, Qt.MouseButton.LeftButton, pos=point)


# -- what it shows ------------------------------------------------------------


NOTE = "Ask for the zoom to get the table back."


def test_the_empty_text_is_told_once(connector):
    made = MultiConfigurationPanel(connector)
    seen = _signals(made)
    made.set_empty_text("")
    made.set_empty_text("One configuration.")
    assert seen == [] and made.empty_text == _line(made) == "One configuration."
    made.set_empty_text(NOTE)
    assert seen == [("changed", 0)]
    assert made.empty_text == _line(made) == NOTE
    made.set_empty_text(NOTE)
    assert seen == [("changed", 0)]
    made._grid.cellDoubleClicked.emit(0, 0)  # the area of the cells, with none
    assert _line(made) == NOTE
    made.set_empty_text("")
    assert seen == [("changed", 0)] * 2
    assert made.empty_text == _line(made) == "One configuration."
    made.detach()


@pytest.mark.parametrize("by", ["panel", "state"])
def test_a_table_forgets_the_empty_text(connector, by):
    made = MultiConfigurationPanel(connector)
    made.set_empty_text(NOTE)
    table = _table(connector)
    if by == "panel":
        made.set_table(table)
    else:
        configuration_state(connector).set_table(table)
    assert made.empty_text == "One configuration."
    made.clear()
    assert made.empty_text == _line(made) == "One configuration."
    made.detach()


def test_a_panel_with_a_table_keeps_no_empty_text(panel):
    seen = _signals(panel)
    panel.set_empty_text(NOTE)
    assert seen == [] and panel.empty_text == "One configuration."
    assert _line(panel) == "Configuration 1 of 3: wide"
    panel.clear()
    assert panel.empty_text == _line(panel) == "One configuration."


def test_texts_without_and_with_a_table(connector):
    made = MultiConfigurationPanel(connector)
    assert _line(made) == "One configuration."
    assert (made.table(), made.active(), made.fits()) == (None, 0, True)
    assert made._grid.columnCount() == 0
    seen = _signals(made)
    table = _table(connector)
    a, b = _screen(connector)
    made.set_table(table)
    assert seen == [("changed", 0)] and made.table() == table
    assert _heads(made) == ["1 wide", "2 middle", "3 tele"]
    grid = made._grid
    assert [grid.verticalHeaderItem(r).text() for r in range(2)] == [
        "THIC 2",
        "THIC 4",
    ]
    assert _cells(made) == [
        [f"{a:.4f}", f"{a + 2:.4f}", f"{a + 4:.4f}"],
        [f"{b:.4f}", f"{b:.4f}", f"{b + 1:.4f}"],
    ]
    assert _line(made) == "Configuration 1 of 3: wide"
    assert made.activate(1)
    assert made.activate(2)
    assert _line(made) == "Configuration 3 of 3: tele"
    seen.clear()
    made.clear()
    assert seen == [("changed", 0)] and _line(made) == "One configuration."
    assert made._grid.columnCount() == 0


def test_a_table_is_taken_on_another_column(connector):
    made = MultiConfigurationPanel(connector)
    a, b = _screen(connector)
    made.set_table(
        ConfigurationTable(NAMES, SURFACES, ((a + 2, b), (a, b), (a + 4, b + 1))), 1
    )
    assert made.active() == 1
    assert _line(made) == "Configuration 2 of 3: middle"
    made.detach()


def test_the_grid_is_read_only(panel):
    grid = panel._grid
    assert grid.editTriggers() == grid.EditTrigger.NoEditTriggers


def test_an_edit_of_a_gap_is_shown_at_once(connector, panel):
    _type_gap(connector, 2, 9.0)
    assert _cells(panel)[0][0] == "9.0000"
    assert panel.activate(1) and panel.activate(0)
    assert _cells(panel)[0][0] == "9.0000" and _gap(connector, 2) == 9.0


def _marks(made, column):
    """The colors of the head and of a cell in each column, as painted."""
    image = picture(made)
    grid = made._grid
    head = grid.horizontalHeader()
    places = (
        lambda c: head.viewport().mapTo(
            made, QPoint(head.sectionViewportPosition(c) + 5, head.height() // 2)
        ),
        lambda c: grid.viewport().mapTo(
            made, QPoint(grid.columnViewportPosition(c) + 5, 8)
        ),
    )
    return [[image.pixelColor(at(c)).name() for c in column] for at in places]


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_the_active_column_is_marked_under_the_windows_theme(
    watch_window, connector, theme
):
    from optiland_gui.config import THEME_DARK_PATH, THEME_LIGHT_PATH

    watch_window.switch_theme(THEME_DARK_PATH if theme == "dark" else THEME_LIGHT_PATH)
    made = MultiConfigurationPanel(connector, parent=watch_window)
    try:
        made.resize(520, 200)
        made.set_table(_table(connector))
        for active in (1, 2):
            assert made.activate(active)
            for colors in _marks(made, range(3)):
                others = [colors[c] for c in range(3) if c != active]
                assert others[0] == others[1] != colors[active], colors
    finally:
        _delete(made)
        watch_window.switch_theme(THEME_DARK_PATH)


def test_the_mark_follows_a_theme_switched_while_the_panel_is_open(
    watch_window, connector
):
    from optiland_gui.config import THEME_DARK_PATH, THEME_LIGHT_PATH

    watch_window.switch_theme(THEME_DARK_PATH)
    old = MultiConfigurationPanel(connector, parent=watch_window)
    new = None
    try:
        old.resize(520, 200)
        old.set_table(_table(connector), 0)
        assert old.activate(1)
        first = _marks(old, [1])
        watch_window.switch_theme(THEME_LIGHT_PATH)
        # the built-in themes share one highlight color: give this one its own
        watch_window.setStyleSheet(
            watch_window.styleSheet()
            + "QWidget { selection-background-color: #ff0000; }"
        )
        new = MultiConfigurationPanel(connector, parent=watch_window)
        new.resize(520, 200)
        wanted = _marks(new, [1])
        assert wanted != first
        for (name,) in wanted:  # tinted with the red of the new theme
            assert QColor(name).red() > QColor(name).blue() + 40, name
        assert _marks(old, [1]) == wanted
    finally:
        _delete(old)
        if new is not None:
            _delete(new)
        watch_window.switch_theme(THEME_DARK_PATH)
        watch_window.load_stylesheets()


# -- clicks -------------------------------------------------------------------


def test_only_a_double_click_on_a_name_switches(connector, panel):
    panel.resize(520, 200)
    panel.show()
    seen = _signals(panel)
    _click(panel, 2, header=False)
    _click(panel, 2, header=True)
    _click(panel, 2, header=False, double=True)
    assert panel.active() == 0 and seen == []
    for dialog in panel.findChildren(QDialog):  # the cell's own dialog
        dialog.reject()
    _click(panel, 2, header=True, double=True)
    assert panel.active() == 2 and _gap(connector, 2) == panel.table().gaps[2][0]
    assert seen == [("changed", 2), ("activated", 2)]
    seen.clear()
    _click(panel, 2, header=True, double=True)
    assert seen == []
    head = panel._grid.horizontalHeader()
    assert head.toolTip() == "Double-click a column's name to put it on screen."
    panel.hide()


@pytest.mark.focus
def test_the_panel_takes_no_focus(qapp, connector, pump_until):
    holder = QWidget()
    layout = QVBoxLayout(holder)
    edit = QLineEdit()
    made = MultiConfigurationPanel(connector)
    made.set_table(_table(connector))
    layout.addWidget(edit)
    layout.addWidget(made)
    holder.resize(520, 300)
    holder.show()
    holder.activateWindow()
    edit.setFocus()
    assert pump_until(lambda: qapp.focusWidget() is edit)
    _click(made, 1, header=False)
    assert made.active() == 0 and qapp.focusWidget() is edit
    for column in (1, 2):
        _click(made, column, header=True, double=True)
        assert made.active() == column
        assert qapp.focusWidget() is edit
    made.detach()
    holder.hide()


# -- refusals and the line ----------------------------------------------------


def test_an_open_dialog_stops_a_switch_and_only_a_switch(qapp, connector, panel):
    seen = _signals(panel)
    dialog = QDialog()
    dialog.setModal(True)
    dialog.show()
    try:
        assert qapp.activeModalWidget() is dialog
        z = _gap(connector, 2)
        assert panel.activate(1) is False
        assert _line(panel) == "Close the open dialog first."
        assert panel.state.reason == "Close the open dialog first."
        assert panel.active() == 0 and _gap(connector, 2) == z and seen == []
        # the column on screen needs no switch
        assert panel.activate(0) is True
        assert _line(panel) == "Configuration 1 of 3: wide"
        assert panel.activate(True) is False
        assert _line(panel) == "No such configuration."
        # what is no switch keeps its own reason under a dialog
        for index in (3, -1, 1.5):
            assert panel.activate(index) is False
            assert _line(panel) == "No such configuration.", index
        connector.add_surface(3)
        assert panel.activate(1) is False
        assert _line(panel) == "The surfaces have changed; the table no longer fits."
        connector.undo()
        table = panel.table()
        panel.clear()
        assert panel.activate(1) is False
        assert _line(panel) == "One configuration."
        panel.set_table(table)
    finally:
        dialog.close()
    assert panel.activate(1) is True
    assert _line(panel) == "Configuration 2 of 3: middle"


def test_the_usual_line_returns_after_the_next_change(connector, panel, monkeypatch):
    monkeypatch.setattr(connector, "is_optimization_running", lambda: True)
    assert panel.activate(1) is False
    assert _line(panel) == "An optimization is running."
    # an edit that changes no value of the table
    connector.set_surface_data(1, connector.COL_RADIUS, "30.0")
    assert _line(panel) == "Configuration 1 of 3: wide"


def test_a_round_through_the_widget(connector, panel):
    base = connector.get_optic().to_dict()
    rows = panel.table().gaps
    for index in (1, 2, 0):
        assert panel.activate(index)
        wanted = Optic.from_dict(base)
        for surface, gap in zip(SURFACES, rows[index], strict=True):
            wanted.updater.set_thickness(gap, surface)
        wanted.updater.update()
        assert [float(s.geometry.cs.z) for s in connector.get_optic().surfaces] == (
            pytest.approx([float(s.geometry.cs.z) for s in wanted.surfaces])
        )
    assert panel.activate(1)
    _type_gap(connector, 2, 9.0)
    assert _cells(panel)[0][1] == "9.0000"
    connector.undo()
    assert panel.table().gaps == rows and panel.active() == 1
    assert _cells(panel)[0][1] == f"{rows[1][0]:.4f}"
    seen = _signals(panel)
    connector.add_surface(3)
    assert panel.fits() is False and ("changed", 1) in seen
    assert _line(panel) == "The surfaces have changed; the table no longer fits."
    assert _cells(panel)[0][1] != ""
    assert panel.activate(0) is False
    connector.undo()
    assert panel.fits() is True
    assert panel.activate(0)


# -- two panels, and a panel that goes ----------------------------------------


def _hooks(state):
    return state.on_change, state.before_notify, state.on_foreign_change


def test_a_newer_panel_takes_over_and_an_older_detach_leaves_it(connector, panel):
    table = panel.table()
    newer = MultiConfigurationPanel(connector)
    assert newer.state is panel.state and _heads(newer) == _heads(panel)
    hooks = _hooks(newer.state)
    old, new = _signals(panel), _signals(newer)
    panel.detach()
    assert _hooks(newer.state) == hooks and None not in hooks
    assert newer.activate(1)
    assert old == [] and ("activated", 1) in new and newer.table() == table
    newer.detach()
    assert _hooks(newer.state) == (None, None, None)


@pytest.mark.parametrize("how", ["itself", "parent"])
def test_a_deleted_panel_gives_the_hooks_back(connector, how):
    parent = QWidget()
    made = MultiConfigurationPanel(connector, parent=parent)
    state = made.state
    assert None not in _hooks(state)
    _delete(made if how == "itself" else parent)
    assert _hooks(state) == (None, None, None)
    state.set_table(_table(connector))
    assert state.activate(1)


def test_a_deleted_older_panel_leaves_the_newer_ones_hooks(connector):
    older = MultiConfigurationPanel(connector)
    newer = MultiConfigurationPanel(connector)
    hooks = _hooks(newer.state)
    _delete(older)
    assert _hooks(newer.state) == hooks and None not in hooks
    newer.detach()


# -- the view's setting, with a stand-in for the view -------------------------


class _Job:
    target = "layout-2d-stand-in"


class _View:
    """What the panel uses of a layout view."""

    layout_job = _Job()

    def __init__(self):
        self.preserve_zoom = False
        self.visible = True

    def isVisible(self):  # noqa: N802
        return self.visible


def _finish(connector, *, status="succeeded", stale=False, target=None):
    """Say that a drawing has ended, as the window's calculation jobs do."""
    from optiland_gui.services.job_records import JobRequest, JobResult

    token = connector.document_state.token
    if stale:
        token = type(token)(token.document_id, token.revision - 1)
    request = JobRequest(
        job_id=-1,
        document=token,
        target=target or _Job.target,
        generation=0,
        handler="stand-in",
        snapshot=None,
        parameters={},
        context={"key": (token, None, b"")},
    )
    connector.calculation_jobs.finished.emit(JobResult(request, status))


@pytest.fixture
def viewed(connector):
    view = _View()
    made = MultiConfigurationPanel(connector, view)
    made.set_table(_table(connector))
    yield made, view
    made.detach()


def test_the_view_keeps_its_axes_until_the_drawing_has_ended(connector, viewed):
    made, view = viewed
    seen = []
    connector.opticChanged.connect(lambda: seen.append(view.preserve_zoom))
    assert made.activate(1)
    # held before the window is told
    assert seen == [True] and view.preserve_zoom is True
    _finish(connector, target="layout-3d-other")
    _finish(connector, stale=True)
    assert view.preserve_zoom is True
    _finish(connector)
    assert view.preserve_zoom is False


@pytest.mark.parametrize("status", ["failed", "cancelled"])
def test_a_drawing_that_ends_badly_gives_the_setting_back(connector, viewed, status):
    made, view = viewed
    assert made.activate(1)
    _finish(connector, status=status)
    assert view.preserve_zoom is False


def test_two_quick_switches_remember_the_persons_setting(connector, viewed):
    made, view = viewed
    assert made.activate(1) and made.activate(2)
    assert view.preserve_zoom is True
    _finish(connector)
    assert view.preserve_zoom is False


def test_the_persons_true_stays_true(connector, viewed):
    made, view = viewed
    view.preserve_zoom = True
    assert made.activate(1)
    _finish(connector)
    assert view.preserve_zoom is True


def test_a_setting_given_back_is_not_given_back_again(connector, viewed):
    made, view = viewed
    assert made.activate(1)
    _finish(connector)
    # the person's own choice after the switch
    view.preserve_zoom = True
    _type_gap(connector, 2, 9.0)
    assert view.preserve_zoom is True


@pytest.mark.parametrize(
    "change",
    [
        lambda c, p: c.set_surface_data(1, c.COL_RADIUS, "30.0"),
        lambda c, p: c.add_surface(3),
        lambda c, p: c.load_optic_from_object(CookeTriplet()),
        lambda c, p: p.clear(),
        lambda c, p: p.detach(),
        lambda c, p: _delete(p),
    ],
    ids=["edit", "insert", "load", "clear", "detach", "delete"],
)
def test_what_is_no_switch_gives_the_setting_back(connector, viewed, change):
    made, view = viewed
    assert made.activate(1)
    assert view.preserve_zoom is True
    change(connector, made)
    assert view.preserve_zoom is False


def test_a_hidden_view_and_a_failed_switch_are_left_alone(
    connector, viewed, monkeypatch
):
    made, view = viewed
    view.visible = False
    assert made.activate(1)
    assert view.preserve_zoom is False
    view.visible = True

    def update():
        raise ValueError("no update")

    monkeypatch.setattr(connector.get_optic().updater, "update", update)
    assert made.activate(2) is False
    assert view.preserve_zoom is False


def test_a_newer_panel_gets_the_persons_setting_not_the_older_ones(connector, viewed):
    older, view = viewed
    assert older.activate(1)
    newer = MultiConfigurationPanel(connector, view)
    assert view.preserve_zoom is False
    assert newer.activate(2)
    _finish(connector)
    assert view.preserve_zoom is False
    newer.detach()


def _listeners(connector):
    return connector.calculation_jobs.receivers(SIGNAL("finished(PyObject)"))


def test_detach_stops_listening_for_drawings(connector, recwarn):
    before = _listeners(connector)
    made = MultiConfigurationPanel(connector, _View())
    assert _listeners(connector) == before + 1
    made.detach()
    assert _listeners(connector) == before
    made.detach()
    assert _listeners(connector) == before
    assert [str(w.message) for w in recwarn if "disconnect" in str(w.message)] == []


@pytest.mark.parametrize("gone", ["panel", "jobs"])
def test_detach_after_the_window_has_gone_raises_nothing(make_connector, gone, recwarn):
    connector = make_connector()
    made = MultiConfigurationPanel(connector, _View())
    if gone == "panel":
        _delete(made)
    else:
        connector.calculation_jobs.shutdown()
        _delete(connector.calculation_jobs)
    made.detach()
    made.detach()
    assert [str(w.message) for w in recwarn if "disconnect" in str(w.message)] == []


def test_a_view_that_is_gone_is_passed_over(connector, viewed, caplog):
    made, view = viewed

    def gone():
        raise RuntimeError("Internal C++ object already deleted.")

    view.isVisible = gone
    assert made.activate(1)
    assert made._zoom.kept is None and view.preserve_zoom is False
    assert [r for r in caplog.records if "hook" in r.message] == []


# -- the axes of the real 2D layout -------------------------------------------


class _Drawings:
    """The window's finished 2D drawings, and the axes after each."""

    def __init__(self, window, pump_until):
        self.connector = window.connector
        self.view = window.panel_manager.viewer_panel.viewer2D
        self._until = pump_until
        self._seen = []
        #: Drawings the calculation process could not make.
        self._broken = []
        #: Drawings asked for.
        self.asked = []
        self.connector.calculation_jobs.finished.connect(self._note)
        self.connector.calculation_jobs.state_changed.connect(self._queued)

    def _queued(self, request, state):
        if request.target == self.view.layout_job.target and state == "queued":
            self.asked.append(request)

    def close(self):
        self.connector.calculation_jobs.finished.disconnect(self._note)
        self.connector.calculation_jobs.state_changed.disconnect(self._queued)

    def _note(self, result):
        request = result.request
        if request.target != self.view.layout_job.target:
            return
        if result.infrastructure_error:
            self._broken.append(result)
        elif (
            result.status == "succeeded"
            and request.context["key"][0] == self.connector.document_state.token
        ):
            self._seen.append(request.context["key"][0])

    def limits(self):
        """The x limits, once the lens on screen is drawn."""
        token = self.connector.document_state.token
        # The first drawing starts the calculation process, which has 30 s
        # for it: a late one is asked for again.
        for again in range(4):
            assert self._until(
                lambda: token in self._seen or self._broken, TIMEOUT
            ), "no drawing"
            if token in self._seen or again == 3:
                break
            self._broken.clear()
            self.view.layout_job.request()
        assert token in self._seen, self._broken
        return tuple(self.view.ax.get_xlim())


@pytest.fixture
def drawn(watch_window, pump, pump_until):
    """The shared window, shown, with the triplet drawn."""
    manager = watch_window.panel_manager
    manager.clear_saved_auto_layouts()
    watch_window.show()
    pump(0.2)
    watch_window.resize(1600, 1000)
    assert pump_until(lambda: manager.size_class == "regular")
    drawings = _Drawings(watch_window, pump_until)
    watch_window.connector.load_optic_from_object(CookeTriplet())
    drawings.view.preserve_zoom = False
    made = []

    def make(view=None):
        made.append(MultiConfigurationPanel(watch_window.connector, view))
        return made[-1]

    yield make, drawings
    for panel in made:
        panel.clear()
        panel.detach()
        _delete(panel)
    drawings.close()
    drawings.view.preserve_zoom = False
    manager.activate_workspace("design")
    watch_window.hide()
    manager.clear_saved_auto_layouts()


def test_without_the_view_a_switch_moves_the_axes(drawn):
    make, drawings = drawn
    made = make()
    made.set_table(_table(drawings.connector, far=40.0))
    before = drawings.limits()
    assert made.activate(2)
    assert drawings.limits()[1] > before[1] + 20


def test_with_the_view_the_axes_stay_and_an_edit_moves_them(drawn, pump_until):
    make, drawings = drawn
    connector, view = drawings.connector, drawings.view
    made = make(view)
    made.set_table(_table(connector, far=40.0))
    before = drawings.limits()
    assert made.activate(2)
    assert drawings.limits() == pytest.approx(before)
    assert view.preserve_zoom is False
    # two quick switches, the second before the first is drawn; they end on a
    # column whose lens would fit other limits
    asked = len(drawings.asked)
    assert made.activate(0)
    # the first drawing is under way, so its old result really comes
    assert pump_until(lambda: len(drawings.asked) > asked, TIMEOUT)
    assert made.activate(1)
    assert drawings.limits() == pytest.approx(before)
    assert view.preserve_zoom is False
    _type_gap(connector, 2, _gap(connector, 2) + 40)
    assert drawings.limits()[1] > before[1] + 20


# -- a gap typed in a dialog --------------------------------------------------


def _dialogs(made):
    return [d for d in made.findChildren(QDialog) if d.isVisible()]


def _edit(made, column):
    """Double-click the cell of surface 4 in ``column``; the dialog."""
    _click(made, column, header=False, double=True)
    (dialog,) = _dialogs(made)
    return dialog


def _button(dialog, name):
    return dialog.buttons.button(getattr(QDialogButtonBox.StandardButton, name))


def _press(dialog, name):
    QTest.mouseClick(_button(dialog, name), Qt.MouseButton.LeftButton)


def _enter_text(dialog, text):
    dialog.line.setText(text)
    QTest.keyClick(dialog.line, Qt.Key.Key_Return)


@pytest.fixture
def seen_panel(panel):
    panel.resize(520, 200)
    panel.show()
    yield panel
    for dialog in _dialogs(panel):
        dialog.reject()
    panel.hide()


def test_a_double_click_on_a_cell_opens_the_gap(qapp, connector, seen_panel):
    _click(seen_panel, 2, header=False)
    assert _dialogs(seen_panel) == []
    dialog = _edit(seen_panel, 2)
    assert qapp.activeModalWidget() is dialog
    value = seen_panel.table().gaps[2][1]
    assert dialog.line.text() == repr(value) == dialog.line.selectedText()
    (label, note) = dialog.findChildren(QLabel)
    assert label.text() == "Configuration 3, tele: thickness of surface 4 (mm)"
    assert note.text() == ""
    seen_panel._grid.cellDoubleClicked.emit(0, 0)  # a second one is not opened
    assert _dialogs(seen_panel) == [dialog]
    assert _line(seen_panel) == "Configuration 1 of 3: wide"
    assert not seen_panel.activate(1) and seen_panel.active() == 0
    assert _line(seen_panel) == "Close the open dialog first."


def test_the_first_row_is_the_first_surface_and_names_are_plain(connector, seen_panel):
    seen_panel.clear()
    seen_panel.set_table(
        ConfigurationTable(("<b>a</b>", "b"), SURFACES, (_screen(connector),) * 2)
    )
    seen_panel._grid.cellDoubleClicked.emit(0, 1)
    (dialog,) = _dialogs(seen_panel)
    label = dialog.findChildren(QLabel)[0]
    assert label.text() == "Configuration 2, b: thickness of surface 2 (mm)"
    assert all(
        w.textFormat() == Qt.TextFormat.PlainText for w in dialog.findChildren(QLabel)
    )


@pytest.mark.parametrize("way", ["enter", "ok"])
@pytest.mark.parametrize(
    ("text", "value"), [("12,5", 12.5), (" 12.25 ", 12.25), ("1e1", 10.0)]
)
def test_a_good_value_is_taken_and_the_dialog_closes(seen_panel, way, text, value):
    dialog = _edit(seen_panel, 1)
    if way == "enter":
        _enter_text(dialog, text)
    else:
        dialog.line.setText(text)
        _press(dialog, "Ok")
    assert _dialogs(seen_panel) == [] and seen_panel.table().gaps[1][1] == value
    assert _cells(seen_panel)[1][1] == f"{value:.4f}"
    assert seen_panel._dialog is None
    assert _edit(seen_panel, 1).line.text() == repr(value)  # and opens again


@pytest.mark.parametrize("way", ["cancel", "escape"])
def test_cancel_and_escape_take_nothing(seen_panel, way):
    table = seen_panel.table()
    dialog = _edit(seen_panel, 1)
    dialog.line.setText("99")
    if way == "cancel":
        _press(dialog, "Cancel")
    else:
        QTest.keyClick(dialog, Qt.Key.Key_Escape)
    assert _dialogs(seen_panel) == [] and seen_panel.table() == table


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("1.234,5", "Not a number."),
        ("12_5", "Not a number."),
        ("1,2,3", "Not a number."),
        ("abc", "Not a number."),
        ("", "Not a number."),
        ("nan", "A gap is a finite number."),
        ("1e400", "A gap is a finite number."),
    ],
)
def test_a_bad_value_is_refused_and_the_dialog_stays(seen_panel, text, reason):
    table = seen_panel.table()
    dialog = _edit(seen_panel, 1)
    _enter_text(dialog, text)
    assert _dialogs(seen_panel) == [dialog] and dialog.line.text() == text
    assert dialog.findChildren(QLabel)[1].text() == reason
    assert seen_panel.table() == table
    _enter_text(dialog, "7")
    assert _dialogs(seen_panel) == [] and seen_panel.table().gaps[1][1] == 7.0


def test_a_refusal_of_the_lens_stays_in_the_dialog(connector, seen_panel):
    connector.get_optic().pickups.add(1, "thickness", 4)
    connector.get_optic().updater.update()  # without a signal
    dialog = _edit(seen_panel, 0)
    _enter_text(dialog, "9")
    assert _dialogs(seen_panel) == [dialog]
    assert dialog.note.text() == "Surface 4 does not take this gap."
    # what stands on screen went into the row; that is no other lens
    assert seen_panel.table().gaps[0][1] == _gap(connector, 4)
    _enter_text(dialog, "9")
    assert dialog.note.text() == "Surface 4 does not take this gap."


def _same_lens_again(connector, made):
    table, optic = made.table(), connector.get_optic().to_dict()
    connector.load_optic_from_object(Optic.from_dict(optic))
    made.set_table(table)


_CHANGES = {
    "another lens": _same_lens_again,
    "an edit": lambda connector, made: connector.set_surface_data(
        1, connector.COL_RADIUS, "23"
    ),
    "cleared": lambda connector, made: made.clear(),
    "another table": lambda connector, made: made.set_table(_table(connector, 6.0)),
    "detached": lambda connector, made: made.detach(),
}


@pytest.mark.parametrize("change", list(_CHANGES))
def test_nothing_is_taken_once_the_lens_has_changed(
    connector, seen_panel, monkeypatch, change
):
    dialog = _edit(seen_panel, 1)
    if change == "detached":  # were the dialog still there
        monkeypatch.setattr(seen_panel, "_close_dialog", lambda: None)
    _CHANGES[change](connector, seen_panel)
    table = seen_panel.table()
    _enter_text(dialog, "99")
    assert dialog.note.text() == "The lens has changed; nothing was taken."
    assert not _button(dialog, "Ok").isEnabled()
    assert _button(dialog, "Cancel").isEnabled()
    assert seen_panel.state.table == table and _dialogs(seen_panel) == [dialog]
    _press(dialog, "Cancel")
    assert _dialogs(seen_panel) == []


@pytest.mark.parametrize("how", ["detach", "hide", "close", "delete"])
def test_the_dialog_goes_with_the_panel(connector, how, recwarn):
    holder = QWidget()
    layout = QVBoxLayout(holder)
    made = MultiConfigurationPanel(connector)
    made.set_table(_table(connector))
    layout.addWidget(made)
    holder.resize(520, 300)
    holder.show()
    table = made.table()
    dialog = _edit(made, 1)
    ended = []
    dialog.finished.connect(ended.append)
    dialog.line.setText("99")
    if how == "detach":
        made.detach()
    elif how == "hide":
        made.hide()
    elif how == "close":
        holder.close()
    else:
        _delete(made)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not isValid(dialog)
    assert how == "delete" or ended == [QDialog.DialogCode.Rejected]
    assert configuration_state(connector).table == table and not recwarn.list
    if how == "detach":
        made._grid.cellDoubleClicked.emit(0, 0)
        assert made._dialog is None and _dialogs(made) == []
    holder.close()


class _Hides(QObject):
    """Note of every Hide of the watched widget whether it was spontaneous."""

    def __init__(self):
        super().__init__()
        self.spontaneous: list = []

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Hide:
            self.spontaneous.append(event.spontaneous())
        return False


def test_a_window_that_is_minimized_keeps_the_dialog(seen_panel, pump_until):
    dialog = _edit(seen_panel, 1)
    hides = _Hides()
    seen_panel.installEventFilter(hides)
    seen_panel.showMinimized()
    assert pump_until(lambda: True in hides.spontaneous, TIMEOUT)
    assert isValid(dialog) and dialog.result() == 0 and seen_panel._dialog is dialog
    seen_panel.removeEventFilter(hides)
    seen_panel.showNormal()


@pytest.mark.parametrize("why", ["dialog", "no fit", "running", "no table"])
def test_why_no_dialog_opens(connector, seen_panel, monkeypatch, why):
    other = QDialog()
    if why == "dialog":
        other.setModal(True)
        other.show()
        text = "Close the open dialog first."
    elif why == "no fit":
        connector.add_surface(3)
        text = "The surfaces have changed; the table no longer fits."
    elif why == "running":
        monkeypatch.setattr(connector, "is_optimization_running", lambda: True)
        text = "An optimization is running."
    else:
        seen_panel.clear()
        text = "One configuration."
    seen_panel._line.setText("")
    seen_panel._grid.cellDoubleClicked.emit(1, 1)
    assert _dialogs(seen_panel) == [] and _line(seen_panel) == text
    other.close()
