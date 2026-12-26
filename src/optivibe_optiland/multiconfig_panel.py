"""The panel of configurations for Optiland's window.

``MultiConfigurationPanel`` shows the table of a connector's
:class:`~optivibe_optiland.multiconfig.ConfigurationState` and switches the lens
on screen by a double-click on a column's name. A double-click on a cell opens a
small dialog that edits that gap. PySide6 is imported here, so only a window that
shows the panel imports this module.
"""

from __future__ import annotations

import contextlib
import functools
from numbers import Integral
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QLabel,
    QLineEdit,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from optivibe_optiland.multiconfig import (
    ConfigurationState,
    ConfigurationTable,
    configuration_state,
)

_ONE_TEXT = "One configuration."

if TYPE_CHECKING:
    from optiland_gui.optiland_connector import OptilandConnector
    from optiland_gui.viewer_panel import MatplotlibViewer
    from PySide6.QtCore import QModelIndex, QRect
    from PySide6.QtGui import QHideEvent, QPainter
    from PySide6.QtWidgets import QStyleOptionViewItem


def gap_from_text(text: str) -> float:
    """Read a typed gap; one comma and no point is a decimal comma.

    Args:
        text: What was typed.

    Returns:
        The number, which may still be infinite or no number.

    Raises:
        ValueError: If the text is no number.
    """
    text = text.strip()
    if text.count(",") == 1 and "." not in text:
        text = text.replace(",", ".")
    if "_" not in text:  # float() would take 12_5
        with contextlib.suppress(ValueError):
            return float(text)
    raise ValueError("Not a number.")


class _GapDialog(QDialog):
    """One gap of one configuration, for the person to change."""

    def __init__(
        self, panel: MultiConfigurationPanel, config: int, surface: int
    ) -> None:
        """Show the gap the table of ``panel`` holds now.

        Args:
            panel: The panel that opens it, and its parent.
            config: The configuration, from 0.
            surface: A surface number of the table.
        """
        super().__init__(panel)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Edit gap")
        self._panel, self._config, self._surface = panel, config, surface
        self._table = panel.state.table
        self._token = panel._connector.document_state.token
        name = self._table.names[config]
        value = self._table.gaps[config][self._table.surfaces.index(surface)]
        label = QLabel(
            f"Configuration {config + 1}, {name}: thickness of surface {surface} (mm)"
        )
        self.line = QLineEdit(repr(value))
        self.line.selectAll()
        self.note = QLabel()
        for text in (label, self.note):
            text.setTextFormat(Qt.TextFormat.PlainText)
            text.setWordWrap(True)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self._take)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        for widget in (label, self.line, self.note, self.buttons):
            layout.addWidget(widget)
        self.line.setFocus()

    def _take(self) -> None:
        """Put the typed gap into the table, or say why not."""
        panel = self._panel
        if not isValid(panel):
            self.reject()
            return
        state = panel.state
        if (
            panel._detached
            or state.table != self._table
            or panel._connector.document_state.token != self._token
        ):
            self.note.setText("The lens has changed; nothing was taken.")
            self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
            return
        try:
            value = gap_from_text(self.line.text())
        except ValueError as error:
            self.note.setText(str(error))
            return
        if not state.set_gap(self._config, self._surface, value):
            self.note.setText(state.reason)
            self._table = state.table  # the screen's row may have gone into it
            return
        self.accept()


class _ZoomHold:
    """Keeps a view's axes through a switch and gives its setting back."""

    def __init__(self, view: MatplotlibViewer | None) -> None:
        """Start without a remembered setting."""
        self.view = view
        #: The person's ``preserve_zoom`` while a switch holds the axes.
        self.kept: bool | None = None

    def hold(self) -> None:
        """Have the next drawing of a visible view keep its axes."""
        if self.view is None:
            return
        # the view may be gone when the window closes
        with contextlib.suppress(RuntimeError):
            if not self.view.isVisible():
                return
            if self.kept is None:
                self.kept = self.view.preserve_zoom
            self.view.preserve_zoom = True

    def give_back(self) -> None:
        """Return the person's ``preserve_zoom``."""
        if self.kept is not None:
            # the view may be gone when the window closes
            with contextlib.suppress(RuntimeError):
                self.view.preserve_zoom = self.kept
            self.kept = None


class _Header(QHeaderView):
    """Column headers with one column marked.

    The mark is painted over headers and cells: a window's stylesheet draws
    their backgrounds whatever an item asks for.
    """

    def __init__(self) -> None:
        """Start with nothing marked."""
        super().__init__(Qt.Orientation.Horizontal)
        self.marked = -1
        self.setSectionsClickable(True)
        self.setHighlightSections(False)

    def tint(self) -> QColor:
        """The color of the mark under the palette of now."""
        group, role = QPalette.ColorGroup.Active, QPalette.ColorRole.Highlight
        color = QColor(self.palette().color(group, role))
        color.setAlpha(90)
        return color

    def paintSection(self, painter: QPainter, rect: QRect, index: int) -> None:
        """Paint the section, then the tint if it is the marked one."""
        painter.save()
        super().paintSection(painter, rect, index)
        painter.restore()
        if index == self.marked:
            painter.fillRect(rect, self.tint())


class _Cells(QStyledItemDelegate):
    """Cells that tint the column the header has marked."""

    def __init__(self, header: _Header) -> None:
        """Follow the mark of ``header``."""
        super().__init__(header)
        self.header = header

    def paint(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        """Paint the cell, then the tint if its column is marked."""
        super().paint(painter, option, index)
        if index.column() == self.header.marked:
            painter.fillRect(option.rect, self.header.tint())


def _release(state: ConfigurationState, hooks: dict, zoom: _ZoomHold) -> None:
    """Take back the hooks that are still ``hooks``, and the view's setting."""
    for name, hook in hooks.items():
        if getattr(state, name) is hook:
            setattr(state, name, None)
    zoom.give_back()


class MultiConfigurationPanel(QWidget):
    """The table of configurations; a double-click on a name switches the lens.

    A click on a cell switches nothing; a double-click on it opens a dialog that
    edits the gap. The table takes no focus. The newest panel of a connector is
    the one that follows its state.

    Signals:
        activated (int): This panel switched the lens to a column.
        tableChanged (): The table, its active column or its fit changed, or
            the table is gone.
    """

    activated = Signal(int)
    tableChanged = Signal()

    def __init__(
        self,
        connector: OptilandConnector,
        view: MatplotlibViewer | None = None,
        parent: QWidget | None = None,
    ) -> None:
        """Build the panel on the connector's configuration state.

        Args:
            connector: The window's connector.
            view: The 2D layout view whose axes stay at a switch.
            parent: Parent widget.
        """
        super().__init__(parent)
        #: The state the panel shows.
        self.state = configuration_state(connector)
        self._connector = connector
        self._zoom = _ZoomHold(view)
        self._dialog: _GapDialog | None = None
        self._detached = False
        self._empty_text = ""  # why there is no table, if someone has said

        self._grid = QTableWidget()
        header = _Header()
        self._grid.setHorizontalHeader(header)
        self._grid.setItemDelegate(_Cells(header))
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._grid.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._grid.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._grid.setCornerButtonEnabled(False)
        for widget in (self._grid, header):
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._line = QLabel()
        self._line.setTextFormat(Qt.TextFormat.PlainText)
        self._line.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(self._grid)
        layout.addWidget(self._line)

        header.setToolTip("Double-click a column's name to put it on screen.")
        header.sectionDoubleClicked.connect(self.activate)
        self._grid.cellDoubleClicked.connect(self._edit_cell)
        self._listening = view is not None
        if self._listening:
            connector.calculation_jobs.finished.connect(self._on_drawn)

        # A panel before this one gives its view's setting back first: it will
        # not hear of the changes to come.
        if self.state.on_foreign_change is not None:
            self.state.on_foreign_change()
        self._hooks = {
            "on_change": self._on_change,
            "before_notify": self._zoom.hold,
            "on_foreign_change": self._on_foreign,
        }
        for name, hook in self._hooks.items():
            setattr(self.state, name, hook)
        # bound to no method of the panel: those are not called while it dies
        self.destroyed.connect(
            functools.partial(_release, self.state, self._hooks, self._zoom)
        )
        self._refresh()

    def set_table(self, table: ConfigurationTable, active: int = 0) -> None:
        """Show a table that describes the lens on screen; no undo step.

        Args:
            table: The configurations.
            active: The configuration that is on screen, from 0.

        Raises:
            ValueError: As :meth:`ConfigurationState.set_table`.
        """
        self.state.set_table(table, active)

    def clear(self) -> None:
        """Remove the table; the lens stays as it is."""
        self.state.clear()

    def table(self) -> ConfigurationTable | None:
        """The table, or None."""
        return self.state.table

    def active(self) -> int:
        """The configuration on screen, from 0; 0 without a table."""
        return self.state.active

    def fits(self) -> bool:
        """False once the lens's surfaces have changed."""
        return self.state.fits

    @property
    def empty_text(self) -> str:
        """What the panel says while there is no table."""
        return self._empty_text or _ONE_TEXT

    def set_empty_text(self, text: str) -> None:
        """Say why there is no table, until a table comes.

        With a table on the panel nothing is kept.

        Args:
            text: The line to show; "" for the usual one.
        """
        if self.state.table is not None:
            return
        before = self.empty_text
        self._empty_text = text
        if self.empty_text != before:
            self._show_line()
            self.tableChanged.emit()

    def activate(self, index: int) -> bool:
        """Put a configuration on screen, unless a dialog is open.

        Args:
            index: The configuration, from 0.

        Returns:
            True when it is on screen; False when nothing was changed, with the
            reason in the panel's line.
        """
        state = self.state
        switches = (
            state.table is not None
            and state.fits
            and isinstance(index, Integral)
            and not isinstance(index, bool)
            and 0 <= index < len(state.table.names)
            and index != state.active
        )
        if switches and QApplication.activeModalWidget() is not None:
            state.reason = "Close the open dialog first."
            done = False
        else:
            done = state.activate(index)
        if not done:
            self._line.setText(state.reason)
            return False
        self._show_line()
        if switches:
            self.activated.emit(int(index))
        return True

    def detach(self) -> None:
        """Stop following the state; a newer panel's hooks stay."""
        if isValid(self):
            self._detached = True
            self._close_dialog()
        # Qt has taken the connection of a deleted panel back itself
        if self._listening and isValid(self):
            self._listening = False
            # the window, and its jobs with it, may be gone already
            with contextlib.suppress(RuntimeError):
                self._connector.calculation_jobs.finished.disconnect(self._on_drawn)
        _release(self.state, self._hooks, self._zoom)

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802
        """A panel that is taken off the screen takes its dialog with it."""
        if not event.spontaneous():  # not a window that is only minimized
            self._close_dialog()
        super().hideEvent(event)

    def _edit_cell(self, row: int, column: int) -> None:
        """Open the dialog for one cell, or say in the line why not."""
        if self._detached or self._dialog is not None:
            return
        state = self.state
        if state.table is None:
            reason = self.empty_text
        elif QApplication.activeModalWidget() is not None:
            reason = "Close the open dialog first."
        elif not state.fits:
            reason = "The surfaces have changed; the table no longer fits."
        elif self._connector.is_optimization_running():
            reason = "An optimization is running."
        else:
            self._dialog = _GapDialog(self, column, state.table.surfaces[row])
            self._dialog.finished.connect(self._on_dialog_closed)
            self._dialog.open()
            return
        self._line.setText(reason)

    def _close_dialog(self) -> None:
        """Reject the open dialog, if there is one."""
        if self._dialog is not None and isValid(self._dialog):
            self._dialog.reject()

    def _on_dialog_closed(self, _result: int) -> None:
        self._dialog = None

    def _on_change(self) -> None:
        """Show the new state and announce it."""
        if self.state.table is not None:
            self._empty_text = ""
        self._refresh()
        self.tableChanged.emit()

    def _on_foreign(self) -> None:
        """Something other than a switch: the axes are the person's again."""
        self._zoom.give_back()
        self._show_line()

    def _on_drawn(self, result: Any) -> None:
        """Give the zoom setting back once the switched lens is drawn."""
        request = result.request
        # A job of an earlier state belongs to the first of two quick
        # switches; the drawing of the second is still to come.
        if (
            self._zoom.kept is not None
            and request.target == self._zoom.view.layout_job.target
            and request.context["key"][0] == self._connector.document_state.token
        ):
            self._zoom.give_back()

    def _show_line(self) -> None:
        """The usual text of the line."""
        table, active = self.state.table, self.state.active
        if table is None:
            text = self.empty_text
        elif not self.state.fits:
            text = "The surfaces have changed; the table no longer fits."
        else:
            text = (
                f"Configuration {active + 1} of {len(table.names)}: "
                f"{table.names[active]}"
            )
        self._line.setText(text)

    def _refresh(self) -> None:
        """Show the table with the active column marked, and the line."""
        table, active = self.state.table, self.state.active
        names = () if table is None else table.names
        surfaces = () if table is None else table.surfaces
        header = self._grid.horizontalHeader()
        header.marked = -1 if table is None else active
        self._grid.clear()
        self._grid.setColumnCount(len(names))
        self._grid.setRowCount(len(surfaces))
        self._grid.setHorizontalHeaderLabels(
            [f"{column + 1} {name}" for column, name in enumerate(names)]
        )
        self._grid.setVerticalHeaderLabels([f"THIC {k}" for k in surfaces])
        for column in range(len(names)):
            for row, gap in enumerate(table.gaps[column]):
                cell = QTableWidgetItem(f"{gap:.4f}")
                cell.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                self._grid.setItem(row, column, cell)
        header.viewport().update()
        self._show_line()
