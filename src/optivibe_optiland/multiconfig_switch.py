"""The configuration switch for the top of Optiland's window.

``ConfigurationSwitch`` is the arrows and the list that put a configuration of
a :class:`~optivibe_optiland.multiconfig_panel.MultiConfigurationPanel` on
screen; in a title bar it keeps the file name clear of itself. PySide6 is
imported here, so only a window that has the switch imports this module.
"""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QPointF, Qt, QTimer
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QPainter,
    QPalette,
    QPolygonF,
)
from PySide6.QtGui import Qt as QtText
from PySide6.QtWidgets import QHBoxLayout, QMenu, QPushButton, QWidget
from shiboken6 import isValid

if TYPE_CHECKING:
    from collections.abc import Callable

    from PySide6.QtCore import QObject
    from PySide6.QtGui import QMoveEvent, QPaintEvent, QResizeEvent

    from optivibe_optiland.multiconfig_panel import MultiConfigurationPanel

_LOGGER = logging.getLogger(__name__)
_MAX_CONFIGURATIONS = 8  # the most a table has
_MAX_SHOWN_NAME = 20  # characters of a name on the button
_NAME = "optivibeConfigurationSwitch"
_LIST_NAME = "optivibeConfigurationList"  # the button with the list
_TRIANGLE = " \u25be"
_HEIGHT = 32  # of the buttons, in a title bar of 40
_ARROW_WIDTH = 34
_TITLE_GAP = 16  # between the file name and what stands beside it
_GREYED = "#808690"  # distinct from a usable button in the dark theme too
_NO_FIT_TEXT = "The surfaces have changed; the table no longer fits."


def _literal(text: str) -> str:
    """``text`` for a button or an action, with every ``&`` shown."""
    return text.replace("&", "&&")


def literal_text(text: str) -> str:
    """``text`` for a tooltip or a toast, which show markup in it as markup.

    Args:
        text: What is to be read as it is.

    Returns:
        ``text`` itself where Qt reads it as plain, else it as rich text that
        reads the same.
    """
    if not QtText.mightBeRichText(text):
        return text
    return QtText.convertFromPlainText(text, Qt.WhiteSpaceMode.WhiteSpaceNormal)


class _Arrow(QPushButton):
    """A framed button with a filled triangle, to the left or to the right."""

    def __init__(self, point: int, name: str) -> None:
        """Make the arrow.

        Args:
            point: -1 for a tip on the left, 1 for one on the right.
            name: The accessible name.
        """
        super().__init__()
        self._point = point
        self.setAccessibleName(name)
        self.setFixedWidth(_ARROW_WIDTH)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        """Paint the button, then the triangle in the color of a button's text."""
        super().paintEvent(event)
        group = (
            QPalette.ColorGroup.Active
            if self.isEnabled()
            else QPalette.ColorGroup.Disabled
        )
        x = self.width() / 2
        y = self.height() / 2
        tip, base = x + 5 * self._point, x - 5 * self._point
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self.palette().color(group, QPalette.ColorRole.ButtonText))
        corners = [QPointF(tip, y), QPointF(base, y - 7), QPointF(base, y + 7)]
        painter.drawPolygon(QPolygonF(corners))
        painter.end()


class ConfigurationSwitch(QWidget):
    """Previous, next and a list of the configurations of a panel's table.

    It switches only through the panel, so every refusal stays there, and it
    takes no focus. A connector's configuration state has one set of hooks,
    held by the newest panel: the switch lives through the panel it is given,
    which has to be that one.
    """

    def __init__(
        self,
        panel: MultiConfigurationPanel,
        tell: Callable[[str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        """Build the switch and show what the panel holds.

        Args:
            panel: The panel whose configurations are switched.
            tell: Told why a switch from here was refused.
            parent: Parent widget.
        """
        super().__init__(parent)
        #: ``(bar, file name, Save)`` of the title bar kept clear.
        self._title: tuple | None = None
        self._placing = False
        self.setObjectName(_NAME)
        # under the own name only: the buttons keep the look of the theme. Qt
        # would give the list a mark of its own beside the triangle in its text.
        self.setStyleSheet(
            f"#{_NAME} {{ background: transparent; }}"
            f"#{_NAME} QPushButton#{_LIST_NAME} {{ font-weight: 600; }}"
            f"#{_NAME} QPushButton::menu-indicator {{ image: none; width: 0px; }}"
            f"#{_NAME} QPushButton:disabled {{ color: {_GREYED}; }}"
        )
        self._panel: MultiConfigurationPanel | None = panel
        self._tell = tell
        #: ``(no table, names, active, fits)`` as last shown.
        self._shown: tuple | None = None

        self._previous = _Arrow(-1, "Previous configuration")
        self._next = _Arrow(1, "Next configuration")
        self._name = QPushButton()
        self._name.setObjectName(_LIST_NAME)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 0, 8, 0)
        layout.setSpacing(4)
        for button in (self._previous, self._next, self._name):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setProperty("variant", "secondary")
            button.setFixedHeight(_HEIGHT)
            layout.addWidget(button)

        self._menu = QMenu(self._name)
        self._name.setMenu(self._menu)
        group = QActionGroup(self)
        # made once and never deleted: Qt may still be inside their signal
        self._actions: list[QAction] = []
        for index in range(_MAX_CONFIGURATIONS):
            action = QAction(self)
            action.setCheckable(True)
            action.triggered.connect(lambda _=False, i=index: self._use(i))
            group.addAction(action)
            self._menu.addAction(action)
            self._actions.append(action)
        self._previous.clicked.connect(lambda: self._step(-1))
        self._next.clicked.connect(lambda: self._step(1))

        # A lens of an agent removes the table and sets the next one within
        # one call: looked at once per turn, not inside the signal.
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._show)
        panel.tableChanged.connect(self._later)
        self._show()

    def keep_clear(self, bar: QWidget) -> None:
        """Keep the file name of a title bar between its Save and this switch.

        The name is placed again whenever it or the switch moves or changes its
        size, until :meth:`detach`. A bar before this one is let go.

        Args:
            bar: Optiland's title bar, with ``project_label`` and
                ``save_button``; without them nothing is done.
        """
        self._let_go()
        label = getattr(bar, "project_label", None)
        save = getattr(bar, "save_button", None)
        if label is None or save is None:
            return
        self._title = (bar, label, save)
        with contextlib.suppress(RuntimeError):
            label.installEventFilter(self)
        self._place_title()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        """Place the file name again after Optiland has placed it."""
        if event.type() in (QEvent.Type.Move, QEvent.Type.Resize):
            self._place_title()
        return False

    def moveEvent(self, event: QMoveEvent) -> None:  # noqa: N802
        """The switch has moved: the file name has other room."""
        super().moveEvent(event)
        self._place_title()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        """The switch has grown or shrunk: the file name has other room."""
        super().resizeEvent(event)
        self._place_title()

    def _place_title(self) -> None:
        """Center the file name on the bar, clear of Save and of the switch."""
        if self._title is None or self._placing:
            return
        bar, label, save = self._title
        self._placing = True  # placing the name sends it here again
        try:
            with contextlib.suppress(RuntimeError):  # Qt may have deleted one
                left = save.geometry().right() + _TITLE_GAP
                right = self.geometry().left() - _TITLE_GAP
                wanted = label.fontMetrics().horizontalAdvance(label.text()) + 8
                width = min(wanted, max(0, right - left))
                x = max(left, min((bar.width() - width) // 2, right - width))
                label.setGeometry(x, 0, width, bar.height())
        finally:
            self._placing = False

    def _let_go(self) -> None:
        """Leave the file name of the title bar to Optiland again."""
        title, self._title = self._title, None
        if title is not None:
            with contextlib.suppress(RuntimeError):
                title[1].removeEventFilter(self)

    def detach(self) -> None:
        """Stop following the panel; safe twice and after Qt has deleted it."""
        self._let_go()
        panel, self._panel = self._panel, None
        if panel is None or not isValid(self):
            return
        self._timer.stop()
        self._menu.close()
        for button in (self._previous, self._next, self._name):
            button.setEnabled(False)
        if isValid(panel):
            with contextlib.suppress(RuntimeError, TypeError):
                panel.tableChanged.disconnect(self._later)

    def _later(self) -> None:
        """Look at the panel on the next turn of the event loop."""
        self._timer.start(0)

    def _read(self) -> tuple | None:
        """``(no table, names, active, fits)`` of the panel; None without one."""
        panel = self._panel
        if panel is None or not isValid(panel) or not isValid(self):
            return None
        table = panel.table()
        names = () if table is None else table.names
        return table is None, names, panel.active(), panel.fits()

    def _show(self) -> None:
        """Write what the panel holds: the one place for texts and states."""
        now = self._read()
        if now is None:
            return
        self._timer.stop()
        before, self._shown = self._shown, now
        empty, names, active, fits = now
        # opening a file restores names with line breaks, which would make the
        # title bar taller
        lines = [" ".join(name.split()) for name in names]
        for index, action in enumerate(self._actions):
            action.setVisible(index < len(names))
            if index < len(names):
                action.setText(_literal(lines[index]))
            action.setChecked(index == active and not empty)
        if empty:
            text, why = "Config 1/1", self._panel.empty_text
        else:
            name = lines[active]
            if len(name) > _MAX_SHOWN_NAME:
                name = name[: _MAX_SHOWN_NAME - 1] + "\u2026"
            text = f"Config {active + 1}/{len(names)}: {_literal(name)}"
            why = "" if fits else _NO_FIT_TEXT
        self._name.setText(text + _TRIANGLE)
        usable = not empty and fits
        self._previous.setEnabled(usable and active > 0)
        self._next.setEnabled(usable and active < len(names) - 1)
        self._name.setEnabled(usable)
        first, last = active == 0, active == len(names) - 1
        back = "This is the first configuration." if first else "Previous configuration"
        on = "This is the last configuration." if last else "Next configuration"
        self._previous.setToolTip(literal_text(why or back))
        self._next.setToolTip(literal_text(why or on))
        self._name.setToolTip(literal_text(why or names[active]))
        if not usable or before is None or before[1] != names:
            self._menu.close()

    def _step(self, by: int) -> None:
        """An arrow: one configuration back or on from the one shown."""
        if self._shown is not None:
            self._use(self._shown[2] + by)

    def _use(self, index: int) -> None:
        """The person asked for a configuration, by an arrow or the list.

        A choice made on an old picture only shows the new one.
        """
        now = self._read()
        if now is None:
            return
        if now != self._shown:
            self._show()
            return
        panel = self._panel
        accepted = panel.activate(index)
        reason = "" if accepted else panel.state.reason
        self._show()
        if not accepted and self._tell is not None:
            try:
                self._tell(reason)
            except Exception:
                _LOGGER.warning("The refusal could not be told", exc_info=True)
