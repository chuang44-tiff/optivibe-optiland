"""The configuration switch at the top of the window: what it shows and does.

Most tests use a connector, a panel and a switch of their own. Its place in the
title bar, the focus, the painting and the followed run are measured on the
shared window, with a viewer on it.
"""

from __future__ import annotations

import sys

import pytest

pytest.importorskip("PySide6")

from optiland.samples.objectives import CookeTriplet  # noqa: E402
from optiland_gui.widgets.custom_title_bar import CustomTitleBar  # noqa: E402
from PySide6.QtCore import (  # noqa: E402
    SIGNAL,
    QCoreApplication,
    QEvent,
    QPoint,
    Qt,
    QTimer,
)
from PySide6.QtGui import (  # noqa: E402
    QFont,
    QHelpEvent,
    QMouseEvent,
    QTextDocument,
)
from PySide6.QtGui import Qt as QtGuiQt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QDialog,
    QDockWidget,
    QLabel,
    QLineEdit,
    QMenuBar,
    QToolTip,
    QVBoxLayout,
    QWidget,
)
from picture import picture  # noqa: E402
from shiboken6 import isValid  # noqa: E402
from test_viewer_mcp import shown_window  # noqa: E402, F401
from test_viewer_zoom import ROWS, _event, _lens, rig  # noqa: E402, F401

from optivibe_optiland import multiconfig_panel as panel_module  # noqa: E402
from optivibe_optiland import viewer as viewer_module  # noqa: E402
from optivibe_optiland.multiconfig import ConfigurationTable  # noqa: E402
from optivibe_optiland.multiconfig_panel import (  # noqa: E402
    MultiConfigurationPanel,
)
from optivibe_optiland.multiconfig_switch import (  # noqa: E402
    ConfigurationSwitch,
)

pytestmark = pytest.mark.usefixtures("numpy_entry")

TIMEOUT = 20.0
SURFACES = (2, 4)
NAMES = ("wide", "middle", "tele")
NONE = ("Config 1/1 \u25be", (False, False, False), "One configuration.")
NO_FIT = "The surfaces have changed; the table no longer fits."
FIRST = "This is the first configuration."
LAST = "This is the last configuration."
BACK, ON = "Previous configuration", "Next configuration"


def _gap(connector, surface=2):
    return float(connector.get_optic().surfaces[surface].thickness)


def _table(connector, names=NAMES):
    a, b = _gap(connector, 2), _gap(connector, 4)
    rows = tuple((a + 2 * i, b) for i in range(len(names)))
    return ConfigurationTable(names, SURFACES, rows)


def _delete(widget):
    """Delete a widget as ``deleteLater`` does, now."""
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _buttons(switch):
    return switch._previous, switch._next, switch._name


def _enabled(switch):
    return tuple(button.isEnabled() for button in _buttons(switch))


def _shown(switch):
    """The text, the states and the tooltip of the button with the list."""
    return switch._name.text(), _enabled(switch), switch._name.toolTip()


def _checked(switch):
    return [i for i, action in enumerate(switch._actions) if action.isChecked()]


def _listed(switch):
    return [action.text() for action in switch._actions if action.isVisible()]


@pytest.fixture
def raised(monkeypatch) -> list:
    """What a Qt slot raised."""
    seen: list = []
    monkeypatch.setattr(sys, "excepthook", lambda *args: seen.append(args[1]))
    return seen


@pytest.fixture
def connector(make_connector):
    made = make_connector()
    made.load_optic_from_object(CookeTriplet())
    return made


class Made:
    """A panel and a switch on it, and what the switch told."""

    def __init__(self, connector, pump_until):
        """Make the panel; the switch comes with :meth:`make`."""
        self.connector = connector
        self.until = pump_until
        self.panel = MultiConfigurationPanel(connector)
        self.told: list = []
        self.activated: list = []
        self.panel.activated.connect(self.activated.append)
        self.switch = None

    def make(self, **kwargs):
        """Make the switch, telling this object unless said otherwise."""
        kwargs.setdefault("tell", self._tell)
        self.switch = ConfigurationSwitch(self.panel, **kwargs)
        return self.switch

    def _tell(self, reason):
        switch = self.switch
        self.told.append((reason, _checked(switch), switch._name.text()))

    def turn(self):
        """Wait until the switch has looked at the panel again."""
        assert self.until(lambda: not self.switch._timer.isActive(), TIMEOUT)

    def table(self, names=NAMES):
        """Give the panel a table and let the switch see it."""
        self.panel.set_table(_table(self.connector, names))
        if self.switch is not None:
            self.turn()


@pytest.fixture
def made(connector, pump_until):
    # What the test before left is dealt with first: on the offscreen platform it
    # can take the focus away, and Qt then closes an open list. Two turns.
    pump_until(lambda: True)
    pump_until(lambda: True)
    one = Made(connector, pump_until)
    yield one
    if one.switch is not None and isValid(one.switch):
        one.switch.detach()
        _delete(one.switch)
    if isValid(one.panel):
        one.panel.detach()


# -- what it shows ------------------------------------------------------------


def test_texts_states_and_tooltips(made):
    switch = made.make()
    assert _shown(switch) == NONE
    assert [b.toolTip() for b in _buttons(switch)] == ["One configuration."] * 3
    assert _listed(switch) == []
    made.table()
    assert _shown(switch) == ("Config 1/3: wide \u25be", (False, True, True), "wide")
    assert _listed(switch) == list(NAMES) and _checked(switch) == [0]
    assert [b.toolTip() for b in _buttons(switch)[:2]] == [FIRST, ON]
    assert made.panel.activate(1)
    made.turn()
    assert _shown(switch) == ("Config 2/3: middle \u25be", (True, True, True), "middle")
    assert [b.toolTip() for b in _buttons(switch)[:2]] == [BACK, ON]
    assert made.panel.activate(2)
    made.turn()
    assert _shown(switch) == ("Config 3/3: tele \u25be", (True, False, True), "tele")
    assert [b.toolTip() for b in _buttons(switch)[:2]] == [BACK, LAST]
    made.panel.clear()
    made.turn()
    assert _shown(switch) == NONE and _listed(switch) == []


def test_a_table_held_already_is_shown_at_once(made):
    made.table()
    assert made.panel.activate(1)
    switch = made.make()
    assert _shown(switch) == ("Config 2/3: middle \u25be", (True, True, True), "middle")


def test_a_table_that_does_not_fit_keeps_its_text(made):
    made.table()
    connector, state = made.connector, made.panel.state
    switch = made.make()
    assert made.panel.activate(1)
    made.turn()
    stale = ("Config 2/3: middle \u25be", (False, False, False), NO_FIT)
    connector.add_surface(3)
    made.turn()
    assert _shown(switch) == stale
    assert [b.toolTip() for b in _buttons(switch)] == [NO_FIT] * 3
    connector.undo()
    made.turn()
    assert _enabled(switch) == (True, True, True)
    connector.redo()  # it arrives so by undo's other half
    made.turn()
    assert _shown(switch) == stale
    connector.undo()
    made.turn()
    state.restore({**state.capture(), "fits": False})  # or out of a saved file
    made.turn()
    assert _shown(switch) == stale


def test_every_lens_load_is_looked_at_once_per_turn(made, monkeypatch):
    seen = []
    real = ConfigurationSwitch._show

    def show(self):
        seen.append(self.panel_state())
        real(self)

    monkeypatch.setattr(
        ConfigurationSwitch,
        "panel_state",
        lambda self: self._panel.table() is None,
        raising=False,
    )
    monkeypatch.setattr(ConfigurationSwitch, "_show", show)
    made.table()
    switch = made.make()
    seen.clear()
    # a lens arrives: the table goes and comes again within one call
    made.connector.load_optic_from_object(CookeTriplet())
    made.panel.set_table(_table(made.connector))
    assert seen == [] and switch._timer.isActive()
    made.turn()
    assert seen == [False]


@pytest.mark.parametrize(
    "note",
    ["Ask for the zoom.", "<b>Ask</b> for it &amp; wait."],
    ids=["plain", "markup"],
)
def test_an_empty_switch_says_why_it_is_empty(made, qapp, pump_until, note):
    switch = made.make()
    made.panel.set_empty_text(note)
    made.turn()
    assert _shown(switch)[:2] == NONE[:2]
    for button in _buttons(switch):
        assert _reads(_tip(qapp, pump_until, button)) == note
    QToolTip.hideText()
    made.panel.set_empty_text("")
    made.turn()
    assert [b.toolTip() for b in _buttons(switch)] == ["One configuration."] * 3


# -- the arrows and the list --------------------------------------------------


def test_the_arrows_and_the_list_switch_once(made):
    made.table()
    switch = made.make()
    rows = made.panel.table().gaps
    for act, active in (
        (switch._next.click, 1),
        (switch._next.click, 2),
        (switch._previous.click, 1),
        (switch._actions[0].trigger, 0),
        (switch._actions[2].trigger, 2),
    ):
        made.activated.clear()
        act()
        assert made.activated == [active] and _gap(made.connector) == rows[active][0]
        # shown at once, and nothing left for the timer
        assert not switch._timer.isActive()
        assert switch._name.text() == f"Config {active + 1}/3: {NAMES[active]} \u25be"
        assert _checked(switch) == [active]
        line = f"Configuration {active + 1} of 3: {NAMES[active]}"
        assert made.panel._line.text() == line
    # one group, so that Qt too keeps exactly one checked
    (group,) = {action.actionGroup() for action in switch._actions}
    assert group is not None and group.isExclusive()
    made.activated.clear()
    switch._actions[2].trigger()  # the active one stays checked
    assert made.activated == [] and _checked(switch) == [2] and made.told == []


def test_a_use_shows_once(made, monkeypatch, pump):
    seen = []
    real = ConfigurationSwitch._show

    def show(self):
        seen.append(1)
        real(self)

    monkeypatch.setattr(ConfigurationSwitch, "_show", show)
    made.table()
    switch = made.make()
    seen.clear()
    switch._next.click()
    assert seen == [1] and not switch._timer.isActive()
    pump(0.05)
    assert seen == [1]


def test_two_quick_clicks_at_the_last_but_one(made):
    made.table()
    assert made.panel.activate(1)
    switch = made.make()
    made.activated.clear()
    switch._next.click()
    assert not switch._next.isEnabled()
    switch._next.click()
    assert made.activated == [2] and made.told == []


def test_eight_configurations(made):
    names = tuple(f"n{i}" for i in range(1, 9))
    made.table(names)
    switch = made.make()
    assert _listed(switch) == list(names)
    switch._actions[7].trigger()
    assert made.activated == [7] and switch._name.text() == "Config 8/8: n8 \u25be"
    assert _gap(made.connector) == made.panel.table().gaps[7][0]
    made.table()
    assert _listed(switch) == list(NAMES)


# -- refusals -----------------------------------------------------------------


@pytest.mark.parametrize("by", ["arrow", "list"])
@pytest.mark.parametrize("why", ["optimizer", "dialog"])
def test_a_refused_switch_is_told_once(made, monkeypatch, why, by):
    made.table()
    switch = made.make()
    use = switch._next.click if by == "arrow" else switch._actions[1].trigger
    dialog = QDialog()
    try:
        if why == "optimizer":
            monkeypatch.setattr(made.connector, "is_optimization_running", lambda: True)
            reason = "An optimization is running."
        else:
            dialog.setModal(True)
            dialog.show()
            reason = "Close the open dialog first."
        use()
    finally:
        dialog.close()
    # the check and the text were right again when it was told
    assert made.told == [(reason, [0], "Config 1/3: wide \u25be")]
    assert made.panel.active() == 0 and made.activated == []
    assert _checked(switch) == [0] and switch._name.text() == "Config 1/3: wide \u25be"


def test_a_tell_that_raises_is_logged(made, monkeypatch, raised, caplog):
    def tell(reason):
        raise ValueError("no toast")

    made.table()
    switch = made.make(tell=tell)
    with monkeypatch.context() as patch:
        patch.setattr(made.connector, "is_optimization_running", lambda: True)
        switch._next.click()
    assert raised == [] and "no toast" in caplog.text
    switch._next.click()
    assert made.activated == [1]


def test_no_tell_is_fine(made, monkeypatch, raised):
    made.table()
    switch = made.make(tell=None)
    monkeypatch.setattr(made.connector, "is_optimization_running", lambda: True)
    switch._next.click()
    assert raised == [] and switch._name.text() == "Config 1/3: wide \u25be"


# -- names --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "button", "listed"),
    [
        ("x" * 20, "x" * 20, "x" * 20),
        ("x" * 21, "x" * 19 + "\u2026", "x" * 21),
        ("a" * 18 + "&bcdef", "a" * 18 + "&&\u2026", "a" * 18 + "&&bcdef"),
    ],
    ids=["twenty", "one more", "an ampersand at the cut"],
)
def test_names(made, name, button, listed):
    switch = made.make()
    made.table((name, "other"))
    assert switch._name.text() == f"Config 1/2: {button} \u25be"
    assert switch._name.toolTip() == name
    assert _listed(switch)[0] == listed


def _reads(label):
    """What a label shows: its text read the way Qt reads it."""
    text = label.text()
    if label.textFormat() == Qt.TextFormat.PlainText:
        return text
    if not QtGuiQt.mightBeRichText(text):
        return text
    document = QTextDocument()
    document.setHtml(text)
    return document.toPlainText().replace("\xa0", " ")


def _tip(qapp, pump_until, widget):
    """The label Qt shows the tooltip of ``widget`` in."""

    def tips():
        return [
            w
            for w in qapp.allWidgets()
            if w.metaObject().className() == "QTipLabel" and w.isVisible()
        ]

    QToolTip.hideText()
    assert pump_until(lambda: not tips(), TIMEOUT)
    at = QPoint(3, 3)
    event = QHelpEvent(QEvent.Type.ToolTip, at, widget.mapToGlobal(at))
    qapp.sendEvent(widget, event)
    assert pump_until(lambda: len(tips()) == 1, TIMEOUT)
    return tips()[0]


MARKUP = ["<b>x</b>", "a &lt; <i>b</i>", "a &lt; b", "R&D", "x<y"]


@pytest.mark.parametrize("name", MARKUP)
def test_a_name_in_the_tooltip_is_not_markup(made, qapp, pump_until, name):
    switch = made.make()
    made.table((name, "other"))
    assert _reads(_tip(qapp, pump_until, switch._name)) == name
    QToolTip.hideText()


@pytest.mark.parametrize("name", ["<b>tele</b>", "a &lt; b", "R&D"])
def test_a_name_in_a_toast_is_not_markup(
    shown_window,  # noqa: F811
    tmp_path,
    make_viewer,
    monkeypatch,
    pump_until,
    name,
):
    connector = shown_window.connector
    toasts = connector.toast_manager  # the window's own
    viewer = make_viewer(tmp_path)
    connector.load_optic_from_object(CookeTriplet())
    table = _table(connector, ("wide", name))
    viewer._panel.set_table(table)
    assert pump_until(lambda: viewer._switch._next.isEnabled(), TIMEOUT)
    updater = connector.get_optic().updater
    real = updater.set_thickness

    def refusing(value, surface):
        if surface == 2 and value == table.gaps[1][0]:
            raise ValueError("no")
        real(value, surface)

    monkeypatch.setattr(updater, "set_thickness", refusing)
    before = list(toasts._stack)
    viewer._switch._next.click()
    new = [toast for toast in toasts._stack if toast not in before]
    try:
        assert len(new) == 1
        reason = f"Surface 2 does not take the gap of {name}."
        assert reason in [_reads(label) for label in new[0].findChildren(QLabel)]
    finally:
        for toast in new:
            toasts._dismiss(toast, animated=False)
            _delete(toast)


def test_white_space_in_a_name_is_one_blank(made, pump):
    switch = made.make()
    made.table(("wide", "other"))
    pump(0.05)
    height = switch.sizeHint().height()
    made.table(("a\nb \t\r\n c", "other"))
    pump(0.05)
    assert switch._name.text() == "Config 1/2: a b c \u25be"
    assert _listed(switch) == ["a b c", "other"]
    assert switch.sizeHint().height() == height


# -- what changed before the switch looked ------------------------------------


@pytest.mark.parametrize("change", ["names", "active", "no table", "no fit"])
@pytest.mark.parametrize("by", ["arrow", "list"])
def test_a_use_of_an_old_picture_only_shows_the_new_one(made, change, by):
    made.table()
    assert made.panel.activate(1)
    switch = made.make()
    made.activated.clear()
    if change == "names":
        a, b = _gap(made.connector, 2), _gap(made.connector, 4)
        rows = ((a - 2, b), (a, b), (a + 2, b))
        made.panel.set_table(ConfigurationTable(("p", "q", "r"), SURFACES, rows), 1)
    elif change == "active":
        assert made.panel.activate(2)
        made.activated.clear()
    elif change == "no table":
        made.panel.clear()
    else:
        made.connector.add_surface(3)
    assert switch._timer.isActive()
    before = made.panel.active(), _gap(made.connector)
    if by == "arrow":
        switch._previous.click()
    else:
        switch._actions[0].trigger()
    assert made.activated == [] and made.told == []
    assert (made.panel.active(), _gap(made.connector)) == before
    assert not switch._timer.isActive()
    want = {
        "names": "Config 2/3: q \u25be",
        "active": "Config 3/3: tele \u25be",
        "no table": "Config 1/1 \u25be",
        "no fit": "Config 2/3: middle \u25be",
    }
    assert switch._name.text() == want[change]


def _open(switch):
    switch._menu.popup(QPoint(10, 10))
    assert switch._menu.isVisible()


def test_an_open_list_follows_the_table(made):
    made.table()
    switch = made.make()
    _open(switch)
    made.connector.set_surface_data(2, made.connector.COL_THICKNESS, "9.0")
    made.turn()
    assert switch._menu.isVisible() and _checked(switch) == [0]
    assert made.panel.activate(1)
    made.turn()
    assert switch._menu.isVisible() and _checked(switch) == [1]
    made.table(("p", "q", "r"))
    assert not switch._menu.isVisible()
    _open(switch)
    made.panel.clear()
    made.turn()
    assert not switch._menu.isVisible()
    made.table()
    _open(switch)
    made.connector.add_surface(3)
    made.turn()
    assert not switch._menu.isVisible()


def test_a_choice_whose_slot_takes_the_table_away(made, raised):
    made.table()
    switch = made.make()
    made.panel.activated.connect(lambda _: made.panel.clear())
    _open(switch)
    switch._actions[1].trigger()
    assert raised == [] and not switch._menu.isVisible()
    assert _shown(switch) == NONE


# -- letting go ---------------------------------------------------------------


def _links(panel):
    return panel.receivers(SIGNAL("tableChanged()"))


def test_detach_stops_following(made, raised):
    made.table()
    before = _links(made.panel)
    switch = made.make()
    assert _links(made.panel) == before + 1
    assert made.panel.activate(1) and switch._timer.isActive()
    _open(switch)
    switch.detach()
    switch.detach()
    assert not switch._menu.isVisible() and not switch._timer.isActive()
    assert _enabled(switch) == (False, False, False)
    assert _links(made.panel) == before
    made.activated.clear()
    switch._actions[2].trigger()
    switch._show()
    assert made.activated == [] and made.panel.active() == 1 and raised == []


@pytest.mark.parametrize("then", ["use", "detach"])
def test_a_panel_qt_has_deleted(made, raised, then):
    made.table()
    switch = made.make()
    _delete(made.panel)
    assert _enabled(switch)[1]  # it has not heard of it
    if then == "use":
        switch._show()
        switch._next.click()
        switch._actions[1].trigger()
    else:
        switch.detach()
        switch.detach()
    assert raised == []


def test_a_switch_qt_has_deleted_detaches(made, raised):
    made.table()
    switch = made.make()
    _delete(switch)
    switch.detach()
    made.panel.set_table(_table(made.connector))
    assert raised == []


# -- the place in the window --------------------------------------------------


def _bar(window):
    return window.custom_title_bar_widget


def _place(window, switch):
    return switch.mapTo(window, QPoint(0, 0)).x()


def test_it_stands_at_the_top_right_everywhere(
    shown_window,  # noqa: F811
    tmp_path,
    make_viewer,
    pump,
    pump_until,
):
    window, manager = shown_window, shown_window.panel_manager
    plain = window.saveState()  # a layout saved before there was a switch
    viewer = make_viewer(tmp_path)
    switch, bar = viewer._switch, _bar(window)
    pump(0.1)
    layout = bar.layout()
    assert layout.indexOf(switch) == layout.indexOf(bar.settings_button) - 1
    assert switch.isVisible()
    assert switch.geometry().right() < bar.settings_button.geometry().x()
    # Open and Save are where Optiland put them: directly after the menus
    menus = layout.indexOf(bar.main_menu_bar)
    assert layout.indexOf(bar.open_button) == menus + 2  # Optiland's gap between
    assert layout.indexOf(bar.save_button) == menus + 3
    x = _place(window, switch)
    for key in manager.workspaces:
        manager.activate_workspace(key)
        pump(0.1)
        assert switch.isVisible() and _place(window, switch) == x, key
        assert layout.indexOf(switch) == layout.indexOf(bar.settings_button) - 1
    manager.activate_workspace("design")
    assert window.restoreState(plain)
    pump(0.1)
    assert switch.isVisible() and _place(window, switch) == x
    window.findChild(QDockWidget, "optivibe_multiconfig").close()
    pump(0.1)
    assert switch.isVisible() and _place(window, switch) == x


def test_it_is_clear_of_the_title_in_the_narrowest_window(
    shown_window,  # noqa: F811
    tmp_path,
    make_viewer,
    pump,
    pump_until,
):
    window = shown_window
    viewer = make_viewer(tmp_path)
    switch, bar = viewer._switch, _bar(window)
    before = window.minimumSizeHint().width()
    window.connector.load_optic_from_object(CookeTriplet())
    viewer._panel.set_table(_table(window.connector, ("W" * 20, "tele")))
    # the smallest width grows with the name
    assert pump_until(lambda: window.minimumSizeHint().width() > before, TIMEOUT)
    pump(0.1)
    window.resize(1, 800)  # Qt stops at the smallest width
    pump(0.3)
    assert window.width() < 1600
    assert switch.isVisible() and switch.width() >= switch.sizeHint().width()
    name = bar.project_label.geometry()
    assert name.width() == 0 or name.right() < switch.geometry().x()


def _titled(made, pump):
    """A title bar of Optiland's own with a switch on it, at any width."""
    holder = QWidget()
    menus = QMenuBar()
    menus.addMenu("File")
    bar = CustomTitleBar(menus, holder)
    switch = made.make()
    layout = bar.layout()
    layout.insertWidget(layout.indexOf(bar.settings_button), switch)
    bar.resize(1600, 40)
    holder.resize(1600, 40)
    holder.show()
    pump(0.1)
    return holder, bar, switch


def _room(bar, switch):
    """From Save to ``switch``, with Optiland's gap on both sides."""
    left = bar.save_button.geometry().right() + 16
    return left, max(left, switch.geometry().left() - 16)


def _wanted(label):
    return label.fontMetrics().horizontalAdvance(label.text()) + 8


def _is_clear(bar, switch):
    label = bar.project_label
    left, right = _room(bar, switch)
    place = label.geometry()
    assert place.width() == min(_wanted(label), right - left), place
    if place.width():
        assert left <= place.x() and place.x() + place.width() <= right, place


LONG = "a_rather_long_lens_file_name_of_a_zoom.json"
WIDE_NAMES = ("W" * 20, "tele", "wide")


@pytest.mark.parametrize("long_first", [True, False], ids=["long first", "short first"])
def test_the_file_name_stays_clear_of_the_switch(made, pump, long_first):
    holder, bar, switch = _titled(made, pump)
    label = bar.project_label
    switch.keep_clear(bar)
    names = [LONG, "a.json"] if long_first else ["a.json", LONG]
    made.table()
    pump(0.05)
    narrow = switch.sizeHint().width()
    for width in (1600, 800, 250, 800, 1600):
        bar.resize(width, 40)
        pump(0.05)
        for name in names:
            bar.set_project_name(name)  # no resize, no turn of the event loop
            _is_clear(bar, switch)
        for table in (WIDE_NAMES, NAMES):
            made.table(table)
            pump(0.05)
            assert (switch.sizeHint().width() > narrow) == (table == WIDE_NAMES)
            _is_clear(bar, switch)
    bar.set_project_name(LONG)
    assert label.width() == _wanted(label)  # centered, with room to spare
    assert label.x() == (bar.width() - label.width()) // 2
    bar.resize(250, 40)
    pump(0.05)
    assert label.width() == 0
    holder.hide()


def test_a_switch_that_grows_under_a_centered_name(made, pump):
    # Optiland has no reason to move the name, so only the switch can tell
    holder, bar, switch = _titled(made, pump)
    switch.keep_clear(bar)
    label = bar.project_label
    bar.set_project_name(LONG)
    made.table(WIDE_NAMES)
    pump(0.05)
    wide = switch.sizeHint().width()
    made.table()
    pump(0.05)
    narrow = switch.sizeHint().width()
    after = bar.width() - switch.geometry().right() - 1
    # centered, the name is clear of the narrow switch and under the wide one
    bar.resize(label.width() + 2 * after + 32 + narrow + wide, 40)
    pump(0.05)
    centered = (bar.width() - label.width()) // 2
    assert label.x() == centered
    made.table(WIDE_NAMES)
    pump(0.05)
    _is_clear(bar, switch)
    assert label.x() < centered
    made.table()
    pump(0.05)
    assert label.x() == centered
    holder.hide()


def test_the_name_is_placed_at_the_call(made, pump):
    holder, bar, switch = _titled(made, pump)
    made.table(WIDE_NAMES)
    bar.resize(800, 40)
    pump(0.05)
    bar.set_project_name(LONG * 2)
    left, right = _room(bar, switch)
    assert bar.project_label.geometry().right() >= right  # under the switch
    switch.keep_clear(bar)
    _is_clear(bar, switch)
    holder.hide()


def _optilands_width(bar):
    """The width Optiland gives the file name: from Save to the settings."""
    right = bar.settings_button.geometry().left() - 16
    left = bar.save_button.geometry().right() + 16
    return min(_wanted(bar.project_label), max(0, right - left))


@pytest.mark.parametrize("panel_gone", [False, True], ids=["panel", "no panel"])
def test_a_detached_switch_places_no_name(made, pump, raised, panel_gone):
    holder, bar, switch = _titled(made, pump)
    label = bar.project_label
    switch.keep_clear(bar)
    bar.set_project_name(LONG * 4)
    if panel_gone:
        _delete(made.panel)
    switch.detach()
    for width in (1000, 800):
        bar.resize(width, 40)
        pump(0.05)
        assert label.width() == _optilands_width(bar)
        assert label.width() > _room(bar, switch)[1] - _room(bar, switch)[0]
    place = label.geometry()
    switch.resize(60, 32)
    switch.move(300, 4)
    pump(0.05)
    assert label.geometry() == place
    switch.setParent(None)
    pump(0.05)
    assert label.width() == _optilands_width(bar) and raised == []
    holder.hide()


class Counted(ConfigurationSwitch):
    """A switch that counts the events of others it sees."""

    def eventFilter(self, watched, event):  # noqa: N802
        """Count the user events."""
        if event.type() == QEvent.Type.User:
            self.seen = getattr(self, "seen", 0) + 1
        return super().eventFilter(watched, event)


def test_a_second_bar_lets_the_first_go(made, pump):
    holder, bar, _ = _titled(made, pump)
    switch = Counted(made.panel)
    bar.layout().insertWidget(bar.layout().indexOf(bar.settings_button), switch)
    pump(0.1)
    label = bar.project_label

    def heard():
        switch.seen = 0
        QApplication.sendEvent(label, QEvent(QEvent.Type.User))
        return switch.seen

    switch.keep_clear(bar)
    switch.keep_clear(bar)
    assert heard() == 1
    # a plain stand-in for another bar, with the three attributes
    other = QWidget()
    other.project_label, other.save_button = QLabel(other), QWidget(other)
    switch.keep_clear(other)
    assert heard() == 0
    switch.move(500, 4)
    label.setGeometry(0, 0, 7, 7)
    switch.resize(60, 32)
    pump(0.05)
    assert label.geometry().getRect() == (0, 0, 7, 7)  # no longer placed
    switch.detach()
    _delete(switch)
    holder.hide()


@pytest.mark.parametrize("attribute", ["project_label", "save_button"])
@pytest.mark.parametrize("how", ["none", "absent"])
def test_a_bar_without_a_name_or_save_is_left_alone(made, raised, attribute, how):
    bar = QWidget()
    bar.project_label, bar.save_button = QLabel(bar), QWidget(bar)
    bar.project_label.setGeometry(0, 0, 7, 7)
    label = bar.project_label
    if how == "none":
        setattr(bar, attribute, None)
    else:
        delattr(bar, attribute)
    switch = made.make()
    switch.keep_clear(bar)
    switch.resize(60, 32)
    switch.move(3, 3)
    QApplication.sendEvent(label, QEvent(QEvent.Type.Resize))
    switch.detach()
    assert label.geometry().getRect() == (0, 0, 7, 7) and raised == []


@pytest.mark.parametrize("gone", ["label", "switch", "bar"])
def test_what_qt_deletes_first_is_no_error(made, pump, raised, gone):
    holder, bar, switch = _titled(made, pump)
    switch.keep_clear(bar)
    if gone == "label":
        # a stand-in: Optiland's own bar raises at its next layout without its label
        plain = QWidget()
        plain.project_label, plain.save_button = QLabel(plain), QWidget(plain)
        switch.keep_clear(plain)
        _delete(plain.project_label)
        switch.resize(60, 32)
        switch.move(3, 3)
        switch.keep_clear(plain)
    elif gone == "switch":
        _delete(switch)
        bar.resize(700, 40)
        bar.set_project_name("b.json")
    else:
        _delete(bar)
    pump(0.05)
    switch.detach()
    switch.detach()
    assert raised == []
    holder.hide()


def _mouse(kind, target, at, button, buttons):
    where = target.mapToGlobal(at)
    event = QMouseEvent(
        kind, at, where, button, buttons, Qt.KeyboardModifier.NoModifier
    )
    QApplication.sendEvent(target, event)


def _drag(window, target, at):
    """Press on ``target``, pull past the drag distance, let go."""
    left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    far = at + QPoint(QApplication.startDragDistance() + 40, 20)
    _mouse(QEvent.Type.MouseButtonPress, target, at, left, left)
    _mouse(QEvent.Type.MouseMove, target, far, none, left)
    _mouse(QEvent.Type.MouseMove, target, far + QPoint(10, 0), none, left)
    _mouse(QEvent.Type.MouseButtonRelease, target, far, left, none)


@pytest.mark.parametrize("enabled", [True, False])
def test_a_drag_from_a_button_does_not_move_the_window(
    shown_window,  # noqa: F811
    tmp_path,
    make_viewer,
    pump,
    enabled,
):
    window = shown_window
    viewer = make_viewer(tmp_path)
    switch, bar = viewer._switch, _bar(window)
    window.connector.load_optic_from_object(CookeTriplet())
    if enabled:
        viewer._panel.set_table(_table(window.connector))
    pump(0.2)
    window.resize(1200, 800)
    window.move(0, 0)
    pump(0.2)
    start = window.pos()
    for button in _buttons(switch):
        if button is switch._name and enabled:
            continue  # its press opens the list and waits there
        if button is switch._previous and enabled:
            viewer._panel.activate(1)
            pump(0.05)
        assert button.isEnabled() is enabled
        _drag(window, button, button.rect().center())
        pump(0.05)
        assert window.pos() == start, button
    # the same drag on the bar itself does move it
    empty = QPoint(bar.save_button.geometry().right() + 20, bar.height() // 2)
    assert bar.childAt(empty) is None
    _drag(window, bar, empty)
    pump(0.05)
    assert window.pos() != start
    window.move(start)


@pytest.mark.focus
def test_no_button_takes_the_focus(qapp, made, pump_until):
    made.table()
    holder = QWidget()
    layout = QVBoxLayout(holder)
    edit = QLineEdit()
    switch = made.make()
    layout.addWidget(edit)
    layout.addWidget(switch)
    holder.show()
    holder.activateWindow()
    edit.setFocus()
    assert pump_until(lambda: qapp.focusWidget() is edit, TIMEOUT)
    for button, active in ((switch._next, 1), (switch._previous, 0)):
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        assert made.panel.active() == active
        assert qapp.focusWidget() is edit
    opened = []

    def close():
        opened.append(switch._menu.isVisible())
        switch._menu.close()

    QTimer.singleShot(50, close)  # the press waits in the list until then
    QTest.mouseClick(switch._name, Qt.MouseButton.LeftButton)
    assert pump_until(lambda: opened, TIMEOUT)
    assert opened == [True] and qapp.focusWidget() is edit
    assert all(b.focusPolicy() == Qt.FocusPolicy.NoFocus for b in _buttons(switch))
    layout.removeWidget(switch)
    switch.setParent(None)
    holder.hide()


# -- with the viewer ----------------------------------------------------------


def _switches(window):
    return _bar(window).findChildren(ConfigurationSwitch)


@pytest.mark.parametrize("twice", [False, True])
def test_shutdown_takes_the_switch_away(
    watch_window, tmp_path, make_viewer, raised, twice, pump
):
    bar = _bar(watch_window)
    place = bar.layout().indexOf(bar.settings_button)
    watch_window.show()
    try:
        viewer = make_viewer(tmp_path)
        switch, panel = viewer._switch, viewer._panel
        watch_window.connector.load_optic_from_object(CookeTriplet())
        panel.set_table(_table(watch_window.connector))
        pump(0.05)
        assert switch.isVisible()
        assert panel.activate(1) and switch._timer.isActive()
        viewer.shutdown()
        if twice:
            viewer.shutdown()
        # before Qt has deleted anything
        assert isValid(switch) and not switch.isVisible()
        assert bar.layout().indexOf(switch) == -1
        assert not switch._timer.isActive()
        assert bar.layout().indexOf(bar.settings_button) == place
        assert viewer._switch is None and _links(panel) == 0
        pump(0.05)
        assert not isValid(switch) and raised == []
    finally:
        watch_window.hide()


@pytest.mark.parametrize("fails", ["before the panel", "behind the switch"])
def test_a_start_that_fails_leaves_no_switch(
    watch_window, tmp_path, monkeypatch, pump, fails
):
    bar = _bar(watch_window)
    pump(0.05)  # what earlier tests left to be deleted
    place = bar.layout().indexOf(bar.settings_button)

    def fail(*args, **kwargs):
        raise RuntimeError("no start")

    if fails == "before the panel":
        monkeypatch.setattr(panel_module, "MultiConfigurationPanel", fail)
    else:
        monkeypatch.setattr(viewer_module.WatchViewer, "_join_built_docks", fail)
    with pytest.raises(RuntimeError, match="no start"):
        viewer_module.WatchViewer(tmp_path, watch_window.connector, watch_window)
    assert bar.layout().indexOf(bar.settings_button) == place
    pump(0.05)
    assert _switches(watch_window) == []


def test_a_start_that_fails_to_place_the_switch(
    watch_window, tmp_path, monkeypatch, pump
):
    layout = _bar(watch_window).layout()
    held = []

    def fail(index, widget):
        held.append(widget)
        raise RuntimeError("no place")

    monkeypatch.setattr(layout, "insertWidget", fail)
    with pytest.raises(RuntimeError, match="no place"):
        viewer_module.WatchViewer(tmp_path, watch_window.connector, watch_window)
    pump(0.05)
    assert len(held) == 1 and not isValid(held[0])


@pytest.mark.parametrize("missing", ["title bar", "settings button"])
def test_a_window_without_that_bar_has_no_switch(
    watch_window, tmp_path, make_viewer, monkeypatch, missing
):
    if missing == "title bar":
        monkeypatch.setattr(watch_window, "custom_title_bar_widget", None)
    else:
        monkeypatch.setattr(_bar(watch_window), "settings_button", None)
    viewer = make_viewer(tmp_path)
    assert viewer._switch is None and viewer._panel is not None
    viewer.shutdown()


def test_a_title_bar_qt_has_deleted_stops_nothing(make_window, tmp_path, raised):
    window = make_window()
    viewer = viewer_module.WatchViewer(tmp_path, window.connector, window)
    state = viewer._panel.state
    assert viewer._switch is not None and state.on_change is not None
    # This test deletes the title bar, which the program never does: take the slot
    # that fills the recent-files menu, which goes with the bar, out of use first,
    # so that nothing speaks to it later.
    window.home_controller.recent_menu = None
    _delete(_bar(window))
    viewer.shutdown()
    window.home_controller.recents.changed.emit()
    assert state.on_change is None and viewer._switch is None and raised == []


def test_a_zoom_of_the_agent_shows_at_the_top(rig, pump_until):  # noqa: F811
    rig.start()
    switch = rig.viewer._switch
    rig.send(_event())
    assert pump_until(lambda: switch._name.text() == "Config 1/3: wide \u25be", TIMEOUT)
    rig.send({"event": "lens", "optic": _lens()})
    assert pump_until(lambda: switch._name.text() == "Config 1/1 \u25be", TIMEOUT)


def test_a_followed_run_keeps_the_switch_steady(rig, pump_until, monkeypatch):  # noqa: F811
    rig.start()
    switch = rig.viewer._switch

    def turn():
        assert pump_until(lambda: not switch._timer.isActive(), TIMEOUT)

    rig.send(_event())
    turn()
    texts = []
    real = switch._name.setText

    def record(text):
        texts.append(text)
        real(text)

    monkeypatch.setattr(switch._name, "setText", record)
    steps = [[[a + 0.25 * k, b] for a, b in ROWS] for k in range(1, 4)]
    _open(switch)
    rig.send(_event(gaps=steps[0]))
    turn()
    assert switch._menu.isVisible()
    switch._menu.close()
    switch._actions[2].trigger()  # the person, from the top
    _open(switch)
    for gaps in steps[1:]:
        rig.send(_event(gaps=gaps))
        turn()
        assert rig.state().active == 2 and rig.screen() == gaps[2]
        assert switch._name.text() == "Config 3/3: tele \u25be" and _checked(
            switch
        ) == [2]
        assert switch._menu.isVisible()
    assert texts and "Config 1/1 \u25be" not in texts
    switch._menu.close()


@pytest.mark.parametrize("toasts", [True, False])
def test_a_refusal_at_the_top_is_a_toast(
    rig,  # noqa: F811
    pump_until,
    monkeypatch,
    raised,
    caplog,
    toasts,
):
    rig.start()
    switch = rig.viewer._switch
    rig.send(_event())
    assert pump_until(lambda: switch._next.isEnabled(), TIMEOUT)
    seen: list = []
    if toasts:
        notify = rig.connector.toast_manager
        monkeypatch.setattr(notify, "notify", lambda *args: seen.append(args))
    else:
        monkeypatch.setattr(rig.connector, "toast_manager", None)
    monkeypatch.setattr(rig.connector, "is_optimization_running", lambda: True)
    switch._next.click()
    assert seen == ([("An optimization is running.", "info")] if toasts else [])
    assert raised == [] and "could not be told" not in caplog.text


@pytest.mark.parametrize("theme", ["dark", "light"])
@pytest.mark.parametrize("table", [True, False], ids=["a table", "no table"])
def test_qt_draws_no_triangle_over_the_text(
    shown_window,  # noqa: F811
    tmp_path,
    make_viewer,
    pump,
    pump_until,
    theme,
    table,
):
    from optiland_gui.config import THEME_DARK_PATH, THEME_LIGHT_PATH

    window = shown_window
    window.switch_theme(THEME_DARK_PATH if theme == "dark" else THEME_LIGHT_PATH)
    try:
        viewer = make_viewer(tmp_path)
        button = viewer._switch._name
        window.connector.load_optic_from_object(CookeTriplet())
        if table:
            viewer._panel.set_table(_table(window.connector))
        pump(0.3)
        text = "Config 1/3: wide \u25be" if table else "Config 1/1 \u25be"
        _settled(pump_until, button, text)
        seen = button.grab().toImage()
        menu = button.menu()
        button.setMenu(None)
        without = button.grab().toImage()
        button.setMenu(menu)
        assert seen == without
    finally:
        window.switch_theme(THEME_DARK_PATH)


# -- the painting -------------------------------------------------------------


def _settled(pump_until, button, text):
    """Wait until ``button`` shows ``text`` whole.

    A time alone does not do: the text is set in one turn of the event loop and
    the button widens in a later one, and the wait may end between the two.
    """

    def whole():
        return button.text() == text and button.width() >= button.sizeHint().width()

    assert pump_until(whole, TIMEOUT), (
        f"text {button.text()!r}, wanted {text!r}, "
        f"width {button.width()}, hint {button.sizeHint().width()}"
    )


def _ink(button):
    """The painted color that stands out most from the button's own ground."""
    image = picture(button)
    ground = image.pixelColor(3, button.height() // 2)

    def far(color):
        parts = ("red", "green", "blue")
        return sum(abs(getattr(color, p)() - getattr(ground, p)()) for p in parts)

    inner = (
        image.pixelColor(x, y)
        for x in range(4, button.width() - 4)
        for y in range(6, button.height() - 6)
    )
    return max(inner, key=far)


def _apart(one, other):
    return sum(abs(a - b) for a, b in zip(one.getRgb(), other.getRgb(), strict=True))


def test_the_look_in_both_themes(
    shown_window,  # noqa: F811
    tmp_path,
    make_viewer,
    pump,
    pump_until,
):
    from optiland_gui.config import THEME_DARK_PATH, THEME_LIGHT_PATH

    window = shown_window
    window.switch_theme(THEME_DARK_PATH)
    try:
        viewer = make_viewer(tmp_path)
        switch = viewer._switch
        previous, forward, listed = _buttons(switch)
        window.connector.load_optic_from_object(CookeTriplet())
        viewer._panel.set_table(_table(window.connector))
        assert viewer._panel.activate(1)
        usable = {}
        for theme in (THEME_DARK_PATH, THEME_LIGHT_PATH, THEME_DARK_PATH):
            window.switch_theme(theme)
            pump(0.3)
            _settled(pump_until, listed, "Config 2/3: middle \u25be")
            assert switch.layout().spacing() == 4
            assert [b.property("variant") for b in _buttons(switch)] == [
                "secondary"
            ] * 3
            assert [b.height() for b in _buttons(switch)] == [32] * 3
            assert (previous.width(), forward.width()) == (34, 34)
            assert listed.font().weight() == QFont.Weight.DemiBold
            assert listed.sizeHint().height() <= 32
            names = [previous.accessibleName(), forward.accessibleName()]
            assert names == [BACK, ON]
            usable[theme] = [_ink(button) for button in _buttons(switch)]
            for button, ink in zip(_buttons(switch), usable[theme], strict=True):
                button.setEnabled(False)  # nothing but this
                greyed = _ink(button)
                button.setEnabled(True)
                assert _apart(ink, greyed) > 60, (theme, button, ink, greyed)
            # a filled triangle: wide at its base, gone off the axis at its tip
            for button, tip in ((previous, -1), (forward, 1)):
                image = picture(button)
                x, y = button.width() // 2, button.height() // 2
                ink = _ink(button)
                base = image.pixelColor(x - 3 * tip, y - 4)
                point = image.pixelColor(x + 3 * tip, y - 4)
                assert _apart(base, ink) < 30, (theme, tip, base, ink)
                assert _apart(point, ink) > 60, (theme, tip, point, ink)
        for one, other in zip(
            usable[THEME_DARK_PATH], usable[THEME_LIGHT_PATH], strict=True
        ):
            assert _apart(one, other) > 60
    finally:
        window.switch_theme(THEME_DARK_PATH)


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_it_is_painted_as_the_title_bar(
    shown_window,  # noqa: F811
    tmp_path,
    make_viewer,
    pump,
    theme,
):
    from optiland_gui.config import THEME_DARK_PATH, THEME_LIGHT_PATH

    window = shown_window
    window.switch_theme(THEME_DARK_PATH if theme == "dark" else THEME_LIGHT_PATH)
    try:
        viewer = make_viewer(tmp_path)
        switch, bar = viewer._switch, _bar(window)
        window.connector.load_optic_from_object(CookeTriplet())
        viewer._panel.set_table(_table(window.connector))
        pump(0.3)
        image = picture(bar)

        def color(x, y):
            return image.pixelColor(x, y)

        empty = color(bar.save_button.geometry().right() + 20, 3)
        place = switch.geometry()
        assert color(place.x() + 2, place.center().y()).name() == empty.name()
        for button in _buttons(switch):
            edge = button.mapTo(bar, QPoint(0, button.height() // 2))
            assert color(edge.x(), edge.y()).name() != empty.name(), button  # framed
            inside = button.mapTo(bar, QPoint(3, button.height() // 2))
            seen = color(inside.x(), inside.y()).lightness()
            assert seen < 100 if theme == "dark" else seen > 180, button

        def back(menu):
            menu.popup(QPoint(20, 60))
            pump(0.1)
            grab = menu.grab().toImage()
            picked = grab.pixelColor(grab.width() - 6, 3).name()
            menu.close()
            return picked

        other = next(a.menu() for a in bar.main_menu_bar.actions() if a.menu())
        assert back(switch._menu) == back(other)
    finally:
        window.switch_theme(THEME_DARK_PATH)
