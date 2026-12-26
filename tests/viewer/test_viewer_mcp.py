"""Tests of the viewer's "MCP" dock, its Listen toggle, menus and tab.

Same fixtures as ``test_viewer.py``: one shared ``MainWindow``, a fresh
``WatchViewer`` per test, a plain-socket fake agent, bounded pumping. The
fake sockets are ended with ``shutdown`` before ``close`` (Linux needs it).
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from optiland_gui.config import THEME_DARK_PATH, THEME_LIGHT_PATH  # noqa: E402
from PySide6.QtCore import (  # noqa: E402
    QCoreApplication,
    QEvent,
    QPoint,
    QRect,
    Qt,
)
from PySide6.QtGui import QAction, QColor  # noqa: E402
from PySide6.QtNetwork import QAbstractSocket  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QDockWidget,
    QFrame,
    QLabel,
    QMainWindow,
    QMenuBar,
    QPushButton,
    QScrollArea,
    QTabBar,
    QToolBar,
)

from fakeagent import TOKEN, FakeAgent, write_json  # noqa: E402
from isolate import isolate_settings  # noqa: E402
from optivibe_optiland import viewer as viewer_module  # noqa: E402
from optivibe_optiland.viewer import _NO_PENDING, STOP_HINT  # noqa: E402
from optivibe_optiland.watch import PORT_FILE_NAME, PROTOCOL  # noqa: E402

TIMEOUT = 20.0


def _port_file(root: Path) -> dict:
    """The port file's fields as the viewer wrote them."""
    return json.loads((root / PORT_FILE_NAME).read_text(encoding="utf-8"))


def _mcp_menus(window) -> list:
    """Every top-level menu-bar action titled ``MCP``."""
    return list(
        dict.fromkeys(
            top
            for bar in _bars(window)
            for top in bar.actions()
            if top.menu() is not None and top.text().replace("&", "") == "MCP"
        )
    )


def _menus_holding(window, toggle) -> list:
    """The titles, sorted, of every top-level menu that holds ``toggle``."""
    tops = dict.fromkeys(top for bar in _bars(window) for top in bar.actions())
    return sorted(
        top.text().replace("&", "")
        for top in tops
        if top.menu() is not None and toggle in top.menu().actions()
    )


def _bars(window) -> list:
    """Every menu bar the window owns (Optiland keeps its own, not menuBar())."""
    return [window.menuBar(), *window.findChildren(QMenuBar)]


def _front(widget) -> bool:
    """Whether a shown window paints ``widget``: false for a tab behind another."""
    return not widget.visibleRegion().isEmpty()


def _tab_bar_above(window, dock) -> QTabBar:
    """The tab bar sitting on top of ``dock``.

    Found by place: the shared window keeps the tab bars of earlier viewers'
    docks around, so the MCP tab's text alone does not name one bar. After
    restoring a saved layout Qt also leaves unused tab bars under the one in
    use, so only the bar a click would reach counts.
    """
    (bar,) = [
        bar
        for bar in window.findChildren(QTabBar)
        if _front(bar)
        and abs(bar.geometry().bottom() + 1 - dock.geometry().top()) <= 2
        and window.childAt(bar.mapTo(window, bar.rect().center())) == bar
    ]
    return bar


@pytest.fixture
def shown_window(watch_window, pump, pump_until):
    """The shared window, shown at a fixed size for one test, then hidden."""
    # Optiland saves a layout on every switch; without this a test would
    # start from the layout an earlier one left behind
    watch_window.panel_manager.clear_saved_auto_layouts()
    watch_window.show()
    pump(0.2)  # the first show fits the window to the screen; resize after it
    watch_window.resize(1600, 1000)
    # Optiland lays the docks out again a moment after a resize, when it
    # changes the size class: a test that measures them starts after that
    assert pump_until(
        lambda: watch_window.panel_manager.size_class == "regular", TIMEOUT
    )
    pump()
    # the resize saves what the test before left: the docks are laid out anew
    watch_window.panel_manager.activate_workspace("design", use_saved=False)
    watch_window.panel_manager.clear_saved_auto_layouts()
    pump()
    yield watch_window
    watch_window.panel_manager.activate_workspace("design")
    watch_window.hide()
    watch_window.panel_manager.clear_saved_auto_layouts()


def _show_action(window):
    """The one action of the top-level MCP menu."""
    (top,) = _mcp_menus(window)
    (show,) = top.menu().actions()
    return show


def _out_of_the_way(window, dock) -> bool:
    """Whether ``dock`` is hidden or a tab, never a panel with its own area."""
    return dock.isHidden() or bool(window.tabifiedDockWidgets(dock))


def _refused(port: int) -> bool:
    """Whether a connect to ``port`` is refused right now."""
    try:
        probe = socket.create_connection(("127.0.0.1", port), timeout=2.0)
    except OSError:
        return True
    probe.shutdown(socket.SHUT_RDWR)
    probe.close()
    return False


def test_the_dock_is_titled_mcp_and_shows_root_and_port(
    tmp_path, make_viewer, watch_window
):
    viewer = make_viewer(tmp_path)
    assert viewer.dock.windowTitle() == "MCP"
    assert viewer.root_label.text() == f"Root: {tmp_path.absolute()}"
    assert viewer.port_label.text() == f"Port: {viewer.port}"
    assert viewer.listen_button.isCheckable()
    assert viewer.listen_button.isChecked()
    assert viewer.connection_label.text() == "Waiting for agent..."
    assert viewer.dock.parent() is watch_window


def test_status_follows_the_link(tmp_path, make_viewer, make_agent, pump_until):
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    agent.hello()
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    assert re.fullmatch(
        r"Agent connected since \d\d:\d\d:\d\d", viewer.connection_label.text()
    )
    agent.close()
    assert pump_until(lambda: not viewer.connected, TIMEOUT)
    assert viewer.connection_label.text() == "Waiting for agent..."
    viewer.listen_button.click()
    assert viewer.connection_label.text() == "Not listening"
    assert viewer.port_label.text() == "Port: -"


def test_listen_off_removes_the_file_ends_the_link_and_refuses(
    tmp_path, make_viewer, make_agent, pump_until
):
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    agent.hello()
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    port = viewer.port
    viewer.listen_button.click()
    assert not viewer.listen_button.isChecked()
    assert not (tmp_path / PORT_FILE_NAME).exists()
    assert not viewer.connected
    assert pump_until(lambda: agent.is_closed, TIMEOUT), "the agent never saw EOF"
    assert _refused(port)
    assert viewer.connection_label.text() == "Not listening"
    assert viewer.run_state == "idle"
    assert not viewer.stop_button.isEnabled()


def test_listen_on_publishes_a_new_token_and_a_agent_can_link(
    tmp_path, make_viewer, make_agent, pump_until
):
    viewer = make_viewer(tmp_path)
    old_token = _port_file(tmp_path)["token"]
    viewer.listen_button.click()  # off
    viewer.listen_button.click()  # on
    assert viewer.listen_button.isChecked()
    fields = _port_file(tmp_path)
    assert fields["token"] != old_token
    assert fields["token"] == viewer.token
    assert fields["port"] == viewer.port
    assert fields["proto"] == PROTOCOL
    assert viewer.connection_label.text() == "Waiting for agent..."
    assert viewer.port_label.text() == f"Port: {viewer.port}"
    agent = FakeAgent(fields["port"], fields["token"])
    try:
        agent.hello()
        assert pump_until(lambda: viewer.connected, TIMEOUT)
    finally:
        agent.close()
    stale = FakeAgent(fields["port"], old_token)
    try:
        stale.hello()
        assert pump_until(lambda: stale.is_closed, TIMEOUT), "the old token worked"
    finally:
        stale.close()


def test_listen_on_stays_off_while_another_viewer_owns_the_root(
    tmp_path, make_viewer, pump_until
):
    viewer = make_viewer(tmp_path)
    viewer.listen_button.click()  # off: our file is gone
    rival = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    rival.bind(("127.0.0.1", 0))
    rival.listen(5)
    try:
        write_json(
            tmp_path / PORT_FILE_NAME,
            {"port": rival.getsockname()[1], "token": TOKEN, "proto": PROTOCOL},
        )
        before = (tmp_path / PORT_FILE_NAME).read_bytes()
        viewer.listen_button.click()  # on: refused
        assert not viewer.listen_button.isChecked()
        assert "another viewer is watching this root" in viewer.connection_label.text()
        assert viewer.port_label.text() == "Port: -"
        assert (tmp_path / PORT_FILE_NAME).read_bytes() == before
    finally:
        rival.close()


def test_listen_off_during_a_run_puts_stop_idle_and_sends_nothing(
    tmp_path, make_viewer, make_agent, pump_until, pump
):
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    agent.hello()
    agent.send({"event": "run", "state": "start"})
    assert pump_until(lambda: viewer.run_state == "running", TIMEOUT)
    assert viewer.stop_button.isEnabled()
    viewer.listen_button.click()
    assert viewer.run_state == "idle"
    assert not viewer.stop_button.isEnabled()
    assert viewer.stop_hint_label.text() == STOP_HINT
    assert pump_until(lambda: agent.is_closed, TIMEOUT)
    pump(0.1)
    assert agent.received_lines() == []


def test_view_holds_the_toggle_and_the_mcp_menu_shows_the_panel(
    tmp_path, make_viewer, watch_window
):
    viewer = make_viewer(tmp_path)
    toggle = viewer.dock.toggleViewAction()
    (top,) = _mcp_menus(watch_window)
    host = max(_bars(watch_window), key=lambda bar: len(bar.actions()))
    assert host.actions()[-1] == top
    (show,) = top.menu().actions()
    assert show is not toggle
    assert show.text() == "Show MCP panel"
    assert not show.isCheckable()
    assert toggle.text() == "Toggle MCP"
    assert viewer.dock.windowTitle() == "MCP"
    assert _menus_holding(watch_window, toggle) == ["View"]


def test_the_mcp_menu_shows_a_closed_dock(
    tmp_path, make_viewer, shown_window, pump, pump_until
):
    viewer = make_viewer(tmp_path)
    pump(0.2)  # the deferred tabbing runs first; a person cannot beat it
    toggle = viewer.dock.toggleViewAction()
    viewer.dock.close()
    assert pump_until(lambda: not toggle.isChecked(), TIMEOUT)
    _show_action(shown_window).trigger()
    assert pump_until(lambda: toggle.isChecked(), TIMEOUT)
    assert not viewer.dock.isHidden()


def test_shutdown_takes_the_menu_entry_away(tmp_path, watch_window, make_viewer):
    viewer = make_viewer(tmp_path)
    toggle = viewer.dock.toggleViewAction()
    viewer.shutdown()
    assert _mcp_menus(watch_window) == []
    assert _menus_holding(watch_window, toggle) == []


def test_the_dock_starts_as_a_tab_behind_the_surface_inspector(
    tmp_path, make_viewer, shown_window, pump, pump_until
):
    inspector = shown_window.panel_manager.surface_inspector_dock
    assert inspector.objectName() == "SurfaceInspectorDock"
    before = inspector.size()
    viewer = make_viewer(tmp_path)
    assert pump_until(
        lambda: inspector in shown_window.tabifiedDockWidgets(viewer.dock), TIMEOUT
    )
    pump(0.2)
    assert inspector in shown_window.tabifiedDockWidgets(viewer.dock)
    assert _front(inspector)
    assert not _front(viewer.dock)
    bar = _tab_bar_above(shown_window, inspector)
    assert bar.tabText(bar.currentIndex()) == inspector.windowTitle()
    # the tab strip is the only room the tab takes from the inspector
    assert abs(inspector.width() - before.width()) <= 10
    assert abs(inspector.height() + bar.height() - before.height()) <= 10


def test_a_viewer_built_before_show_starts_behind_the_inspector(
    tmp_path, qapp, watch_window, pump, pump_until, make_window
):
    # a host may attach the viewer to a window that is not shown yet
    watch_window.panel_manager.clear_saved_auto_layouts()
    window = make_window()
    window.panel_manager.activate_workspace("design")
    viewer = viewer_module.WatchViewer(tmp_path, window.connector, window)
    try:
        window.show()
        inspector = window.panel_manager.surface_inspector_dock
        assert pump_until(
            lambda: inspector in window.tabifiedDockWidgets(viewer.dock), TIMEOUT
        )

        def strips() -> list:
            """The painted tab strips that hold the panel's tab."""
            return [
                bar
                for bar in window.findChildren(QTabBar)
                if _front(bar) and "MCP" in [bar.tabText(i) for i in range(bar.count())]
            ]

        # Qt takes a moment to drop the strip it replaces
        assert pump_until(lambda: len(strips()) == 1, TIMEOUT), strips()
        pump(0.2)
        assert _front(inspector)
        assert not _front(viewer.dock)
        # one painted tab strip: none left stranded over the lens editor
        assert len(strips()) == 1
    finally:
        viewer.shutdown()
        window.hide()


def test_shutdown_before_the_first_event_turn_leaves_no_tab(
    tmp_path, make_viewer, watch_window, pump
):
    viewer = make_viewer(tmp_path)
    dock = viewer.dock
    viewer.shutdown()  # the deferred tabbing has not run yet
    areas = []
    dock.dockLocationChanged.connect(areas.append)
    pump(0.1)
    assert areas == []


def test_the_dock_does_not_force_its_neighbours_to_grow(tmp_path, make_viewer):
    viewer = make_viewer(tmp_path)
    smallest = viewer.dock.minimumSizeHint()
    assert smallest.width() <= 200
    assert smallest.height() <= 120
    scroll = viewer.dock.widget()
    assert isinstance(scroll, QScrollArea)
    assert scroll.widgetResizable()
    assert scroll.frameShape() == QFrame.Shape.NoFrame
    body = scroll.widget()
    kept = body.findChildren(QLabel)
    for label in (
        viewer.connection_label,
        viewer.root_label,
        viewer.port_label,
        viewer.call_label,
        viewer.run_label,
        viewer.iteration_label,
        viewer.merit_label,
        viewer.status_label,
        viewer.note_label,
        viewer.stop_hint_label,
    ):
        assert label in kept
    assert body.isAncestorOf(viewer.listen_button)
    assert body.isAncestorOf(viewer.stop_button)


def test_turning_the_panel_on_brings_its_tab_to_the_front(
    tmp_path, make_viewer, shown_window, pump, pump_until
):
    viewer = make_viewer(tmp_path)
    pump(0.2)
    entry = viewer.dock.toggleViewAction()
    assert not _front(viewer.dock)
    entry.trigger()  # off
    pump(0.2)
    assert viewer.dock.isHidden()
    entry.trigger()  # on
    assert pump_until(lambda: _front(viewer.dock), TIMEOUT)
    assert not _front(shown_window.panel_manager.surface_inspector_dock)


def test_an_agent_connecting_does_not_raise_the_tab(
    tmp_path, make_viewer, make_agent, shown_window, pump, pump_until
):
    viewer = make_viewer(tmp_path)
    pump(0.2)
    assert not _front(viewer.dock)
    agent = make_agent(viewer)
    agent.hello()
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    agent.send({"event": "run", "state": "start"})
    assert pump_until(lambda: viewer.run_state == "running", TIMEOUT)
    pump(0.2)
    assert not _front(viewer.dock)
    assert _front(shown_window.panel_manager.surface_inspector_dock)


@pytest.mark.parametrize(
    "switch",
    [
        lambda panels: panels.activate_workspace("analysis"),
        lambda panels: panels.setup_default_layout(),  # Reset Window Layout
    ],
    ids=["analysis", "reset-layout"],
)
@pytest.mark.parametrize("via", ["mcp-menu", "view-toggle"])
def test_a_workspace_switch_parks_the_dock_and_show_brings_it_back(
    tmp_path, make_viewer, shown_window, pump, pump_until, switch, via
):
    viewer = make_viewer(tmp_path)
    pump(0.2)
    panels = shown_window.panel_manager
    switch(panels)
    pump(0.2)
    assert _out_of_the_way(shown_window, viewer.dock)
    assert not _front(viewer.dock)
    panels.activate_workspace("design")
    pump(0.2)
    assert _out_of_the_way(shown_window, viewer.dock)
    assert not _front(viewer.dock)
    if via == "mcp-menu":
        _show_action(shown_window).trigger()
    else:
        toggle = viewer.dock.toggleViewAction()
        if toggle.isChecked():  # parked as a tab: off first, then on
            toggle.trigger()
            pump(0.2)
        toggle.trigger()
    assert pump_until(lambda: _front(viewer.dock), TIMEOUT)
    inspector = panels.surface_inspector_dock
    assert inspector in shown_window.tabifiedDockWidgets(viewer.dock)


def test_show_works_while_the_surface_inspector_is_hidden(
    tmp_path, make_viewer, shown_window, pump, pump_until
):
    viewer = make_viewer(tmp_path)
    pump(0.2)
    panels = shown_window.panel_manager
    panels.activate_workspace("analysis")
    pump(0.2)
    assert panels.surface_inspector_dock.isHidden()
    _show_action(shown_window).trigger()
    assert pump_until(lambda: _front(viewer.dock), TIMEOUT)
    assert panels.surface_inspector_dock.isHidden()


def test_one_show_brings_a_tab_from_behind_without_closing_it(
    tmp_path, make_viewer, shown_window, pump, pump_until
):
    viewer = make_viewer(tmp_path)
    pump(0.2)
    assert not _front(viewer.dock)
    _show_action(shown_window).trigger()
    assert pump_until(lambda: _front(viewer.dock), TIMEOUT)
    assert not viewer.dock.isHidden()
    assert viewer.dock.toggleViewAction().isChecked()


def test_show_leaves_a_floating_inspector_and_stays_docked(
    tmp_path, make_viewer, shown_window, pump
):
    viewer = make_viewer(tmp_path)
    pump(0.2)
    host = shown_window.panel_manager.surface_inspector_dock
    area = shown_window.dockWidgetArea(viewer.dock)
    try:
        host.setFloating(True)
        pump(0.2)
        assert host.isFloating()
        _show_action(shown_window).trigger()
        pump(0.2)
        assert _front(viewer.dock)
        assert not viewer.dock.isFloating()
        assert shown_window.dockWidgetArea(viewer.dock) == area
        assert host not in shown_window.tabifiedDockWidgets(viewer.dock)
        assert host.isFloating()
    finally:
        host.setFloating(False)
        host.show()
        pump(0.2)


def test_show_leaves_a_floating_panel_floating_until_it_is_docked(
    tmp_path, make_viewer, shown_window, pump
):
    viewer = make_viewer(tmp_path)
    pump(0.2)
    dock = viewer.dock
    host = shown_window.panel_manager.surface_inspector_dock
    try:
        # away from the inspector first, so that only Show can put it there
        shown_window.removeDockWidget(dock)
        shown_window.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        dock.show()
        dock.setFloating(True)
        pump(0.2)
        assert shown_window.tabifiedDockWidgets(dock) == []
        _show_action(shown_window).trigger()
        pump(0.2)
        assert dock.isFloating()
        assert _front(dock)
        assert _front(viewer.stop_button)
        assert shown_window.tabifiedDockWidgets(dock) == []
        dock.setFloating(False)
        pump(0.2)
        assert host in shown_window.tabifiedDockWidgets(dock)
    finally:
        dock.setFloating(False)
        pump(0.2)


def test_shutdown_takes_the_dock_out_of_the_panel_list(
    tmp_path, make_viewer, shown_window, pump
):
    panels = shown_window.panel_manager
    before = list(panels.all_docks)
    viewer = make_viewer(tmp_path)
    pump(0.2)
    assert viewer.dock in panels.all_docks
    viewer.shutdown()
    assert panels.all_docks == before
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    for switch in (
        lambda: panels.arrange_workspace("two_panes"),
        lambda: panels.arrange_workspace("four_panes"),
        lambda: panels.activate_workspace("analysis"),
        lambda: panels.activate_workspace("design"),
    ):
        switch()
        pump(0.1)
        assert viewer.dock.isHidden()
    assert None not in panels.all_docks


@pytest.mark.parametrize("arrangement", ["two_panes", "four_panes"])
def test_arranging_panes_never_leaves_the_dock_without_an_area(
    tmp_path, make_viewer, shown_window, pump, arrangement
):
    viewer = make_viewer(tmp_path)
    pump(0.2)
    shown_window.panel_manager.arrange_workspace(arrangement)
    pump(0.2)
    assert viewer.dock.isHidden() or (
        shown_window.dockWidgetArea(viewer.dock) != Qt.NoDockWidgetArea
    )


def test_an_aborted_start_takes_the_dock_out_of_the_panel_list(
    tmp_path, watch_window, monkeypatch, pump
):
    panels = watch_window.panel_manager
    panels.clear_saved_auto_layouts()
    before = list(panels.all_docks)

    def refuse(self):
        raise OSError("no port file for you")

    monkeypatch.setattr(viewer_module.WatchViewer, "_write_port_file", refuse)
    with pytest.raises(OSError, match="no port file"):
        viewer_module.WatchViewer(tmp_path, watch_window.connector, watch_window)
    assert panels.all_docks == before
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    panels.arrange_workspace("two_panes")
    pump(0.1)
    panels.activate_workspace("design")
    pump(0.1)
    assert _mcp_menus(watch_window) == []
    left = [
        action.text()
        for bar in _bars(watch_window)
        for top in bar.actions()
        if top.menu() is not None
        for action in top.menu().actions()
    ]
    assert "Toggle MCP" not in left


def test_the_window_has_no_stop_but_the_panel_button(
    tmp_path, make_viewer, watch_window
):
    make_viewer(tmp_path)
    assert watch_window.findChildren(QToolBar, "optivibeStopToolBar") == []
    assert [a for a in watch_window.findChildren(QAction) if a.text() == "STOP"] == []


def _count(widget, wanted) -> int:
    """How many rendered pixels of ``widget`` have a colour ``wanted`` accepts."""
    image = widget.grab().toImage()
    return sum(
        wanted(image.pixelColor(x, y))
        for x in range(image.width())
        for y in range(image.height())
    )


def _is_red(colour) -> bool:
    """Whether ``colour`` looks red, bright or dark."""
    return colour.red() > 150 and colour.green() < 80 and colour.blue() < 80


def _reds(widget) -> int:
    """How many rendered pixels of ``widget`` look red, bright or dark."""
    return _count(widget, _is_red)


def _lightness(widget) -> int:
    """The lightness of ``widget``'s most common colour as the window paints it."""
    image = (
        widget.window()
        .grab(QRect(widget.mapTo(widget.window(), QPoint(0, 0)), widget.size()))
        .toImage()
    )
    counts: dict[str, int] = {}
    for x in range(image.width()):
        for y in range(image.height()):
            name = image.pixelColor(x, y).name()
            counts[name] = counts.get(name, 0) + 1
    return QColor(max(counts, key=counts.get)).lightness()


def test_the_stop_button_is_red_only_while_a_run_is_on(
    tmp_path, make_viewer, make_agent, shown_window, pump, pump_until
):
    viewer = make_viewer(tmp_path)
    pump(0.2)
    _show_action(shown_window).trigger()
    pump(0.2)
    button = viewer.stop_button
    assert button.text() == "STOP"

    assert _reds(button) == 0
    assert button.font().bold()
    assert abs(_lightness(button) - _lightness(viewer.dock.widget())) < 40
    agent = make_agent(viewer)
    agent.hello()
    agent.send({"event": "run", "state": "start"})
    assert pump_until(lambda: viewer.run_state == "running", TIMEOUT)
    assert pump_until(lambda: _reds(button) > button.width(), TIMEOUT)
    assert button.font().bold()
    assert _count(button, lambda c: min(c.red(), c.green(), c.blue()) > 230) > 10
    button.click()  # stopping: disabled, so grey again
    assert pump_until(lambda: _reds(button) == 0, TIMEOUT)
    assert abs(_lightness(button) - _lightness(viewer.dock.widget())) < 40


def _plain_disabled(button) -> QPushButton:
    """A disabled button like ``button`` that no style sheet colours."""
    plain = QPushButton(button.text(), button.parentWidget())
    # STOP gets its bold font this way, and nothing else is set here
    plain.setStyleSheet("QPushButton { font-weight: bold; }")
    plain.setEnabled(False)
    plain.resize(button.size())
    plain.show()
    return plain


def _picture(widget):
    """What ``widget`` paints."""
    return widget.grab().toImage()


def _bright_on_red(button) -> int:
    """Bright pixels inside the red ground of ``button``.

    The button's rectangle is made smaller until its edge is red all round,
    so a border or the panel behind rounded corners is not counted.
    """
    image = _picture(button)
    rect = image.rect()
    while rect.width() > 2 and rect.height() > 2:
        xs = range(rect.left(), rect.right() + 1)
        ys = range(rect.top(), rect.bottom() + 1)
        edge = [(x, y) for x in xs for y in (rect.top(), rect.bottom())]
        edge += [(x, y) for x in (rect.left(), rect.right()) for y in ys]
        if all(_is_red(image.pixelColor(x, y)) for x, y in edge):
            colours = [image.pixelColor(x, y) for x in xs for y in ys]
            return sum(min(c.red(), c.green(), c.blue()) > 230 for c in colours)
        rect.adjust(1, 1, -1, -1)
    return 0


def test_stop_has_white_on_red_only_while_enabled_in_both_themes(
    tmp_path, make_viewer, make_agent, shown_window, pump, pump_until
):
    viewer = make_viewer(tmp_path)
    pump(0.2)
    _show_action(shown_window).trigger()
    pump(0.2)
    button = viewer.stop_button
    agent = make_agent(viewer)
    agent.hello()
    previous = shown_window.current_theme_path
    plains: list = []
    pictures: list = []
    try:
        for path in (THEME_DARK_PATH, THEME_LIGHT_PATH):
            shown_window.switch_theme(path)
            pump(0.2)
            plains.append(_plain_disabled(button))
            pump(0.1)
            pictures.append(_picture(plains[-1]))
            assert not button.isEnabled()
            assert _picture(button) == pictures[-1], f"before a run: {path}"
            agent.send({"event": "run", "state": "start"})
            assert pump_until(lambda: viewer.run_state == "running", TIMEOUT)
            pump(0.1)
            assert _bright_on_red(button) > 10, path
            button.click()
            assert viewer.run_state == "stopping"
            pump(0.1)
            assert _picture(button) == pictures[-1], f"while stopping: {path}"
            agent.send({"event": "run", "state": "end"})
            assert pump_until(lambda: viewer.run_state == "idle", TIMEOUT)
    finally:
        shown_window.switch_theme(previous)
        for plain in plains:
            plain.hide()
            plain.deleteLater()
    assert pictures[0] != pictures[1]  # the two themes really were different


def test_the_stop_button_is_in_sight_without_scrolling(
    tmp_path, make_viewer, shown_window, pump
):
    viewer = make_viewer(tmp_path)
    pump(0.2)
    _show_action(shown_window).trigger()
    pump(0.2)
    assert _front(viewer.dock)
    scroll = viewer.dock.widget()
    port = scroll.viewport()
    button = viewer.stop_button
    assert scroll.verticalScrollBar().value() == 0
    top_left = button.mapTo(port, button.rect().topLeft())
    bottom_right = button.mapTo(port, button.rect().bottomRight())
    assert port.rect().contains(top_left)
    assert port.rect().contains(bottom_right)
    # and it stays in sight when the panel, title bar and all, is 250 px high
    assert button.mapTo(viewer.dock, button.rect().bottomLeft()).y() < 250


def test_a_shut_down_viewer_offers_no_dead_panel(
    tmp_path, make_viewer, shown_window, pump
):
    viewer = make_viewer(tmp_path)
    pump(0.2)
    viewer.shutdown()
    shown_window.panel_manager.arrange_workspace("two_panes")
    pump(0.2)
    toggle = viewer.dock.toggleViewAction()
    assert not toggle.isVisible()
    assert not toggle.isEnabled()
    viewer._show_dock()
    pump(0.2)
    assert viewer.dock.isHidden()


def test_the_deferred_tab_leaves_a_hidden_inspector_alone(
    tmp_path, make_viewer, shown_window, pump
):
    panels = shown_window.panel_manager
    panels.activate_workspace("analysis")
    pump(0.2)
    inspector = panels.surface_inspector_dock
    assert inspector.isHidden()
    viewer = make_viewer(tmp_path)
    pump(0.2)
    assert inspector.isHidden()
    # tabbed with a hidden inspector it would join the group that one is parked in
    assert shown_window.tabifiedDockWidgets(viewer.dock) == []


def test_a_show_before_the_deferred_tab_stays_in_front(
    tmp_path, make_viewer, shown_window, pump
):
    viewer = make_viewer(tmp_path)
    viewer._show_dock()  # before the event loop runs the deferred tabbing
    pump(0.3)
    assert _front(viewer.dock)


def test_a_close_before_the_deferred_tab_stays_closed(
    tmp_path, make_viewer, shown_window, pump
):
    viewer = make_viewer(tmp_path)
    viewer.dock.hide()  # close() is a no-op on a dock that was never shown
    pump(0.3)
    assert viewer.dock.isHidden()
    viewer.dock.show()  # it was not slipped into the tab group while hidden
    pump(0.2)
    assert shown_window.tabifiedDockWidgets(viewer.dock) == []


def _main_colour(window, panel) -> str:
    """The most common colour of ``panel`` as the whole window paints it."""
    image = window.grab(panel.geometry()).toImage()
    counts: dict[str, int] = {}
    for x in range(0, image.width(), 2):
        for y in range(0, image.height(), 2):
            name = image.pixelColor(x, y).name()
            counts[name] = counts.get(name, 0) + 1
    return max(counts, key=counts.get)


def test_the_panel_wears_the_theme(tmp_path, make_viewer, shown_window, pump):
    """A light panel under the dark theme's pale text cannot be read."""
    viewer = make_viewer(tmp_path)
    pump(0.2)
    inspector = shown_window.panel_manager.surface_inspector_dock
    previous = shown_window.current_theme_path
    seen = []
    try:
        for path in (THEME_DARK_PATH, THEME_LIGHT_PATH):
            shown_window.switch_theme(path)
            inspector.raise_()
            pump(0.2)
            theme = QColor(_main_colour(shown_window, inspector)).lightness()
            _show_action(shown_window).trigger()
            pump(0.2)
            assert _front(viewer.dock)
            panel = QColor(_main_colour(shown_window, viewer.dock)).lightness()
            assert abs(panel - theme) < 40
            assert abs(_lightness(viewer.stop_button) - theme) < 40
            seen.append(theme)
    finally:
        shown_window.switch_theme(previous)
    assert seen[1] - seen[0] > 100  # the two themes really were different
    assert type(viewer.dock) is type(inspector)  # so the title bar is themed too


def test_listen_off_drops_an_armed_pending_optic(
    tmp_path, make_viewer, make_agent, pump_until, monkeypatch
):
    monkeypatch.setattr(viewer_module, "APPLY_INTERVAL_MS", 60_000)
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)
    agent.hello()
    assert pump_until(lambda: viewer.connected, TIMEOUT)
    agent.send({"event": "lens", "optic": {"x": 1}})
    assert pump_until(lambda: viewer._pending_optic is not _NO_PENDING, TIMEOUT)
    assert viewer._apply_timer.isActive()
    viewer.listen_button.click()  # off
    assert viewer._pending_optic is _NO_PENDING
    assert not viewer._apply_timer.isActive()
    viewer._apply_pending()  # nothing armed: no load is attempted
    assert viewer.status_label.text() == ""


def test_listen_off_leaves_a_foreign_port_file_alone(tmp_path, make_viewer):
    viewer = make_viewer(tmp_path)
    foreign = {"port": viewer.port, "token": "f" * 32, "proto": PROTOCOL}
    write_json(tmp_path / PORT_FILE_NAME, foreign)
    before = (tmp_path / PORT_FILE_NAME).read_bytes()
    viewer.listen_button.click()  # off: not this viewer's file any more
    assert (tmp_path / PORT_FILE_NAME).read_bytes() == before


def test_listen_off_closes_a_pending_connection(
    tmp_path, make_viewer, make_agent, pump_until
):
    viewer = make_viewer(tmp_path)
    agent = make_agent(viewer)  # connects, never greets
    assert pump_until(lambda: viewer._pending is not None, TIMEOUT)
    sock = viewer._pending
    viewer.listen_button.click()  # off
    # checked at once, before any event-loop turn can delete the socket
    assert sock.state() == QAbstractSocket.SocketState.UnconnectedState
    assert pump_until(lambda: agent.is_closed, TIMEOUT)


def test_a_window_without_a_view_menu_gets_a_top_level_mcp_menu(tmp_path, qapp, pump):
    class _Connector:
        def get_optic(self):
            return None

        def load_optic_from_object(self, optic):
            pass

        def set_modified(self, flag):
            pass

    window = QMainWindow()
    viewer = viewer_module.WatchViewer(tmp_path, _Connector(), window)
    try:
        tops = [a for a in window.menuBar().actions() if a.menu() is not None]
        assert [a.text() for a in tops] == ["&MCP"]
        assert [a.text() for a in tops[0].menu().actions()] == ["Show MCP panel"]
        assert window.dockWidgetArea(viewer.dock) == Qt.RightDockWidgetArea
        viewer.stop_button.ensurePolished()  # no theme here to make it bold
        assert viewer.stop_button.font().bold()
    finally:
        viewer.shutdown()
    assert [a for a in window.menuBar().actions() if a.menu() is not None] == []
    window.deleteLater()


def test_a_failing_temp_file_rolls_listen_on_back_cleanly(
    tmp_path, make_viewer, monkeypatch
):
    # mkstemp raising OSError is a refused Listen, not a crash
    viewer = make_viewer(tmp_path)
    viewer.listen_button.click()  # off
    monkeypatch.setattr(viewer_module, "_FILE_RETRY_WAIT", 0.0)

    def refuse(*args, **kwargs):
        raise OSError("no temp file for you")

    with monkeypatch.context() as patch:
        patch.setattr(viewer_module.tempfile, "mkstemp", refuse)
        viewer.listen_button.click()  # on: refused
        assert viewer._server is None
        assert not viewer._listening
        assert not viewer.listen_button.isChecked()
        assert "cannot publish" in viewer.connection_label.text()
        assert not (tmp_path / PORT_FILE_NAME).exists()
    viewer.listen_button.click()  # a second click works
    assert viewer.listen_button.isChecked()
    assert _port_file(tmp_path)["token"] == viewer.token


def test_the_tests_do_not_write_the_real_settings(request):
    # catches: the root conftest no longer calling isolate_settings, or calling
    # it after an optiland_gui module has bound the real QSettings. The window
    # is asked for only once both hold, so a failure here writes nothing
    from optiland_gui import main_window
    from PySide6.QtCore import QSettings, QStandardPaths

    isolated = getattr(QSettings, "isolated_dir", None)
    assert isolated is not None
    assert main_window.QSettings is QSettings
    assert QStandardPaths.isTestModeEnabled()
    # the console keeps its history under IPYTHONDIR, not in the person's own
    ipython = os.environ.get("IPYTHONDIR", "")
    assert Path(ipython).is_relative_to(isolated)
    assert isolate_settings() == isolated
    assert os.environ["IPYTHONDIR"] == ipython
    window = request.getfixturevalue("watch_window")
    assert Path(window.settings.fileName()).is_relative_to(isolated)
    console = window.panel_manager.python_terminal.kernel_manager.kernel.shell
    history = Path(console.history_manager.hist_file)
    assert history.is_relative_to(os.environ["IPYTHONDIR"])


def test_every_test_process_has_an_ipython_folder_of_its_own():
    # catches: a child, as an xdist worker is one, keeping the folder whose
    # variable it inherits
    code = (
        "import os, sys; sys.path.insert(0, sys.argv[1]); "
        "from isolate import isolate_settings; "
        "print(isolate_settings()); print(os.environ['IPYTHONDIR'])"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(Path(__file__).parent)],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    folder, ipython = done.stdout.splitlines()
    assert Path(ipython).is_relative_to(folder)
    assert ipython != os.environ["IPYTHONDIR"]


def test_a_design_spec_that_already_tabs_the_inspector_takes_the_panel_too(
    tmp_path, make_viewer
):
    # catches: the viewer passing over an "inspector" that sits inside Tabs
    from optiland_gui.panel_manager import Split, Tabs, WorkspaceSpec

    tabs = Tabs(("lens", "inspector"), active="lens")
    spec = WorkspaceSpec("Design", Split("h", ((1, tabs), (1, "viewer"))), focus="lens")
    registered = []

    class _Panels:
        workspaces = {"design": spec}

        def spec_for(self, name, size_class):
            return spec

        def register_workspace(self, name, new, *, variants=None):
            registered.append((new, variants))

    viewer = make_viewer(tmp_path)
    own = viewer._design_specs
    try:
        viewer._join_design_workspace(_Panels())
    finally:
        viewer._design_specs = own  # shutdown gives the real window its own back
    ((base, variants),) = registered
    wanted = Tabs(("lens", "inspector", "optivibe_mcp"), active="lens")
    for joined in (base, *variants.values()):
        assert joined.layout.children[0][1] == wanted
        assert joined.layout.children[1][1] == "viewer"


def _design_layouts(panels) -> list:
    """The Design workspace's own arrangement and the one for each window size."""
    return [panels.workspaces["design"].layout] + [
        panels.spec_for("design", size).layout
        for size in ("compact", "regular", "wide")
    ]


def test_a_size_class_change_keeps_the_panel_a_tab(
    tmp_path, make_viewer, shown_window, pump, pump_until
):
    # catches: the viewer not naming its dock in the Design workspace, so
    # that Optiland's rebuild at another window size hides the tab
    panels = shown_window.panel_manager
    viewer = make_viewer(tmp_path)
    pump(0.2)
    inspector = panels.surface_inspector_dock
    for (width, height), size in (
        ((1200, 800), "compact"),
        ((2500, 1200), "wide"),
        ((1600, 1000), "regular"),
    ):
        shown_window.resize(width, height)
        assert pump_until(lambda s=size: panels.size_class == s, TIMEOUT)
        pump(0.2)
        assert not viewer.dock.isHidden(), size
        assert inspector in shown_window.tabifiedDockWidgets(viewer.dock), size
        assert _front(inspector), size
        assert not _front(viewer.dock), size


def test_shutdown_gives_the_design_workspace_back(
    tmp_path, make_viewer, shown_window, pump
):
    # catches: shutdown leaving the dead dock named in the Design workspace,
    # and leaving it findable by name for a saved layout to show again
    panels = shown_window.panel_manager
    before = _design_layouts(panels)
    viewer = make_viewer(tmp_path)
    assert _design_layouts(panels) != before
    pump(0.2)
    _show_action(shown_window).trigger()
    pump(0.2)
    with_panel = shown_window.saveState()
    panels.save_current_auto_layout(force=True)  # a layout with the panel in it
    viewer.shutdown()
    shown_window.restoreState(with_panel)
    pump(0.1)
    assert viewer.dock.isHidden()
    assert _design_layouts(panels) == before
    for name in ("analysis", "design"):
        panels.activate_workspace(name)
        pump(0.1)
        assert viewer.dock.isHidden(), name


def _run_main(monkeypatch, qapp, pump, window, root, during) -> None:
    """Run ``main()`` on ``window``; ``during`` stands in for the event loop."""
    built = []
    real_viewer = viewer_module.WatchViewer
    real_load_gui = viewer_module._load_gui

    def keep(*args):
        built.append(real_viewer(*args))
        return built[-1]

    class _App:
        def exec(self) -> int:
            pump(0.4)
            during(built[0])
            return 0

    def load_gui():
        gui = real_load_gui()
        gui.create_application = lambda argv: _App()
        gui.MainWindow = lambda: window
        return gui

    with monkeypatch.context() as patch:
        patch.setattr(viewer_module, "_load_gui", load_gui)
        patch.setattr(viewer_module, "WatchViewer", keep)
        try:
            assert viewer_module.main(["--root", str(root)]) == 0
        finally:
            for viewer in built:
                viewer.shutdown()
            window.hide()


def test_main_opens_on_design_with_the_panel_a_tab_every_time(
    tmp_path, qapp, watch_window, pump, monkeypatch, make_window
):
    # main() on windows of its own, which Optiland starts on Home. The first
    # session leaves a layout with the panel in front, as a person who was
    # looking at it would; the second starts from that layout. Catches: main()
    # not opening Design, and a second start that keeps the panel in front
    watch_window.panel_manager.clear_saved_auto_layouts()

    def check(viewer, window) -> None:
        panels = window.panel_manager
        inspector = panels.surface_inspector_dock
        assert panels.current_workspace == "design"
        assert window.findChildren(QDockWidget, "optivibeAgentDock") == [viewer.dock]
        assert inspector in window.tabifiedDockWidgets(viewer.dock)
        assert _front(inspector)
        assert not _front(viewer.dock)

    def leave_it_in_front(viewer, window) -> None:
        check(viewer, window)
        _show_action(window).trigger()
        pump(0.2)
        assert _front(viewer.dock)
        window.panel_manager.save_current_auto_layout(force=True)  # as a quit does

    try:
        for during in (leave_it_in_front, check):
            window = make_window()
            assert window.panel_manager.current_workspace == "home"
            _run_main(
                monkeypatch,
                qapp,
                pump,
                window,
                tmp_path,
                lambda viewer, w=window, step=during: step(viewer, w),
            )

        # a window without the viewer takes the same saved layout in its stride
        plain = make_window()
        panels = plain.panel_manager
        panels.activate_workspace("design")
        plain.show()
        pump(0.4)
        try:
            assert plain.findChildren(QDockWidget, "optivibeAgentDock") == []
            assert _front(panels.surface_inspector_dock)
            assert _front(panels.lens_editor_dock)
        finally:
            plain.hide()
    finally:
        watch_window.panel_manager.clear_saved_auto_layouts()


# -- the panel stays as the person had it ---------------------------------------

_SIZES = {"compact": (1200, 800), "regular": (1600, 1000), "wide": (2500, 1200)}
_ROUND = ("compact", "wide", "regular")


def _go(window, pump, pump_until, size: str) -> None:
    """Resize ``window`` to the size class ``size`` and let it settle."""
    window.resize(*_SIZES[size])
    assert pump_until(lambda: window.panel_manager.size_class == size, TIMEOUT)
    pump(0.2)


def _save_layouts(window, pump, pump_until) -> None:
    """Save the Design layout as it stands now for every class; ends at regular."""
    for size in _ROUND:
        _go(window, pump, pump_until, size)
        window.panel_manager.save_current_auto_layout(force=True)


def _is_tab(window, dock) -> bool:
    """Whether the panel is open and a tab of the Surface Inspector."""
    inspector = window.panel_manager.surface_inspector_dock
    return not dock.isHidden() and inspector in window.tabifiedDockWidgets(dock)


def _wait_tab(window, dock, pump, pump_until, where: str) -> None:
    """Wait for the panel to be a tab of the inspector, then see that it stays."""
    assert pump_until(lambda: _is_tab(window, dock), TIMEOUT), where
    pump(0.2)
    assert _is_tab(window, dock), where


@pytest.mark.parametrize("floating_at", [None, "compact"])
def test_a_layout_saved_before_the_panel_leaves_it_a_tab(
    tmp_path, make_viewer, shown_window, pump, pump_until, floating_at
):
    # catches: Optiland restoring a layout from a time without the panel (it
    # then sits behind another panel) or with it floating, and nobody putting
    # it back
    panels = shown_window.panel_manager
    inspector = panels.surface_inspector_dock
    _save_layouts(shown_window, pump, pump_until)
    if floating_at is not None:
        earlier = make_viewer(tmp_path)
        pump(0.2)
        _go(shown_window, pump, pump_until, floating_at)
        earlier.dock.setFloating(True)
        pump(0.2)
        panels.save_current_auto_layout(force=True)
        _go(shown_window, pump, pump_until, "regular")
        earlier.shutdown()
    viewer = make_viewer(tmp_path)
    pump(0.2)
    for size in _ROUND * 2:
        _go(shown_window, pump, pump_until, size)
        _wait_tab(shown_window, viewer.dock, pump, pump_until, size)
        assert not viewer.dock.isFloating(), size
        assert _front(inspector), size


def test_a_layout_saved_with_the_panel_closed_leaves_an_open_one_open(
    tmp_path, make_viewer, shown_window, pump, pump_until
):
    # catches: a resize hiding an open panel (STOP vanishes)
    earlier = make_viewer(tmp_path)
    pump(0.2)
    _go(shown_window, pump, pump_until, "compact")
    earlier.dock.toggleViewAction().trigger()
    pump(0.2)
    assert earlier.dock.isHidden()
    _go(shown_window, pump, pump_until, "regular")
    earlier.shutdown()
    viewer = make_viewer(tmp_path)
    pump(0.2)
    for size in ("compact", "regular", "compact"):
        _go(shown_window, pump, pump_until, size)
        _wait_tab(shown_window, viewer.dock, pump, pump_until, size)


@pytest.mark.parametrize("saved", ["with-panel", "without-panel", "none"])
def test_a_panel_closed_from_behind_stays_closed(
    tmp_path, make_viewer, shown_window, pump, pump_until, saved
):
    # catches: a class change showing a panel the person had closed, and a
    # viewer that does not learn that the person opened or closed it later
    if saved == "with-panel":
        earlier = make_viewer(tmp_path)
        pump(0.2)
        _save_layouts(shown_window, pump, pump_until)
        earlier.shutdown()
    elif saved == "without-panel":
        _save_layouts(shown_window, pump, pump_until)
    viewer = make_viewer(tmp_path)
    pump(0.2)
    assert not _front(viewer.dock)
    viewer.dock.toggleViewAction().trigger()  # "Toggle MCP", from behind
    pump(0.2)
    assert viewer.dock.isHidden()
    for size in _ROUND:
        _go(shown_window, pump, pump_until, size)
        assert viewer.dock.isHidden(), size
    _go(shown_window, pump, pump_until, "compact")
    viewer.dock.toggleViewAction().trigger()
    pump(0.2)
    assert not viewer.dock.isHidden()
    _go(shown_window, pump, pump_until, "wide")
    assert not viewer.dock.isHidden()
    viewer.dock.toggleViewAction().trigger()
    pump(0.2)
    assert viewer.dock.isHidden()
    _go(shown_window, pump, pump_until, "compact")
    assert viewer.dock.isHidden()


def test_a_panel_opened_by_reset_layout_stays_open(
    tmp_path, make_viewer, shown_window, pump, pump_until
):
    # catches: the viewer missing that the reset opened the panel, because
    # the same reset had already asked for a look through the sidebar
    viewer = make_viewer(tmp_path)
    pump(0.2)
    viewer.dock.toggleViewAction().trigger()
    pump(0.2)
    assert viewer.dock.isHidden()
    shown_window.panel_manager.setup_default_layout()  # Reset Window Layout
    pump(0.2)
    assert not viewer.dock.isHidden()
    _go(shown_window, pump, pump_until, "compact")
    assert not viewer.dock.isHidden()


@pytest.fixture
def own_window(qapp, pump, pump_until, make_window):
    """A shown window with no docks of earlier viewers in it, at "regular".

    Where Optiland's restore puts a panel its layout does not name depends on
    what the window held before; only a test that asserts that place needs this.
    """
    window = make_window()
    window.panel_manager.clear_saved_auto_layouts()
    window.panel_manager.activate_workspace("design")
    window.show()
    pump(0.2)
    _go(window, pump, pump_until, "regular")
    yield window
    window.hide()
    window.panel_manager.clear_saved_auto_layouts()


@pytest.mark.parametrize("move", ["left", "floating"])
def test_a_panel_the_person_moved_is_not_made_a_tab_again(
    tmp_path, own_window, pump, pump_until, move
):
    # catches: a class change dragging a panel back beside the inspector
    window = own_window
    _save_layouts(window, pump, pump_until)
    viewer = viewer_module.WatchViewer(tmp_path, window.connector, window)
    try:
        pump(0.2)
        inspector = window.panel_manager.surface_inspector_dock
        assert inspector in window.tabifiedDockWidgets(viewer.dock)
        if move == "left":
            window.removeDockWidget(viewer.dock)
            window.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, viewer.dock)
            viewer.dock.show()
        else:
            viewer.dock.setFloating(True)
        pump(0.2)
        for size in _ROUND:
            _go(window, pump, pump_until, size)
            assert not viewer.dock.isHidden(), size
            assert inspector not in window.tabifiedDockWidgets(viewer.dock), size
    finally:
        viewer.shutdown()


@pytest.mark.parametrize("why_no_tab", ["panel-moved", "inspector-away"])
def test_a_closed_layout_leaves_an_open_panel_open_that_cannot_be_a_tab(
    tmp_path, make_viewer, shown_window, pump, pump_until, why_no_tab
):
    # catches: an open panel shown again only as a side effect of making it a
    # tab, so that one that is not to be a tab stays hidden
    inspector = shown_window.panel_manager.surface_inspector_dock
    earlier = make_viewer(tmp_path)
    pump(0.2)
    _go(shown_window, pump, pump_until, "compact")
    try:
        if why_no_tab == "inspector-away":
            inspector.close()
        earlier.dock.toggleViewAction().trigger()
        pump(0.2)
        assert earlier.dock.isHidden()
        _go(shown_window, pump, pump_until, "regular")  # saves compact like that
        earlier.shutdown()
        viewer = make_viewer(tmp_path)
        pump(0.2)
        if why_no_tab == "panel-moved":
            shown_window.removeDockWidget(viewer.dock)
            left = Qt.DockWidgetArea.LeftDockWidgetArea
            shown_window.addDockWidget(left, viewer.dock)
            viewer.dock.show()
            pump(0.2)
        _go(shown_window, pump, pump_until, "compact")
        assert inspector.isHidden() == (why_no_tab == "inspector-away")
        assert not viewer.dock.isHidden()
    finally:
        inspector.show()  # the window is shared with the tests that follow


def test_another_workspace_is_left_alone_and_design_gets_the_tab_back(
    tmp_path, make_viewer, shown_window, pump, pump_until
):
    # catches: a put-back in another workspace, and one that never ends
    # after the return to Design
    panels = shown_window.panel_manager
    _save_layouts(shown_window, pump, pump_until)
    viewer = make_viewer(tmp_path)
    pump(0.2)
    panels.activate_workspace("analysis")
    pump(0.2)
    _go(shown_window, pump, pump_until, "compact")
    assert viewer.dock.isHidden()
    panels.activate_workspace("design")
    _wait_tab(shown_window, viewer.dock, pump, pump_until, "back in design")
    viewer.dock.toggleViewAction().trigger()
    pump(0.2)
    assert viewer.dock.isHidden()


@pytest.mark.parametrize("saved", ["without-panel", "panel-closed"])
def test_a_viewer_built_outside_design_is_a_tab_on_the_way_in(
    tmp_path, make_viewer, shown_window, pump, pump_until, saved
):
    # catches: a viewer that thinks it was built in Design and so takes the
    # restored layout for what the person chose
    panels = shown_window.panel_manager
    if saved == "panel-closed":
        earlier = make_viewer(tmp_path)
        pump(0.2)
        earlier.dock.toggleViewAction().trigger()
        pump(0.2)
        panels.activate_workspace("analysis")  # saves Design with it closed
        earlier.shutdown()
    else:
        panels.save_current_auto_layout(force=True)
        panels.activate_workspace("analysis")
    pump(0.2)
    viewer = make_viewer(tmp_path)
    pump(0.2)
    panels.activate_workspace("design")
    _wait_tab(shown_window, viewer.dock, pump, pump_until, saved)


def test_design_entered_before_the_first_turn_still_puts_the_panel_back(
    tmp_path, make_viewer, shown_window, pump, pump_until
):
    # catches: a viewer built outside Design that takes what it finds on the
    # way in, before anything else told it that Design was left
    panels = shown_window.panel_manager
    panels.activate_workspace("analysis")
    pump(0.2)
    viewer = make_viewer(tmp_path)
    panels.activate_workspace("design")
    viewer.dock.hide()  # as a layout saved with the panel closed leaves it
    _wait_tab(shown_window, viewer.dock, pump, pump_until, "design")


@pytest.mark.parametrize("away", ["floating", "closed"])
def test_an_inspector_that_is_away_does_not_cost_the_panel_its_tab(
    tmp_path, make_viewer, shown_window, pump, pump_until, monkeypatch, away
):
    # catches: the viewer forgetting that the panel was a tab while there was
    # no inspector to be a tab of, or after Optiland laid something out
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *info: errors.append(info))
    panels = shown_window.panel_manager
    inspector = panels.surface_inspector_dock
    _save_layouts(shown_window, pump, pump_until)
    _go(shown_window, pump, pump_until, "compact")
    try:
        if away == "floating":
            inspector.setFloating(True)
        else:
            inspector.close()
        pump(0.2)
        panels.save_current_auto_layout(force=True)
        _go(shown_window, pump, pump_until, "regular")
        viewer = make_viewer(tmp_path)
        pump(0.2)
        _go(shown_window, pump, pump_until, "compact")
        assert inspector.isFloating() if away == "floating" else inspector.isHidden()
        assert not viewer.dock.isHidden()
        viewer.dock.toggleViewAction().trigger()
        pump(0.2)
        assert viewer.dock.isHidden()
        viewer.dock.toggleViewAction().trigger()
        pump(0.2)
        assert not viewer.dock.isHidden()
        if away == "floating":
            inspector.setFloating(False)
        else:
            inspector.show()
        pump(0.2)
        assert inspector not in shown_window.tabifiedDockWidgets(viewer.dock)
        # the sidebar's signal by itself, at the same class
        panels.sidebar.dockLocationChanged.emit(Qt.DockWidgetArea.LeftDockWidgetArea)
        pump(0.2)
        _go(shown_window, pump, pump_until, "wide")
        _wait_tab(shown_window, viewer.dock, pump, pump_until, "wide")
    finally:
        # the window is shared with the tests that follow
        inspector.setFloating(False)
        inspector.show()
    assert errors == []


@pytest.mark.parametrize("closed", [False, True], ids=["open", "closed"])
def test_a_hidden_window_is_not_a_closed_panel(
    tmp_path, make_viewer, shown_window, pump, closed
):
    # catches: taking a panel of a hidden window for a closed one
    panels = shown_window.panel_manager
    viewer = make_viewer(tmp_path)
    pump(0.2)
    shown_window.hide()
    viewer.dock.hide()
    if not closed:
        viewer.dock.show()  # a hidden window's show() alone sends no signal
    pump(0.2)
    shown_window.resize(*_SIZES["compact"])
    panels.set_size_class("compact")  # a hidden window gets no resize event
    pump(0.2)
    shown_window.show()
    pump(0.2)
    assert panels.size_class == "compact"
    assert viewer.dock.isHidden() == closed


def _saved_design(window, size: str) -> bytes:
    """The saved Design layout of one size class, as Optiland stores it."""
    key = f"layouts/auto/design/{size}/state"
    assert window.settings.contains(key), key
    return bytes(window.settings.value(key))


@pytest.mark.parametrize("saved", ["without-panel", "panel-closed"])
def test_main_shows_the_window_before_it_builds_the_viewer(
    tmp_path,
    make_viewer,
    shown_window,
    pump,
    pump_until,
    monkeypatch,
    qapp,
    saved,
    make_window,
):
    # catches: the viewer's loose dock going into the layout Optiland saves
    # for the old class when the first show changes the class
    panels = shown_window.panel_manager
    # the class a first show ends at depends on the screen: start at another
    probe = make_window()
    probe.show()
    try:
        pump(0.2)  # time for a window manager: nothing to wait for by name
        natural = probe.panel_manager.size_class
    finally:
        probe.hide()
    start = "wide" if natural != "wide" else "compact"
    if saved == "panel-closed":
        earlier = make_viewer(tmp_path)
        pump(0.2)
        earlier.dock.toggleViewAction().trigger()
        pump(0.2)
    for size in ("compact", "regular", "wide"):
        _go(shown_window, pump, pump_until, size)
        panels.save_current_auto_layout(force=True)
    if saved == "panel-closed":
        earlier.shutdown()
    before = _saved_design(shown_window, start)

    def first_show_changes_the_class() -> QMainWindow:
        window = make_window()
        window.panel_manager.size_class = start
        return window

    # Optiland rewrites the layout it has restored once the window has its real
    # size, with or without a viewer: that is what main() is compared with
    plain = first_show_changes_the_class()
    plain.panel_manager.activate_workspace("design")
    try:
        plain.show()
        assert pump_until(lambda: plain.panel_manager.size_class != start, TIMEOUT)
        pump(0.2)
    finally:
        plain.hide()
    alone = _saved_design(plain, start)
    plain.settings.setValue(f"layouts/auto/design/{start}/state", before)
    window = first_show_changes_the_class()
    seen = []

    def check(viewer) -> None:
        assert window.panel_manager.size_class != start
        _wait_tab(window, viewer.dock, pump, pump_until, saved)
        seen.append(viewer)

    _run_main(monkeypatch, qapp, pump, window, tmp_path, check)
    assert seen
    assert _saved_design(window, start) == alone


def test_a_viewer_main_refuses_leaves_no_window(
    tmp_path, qapp, capsys, monkeypatch, make_window
):
    # catches: the window, shown before the viewer is built, left on screen
    window = make_window()
    real_load_gui = viewer_module._load_gui

    def load_gui():
        gui = real_load_gui()
        gui.create_application = lambda argv: qapp
        gui.MainWindow = lambda: window
        return gui

    verdicts = iter([None, "a rival viewer appeared"])
    monkeypatch.setattr(viewer_module, "_startup_blocker", lambda r: next(verdicts))
    monkeypatch.setattr(viewer_module, "_load_gui", load_gui)
    try:
        assert viewer_module.main(["--root", str(tmp_path)]) == 2
        assert "a rival viewer appeared" in capsys.readouterr().err
        assert not window.isVisible()
    finally:
        window.hide()


def _count_settles(monkeypatch) -> list:
    """Count every ``_settle`` any viewer runs from now on."""
    calls = []
    real = viewer_module.WatchViewer._settle

    def settle(self) -> None:
        calls.append(self)
        real(self)

    monkeypatch.setattr(viewer_module.WatchViewer, "_settle", settle)
    return calls


def _wait_start(window, viewer, calls: list, pump_until) -> None:
    """Wait until the looks of the viewer's start are over, then forget them."""
    assert pump_until(
        lambda: _is_tab(window, viewer.dock) and calls and not viewer._settle_queued,
        TIMEOUT,
    )
    calls.clear()


def _own_signals(dock) -> list:
    """One call per signal of the dock's own that the viewer listens to."""
    return [
        lambda: dock.toggleViewAction().toggled.emit(True),
        lambda: dock.dockLocationChanged.emit(Qt.DockWidgetArea.RightDockWidgetArea),
        lambda: dock.topLevelChanged.emit(False),
    ]


def _stir(panels, dock, pump) -> None:
    """A workspace switch, and each of the dock's own signals."""
    panels.activate_workspace("analysis")
    pump(0.2)
    panels.activate_workspace("design")
    pump(0.2)
    for fire in _own_signals(dock):
        fire()
        pump(0.1)


def test_a_shut_down_viewer_no_longer_looks_at_the_panels(
    tmp_path, make_viewer, shown_window, pump, pump_until, monkeypatch
):
    # catches: a slot left connected to the window's sidebar or to the dock
    calls = _count_settles(monkeypatch)
    panels = shown_window.panel_manager
    viewer = make_viewer(tmp_path)
    _wait_start(shown_window, viewer, calls, pump_until)
    # while it is up it looks, at each signal by itself
    sidebar = panels.sidebar.dockLocationChanged
    for fire in (
        lambda: sidebar.emit(Qt.DockWidgetArea.LeftDockWidgetArea),
        *_own_signals(viewer.dock),
    ):
        calls.clear()
        fire()
        assert pump_until(lambda: calls, TIMEOUT)
    viewer.shutdown()
    pump(0.2)
    calls.clear()
    _stir(panels, viewer.dock, pump)
    assert calls == []


def test_an_aborted_start_no_longer_looks_at_the_panels(
    tmp_path, watch_window, pump, monkeypatch
):
    calls = _count_settles(monkeypatch)
    docks = []

    def refuse(self):
        docks.append(self.dock)
        raise OSError("no port file for you")

    monkeypatch.setattr(viewer_module.WatchViewer, "_write_port_file", refuse)
    with pytest.raises(OSError, match="no port file"):
        viewer_module.WatchViewer(tmp_path, watch_window.connector, watch_window)
    pump(0.2)
    calls.clear()
    _stir(watch_window.panel_manager, docks[0], pump)
    assert calls == []


def test_one_class_change_is_looked_at_once(
    tmp_path, make_viewer, shown_window, pump, pump_until, monkeypatch
):
    # catches: a look per signal, and another one for what the look itself did
    _save_layouts(shown_window, pump, pump_until)  # so that there is work to do
    calls = _count_settles(monkeypatch)
    viewer = make_viewer(tmp_path)
    _wait_start(shown_window, viewer, calls, pump_until)
    for size in _ROUND:
        calls.clear()
        _go(shown_window, pump, pump_until, size)
        _wait_tab(shown_window, viewer.dock, pump, pump_until, size)
        assert len(calls) == 1, size


def test_a_shutdown_before_the_loop_turns_puts_nothing_back(
    tmp_path, make_viewer, shown_window, pump, pump_until, monkeypatch
):
    # catches: a look already queued that acts on a shut-down viewer
    calls = _count_settles(monkeypatch)
    put_back = []
    monkeypatch.setattr(
        viewer_module.WatchViewer, "_put_back", lambda self, host: put_back.append(host)
    )
    viewer = make_viewer(tmp_path)
    _wait_start(shown_window, viewer, calls, pump_until)
    try:
        shown_window.panel_manager.set_size_class("compact")  # queues a look
        viewer.shutdown()
        assert pump_until(lambda: calls, TIMEOUT)  # it was queued, and does run
        assert put_back == []
    finally:
        # the window is shared, and no resize will bring its class back
        shown_window.panel_manager.set_size_class("regular")


class _FailingSignal:
    """A signal that raises ``error`` when it is connected or disconnected."""

    def __init__(self, error: type[Exception]) -> None:
        self.error = error
        self.disconnects = 0

    def connect(self, slot) -> None:
        raise self.error("no connect")

    def disconnect(self, slot) -> None:
        self.disconnects += 1
        raise self.error("no disconnect")


def test_a_signal_that_fails_does_not_leave_the_others_connected(
    tmp_path, make_viewer, shown_window, pump, monkeypatch
):
    # catches: undoing a connect that never happened, and one failing
    # disconnect keeping the rest of the dock on the window
    panels = shown_window.panel_manager
    layouts = _design_layouts(panels)
    docks = list(panels.all_docks)

    never = _FailingSignal(RuntimeError)
    with monkeypatch.context() as patch:
        patch.setattr(panels, "sidebar", SimpleNamespace(dockLocationChanged=never))
        with pytest.raises(RuntimeError, match="no connect"):
            make_viewer(tmp_path)
    assert never.disconnects == 0
    assert panels.all_docks == docks

    calls = _count_settles(monkeypatch)
    viewer = make_viewer(tmp_path)
    pump(0.2)
    failing = [_FailingSignal(RuntimeError), _FailingSignal(TypeError)]
    viewer._watched[:0] = [(signal, None) for signal in failing]
    viewer.shutdown()
    assert [signal.disconnects for signal in failing] == [1, 1]
    assert viewer._watched == []
    assert _design_layouts(panels) == layouts
    pump(0.2)
    calls.clear()
    _stir(panels, viewer.dock, pump)
    assert calls == []


def test_a_viewer_main_cannot_build_leaves_no_window(
    tmp_path, qapp, monkeypatch, make_window
):
    # catches: a failure other than a refusal leaving the shown window behind
    window = make_window()
    real_load_gui = viewer_module._load_gui

    def load_gui():
        gui = real_load_gui()
        gui.create_application = lambda argv: qapp
        gui.MainWindow = lambda: window
        return gui

    def refuse(self):
        raise OSError("no port file for you")

    monkeypatch.setattr(viewer_module.WatchViewer, "_write_port_file", refuse)
    monkeypatch.setattr(viewer_module, "_load_gui", load_gui)
    try:
        with pytest.raises(OSError, match="no port file"):
            viewer_module.main(["--root", str(tmp_path)])
        assert not window.isVisible()
    finally:
        window.hide()


def test_the_viewer_leaves_the_saved_layouts_to_optiland(
    tmp_path, make_viewer, shown_window, pump, pump_until, monkeypatch
):
    # the layouts are the person's own: never read, written or cleared here
    panels = shown_window.panel_manager
    ours = []
    for name in (
        "save_current_auto_layout",
        "restore_auto_layout",
        "clear_saved_auto_layouts",
    ):
        real = getattr(panels, name)

        def spy(*args, _real=real, _name=name, **kwargs):
            if sys._getframe(1).f_code.co_filename == viewer_module.__file__:
                ours.append(_name)
            return _real(*args, **kwargs)

        monkeypatch.setattr(panels, name, spy)
    _save_layouts(shown_window, pump, pump_until)
    viewer = make_viewer(tmp_path)
    pump(0.2)
    for size in _ROUND:
        _go(shown_window, pump, pump_until, size)
    viewer.dock.toggleViewAction().trigger()
    _go(shown_window, pump, pump_until, "compact")
    panels.activate_workspace("analysis")
    panels.activate_workspace("design")
    pump(0.2)
    viewer.shutdown()
    assert ours == []


@pytest.mark.parametrize("left_at", ["compact", "regular"])
def test_the_shared_window_starts_without_what_an_earlier_test_left(
    watch_window, request, pump, pump_until, left_at
):
    # catches: a fixture that hands on the layout the resize saved, or a dock
    # left floating where no change of size class lays the docks out anew
    inspector = watch_window.panel_manager.surface_inspector_dock
    try:
        watch_window.show()
        pump(0.2)  # the first show fits the window to the screen
        _go(watch_window, pump, pump_until, left_at)
        inspector.setFloating(True)
        pump(0.2)
        window = request.getfixturevalue("shown_window")
        keys = window.settings.allKeys()
        assert [key for key in keys if key.startswith("layouts/auto/")] == []
        assert not inspector.isFloating()
        assert not inspector.isHidden()
    finally:
        watch_window.hide()
