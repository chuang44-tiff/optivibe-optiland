"""The care a dock of ours gets in Optiland's window.

A :class:`TabbedDock` starts a dock as a tab behind one of Optiland's own,
gives it a toggle in the View menu, keeps it as the person had it when
Optiland lays the window out again, shows it on request and takes it away.
:func:`join_design_workspace` names docks in the Design workspace.

Nothing of PySide6 or ``optiland_gui`` is imported here: the caller hands in
``gui``, the namespace of the classes it has loaded.
"""

from __future__ import annotations

import contextlib
import functools
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from types import SimpleNamespace


def find_view_menu(gui: SimpleNamespace, window: Any) -> Any:
    """The window's View menu, found by its title with ``&`` removed.

    Optiland's window keeps its menus in a QMenuBar it hands to its own
    title bar, so ``window.menuBar()`` is empty: every menu bar the window
    owns is looked through, by public Qt API.

    Args:
        gui: The loaded GUI classes.
        window: The main window.

    Returns:
        The menu, or None.
    """
    found = None
    for bar in [window.menuBar(), *window.findChildren(gui.QMenuBar)]:
        for action in bar.actions():
            menu = action.menu()
            if menu is not None and action.text().replace("&", "") == "View":
                found = menu
    return found


def join_design_workspace(
    gui: SimpleNamespace, panels: Any, pairs: Sequence[tuple[str, str]]
) -> Callable[[], None] | None:
    """Put docks into the Design workspace, each as a tab of its host.

    Optiland rebuilds a workspace from its description whenever the window
    changes size class or the layout is reset, and hides every panel the
    description does not name. Naming a dock there, behind its host, keeps its
    tab through such a rebuild.

    Args:
        gui: The loaded GUI classes.
        panels: The window's panel manager.
        pairs: ``(host key, dock key)`` for each dock.

    Returns:
        The call that restores the descriptions that were found (once; a second
        call does nothing), or None without a Design workspace.
    """
    base = getattr(panels, "workspaces", {}).get("design")
    if base is None:
        return None

    def tabbed(node: Any) -> Any:
        if isinstance(node, str):
            added = tuple(dock for host, dock in pairs if host == node)
            return gui.Tabs((node, *added)) if added else node
        if isinstance(node, gui.Tabs):
            added = tuple(
                dock
                for host, dock in pairs
                if host in node.keys and dock not in node.keys
            )
            return replace(node, keys=(*node.keys, *added)) if added else node
        if isinstance(node, gui.Split):
            children = tuple((size, tabbed(child)) for size, child in node.children)
            return gui.Split(node.orientation, children)
        return node

    variants = {
        size_class: panels.spec_for("design", size_class)
        for size_class in ("compact", "regular", "wide")
    }
    panels.register_workspace(
        "design",
        replace(base, layout=tabbed(base.layout)),
        variants={
            size_class: replace(spec, layout=tabbed(spec.layout))
            for size_class, spec in variants.items()
        },
    )
    restored = []

    def restore() -> None:
        if not restored:
            restored.append(True)
            panels.register_workspace("design", base, variants=variants)

    return restore


class TabbedDock:
    """One dock of ours on the window, from attaching it to taking it away.

    The dock is kept as the person had it (closed or not, a tab of its host or
    not) for after Optiland lays Design out again.

    Attributes:
        dock: The dock widget.
        removed: True once :meth:`remove` was called; nothing acts after that.
        watched: ``(signal, slot)`` of every connection to undo.
        settle_queued: Whether a look at the dock waits for the event loop.
    """

    def __init__(
        self,
        gui: SimpleNamespace,
        window: Any,
        dock: Any,
        key: str,
        host_attribute: str,
        toggle_text: str,
        *,
        settle: Callable[[], None] | None = None,
        put_back: Callable[[Any], None] | None = None,
    ) -> None:
        """Attach the dock to the window.

        Args:
            gui: The loaded GUI classes.
            window: The main window.
            dock: The dock widget, with its contents.
            key: Its name in the panel manager's layouts.
            host_attribute: The panel manager's attribute of the dock it is a
                tab of.
            toggle_text: Text of its entry in the View menu.
            settle: What a queued look calls; :meth:`settle` if None.
            put_back: What a look calls to restore; :meth:`put_back` if None.

        Raises:
            Exception: What attaching raised; the dock is removed first.
        """
        self._gui = gui
        self._window = window
        self.dock = dock
        self._host_attribute = host_attribute
        self._call_settle = settle or self.settle
        self._call_put_back = put_back or self.put_back
        self.removed = False
        # The panel as the person had it: closed or not, a tab of its
        # host or not, the size class it was last seen at, and whether Design
        # was left since.
        self._closed = False
        self._beside = True
        panels = getattr(window, "panel_manager", None)
        self._dock_class = getattr(panels, "size_class", None)
        self._design_left = getattr(panels, "current_workspace", None) != "design"
        self.watched: list[tuple[Any, Any]] = []
        self.settle_queued = False
        self._settle_remembers = False
        self._settling = False
        self._view_menu: Any = None
        try:
            self._attach(panels, key, toggle_text)
        except BaseException:
            self.remove()
            raise

    def _attach(self, panels: Any, key: str, toggle_text: str) -> None:
        """Add the dock, register it, give it its toggle and watch the layout."""
        gui, dock = self._gui, self.dock
        host = self._host(panels)
        self._window.addDockWidget(gui.Qt.DockWidgetArea.RightDockWidgetArea, dock)
        if host is not None:
            # From the event loop, not here: tabbing before main() has shown
            # the window leaves stray tab strips painted over the lens editor.
            gui.QTimer.singleShot(0, dock, functools.partial(self.tab_behind, host))
        register = getattr(panels, "register_dock", None)
        if register is not None:
            register(key, dock)
        toggle = dock.toggleViewAction()
        toggle.setText(toggle_text)  # Optiland's own naming for its panels
        self._view_menu = find_view_menu(gui, self._window)
        if self._view_menu is not None:
            self._view_menu.addAction(toggle)
        self._connect(toggle.triggered, lambda checked: checked and self.show())
        self._watch_panels(panels, host)

    def _host(self, panels: Any) -> Any:
        """The dock this one is a tab of, or None."""
        return getattr(panels, self._host_attribute, None)

    def _connect(self, signal: Any, slot: Any) -> None:
        """Connect, and remember what is to be undone."""
        signal.connect(slot)
        self.watched.append((signal, slot))

    def _watch_panels(self, panels: Any, host: Any) -> None:
        """Look at the dock again after a layout change or a change of its own.

        The sidebar's dock moves whenever Optiland lays a workspace out; that
        may call for putting the dock back. The dock's own signals do too, and
        otherwise say what the person wants from now on. A window without a
        panel manager, sidebar or host is left alone.
        """
        sidebar = getattr(panels, "sidebar", None)
        if sidebar is None or host is None:
            return
        laid_out = functools.partial(self._queue_settle, False)
        changed = functools.partial(self._queue_settle, True)
        for signal, slot in (
            (sidebar.dockLocationChanged, laid_out),
            (self.dock.toggleViewAction().toggled, changed),
            (self.dock.dockLocationChanged, changed),
            (self.dock.topLevelChanged, changed),
        ):
            self._connect(signal, slot)

    def _queue_settle(self, remembers: bool, *_args: Any) -> None:
        """Run a look at the dock once, on the next turn of the event loop.

        Args:
            remembers: Whether the dock's own signal asked, so that what the
                dock shows may be taken for the person's choice.
        """
        if self._settling:
            return
        self._settle_remembers |= remembers
        if not self.settle_queued:
            self.settle_queued = True
            self._gui.QTimer.singleShot(0, self.dock, self._call_settle)

    def settle(self) -> None:
        """Put the dock back after a new layout, or remember how it stands.

        After Optiland has laid Design out for another size class, or on the
        way back from another workspace, a closed dock is closed again, an
        open one open, and one that was a tab of its host is its tab. At any
        other time the dock's own changes are the person's, and are
        remembered. No saved layout is read or written.
        """
        remembers, self._settle_remembers = self._settle_remembers, False
        self.settle_queued = False
        if self.removed:
            return
        panels = getattr(self._window, "panel_manager", None)
        host = self._host(panels)
        if panels is None or host is None:
            return
        if panels.current_workspace != "design":
            self._design_left = True
        elif self._design_left or panels.size_class != self._dock_class:
            self._call_put_back(host)
            self._dock_class = panels.size_class
            self._design_left = False
        elif remembers:
            # hidden, not invisible: the window may be hidden or minimized
            self._closed = self.dock.isHidden()
            if not self._closed and self._can_host(host):
                self._beside = host in self._window.tabifiedDockWidgets(self.dock)

    def put_back(self, host: Any) -> None:
        """Change what differs from how the person had the dock.

        Args:
            host: The dock this one is a tab of.
        """
        dock = self.dock
        self._settling = True  # what is done here is not the person's doing
        try:
            if self._closed:
                if not dock.isHidden():
                    dock.hide()
                return
            if dock.isHidden():
                dock.show()
            if (
                self._beside
                and self._can_host(host)
                and host not in self._window.tabifiedDockWidgets(dock)
            ):
                if dock.isFloating():
                    dock.setFloating(False)
                # Qt keeps a dock in its old tab group unless it is taken off first
                self._window.removeDockWidget(dock)
                self._window.tabifyDockWidget(host, dock)
                dock.show()
                host.raise_()
        finally:
            self._settling = False

    def _can_host(self, host: Any) -> bool:
        """Whether the host is shown, docked and not floating."""
        return (
            host is not None
            and not host.isHidden()
            and not host.isFloating()
            and self._window.dockWidgetArea(host)
            != self._gui.Qt.DockWidgetArea.NoDockWidgetArea
        )

    def tab_behind(self, host: Any) -> None:
        """Make the dock a tab behind ``host`` and leave ``host`` in front.

        It does nothing when the host cannot take a tab, or when the person
        closed the dock or brought it to the front first.

        Args:
            host: The dock to tab behind.
        """
        if self.removed or not self._can_host(host) or self.dock.isHidden():
            return
        if (
            self._window.tabifiedDockWidgets(self.dock)
            and not self.dock.visibleRegion().isEmpty()
        ):
            return
        self._window.tabifyDockWidget(host, self.dock)
        host.raise_()

    def show(self) -> None:
        """Show the dock in front, as a tab of its host if it can.

        The dock is tabbed with the host only while that is shown and docked;
        otherwise it is shown where it already is. After :meth:`remove` it does
        nothing.
        """
        if self.removed:
            return
        host = self._host(getattr(self._window, "panel_manager", None))
        if self._can_host(host) and host not in self._window.tabifiedDockWidgets(
            self.dock
        ):
            # Qt keeps a dock in its old tab group unless it is taken off first
            self._window.removeDockWidget(self.dock)
            self._window.tabifyDockWidget(host, self.dock)
        self.dock.show()
        self.dock.raise_()

    def remove(self) -> None:
        """Take the dock off the window, but leave the widget alive.

        The dock is not deleted: the panel manager keeps its key, so the widget
        goes only with the window. What can be undone is: the dock leaves
        ``all_docks``, its toggle leaves the View menu and is hidden and
        disabled, and its object name is cleared so that no saved layout finds
        it again. Arranging panes may still attach it, hidden, to the window. A
        second call does nothing.
        """
        if self.removed:
            return
        self.removed = True
        toggle = self.dock.toggleViewAction()
        if self._view_menu is not None:
            # its menu bar is a child of the title bar Qt may have deleted
            with contextlib.suppress(RuntimeError):
                self._view_menu.removeAction(toggle)
        for signal, slot in self.watched:
            # a host may have destroyed the widget, or cut the signal, already
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(slot)
        self.watched = []
        panels = getattr(self._window, "panel_manager", None)
        docks = getattr(panels, "all_docks", None)
        if docks is not None and self.dock in docks:
            docks.remove(self.dock)
        toggle.setVisible(False)
        toggle.setEnabled(False)
        self.dock.hide()
        self._window.removeDockWidget(self.dock)
        # a saved layout finds a dock by this name and would show it again
        self.dock.setObjectName("")
