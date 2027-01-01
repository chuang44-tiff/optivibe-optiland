"""Configurations of one lens in Optiland's window: a table of gaps.

A :class:`ConfigurationTable` holds a few thicknesses per configuration.
:class:`ConfigurationState` switches the lens on screen by setting only those,
so an edit of anything else holds in every configuration. One gap of one
configuration is changed with :meth:`ConfigurationState.set_gap`. The table travels
with Optiland's undo history and a saved lens file (``connector.gui_state``).

The window's own optimizer and tolerancing work on the active configuration
only. A lens saved in the window is that configuration, with the table in its
``gui`` part; another program reads one configuration.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import weakref
from dataclasses import dataclass, replace
from numbers import Integral, Real
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import optiland.backend as be

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland_gui.optiland_connector import OptilandConnector

_LOGGER = logging.getLogger(__name__)
_TOLERANCE = 1e-9  # mm between a thickness on screen and the table's
_NO_TABLE_TEXT = "One configuration."
_NO_INDEX_TEXT = "No such configuration."
_NO_FIT_TEXT = "The surfaces have changed; the table no longer fits."
_STATES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()  # weak refs
_OPENED_COUNT = (
    "Opened from a file with {} configurations; the window shows only one of "
    "them. Saving over that file deletes the others."
)
_OPENED_TABLE = (
    "Opened from a file with Optiland's own table of configurations, which "
    "this window does not read. Saving over that file deletes that table."
)
_ZOOM_FILE = (
    "{} is a zoom file{}, and this window cannot open it. Ask the agent to load it."
)


def _is_int(value: Any) -> bool:
    """Whether ``value`` is a whole number; a bool is not."""
    return isinstance(value, Integral) and not isinstance(value, bool)


def _is_gap(value: Any) -> bool:
    """Whether ``value`` is a finite number; a bool is not."""
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    with contextlib.suppress(OverflowError):
        return math.isfinite(value)
    return False


@dataclass(frozen=True)
class ConfigurationTable:
    """The thicknesses that differ between the configurations of a lens.

    Attributes:
        names: 2 to 8 different names, one per configuration.
        surfaces: 1 to 8 surface numbers from 1, ascending.
        gaps: One tuple per configuration (the first included) with one
            thickness in mm per surface. Negative values occur behind mirrors.

    Raises:
        ValueError: If a value breaks one of these rules.
    """

    names: tuple[str, ...]
    surfaces: tuple[int, ...]
    gaps: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        """Check the values and keep them as tuples."""
        values = (self.names, self.surfaces, self.gaps)
        if not all(isinstance(value, list | tuple) for value in values):
            raise ValueError("names, surfaces and gaps are lists or tuples")
        names, surfaces = tuple(self.names), tuple(self.surfaces)
        if not 2 <= len(names) <= 8:
            raise ValueError("a table has 2 to 8 configurations")
        if not all(isinstance(name, str) and name.strip() for name in names):
            raise ValueError("every configuration needs a name")
        if len(set(names)) != len(names):
            raise ValueError("the names of the configurations must differ")
        if not 1 <= len(surfaces) <= 8:
            raise ValueError("a table has 1 to 8 surfaces")
        if not all(_is_int(s) and s >= 1 for s in surfaces):
            raise ValueError("a surface is a whole number from 1")
        if any(b <= a for a, b in zip(surfaces, surfaces[1:], strict=False)):
            raise ValueError("the surfaces must be ascending")
        if len(self.gaps) != len(names):
            raise ValueError("one row of gaps is needed per configuration")
        for row in self.gaps:
            if not isinstance(row, list | tuple) or len(row) != len(surfaces):
                raise ValueError("a row of gaps has one value per surface")
            if not all(_is_gap(gap) for gap in row):
                raise ValueError("a gap is a finite number")
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "surfaces", tuple(int(s) for s in surfaces))
        object.__setattr__(
            self, "gaps", tuple(tuple(float(g) for g in row) for row in self.gaps)
        )

    def with_gap(self, config: int, surface: int, value: float) -> ConfigurationTable:
        """Return a copy with one thickness changed.

        Args:
            config: Number of the configuration, from 0.
            surface: Surface number, one of :attr:`surfaces`.
            value: The new thickness in mm.

        Returns:
            The changed copy.

        Raises:
            ValueError: If the configuration or the surface is not in the
                table, or the value is not a finite number.
        """
        if not _is_int(config) or not 0 <= config < len(self.names):
            raise ValueError(f"there is no configuration {config!r}")
        if not _is_int(surface) or surface not in self.surfaces:
            raise ValueError(f"surface {surface!r} is not in the table")
        rows = [list(row) for row in self.gaps]
        rows[config][self.surfaces.index(surface)] = value
        return replace(self, gaps=rows)


def _screen_gaps(
    connector: OptilandConnector, surfaces: tuple[int, ...]
) -> tuple[float, ...]:
    """The thicknesses the lens on screen has at ``surfaces``."""
    optic = connector.get_optic()
    return tuple(
        float(np.ravel(be.to_numpy(optic.surfaces[k].thickness))[0]) for k in surfaces
    )


def _same(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    """Whether two rows of gaps agree; a value that is not finite never does."""
    return all(abs(x - y) <= _TOLERANCE for x, y in zip(a, b, strict=True))


def _check_on_screen(
    connector: OptilandConnector, table: ConfigurationTable, active: int
) -> None:
    """Raise ``ValueError`` unless the table describes the lens on screen."""
    if table.surfaces[-1] > connector.get_surface_count() - 2:
        raise ValueError("every surface must lie between object and image")
    if not _same(_screen_gaps(connector, table.surfaces), table.gaps[active]):
        raise ValueError("the gaps on screen are not those of the active one")


class ConfigurationState:
    """The table of a window's lens, its active configuration and the switch.

    A section of ``connector.gui_state``, one per connector (see
    :func:`configuration_state`). An edit of a gap goes into the active column;
    another lens has no table. A widget sets the hooks; one that raises is
    logged and stops nothing.

    Attributes:
        table: The configurations, or None.
        active: The configuration on screen, from 0; 0 without a table.
        fits: False once the lens's surfaces have changed; nothing switches.
        reason: Why the last switch or edit was refused; "" after a success.
        on_change: Called when the table, the active column or the fit changed.
        before_notify: Called in a switch before the window is told.
        on_foreign_change: Called first at a change that is not a switch.
    """

    name = "multi_configuration"
    schema = 1

    def __init__(self, connector: OptilandConnector) -> None:
        """Register with the connector, without a table.

        Args:
            connector: The window's connector.

        Raises:
            ValueError: If the connector has a configuration state already.
        """
        self._connector = connector
        connector.gui_state.register(self)
        _STATES[connector] = weakref.ref(self)
        self.table: ConfigurationTable | None = None
        self.active = 0
        self.fits = True
        self.reason = ""
        self.on_change: Callable[[], None] | None = None
        self.before_notify: Callable[[], None] | None = None
        self.on_foreign_change: Callable[[], None] | None = None
        self._count = 0
        self._under_way = ""  # what a second switch or edit is told
        self._own_change = False
        connector.opticLoaded.connect(self._on_loaded)
        connector.opticChanged.connect(self._on_changed)

    def set_table(self, table: ConfigurationTable, active: int = 0) -> None:
        """Take a table that describes the lens on screen; no undo step.

        Args:
            table: The configurations.
            active: The configuration that is on screen, from 0.

        Raises:
            ValueError: If ``active`` or a surface does not fit the lens, or
                the gaps on screen are not those of ``active``.
        """
        if not _is_int(active) or not 0 <= active < len(table.names):
            raise ValueError("the active configuration is outside the table")
        _check_on_screen(self._connector, table, active)
        self._put(table, active)

    def clear(self) -> None:
        """Remove the table; the lens stays as it is."""
        self._call(self.on_foreign_change)
        self._put(None)

    def detach(self) -> None:
        """Take a widget's three hooks back; the state goes on without it."""
        self.on_change = self.before_notify = self.on_foreign_change = None

    def activate(self, index: int) -> bool:
        """Put a configuration on screen, without an undo step.

        Args:
            index: The configuration, from 0.

        Returns:
            True when it is on screen; False when nothing was changed, with the
            reason in :attr:`reason`.
        """
        table = self.table
        if not _is_int(index):
            return self._refuse(_NO_INDEX_TEXT)
        if table is None:
            return self._refuse(_NO_TABLE_TEXT)
        if not 0 <= index < len(table.names):
            return self._refuse(_NO_INDEX_TEXT)
        if self.fits and self._connector.get_surface_count() != self._count:
            self.reason = _NO_FIT_TEXT  # on_change reads it
            self._put(table, self.active, False)
            return self._refuse(_NO_FIT_TEXT)  # whatever on_change did
        if not self.fits:
            return self._refuse(_NO_FIT_TEXT)
        if index == self.active:
            self.reason = ""
            return True
        if self._under_way:
            return self._refuse(self._under_way)
        if self._connector.is_optimization_running():
            return self._refuse("An optimization is running.")
        old = _screen_gaps(self._connector, table.surfaces)
        if not all(math.isfinite(gap) for gap in old):
            return self._refuse("A gap on screen is not a finite number.")
        rows = list(table.gaps)
        rows[self.active] = old
        table = replace(table, gaps=rows)
        before = (self.table, self.active, self.fits)
        self._under_way = "A switch is under way."
        try:
            self.table = table  # told of once, with what the switch did
            failed = self._set_gaps(table.surfaces, table.gaps[index], old)
            if failed is not None:
                gap = f"Surface {failed} does not take the gap of"
                text = f"{gap} {table.names[index]}."
                self.reason = text  # on_change reads it
                self._tell(before)
                return self._refuse(text)
            self.active = int(index)
            self.reason = ""
            self._tell(before)
            self._call(self.before_notify)
            self._own_change = True
            self._connector.notify_change()
        finally:
            self._under_way, self._own_change = "", False
        self.reason = ""
        return True

    def set_gap(self, config: int, surface: int, value: float) -> bool:
        """Change one gap of one configuration, as one undo step.

        The gap of the active configuration goes to the lens on screen too; a
        pickup or a solve may then move another gap of the table, which the
        table takes over.

        Args:
            config: The configuration, from 0.
            surface: A surface number of the table.
            value: The new thickness in mm.

        Returns:
            True when the table holds the value; False when nothing was changed,
            with the reason in :attr:`reason`.
        """
        table = self.table
        if table is None:
            return self._refuse(_NO_TABLE_TEXT)
        if not _is_int(config) or not 0 <= config < len(table.names):
            return self._refuse(_NO_INDEX_TEXT)
        if not _is_int(surface) or surface not in table.surfaces:
            return self._refuse("The table has no such surface.")
        if not _is_gap(value):
            return self._refuse("A gap is a finite number.")
        if self.fits and self._connector.get_surface_count() != self._count:
            self.reason = _NO_FIT_TEXT  # on_change reads it
            self._put(table, self.active, False)
            return self._refuse(_NO_FIT_TEXT)  # whatever on_change did
        if not self.fits:
            return self._refuse(_NO_FIT_TEXT)
        if self._under_way:
            return self._refuse(self._under_way)
        if self._connector.is_optimization_running():
            return self._refuse("An optimization is running.")
        old = _screen_gaps(self._connector, table.surfaces)
        if not all(math.isfinite(gap) for gap in old):
            return self._refuse("A gap on screen is not a finite number.")
        value = float(value)
        before = (self.table, self.active, self.fits)
        rows = list(table.gaps)
        rows[self.active] = old
        table = replace(table, gaps=rows)
        column = table.surfaces.index(surface)
        refused, typed = "", table.gaps[config][column] != value
        shown = config == self.active  # a listener may change the active one
        self._under_way = "An edit is under way."
        try:
            # the screen's row first: what an undo step captures fits its lens
            self.table = table
            if typed:
                refused = self._edit_gap(table, config, column, value, shown)
            self.reason = refused  # on_change reads it
            self._tell(before)
            if typed and not refused and shown:
                self._call(self.on_foreign_change)
                self._own_change = True
                self._connector.notify_change()
        finally:
            self._under_way, self._own_change = "", False
        self.reason = refused
        return not refused

    def capture(self) -> dict:
        """Return the state as JSON types; it does not read the screen."""
        if self.table is None:
            return {}
        return {
            "names": list(self.table.names),
            "surfaces": list(self.table.surfaces),
            "gaps": [list(row) for row in self.table.gaps],
            "active": self.active,
            "fits": self.fits,
        }

    def restore(self, data: dict | None) -> None:
        """Restore a captured state, as undo, redo and opening a file do.

        Args:
            data: Output of :meth:`capture`; None or an empty table removes the
                table.

        Raises:
            ValueError: If the data is no table, or a fitting table does not
                describe the lens on screen.
        """
        if data is None or (isinstance(data, dict) and set(data) <= {"schema"}):
            self._put(None)
            return
        try:
            table = ConfigurationTable(data["names"], data["surfaces"], data["gaps"])
            active, fits = data["active"], data["fits"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"no configuration table: {exc}") from exc
        if not _is_int(active) or not 0 <= active < len(table.names):
            raise ValueError("the active configuration is outside the table")
        if not isinstance(fits, bool):
            raise ValueError("fits must be true or false")
        if fits:
            _check_on_screen(self._connector, table, active)
        self._put(table, active, fits)

    def remap_surfaces(self, mapping: dict[int, int | None]) -> list[str]:
        """Surfaces were inserted or removed: the table no longer fits.

        Args:
            mapping: Old surface number to new number, unused.

        Returns:
            No removals.
        """
        if self.table is not None:
            self._put(self.table, self.active, False)
        return []

    def _put(
        self, table: ConfigurationTable | None, active: int = 0, fits: bool = True
    ) -> None:
        """Take a new state and announce it if it differs."""
        old = (self.table, self.active, self.fits)
        self.table, self.active, self.fits = table, int(active), fits
        self._count = self._connector.get_surface_count()
        self._tell(old)

    def _tell(self, old: tuple) -> None:
        """Call ``on_change`` if the state is not ``old`` any more."""
        if old != (self.table, self.active, self.fits):
            self._call(self.on_change)

    def _call(self, hook: Callable[[], None] | None) -> None:
        """Call a widget's hook, if set; what it raises stops nothing."""
        if hook is None:
            return
        try:
            hook()
        except Exception:
            _LOGGER.warning("A configuration hook failed", exc_info=True)

    def _refuse(self, reason: str) -> bool:
        """Keep why nothing was switched; returns False."""
        self.reason = reason
        return False

    def _edit_gap(
        self,
        table: ConfigurationTable,
        config: int,
        column: int,
        value: float,
        shown: bool,
    ) -> str:
        """Change the table, and the lens when ``shown``: ``config`` is on screen.

        Returns:
            "" after one undo step, or why nothing was changed.
        """
        surface = table.surfaces[column]

        def back() -> None:
            # before an undo step is left: its table must fit its lens
            self.table = table
            if shown:
                row = table.gaps[config]
                self._set_gaps(table.surfaces, row, row)

        try:
            with self._connector.gui_state_edit("Edit configuration"):
                try:
                    if not shown:
                        self.table = table.with_gap(config, surface, value)
                        return ""
                    old = table.gaps[config][column]
                    failed = self._set_gaps((surface,), (value,), (old,))
                    if failed is None:
                        held = list(_screen_gaps(self._connector, table.surfaces))
                        held[column] = value
                        pairs = zip(table.surfaces, held, strict=True)
                        wrong = [k for k, gap in pairs if not math.isfinite(gap)]
                        if wrong:
                            back()
                            failed = wrong[0]
                    if failed is not None:
                        return f"Surface {failed} does not take this gap."
                    rows = list(table.gaps)
                    rows[config] = held
                    self.table = replace(table, gaps=rows)
                except Exception:
                    back()
                    raise
        except Exception:
            back()
            _LOGGER.warning("A gap could not be edited", exc_info=True)
            return "The edit failed."
        return ""

    def _set_gaps(
        self, surfaces: tuple[int, ...], new: tuple[float, ...], old: tuple
    ) -> int | None:
        """Set ``new`` and return None, or leave ``old`` and name the surface."""
        updater = self._connector.get_optic().updater
        refused = surfaces[0]
        try:
            for refused, gap in zip(surfaces, new, strict=True):
                updater.set_thickness(gap, refused)
            updater.update()
            held = _screen_gaps(self._connector, surfaces)
            pairs = zip(surfaces, held, new, strict=True)
            wrong = [k for k, a, b in pairs if not _same((a,), (b,))]
            if not wrong:
                return None
            refused = wrong[0]
        except Exception:
            pass
        for k, gap in zip(surfaces, old, strict=True):
            with contextlib.suppress(Exception):
                updater.set_thickness(gap, k)
        with contextlib.suppress(Exception):
            updater.update()
        return refused

    def _on_loaded(self) -> None:
        """Another lens: no table, until the registry restores one."""
        self._own_change = False  # the next signal is not the switch's
        self._call(self.on_foreign_change)
        self._put(None)

    def _on_changed(self) -> None:
        """Follow an edit of the lens that is not a switch."""
        if self._own_change:  # the switch's own signal, the first one only
            self._own_change = False
            if self._is_as_switched():  # a slot before this one may have edited
                return
        self._call(self.on_foreign_change)
        table = self.table
        if table is None or not self.fits:
            return
        same_count = self._connector.get_surface_count() == self._count
        gaps = _screen_gaps(self._connector, table.surfaces) if same_count else ()
        if not same_count or not all(math.isfinite(gap) for gap in gaps):
            self._put(table, self.active, False)
            return
        rows = list(table.gaps)
        rows[self.active] = gaps
        self._put(replace(table, gaps=rows), self.active)

    def _is_as_switched(self) -> bool:
        """Whether the lens on screen is the active column of a fitting table."""
        table = self.table
        return (
            table is not None
            and self.fits
            and self._connector.get_surface_count() == self._count
            and _same(
                _screen_gaps(self._connector, table.surfaces), table.gaps[self.active]
            )
        )


def configuration_state(connector: OptilandConnector) -> ConfigurationState:
    """The one state of a connector, which every widget on its window shares.

    Args:
        connector: The window's connector.

    Returns:
        The same object for every call, made and registered at the first one.
    """
    state = _STATES.get(connector, lambda: None)()
    if state is None:
        state = ConfigurationState(connector)
    return state


def _read_object(path: str) -> dict | None:
    """The JSON object of a file; None when it cannot be read or is none."""
    try:
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _is_table(value: Any) -> bool:
    """Whether a section of a file's ``gui`` part holds a table."""
    return isinstance(value, dict) and bool(set(value) - {"schema"})


def opened_note(path: str) -> str:
    """What to say of a file that was opened in the window.

    Args:
        path: The lens file.

    Returns:
        The note of a file with Optiland's own table of configurations, else
        "", also for a file that cannot be read.
    """
    gui = (_read_object(path) or {}).get("gui")
    if not isinstance(gui, dict):
        return ""
    theirs = gui.get("configurations")
    if not _is_table(theirs):
        return ""
    entries = theirs.get("configurations")
    # beside a table of ours the panel shows configurations: no count then
    ours = _is_table(gui.get("multi_configuration"))
    if isinstance(entries, list) and len(entries) >= 2 and not ours:
        return _OPENED_COUNT.format(len(entries))
    return _OPENED_TABLE


def zoom_file_note(path: str) -> str:
    """What to say of a file that the window could not open.

    Args:
        path: The file.

    Returns:
        The note of a zoom file that ``save_lens`` wrote, else "", also for a
        file that cannot be read.
    """
    data = _read_object(path) or {}
    if not {"optivibe_zoom", "configurations"} <= data.keys():
        return ""
    entries = data["configurations"]
    several = isinstance(entries, list) and len(entries) >= 2
    count = f" with {len(entries)} configurations" if several else ""
    return _ZOOM_FILE.format(Path(path).name, count)
