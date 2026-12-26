"""The glasses keep their size in the 2D drawing of a zoom.

Optiland draws a glass without an aperture as large as the beam of the lens on
screen, so on a zoom the glasses change size when the groups move.
:class:`EqualSizes` finds the largest beam at every surface over all
configurations and hands the drawing, and nothing else, a copy of the lens that
has those sizes as drawing-only apertures. The lens in the window, its file, the
analyses and the undo history never see them. Only public names of Optiland are
used.
"""

from __future__ import annotations

import contextlib
import copy
import math
from dataclasses import dataclass, field
from numbers import Real
from typing import TYPE_CHECKING, Any

import numpy as np
import optiland.backend as be
from optiland.physical_apertures import RadialAperture, UnclippedAperture
from optiland_gui.services.job_records import OpticSnapshot
from PySide6.QtCore import QEvent, QObject, QTimer
from shiboken6 import isValid

from optivibe_optiland._compat import json_safe

if TYPE_CHECKING:
    from optiland.optic import Optic

    from optivibe_optiland.multiconfig import ConfigurationTable

_TARGET = "optivibe-equal-sizes"
_HANDLER = "optiland_gui.services.layout_tasks:prepare_2d"
_TOLERANCE = 1e-9  # mm between a thickness a lens holds and the table's
_REDRAW = 1e-3  # sizes that differ by less, of the larger, look the same
_NOTES = 8  # copies that may wait for their drawing, against leaks only
_BROKEN = 3  # rounds in a row that may end unfinished before it gives up


def _same(a: Any, b: Any) -> bool:
    """Whether two fingerprints are one; numbers to the last digits."""
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(_same(value, b[key]) for key, value in a.items())
        )
    if isinstance(a, list | tuple):
        return (
            isinstance(b, list | tuple) and len(a) == len(b) and all(map(_same, a, b))
        )
    if isinstance(a, Real) and not isinstance(a, bool):
        if not isinstance(b, Real) or isinstance(b, bool):
            return False
        both_nan = math.isnan(a) and math.isnan(b)
        return both_nan or math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    return type(a) is type(b) and a == b


def _differ(wanted: dict[int, float], drawn: dict[int, float]) -> bool:
    """Whether a drawing with ``drawn`` sizes looks unlike one with ``wanted``."""
    if wanted.keys() != drawn.keys():
        return True
    return any(
        abs(size - drawn[k]) > _REDRAW * max(size, drawn[k])
        for k, size in wanted.items()
    )


def _at_configuration(lens: Optic, table: ConfigurationTable, index: int) -> Optic:
    """A copy of ``lens`` with the thicknesses of one configuration.

    Raises:
        ValueError: If the copy does not hold them, as a pickup may see to.
    """
    made = copy.deepcopy(lens)
    for surface, gap in zip(table.surfaces, table.gaps[index], strict=True):
        made.updater.set_thickness(gap, surface)
    made.updater.update()
    for surface, gap in zip(table.surfaces, table.gaps[index], strict=True):
        held = float(np.ravel(be.to_numpy(made.surfaces[surface].thickness))[0])
        if not abs(held - gap) <= _TOLERANCE:
            msg = f"surface {surface} does not hold its thickness"
            raise ValueError(msg)
    return made


@dataclass(frozen=True)
class _Sizes:
    """The sizes, one per surface, and the table they were made for."""

    names: tuple[str, ...]
    surfaces: tuple[int, ...]
    values: tuple[float, ...]
    fingerprint: dict


@dataclass
class _Round:
    """One job per configuration, one after the other."""

    fingerprint: dict
    lens: Any
    table: Any
    parameters: dict
    extents: list = field(default_factory=list)
    job_id: int | None = None


class _Connector:
    """The connector of the drawing: everything its own, but the lens."""

    def __init__(self, connector: Any, lens_to_draw: Any) -> None:
        """Pass on to ``connector``; ``get_optic`` is ``lens_to_draw``."""
        self._connector = connector
        self.get_optic = lens_to_draw

    def __getattr__(self, name: str) -> Any:
        """Everything else is the connector's."""
        return getattr(self._connector, name)


class EqualSizes(QObject):
    """Give the 2D view's drawings of a zoom one size per glass.

    Every trigger only starts a timer; :meth:`settle`, after quiet, compares
    what is drawn with what should be drawn, and what is known with what is
    asked. A view without a ``layout_job`` as Optiland 0.7 has it is left alone.
    """

    def __init__(
        self, connector: Any, view: Any, panel: Any, quiet_ms: int = 500
    ) -> None:
        """Stand between the view's layout job, its lens and its drawing.

        Args:
            connector: The window's connector.
            view: The 2D layout view.
            panel: The panel of configurations: ``table()``, ``state.fits`` and
                the signal ``tableChanged``.
            quiet_ms: How long nothing may happen before :meth:`settle`.
        """
        job = getattr(view, "layout_job", None)
        needed = (
            "connector",
            "present",
            "parameters",
            "target",
            "invalidate",
            "cancel",
        )
        usable = (
            job is not None
            and all(hasattr(job, name) for name in needed)
            and hasattr(view, "plot_optic")
            and hasattr(view, "preserve_zoom")
            and hasattr(view, "fit_view_pill")
        )
        super().__init__(view if usable else None)
        self._detached = not usable
        if not usable:
            return
        self._connector, self._view, self._panel = connector, view, panel
        self._sizes: _Sizes | None = None
        self._failed: dict | None = None  # the fingerprint that gave no sizes
        self._broken: tuple[dict | None, int] = (None, 0)
        self._round: _Round | None = None
        self._notes: list[tuple[tuple, tuple, dict]] = []  # copy, real, sizes
        self._paired: dict | None = None  # the context of the sized drawing
        self._drawn: dict[int, float] = {}
        self._asked: tuple | None = None  # the drawing asked for last
        self._agent_running = False
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(quiet_ms)
        self.timer.timeout.connect(self.settle)

        self._stand_in = _Connector(connector, self._lens_to_draw)
        self._real_present = job.present
        self._hook = self._present
        job.connector, job.present = self._stand_in, self._hook
        jobs = connector.calculation_jobs
        self._links = [
            (connector.document_state.changed, self._trigger),
            (panel.tableChanged, self._trigger),
            (jobs.state_changed, self._on_job_state),
            (jobs.finished, self._on_finished),  # after the view's own
        ]
        service = getattr(connector, "optimization_service", None)
        if service is not None:
            self._links += [
                (service.stateChanged, self._on_own_run),
                (service.failed, self._on_own_run),
            ]
        for signal, slot in self._links:
            signal.connect(slot)
        view.installEventFilter(self)
        self.timer.start()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        """A view that is hidden asks for nothing; shown, it is looked at."""
        if watched is getattr(self, "_view", None):
            if event.type() == QEvent.Type.Show:
                self.timer.start()
            elif event.type() == QEvent.Type.Hide:
                self._rest()
        return False

    def set_agent_running(self, running: bool) -> None:
        """Say whether the agent's run is on; no sizes are sought meanwhile."""
        if self._detached or running == self._agent_running:
            return
        self._agent_running = running
        if running:
            self._rest()
        else:
            self.timer.start()

    def wanted(self, lens: Optic) -> dict[int, float]:
        """The sizes that would be put on ``lens``.

        Args:
            lens: The lens to draw.

        Returns:
            Surface number to radius in mm; empty when the sizes do not fit.
        """
        sizes, table = self._sizes, self._panel.table()
        if (
            sizes is None
            or table is None
            or not self._panel.state.fits
            or (table.names, table.surfaces) != (sizes.names, sizes.surfaces)
            or len(lens.surfaces) != len(sizes.values)
        ):
            return {}
        return {
            k: size
            for k, size in enumerate(sizes.values)
            if 0 < k < len(sizes.values) - 1
            and size > 0
            and not lens.surfaces[k].is_stop
            and lens.surfaces[k].aperture is None
        }

    def settle(self) -> None:
        """Draw again if the drawing is not as it should be; seek new sizes."""
        if self._detached:
            return
        self.timer.stop()
        if (
            not self._view.isVisible()
            or self._agent_running
            or self._connector.is_optimization_running()
        ):
            return
        now = None
        if self._panel.table() is not None and self._panel.state.fits:
            now = self._fingerprint()
            if now is None:
                self._sizes = None
        if self._round is not None and not _same(self._round.fingerprint, now):
            self._cancel()
        self._draw_if_needed()
        known = None if self._sizes is None else self._sizes.fingerprint
        if (
            now is not None
            and self._round is None
            and not _same(now, known)
            and not _same(now, self._failed)
        ):
            self._start(now)

    def detach(self) -> None:
        """Give the view back as it was; safe twice and after the window."""
        if self._detached:
            return
        self._detached = True
        noted, self._notes = bool(self._notes), []
        self._sizes = self._paired = self._round = None
        alive = isValid(self)  # else Qt has taken the view, and this with it
        if alive:
            for signal, slot in self._links:
                with contextlib.suppress(RuntimeError, TypeError):
                    signal.disconnect(slot)
            self.timer.stop()
        # last: a queued job says "cancelled" at once, and nobody may hear it
        with contextlib.suppress(RuntimeError):
            self._connector.calculation_jobs.cancel_target(_TARGET)
        if not alive:
            return
        with contextlib.suppress(RuntimeError):
            self._view.removeEventFilter(self)
            job = self._view.layout_job
            if job.connector is self._stand_in:
                job.connector = self._connector
            if job.present is self._hook:
                job.present = self._real_present
            if noted:  # a sized copy may be on its way to the canvas
                job.cancel()
                if self._view.isVisible():
                    job.invalidate()

    # -- triggers ----------------------------------------------------------

    def _trigger(self, *_args: Any) -> None:
        self.timer.start()

    def _rest(self) -> None:
        """Stop the timer and the round, until a trigger."""
        self.timer.stop()
        self._cancel()

    def _on_own_run(self, *_args: Any) -> None:
        if self._connector.is_optimization_running():
            self._rest()
        else:
            self.timer.start()

    def _on_job_state(self, request: Any, state: str) -> None:
        # a new drawing: the number of rays, say, may be another
        if state == "queued" and request.target == self._view.layout_job.target:
            self.timer.start()

    # -- the drawing -------------------------------------------------------

    def _lens_to_draw(self) -> Optic:
        """The lens the view takes its drawing from: a sized copy, or the lens."""
        real = self._connector.get_optic()
        wanted = self.wanted(real)
        if not wanted:
            return real
        try:
            sized = copy.deepcopy(real)
            for k, size in wanted.items():
                aperture = UnclippedAperture(RadialAperture(r_max=size))
                sized.surfaces[k].aperture = aperture
        except Exception:  # noqa: BLE001 - drawn as Optiland does
            self._failed, self._sizes = self._sizes.fingerprint, None
            return real
        self._notes.append((tuple(sized.surfaces), tuple(real.surfaces), wanted))
        del self._notes[:-_NOTES]
        return sized

    def _take_note(self, context: dict) -> tuple | None:
        """The note of the copy ``context`` was made from, taken off the list."""
        identities = context["surface_identities"]
        for number, note in enumerate(self._notes):
            if len(note[0]) == len(identities) and all(
                a is b for a, b in zip(note[0], identities, strict=True)
            ):
                return self._notes.pop(number)
        return None

    def _present(self, data: Any, context: dict, restyle: bool = False) -> None:
        """Present with the surfaces of the lens in the window, not the copy's."""
        note = self._take_note(context)
        if note is not None:  # in the same dict: the view keeps and redraws it
            context["surface_identities"] = note[1]
        self._real_present(data, context, restyle)
        if note is not None:
            self._drawn, self._paired = note[2], context
        elif context is not self._paired:
            self._drawn, self._paired = {}, None
        if not restyle:
            self._asked = None
        self.timer.start()

    def _draw_if_needed(self) -> None:
        """Have the view drawn again when the sizes on screen are not right."""
        wanted = self.wanted(self._connector.get_optic())
        job = self._view.layout_job
        if not _differ(wanted, self._drawn):
            return
        if self._connector.calculation_jobs.has_target(job.target):
            return  # its drawing is presented, and then this is looked at again
        state = (self._connector.document_state.token, wanted)
        if state == self._asked:
            return  # a drawing that fails is not asked for again and again
        self._asked = state
        keep = self._view.preserve_zoom or not self._view.fit_view_pill.isHidden()
        job.invalidate()
        self._view.plot_optic(preserve_zoom=keep)

    # -- the sizes ---------------------------------------------------------

    def _fingerprint(self) -> dict | None:
        """What the sizes follow from, or None when it cannot be said."""
        try:
            table = self._panel.table()
            lens = _at_configuration(self._connector.get_optic(), table, 0)
            return {
                "lens": json_safe(lens.to_dict()),
                "table": [table.names, table.surfaces, table.gaps],
                "parameters": self._view.layout_job.parameters(),
            }
        except Exception:  # noqa: BLE001 - no fingerprint, no sizes
            return None

    def _start(self, fingerprint: dict) -> None:
        try:
            self._round = _Round(
                fingerprint,
                copy.deepcopy(self._connector.get_optic()),
                self._panel.table(),
                self._view.layout_job.parameters(),
            )
            self._submit()
        except Exception:  # noqa: BLE001
            self._fail(fingerprint)

    def _submit(self) -> None:
        """The job of the next configuration of the round."""
        current = self._round
        lens = _at_configuration(current.lens, current.table, len(current.extents))
        request = self._connector.calculation_jobs.submit(
            _TARGET,
            _HANDLER,
            OpticSnapshot.capture(lens),
            current.parameters,
            priority="low",
        )
        current.job_id = request.job_id

    def _cancel(self) -> None:
        """Drop the round; its job's end then goes unheard."""
        if self._round is not None:
            self._round = None
            self._connector.calculation_jobs.cancel_target(_TARGET)

    def _start_again(self) -> None:
        """The round is cancelled: nothing changes, and it is looked at again."""
        self._round = None
        self.timer.start()

    def _fail(self, fingerprint: dict) -> None:
        """No sizes for this fingerprint: drawn as Optiland does."""
        self._round = None
        self._sizes, self._failed = None, fingerprint
        self.settle()

    def _on_finished(self, result: Any) -> None:
        request = result.request
        if request.target == self._view.layout_job.target:
            if request.context is not None:  # ended without being presented
                self._take_note(request.context)
            return
        current = self._round
        if current is None or request.job_id != current.job_id:
            return
        current.job_id = None
        if result.status == "cancelled" or not result.current:
            self._start_again()
        elif result.status != "succeeded":
            self._on_failed_job(result, current)
        else:
            self._on_extent(result.data, current)

    def _on_failed_job(self, result: Any, current: _Round) -> None:
        if not result.infrastructure_error:
            self._fail(current.fingerprint)
            return
        last, count = self._broken
        count = count + 1 if _same(last, current.fingerprint) else 1
        self._broken = (current.fingerprint, count)
        if count < _BROKEN:
            self._start_again()
        else:
            self._fail(current.fingerprint)

    def _on_extent(self, data: Any, current: _Round) -> None:
        """Take one configuration's beam radii; after the last, the sizes."""
        try:
            extent = np.asarray(data["extent"], dtype=float)
            if extent.shape != (len(current.lens.surfaces),):
                msg = "one radius per surface is needed"
                raise ValueError(msg)
            current.extents.append(np.where(np.isfinite(extent), extent, 0.0))
            if len(current.extents) < len(current.table.names):
                self._submit()
                return
        except Exception:  # noqa: BLE001
            self._fail(current.fingerprint)
            return
        if not _same(current.fingerprint, self._fingerprint()):
            self._start_again()
            return
        largest = np.maximum(np.max(current.extents, axis=0), 0.0)
        self._sizes = _Sizes(
            current.table.names,
            current.table.surfaces,
            tuple(largest.tolist()),
            current.fingerprint,
        )
        self._round, self._broken = None, (None, 0)
        self.settle()
