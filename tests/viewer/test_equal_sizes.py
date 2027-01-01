"""The glasses keep their size in the 2D drawing of a zoom.

``settle`` is called where the timer would call it: the timer is set to an hour
and ``isActive`` shows that a trigger started it. The drawings are real; where a
test is about the rounds, their jobs are held back and ended by the test.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

import numpy as np  # noqa: E402
from optiland.physical_apertures import RadialAperture  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402
from PySide6.QtCore import QCoreApplication, QEvent  # noqa: E402

from optivibe_optiland import equal_sizes as module  # noqa: E402
from optivibe_optiland.equal_sizes import EqualSizes  # noqa: E402
from optivibe_optiland.multiconfig import ConfigurationTable  # noqa: E402
from optivibe_optiland.multiconfig_panel import (  # noqa: E402
    MultiConfigurationPanel,
)

SURFACES = (2, 4)
NAMES = ("near", "far")
HOUR = 3_600_000
TIMEOUT = 60.0
UP_TO_DATE = "Layout is up to date."


@pytest.fixture(scope="module")
def shown(watch_window, pump_until):
    watch_window.resize(1400, 800)
    watch_window.show()
    view = watch_window.panel_manager.viewer_panel.viewer2D
    assert pump_until(view.isVisible, TIMEOUT)
    return watch_window


class Rig:
    """One zoom in the shown window, its panel and its sizes."""

    def __init__(self, window, until, monkeypatch, at_end):
        """Load the lens, draw it, and make the panel and the sizes."""
        self.window, self.until, self.monkeypatch = window, until, monkeypatch
        self.connector = window.connector
        self.jobs = self.connector.calculation_jobs
        self.view = window.panel_manager.viewer_panel.viewer2D
        self.job = self.view.layout_job
        # Optiland gives its calculation process 30 s to start, which a slow
        # machine can miss: the waiting drawings then fail, and nothing here
        # asks again as the viewer does. ``drawn_up`` does, once, for a drawing
        # that never ran; one that died running could be a crash in it.
        self._ran: set = set()
        self._never_started = self._asked_again = False
        self.jobs.state_changed.connect(self._note_state)
        self.jobs.finished.connect(self._note_end)
        at_end(self._stop_listening)
        self.connector.load_optic_from_object(CookeTriplet())
        self.view.reset_view()
        self.drawn_up()
        self.panel = MultiConfigurationPanel(self.connector, view=self.view)
        self.sizes = EqualSizes(self.connector, self.view, self.panel, quiet_ms=HOUR)
        self.requests: list = []

    # -- the zoom ----------------------------------------------------------

    def gap(self, surface):
        """The thickness at ``surface`` on screen."""
        return float(self.connector.get_optic().surfaces[surface].thickness)

    def table(self, far=(15.3, 0.7), names=NAMES, surfaces=SURFACES):
        """Two configurations: the screen's gaps, and those with ``far`` added."""
        near = tuple(self.gap(k) for k in surfaces)
        other = tuple(g + d for g, d in zip(near, far, strict=True))
        return ConfigurationTable(names, surfaces, (near, other))

    def zoom(self):
        """Put the table in."""
        self.panel.set_table(self.table())

    def edit_radius(self, value="23.0"):
        """Edit the first radius, as a person does."""
        self.connector.set_surface_data(1, self.connector.COL_RADIUS, value)

    # -- drawings ----------------------------------------------------------

    def _note_state(self, request, state):
        if state == "running":
            self._ran.add(request.job_id)

    def _note_end(self, result):
        if result.request.target == self.job.target:  # the last ended counts
            self._never_started = (
                result.infrastructure_error and result.request.job_id not in self._ran
            )

    def _stop_listening(self):
        self.jobs.state_changed.disconnect(self._note_state)
        self.jobs.finished.disconnect(self._note_end)

    def drawn_up(self):
        """Wait until the view's drawing is up to date."""

        def up_to_date():
            if self.jobs.has_target(self.job.target):
                return False
            # from the waiting loop, never inside the signal of the ended job
            if self._never_started and not self._asked_again:
                self._asked_again = True
                self.job.request()
                return False
            return self.job.label.text() == UP_TO_DATE

        label = self.job.label
        assert self.until(up_to_date, TIMEOUT), f"{label.text()} {label.toolTip()}"

    def converge(self):
        """Settle until the drawing has the sizes it should have."""
        self.drawn_up()
        self.sizes.settle()
        assert self.until(lambda: self.sizes._round is None, TIMEOUT)
        self.drawn_up()

    def tops(self):
        """The highest point of every glass drawn."""
        return [float(p.get_xy()[:, 1].max()) for p in self.view.ax.patches]

    def rays(self):
        """How many points of rays the drawing has; a clipped ray loses some."""
        return sum(
            int(np.isfinite(item["xy"]).all(axis=1).sum())
            for item in self.job.data["primitives"]
            if item["role"] == "ray"
        )

    def wanted(self):
        """The sizes wanted for the lens on screen."""
        return self.sizes.wanted(self.connector.get_optic())

    def asks(self):
        """Count the drawings ``settle`` asks for, instead of drawing them."""
        asked: list = []
        plot = lambda preserve_zoom=False: asked.append(preserve_zoom)  # noqa: E731
        self.monkeypatch.setattr(self.view, "plot_optic", plot)
        self.monkeypatch.setattr(self.job, "invalidate", lambda token=None: None)
        return asked

    def foreign(self):
        """Bindings of artists to surfaces that are not the window's lens's."""
        real = {id(s) for s in self.connector.get_optic().surfaces}
        bindings = self.view.highlight_controller.bindings
        assert bindings
        return [b for b in bindings if any(id(s) not in real for s in b.surfaces)]

    def selects(self, k):
        """Selecting surface ``k`` thickens artists of ``k`` only."""
        state = self.view.interaction_state
        state.sync_document(self.connector.get_optic())
        state.set_selected_indices([k])
        surface = self.connector.get_optic().surfaces[k]
        thick = [
            b
            for b in self.view.highlight_controller.bindings
            if b.artist.get_linewidth() != b.normal["linewidth"]
        ]
        state.set_selected_indices([])
        return bool(thick) and all(any(s is surface for s in b.surfaces) for b in thick)

    # -- held rounds -------------------------------------------------------

    def hold(self):
        """Keep the rounds' jobs back; the drawings' go on."""
        from optiland_gui.services.job_records import JobRequest

        real = self.jobs.submit

        def submit(target, handler, snapshot, parameters, **options):
            if target != module._TARGET:
                return real(target, handler, snapshot, parameters, **options)
            request = JobRequest(
                -1 - len(self.requests),
                self.connector.document_state.token,
                target,
                0,
                handler,
                snapshot,
                parameters,
                priority=options.get("priority", "normal"),
            )
            self.requests.append(request)
            return request

        self.monkeypatch.setattr(self.jobs, "submit", submit)

    def end(
        self,
        status="succeeded",
        extent=None,
        *,
        request=None,
        current=True,
        infra=False,
    ):
        """End a held job, the last one if none is named."""
        from optiland_gui.services.job_records import JobResult

        data = None
        if status == "succeeded":
            data = {"extent": np.full(8, 9.0) if extent is None else extent}
        request = self.requests[-1] if request is None else request
        result = JobResult(request, status, data, "", current, infra)
        self.jobs.finished.emit(result)

    def round(self, extent=None):
        """Answer both jobs of the round under way."""
        self.end(extent=extent)
        self.end(extent=extent)


@pytest.fixture
def rig(shown, pump_until, monkeypatch, request):
    made = Rig(shown, pump_until, monkeypatch, request.addfinalizer)
    yield made
    monkeypatch.undo()
    made.sizes.detach()
    made.panel.detach()


@pytest.fixture
def zoomed(rig):
    """A zoom whose sizes are on screen."""
    rig.zoom()
    rig.converge()
    assert rig.wanted() and rig.sizes._drawn == rig.wanted()
    return rig


@pytest.fixture
def held(zoomed):
    """The same, with the rounds that follow held back."""
    zoomed.hold()
    zoomed.sizes.timer.stop()
    return zoomed


# -- what the person sees, and what nothing else does -------------------------


def test_the_glasses_keep_their_size_in_every_configuration(rig):
    rig.zoom()
    rig.drawn_up()
    first = rig.tops()
    assert rig.panel.activate(1)
    rig.drawn_up()
    assert not np.allclose(rig.tops(), first, rtol=1e-3)  # as Optiland draws
    rig.converge()
    second = rig.tops()
    assert rig.panel.activate(0)
    rig.drawn_up()
    np.testing.assert_allclose(rig.tops(), second, rtol=1e-6)
    assert all(a >= b - 1e-6 for a, b in zip(second, first, strict=True))


def test_the_lens_its_file_and_the_history_know_nothing_of_the_sizes(rig, tmp_path):
    rig.zoom()
    rig.drawn_up()
    connector = rig.connector

    def seen(name):
        path = tmp_path / name
        connector.save_optic_to_file(str(path))
        return (
            connector.get_optic().to_dict(),
            path.read_text(encoding="utf-8"),
            connector._undo_redo_manager.can_undo(),
            connector.gui_state.capture(),
        )

    before = seen("before.json")
    rig.converge()
    assert rig.wanted()
    assert seen("after.json") == before
    assert all(s.aperture is None for s in connector.get_optic().surfaces)


# -- the drawing still belongs to the lens in the window ----------------------


def test_every_drawn_artist_belongs_to_the_lens_in_the_window(zoomed):
    rig = zoomed

    def right():
        assert rig.foreign() == [] and rig.sizes._notes == []
        assert rig.selects(1) and rig.selects(5)

    right()
    rig.edit_radius()
    rig.converge()
    right()
    assert rig.panel.activate(1)
    rig.drawn_up()
    right()
    for again in (rig.job.redraw, rig.view.reset_view):
        again()
        right()
    rig.sizes.detach()
    rig.job.redraw()
    assert rig.foreign() == [] and rig.selects(5)


def test_a_detach_in_the_middle_of_a_drawing_leaves_no_foreign_surface(zoomed):
    rig = zoomed
    submitted: list = []
    submit = rig.jobs.submit

    def noting(target, *args, **options):
        request = submit(target, *args, **options)
        submitted.append(request)
        return request

    rig.monkeypatch.setattr(rig.jobs, "submit", noting)
    rig.edit_radius()
    rig.view.plot_optic()  # submitted now, sent to the worker at the next pass
    assert rig.sizes._notes  # a copy is on its way
    drawing = [r for r in submitted if r.target == rig.job.target][-1]
    rig.sizes.detach()
    assert not rig.jobs.is_current(drawing)  # it can no longer be presented
    rig.drawn_up()
    assert rig.foreign() == []
    assert rig.job.connector is rig.connector


@pytest.mark.parametrize("how", ["cancelled", "failed"])
def test_a_drawing_that_is_not_presented_leaves_no_note(zoomed, how):
    from optiland_gui.services.job_records import JobRequest, JobResult

    rig = zoomed
    rig.sizes._lens_to_draw()
    (copied,) = [note[0] for note in rig.sizes._notes]
    request = JobRequest(
        -1,
        rig.connector.document_state.token,
        rig.job.target,
        0,
        "stand-in",
        None,
        {},
        context={"surface_identities": copied},
    )
    rig.jobs.finished.emit(JobResult(request, how))
    assert rig.sizes._notes == []


def test_a_restyle_keeps_what_is_drawn_and_a_present_that_raises_too(zoomed):
    rig = zoomed
    drawn = dict(rig.sizes._drawn)
    rig.job.redraw()
    assert rig.sizes._drawn == drawn
    asked = rig.asks()
    rig.sizes.settle()
    assert asked == []

    def boom(*args):
        raise ValueError("no drawing")

    rig.monkeypatch.setattr(rig.sizes, "_real_present", boom)
    with pytest.raises(ValueError, match="no drawing"):
        rig.sizes._present(None, {"surface_identities": ()}, False)
    assert rig.sizes._drawn == drawn


def test_the_drawing_of_the_real_lens_ends_the_pairing(zoomed):
    rig = zoomed
    assert rig.sizes._paired is not None
    rig.panel.clear()
    rig.sizes.settle()
    rig.drawn_up()
    assert rig.sizes._paired is None and rig.sizes._drawn == {}


# -- what is sized, and that no ray is lost ------------------------------------


def test_object_image_stop_and_apertures_of_their_own_are_left(zoomed):
    rig = zoomed
    lens = rig.connector.get_optic()
    stop = next(i for i, s in enumerate(lens.surfaces) if s.is_stop)
    rest = {k for k in range(1, len(lens.surfaces) - 1) if k != stop}
    assert set(rig.wanted()) == rest
    own = RadialAperture(r_max=3.0)
    lens.surfaces[1].aperture = own
    assert set(rig.wanted()) == rest - {1}
    drawn = rig.sizes._lens_to_draw()
    assert drawn is not lens
    assert drawn.surfaces[1].aperture.to_dict() == own.to_dict()
    assert drawn.surfaces[stop].aperture is None
    assert lens.surfaces[1].aperture is own and lens.surfaces[2].aperture is None


def test_no_ray_is_lost_on_sizes_that_are_too_small(zoomed):
    rig = zoomed
    every = rig.rays()
    values = tuple(v * 0.6 for v in rig.sizes._sizes.values)
    rig.sizes._sizes = replace(rig.sizes._sizes, values=values)
    rig.converge()
    assert rig.sizes._drawn == rig.wanted()
    assert rig.rays() == every


# -- triggers and rounds -------------------------------------------------------


def _show_again(rig):
    rig.view.hide()
    rig.view.show()


def _run_over(rig):
    rig.sizes.set_agent_running(True)
    rig.sizes.set_agent_running(False)


TRIGGERS = {
    "edit": lambda rig: rig.edit_radius(),
    "table": lambda rig: rig.panel.set_table(rig.table((9.0, 0.5))),
    "shown": _show_again,
    "presented": lambda rig: rig.job.redraw(),
    "run over": _run_over,
    "own run": lambda rig: rig.connector.optimization_service.stateChanged.emit("x"),
    "own run failed": lambda rig: rig.connector.optimization_service.failed.emit("x"),
    "drawing queued": lambda rig: rig.jobs.state_changed.emit(
        type("R", (), {"target": rig.job.target, "job_id": 10**9})(), "queued"
    ),
}


@pytest.mark.parametrize("trigger", list(TRIGGERS))
def test_each_trigger_only_starts_the_timer(held, trigger):
    TRIGGERS[trigger](held)
    assert held.sizes.timer.isActive()
    assert held.requests == []


def test_ten_triggers_settle_once(zoomed, pump_until):
    rig = zoomed
    fired: list = []
    rig.sizes.timer.stop()
    rig.sizes.timer.setInterval(20)
    rig.sizes.timer.timeout.connect(lambda: fired.append(1))
    for _ in range(10):
        rig.sizes._trigger()
    assert pump_until(lambda: fired, TIMEOUT)
    assert fired == [1] and not rig.sizes.timer.isActive()


def test_a_table_that_is_there_already_is_sought_once(rig):
    rig.sizes.detach()
    rig.zoom()
    rig.sizes = EqualSizes(rig.connector, rig.view, rig.panel, quiet_ms=HOUR)
    assert rig.sizes.timer.isActive()
    rig.converge()
    assert rig.sizes._drawn == rig.wanted() != {}


def test_a_switch_a_redraw_and_the_table_put_back_start_no_round(held):
    rig = held
    assert rig.panel.activate(1) and rig.panel.activate(0)
    rig.drawn_up()
    rig.sizes.settle()
    table = rig.panel.table()
    rig.panel.clear()
    assert rig.sizes.timer.isActive()
    rig.sizes.settle()
    rig.drawn_up()
    assert rig.sizes._drawn == {}  # taken out of the drawing
    rig.panel.set_table(table)
    rig.sizes.settle()
    rig.drawn_up()
    assert rig.sizes._drawn == rig.wanted() != {}  # and put back, not sought
    rig.panel.clear()
    rig.sizes.settle()
    rig.drawn_up()
    assert rig.sizes._drawn == {}
    assert rig.requests == []


CHANGES = {
    "radius": lambda rig: rig.edit_radius(),
    "gap not shown": lambda rig: rig.panel.set_table(rig.table((14.0, 0.7))),
    "number of rays": lambda rig: rig.view.num_rays_spinbox.setValue(
        rig.view.num_rays_spinbox.value() + 2
    ),
}


@pytest.mark.parametrize("change", list(CHANGES))
def test_what_the_sizes_follow_from_starts_one_round(held, change):
    rig = held
    CHANGES[change](rig)
    rig.sizes.settle()
    rig.sizes.settle()  # the round under way goes on
    assert len(rig.requests) == 1
    assert rig.requests[0].priority == "low"
    rig.end()
    assert len(rig.requests) == 2  # one job at a time
    rig.end()
    assert rig.sizes._round is None
    assert max(rig.sizes._sizes.values) == 9.0


def test_a_round_for_another_lens_replaces_the_one_under_way(held):
    rig = held
    rig.edit_radius("23.0")
    rig.sizes.settle()
    old = rig.requests[-1]
    rig.edit_radius("24.0")
    rig.sizes.settle()
    assert len(rig.requests) == 2
    current = rig.sizes._round
    rig.end("cancelled", request=old)
    assert rig.sizes._round is current
    rig.round()
    assert rig.sizes._round is None and rig.sizes._sizes.fingerprint


def test_a_table_taken_away_cancels_the_round(held):
    rig = held
    rig.edit_radius()
    rig.sizes.settle()
    cancelled: list = []
    rig.monkeypatch.setattr(rig.jobs, "cancel_target", cancelled.append)
    rig.panel.clear()
    rig.sizes.settle()
    assert rig.sizes._round is None and module._TARGET in cancelled


def test_a_fingerprint_equals_itself(zoomed):
    one, two = zoomed.sizes._fingerprint(), zoomed.sizes._fingerprint()
    assert one is not None and module._same(one, two)
    assert module._same([float("nan"), float("inf")], [float("nan"), float("inf")])
    assert not module._same(1.0, 1.0001) and module._same(1.0, 1.0 + 1e-12)
    assert not module._same(1, True) and not module._same({"a": 1}, None)


def test_a_drawing_is_asked_for_once_and_not_while_one_is_queued(held):
    rig = held
    asked = rig.asks()
    rig.sizes._drawn = {}
    with rig.monkeypatch.context() as patch:
        patch.setattr(rig.jobs, "has_target", lambda target: True)
        rig.sizes.settle()
    assert asked == []
    rig.sizes.settle()
    rig.sizes.settle()
    assert len(asked) == 1
    rig.job.redraw()  # a restyle does not allow asking again
    rig.sizes._drawn = {}
    rig.sizes.settle()
    assert len(asked) == 1
    context = {"surface_identities": ()}
    rig.monkeypatch.setattr(rig.sizes, "_real_present", lambda *args: None)
    rig.sizes._present(None, context, False)
    rig.sizes.settle()
    assert len(asked) == 2


def test_sizes_that_differ_by_less_than_a_thousandth_are_left(held):
    rig = held
    asked = rig.asks()
    drawn = dict(rig.sizes._drawn)
    rig.sizes._drawn = {k: v * 1.0005 for k, v in drawn.items()}
    rig.sizes.settle()
    assert asked == []
    rig.sizes._drawn = {k: v * 1.002 for k, v in drawn.items()}
    rig.sizes.settle()
    assert len(asked) == 1


# -- hidden, and runs ----------------------------------------------------------


def test_a_hidden_view_seeks_nothing(held):
    rig = held
    rig.sizes._trigger()
    rig.view.hide()
    assert not rig.sizes.timer.isActive()
    rig.panel.set_table(rig.table((9.0, 0.5)))
    rig.sizes.settle()
    assert rig.requests == []
    rig.view.show()
    assert rig.sizes.timer.isActive()
    rig.sizes.settle()
    assert len(rig.requests) == 1
    rig.view.hide()
    assert rig.sizes._round is None
    rig.view.show()
    rig.sizes.settle()
    assert len(rig.requests) == 2


def test_the_agents_run_holds_the_search_and_keeps_the_drawing(held):
    rig = held
    rig.edit_radius()
    rig.sizes.settle()
    rig.sizes._trigger()
    rig.sizes.set_agent_running(True)
    assert rig.sizes._round is None and not rig.sizes.timer.isActive()
    table = rig.panel.table()
    rig.sizes.settle()
    for radius in ("24.0", "25.0"):  # a step loads the lens and puts the table back
        lens = CookeTriplet()
        lens.updater.set_radius(float(radius), 1)
        for surface, gap in zip(table.surfaces, table.gaps[0], strict=True):
            lens.updater.set_thickness(gap, surface)
        rig.connector.load_optic_from_object(lens)
        rig.panel.set_table(table)
        rig.drawn_up()
        rig.sizes.settle()
        assert rig.sizes._drawn == rig.wanted() != {}
    assert len(rig.requests) == 1
    rig.sizes.set_agent_running(False)
    assert rig.sizes.timer.isActive()
    rig.sizes.settle()
    assert len(rig.requests) == 2


def test_the_windows_own_run_holds_the_search(held):
    rig = held
    rig.edit_radius()
    rig.sizes.settle()
    service = rig.connector.optimization_service
    with rig.monkeypatch.context() as patch:
        patch.setattr(rig.connector, "is_optimization_running", lambda: True)
        rig.sizes._trigger()
        service.stateChanged.emit("running")
        assert rig.sizes._round is None and not rig.sizes.timer.isActive()
        rig.sizes.settle()
        assert len(rig.requests) == 1
    service.stateChanged.emit("cancelled")
    assert rig.sizes.timer.isActive()
    rig.sizes.settle()
    assert len(rig.requests) == 2


def test_the_viewer_says_when_the_agents_run_is_on(
    tmp_path, make_viewer, make_agent, pump_until, shown
):
    viewer = make_viewer(tmp_path)
    sizes = viewer._equal_sizes
    assert sizes is not None and not sizes._detached
    agent = make_agent(viewer)
    agent.hello()
    start = {"event": "run", "state": "start", "tool": "optimize", "stop_reason": None}
    for way_out in ("end", "stop_ack", "lost"):
        agent.send(start)
        assert pump_until(lambda: sizes._agent_running, TIMEOUT), way_out
        if way_out == "end":
            agent.send({**start, "state": "check"})
            assert pump_until(lambda: viewer.run_state == "checking", TIMEOUT)
            assert sizes._agent_running
            agent.send({**start, "state": "end", "merit": 1.0, "kept": True})
        elif way_out == "stop_ack":
            agent.send({"event": "stop_ack", "seq": 1, "active": False})
        else:
            agent.close()
        assert pump_until(lambda: not sizes._agent_running, TIMEOUT), way_out
    job = shown.panel_manager.viewer_panel.viewer2D.layout_job
    viewer.shutdown()
    assert sizes._detached and job.connector is shown.connector


# -- the jobs ------------------------------------------------------------------


def _start_round(rig, radius="23.0"):
    rig.edit_radius(radius)
    rig.sizes.settle()


def test_a_job_that_fails_takes_the_sizes_out_and_is_not_asked_again(held):
    rig = held
    _start_round(rig)
    rig.end()
    rig.end("failed")
    assert rig.sizes._sizes is None and rig.sizes._round is None
    rig.drawn_up()
    assert rig.sizes._drawn == {}
    rig.sizes.settle()
    assert len(rig.requests) == 2


@pytest.mark.parametrize("how", ["cancelled", "not current", "failed, not current"])
def test_a_cancelled_job_is_asked_again(held, how):
    rig = held
    _start_round(rig)
    before = rig.sizes._sizes
    rig.sizes.timer.stop()
    if how == "cancelled":
        rig.end("cancelled")
    elif how == "not current":
        rig.end(current=False)
    else:
        rig.end("failed", current=False)
    assert rig.sizes._sizes is before and rig.sizes.timer.isActive()
    rig.sizes.settle()
    assert len(rig.requests) == 2


def test_a_process_that_fails_is_tried_three_times(held):
    rig = held
    _start_round(rig)
    before = rig.sizes._sizes
    for tries in (1, 2):
        rig.end("failed", infra=True)
        assert rig.sizes._sizes is before
        rig.sizes.settle()
        assert len(rig.requests) == tries + 1
    rig.end("failed", infra=True)
    assert rig.sizes._sizes is None
    rig.sizes.settle()
    assert len(rig.requests) == 3


def test_a_round_that_succeeds_ends_the_count_of_broken_ones(held):
    rig = held
    _start_round(rig)
    for _ in range(2):
        rig.end("failed", infra=True)
        rig.sizes.settle()
    rig.round()
    assert max(rig.sizes._sizes.values) == 9.0 and rig.sizes._broken == (None, 0)


@pytest.mark.parametrize("length", [7, 9])
def test_a_radius_missing_is_a_failure(held, length):
    rig = held
    _start_round(rig)
    rig.end(extent=np.ones(length))
    assert rig.sizes._sizes is None and len(rig.requests) == 1


def test_a_lens_changed_after_the_last_job_is_not_sized_with_it(held):
    rig = held
    _start_round(rig)
    before = rig.sizes._sizes
    rig.end()
    rig.edit_radius("26.0")
    rig.sizes.timer.stop()
    rig.end()
    assert rig.sizes._sizes is before and rig.sizes.timer.isActive()


def test_the_largest_finite_radius_of_each_surface_counts(held):
    rig = held
    _start_round(rig)
    first = np.array([1.0, np.nan, 5.0, np.inf, 2.0, -3.0, 7.0, 0.0])
    second = np.array([2.0, 4.0, 3.0, 6.0, np.nan, -1.0, np.nan, np.nan])
    rig.end(extent=first)
    rig.end(extent=second)
    assert rig.sizes._sizes.values == (2.0, 4.0, 5.0, 6.0, 2.0, 0.0, 7.0, 0.0)


def test_a_round_keeps_the_lens_table_and_parameters_it_began_with(held):
    rig = held
    made: list = []
    real = module._at_configuration

    def noting(lens, table, index):
        if index:
            made.append((float(lens.surfaces[1].geometry.radius), table))
        return real(lens, table, index)

    rig.monkeypatch.setattr(module, "_at_configuration", noting)
    _start_round(rig)
    table = rig.panel.table()
    rays = rig.view.num_rays_spinbox
    rig.panel.set_table(rig.table((9.0, 0.5)))
    rig.edit_radius("26.0")
    rays.setValue(rays.value() + 2)
    rig.end()
    assert made == [(23.0, table)]
    first, second = rig.requests
    assert second.parameters == first.parameters != rig.job.parameters()
    rays.setValue(rays.value() - 2)


def test_two_copies_waiting_are_told_apart(zoomed):
    rig = zoomed
    rig.monkeypatch.setattr(rig.sizes, "_real_present", lambda *args: None)
    real = tuple(rig.connector.get_optic().surfaces)
    first = tuple(rig.sizes._lens_to_draw().surfaces)
    second = tuple(rig.sizes._lens_to_draw().surfaces)
    rig.sizes._present(None, {"surface_identities": real}, False)
    assert len(rig.sizes._notes) == 2  # the real lens takes no note
    context = {"surface_identities": second}
    rig.sizes._present(None, context, False)
    assert context["surface_identities"] == real
    assert [note[0] for note in rig.sizes._notes] == [first]
    rig.sizes._notes.clear()


def test_a_lens_with_no_surface_to_size_is_not_copied(zoomed):
    rig = zoomed
    lens = rig.connector.get_optic()
    for k in rig.wanted():
        lens.surfaces[k].aperture = RadialAperture(r_max=3.0)
    assert rig.sizes._lens_to_draw() is lens
    assert rig.sizes._notes == []


def test_a_drawing_that_really_fails_is_asked_for_once(held):
    rig = held
    submitted: list = []
    ended: list = []
    submit = rig.jobs.submit

    def failing(target, handler, *args, **options):
        if target == rig.job.target:  # the worker finds no such function
            handler = "optiland_gui.services.layout_tasks:no_such_function"
        request = submit(target, handler, *args, **options)
        if target == rig.job.target:
            submitted.append(request)
        return request

    rig.monkeypatch.setattr(rig.jobs, "submit", failing)

    def noting(result):  # a drawing from before the stand-in may end here too
        if result.request.job_id in [r.job_id for r in submitted]:
            ended.append(result)

    rig.jobs.finished.connect(noting)
    rig.sizes._drawn = {}  # what is on screen has not the sizes
    rig.sizes.settle()
    assert rig.until(lambda: ended, TIMEOUT)
    rig.jobs.finished.disconnect(noting)
    assert [(r.status, r.infrastructure_error) for r in ended] == [("failed", False)]
    for _ in range(2):
        rig.sizes.settle()
    assert len(submitted) == 1 and not rig.jobs.has_target(rig.job.target)
    assert rig.sizes._notes == []


@pytest.mark.parametrize("first", ["nothing", "the view"])
def test_a_detach_hears_nothing_of_the_job_it_cancels(make_window, pump_until, first):
    window = make_window()
    view = window.panel_manager.viewer_panel.viewer2D
    panel = MultiConfigurationPanel(window.connector, view=view)
    sizes = EqualSizes(window.connector, view, panel, quiet_ms=HOUR)
    window.connector.load_optic_from_object(CookeTriplet())
    lens = window.connector.get_optic()
    near = tuple(float(lens.surfaces[k].thickness) for k in SURFACES)
    far = (near[0] + 3.0, near[1] + 1.0)
    panel.set_table(ConfigurationTable(NAMES, SURFACES, (near, far)))
    ended: list = []
    window.connector.calculation_jobs.finished.connect(ended.append)
    sizes._start(sizes._fingerprint())  # queued until the event loop runs
    reached: list = []
    sizes._start_again = lambda: reached.append(1)
    if first == "the view":
        view.deleteLater()
        QCoreApplication.sendPostedEvents(view, QEvent.Type.DeferredDelete)
    sizes.detach()
    assert [r.status for r in ended if r.request.target == module._TARGET] == [
        "cancelled"
    ]
    assert reached == []
    assert (sizes._round, sizes._sizes, sizes._paired, sizes._notes) == (
        None,
        None,
        None,
        [],
    )
    if first == "nothing":
        assert not sizes.timer.isActive()


@pytest.mark.parametrize(
    "missing",
    ["connector", "present", "parameters", "target", "invalidate", "cancel"]
    + ["preserve_zoom", "fit_view_pill", "plot_optic"],
)
def test_a_view_that_lacks_a_part_is_left_alone(missing):
    parts = ["connector", "present", "parameters", "target", "invalidate", "cancel"]
    job = SimpleNamespace(**{name: None for name in parts if name != missing})
    names = ["preserve_zoom", "fit_view_pill", "plot_optic"]
    view = SimpleNamespace(**{name: None for name in names if name != missing})
    view.layout_job = job
    sizes = EqualSizes(None, view, None)
    sizes.settle()
    sizes.detach()


def _raise(*args, **kwargs):
    raise ValueError("cannot be made")


@pytest.mark.parametrize("what", ["copy", "snapshot", "fingerprint", "configuration"])
def test_what_cannot_be_made_takes_the_sizes_out_without_a_word(zoomed, what):
    rig = zoomed
    status = rig.window.statusBar().currentMessage()
    real = module._at_configuration
    # the module's own names: the view goes on copying and drawing
    if what == "copy":
        stand_in = SimpleNamespace(deepcopy=_raise)
        rig.monkeypatch.setattr(module, "copy", stand_in)
    elif what == "snapshot":
        stand_in = SimpleNamespace(capture=_raise)
        rig.monkeypatch.setattr(module, "OpticSnapshot", stand_in)
    elif what == "fingerprint":
        rig.monkeypatch.setattr(module, "json_safe", _raise)
    else:  # the second configuration does not hold its thickness
        rig.monkeypatch.setattr(
            module,
            "_at_configuration",
            lambda lens, table, i: _raise() if i else real(lens, table, i),
        )
    rig.edit_radius()
    rig.sizes.settle()
    assert rig.until(lambda: rig.sizes._sizes is None, TIMEOUT)
    assert rig.sizes._round is None
    rig.drawn_up()
    rig.sizes.settle()
    rig.drawn_up()
    assert rig.sizes._drawn == {}
    assert rig.window.statusBar().currentMessage() == status


def test_a_pickup_that_drives_a_gap_is_no_configuration(zoomed):
    rig = zoomed
    lens = rig.connector.get_optic()
    table = rig.panel.table()
    lens.pickups.add(4, "thickness", 2)
    with pytest.raises(ValueError, match="does not hold"):
        module._at_configuration(lens, table, 1)


# -- another table, and a copy that cannot be made -----------------------------


def _as_optiland_draws(rig):
    rig.sizes.settle()
    rig.drawn_up()
    return rig.sizes._drawn == {}


def test_an_inserted_surface_has_the_drawing_as_optiland_makes_it(held):
    rig = held
    rig.connector.add_surface(3)
    assert not rig.panel.state.fits and rig.wanted() == {}
    assert _as_optiland_draws(rig) and rig.requests == []
    rig.connector.remove_surface(3)  # as many surfaces again, still no fit
    assert not rig.panel.state.fits and rig.wanted() == {}
    assert _as_optiland_draws(rig) and rig.requests == []


@pytest.mark.parametrize(
    "other",
    [{"names": ("short", "long")}, {"surfaces": (2, 5)}],
    ids=["names", "surfaces"],
)
def test_the_sizes_of_another_table_are_not_used(held, other):
    rig = held
    rig.panel.set_table(rig.table(**other))
    assert rig.wanted() == {}
    assert _as_optiland_draws(rig)


def test_the_old_sizes_go_when_the_round_of_the_same_names_fails(held):
    rig = held
    rig.panel.set_table(rig.table((9.0, 0.5)))
    assert rig.wanted() != {}  # the same names: used until the round is over
    rig.sizes.settle()
    rig.end("failed")
    assert rig.wanted() == {}


def test_a_copy_that_cannot_be_sized_gives_the_lens_itself(zoomed):
    rig = zoomed
    rig.monkeypatch.setattr(module, "UnclippedAperture", _raise)
    rig.hold()
    lens = rig.connector.get_optic()
    assert rig.sizes._lens_to_draw() is lens
    assert rig.sizes._sizes is None and rig.sizes._notes == []
    rig.sizes.settle()
    assert rig.requests == []


# -- detaching -----------------------------------------------------------------


def test_detach_gives_the_view_back_and_may_be_called_twice(zoomed):
    rig = zoomed
    rig.sizes.detach()
    rig.sizes.detach()
    assert rig.job.connector is rig.connector
    assert rig.job.present.__self__ is rig.view
    rig.sizes.set_agent_running(True)
    rig.sizes.settle()
    rig.edit_radius()
    assert not rig.sizes.timer.isActive()
    rig.drawn_up()
    assert rig.foreign() == []


def test_detach_after_the_window_has_gone(make_window, pump_until, watch_window):
    window = make_window()
    view = window.panel_manager.viewer_panel.viewer2D
    panel = MultiConfigurationPanel(window.connector, view=view)
    sizes = EqualSizes(window.connector, view, panel, quiet_ms=HOUR)
    # This test deletes a window, which the program never does: take its log handler
    # and the slot that fills its recent-files menu out of use first, so that
    # nothing speaks to it later. Plain assignments: monkeypatch would take them
    # back at the end of this test.
    window.toast_manager.notify = lambda *args, **kwargs: None
    window.home_controller.recent_menu = None
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    sizes.detach()
    sizes.detach()
    # Nothing of the deleted window raises at a later warning or recorded file.
    message = "a warning logged after a window was deleted"
    heard, raised = [], []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "excepthook", lambda *args: raised.append(args[1]))
        patch.setattr(
            watch_window.toast_manager,
            "notify",
            lambda message, *args, **kwargs: heard.append(message),
        )
        logging.getLogger(__name__).warning(message)
        window.home_controller.recents.changed.emit()
    assert message in heard
    assert raised == []


def test_a_view_without_a_layout_job_is_left_alone(zoomed):
    rig = zoomed
    sizes = EqualSizes(rig.connector, object(), rig.panel)
    sizes.set_agent_running(True)
    sizes.settle()
    sizes.detach()


# -- the axes when the sizes arrive --------------------------------------------


def _grow(rig, factor=3.0):
    """Much larger sizes, as a round would bring them."""
    values = tuple(v * factor for v in rig.sizes._sizes.values)
    rig.sizes._sizes = replace(rig.sizes._sizes, values=values)


@pytest.mark.parametrize("kept_by", ["the person's zoom", "the view's setting"])
def test_the_axes_stay_when_the_person_holds_them(zoomed, kept_by):
    rig = zoomed
    if kept_by == "the person's zoom":
        rig.view.ax.set_xlim(-5.0, 40.0)
        rig.view.ax.set_ylim(-12.0, 12.0)
        assert not rig.view.fit_view_pill.isHidden()
    else:
        rig.view.preserve_zoom = True
    limits = rig.view.ax.get_xlim(), rig.view.ax.get_ylim()
    _grow(rig)
    rig.converge()
    assert rig.sizes._drawn == rig.wanted()
    assert (rig.view.ax.get_xlim(), rig.view.ax.get_ylim()) == limits
    rig.view.preserve_zoom = False


def test_else_the_drawing_is_fitted_around_the_grown_glass(zoomed):
    rig = zoomed
    before = rig.view.ax.get_ylim()
    _grow(rig)
    rig.converge()
    assert rig.view.ax.get_ylim()[1] >= max(rig.tops()) > before[1]
