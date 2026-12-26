"""The watch window's side of the zoom link.

A ``lens`` event's table of positions appears in the Multi-Configuration panel,
and the person's whole zoom goes back with the lens. A fake agent stands for
the session; ``test_viewer_live.py`` has the real one.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from optiland.optic import Optic  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QDockWidget, QMenuBar  # noqa: E402

from optivibe_optiland import viewer as viewer_module  # noqa: E402
from optivibe_optiland import viewer_dock  # noqa: E402
from optivibe_optiland._compat import json_safe  # noqa: E402
from optivibe_optiland.multiconfig import (  # noqa: E402
    ConfigurationState,
    ConfigurationTable,
    configuration_state,
)
from test_viewer_mcp import (  # noqa: E402
    _front,
    _go,
    _save_layouts,
    shown_window,  # noqa: F401
)

pytestmark = pytest.mark.usefixtures("numpy_entry")

TIMEOUT = 20.0
NAMES = ["wide", "mid", "tele"]
SURFACES = [2, 4]  # the two air gaps of the Cooke triplet between its groups
ROWS = [[6.0, 4.75], [7.0, 5.5], [8.0, 6.25]]
AGENT = "lens from the agent: zoom position "


def _lens(surfaces=SURFACES, row=ROWS[0], *, radius=None, change=None) -> dict:
    """A Cooke triplet with ``row`` at ``surfaces``, as it goes over the wire."""
    optic = CookeTriplet()
    for surface, gap in zip(surfaces, row, strict=True):
        optic.updater.set_thickness(float(gap), surface)
    if radius is not None:
        optic.updater.set_radius(radius, 1)
    if change is not None:
        change(optic)
    optic.updater.update()
    return json.loads(json.dumps(json_safe(optic.to_dict())))


def _zoom(names=NAMES, surfaces=SURFACES, gaps=ROWS, **wrong) -> dict:
    """The ``zoom`` of a ``lens`` event; ``wrong`` replaces single fields."""
    zoom = {
        "index": 0,
        "name": names[0],
        "positions": len(names),
        "names": list(names),
        "surfaces": list(surfaces),
        "gaps": [list(row) for row in gaps],
    }
    zoom.update(wrong)
    return zoom


def _event(names=NAMES, surfaces=SURFACES, gaps=ROWS, **kwargs) -> dict:
    """A ``lens`` event of a zoom; the lens is at the first position."""
    lens = kwargs.pop("optic", None) or _lens(surfaces, gaps[0], **kwargs)
    return {"event": "lens", "optic": lens, "zoom": _zoom(names, surfaces, gaps)}


def _folded() -> dict:
    """Two mirrors, one tilted: a lens whose gaps Optiland will not set."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=float("inf"))
    optic.surfaces.add(
        index=1, radius=-200.0, thickness=-50.0, material="mirror", is_stop=True, rx=0.3
    )
    optic.surfaces.add(index=2, thickness=30.0, material="mirror")
    optic.surfaces.add(index=3, thickness=10.0)
    optic.surfaces.add(index=4)
    optic.set_aperture("EPD", 10.0)
    optic.set_field_type("angle")
    optic.add_field(y=0)
    optic.add_wavelength(0.55, is_primary=True)
    return json.loads(json.dumps(json_safe(optic.to_dict())))


def _thickness(lens: dict, surface: int) -> float:
    return lens["surface_group"]["surfaces"][surface]["thickness"]


def _radius(lens: dict) -> float:
    return lens["surface_group"]["surfaces"][1]["geometry"]["radius"]


@pytest.fixture
def rig(tmp_path, make_viewer, make_agent, pump_until, watch_window, monkeypatch):
    """A viewer, its fake agent and the moves of the person at the window."""
    connector = watch_window.connector
    loads: list = []
    real_load = connector.load_optic_from_object

    def counted(optic):
        loads.append(optic)
        real_load(optic)

    class Rig:
        def __init__(self) -> None:
            self.viewer = None
            self.agent = None
            self.number = 0
            self.connector = connector
            self.window = watch_window
            self.loads = loads

        def start(self, *, fresh: bool = True) -> None:
            if fresh:
                connector.new_system()
            self.viewer = make_viewer(tmp_path)
            self.agent = make_agent(self.viewer)
            self.agent.hello()
            assert pump_until(lambda: self.viewer.connected, TIMEOUT)
            monkeypatch.setattr(connector, "load_optic_from_object", counted)

        def send(self, event: dict) -> None:
            """Send a ``lens`` event and wait until it has been dealt with."""
            before = self.viewer._applies
            self.agent.send(event)
            assert pump_until(lambda: self.viewer._applies > before, TIMEOUT)

        def ask(self) -> int:
            self.number += 1
            self.agent.send({"event": "request", "id": self.number, "what": "lens"})
            return self.number

        def pull(self, *, take: bool = False) -> dict:
            number = self.ask()

            def replies():
                lines = map(json.loads, self.agent.received_lines())
                return [r for r in lines if r.get("id") == number]

            assert pump_until(lambda: bool(replies()), TIMEOUT)
            (reply,) = replies()
            assert reply["ok"] is True, reply
            if take:
                self.agent.send({"event": "taken", "id": number})
            return reply

        def state(self) -> ConfigurationState:
            return configuration_state(connector)

        def rows(self) -> list:
            return [list(row) for row in self.state().table.gaps]

        def column(self, index: int) -> None:
            assert self.viewer._panel.activate(index), self.state().reason

        def screen(self, surfaces=SURFACES) -> list:
            optic = connector.get_optic()
            return viewer_module._gaps_of(optic, surfaces)

        def type_gap(self, surface: int, value: float) -> None:
            """A gap typed into the Lens Data Editor."""
            connector.set_surface_data(surface, connector.COL_THICKNESS, repr(value))
            assert self.screen([surface]) == [value]

        def silent_gap(self, surface: int, value: float) -> None:
            """A gap changed without any signal."""
            connector.get_optic().updater.set_thickness(value, surface)

        def line(self) -> str | None:
            label = self.viewer.zoom_label
            assert label.isHidden() == (label.text() == "")
            return label.text() or None

        def status(self) -> str:
            return self.viewer.status_label.text()

    return Rig()


# -- the table appears --------------------------------------------------------


def test_the_agents_zoom_appears_in_the_panel(rig):
    rig.start()
    rig.send(_event())
    table = rig.state().table
    assert table == ConfigurationTable(NAMES, SURFACES, ROWS)
    assert rig.state().active == 0 and rig.screen() == ROWS[0]
    assert rig.viewer._panel._grid.columnCount() == 3
    assert rig.line() == "zoom position wide (1 of 3)"
    assert not rig.connector.is_modified()


# -- one notion of state -------------------------------------------------------


def test_a_switch_is_no_edit_and_a_gap_in_any_column_is_one(rig):
    rig.start()
    rig.send(_event())
    rig.column(2)
    reply = rig.pull()
    assert reply["source"] == "unchanged"
    assert reply["zoom"] == {"names": NAMES, "surfaces": SURFACES, "gaps": ROWS}
    assert [_thickness(reply["optic"], k) for k in SURFACES] == ROWS[0]
    assert rig.screen() == ROWS[2]  # the pull left the screen alone
    rig.column(1)
    rig.type_gap(2, 9.0)
    rig.column(2)
    reply = rig.pull()
    assert reply["source"] == "edited"
    assert reply["zoom"]["gaps"] == [ROWS[0], [9.0, ROWS[1][1]], ROWS[2]]
    rig.column(1)
    rig.type_gap(2, ROWS[1][0])
    assert rig.pull()["source"] == "unchanged"


@pytest.mark.parametrize("column", [0, 2])
def test_a_gap_changed_without_a_signal_is_still_an_edit(rig, column):
    rig.start()
    rig.send(_event())
    rig.column(column)
    rig.silent_gap(4, 9.5)
    reply = rig.pull()
    rows = [list(row) for row in ROWS]
    rows[column][1] = 9.5
    assert reply["source"] == "edited"
    assert reply["zoom"]["gaps"] == rows
    assert [_thickness(reply["optic"], k) for k in SURFACES] == rows[0]


def test_whole_numbers_and_a_minus_zero_are_no_edit(rig):
    rig.start()
    gaps = [[6, 5], [0, -0.0], [8, 6]]
    rig.send(_event(gaps=gaps, optic=_lens(row=gaps[0])))
    for column in (1, 2, 0, 1):
        rig.column(column)
        assert rig.pull()["source"] == "unchanged", column
    rig.type_gap(4, 0.0)  # typed over the -0.0 of the middle position
    assert rig.pull()["source"] == "unchanged"


def test_a_radius_edited_on_another_column_goes_with_the_first_columns_gaps(rig):
    rig.start()
    rig.send(_event())
    rig.column(2)
    rig.connector.get_optic().updater.set_radius(25.0, 1)
    rig.connector.notify_change()
    reply = rig.pull()
    assert reply["source"] == "edited" and _radius(reply["optic"]) == 25.0
    assert [_thickness(reply["optic"], k) for k in SURFACES] == ROWS[0]
    assert rig.screen() == ROWS[2] and rig.state().active == 2


@pytest.mark.parametrize("by", ["plain lens", "another zoom"])
def test_a_kept_edit_comes_back_with_all_its_columns(rig, by):
    rig.start()
    rig.send(_event())
    rig.column(2)
    rig.type_gap(2, 9.0)
    if by == "plain lens":
        rig.send({"event": "lens", "optic": _lens(radius=30.0)})
    else:
        other = [[1.0, 2.0], [2.0, 3.0]]
        rig.send(_event(["near", "far"], gaps=other))
    reply = rig.pull(take=True)
    assert reply["source"] == "edited"
    assert reply["zoom"]["names"] == NAMES
    assert reply["zoom"]["gaps"] == [ROWS[0], ROWS[1], [9.0, ROWS[2][1]]]


# -- a new version of the lens ---------------------------------------------------


def test_a_new_version_keeps_the_column_with_its_new_gaps(rig):
    rig.start()
    rig.send(_event())
    rig.column(2)
    rig.loads.clear()
    newer = [[6.5, 4.0], [7.5, 5.0], [8.5, 6.0]]
    rig.send(_event(gaps=newer))
    assert len(rig.loads) == 1
    assert rig.state().active == 2 and rig.screen() == newer[2]
    assert rig.rows() == newer
    assert rig.line() == "zoom position tele (3 of 3)"
    reply = rig.pull()
    assert (reply["source"], reply["kept_left"]) == ("unchanged", 0)
    assert reply["zoom"]["gaps"] == newer
    assert not rig.connector.is_modified()


def test_the_axes_follow_a_new_version_on_another_column(rig, shown_window, pump_until):
    view = shown_window.panel_manager.viewer_panel.viewer2D
    connector = shown_window.connector
    drawn: list = []

    def done(result) -> None:
        ours = result.request.target == view.layout_job.target
        if ours and result.status == "succeeded":
            drawn.append(result.request.context["key"][0])

    def wait_drawing() -> None:  # of the lens as it is now
        token = connector.document_state.token
        assert pump_until(lambda: token in drawn, 90.0)

    connector.calculation_jobs.finished.connect(done)
    try:
        rig.start()
        rig.send(_event())
        rig.column(2)
        wait_drawing()
        assert view.isVisible() and not view.preserve_zoom
        before = view.ax.get_xlim()[1]
        longer = [ROWS[0], ROWS[1], [ROWS[2][0], ROWS[2][1] + 40.0]]
        rig.send(_event(gaps=longer))
        wait_drawing()
        assert view.ax.get_xlim()[1] > before + 30.0
    finally:
        connector.calculation_jobs.finished.disconnect(done)


def test_a_new_version_that_does_not_take_the_column_shows_the_first(rig):
    rig.start()
    rig.send(_event())
    rig.column(2)

    def pickup(optic):  # surface 4 follows surface 2
        optic.pickups.add(2, "thickness", 4, 1.0, 0.0)

    gaps = [[6.0, 6.0], [7.0, 5.5], [8.0, 6.25]]
    rig.loads.clear()
    rig.send(_event(gaps=gaps, change=pickup))
    assert len(rig.loads) == 1
    assert rig.state().active == 0 and rig.screen() == gaps[0]
    assert rig.rows() == gaps


@pytest.mark.parametrize("before", ["names", "surfaces", "no fit"])
def test_another_table_starts_at_its_first_column(rig, before):
    rig.start()
    rig.send(_event())
    rig.column(2)
    event = _event()
    if before == "names":
        event = _event(["wide", "mid", "long"])
    elif before == "surfaces":
        event = _event(surfaces=[2, 6], gaps=[[6.0, 42.0], [7.0, 43.0], [8.0, 44.0]])
    else:
        rig.connector.add_surface(3)
        assert not rig.state().fits
    rig.send(event)
    assert rig.state().active == 0 and rig.state().fits
    assert rig.screen(event["zoom"]["surfaces"]) == event["zoom"]["gaps"][0]


# -- tables that are none ------------------------------------------------------

_BAD = {
    "not a dict": [1, 2],
    "names no list": _zoom(names=NAMES) | {"names": "abc"},
    "surfaces no list": _zoom(surfaces={2: 0, 4: 0}) | {"surfaces": None},
    "gaps no list": _zoom() | {"gaps": None},
    "index 1": _zoom(index=1),
    "index False": _zoom(index=False),
    "index 0.0": _zoom(index=0.0),
    "positions": _zoom(positions=2),
    "positions float": _zoom(positions=3.0),
    "name no text": _zoom(names=["wide", 2, "tele"]),
    "name unprintable": _zoom(names=["wide", "m\nid", "tele"]),
    "name long": _zoom(names=["wide", "m" * 33, "tele"]),
    "name blank": _zoom(names=["wide", " ", "tele"]),
    "names equal": _zoom(names=["wide", "wide", "tele"]),
    "row no list": _zoom() | {"gaps": [ROWS[0], "ab", ROWS[2]]},
    "gap text": _zoom(gaps=[ROWS[0], ["7", 5.5], ROWS[2]]),
    "gap bool": _zoom(gaps=[ROWS[0], [True, 5.5], ROWS[2]]),
    "gap huge": _zoom(gaps=[ROWS[0], [10**400, 5.5], ROWS[2]]),
    "gap nan": _zoom(gaps=[ROWS[0], [math.nan, 5.5], ROWS[2]]),
    "row short": _zoom(gaps=[ROWS[0], [7.0], ROWS[2]]),
    "surfaces descending": _zoom(surfaces=[4, 2]),
}


@pytest.mark.parametrize("what", _BAD)
def test_a_table_of_the_wrong_shape_is_none(what):
    assert viewer_module._event_table(_BAD[what]) is None


def test_the_longest_name_is_still_a_name():
    table = viewer_module._event_table(_zoom(names=["w" * 32, "mid", "tele"]))
    assert table.names[0] == "w" * 32


@pytest.mark.parametrize(
    ("surfaces", "gaps"),
    [
        (SURFACES, [[6.0, 4.5], ROWS[1], ROWS[2]]),  # not the lens's gaps
        ([2, 7], [[6.0, 1.0], [7.0, 2.0], [8.0, 3.0]]),  # the image surface
        ([2, 30], [[6.0, 1.0], [7.0, 2.0], [8.0, 3.0]]),  # beyond the lens
    ],
)
def test_a_table_that_is_not_of_the_lens_is_left_out(rig, surfaces, gaps):
    rig.start()
    rig.send(_event())
    rig.column(2)
    lens = _lens(radius=30.0)
    rig.send({"event": "lens", "optic": lens, "zoom": _zoom(NAMES, surfaces, gaps)})
    assert rig.state().table is None
    assert rig.connector.get_optic().surfaces.radii[1] == 30.0
    assert _thickness(rig.connector.get_optic().to_dict(), 6) == _thickness(lens, 6)
    assert rig.line() == AGENT + "wide (1 of 3)"
    assert rig.status() == ""


def test_a_table_of_a_larger_lens_does_not_give_the_image_a_gap(rig):
    def longer(optic):  # one more surface before the image
        optic.surfaces.add(index=7, thickness=1.0)
        optic.updater.set_thickness(1.0, 7)

    rig.start()
    gaps = [[6.0, 1.0], [7.0, 2.0], [8.0, 3.0]]
    rig.send(_event(surfaces=[2, 7], gaps=gaps, optic=_lens([2], [6.0], change=longer)))
    rig.column(2)
    plain = _lens()
    held = _thickness(plain, 7)
    own = [[_thickness(plain, 2), held], [7.0, 2.0], [8.0, 3.0]]
    rig.send({"event": "lens", "optic": plain, "zoom": _zoom(NAMES, [2, 7], own)})
    assert rig.state().table is None
    assert rig.screen([7]) == [float(held)]


@pytest.mark.parametrize(("column", "said"), [(0, "wide (1"), (2, "tele (3")])
def test_a_table_the_panel_refuses_leaves_the_lens_and_names_its_column(
    rig, monkeypatch, column, said
):
    rig.start()
    rig.send(_event())
    rig.column(column)

    def refuse(self, table, active=0):
        raise ValueError("refused")

    monkeypatch.setattr(ConfigurationState, "set_table", refuse)
    newer = [[6.5, 4.0], [7.5, 5.0], [8.5, 6.0]]
    rig.send(_event(gaps=newer))
    assert rig.state().table is None
    assert rig.screen() == newer[column]
    assert rig.line() == AGENT + said + " of 3)"
    assert rig.status() == ""


# -- the line ------------------------------------------------------------------


def test_the_line_follows_the_column_and_is_hidden_without_a_fit(rig):
    rig.start()
    rig.send(_event())
    for column, name in ((1, "mid"), (2, "tele"), (0, "wide")):
        rig.column(column)
        assert rig.line() == f"zoom position {name} ({column + 1} of 3)"
    rig.connector.add_surface(3)
    assert rig.line() is None
    rig.connector.undo()
    assert rig.line() == "zoom position wide (1 of 3)"


@pytest.mark.parametrize("after", ["a table", "the agent's words"])
def test_a_lens_of_the_persons_own_has_no_line(rig, after):
    rig.start()
    if after == "a table":
        rig.send(_event())
    else:
        event = _event()
        del event["zoom"]["gaps"]  # an older session
        rig.send(event)
        assert rig.line() == AGENT + "wide (1 of 3)"
        assert rig.state().table is None
    rig.connector.new_system()
    assert rig.line() is None


def test_a_table_ends_the_agents_words_for_good(rig):
    rig.start()
    event = _event()
    del event["zoom"]["names"]
    rig.send(event)
    assert rig.line() == AGENT + "wide (1 of 3)"
    rig.viewer._panel.set_table(ConfigurationTable(NAMES, SURFACES, ROWS))
    assert rig.line() == "zoom position wide (1 of 3)"
    rig.viewer._panel.clear()
    assert rig.line() is None


def test_a_table_the_window_holds_already_is_named_at_the_start(rig):
    rig.connector.load_optic_from_object(Optic.from_dict(_lens()))
    rig.state().set_table(ConfigurationTable(NAMES, SURFACES, ROWS))
    rig.start(fresh=False)
    assert rig.line() == "zoom position wide (1 of 3)"
    reply = rig.pull()
    assert reply["source"] == "unchanged" and reply["zoom"]["names"] == NAMES


def test_a_saved_file_with_a_table_names_its_position(rig, tmp_path):
    rig.start()
    rig.send(_event())
    rig.column(1)
    path = str(tmp_path / "saved.json")
    rig.connector.save_optic_to_file(path)
    rig.connector.new_system()
    assert rig.line() is None
    rig.connector.load_optic_from_file(path)
    assert rig.line() == "zoom position mid (2 of 3)"


# -- the hand-over ---------------------------------------------------------------


def test_a_taken_zoom_is_the_agreed_one_and_stays(rig):
    rig.start()
    rig.send(_event())
    rig.column(2)
    rig.type_gap(4, 9.0)
    assert rig.pull(take=True)["source"] == "edited"
    reply = rig.pull()
    assert reply["source"] == "unchanged"
    assert reply["zoom"]["gaps"][2] == [ROWS[2][0], 9.0]
    assert rig.rows()[2] == [ROWS[2][0], 9.0] and rig.state().active == 2
    assert rig.line() == "zoom position tele (3 of 3)"


@pytest.mark.parametrize("why", ["pickup", "infinite", "surfaces"])
def test_a_lens_that_cannot_hold_the_table_goes_without_it(rig, why):
    rig.start()
    rig.send(_event())
    rig.column(2)
    optic = rig.connector.get_optic()
    if why == "pickup":  # surface 4 follows surface 2 from now on
        optic.pickups.add(2, "thickness", 4, 1.0, 0.0)
        optic.updater.update()
    elif why == "infinite":
        rig.silent_gap(4, math.inf)
    else:  # one surface out and another in
        rig.connector.remove_surface(5)
        rig.connector.add_surface(5)
    reply = rig.pull()
    assert reply["zoom"] is None
    assert reply["source"] == "edited"


def test_an_arriving_lens_that_is_folded_is_shown_and_goes_without_a_table(rig):
    rig.start()
    gaps = [[-50.0, 30.0], [-55.0, 35.0]]
    rig.send(_event(["near", "far"], [1, 2], gaps, optic=_folded()))
    assert rig.status() == ""
    assert rig.screen([1, 2]) == gaps[0]
    reply = rig.pull()
    assert reply["zoom"] is None and reply["source"] == "unchanged"


def test_an_event_without_a_table_is_todays(rig):
    rig.start()
    rig.send({"event": "lens", "optic": _lens()})
    reply = rig.pull()
    assert rig.state().table is None and rig.line() is None
    assert reply["zoom"] is None and reply["source"] == "unchanged"


# -- why an empty panel is empty ------------------------------------------------

ONE = "One configuration."
PLAIN = viewer_module.PLAIN_NOTE


def _empty(rig, pump_until) -> str:
    """What the panel without a table says; the switch must say the same."""
    panel, switch = rig.viewer._panel, rig.viewer._switch
    assert panel.table() is None
    text = panel._line.text()
    # the switch looks a turn later
    assert pump_until(lambda: not switch._timer.isActive(), TIMEOUT)
    for button in (switch._previous, switch._next, switch._name):
        assert button.toolTip() == text
    return text


def _plain(rig, pump_until, by: str, *, radius=None) -> None:
    """A plain lens of the agent, as a lens or along with a setup."""
    lens = _lens(radius=radius)
    if by == "lens":
        rig.send({"event": "lens", "optic": lens})
        return
    setup = {
        "variables": [{"type": "radius", "surface_number": 1}],
        "operands": [{"type": "f2", "target": 50.0, "weight": 1.0, "input_data": {}}],
        "surfaces": 8,
    }
    before = rig.viewer._applies
    rig.agent.send(
        {
            "event": "request",
            "id": 901,
            "what": "setup",
            "optic": lens,
            "setup": setup,
        }
    )
    assert pump_until(lambda: rig.viewer._applies > before, TIMEOUT)


@pytest.mark.parametrize("by", ["lens", "setup"])
def test_a_plain_lens_in_place_of_a_zoom_is_told(rig, pump_until, by):
    rig.start()
    rig.send(_event())
    _plain(rig, pump_until, by)
    assert _empty(rig, pump_until) == PLAIN
    _plain(rig, pump_until, "lens", radius=30.0)  # a second one: still why it is empty
    assert _empty(rig, pump_until) == PLAIN
    rig.send(_event())  # the zoom again
    assert rig.viewer._panel.table() is not None
    assert rig.viewer._panel.empty_text == ONE
    rig.viewer._panel.clear()
    assert _empty(rig, pump_until) == ONE


def test_a_zoom_without_a_table_keeps_its_own_line(rig, pump_until):
    rig.start()
    rig.send(_event())
    event = _event()
    del event["zoom"]["gaps"]  # an older session
    rig.send(event)
    assert rig.line() == AGENT + "wide (1 of 3)"
    assert _empty(rig, pump_until) == ONE


def _persons(rig, tmp_path, by: str) -> None:
    """Another lens by the person's own hand."""
    connector = rig.connector
    if by == "new":
        connector.new_system()
    elif by == "open":
        path = str(tmp_path / "other.json")
        connector.save_optic_to_file(path)
        connector.load_optic_from_file(path)
    else:
        rig.type_gap(2, 9.0)
        assert rig.viewer._panel.empty_text == PLAIN  # an edit is no other lens
        connector.undo()


@pytest.mark.parametrize("by", ["open", "new", "undo"])
def test_another_lens_of_the_persons_ends_the_note(rig, pump_until, tmp_path, by):
    rig.start()
    rig.send(_event())
    _plain(rig, pump_until, "lens")
    assert _empty(rig, pump_until) == PLAIN
    _persons(rig, tmp_path, by)
    assert _empty(rig, pump_until) == ONE


def test_a_plain_lens_first_of_all_has_nothing_to_tell(rig, pump_until):
    rig.start()
    rig.send({"event": "lens", "optic": _lens()})
    assert _empty(rig, pump_until) == ONE


def test_a_lens_that_fails_leaves_the_note(rig, pump_until):
    rig.start()
    rig.send(_event())
    _plain(rig, pump_until, "lens")
    rig.send({"event": "lens", "optic": {"not": "a lens"}})
    assert rig.status() == viewer_module.BAD_LENS_NOTE
    assert _empty(rig, pump_until) == PLAIN


def test_a_kept_zoom_sent_back_ends_the_note(rig, pump_until):
    rig.start()
    rig.send(_event())
    rig.column(2)
    rig.type_gap(2, 9.0)
    _plain(rig, pump_until, "lens", radius=30.0)
    assert _empty(rig, pump_until) == PLAIN
    reply = rig.pull(take=True)
    assert reply["zoom"]["names"] == NAMES
    rig.send(_event(gaps=reply["zoom"]["gaps"], optic=reply["optic"]))
    assert rig.state().table is not None
    assert rig.viewer._panel.empty_text == ONE


def test_a_window_without_the_panel_tells_nothing(rig, monkeypatch):
    monkeypatch.setattr(rig.window.panel_manager, "lens_editor_dock", None)
    rig.start()
    rig.send(_event())
    rig.send({"event": "lens", "optic": _lens()})
    assert rig.viewer._panel is None and rig.status() == ""
    assert rig.line() is None


def test_without_the_panel_the_line_and_the_reply_are_todays(rig, monkeypatch):
    monkeypatch.setattr(rig.window.panel_manager, "lens_editor_dock", None)
    rig.start()
    rig.send(_event())
    assert rig.line() == AGENT + "wide (1 of 3)"
    assert rig.pull()["zoom"] is None
    rig.connector.new_system()
    assert rig.line() == AGENT + "wide (1 of 3)"


# -- nothing is left behind ------------------------------------------------------


@pytest.mark.parametrize("end", ["shutdown", "aborted start"])
def test_no_link_is_left(tmp_path, make_viewer, watch_window, monkeypatch, end):
    calls: list = []
    for name in ("_refresh_zoom_line", "_on_optic_loaded"):

        def spy(self, _name=name):
            calls.append(_name)

        monkeypatch.setattr(viewer_module.WatchViewer, name, spy)
    connector = watch_window.connector
    connector.load_optic_from_object(CookeTriplet())
    if end == "shutdown":
        make_viewer(tmp_path).shutdown()
    else:

        def fail(self):
            raise RuntimeError("no port file")

        monkeypatch.setattr(viewer_module.WatchViewer, "_write_port_file", fail)
        with pytest.raises(RuntimeError):
            viewer_module.WatchViewer(tmp_path, connector, watch_window)
    calls.clear()
    connector.load_optic_from_object(CookeTriplet())
    state = configuration_state(connector)
    gaps = [viewer_module._gaps_of(connector.get_optic(), SURFACES)] * 3
    panel = viewer_module._load_gui().MultiConfigurationPanel(connector)
    panel.set_table(ConfigurationTable(NAMES, SURFACES, gaps))
    assert calls == []
    state.clear()
    panel.detach()


# -- the two docks of the window ---------------------------------------------

_AGENT = "optivibeAgentDock"
_CONFIGURATIONS = "optivibe_multiconfig"
_TOGGLES = {_AGENT: "Toggle MCP", _CONFIGURATIONS: "Toggle Multi-Configuration"}


def _docks_in_place(window, viewer, pump_until) -> tuple[dict, dict]:
    """The two docks and their hosts, once both are tabs behind them."""
    panels = window.panel_manager
    docks = {name: window.findChild(QDockWidget, name) for name in _TOGGLES}
    hosts = {
        _AGENT: panels.surface_inspector_dock,
        _CONFIGURATIONS: panels.lens_editor_dock,
    }
    for name, dock in docks.items():
        assert pump_until(
            lambda d=dock, h=hosts[name]: h in window.tabifiedDockWidgets(d), TIMEOUT
        ), name
    _settled(viewer, pump_until)
    return docks, hosts


def _settled(viewer, pump_until) -> None:
    """Wait out a zero timer started now, and every queued look at a dock."""
    fired: list = []
    QTimer.singleShot(0, lambda: fired.append(1))
    assert pump_until(
        lambda: (
            fired
            and not viewer._tabbed.settle_queued
            and not viewer._panel_tab.settle_queued
        ),
        TIMEOUT,
    )


def test_each_view_menu_entry_hides_and_shows_its_own_dock(
    tmp_path, make_viewer, shown_window, pump_until
):
    viewer = make_viewer(tmp_path)
    docks, _ = _docks_in_place(shown_window, viewer, pump_until)
    menu = viewer_dock.find_view_menu(SimpleNamespace(QMenuBar=QMenuBar), shown_window)
    for name, text in _TOGGLES.items():
        (entry,) = [a for a in menu.actions() if a.text() == text]
        (other,) = [d for key, d in docks.items() if key != name]
        entry.trigger()
        assert docks[name].isHidden() and not other.isHidden(), text
        entry.trigger()
        assert pump_until(lambda d=docks[name]: _front(d), TIMEOUT), text
        assert not other.isHidden(), text


@pytest.mark.parametrize("how", ["the saved layout gone", "another window size"])
@pytest.mark.parametrize("closed", [_AGENT, _CONFIGURATIONS])
def test_the_way_back_to_design_restores_what_the_person_had(
    tmp_path, make_viewer, shown_window, pump, pump_until, closed, how
):
    # Design comes back with a layout that has the closed dock open
    panels = shown_window.panel_manager
    viewer = make_viewer(tmp_path)
    docks, hosts = _docks_in_place(shown_window, viewer, pump_until)
    (other,) = set(docks) - {closed}
    _save_layouts(shown_window, pump, pump_until)  # both open, in every size
    _settled(viewer, pump_until)
    docks[closed].toggleViewAction().trigger()
    _settled(viewer, pump_until)
    panels.activate_workspace("analysis")
    _settled(viewer, pump_until)
    if how == "another window size":
        _go(shown_window, pump, pump_until, "compact")
    else:
        panels.clear_saved_auto_layouts()
    panels.activate_workspace("design")
    _settled(viewer, pump_until)
    pump(0.2)
    assert docks[closed].isHidden()
    assert not docks[other].isHidden()
    assert hosts[other] in shown_window.tabifiedDockWidgets(docks[other])
    assert _front(hosts[other]) and not _front(docks[other])


# -- a run on a zoom ---------------------------------------------------------

_START = {"event": "run", "state": "start", "tool": "optimize", "stop_reason": None}
_CHECK = {"event": "run", "state": "check", "tool": "optimize", "stop_reason": None}


def _end(reason="converged", merit=0.25) -> dict:
    return {
        "event": "run",
        "state": "end",
        "tool": "optimize",
        "stop_reason": reason,
        "merit": merit,
        "kept": True,
    }


def _zoom_setup() -> dict:
    """A ``setup`` of a zoom run: a shared radius and the gap after 2."""
    variables = [{"type": "radius", "surface_number": 1, "position": None}]
    for name in NAMES:
        variables.append({"type": "thickness", "surface_number": 2, "position": name})
    return {
        "event": "setup",
        "variables": variables,
        "operands": [],
        "start": [22.0, 6.0, 7.0, 8.0],
        "merit": 4.0,
        "surfaces": 8,
        "default_merit": {"kind": "spot"},
        "zoom": True,
    }


def _step(gaps, *, merit=2.0, values=(23.0, 6.5, 7.5, 8.5), iteration=1) -> dict:
    """A ``step`` of a zoom run whose lens is at the first position."""
    return {
        "event": "step",
        "iter": iteration,
        "merit": merit,
        "values": list(values),
        "evals": 5 * iteration,
        "optic": _lens(row=gaps[0]),
        "zoom": _zoom(gaps=gaps),
    }


def _post(rig, pump_until, *events) -> None:
    """Send events in one packet and wait until the viewer has read them."""
    rig.number += 1
    tool = f"sync-{rig.number}"
    done = {"event": "call", "tool": tool, "ok": True, "code": None}
    lines = "".join(json.dumps(event) + "\n" for event in (*events, done))
    rig.agent.send_raw(lines.encode())
    assert pump_until(
        lambda: rig.viewer.call_label.text() == f"tool: {tool} (ok)", TIMEOUT
    )


def _monitor(rig):
    return rig.window.panel_manager.optimization_panel.monitor


@pytest.mark.parametrize(
    ("reason", "said"), [("converged", "Finished"), ("cancelled", "Stopped")]
)
def test_the_monitor_follows_a_run_on_a_zoom(rig, pump_until, reason, said):
    rig.start()
    rig.send(_event())
    monitor = _monitor(rig)
    _post(rig, pump_until, _START, _zoom_setup())
    assert monitor.lblStatus.text() == "Running"
    labels = [monitor.tblVars.item(row, 0).text() for row in range(4)]
    assert labels == [
        "S1 radius",
        "S2 thickness (wide)",
        "S2 thickness (mid)",
        "S2 thickness (tele)",
    ]
    assert [monitor.tblVars.item(row, 1).text() for row in range(4)] == [
        "22",
        "6",
        "7",
        "8",
    ]
    rig.send(_step([[6.5, 4.75], [7.5, 5.5], [8.5, 6.25]]))
    assert monitor.lblMerit.text() == "2"
    assert monitor.tblVars.item(3, 2).text() == "8.5"
    _post(rig, pump_until, _end(reason))
    assert monitor.lblStatus.text() == said
    assert monitor.lblMerit.text() == "0.25"


def test_the_steps_of_a_run_move_the_table_and_leave_the_column(rig, pump_until):
    rig.start()
    rig.send(_event())
    rig.column(2)
    _post(rig, pump_until, _START, _zoom_setup())
    for number, shift in ((1, 0.5), (2, 1.0)):
        gaps = [[row[0] + shift, row[1]] for row in ROWS]
        rig.send(_step(gaps, iteration=number))
        assert rig.state().active == 2 and rig.rows() == gaps
        assert rig.screen() == gaps[2]
        assert rig.line() == "zoom position tele (3 of 3)"
    _post(rig, pump_until, _end())
    reply = rig.pull()
    assert reply["source"] == "unchanged" and reply["zoom"]["gaps"] == gaps


@pytest.mark.parametrize("stopped", [False, True])
def test_the_check_of_the_result_is_shown_and_cannot_be_stopped(
    rig, pump_until, stopped
):
    rig.start()
    rig.send(_event())
    viewer, monitor = rig.viewer, _monitor(rig)
    _post(rig, pump_until, _CHECK)  # no run: nothing to check
    assert viewer.run_state == "idle" and viewer.run_label.text() == "run: idle"
    _post(rig, pump_until, _START, _zoom_setup())
    if stopped:
        viewer.stop_button.click()
        assert viewer.run_state == "stopping"
    said = "run: stopped, checking the lens" if stopped else "run: checking the lens"
    for _ in range(2):
        _post(rig, pump_until, _CHECK)
        assert viewer.run_state == "checking"
        assert viewer.run_label.text() == said
        assert not viewer.stop_button.isEnabled()
        assert viewer.stop_hint_label.text() == ""
        assert monitor.lblStatus.text() == "Running"
    _post(rig, pump_until, {"event": "stop_ack", "active": False})
    assert viewer.run_state == "checking" and monitor.lblStatus.text() == "Running"
    reason = "cancelled" if stopped else "converged"
    _post(rig, pump_until, _end(reason, merit=0.125))
    assert viewer.run_state == "idle" and viewer.run_label.text() == "run: idle"
    assert monitor.lblStatus.text() == ("Stopped" if stopped else "Finished")
    assert monitor.lblMerit.text() == "0.125"


def test_a_link_lost_during_the_check_leads_to_idle(rig, pump_until):
    rig.start()
    _post(rig, pump_until, _START, _zoom_setup(), _CHECK)
    assert rig.viewer.run_state == "checking"
    rig.agent.close()
    assert pump_until(lambda: rig.viewer.run_state == "idle", TIMEOUT)


@pytest.mark.parametrize("stopped", [False, True])
def test_an_answer_that_nothing_runs_ends_a_running_state(rig, pump_until, stopped):
    rig.start()
    _post(rig, pump_until, _START)
    if stopped:
        rig.viewer.stop_button.click()
    assert rig.viewer.run_state == ("stopping" if stopped else "running")
    _post(rig, pump_until, {"event": "stop_ack", "active": False})
    assert rig.viewer.run_state == "idle"


# -- a gap typed in the panel --------------------------------------------------


def _gap_dialog(rig, column, row=0):
    """Open the panel's dialog for a cell and return it."""
    panel = rig.viewer._panel
    panel._grid.cellDoubleClicked.emit(row, column)
    assert panel._dialog is not None
    return panel._dialog


def _typed(dialog, text):
    dialog.line.setText(text)
    dialog.buttons.accepted.emit()


def test_a_typed_gap_goes_to_the_agent(rig):
    rig.start()
    rig.send(_event())
    _typed(_gap_dialog(rig, 2), "9")
    assert rig.state().active == 0 and rig.screen() == ROWS[0]
    reply = rig.pull()
    assert reply["source"] == "edited"
    assert reply["zoom"] == {
        "names": NAMES,
        "surfaces": SURFACES,
        "gaps": [ROWS[0], ROWS[1], [9.0, ROWS[2][1]]],
    }


def test_the_agents_steps_wait_for_the_open_dialog(rig, pump_until):
    rig.start()
    rig.send(_event())
    _post(rig, pump_until, _START, _zoom_setup())
    dialog = _gap_dialog(rig, 2)
    for number, shift in ((1, 0.5), (2, 1.0), (3, 1.5)):
        gaps = [[row[0] + shift, row[1]] for row in ROWS]
        rig.agent.send(_step(gaps, iteration=number))
    number = rig.ask()

    def replies():
        lines = map(json.loads, rig.agent.received_lines())
        return [r for r in lines if r.get("id") == number]

    assert pump_until(lambda: bool(replies()), TIMEOUT)
    assert replies()[0]["ok"] is False and "busy" in json.dumps(replies()[0])
    assert rig.rows() == ROWS and rig.screen() == ROWS[0]
    dialog.reject()
    assert pump_until(lambda: rig.rows() == gaps, TIMEOUT)
    assert rig.screen() == gaps[0]


def test_a_gap_typed_during_a_run_is_kept(rig, pump_until):
    rig.start()
    rig.send(_event())
    _post(rig, pump_until, _START, _zoom_setup())
    rig.send(_step([[row[0] + 0.5, row[1]] for row in ROWS]))
    _typed(_gap_dialog(rig, 2), "9")
    typed = rig.rows()
    assert typed[2][0] == 9.0
    rig.send(_step([[row[0] + 1.0, row[1]] for row in ROWS], iteration=2))
    _post(rig, pump_until, _end())
    reply = rig.pull(take=True)
    assert reply["source"] == "edited" and reply["zoom"]["gaps"] == typed


def test_a_typed_gap_is_a_new_zoom_for_the_equal_sizes(rig, shown_window, pump_until):
    rig.start()
    rig.send(_event())
    sizes = rig.viewer._equal_sizes
    view = shown_window.panel_manager.viewer_panel.viewer2D
    assert pump_until(view.isVisible, TIMEOUT)
    sizes.settle()
    assert pump_until(lambda: sizes._sizes is not None, 90.0)
    known = sizes._sizes.fingerprint
    _typed(_gap_dialog(rig, 2), "9")
    assert sizes.timer.isActive()
    assert pump_until(lambda: sizes._sizes.fingerprint != known, 90.0)
