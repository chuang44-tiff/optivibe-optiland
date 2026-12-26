"""The configuration table and its state, on a real connector, without a widget.

A fresh ``OptilandConnector`` per test holds a Cooke triplet with three
configurations of two moving gaps (the air gaps after surfaces 2 and 4).
Nothing here draws: no window is made.
"""

from __future__ import annotations

import gc
import json
import math
import subprocess
import sys
import weakref

import pytest

pytest.importorskip("PySide6")

import numpy as np  # noqa: E402
from optiland.optic import Optic  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402

from optivibe_optiland import multiconfig as module  # noqa: E402
from optivibe_optiland.multiconfig import (  # noqa: E402
    ConfigurationState,
    ConfigurationTable,
    configuration_state,
)

SURFACES = (2, 4)
NAMES = ("wide", "middle", "tele")


def _gap(connector, surface):
    return float(connector.get_optic().surfaces[surface].thickness)


def _screen(connector):
    return tuple(_gap(connector, k) for k in SURFACES)


def _z(optic):
    return [float(surface.geometry.cs.z) for surface in optic.surfaces]


def _type_gap(connector, surface, value):
    """Type a thickness as the Lens Data Editor does."""
    connector.set_surface_data(surface, connector.COL_THICKNESS, str(value))


def _type_radius(connector, surface, value):
    connector.set_surface_data(surface, connector.COL_RADIUS, str(value))


def _undo_depth(connector):
    return len(connector._undo_redo_manager._undo_stack)


def _rows(g0):
    """Three rows of gaps, the first the lens's own ``g0``."""
    return ((g0[0], g0[1]), (g0[0] + 2, g0[1]), (g0[0] + 4, g0[1] + 1))


def _table(connector):
    return ConfigurationTable(NAMES, SURFACES, _rows(_screen(connector)))


@pytest.fixture
def connector(make_connector):
    """A connector of its own with the triplet loaded."""
    made = make_connector()
    made.load_optic_from_object(CookeTriplet())
    return made


@pytest.fixture
def state(connector):
    made = ConfigurationState(connector)
    made.set_table(_table(connector))
    return made


def _count(signal):
    seen = []
    signal.connect(lambda *args: seen.append(args))
    return seen


def test_importing_the_module_needs_no_qt():
    # catches: PySide6 or optiland_gui imported by the module of the table
    code = (
        "import sys, optivibe_optiland.multiconfig as m; "
        "bad = [n for n in sys.modules if n.split('.')[0] in "
        "('PySide6', 'shiboken6', 'optiland_gui')]; "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


# -- the table and set_table -------------------------------------------------

_GOOD = {"names": ["a", "b"], "surfaces": [2, 4], "gaps": [[1.0, 2.0], [3.0, 4.0]]}


@pytest.mark.parametrize(
    "change",
    [
        {"names": "ab"},
        {"names": ["a"], "gaps": [[1, 2]]},
        {"names": list("abcdefghi"), "gaps": [[1, 2]] * 9},
        {"names": ["a", " "]},
        {"names": ["a", 2]},
        {"names": ["a", "a"]},
        {"surfaces": [], "gaps": [[], []]},
        {"surfaces": list(range(1, 10)), "gaps": [[0] * 9] * 2},
        {"surfaces": [0, 4]},
        {"surfaces": [4, 2]},
        {"surfaces": [2, 2]},
        {"surfaces": [True, 4]},
        {"surfaces": [2.0, 4]},
        {"gaps": [[1, 2]]},
        {"gaps": [[1, 2], [3]]},
        {"gaps": [[1, 2], 3]},
        {"gaps": [[1, 2], [3, math.inf]]},
        {"gaps": [[1, 2], [3, math.nan]]},
        {"gaps": [[1, 2], [3, True]]},
        {"gaps": [[1, 2], [3, "4"]]},
        {"gaps": [[1, 2], [3, 10**400]]},
    ],
)
def test_the_table_refuses_what_breaks_a_rule(change):
    with pytest.raises(ValueError):
        ConfigurationTable(**{**_GOOD, **change})


def test_equal_and_negative_gaps_are_a_table_and_with_gap_copies():
    table = ConfigurationTable(["a", "b"], [1, 2], [[-5, 2], [-5, 2]])
    assert table.gaps == ((-5.0, 2.0), (-5.0, 2.0))
    changed = table.with_gap(1, 2, 7)
    assert changed.gaps == ((-5.0, 2.0), (-5.0, 7.0))
    assert table.gaps[1] == (-5.0, 2.0)
    for config, surface, value in (
        (2, 1, 1.0),
        (-1, 1, 1.0),
        (True, 1, 1.0),
        (0, 3, 1.0),
        (0, True, 1.0),
        (0, 1, math.inf),
    ):
        with pytest.raises(ValueError):
            table.with_gap(config, surface, value)


def test_set_table_refuses_what_is_not_on_screen(connector):
    state = ConfigurationState(connector)
    table = _table(connector)
    last = connector.get_surface_count() - 1
    # the gaps of the image surface are those on screen: only its place is wrong
    there = (_gap(connector, 2), _gap(connector, last))
    beyond = ConfigurationTable(NAMES, (2, last), [there] * 3)
    off = table.with_gap(0, 4, table.gaps[0][1] + 1e-6)
    for bad, active in ((table, 3), (table, -1), (table, False), (table, 1)):
        with pytest.raises(ValueError):
            state.set_table(bad, active)
    for bad in (beyond, off):
        with pytest.raises(ValueError):
            state.set_table(bad)
    assert state.table is None
    depth = _undo_depth(connector)
    state.set_table(table.with_gap(0, 4, table.gaps[0][1] + 1e-10))
    assert state.active == 0 and _undo_depth(connector) == depth


def test_a_second_state_on_a_connector_is_refused(connector, state):
    with pytest.raises(ValueError):
        ConfigurationState(connector)


# -- switching ----------------------------------------------------------------


def test_each_configuration_stands_as_a_lens_built_with_its_gaps(connector):
    # surface 5 follows gap 4, so a switch without update() stands wrong
    connector.get_optic().pickups.add(4, "thickness", 5)
    connector.get_optic().updater.update()
    base = connector.get_optic().to_dict()
    state = ConfigurationState(connector)
    state.set_table(_table(connector))
    rows = state.table.gaps
    for index in (1, 2, 0):
        assert state.activate(index) is True and state.reason == ""
        wanted = Optic.from_dict(base)
        for surface, gap in zip(SURFACES, rows[index], strict=True):
            wanted.updater.set_thickness(gap, surface)
        wanted.updater.update()
        assert _z(connector.get_optic()) == pytest.approx(_z(wanted), abs=1e-9)
        assert state.active == index


def test_an_edit_of_the_lens_holds_in_all_and_a_gap_stays_in_its_column(
    connector, state
):
    g0 = _screen(connector)
    assert state.activate(1)
    _type_radius(connector, 1, 30.0)
    # changed without any signal: only the switch can read it
    connector.get_optic().updater.set_thickness(g0[0] + 2.5, 2)
    for index in (0, 2, 1):
        assert state.activate(index)
        assert float(connector.get_optic().surfaces[1].geometry.radius) == 30.0
    assert _screen(connector) == (g0[0] + 2.5, g0[1])
    assert state.table.gaps == ((g0[0], g0[1]), (g0[0] + 2.5, g0[1]), _rows(g0)[2])


@pytest.mark.parametrize("modified", [False, True])
def test_a_switch_tells_the_window_once_and_is_no_edit(connector, state, modified):
    connector.set_modified(modified)
    changed, loaded = _count(connector.opticChanged), _count(connector.opticLoaded)
    depth = _undo_depth(connector)
    assert state.activate(1)
    assert (len(changed), len(loaded)) == (1, 0)
    assert state.activate(1)
    assert len(changed) == 1
    assert connector.is_modified() is modified
    assert _undo_depth(connector) == depth


def test_a_slot_of_the_switch_cannot_switch(connector, state):
    answers = []
    connector.opticChanged.connect(
        lambda: answers.append((state.activate(2), state.reason))
    )
    assert state.activate(1)
    assert answers == [(False, "A switch is under way.")]
    assert state.active == 1 and state.reason == ""


def test_the_hooks_of_a_widget(connector, state):
    g0 = _screen(connector)
    calls = []
    state.on_change = lambda: calls.append(("change", state.active))
    state.before_notify = lambda: calls.append(("before", _screen(connector)))
    state.on_foreign_change = lambda: calls.append(("foreign", state.table))
    connector.opticChanged.connect(lambda: calls.append(("signal",)))
    assert state.activate(1)
    rows = _rows(g0)
    assert calls == [("change", 1), ("before", rows[1]), ("signal",)]
    calls.clear()
    before = state.table
    _type_gap(connector, 2, 9.0)
    # the hook comes first: the table is still the old one there
    assert calls[0] == ("foreign", before)
    assert ("change", 1) in calls
    calls.clear()
    connector.load_optic_from_object(CookeTriplet())
    assert calls[0][0] == "foreign" and calls[0][1] is not None
    state.set_table(_table(connector))
    calls.clear()
    state.clear()
    assert [c[0] for c in calls] == ["foreign", "change"]
    assert state.table is None and state.active == 0


def test_one_state_per_connector(connector):
    first = configuration_state(connector)
    first.set_table(_table(connector))
    table = first.table
    second = configuration_state(connector)
    assert second is first and second.table == table


def test_the_state_keeps_no_connector_alive(qapp):
    from optiland_gui.optiland_connector import OptilandConnector

    made = OptilandConnector()
    made.load_optic_from_object(CookeTriplet())
    configuration_state(made).set_table(_table(made))
    made.calculation_jobs.shutdown()
    held = weakref.ref(made)
    del made
    gc.collect()
    assert held() is None


def test_undo_works_after_a_widget_has_left(connector, state):
    calls = []
    state.on_change = state.on_foreign_change = lambda: calls.append(1)
    state.before_notify = lambda: calls.append(1)
    state.detach()
    before = _now(state, connector)
    _type_gap(connector, 2, 7.5)
    assert state.activate(1)
    connector.undo()
    assert _now(state, connector) == before
    connector.redo()
    assert _agrees(state, connector)
    state.clear()
    assert calls == []


def test_a_change_of_fit_is_told_both_ways(connector, state):
    told = []
    state.on_change = lambda: told.append(state.fits)
    connector.add_surface(3)
    assert told[-1] is False
    told.clear()
    connector.undo()
    assert told[-1] is True


# -- undo and redo ------------------------------------------------------------


def _now(state, connector):
    """Table, column and screen, as one comparable value."""
    gaps = None if state.table is None else state.table.gaps
    return gaps, state.active, _screen(connector)


def _agrees(state, connector):
    return state.table.gaps[state.active] == pytest.approx(_screen(connector))


def test_undo_and_redo_over_edits_on_two_columns(connector, state):
    g0 = _screen(connector)
    before = []

    def edit(value):
        before.append(_now(state, connector))
        _type_gap(connector, 2, value)

    edit(7.5)
    assert state.activate(1)
    edit(8.5)
    assert state.activate(0)
    edit(g0[0])  # equal to the first value of the column, another's too
    for index in (2, 0, 1, 0):
        assert state.activate(index)
    last = _now(state, connector)
    # an undo step holds the lens before its edit, with the column of then; a
    # redo step holds the lens as it was when its undo was asked for
    for wanted in reversed(before):
        connector.undo()
        assert _now(state, connector) == wanted
        assert _agrees(state, connector)
    for wanted in (before[1], before[2], last):
        connector.redo()
        assert _now(state, connector) == wanted
        assert _agrees(state, connector)


def test_undo_of_a_value_of_another_column_after_a_switch(connector, state):
    g0 = _screen(connector)
    _type_gap(connector, 2, g0[0] + 2)
    before = _now(state, connector)
    _type_gap(connector, 2, 9.0)
    assert state.activate(1)
    connector.undo()
    assert _now(state, connector) == before
    assert state.active == 0 and _agrees(state, connector)


def test_undo_after_many_switches(connector, state):
    before = _now(state, connector)
    _type_gap(connector, 2, 7.5)
    for _ in range(70):
        assert state.activate((state.active + 1) % 3)
    connector.undo()
    assert _now(state, connector) == before
    connector.redo()
    assert state.active == 1 and _agrees(state, connector)


@pytest.mark.parametrize("asked", ["undo", "request_undo"])
def test_a_removed_surface_undone_and_redone(connector, state, pump_until, asked):
    assert state.activate(1)
    kept = state.table
    screen = _screen(connector)
    connector.remove_surface(3)
    assert state.fits is False and state.table == kept
    connector.undo()
    assert state.fits is True and state.table == kept and state.active == 1
    assert _screen(connector) == screen
    connector.redo()
    # the lens has a surface less: table readable, old values, no fit
    assert state.fits is False and state.table == kept and state.active == 1
    for _ in range(3):
        # request_undo needs Optiland's calculation process, which has 30 s to
        # start; on a busy machine that can fail, and then it is asked again
        if asked == "undo":
            connector.undo()
        else:
            connector.request_undo()
        if pump_until(lambda: state.fits is True, timeout=40.0):
            break
    assert state.fits is True
    assert state.table == kept and _screen(connector) == screen
    assert state.activate(2)


def test_undo_of_an_added_variable_after_a_switch(connector, state):
    before = _now(state, connector)
    connector.add_optimization_variable({"surface_number": 1, "type": "radius"})
    assert state.activate(2)
    connector.undo()
    assert connector.get_optimization_variables() == []
    assert _now(state, connector) == before


def test_capture_does_not_read_the_screen(connector, state):
    rows = [list(row) for row in state.table.gaps]
    connector.get_optic().updater.set_thickness(9.0, 2)
    held = connector.gui_state.capture()["multi_configuration"]
    assert held["gaps"] == rows and held["active"] == 0 and held["fits"] is True


# -- refusals of the switch ---------------------------------------------------


def _unchanged_by(state, connector, index, reason):
    gaps, z = state.table.gaps, _z(connector.get_optic())
    active, changed = state.active, _count(connector.opticChanged)
    assert state.activate(index) is False
    assert state.reason == reason
    assert state.table.gaps == gaps and state.active == active
    assert _z(connector.get_optic()) == z
    assert changed == []


@pytest.mark.parametrize("index", [True, 3, -1, 1.0])
def test_no_such_configuration(connector, state, index):
    _unchanged_by(state, connector, index, "No such configuration.")


def test_the_order_of_the_refusals(connector):
    state = ConfigurationState(connector)
    assert state.activate(True) is False
    assert state.reason == "No such configuration."
    assert state.activate(7) is False and state.reason == "One configuration."
    state.set_table(_table(connector))
    connector.add_surface(3)
    assert state.activate(3) is False
    assert state.reason == "No such configuration."
    # no fit is said before "that one is active already"
    assert state.activate(0) is False
    assert state.reason == "The surfaces have changed; the table no longer fits."


def test_not_while_the_window_optimizes(connector, state, monkeypatch):
    monkeypatch.setattr(connector, "is_optimization_running", lambda: True)
    assert state.activate(0) is True
    _unchanged_by(state, connector, 1, "An optimization is running.")


def test_a_gap_that_is_not_finite_on_screen(connector, state):
    connector.get_optic().updater.set_thickness(math.inf, 4)
    table = state.table
    assert state.activate(1) is False
    assert state.reason == "A gap on screen is not a finite number."
    assert state.table == table and state.active == 0


def test_a_pickup_on_a_gap_refuses_and_leaves_the_lens(connector):
    optic = connector.get_optic()
    # gap 4 follows surface 3; surface 5 follows gap 2, so that a rollback
    # without update() would leave surface 5 changed
    optic.pickups.add(3, "thickness", 4)
    optic.pickups.add(2, "thickness", 5)
    optic.updater.update()
    state = ConfigurationState(connector)
    state.set_table(_table(connector))
    _unchanged_by(state, connector, 2, "Surface 4 does not take the gap of tele.")


def test_a_gap_that_raises_refuses_and_leaves_the_lens(
    connector, state, monkeypatch
):
    updater = connector.get_optic().updater
    real = updater.set_thickness
    wanted = state.table.gaps[2][1]

    def refusing(value, surface):
        if surface == 4 and value == wanted:
            raise ValueError("no")
        real(value, surface)

    monkeypatch.setattr(updater, "set_thickness", refusing)
    _unchanged_by(state, connector, 2, "Surface 4 does not take the gap of tele.")


def test_a_rollback_goes_on_past_a_surface_that_raises(
    connector, state, monkeypatch
):
    updater = connector.get_optic().updater
    real = updater.set_thickness
    old = _screen(connector)
    failing = []

    def update():
        failing.append(1)
        raise ValueError("no update")

    def refusing(value, surface):
        if failing and surface == 2:
            raise ValueError("not back either")
        real(value, surface)

    monkeypatch.setattr(updater, "set_thickness", refusing)
    monkeypatch.setattr(updater, "update", update)
    assert state.activate(2) is False
    assert _gap(connector, 4) == old[1]


# -- other changes of the lens ------------------------------------------------


@pytest.mark.parametrize("remove_first", [False, True])
def test_surfaces_changed_and_undone(connector, state, remove_first):
    assert state.activate(1)
    kept = state.table
    steps = 1
    if remove_first:
        connector.remove_surface(5)
        steps = 2
    connector.add_surface(3)
    assert state.fits is False and state.table == kept
    _type_radius(connector, 1, 30.0)
    _type_gap(connector, 2, 9.0)
    assert state.table == kept and state.fits is False
    assert state.activate(0) is False
    for _ in range(steps + 2):
        connector.undo()
    assert state.fits is True and state.table == kept and state.active == 1
    assert state.activate(0)


def test_a_surface_count_changed_without_a_signal(connector, state):
    kept = state.table
    connector.get_optic().surfaces.add(
        index=6, surface_type="standard", thickness=0.0, material="Air"
    )
    assert state.activate(1) is False
    assert state.fits is False and state.table == kept
    assert state.reason == "The surfaces have changed; the table no longer fits."


def test_a_count_that_changed_is_seen_at_the_next_signal(connector, state):
    kept = state.table
    connector.get_optic().surfaces.add(
        index=6, surface_type="standard", thickness=0.0, material="Air"
    )
    connector.notify_change()
    assert state.fits is False and state.table == kept


def test_surfaces_moved_without_a_change_of_count(connector, state):
    kept = state.table
    connector.remap_surfaces({2: 3, 3: 2})
    assert state.fits is False and state.table == kept


def test_a_typed_negative_gap_is_taken_and_an_infinite_one_is_not(connector, state):
    _type_gap(connector, 2, -1.0)
    assert state.fits is True and state.table.gaps[0][0] == -1.0
    kept = state.table
    _type_gap(connector, 2, "inf")
    assert state.fits is False and state.table == kept


# -- other lenses and saved files ---------------------------------------------


def test_another_lens_has_no_table(connector, state):
    connector.load_optic_from_object(CookeTriplet())
    assert state.table is None and state.active == 0 and state.fits is True
    # a replacement that no restore follows
    state.set_table(_table(connector))
    connector.notify_change("replacement")
    assert state.table is None


def test_a_saved_file_opens_with_its_table(connector, state, tmp_path):
    path = str(tmp_path / "lens.json")
    assert state.activate(2)
    table = state.table
    connector.save_optic_to_file(path)
    connector.load_optic_from_object(CookeTriplet())
    connector.load_optic_from_file(path)
    assert state.table == table and state.active == 2 and state.fits is True
    assert _agrees(state, connector)


def test_a_saved_table_that_does_not_fit_stays_so(connector, state, tmp_path):
    path = str(tmp_path / "lens.json")
    connector.add_surface(1)
    table = state.table
    connector.save_optic_to_file(path)
    connector.load_optic_from_object(CookeTriplet())
    connector.load_optic_from_file(path)
    assert state.table == table and state.fits is False


def _data(table):
    return {
        "names": list(table.names),
        "surfaces": list(table.surfaces),
        "gaps": [list(row) for row in table.gaps],
        "active": 0,
        "fits": True,
    }


@pytest.mark.parametrize(
    "broken",
    [
        {"names": None},
        {"surfaces": None},
        {"gaps": None},
        {"active": None},
        {"fits": None},
        {"active": True},
        {"active": 3},
        {"fits": 1},
        {"names": ["a", "a", "b"]},
        {"surfaces": [2, 99]},
        {"active": 1},
    ],
)
def test_a_broken_table_in_a_file_is_dropped_and_the_lens_loads(
    connector, state, tmp_path, broken
):
    path = tmp_path / "lens.json"
    connector.save_optic_to_file(str(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    held = data["gui"]["multi_configuration"]
    for key, value in broken.items():
        if value is None:
            del held[key]
        else:
            held[key] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    connector.load_optic_from_object(CookeTriplet())
    connector.add_surface(1)
    state.set_table(_table_of(connector))
    connector.load_optic_from_file(str(path))
    assert connector.get_surface_count() == 8
    assert state.table is None


def _table_of(connector):
    gaps = _screen(connector)
    return ConfigurationTable(("a", "b"), SURFACES, (gaps, gaps))


@pytest.mark.parametrize("active", [True, False])
def test_restore_refuses_a_bool_as_the_active_one(connector, state, active):
    # equal rows: nothing but the type of "active" is wrong
    data = _data(_table_of(connector))
    with pytest.raises(ValueError):
        state.restore({**data, "active": active})


@pytest.mark.parametrize("data", [None, {}, {"schema": 1}])
def test_an_empty_capture_removes_the_table(state, data):
    state.restore(data)
    assert state.table is None


@pytest.mark.parametrize("data", [[], {"schema": 1, "names": ["a", "b"]}])
def test_restore_refuses_what_is_no_table(state, data):
    with pytest.raises(ValueError):
        state.restore(data)


# -- a widget that raises, and changes made from within a switch --------------

HOOKS = ("on_change", "before_notify", "on_foreign_change")


def _raising(state, name):
    calls = []

    def hook():
        calls.append(1)
        raise RuntimeError("the widget is gone")

    setattr(state, name, hook)
    return calls


@pytest.mark.parametrize("name", HOOKS)
def test_a_raising_hook_stops_no_switch(connector, state, caplog, name):
    g0 = _screen(connector)
    calls = _raising(state, name)
    connector.get_optic().updater.set_thickness(g0[0] + 0.5, 2)
    changed = _count(connector.opticChanged)
    assert state.activate(1) is True and state.reason == ""
    assert state.active == 1 and _agrees(state, connector)
    assert state.table.gaps[0][0] == g0[0] + 0.5
    assert len(changed) == 1
    if name != "on_foreign_change":
        assert calls
        assert any(r.exc_info for r in caplog.records if "hook" in r.message)


@pytest.mark.parametrize("name", HOOKS)
def test_a_raising_hook_stops_nothing_else(connector, state, name):
    _raising(state, name)
    table = state.table
    before = _now(state, connector)
    _type_gap(connector, 2, 7.5)
    assert state.table.gaps[0][0] == 7.5
    connector.undo()
    assert _now(state, connector) == before
    connector.remove_surface(3)
    assert state.fits is False and state.table == table
    connector.undo()
    assert state.fits is True and state.table == table
    state.clear()
    assert state.table is None
    state.set_table(table)
    connector.load_optic_from_object(CookeTriplet())
    assert state.table is None


def test_a_silent_edit_before_a_switch_is_one_change(connector, state):
    g0 = _screen(connector)
    told = []
    state.on_change = lambda: told.append((state.active, _screen(connector)))
    connector.get_optic().updater.set_thickness(g0[0] + 0.5, 2)
    assert state.activate(1)
    assert told == [(1, _rows(g0)[1])]


def test_a_refusal_after_a_silent_edit_is_one_change(connector, state, monkeypatch):
    g0 = _screen(connector)
    updater = connector.get_optic().updater
    told = []
    state.on_change = lambda: told.append(state.table.gaps[0][0])
    updater.set_thickness(g0[0] + 0.5, 2)

    def update():
        raise ValueError("no update")

    monkeypatch.setattr(updater, "update", update)
    assert state.activate(1) is False
    assert told == [g0[0] + 0.5]


@pytest.mark.parametrize("connected", ["before", "after"])
def test_an_edit_made_by_a_slot_of_the_switch(connector, connected):
    g0 = _screen(connector)
    made = []

    def edit():
        if not made:
            made.append(1)
            _type_gap(connector, 2, 9.0)

    if connected == "before":
        connector.opticChanged.connect(edit)
    state = configuration_state(connector)
    state.set_table(_table(connector))
    if connected == "after":
        connector.opticChanged.connect(edit)
    assert state.activate(1)
    assert made and state.active == 1
    assert state.table.gaps == (_rows(g0)[0], (9.0, g0[1]), _rows(g0)[2])


def test_no_switch_leaves_the_next_edit_unheard(connector, state, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(connector, "notify_change", lambda *a, **k: None)
        assert state.activate(1)
    _type_gap(connector, 2, 9.0)
    assert state.table.gaps[1][0] == 9.0


def test_a_table_cleared_by_the_hook_of_a_switch_stays_gone(connector, state):
    changed = _count(connector.opticChanged)
    state.on_change = lambda: state.table is not None and state.clear()
    assert state.activate(1)
    assert state.table is None and len(changed) == 1


def test_a_state_made_directly_is_the_connectors_one(connector):
    made = ConfigurationState(connector)
    assert configuration_state(connector) is made
    with pytest.raises(ValueError):
        ConfigurationState(connector)
    assert configuration_state(connector) is made


# -- the edges of the rules ---------------------------------------------------


def test_eight_configurations_and_eight_surfaces_are_a_table():
    table = ConfigurationTable(list("abcdefgh"), range_to_8(), [range_to_8()] * 8)
    assert len(table.names) == len(table.surfaces) == 8


def range_to_8():
    return list(range(1, 9))


def test_set_table_takes_another_column_and_the_last_surface(connector):
    state = ConfigurationState(connector)
    last = connector.get_surface_count() - 2
    there = (_gap(connector, 2), _gap(connector, last))
    other = (there[0] + 1, there[1])
    state.set_table(ConfigurationTable(("a", "b"), (2, last), (other, there)), 1)
    assert state.active == 1 and state.table.surfaces == (2, last)


@pytest.mark.parametrize("active", [-1, 0.0])
def test_restore_refuses_an_active_that_is_no_column(connector, state, active):
    data = {**_data(state.table), "active": active, "fits": False}
    with pytest.raises(ValueError):
        state.restore(data)


def test_a_table_that_does_not_fit_is_not_held_against_the_lens(state):
    data = {**_data(state.table), "surfaces": [2, 99], "fits": False}
    state.restore(data)
    assert state.table.surfaces == (2, 99) and state.fits is False


@pytest.mark.parametrize("has_table", [False, True])
def test_the_foreign_hook_comes_without_a_table_or_a_fit(
    connector, state, has_table
):
    if has_table:
        connector.add_surface(3)
        assert state.fits is False
    else:
        state.clear()
    calls = []
    state.on_foreign_change = lambda: calls.append(1)
    _type_radius(connector, 1, 30.0)
    assert calls == [1]


def test_surfaces_moved_without_a_table_change_nothing(connector, state):
    state.clear()
    told = []
    state.on_change = lambda: told.append(1)
    connector.remap_surfaces({2: 3, 3: 2})
    assert state.fits is True and told == []


# -- re-entrance, and the reason a hook reads ---------------------------------

NO_FIT = "The surfaces have changed; the table no longer fits."


def _silent_surface(connector):
    connector.get_optic().surfaces.add(
        index=6, surface_type="standard", thickness=0.0, material="Air"
    )


def _before_the_state(connector, act):
    """A state whose connector has a slot, connected first, that runs ``act``."""
    made = []

    def slot():
        if not made:
            made.append(1)
            act()

    connector.opticChanged.connect(slot)
    state = configuration_state(connector)
    state.set_table(_table(connector))
    return state


def test_two_edits_by_an_earlier_slot_keep_the_table_for_undo(connector):
    g0 = _screen(connector)

    def act():
        _type_gap(connector, 2, 9.0)
        _type_radius(connector, 1, 30.0)

    state = _before_the_state(connector, act)
    assert state.activate(1)
    connector.undo()
    assert state.table is not None and state.fits and state.active == 1
    assert state.table.gaps == (_rows(g0)[0], (9.0, g0[1]), _rows(g0)[2])


@pytest.mark.parametrize(
    ("does", "told"),
    [
        ("radius", 1),
        ("gap", 2),
        ("surface", 2),
        ("silent surface", 2),
        ("open", 3),
        ("loaded", 2),
    ],
)
def test_only_the_lens_the_switch_left_is_not_a_change(
    connector, tmp_path, does, told
):
    """``told`` counts the calls of on_foreign_change in one switch."""
    path = str(tmp_path / "lens.json")

    def act():
        if does == "radius":
            _type_radius(connector, 1, 30.0)
        elif does == "gap":
            _type_gap(connector, 2, 9.0)
        elif does == "surface":
            connector.add_surface(6)  # behind the table: its gaps stand
        elif does == "silent surface":
            _silent_surface(connector)
            connector.notify_change()
        elif does == "open":
            connector.load_optic_from_file(path)  # a file with a table
        else:  # another lens, its table there before the next signal
            connector.opticLoaded.emit()
            configuration_state(connector).set_table(_table(connector))

    state = _before_the_state(connector, act)
    connector.save_optic_to_file(path)
    calls = []
    state.on_foreign_change = lambda: calls.append(1)
    assert state.activate(1)
    assert len(calls) == told
    assert state.table is not None


def test_a_silent_count_change_refuses_though_the_hook_clears_the_table(
    connector, state
):
    told = []

    def hook():
        told.append(state.reason)
        if state.table is not None:
            state.clear()

    state.on_change = hook
    _silent_surface(connector)
    z = _z(connector.get_optic())
    changed = _count(connector.opticChanged)
    assert state.activate(1) is False
    assert state.reason == NO_FIT and told[0] == NO_FIT
    assert state.table is None and changed == []
    assert _z(connector.get_optic()) == z


def test_a_switch_to_the_active_one_clears_the_reason(state):
    assert state.activate(9) is False
    assert state.activate(state.active) is True
    assert state.reason == ""


def test_a_refusal_that_changed_nothing_tells_of_nothing(
    connector, state, monkeypatch
):
    told = []
    state.on_change = lambda: told.append(1)

    def update():
        raise ValueError("no update")

    monkeypatch.setattr(connector.get_optic().updater, "update", update)
    assert state.activate(1) is False
    assert told == []


@pytest.mark.parametrize("config, surface", [(1.0, 2), (1, 2.0)])
def test_with_gap_takes_whole_numbers_only(state, config, surface):
    with pytest.raises(ValueError):
        state.table.with_gap(config, surface, 7.0)


def test_set_table_takes_a_whole_number_only(state):
    with pytest.raises(ValueError):
        state.set_table(state.table, 0.0)


@pytest.mark.parametrize("has_table", [False, True])
def test_remap_surfaces_removes_nothing(state, has_table):
    if not has_table:
        state.clear()
    assert state.remap_surfaces({2: 3, 3: 2}) == []


def test_the_reason_of_a_success_is_empty_in_the_hook(state):
    assert state.activate(9) is False
    told = []

    def hook():
        told.append(state.reason)
        assert state.activate(2) is False  # refused, and leaves no text behind

    state.on_change = hook
    assert state.activate(1)
    assert told == [""] and state.reason == ""


def test_the_reason_of_a_refusing_surface_stands_in_the_hook(
    connector, state, monkeypatch
):
    updater = connector.get_optic().updater
    told = []

    def hook():
        told.append(state.reason)
        assert state.activate(9) is False  # its text does not replace the refusal's

    state.on_change = hook
    updater.set_thickness(_screen(connector)[0] + 0.5, 2)

    def update():
        raise ValueError("no update")

    monkeypatch.setattr(updater, "update", update)
    assert state.activate(1) is False
    text = "Surface 4 does not take the gap of middle."
    assert told == [text] and state.reason == text


# -- one gap is changed -------------------------------------------------------


def _history(connector):
    manager = connector._undo_redo_manager
    return (len(manager._undo_stack), len(manager._redo_stack))


def _lens_dict(connector):
    return connector.get_optic().to_dict()


def _hooked(state):
    """Note every call of the state's hooks."""
    seen = []
    state.on_change = lambda: seen.append(("change", state.table, state.reason))
    state.before_notify = lambda: seen.append(("before",))
    state.on_foreign_change = lambda: seen.append(("foreign",))
    return seen


def _kinds(seen):
    return [item[0] for item in seen]


def _nothing_happens(state, connector, call, reason):
    """``call`` is refused and leaves table, lens, history and flag as before."""
    table, lens = state.table, _lens_dict(connector)
    history, modified = _history(connector), connector.is_modified()
    assert call() is False
    assert state.reason == reason
    assert state.table == table and _lens_dict(connector) == lens
    assert _history(connector) == history
    assert connector.is_modified() == modified


def test_a_gap_of_another_column_is_one_step_and_draws_nothing(connector, state):
    table, lens = state.table, _lens_dict(connector)
    depth = _undo_depth(connector)
    drawn = _count(connector.opticChanged)
    seen = _hooked(state)
    value = table.gaps[2][0] + 5.0
    assert state.set_gap(2, 2, value) is True and state.reason == ""
    after = table.with_gap(2, 2, value)
    assert state.table == after and _lens_dict(connector) == lens
    assert _undo_depth(connector) == depth + 1 and connector.is_modified()
    assert drawn == [] and _kinds(seen) == ["change"]
    connector.undo()
    assert state.table == table and _lens_dict(connector) == lens
    connector.redo()
    assert state.table == after and _lens_dict(connector) == lens
    assert state.activate(2) and _gap(connector, 2) == value
    connector.undo()  # back to the column it was typed in, with its lens
    assert state.table == table and state.active == 0
    assert _screen(connector) == table.gaps[0]


@pytest.mark.parametrize("modified", [False, True])
def test_a_gap_on_screen_goes_to_lens_and_table_exactly(connector, state, modified):
    connector.set_modified(modified)
    table, lens = state.table, _lens_dict(connector)
    depth = _undo_depth(connector)
    drawn = _count(connector.opticChanged)
    seen = _hooked(state)
    value = 7.123456789012345
    assert state.set_gap(0, 4, value) is True and state.reason == ""
    assert _gap(connector, 4) == value and state.table.gaps[0][1] == value
    assert state.table == table.with_gap(0, 4, value)
    assert _undo_depth(connector) == depth + 1 and len(drawn) == 1
    assert _kinds(seen) == ["change", "foreign"]  # no axes are held
    assert connector.is_modified() and not state._own_change
    edited = _lens_dict(connector)
    connector.undo()
    assert _lens_dict(connector) == lens and state.table == table
    connector.redo()
    assert _lens_dict(connector) == edited
    connector.undo()
    assert state.activate(1)
    connector.redo()
    assert _lens_dict(connector) == edited and state.active == 0


def test_the_next_signal_after_an_edit_is_followed(connector, state):
    assert state.set_gap(0, 4, 7.5)
    seen = _hooked(state)
    _type_gap(connector, 2, 9.0)
    assert state.table.gaps[0][0] == 9.0 and "foreign" in _kinds(seen)


def test_zero_and_negative_gaps_are_taken(connector, state):
    assert state.set_gap(1, 2, 0) and state.table.gaps[1][0] == 0.0
    assert state.set_gap(1, 4, -3.5) and state.table.gaps[1][1] == -3.5
    assert state.set_gap(0, 4, np.float64(5.0)) and _gap(connector, 4) == 5.0


@pytest.mark.parametrize("column", [0, 1])
def test_the_value_that_is_held_is_no_step(connector, state, column):
    connector.set_modified(False)
    history = _history(connector)
    drawn = _count(connector.opticChanged)
    seen = _hooked(state)
    state.reason = "old"
    assert state.set_gap(column, 2, state.table.gaps[column][0]) is True
    assert state.reason == "" and _history(connector) == history
    assert not connector.is_modified()
    assert drawn == [] and seen == []


_NOT_A_GAP = "A gap is a finite number."
_REFUSED = [
    ((3, 2, 1.0), "No such configuration."),
    ((-1, 2, 1.0), "No such configuration."),
    ((True, 2, 1.0), "No such configuration."),
    ((1.0, 2, 1.0), "No such configuration."),
    ((0, 3, 1.0), "The table has no such surface."),
    ((0, True, 1.0), "The table has no such surface."),
    ((0, 2.0, 1.0), "The table has no such surface."),
    ((0, 2, math.nan), _NOT_A_GAP),
    ((0, 2, math.inf), _NOT_A_GAP),
    ((1, 2, True), _NOT_A_GAP),
    ((1, 2, "5"), _NOT_A_GAP),
    ((1, 2, 10**400), _NOT_A_GAP),
    # the order of the refusals
    ((3, 3, math.nan), "No such configuration."),
    ((0, 3, math.nan), "The table has no such surface."),
]


@pytest.mark.parametrize(("args", "reason"), _REFUSED)
def test_what_is_no_gap_is_refused(connector, state, args, reason):
    assert state.set_gap(1, 2, 9.0) and state.set_gap(1, 4, 9.5)
    connector.undo()  # an undo step and a redo step are there
    connector.set_modified(False)
    seen = _hooked(state)
    _nothing_happens(state, connector, lambda: state.set_gap(*args), reason)
    assert seen == []


def test_no_table_takes_no_gap(connector):
    state = ConfigurationState(connector)
    _nothing_happens(
        state, connector, lambda: state.set_gap(0, 2, 1.0), "One configuration."
    )


def test_a_lens_that_lost_the_fit_takes_no_gap(connector, state, monkeypatch):
    text = "The surfaces have changed; the table no longer fits."
    read: list = []
    state.on_change = lambda: read.append(state.reason)
    with monkeypatch.context() as patch:  # the count changed without a signal
        patch.setattr(connector, "get_surface_count", lambda: 99)
        assert state.set_gap(1, 2, 1.0) is False and state.reason == text
        assert state.fits is False and read == [text]
    _nothing_happens(state, connector, lambda: state.set_gap(1, 2, 1.0), text)


@pytest.mark.parametrize("config", [1, 0], ids=["on screen", "off screen"])
def test_a_hook_that_clears_the_table_does_not_change_who_is_told(
    connector, state, config
):
    assert state.activate(1)
    drawn = _count(connector.opticChanged)
    told: list = []

    def clearing():
        if state.table is not None:
            state.clear()

    state.on_change = clearing
    state.on_foreign_change = lambda: told.append(1)
    assert state.set_gap(config, 4, 7.5) is True and state.table is None
    # clear() tells once of its own; an edit on screen adds its call and, with
    # no table left to compare with, that of its signal
    shown = config == 1
    assert len(drawn) == (1 if shown else 0)
    assert len(told) == (3 if shown else 1)


def test_a_running_optimizer_and_a_screen_that_is_not_finite_refuse(
    connector, state, monkeypatch
):
    with monkeypatch.context() as patch:
        patch.setattr(connector, "is_optimization_running", lambda: True)
        _nothing_happens(
            state,
            connector,
            lambda: state.set_gap(1, 2, 1.0),
            "An optimization is running.",
        )
    table = state.table
    connector.get_optic().updater.set_thickness(math.inf, 4)
    assert state.set_gap(1, 2, 1.0) is False
    assert state.reason == "A gap on screen is not a finite number."
    assert state.table == table


@pytest.mark.parametrize("what", ["this column", "another", "same", "refused"])
def test_a_gap_changed_without_a_signal_goes_into_the_row(connector, state, what):
    reason = ""
    if what == "refused":
        connector.get_optic().pickups.add(1, "thickness", 2)
        connector.get_optic().updater.update()
        state.table = state.table.with_gap(0, 2, _gap(connector, 2))
        reason = "Surface 2 does not take this gap."
    silent = 8.25
    connector.get_optic().updater.set_thickness(silent, 4)
    seen = _hooked(state)
    state.reason = "old"
    config, surface, value = {
        "this column": (0, 4, 9.0),
        "another": (2, 4, 9.0),
        "same": (0, 4, silent),
        "refused": (0, 2, 9.0),
    }[what]
    assert state.set_gap(config, surface, value) is (reason == "")
    assert state.reason == reason and _kinds(seen).count("change") == 1
    assert [item[2] for item in seen if item[0] == "change"] == [reason]
    row = value if what == "this column" else silent
    assert state.table.gaps[0][1] == row == _gap(connector, 4)
    if what in ("this column", "another"):
        connector.undo()
        assert state.table is not None and state.table.gaps[0][1] == silent
        assert _gap(connector, 4) == silent


@pytest.mark.parametrize("column", [0, 1])
def test_a_pickup_on_the_gap_refuses_the_edit(connector, column):
    connector.get_optic().pickups.add(1, "thickness", 2)
    connector.get_optic().updater.update()
    state = ConfigurationState(connector)
    state.set_table(_table(connector))
    call = lambda: state.set_gap(0, 2, 9.0)  # noqa: E731
    seen = _hooked(state)
    _nothing_happens(state, connector, call, "Surface 2 does not take this gap.")
    assert seen == []
    if column:  # a column not on screen is only a number
        assert state.set_gap(1, 2, 9.0) and state.table.gaps[1][0] == 9.0


def test_a_pickup_that_moves_another_gap_is_taken_over(connector):
    connector.get_optic().pickups.add(2, "thickness", 4, 1.0, 1.0)
    connector.get_optic().updater.update()
    state = ConfigurationState(connector)
    state.set_table(_table(connector))
    table, lens = state.table, _lens_dict(connector)
    depth = _undo_depth(connector)
    seen = _hooked(state)
    assert state.set_gap(0, 2, 9.0) is True
    assert state.table.gaps[0] == (9.0, 10.0) == _screen(connector)
    assert state.table.gaps[1:] == table.gaps[1:]
    assert _undo_depth(connector) == depth + 1 and _kinds(seen).count("change") == 1
    connector.undo()
    assert state.table == table and _lens_dict(connector) == lens


def _spoil(connector, monkeypatch, then):
    """Let ``update`` do ``then`` once surface 2 holds 9."""
    updater = connector.get_optic().updater
    real = updater.update

    def update():
        real()
        if _gap(connector, 2) == 9.0:
            then(updater)

    monkeypatch.setattr(updater, "update", update)


def _raise(*args, **kwargs):
    raise RuntimeError("no")


@pytest.mark.parametrize("how", ["infinite", "update raises"])
def test_a_gap_that_spoils_the_lens_is_refused(connector, state, monkeypatch, how):
    surface = 4 if how == "infinite" else 2
    then = (lambda u: u.set_thickness(math.inf, 4)) if how == "infinite" else _raise
    _spoil(connector, monkeypatch, then)
    seen = _hooked(state)
    text = f"Surface {surface} does not take this gap."
    _nothing_happens(state, connector, lambda: state.set_gap(0, 2, 9.0), text)
    assert seen == []


@pytest.mark.parametrize("how", ["step begins", "step ends", "with_gap", "read"])
def test_an_edit_that_raises_keeps_the_table(
    connector, state, monkeypatch, caplog, how
):
    config = 0
    if how == "step begins":
        monkeypatch.setattr(connector, "gui_state_edit", _raise)
    elif how == "step ends":  # the block is over, the step cannot be recorded
        monkeypatch.setattr(connector._undo_redo_manager, "add_state", _raise)
    elif how == "with_gap":
        config = 1
        monkeypatch.setattr(ConfigurationTable, "with_gap", _raise)
    else:  # the read after the gap was set
        real_read = module._screen_gaps
        reads = []

        def read(*args):
            reads.append(1)
            if len(reads) == 3:
                raise RuntimeError("no")
            return real_read(*args)

        monkeypatch.setattr(module, "_screen_gaps", read)
    seen = _hooked(state)
    _nothing_happens(
        state, connector, lambda: state.set_gap(config, 2, 9.0), "The edit failed."
    )
    assert seen == [], "a listener saw a table in between"
    assert "A gap could not be edited" in caplog.text
    assert "Could not restore" not in caplog.text


@pytest.mark.parametrize("outer", ["set_gap", "set_gap on screen", "activate"])
def test_no_switch_and_no_edit_inside_an_edit_or_a_switch(connector, state, outer):
    answers = []

    def inside(*args):
        if not answers:
            answers.append((state.activate(2), state.reason))
            answers.append((state.set_gap(1, 2, 4.0), state.reason))

    state.on_change = inside
    if outer == "activate":
        assert state.activate(1) is True
        text = "A switch is under way."
    else:
        config = 0 if outer == "set_gap on screen" else 1
        assert state.set_gap(config, 4, 7.5) is True
        text = "An edit is under way."
    assert answers == [(False, text), (False, text)] and state.reason == ""


def test_a_slot_of_the_edits_signal_cannot_edit(connector, state):
    answers = []
    connector.opticChanged.connect(
        lambda: answers.append((state.set_gap(1, 2, 4.0), state.reason))
    )
    assert state.set_gap(0, 4, 7.5) is True and state.reason == ""
    assert answers == [(False, "An edit is under way.")]
