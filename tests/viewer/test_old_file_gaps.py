"""A lens file without thicknesses keeps its gaps in the watch window.

Older versions of Optiland stored no thickness, and Optiland loads 0; the
positions are right. The window sets the gaps from them when a lens comes in.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("PySide6")

import numpy as np  # noqa: E402
import optiland.backend as be  # noqa: E402
from optiland.fileio import save_optiland_file  # noqa: E402
from optiland.materials import IdealMaterial  # noqa: E402
from optiland.optic import Optic  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402

from optivibe_optiland import viewer as viewer_module  # noqa: E402
from optivibe_optiland.multiconfig import (  # noqa: E402
    ConfigurationTable,
    configuration_state,
)
from optivibe_optiland.session import DesignSession  # noqa: E402
from test_viewer_mcp import shown_window  # noqa: E402, F401
from test_viewer_pull import _call  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

TIMEOUT = 60.0
UP_TO_DATE = "Layout is up to date."


def _z(lens) -> list[float]:
    return [float(be.to_numpy(s.geometry.cs.z)) for s in lens.surfaces.surfaces]


def _gaps(lens) -> list[float]:
    """The gaps the positions hold, the object's first."""
    z = _z(lens)
    return [b - a for a, b in zip(z[:-1], z[1:], strict=True)]


def _stored(lens) -> list[float]:
    """The stored thicknesses, the image's left out."""
    return [float(be.to_numpy(s.thickness)) for s in lens.surfaces.surfaces[:-1]]


def _without_thickness(path) -> None:
    """Make a saved file one of an older Optiland."""
    data = json.loads(path.read_text(encoding="utf-8"))
    for surface in data["surface_group"]["surfaces"]:
        del surface["thickness"]
    path.write_text(json.dumps(data), encoding="utf-8")


def _old_file(folder, name="old.json"):
    path = folder / name
    save_optiland_file(CookeTriplet(), str(path))
    _without_thickness(path)
    return path


def _near_object() -> Optic:
    """A lens built from positions: the object at -100, surface 1 at z = 10."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, z=-100.0)
    rows = (
        (0, 50, "N-BK7"),
        (5, -50, "air"),
        (20, 80, "N-SF6"),
        (24, -300, "air"),
        (60, be.inf, "air"),
    )
    for i, (z, radius, material) in enumerate(rows, 1):
        add(index=i, z=10.0 + z, radius=radius, material=material, is_stop=i == 2)
    lens.set_aperture("EPD", 5)
    lens.fields.set_type("object_height")
    lens.fields.add(y=0)
    lens.fields.add(y=2)
    lens.wavelengths.add(0.65, is_primary=True)
    return lens


def _datum_lens() -> Optic:
    """Object 200 mm in front of surface 1 at z = 7; gaps 5 and 75, stored."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, z=-193.0)
    add(index=1, z=7.0, radius=50.0, material="N-BK7", is_stop=True)
    add(index=2, z=12.0, radius=-50.0)
    add(index=3, z=87.0)
    lens.set_aperture("EPD", 5.0)
    lens.fields.set_type("object_height")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    for surface, gap in zip(lens.surfaces.surfaces, (200.0, 5.0, 75.0)):
        surface.thickness = gap
    return lens


def _set_gap(connector, surface, value) -> None:
    connector.set_surface_data(surface, connector.COL_THICKNESS, repr(value))


def _assert_old_file_is_repaired(connector, path) -> None:
    """The first two statements of an opening: the gaps, and nothing modified."""
    lens = connector.get_optic()
    assert connector.get_current_filepath() == str(path)
    assert _stored(lens)[1:] == pytest.approx(_gaps(CookeTriplet())[1:], abs=1e-9)
    assert not connector.is_modified()


@pytest.fixture
def connector(watch_window):
    watch_window.connector.new_system()
    return watch_window.connector


def test_an_old_file_keeps_its_gaps_at_the_first_edit(
    tmp_path, make_viewer, connector
):
    """Mutation: the connection left out."""
    make_viewer(tmp_path)
    path = _old_file(tmp_path)
    before = path.read_bytes()
    connector.load_optic_from_file(str(path))
    _assert_old_file_is_repaired(connector, path)
    opened = _stored(connector.get_optic())

    connector.undo()
    assert not connector.is_modified()
    assert _stored(connector.get_optic()) == opened
    assert path.read_bytes() == before

    want = _gaps(connector.get_optic())
    _set_gap(connector, 2, 17.0)
    want_after = [*want[:2], 17.0, *want[3:]]
    assert _gaps(connector.get_optic())[1:] == pytest.approx(want_after[1:], abs=1e-9)
    connector.undo()
    assert _gaps(connector.get_optic())[1:] == pytest.approx(want[1:], abs=1e-9)
    assert _stored(connector.get_optic()) == opened


def test_an_opened_near_object_lens_has_surface_1_at_0(
    tmp_path, make_viewer, connector
):
    """Mutation: the connection left out."""
    make_viewer(tmp_path)
    path = tmp_path / "near_datum.json"
    save_optiland_file(_datum_lens(), str(path))
    connector.load_optic_from_file(str(path))
    assert connector.get_current_filepath() == str(path)
    lens = connector.get_optic()
    assert _z(lens) == [-200.0, 0.0, 5.0, 80.0]
    assert _stored(lens) == [200.0, 5.0, 75.0]
    assert not connector.is_modified()


def test_the_table_inside_an_old_file_is_there_and_fits(
    tmp_path, make_viewer, connector
):
    """Mutation: the connection left out."""
    make_viewer(tmp_path)
    good = CookeTriplet()
    near = [float(good.surfaces[k].thickness) for k in (2, 6)]
    far = [near[0] - 1.0, near[1] + 0.8]
    table = ConfigurationTable(("a", "b"), (2, 6), (tuple(near), tuple(far)))
    connector.load_optic_from_object(good)
    state = configuration_state(connector)
    state.set_table(table)
    path = tmp_path / "table.json"
    connector.save_optic_to_file(str(path))
    _without_thickness(path)
    connector.new_system()
    assert state.table is None

    connector.load_optic_from_file(str(path))
    assert state.table is not None and state.table.names == ("a", "b")
    assert state.fits, state.reason
    want = _gaps(connector.get_optic())
    assert state.activate(1), state.reason
    want[2], want[6] = far
    assert _gaps(connector.get_optic())[1:] == pytest.approx(want[1:], abs=1e-9)
    assert _stored(connector.get_optic())[1:] == pytest.approx(want[1:], abs=1e-9)


def test_a_file_of_this_version_keeps_its_stored_values_to_the_bit(
    tmp_path, make_viewer, connector
):
    """Mutation: the function's comparison left out."""
    make_viewer(tmp_path)
    path = tmp_path / "new.json"
    save_optiland_file(CookeTriplet(), str(path))
    surfaces = json.loads(path.read_text(encoding="utf-8"))["surface_group"]
    saved = [float(s["thickness"]) for s in surfaces["surfaces"][:-1]]
    assert saved[3] == 0.99997

    connector.load_optic_from_file(str(path))
    assert connector.get_current_filepath() == str(path)
    lens = connector.get_optic()
    assert _gaps(lens)[3] != saved[3]  # another float: a rewrite would show
    assert _stored(lens) == saved


def test_the_drawing_after_opening_is_of_the_lens_in_memory(
    tmp_path,
    make_viewer,
    shown_window,  # noqa: F811
    pump,
    pump_until,
):
    """Mutations: the connection left out; the slot's work put off by 500 ms."""
    connector = shown_window.connector
    connector.new_system()
    view = shown_window.panel_manager.viewer_panel.viewer2D
    job = view.layout_job
    jobs = connector.calculation_jobs
    make_viewer(tmp_path)
    path = tmp_path / "near.json"
    save_optiland_file(_near_object(), str(path))

    def up_to_date() -> bool:
        return not jobs.has_target(job.target) and job.label.text() == UP_TO_DATE

    assert pump_until(view.isVisible, TIMEOUT)
    assert pump_until(up_to_date, TIMEOUT), job.label.text()
    ended: list = []

    def note(result) -> None:
        if result.request.target == job.target and result.status == "succeeded":
            ended.append(result)

    jobs.finished.connect(note)
    try:
        connector.load_optic_from_file(str(path))
        assert connector.get_current_filepath() == str(path)
        assert pump_until(lambda: bool(ended) and up_to_date(), TIMEOUT)
    finally:
        jobs.finished.disconnect(note)
    pump(0.7)
    assert pump_until(up_to_date, TIMEOUT), job.label.text()

    ends = [float(np.nanmax(line.get_xdata())) for line in view.ax.lines]
    assert max(ends) == pytest.approx(_z(connector.get_optic())[-1], abs=1e-6)

    want = _gaps(connector.get_optic())
    assert want == pytest.approx([110.0, 5.0, 15.0, 4.0, 36.0])
    _set_gap(connector, 2, 17.0)
    want[2] = 17.0
    assert _gaps(connector.get_optic()) == pytest.approx(want, abs=1e-9)


def test_a_window_without_the_configurations_dock_keeps_the_gaps_too(
    tmp_path, make_viewer, connector, monkeypatch
):
    """Mutation: the connection moved into ``_build_configurations``."""
    with monkeypatch.context() as patch:
        patch.delattr(connector, "gui_state")
        viewer = make_viewer(tmp_path)
    assert viewer._panel is None
    path = _old_file(tmp_path)
    connector.load_optic_from_file(str(path))
    _assert_old_file_is_repaired(connector, path)


@pytest.mark.parametrize("end", ["shutdown", "broken"])
def test_a_viewer_that_is_gone_leaves_an_opened_lens_alone(
    tmp_path, make_viewer, watch_window, connector, monkeypatch, end
):
    """Mutation: the entry in ``_zoom_links`` left out."""
    if end == "shutdown":
        make_viewer(tmp_path).shutdown()
    else:  # the start breaks after the connection
        def fail(self) -> None:
            raise OSError("no port file")

        monkeypatch.setattr(viewer_module.WatchViewer, "_write_port_file", fail)
        with pytest.raises(OSError, match="no port file"):
            viewer_module.WatchViewer(tmp_path, connector, watch_window)
    path = _old_file(tmp_path)
    connector.load_optic_from_file(str(path))
    assert connector.get_current_filepath() == str(path)
    stored = _stored(connector.get_optic())
    assert stored[1:] == [0.0] * (len(stored) - 1)


# -- an ideal lens --------------------------------------------------------------

# an ideal lens of 60 mm and a glass lens of 80 mm, 10 mm + the first gap apart
IDEAL_EFL = [4800 / 115, 4800 / 90]
IDEAL_TABLE = ConfigurationTable(("wide", "tele"), (2,), ((15.0,), (40.0,)))
# The gap to the paraxial focus: f (1 - d / 60) behind the rear principal plane of
# the glass lens, which lies 4 / 1.5 in front of the back of that lens.
SOLVED_GAPS = [
    f * (1 - d / 60) - 4 / 1.5 for f, d in zip(IDEAL_EFL, (25, 50), strict=True)
]
# an ideal lens without its power leaves the glass lens alone
UNNAMED_GAP = 80 - 4 / 1.5


def _ideal_zoom_lens() -> Optic:
    """An ideal lens, the stop, a glass lens; a solve holds the focus."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=be.inf)
    add(index=1, surface_type="paraxial", f=60, thickness=10)
    add(index=2, thickness=15, is_stop=True)
    add(index=3, radius=40, thickness=4, material=IdealMaterial(1.5))
    add(index=4, thickness=80)
    add(index=5)
    lens.set_aperture("imageFNO", 5.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.fields.add(y=3)
    lens.wavelengths.add(0.55, is_primary=True)
    lens.solves.add("marginal_ray_height", 5, height=0.0)
    lens.updater.update()
    return lens


def _f2(lens) -> float:
    return float(be.to_numpy(lens.paraxial.f2()).ravel()[0])


def _behind(lens) -> float:
    """The gap in front of the image, from the positions."""
    # a solve leaves its position as an array of one
    z = [
        float(np.ravel(be.to_numpy(lens.surfaces[k].geometry.cs.z))[0]) for k in (4, 5)
    ]
    return z[1] - z[0]


def _at_the_second_position(connector) -> None:
    connector.load_optic_from_object(_ideal_zoom_lens())
    state = configuration_state(connector)
    state.set_table(IDEAL_TABLE)
    assert state.activate(1), state.reason
    assert _behind(connector.get_optic()) == pytest.approx(SOLVED_GAPS[1], rel=1e-6)


def test_the_slot_that_takes_the_gaps_names_an_ideal_lens(
    tmp_path, make_viewer, connector
):
    """Mutation: the call in _take_gaps left out. The slot is called alone:
    Optiland's lens editor would name the lens on screen as well.
    """
    viewer = make_viewer(tmp_path)
    connector.load_optic_from_object(_ideal_zoom_lens())
    lens = connector.get_optic()
    lens.surfaces[1].surface_type = None
    viewer._take_gaps()
    assert lens.surfaces[1].surface_type == "paraxial"
    assert _f2(lens) == pytest.approx(IDEAL_EFL[0], rel=1e-6)


def test_the_lens_made_for_the_position_on_screen_has_its_ideal_lens(
    tmp_path, make_viewer, connector
):
    """Mutations: ``Optic.from_dict`` in _place_table; the name given after
    _give_gaps, so that the solve runs without the ideal lens's power.
    """
    viewer = make_viewer(tmp_path)
    _at_the_second_position(connector)
    arriving = _ideal_zoom_lens()
    arriving.surfaces[1].surface_type = None
    unnamed = Optic.from_dict(arriving.to_dict())
    unnamed.updater.set_thickness(40.0, 2)
    unnamed.updater.update()
    assert _behind(unnamed) == pytest.approx(UNNAMED_GAP, rel=1e-6)

    placed, found, column = viewer._place_table(arriving, IDEAL_TABLE)
    assert (found, column) == (IDEAL_TABLE, 1) and placed is not arriving
    assert placed.surfaces[1].surface_type == "paraxial"
    assert _f2(placed) == pytest.approx(IDEAL_EFL[1], rel=1e-6)
    assert _behind(placed) == pytest.approx(SOLVED_GAPS[1], rel=1e-6)


def test_the_agent_gets_the_solved_gap_of_a_zoom_with_an_ideal_lens(
    tmp_path, make_viewer, connector, pump_until
):
    """Mutation: ``Optic.from_dict`` in _first_position, which solves the first
    position on a copy. Red on 0.7.1 only: a later Optiland writes the kind.
    """
    make_viewer(tmp_path)
    _at_the_second_position(connector)
    session = DesignSession(tmp_path)
    try:
        result = _call(pump_until, session.get_viewer_lens)
        lens = session._get(result["handle"])
    finally:
        session.close()
    assert [row["gaps"]["2"] for row in result["zoom"]] == [15.0, 40.0]
    assert _behind(lens) == pytest.approx(SOLVED_GAPS[0], rel=1e-6)
