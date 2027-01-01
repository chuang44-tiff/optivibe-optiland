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
from optiland.optic import Optic  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402

from optivibe_optiland import viewer as viewer_module  # noqa: E402
from optivibe_optiland.multiconfig import (  # noqa: E402
    ConfigurationTable,
    configuration_state,
)
from test_viewer_mcp import shown_window  # noqa: E402, F401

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
