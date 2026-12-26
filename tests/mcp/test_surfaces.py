"""Tests for the surface editing tools of the MCP server, called in-process.

The design server is ``optivibe_optiland.server.create_server`` and the plain five-tool
server is the upstream ``optiland.mcp.server.create_server``.
"""

from __future__ import annotations

import asyncio
import json
import math

import pytest

pytest.importorskip("mcp")

import optiland.backend as be  # noqa: E402
from optiland.materials import MaterialRegistry  # noqa: E402
from optiland.mcp.server import create_server as create_upstream_server  # noqa: E402
from optiland.optic.optic_updater import OpticUpdater  # noqa: E402
from optiland.paraxial import Paraxial  # noqa: E402
from optivibe_optiland.server import create_server  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from utils import assert_allclose  # noqa: E402

UPSTREAM = ["load_lens", "describe_lens", "check_lens", "first_order", "analyze"]
SESSION_TOOLS = ["new_lens", "copy_lens", "list_samples", "set_system", "save_lens"]
LENS_EDIT_TOOLS = [
    "insert_surface",
    "remove_surface",
    "set_surface",
    "set_asphere",
    "image_solve",
    "scale_lens",
    "build_lens",
]
# The read-only assessment tools: they take no edit annotations.
ASSESS_TOOLS = ["verify_lens", "evaluate", "grade"]
# The layout picture: it writes nothing and changes no lens.
LAYOUT_TOOLS = ["render_layout"]
# The design optimizer: it replaces the lens when the run is kept.
OPTIMIZE_AND_STORE_TOOLS = [
    "optimize", "ramp_aperture", "save_candidate", "promote_best"
]
# The glass finder: a pure read of the glass table.
GLASS_TOOLS = ["find_glasses"]
# The tolerancing tools: read-only, they change no lens.
TOLERANCE_TOOLS = [
    "tolerance_sensitivity", "tolerance_monte_carlo", "tolerance_inverse"
]
THERMAL_TOOLS = ["lens_at_temperature"]
# The person's lens from the watch window: it adds a handle.
VIEWER_LENS_TOOLS = ["get_viewer_lens"]
# The watch window, started for the person.
VIEWER_OPEN_TOOLS = ["open_viewer"]
# The optimizer of the watch window, set up for the person.
VIEWER_OPTIMIZER_TOOLS = ["setup_viewer_optimizer"]
# The positions of a zoom lens: it replaces the table beside the lens.
ZOOM = ["set_zoom"]
# Generated starting lenses: they add handles, and the first use downloads.
GENERATOR_TOOLS = ["starting_points"]
SYSTEM = {
    "aperture_type": "EPD",
    "aperture_value": 5.0,
    "field_type": "angle",
    "fields": [0.0, 10.0],
    "wavelengths": [0.48, 0.55, 0.65],
    "primary_index": 1,
}
ROWS = [
    {"radius": 30.0, "thickness": 4.0, "material": "N-BK7"},
    {"radius": -50.0, "thickness": 1.0, "material": "air", "is_stop": True},
    {"radius": 60.0, "thickness": 6.0, "material": "N-BK7"},
    {"radius": -80.0, "thickness": 5.0, "material": "air"},
]
BOUND_CASES = [
    ("insert_surface", (1.5, 20.0, 2.0, "air"), {}, "bad_input", "integer"),
    ("insert_surface", (1, "twenty", 2.0, "air"), {}, "bad_input", "Infinity"),
    ("insert_surface", (1, float("nan"), 2.0, "air"), {}, "out_of_range", "NaN"),
    ("insert_surface", (1, 20.0, float("inf"), "air"), {}, "out_of_range", "finite"),
    ("insert_surface", (1, 20.0, "Infinity", "air"), {}, "out_of_range", "finite"),
    ("insert_surface", (1, 20.0, 2.0, "air"), {"conic": "x"}, "bad_input", "number"),
    ("insert_surface", (1, 20.0, 2.0, 3.5), {}, "bad_input", "material must be"),
    (
        "insert_surface",
        (1, 20.0, 2.0, "air"),
        {"is_stop": "yes"},
        "bad_input",
        "true or false",
    ),
    ("insert_surface", (True, 20.0, 2.0, "air"), {}, "bad_input", "integer"),
    ("build_lens", ([3],), {}, "bad_input", "must be a dict"),
    ("build_lens", ([dict(ROWS[0], material=7)],), {}, "bad_input", "material must be"),
    ("remove_surface", ("1",), {}, "bad_input", "integer"),
    ("remove_surface", (9,), {}, "out_of_range", "between 0 and"),
    ("set_surface", (1,), {}, "bad_input", "at least one"),
    ("set_surface", (-1, 1.0), {}, "out_of_range", "between 0 and"),
    ("set_surface", (1, None, "Infinity"), {}, "out_of_range", "finite"),
    ("set_surface", (1, None, "-Infinity"), {}, "out_of_range", "finite"),
    ("set_surface", (1,), {"is_stop": "yes"}, "bad_input", "true or false"),
    ("scale_lens", ("slow",), {}, "bad_input", "number"),
]


def _dumps(result):
    return json.dumps(result, allow_nan=False)


def _stops(lens):
    return [i for i, surface in enumerate(lens.surfaces) if surface.is_stop]


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def built(session):
    """A lens built from ROWS, with a stop on surface 2 and a system set."""
    handle = session.new_lens()["handle"]
    session.build_lens(handle, ROWS, system=SYSTEM)
    return handle


# --- no stop while built, is_stop moves the stop -----------------------------


def test_a_lens_may_have_no_stop_and_is_stop_moves_it(session):
    handle = session.new_lens()["handle"]
    result = session.insert_surface(handle, 1, 20.0, 2.0, "air")
    _dumps(result)
    assert result["readback"]["has_stop"] is False
    assert result["readback"]["stop_index"] is None
    assert _stops(session._get(handle)) == []

    session.insert_surface(handle, 2, -30.0, 3.0, "N-BK7", is_stop=True)
    assert _stops(session._get(handle)) == [2]

    result = session.set_surface(handle, 1, is_stop=True)
    assert result["readback"]["stop_index"] == 1
    assert _stops(session._get(handle)) == [1]

    session.build_lens(handle, ROWS)
    assert _stops(session._get(handle)) == [2]

    session.insert_surface(handle, 3, 12.0, 1.0, "air", is_stop=True)
    assert _stops(session._get(handle)) == [3]


# --- the stop cannot be unset or removed -------------------------------------


def test_unsetting_or_removing_the_stop_is_refused(built, session):
    stop = _stops(session._get(built))[0]
    before = _dumps(session.describe_lens(built))
    with pytest.raises(ValueError, match=r"^\[stop_unset\]") as info:
        session.set_surface(built, stop, is_stop=False)
    assert "move the stop" in str(info.value).lower()
    with pytest.raises(ValueError, match=r"^\[stop_remove\]") as info:
        session.remove_surface(built, stop)
    assert "is the stop" in str(info.value)
    assert _dumps(session.describe_lens(built)) == before
    assert _stops(session._get(built)) == [stop]


def test_build_lens_without_stop_row_keeps_stop(built, session):
    """build_lens cannot unset the stop: a lens that has one needs a stop row."""
    stop = _stops(session._get(built))[0]
    before = _dumps(session.describe_lens(built))
    rows = [
        {key: value for key, value in row.items() if key != "is_stop"} for row in ROWS
    ]
    with pytest.raises(ValueError, match=r"^\[stop_unset\]") as info:
        session.build_lens(built, rows)
    assert "mark one row is_stop" in str(info.value)
    assert _dumps(session.describe_lens(built)) == before
    assert _stops(session._get(built)) == [stop]
    # a lens that is still being built, with no stop, takes no stop row
    plain = session.new_lens()["handle"]
    session.build_lens(plain, rows)
    assert _stops(session._get(plain)) == []


# --- the stop on surface 1 warns, naming the design rule ----------------------


def test_an_edit_that_leaves_the_stop_on_surface_1_warns(session):
    handle = session.new_lens()["handle"]
    session.insert_surface(handle, 1, 25.0, 2.0, "N-BK7", is_stop=True)
    session.insert_surface(handle, 2, -30.0, 3.0, "air")
    assert _stops(session._get(handle)) == [1]
    result = session.set_surface(handle, 1, radius=28.0)
    assert result["readback"]["stop_index"] == 1
    assert any(
        "design rule" in warning and "surface 1" in warning
        for warning in result["warnings"]
    )
    moving = session.set_surface(handle, 2, is_stop=True)
    assert moving["readback"]["stop_index"] == 2
    assert moving["warnings"] == []


def test_removing_a_surface_before_the_stop_shifts_it_and_warns(built, session):
    assert _stops(session._get(built)) == [2]
    result = session.remove_surface(built, 1)
    assert _stops(session._get(built)) == [1]
    assert result["readback"]["stop_index"] == 1
    assert len(result["readback"]["surfaces"]) == len(ROWS) + 1
    assert any("design rule" in warning for warning in result["warnings"])


# --- object and image surfaces -----------------------------------------------


def test_object_and_image_surfaces_cannot_be_removed(built, session):
    last = len(session._get(built).surfaces) - 1
    with pytest.raises(ValueError, match=r"^\[bad_input\] the object surface"):
        session.remove_surface(built, 0)
    with pytest.raises(ValueError, match=r"^\[bad_input\] the image surface"):
        session.remove_surface(built, last)
    assert len(session._get(built).surfaces) == last + 1


def test_image_takes_no_edits_object_only_thickness(built, session):
    last = len(session._get(built).surfaces) - 1
    for call in (
        lambda: session.set_surface(built, last, thickness=1.0),
        lambda: session.set_surface(built, last, radius=10.0),
        lambda: session.set_surface(built, last, material="air"),
    ):
        with pytest.raises(ValueError, match=r"^\[bad_input\] the image surface"):
            call()
    for call in (
        lambda: session.set_surface(built, 0, radius=10.0),
        lambda: session.set_surface(built, 0, is_stop=True),
        lambda: session.set_surface(built, 0, material="air"),
    ):
        with pytest.raises(ValueError, match=r"^\[bad_input\] the object surface"):
            call()
    result = session.set_surface(built, 0, thickness=250.0)
    assert result["readback"]["surfaces"][0]["thickness"] == 250.0


def test_insert_index_must_lie_between_object_and_image(built, session):
    last = len(session._get(built).surfaces) - 1
    for index in (0, last + 1, -1):
        with pytest.raises(
            ValueError, match=r"^\[out_of_range\] index must be between"
        ):
            session.insert_surface(built, index, 20.0, 2.0, "air")
    result = session.insert_surface(built, last, 20.0, 2.0, "air")
    assert result["changed"]["index"] == last
    assert result["readback"]["surfaces"][last]["geometry"] == "StandardGeometry"
    assert result["readback"]["surfaces"][-1]["index"] == last + 1


# --- a radius on a planar surface upgrades it --------------------------------


def test_a_radius_upgrades_a_planar_surface_to_a_standard_sphere(session):
    handle = session.new_lens()["handle"]
    result = session.insert_surface(handle, 1, "Infinity", 2.0, "air")
    assert result["changed"]["radius"] == "Infinity"
    assert result["changed"]["geometry"] == "Plane"
    with pytest.raises(ValueError, match=r"^\[bad_input\] surface 1 is planar"):
        session.set_surface(handle, 1, conic=-0.5)
    result = session.set_surface(handle, 1, radius=25.0, conic=-0.4)
    assert result["changed"]["geometry"] == "StandardGeometry"
    assert result["changed"]["radius"] == 25.0
    assert result["changed"]["conic"] == -0.4
    described = session.describe_lens(handle)["surface_group"]["surfaces"][1]
    assert described["geometry"]["type"] == "StandardGeometry"
    flat = session.set_surface(handle, 1, radius="Infinity")
    assert flat["changed"]["radius"] == "Infinity"
    assert flat["changed"]["conic"] == 0.0


def test_set_surface_infinite_radius_on_plane_is_no_effect(session):
    """radius="Infinity" on a flat surface changes neither class nor values."""
    handle = session.new_lens()["handle"]
    inserted = session.insert_surface(handle, 1, "Infinity", 2.0, "air")
    assert inserted["changed"]["geometry"] == "Plane"
    before = _dumps(session.describe_lens(handle))
    for radius in ("Infinity", "-Infinity"):
        with pytest.raises(ValueError, match=r"^\[no_effect\]"):
            session.set_surface(handle, 1, radius=radius)
        assert _dumps(session.describe_lens(handle)) == before
    # a flat radius beside a real change keeps the surface a Plane
    result = session.set_surface(handle, 1, radius="Infinity", thickness=3.0)
    assert result["changed"]["geometry"] == "Plane"
    assert result["changed"]["radius"] == "Infinity"
    # the no-effect test reads radii by value, not by geometry class name:
    # a curved surface still flattens to a flat StandardGeometry, and asking
    # for its flat radius again is no effect, not another class change
    session.set_surface(handle, 1, radius=25.0)
    flat = session.set_surface(handle, 1, radius="Infinity")
    assert flat["changed"]["geometry"] == "StandardGeometry"
    assert flat["changed"]["radius"] == "Infinity"
    before = _dumps(session.describe_lens(handle))
    with pytest.raises(ValueError, match=r"^\[no_effect\]"):
        session.set_surface(handle, 1, radius="Infinity")
    assert _dumps(session.describe_lens(handle)) == before


def test_flattened_standard_vs_plane_is_no_effect(session):
    """A flat StandardGeometry and a Plane are one surface, compared by value.

    Optiland has two geometries for a flat surface: ``Plane``, which a row with
    an infinite radius builds, and a ``StandardGeometry`` whose radius is
    infinite, which is what curving a surface and flattening it again leaves
    behind. They serialize under different class names and with a conic on one
    side only, so the no-effect test reads their radius by value: asking the
    flattened surface for its own flat radius, or writing the same flat table
    over it, changes nothing and is refused ``[no_effect]``.
    """
    handle = session.new_lens()["handle"]
    rows = [
        {"radius": "Infinity", "thickness": 2.0, "material": "air", "is_stop": True},
        {"radius": -30.0, "thickness": 4.0, "material": "N-BK7"},
    ]
    session.build_lens(handle, rows, system=SYSTEM)
    session.set_surface(handle, 1, radius=25.0)
    flat = session.set_surface(handle, 1, radius="Infinity")
    assert flat["changed"]["geometry"] == "StandardGeometry"
    assert flat["changed"]["radius"] == "Infinity"
    assert flat["changed"]["conic"] == 0.0
    before = _dumps(session.describe_lens(handle))
    with pytest.raises(ValueError, match=r"^\[no_effect\]"):
        session.set_surface(handle, 1, radius="Infinity")
    assert _dumps(session.describe_lens(handle)) == before
    # the same flat table written again: the rebuild puts a Plane where the
    # flattened StandardGeometry sits, which is the same surface it replaces
    with pytest.raises(ValueError, match=r"^\[no_effect\]"):
        session.build_lens(handle, rows)
    assert _dumps(session.describe_lens(handle)) == before
    assert type(session._get(handle).surfaces[1].geometry).__name__ == (
        "StandardGeometry"
    )
    # and the Plane a fresh build makes is still refused as the flat surface it is
    planar = session.new_lens()["handle"]
    session.build_lens(planar, rows)
    assert type(session._get(planar).surfaces[1].geometry).__name__ == "Plane"
    with pytest.raises(ValueError, match=r"^\[no_effect\]"):
        session.set_surface(planar, 1, radius="Infinity")


def test_a_catalog_change_is_not_mistaken_for_no_effect(session):
    handle = session.new_lens()["handle"]
    session.insert_surface(handle, 1, 20.0, 2.0, ["F5", "schott"])
    swapped = session.set_surface(handle, 1, material=["F5", "cdgm"])
    assert swapped["changed"]["material"] == "F5"
    before = _dumps(session.describe_lens(handle))
    with pytest.raises(ValueError, match=r"^\[no_effect\]"):
        session.set_surface(handle, 1, material=["F5", "cdgm"])
    assert _dumps(session.describe_lens(handle)) == before


# --- strict materials --------------------------------------------------------


def test_materials_are_resolved_strictly_and_list_candidates(session):
    handle = session.new_lens()["handle"]
    result = session.insert_surface(handle, 1, 20.0, 2.0, ["N-BK7", "schott"])
    assert result["changed"]["material"] == "N-BK7"
    air = session.insert_surface(handle, 2, -20.0, 2.0, "AIR")
    assert air["changed"]["material"] == "Air"
    glass = session.set_surface(handle, 2, material=["F5", "schott"])
    assert glass["changed"]["material"] == "F5"

    before = _dumps(session.describe_lens(handle))
    with pytest.raises(ValueError, match=r"^\[unknown_material\]") as info:
        session.set_surface(handle, 1, material="N-BK77")
    assert "N-BK7" in str(info.value) and "Did you mean" in str(info.value)
    with pytest.raises(ValueError, match=r"^\[unknown_material\]") as info:
        session.set_surface(handle, 1, material="F5")
    assert "in several catalogs" in str(info.value)
    with pytest.raises(ValueError, match=r"^\[unknown_material\]") as info:
        session.set_surface(handle, 1, material=["N-BK7", "schoot"])
    assert "schott" in str(info.value)
    with pytest.raises(ValueError, match=r"^\[bad_input\] material must be"):
        session.set_surface(handle, 1, material=["N-BK7", "schott", "extra"])
    assert _dumps(session.describe_lens(handle)) == before


def test_air_with_catalog_refused(session, monkeypatch):
    """Air takes no catalog; candidates survive whenever Optiland has none."""
    handle = session.new_lens()["handle"]
    session.insert_surface(handle, 1, 20.0, 2.0, "N-BK7")
    before = _dumps(session.describe_lens(handle))
    for material in (["air", "schott"], ["AIR", "bogus_catalog"]):
        with pytest.raises(ValueError, match=r"^\[bad_input\] material") as info:
            session.set_surface(handle, 1, material=material)
        assert "air" in str(info.value)
    with pytest.raises(ValueError, match=r"^\[bad_input\] material"):
        session.insert_surface(handle, 2, -20.0, 2.0, ["Air", "schott"])
    assert _dumps(session.describe_lens(handle)) == before
    # the word "catalog" in Optiland's message must not hide the candidates
    with pytest.raises(ValueError, match=r"^\[unknown_material\]") as info:
        session.set_surface(handle, 1, material=["N-BK", "schott"])
    assert "Did you mean" in str(info.value)
    assert "N-BK7" in str(info.value)

    def boom(self, catalog=None):
        raise RuntimeError("database gone")

    # a failing candidate lookup is a refusal, not a raw error
    monkeypatch.setattr(MaterialRegistry, "list_materials", boom)
    with pytest.raises(ValueError, match=r"^\[unknown_name\]") as info:
        session.set_surface(handle, 1, material=["N-BK", "schott"])
    assert "database gone" in str(info.value)
    assert _dumps(session.describe_lens(handle)) == before


# --- scale_lens --------------------------------------------------------------


@pytest.mark.parametrize(
    ("aperture_type", "aperture_value"), [("EPD", 8.0), ("imageFNO", 6.0)]
)
def test_scale_lens_scales_the_efl_and_leaves_the_f_number_alone(
    session, aperture_type, aperture_value
):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.set_system(
        handle, aperture_type, aperture_value, "angle", [0.0, 7.0], [0.55], 0
    )
    before = session.first_order(handle)
    result = session.scale_lens(handle, 30.0)
    _dumps(result)
    assert_allclose(result["changed"]["efl_mm"], 30.0, rtol=1e-6)
    assert_allclose(
        result["changed"]["fno"], result["changed"]["fno_before"], rtol=1e-9
    )
    assert_allclose(result["changed"]["fno_before"], before["FNO"], rtol=1e-9)
    after = session.first_order(handle)
    assert_allclose(after["EFL"], 30.0, rtol=1e-6)
    assert_allclose(after["FNO"], before["FNO"], rtol=1e-9)
    changed = result["changed"]
    if aperture_type == "EPD":
        grown = changed["aperture_before"]["value"] * (30.0 / before["EFL"])
        assert_allclose(changed["aperture"]["value"], grown, rtol=1e-6)
    else:
        assert_allclose(changed["aperture"]["value"], 6.0, rtol=1e-12)


def test_scale_lens_refusals(session):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    efl = session.first_order(handle)["EFL"]
    before = _dumps(session.describe_lens(handle))
    with pytest.raises(ValueError, match=r"^\[out_of_range\] efl must keep the sign"):
        session.scale_lens(handle, -abs(efl))
    for value, code in ((float("nan"), "out_of_range"), (0.0, "out_of_range")):
        with pytest.raises(ValueError, match=rf"^\[{code}\]"):
            session.scale_lens(handle, value)
    with pytest.raises(ValueError, match=r"^\[no_effect\]"):
        session.scale_lens(handle, efl)
    assert _dumps(session.describe_lens(handle)) == before

    plain = session.new_lens()["handle"]
    afocal = [
        {"radius": "Infinity", "thickness": 2.0, "material": "air", "is_stop": True}
    ]
    session.build_lens(plain, afocal, system=SYSTEM)
    assert _stops(session._get(plain)) == [1]
    with pytest.raises(ValueError, match=r"^\[optic_refused\]"):
        session.scale_lens(plain, 30.0)
    with pytest.raises(ValueError, match=r"^\[optic_refused\]"):
        session.scale_lens(session.new_lens()["handle"], 30.0)


def test_scale_lens_readback_and_nonfinite(session):
    """scale_lens re-reads EFL and F/# into readback and refuses non-finite."""
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.set_system(handle, "EPD", 8.0, "angle", [0.0, 7.0], [0.55], 0)
    result = session.scale_lens(handle, 30.0)
    _dumps(result)
    order = session.first_order(handle)
    assert_allclose(result["readback"]["efl_mm"], 30.0, rtol=1e-6)
    assert_allclose(result["readback"]["efl_mm"], order["EFL"], rtol=1e-9)
    assert_allclose(result["readback"]["fno"], order["FNO"], rtol=1e-9)
    assert_allclose(result["readback"]["fno"], result["changed"]["fno"], rtol=1e-9)
    # shrink the focal length so the next target overflows the scale factor
    session.scale_lens(handle, 0.5)
    before = _dumps(session.describe_lens(handle))
    with pytest.raises(ValueError, match=r"^\[optic_refused\]") as info:
        session.scale_lens(handle, 1.7e308)
    assert "scale" in str(info.value).lower()
    assert _dumps(session.describe_lens(handle)) == before


def test_scale_lens_refuses_zero_scale(session):
    """A target whose scale factor underflows to 0 is refused, handle intact.

    The factor is ``efl / f2``. 5e-324 mm is a finite, non-zero target over a
    focal length of about 50 mm, and the quotient of the two is 0.0; scaling a
    lens by 0 would collapse every radius, every thickness and the aperture to
    nothing, which is why the factor is checked before the lens is touched.
    """
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    before = _dumps(session.describe_lens(handle))
    order = _dumps(session.first_order(handle))
    with pytest.raises(ValueError, match=r"^\[optic_refused\]") as info:
        session.scale_lens(handle, 5e-324)
    # the scale factor itself, not a later non-finite value, is what refused it
    assert "scale factor" in str(info.value)
    assert "would be 0.0" in str(info.value)
    assert _dumps(session.describe_lens(handle)) == before
    assert _dumps(session.first_order(handle)) == order


def test_scale_lens_refuses_nonfinite_result(session, monkeypatch):
    """A scaling that leaves a non-finite EFL is refused, handle intact.

    The finite target here cannot overflow the factor, so the guard behind
    ``scale_system`` is what has to catch it: it is reached with the scaling
    done and the result read back non-finite.
    """
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.set_system(handle, "EPD", 8.0, "angle", [0.0, 7.0], [0.55], 0)
    before = _dumps(session.describe_lens(handle))
    scaled = {"done": False}
    real_scale = OpticUpdater.scale_system
    real_f2 = Paraxial.f2

    def scale_and_note(self, scale_factor):
        # the factor itself was fine: the pre-check passed and the guard behind
        # the scaling is what has to refuse this call
        assert math.isfinite(scale_factor) and scale_factor != 0.0
        real_scale(self, scale_factor)
        scaled["done"] = True

    def f2_after_the_scale(self):
        # the EFL of the scaled copy comes back non-finite, the lens's own does not
        if scaled["done"]:
            return be.array(float("inf"))
        return real_f2(self)

    monkeypatch.setattr(OpticUpdater, "scale_system", scale_and_note)
    monkeypatch.setattr(Paraxial, "f2", f2_after_the_scale)
    with pytest.raises(ValueError, match=r"^\[optic_refused\]") as info:
        session.scale_lens(handle, 30.0)
    assert "non-finite" in str(info.value)
    assert scaled["done"], "the scaling itself was never reached"
    assert _dumps(session.describe_lens(handle)) == before


# --- build_lens is fail-closed and returns the read-back table ---------------


def test_build_lens_returns_the_read_back_table(session):
    handle = session.new_lens()["handle"]
    result = session.build_lens(handle, ROWS, system=SYSTEM, object_distance=200.0)
    _dumps(result)
    table = result["readback"]["surfaces"]
    assert len(table) == len(ROWS) + 2
    assert table[0]["surface"] == "ObjectSurface"
    assert table[0]["thickness"] == 200.0
    assert table[-1]["index"] == len(ROWS) + 1
    assert result["changed"] == table[1:-1]
    assert [row["radius"] for row in table[1:-1]] == [row["radius"] for row in ROWS]
    assert [row["thickness"] for row in table[1:-1]] == [
        row["thickness"] for row in ROWS
    ]
    names = [row["material"] for row in table[1:-1]]
    assert names == ["N-BK7", "Air", "N-BK7", "Air"]
    assert result["readback"]["stop_index"] == 2
    assert [row["is_stop"] for row in table].count(True) == 1
    assert result["check"]["diagnostics"] == session.check_lens(handle)["diagnostics"]


def test_build_lens_replaces_what_was_there(built, session):
    result = session.build_lens(built, ROWS[:2])
    table = result["readback"]["surfaces"]
    assert len(table) == 4
    assert [row["index"] for row in table] == [0, 1, 2, 3]
    assert _stops(session._get(built)) == [2]


def test_a_bad_row_leaves_the_original_lens_unchanged(built, session):
    before = _dumps(session.describe_lens(built))
    cases = [
        ({"material": "N-BK77"}, "unknown_material"),
        ({"thickness": "Infinity"}, "out_of_range"),
        ({"radius": "Infinity", "conic": -0.5}, "bad_input"),
        ({"radius": "twenty"}, "bad_input"),
        ({"is_stop": "yes"}, "bad_input"),
    ]
    for change, code in cases:
        rows = [dict(row) for row in ROWS]
        rows[2].update(change)
        with pytest.raises(ValueError, match=rf"^\[{code}\]"):
            session.build_lens(built, rows, system=SYSTEM)
        assert _dumps(session.describe_lens(built)) == before
    for broken, code in (([{"radius": 30.0}], "bad_input"), ([], "out_of_range")):
        with pytest.raises(ValueError, match=rf"^\[{code}\]"):
            session.build_lens(built, broken)
        assert _dumps(session.describe_lens(built)) == before
    with pytest.raises(ValueError, match=r"^\[out_of_range\].*1 to 60"):
        session.build_lens(built, "not rows")
    assert _dumps(session.describe_lens(built)) == before

    rows = [dict(row) for row in ROWS]
    rows[0]["is_stop"] = True
    with pytest.raises(ValueError, match=r"^\[bad_input\] at most one row"):
        session.build_lens(built, rows)
    assert _dumps(session.describe_lens(built)) == before

    rows = [dict(row) for row in ROWS]
    rows[0]["index"] = 5
    with pytest.raises(ValueError, match=r"^\[bad_input\] surfaces\[0\] has unknown"):
        session.build_lens(built, rows)
    assert _dumps(session.describe_lens(built)) == before


def test_a_failure_inside_optiland_leaves_the_lens_unchanged(built, session):
    before = _dumps(session.describe_lens(built))
    with pytest.raises(ValueError, match=r"^\[optic_refused\]"):
        session.build_lens(built, ROWS, system={**SYSTEM, "primary_index": 9})
    assert _dumps(session.describe_lens(built)) == before
    with pytest.raises(ValueError, match=r"^\[bad_input\] system has unknown keys"):
        session.build_lens(built, ROWS, system={**SYSTEM, "colour": "blue"})
    assert _dumps(session.describe_lens(built)) == before
    with pytest.raises(ValueError, match=r"^\[bad_input\] system must give"):
        session.build_lens(built, ROWS, system={"aperture_type": "EPD"})
    assert _dumps(session.describe_lens(built)) == before


def test_build_lens_keeps_system_and_reads_back_system(built, session):
    """build_lens without system keeps it; with system it reads it back."""
    describe = session.describe_lens(built)
    system_keys = ("aperture", "fields", "wavelengths")
    before_system = {key: _dumps(describe[key]) for key in system_keys}
    rows = [dict(ROWS[0], thickness=4.5), *ROWS[1:]]
    result = session.build_lens(built, rows)
    _dumps(result)
    describe = session.describe_lens(built)
    assert {key: _dumps(describe[key]) for key in system_keys} == before_system

    # a previous -Infinity object thickness must not block the rebuild
    lens = session._get(built)
    lens.surfaces[0].thickness = float("-inf")
    lens.surfaces[0].geometry.cs.z = be.array(float("inf"))
    result = session.build_lens(
        built, [dict(ROWS[0], radius=29.0), *ROWS[1:]], object_distance="Infinity"
    )
    assert result["readback"]["surfaces"][0]["thickness"] == "Infinity"

    # with system given, readback carries the re-read system
    result = session.build_lens(
        built,
        [dict(ROWS[0], radius=28.0), *ROWS[1:]],
        system={**SYSTEM, "aperture_value": 6.0},
    )
    _dumps(result)
    system = result["readback"]["system"]
    assert system["aperture"] == {"type": "EPD", "value": 6.0}
    assert [field["y"] for field in system["fields"]] == SYSTEM["fields"]
    assert [wave["um"] for wave in system["wavelengths"]] == SYSTEM["wavelengths"]
    assert [wave["primary"] for wave in system["wavelengths"]] == [False, True, False]


def test_build_lens_mixed_no_effect(built, session):
    """build_lens refuses only when surfaces and system both change nothing."""
    stop = _stops(session._get(built))[0]
    # the surfaces stay, the system changes: the call applies
    result = session.build_lens(built, ROWS, system={**SYSTEM, "aperture_value": 6.0})
    _dumps(result)
    assert result["readback"]["stop_index"] == stop
    # the surfaces change, the system stays: the call applies
    rows = [dict(ROWS[0], thickness=4.5), *ROWS[1:]]
    result = session.build_lens(built, rows, system={**SYSTEM, "aperture_value": 6.0})
    assert result["readback"]["surfaces"][1]["thickness"] == 4.5
    # both stay: refused
    before = _dumps(session.describe_lens(built))
    with pytest.raises(ValueError, match=r"^\[no_effect\]"):
        session.build_lens(built, rows, system={**SYSTEM, "aperture_value": 6.0})
    assert _dumps(session.describe_lens(built)) == before


def test_insert_and_build_keep_nonzero_conic(session):
    """A non-zero conic survives insert_surface and build_lens."""
    handle = session.new_lens()["handle"]
    result = session.insert_surface(handle, 1, 30.0, 4.0, "N-BK7", conic=-0.4)
    _dumps(result)
    assert result["changed"]["conic"] == -0.4
    assert result["readback"]["surfaces"][1]["conic"] == -0.4
    rows = [
        {"radius": 25.0, "thickness": 3.0, "material": "N-BK7", "conic": 0.25},
        {
            "radius": -60.0,
            "thickness": 5.0,
            "material": "air",
            "conic": -1.0,
            "is_stop": True,
        },
    ]
    result = session.build_lens(handle, rows, system=SYSTEM)
    _dumps(result)
    assert [row["conic"] for row in result["changed"]] == [0.25, -1.0]
    assert [row["conic"] for row in result["readback"]["surfaces"][1:-1]] == [
        0.25,
        -1.0,
    ]


# --- a write that changes nothing --------------------------------------------


def test_a_write_that_changes_nothing_is_refused(built, session):
    stop = _stops(session._get(built))[0]
    for call in (
        lambda: session.set_surface(built, 1, radius=ROWS[0]["radius"]),
        lambda: session.set_surface(built, 1, thickness=ROWS[0]["thickness"]),
        lambda: session.set_surface(built, 1, material="N-BK7"),
        lambda: session.set_surface(built, 1, conic=0.0),
        lambda: session.set_surface(built, stop, is_stop=True),
        lambda: session.set_surface(built, 1, is_stop=False),
        lambda: session.build_lens(built, ROWS),
    ):
        with pytest.raises(ValueError, match=r"^\[no_effect\]"):
            call()
    assert _stops(session._get(built)) == [stop]


def test_image_solve_reports_the_move_instead_of_refusing(built, session):
    first = session.image_solve(built)
    _dumps(first)
    changed = first["changed"]
    assert changed["last_thickness_mm"] > 0
    moved = changed["last_thickness_mm"] - changed["last_thickness_before_mm"]
    assert_allclose(changed["delta_mm"], moved)
    again = session.image_solve(built)
    assert abs(again["changed"]["delta_mm"]) < 1e-9
    gap = again["readback"]["surfaces"][-2]["thickness"]
    assert gap == again["changed"]["last_thickness_mm"]


def test_edit_runs_update_paraxial(built, session, monkeypatch):
    """An edit updates the semi-apertures, or says why it could not."""
    calls = []
    real = OpticUpdater.update_paraxial

    def spy(self):
        calls.append(self)
        return real(self)

    monkeypatch.setattr(OpticUpdater, "update_paraxial", spy)
    lens = session._get(built)
    before = [
        None if surface.semi_aperture is None else float(surface.semi_aperture)
        for surface in lens.surfaces
    ]
    result = session.set_surface(built, 1, radius=24.0)
    _dumps(result)
    assert calls, "the edit did not run update_paraxial"
    assert not any("update_paraxial failed" in w for w in result["warnings"])
    after = [
        None if surface.semi_aperture is None else float(surface.semi_aperture)
        for surface in session._get(built).surfaces
    ]
    assert all(value is not None for value in before + after)
    # the semi-apertures downstream of the changed radius must have moved
    assert any(abs(a - b) > 1e-9 for a, b in zip(after[2:], before[2:], strict=True))

    def boom(self):
        raise RuntimeError("no paraxial rays")

    monkeypatch.setattr(OpticUpdater, "update_paraxial", boom)
    result = session.set_surface(built, 1, thickness=2.0)
    assert any(
        "update_paraxial failed" in warning and "no paraxial rays" in warning
        for warning in result["warnings"]
    )


def test_image_solve_refuses_afocal(session):
    """An afocal lens has no paraxial focus to move the image surface to."""
    handle = session.new_lens()["handle"]
    afocal = [
        {"radius": "Infinity", "thickness": 2.0, "material": "air", "is_stop": True}
    ]
    session.build_lens(handle, afocal, system=SYSTEM)
    assert _stops(session._get(handle)) == [1]
    before = _dumps(session.describe_lens(handle))
    with pytest.raises(ValueError, match=r"^\[optic_refused\]"):
        session.image_solve(handle)
    assert _dumps(session.describe_lens(handle)) == before


def test_image_solve_refusals(session):
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError, match=r"^\[bad_input\] image_solve needs at least"):
        session.image_solve(handle)
    session.insert_surface(handle, 1, 25.0, 2.0, "N-BK7")
    with pytest.raises(ValueError, match=r"^\[optic_refused\] .*stop"):
        session.image_solve(handle)
    session.set_surface(handle, 1, is_stop=True)
    session.set_system(handle, **SYSTEM)
    _dumps(session.image_solve(handle))


# --- input bounds ------------------------------------------------------------


def test_infinite_values_are_taken_where_optiland_takes_them(session):
    handle = session.new_lens()["handle"]
    result = session.set_surface(handle, 0, thickness=250.0)
    assert result["readback"]["surfaces"][0]["thickness"] == 250.0
    # A thickness of -Infinity puts the object surface at +z, a chain folded off
    # +z where Optiland will not rebuild positions: that reaches us as a refusal.
    # No tool makes one any more; a .json file can still bring it in.
    session._get(handle).updater.set_thickness(float("-inf"), 0)
    folded = _dumps(session.describe_lens(handle))
    assert session._get(handle).surfaces[0].thickness == float("-inf")
    with pytest.raises(ValueError, match=r"^\[optic_refused\] could not insert"):
        session.insert_surface(handle, 1, 20.0, 2.0, "air")
    assert _dumps(session.describe_lens(handle)) == folded
    result = session.set_surface(handle, 0, thickness="Infinity")
    assert result["readback"]["surfaces"][0]["thickness"] == "Infinity"
    result = session.insert_surface(handle, 1, "-Infinity", 2.0, "air")
    # A plane holds no signed infinity, so it reads back unsigned.
    assert result["changed"]["radius"] == "Infinity"
    assert result["changed"]["geometry"] == "Plane"
    result = session.build_lens(handle, [dict(ROWS[0], radius="Infinity")])
    assert result["changed"][0]["radius"] == "Infinity"


def test_length_refuses_bool(session, built):
    """True/False are not lengths: they would coerce to 1.0/0.0 mm."""
    before = _dumps(session.describe_lens(built))
    cases = [
        lambda: session.set_surface(built, 1, radius=True),
        lambda: session.set_surface(built, 1, thickness=False),
        lambda: session.insert_surface(built, 2, 20.0, True, "air"),
        lambda: session.build_lens(built, ROWS, object_distance=False),
    ]
    for call in cases:
        with pytest.raises(ValueError, match=r"^\[bad_input\]") as info:
            call()
        assert "must be a number" in str(info.value)
        assert "True" in str(info.value) or "False" in str(info.value)
    assert _dumps(session.describe_lens(built)) == before


def test_number_refuses_bool(session, built):
    """True/False are not numbers: they would coerce to 1.0 or 0.0.

    Every number a tool takes goes through the same check, so a bool is refused
    wherever a length is: the conic, the aperture, a field, a weight and the
    target EFL all read "must be a number", not a silent 1.0.
    """
    before = _dumps(session.describe_lens(built))
    cases = [
        lambda: session.set_system(built, **{**SYSTEM, "aperture_value": True}),
        lambda: session.set_system(built, **{**SYSTEM, "fields": [0.0, True]}),
        lambda: session.set_system(built, **{**SYSTEM, "field_weights": [1.0, True]}),
        lambda: session.set_system(
            built,
            **{**SYSTEM, "wavelengths": [0.55], "primary_index": 0,
               "wavelength_weights": [True]},
        ),
        lambda: session.set_system(built, **{**SYSTEM, "vignetting": [[True, 0.0], [0.0, 0.0]]}),
        lambda: session.set_surface(built, 1, conic=True),
        lambda: session.insert_surface(built, 2, 20.0, 2.0, "air", conic=False),
        lambda: session.build_lens(built, [dict(ROWS[0], conic=True), *ROWS[1:]]),
        lambda: session.scale_lens(built, True),
    ]
    for call in cases:
        with pytest.raises(ValueError, match=r"^\[bad_input\]") as info:
            call()
        assert "must be a number" in str(info.value)
        assert "True" in str(info.value) or "False" in str(info.value)
    assert _dumps(session.describe_lens(built)) == before


def test_finish_edit_failure_leaves_handle_unchanged(built, session, monkeypatch):
    """A failing read-back or check refuses; the handle keeps the old lens."""
    before = _dumps(session.describe_lens(built))

    def boom(self, handle):
        raise RuntimeError("check exploded")

    monkeypatch.setattr(DesignSession, "check_lens", boom)
    with pytest.raises(ValueError, match=r"^\[optic_refused\]") as info:
        session.set_surface(built, 1, thickness=2.0)
    assert "check exploded" in str(info.value)
    assert _dumps(session.describe_lens(built)) == before
    assert float(session._get(built).surfaces[1].thickness) == ROWS[0]["thickness"]


def test_set_surface_failure_midway_leaves_handle_unchanged(built, session):
    """A refusal inside Optiland after one field applied leaves nothing behind."""
    # Fold the chain off +z the way a "-Infinity" object distance does: the
    # radius applies on the copy, the thickness that follows is refused.
    lens = session._get(built)
    lens.surfaces[0].thickness = float("-inf")
    lens.surfaces[0].geometry.cs.z = be.array(float("inf"))
    before = _dumps(session.describe_lens(built))
    with pytest.raises(
        ValueError, match=r"^\[optic_refused\] could not change surface"
    ):
        session.set_surface(built, 1, radius=24.0, thickness=2.0)
    assert _dumps(session.describe_lens(built)) == before


def test_every_edit_tool_warns_stop_on_surface_one(session):
    """Every tool that changes a lens warns when the stop sits on surface 1."""
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.set_system(handle, "EPD", 8.0, "angle", [0.0, 7.0], [0.55], 0)
    moved = session.set_surface(handle, 1, is_stop=True)
    assert moved["readback"]["stop_index"] == 1
    assert any("design rule" in w for w in moved["warnings"]), "set_surface"

    result = session.image_solve(handle)
    assert result["readback"]["stop_index"] == 1
    assert any("design rule" in w for w in result["warnings"]), "image_solve"

    result = session.scale_lens(handle, 40.0)
    assert result["readback"]["stop_index"] == 1
    assert any("design rule" in w for w in result["warnings"]), "scale_lens"

    result = session.insert_surface(handle, 3, 20.0, 1.0, "air")
    assert result["readback"]["stop_index"] == 1
    assert any("design rule" in w for w in result["warnings"]), "insert_surface"

    fresh = session.new_lens()["handle"]
    result = session.build_lens(
        fresh,
        [
            {"radius": 30.0, "thickness": 4.0, "material": "N-BK7", "is_stop": True},
            {"radius": -50.0, "thickness": 5.0, "material": "air"},
        ],
        system=SYSTEM,
    )
    assert result["readback"]["stop_index"] == 1
    assert any("design rule" in w for w in result["warnings"]), "build_lens"


def test_more_rows_than_the_bound_allows_is_refused(built, session):
    before = _dumps(session.describe_lens(built))
    rows = [dict(row) for row in ROWS] * 16  # 64 rows, above the bound of 60
    with pytest.raises(ValueError, match=r"^\[out_of_range\].*1 to 60"):
        session.build_lens(built, rows)
    assert _dumps(session.describe_lens(built)) == before


@pytest.mark.parametrize(("tool", "args", "kwargs", "code", "match"), BOUND_CASES)
def test_bounds_are_refused_and_leave_the_lens_unchanged(
    session, built, tool, args, kwargs, code, match
):
    before = _dumps(session.describe_lens(built))
    with pytest.raises(ValueError, match=rf"^\[{code}\].*{match}") as info:
        getattr(session, tool)(built, *args, **kwargs)
    assert str(info.value).startswith(f"[{code}]")
    assert _dumps(session.describe_lens(built)) == before


# --- strict JSON and backend independence ------------------------------------


def _script(session):
    """Run six tools that edit surfaces on a fresh lens; return the results as JSON."""
    handle = session.new_lens()["handle"]
    results = [
        session.build_lens(handle, ROWS, system=SYSTEM, object_distance=200.0),
        session.insert_surface(handle, 2, 15.0, 1.0, "air"),
        session.set_surface(handle, 4, thickness=2.5),
        session.remove_surface(handle, 2),
        session.image_solve(handle),
        session.scale_lens(handle, 40.0),
    ]
    return [_dumps(result) for result in results]


@pytest.mark.parametrize("backend", be.list_available_backends())
def test_every_result_is_strict_json_and_backend_agnostic(backend, tmp_path):
    be.set_backend("numpy")
    baseline = _script(DesignSession(tmp_path))
    be.set_backend(backend)
    try:
        assert be.get_backend() == backend
        assert _script(DesignSession(tmp_path)) == baseline
        assert be.get_backend() == backend
        session = DesignSession(tmp_path)
        handle = session.new_lens()["handle"]
        with pytest.raises(ValueError, match=r"^\[out_of_range\]"):
            session.insert_surface(handle, 1, 20.0, "Infinity", "air")
        assert be.get_backend() == backend
    finally:
        be.set_backend("numpy")


# --- registration and annotations --------------------------------------------


def test_design_server_lists_the_lens_edit_tools_with_edit_annotations(tmp_path):
    tools = asyncio.run(create_server(tmp_path).list_tools())
    assert (
        [tool.name for tool in tools]
        == UPSTREAM + ["status"] + SESSION_TOOLS + LENS_EDIT_TOOLS + ASSESS_TOOLS
        + LAYOUT_TOOLS + OPTIMIZE_AND_STORE_TOOLS + GLASS_TOOLS + TOLERANCE_TOOLS
        + THERMAL_TOOLS + VIEWER_LENS_TOOLS + VIEWER_OPEN_TOOLS
        + VIEWER_OPTIMIZER_TOOLS + ZOOM
        + GENERATOR_TOOLS
    )
    notes = {tool.name: tool.annotations for tool in tools}
    schemas = {tool.name: tool.input_schema for tool in tools}
    for name in LENS_EDIT_TOOLS:
        note = notes[name]
        assert (note.read_only_hint, note.destructive_hint) == (False, False)
        assert (note.idempotent_hint, note.open_world_hint) == (False, False)
    assert schemas["insert_surface"]["required"] == [
        "handle",
        "index",
        "radius",
        "thickness",
        "material",
    ]
    assert schemas["set_surface"]["required"] == ["handle", "index"]
    assert schemas["build_lens"]["required"] == ["handle", "surfaces"]
    assert schemas["image_solve"]["required"] == ["handle"]


def test_the_default_server_still_lists_exactly_the_five_upstream_tools(tmp_path):
    tools = asyncio.run(create_upstream_server(tmp_path).list_tools())
    assert [tool.name for tool in tools] == UPSTREAM
    assert all(tool.annotations.read_only_hint for tool in tools)


# --- non-finite and huge numbers, and two aperture types ----------------------


def test_scale_lens_refuses_a_nonfinite_f_number_after_scaling(session, monkeypatch):
    """The EFL stays finite and only the F/# does not: the guard has two halves."""
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.set_system(handle, "EPD", 8.0, "angle", [0.0, 7.0], [0.55], 0)
    before = _dumps(session.describe_lens(handle))
    scaled = {"done": False}
    real_scale = OpticUpdater.scale_system
    real_fno = Paraxial.FNO

    def scale_and_note(self, scale_factor):
        real_scale(self, scale_factor)
        scaled["done"] = True

    def fno_after_the_scale(self):
        if scaled["done"]:
            return be.array(float("inf"))
        return real_fno(self)

    monkeypatch.setattr(OpticUpdater, "scale_system", scale_and_note)
    monkeypatch.setattr(Paraxial, "FNO", fno_after_the_scale)
    with pytest.raises(ValueError, match=r"^\[optic_refused\]") as info:
        session.scale_lens(handle, 30.0)
    assert "non-finite" in str(info.value)
    assert scaled["done"], "the scaling itself was never reached"
    assert _dumps(session.describe_lens(handle)) == before


@pytest.mark.parametrize(
    ("aperture_type", "value", "read_type", "fno"),
    [
        ("float_by_stop_size", 3.0, "float_by_stop_size", None),
        ("paraxialImageFNO", 6.0, "imageFNO", 6.0),
        ("imageFNO", 6.0, "imageFNO", 6.0),
    ],
)
def test_set_system_takes_the_two_added_aperture_types(
    session, aperture_type, value, read_type, fno
):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    result = session.set_system(
        handle,
        aperture_type,
        value,
        "angle",
        [0.0, 10.0],
        [0.48, 0.55, 0.65],
        1,
    )
    _dumps(result)
    assert result["readback"]["aperture"] == {"type": read_type, "value": value}
    lens = session._get(handle)
    assert lens.aperture.ap_type == read_type
    assert float(lens.aperture.value) == value
    if fno is not None:
        assert_allclose(float(session.first_order(handle)["FNO"]), fno, rtol=1e-6)


_HUGE = 10**400  # an int no float can hold: float(_HUGE) raises OverflowError


@pytest.mark.parametrize(
    ("tool", "args", "kwargs", "name"),
    [
        ("insert_surface", (1, _HUGE, 2.0, "air"), {}, "radius"),
        ("set_surface", (1, None, _HUGE), {}, "thickness"),
        (
            "build_lens",
            ([dict(ROWS[0], radius=_HUGE), *ROWS[1:]],),
            {},
            "surfaces[0].radius",
        ),
        ("build_lens", (ROWS,), {"object_distance": _HUGE}, "object_distance"),
    ],
    ids=["insert-radius", "set-thickness", "row-radius", "object-distance"],
)
def test_a_huge_integer_length_is_out_of_range(
    session, built, tool, args, kwargs, name
):
    """An overflowing int is a coded out_of_range refusal, not an OverflowError."""
    before = _dumps(session.describe_lens(built))
    with pytest.raises(ValueError, match=r"^\[out_of_range\]") as info:
        getattr(session, tool)(built, *args, **kwargs)
    message = str(info.value)
    assert name in message
    assert "is too large to be a number." in message
    assert "10000000000" not in message
    assert _dumps(session.describe_lens(built)) == before
