"""The stored gaps of a lens follow its positions when it enters the session.

Older Optiland JSON files hold no thickness, and Optiland loads 0; a lens built
with ``z=`` stores 0 too. The mutations these catch are named in each test.
"""

from __future__ import annotations

import contextlib
import json
import math

import numpy as np
import pytest

pytest.importorskip("mcp")

import optiland.backend as be  # noqa: E402
from optiland import samples  # noqa: E402
from optiland.coordinate_system import CoordinateSystem  # noqa: E402
from optiland.fileio import load_optiland_file, save_optiland_file  # noqa: E402
from optiland.optic import Optic  # noqa: E402
from optiland.paraxial_path import (  # noqa: E402
    UnsupportedParaxialGeometryError,
    require_global_z_geometry,
)

from optivibe_optiland.design import links  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_folded_lens import _fold90  # noqa: E402
from test_get_viewer_lens import _ok, _wire, make  # noqa: E402, F401
from test_links import _absolute  # noqa: E402
from utils import assert_bits_equal  # noqa: E402

# The gaps after surfaces 2 and 6 of the Cooke triplet.
TRIPLET_GAPS = [6.00755, 42.20778]


def _value(number) -> float:
    return float(np.ravel(be.to_numpy(number))[0])


def _stored(lens) -> list[float]:
    return [_value(s.thickness) for s in lens.surfaces.surfaces[:-1]]


def _places(lens) -> list[float]:
    return [_value(s.geometry.cs.z) for s in lens.surfaces.surfaces]


def _gaps(lens) -> list[float]:
    z = _places(lens)
    return [z[k + 1] - z[k] for k in range(len(z) - 1)]


def _close(a, b, rel=1e-7) -> bool:
    return len(a) == len(b) and all(
        math.isclose(x, y, rel_tol=rel, abs_tol=1e-9) for x, y in zip(a, b)
    )


def _without_gaps(data: dict) -> dict:
    for surface in data["surface_group"]["surfaces"]:
        surface.pop("thickness", None)
    return data


def _read(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, data) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def _files(folder, lens, change=None) -> None:
    """``good.json`` as Optiland saves ``lens``; ``old.json`` without its gaps."""
    save_optiland_file(lens, str(folder / "good.json"))
    if change is not None:
        data = _read(folder / "good.json")
        change(data)
        _write(folder / "good.json", data)
    _write(folder / "old.json", _without_gaps(_read(folder / "good.json")))


def _cassegrain() -> Optic:
    """Two mirrors at normal incidence, so that the gap between them is negative."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=be.inf)
    add(index=1, thickness=100)
    add(
        index=2,
        radius=-400,
        thickness=-140,
        material="mirror",
        is_stop=True,
        conic=-1,
    )
    add(index=3, radius=-180, thickness=170, material="mirror")
    add(index=4)
    lens.set_aperture("EPD", 60)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.fields.add(y=0.1)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


# -- 1: the lens after load_lens ---------------------------------------------


@pytest.mark.usefixtures("numpy_entry")
def test_a_file_without_gaps_loads_with_them_and_traces_as_before(tmp_path):
    """Mutation: the call in load_lens left out."""
    _files(tmp_path, samples.CookeTriplet())
    session = DesignSession(tmp_path)
    good = session.load_lens(path="good.json")
    old = session.load_lens(path="old.json")
    file = load_optiland_file(str(tmp_path / "old.json"))
    assert _stored(file)[1:] == [0.0] * 6  # the file has the fault

    lens = session._lenses[old["handle"]]
    assert_bits_equal(lens.surfaces.positions, file.surfaces.positions)
    untouched = session._store(file)["handle"]
    assert session.first_order(old["handle"]) == session.first_order(untouched)
    assert old["warnings"] == good["warnings"]
    shown, wanted = (
        [
            float(row["thickness"])
            for row in session.describe_lens(r["handle"])["surface_group"]["surfaces"]
        ]
        for r in (old, good)
    )
    assert _close(shown, wanted)


@pytest.mark.usefixtures("numpy_entry")
def test_a_lens_built_from_positions_loads_with_its_gaps_at_z_0(tmp_path):
    """Mutation: the call in load_lens left out."""
    data = _absolute(10.0).to_dict()
    data["pickups"] = []
    (tmp_path / "old.json").write_text(json.dumps(data, default=float), "utf-8")
    gaps = [math.inf, 5.0, 3.0, 52.0]
    for surface, gap in zip(data["surface_group"]["surfaces"], gaps):
        surface["thickness"] = gap
    (tmp_path / "good.json").write_text(json.dumps(data, default=float), "utf-8")
    session = DesignSession(tmp_path)
    good = session.load_lens(path="good.json")
    old = session.load_lens(path="old.json")

    lens = session._lenses[old["handle"]]
    assert _stored(lens) == gaps
    assert _places(lens)[1] == 0.0
    assert old["warnings"] == good["warnings"]


# -- 2: the edits ------------------------------------------------------------


def _set_surface(value):
    return lambda s, h, last: s.set_surface(h, 2, thickness=value)


def _set_zoom(first, one, two):
    def edit(session, handle, last):
        return session.set_zoom(
            handle,
            [
                {"name": "a", "gaps": {first: one, str(last): 40.0}},
                {"name": "b", "gaps": {first: two, str(last): 41.0}},
            ],
        )

    return edit


def _optimize(session, handle, last):
    return session.optimize(
        handle,
        [{"type": "thickness", "surface": 2}],
        default_merit={"kind": "spot"},
        maxiter=40,
        max_seconds=60,
    )


def _insert(session, handle, last):
    return session.insert_surface(handle, 3, "Infinity", 1.5, "air")


def _remove(session, handle, last):
    return session.remove_surface(handle, 3)


def _scale(session, handle, last):
    return session.scale_lens(handle, 1.5 * session.first_order(handle)["EFL"])


EDITS = {
    "triplet-set_surface": (samples.CookeTriplet, _set_surface(6.1)),
    "triplet-insert_surface": (samples.CookeTriplet, _insert),
    "triplet-remove_surface": (samples.CookeTriplet, _remove),
    "triplet-scale_lens": (samples.CookeTriplet, _scale),
    "triplet-set_zoom": (samples.CookeTriplet, _set_zoom("2", 6.0, 5.0)),
    "triplet-optimize": (samples.CookeTriplet, _optimize),
    "mirrors-set_surface": (_cassegrain, _set_surface(-130.0)),
    "mirrors-insert_surface": (_cassegrain, _insert),
    "mirrors-remove_surface": (_cassegrain, _remove),
    "mirrors-scale_lens": (_cassegrain, _scale),
    "mirrors-set_zoom": (_cassegrain, _set_zoom("1", 100.0, 101.0)),
    "mirrors-optimize": (_cassegrain, _optimize),
}


@pytest.mark.usefixtures("numpy_entry")
@pytest.mark.parametrize("case", list(EDITS))
def test_an_edit_gives_the_gaps_of_the_file_with_them(tmp_path, case):
    """Mutation: the call in load_lens left out."""
    make_lens, edit = EDITS[case]
    _files(tmp_path, make_lens())
    found = {}
    for name in ("good", "old"):
        session = DesignSession(tmp_path)
        handle = session.load_lens(path=f"{name}.json")["handle"]
        # against the lens as built: both files went through the same function
        assert _close(_stored(session._lenses[handle]), _stored(make_lens()))
        answer = edit(session, handle, len(session._lenses[handle].surfaces) - 2)
        lens = session._lenses[answer.get("handle", handle)]
        found[name] = _gaps(lens), _stored(lens)
    gaps, stored = found["good"]
    assert _close(found["old"][0], gaps), found
    assert _close(found["old"][1], stored), found


# -- 3: surface 1 away from z = 0 --------------------------------------------


def _near_object() -> Optic:
    """A singlet built from positions, surface 1 at z = 10."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, z=-90.0)
    add(index=1, z=10.0, radius=50.0, material="N-BK7", is_stop=True)
    add(index=2, z=14.0, radius=-50.0)
    add(index=3, z=60.0)
    lens.set_aperture("EPD", 5.0)
    lens.fields.set_type("object_height")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def test_a_changed_gap_leaves_every_other_gap(set_test_backend):
    """Mutation: surface 1 is not moved to z = 0."""
    lens = _near_object()
    links.gaps_from_positions(lens)
    lens.updater.set_thickness(50.0, 2)
    assert _close(_gaps(lens), [100.0, 4.0, 50.0]), _gaps(lens)


@pytest.mark.usefixtures("numpy_entry")
def test_a_changed_gap_of_a_loaded_near_object_lens_leaves_the_others(tmp_path):
    """Mutation: surface 1 is not moved to z = 0."""
    save_optiland_file(_near_object(), str(tmp_path / "old.json"))
    session = DesignSession(tmp_path)
    handle = session.load_lens(path="old.json")["handle"]
    session.set_surface(handle, 2, thickness=50.0)
    gaps = _gaps(session._lenses[handle])
    assert _close(gaps, [100.0, 4.0, 50.0]), gaps


# -- 4: left alone -----------------------------------------------------------


def _zeroed(lens):
    for surface in lens.surfaces.surfaces:
        surface.thickness = 0.0
    return lens


def _folded():
    lens = _zeroed(_fold90())
    with pytest.raises(UnsupportedParaxialGeometryError):
        require_global_z_geometry(lens.surfaces, "the test")
    return lens


def _framed():
    lens = _zeroed(samples.CookeTriplet())
    lens.surfaces[3].geometry.cs.reference_cs = CoordinateSystem(z=1.0)
    require_global_z_geometry(lens.surfaces, "the test")
    return lens


def _with_z(value, index=3):
    lens = _zeroed(samples.CookeTriplet())
    lens.surfaces[index].geometry.cs.z = be.array(value)
    return lens


def _one_surface():
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    return lens


LEFT_ALONE = {
    "folded": _folded,
    "reference_cs": _framed,
    "nan_position": lambda: _with_z(float("nan")),
    "two_positions": lambda: _with_z([1.0, 2.0]),
    "nan_object": lambda: _with_z(float("nan"), 0),
    "inf_position": lambda: _with_z(float("inf")),
    "minus_inf_position": lambda: _with_z(float("-inf")),
    "inf_object": lambda: _with_z(float("inf"), 0),
    "one_surface": _one_surface,
    "no_surface": Optic,
}


@pytest.mark.parametrize("case", list(LEFT_ALONE))
def test_a_lens_that_cannot_be_measured_is_left_alone(set_test_backend, case):
    """Mutations: the guard of fewer than 2 surfaces, the check of the finite
    positions, the check of reference_cs, require_global_z_geometry, and the
    catch of a position that is no single number, each left out.
    """
    lens = LEFT_ALONE[case]()

    def state():
        return [
            (s.thickness, np.asarray(be.to_numpy(s.geometry.cs.z)).tobytes())
            for s in lens.surfaces.surfaces
        ]

    before = state()
    links.gaps_from_positions(lens)
    after = state()
    assert all(a is b for (a, _), (b, _) in zip(after, before, strict=True))
    assert [z for _, z in after] == [z for _, z in before]


# -- 5: a lens that agrees ---------------------------------------------------


@pytest.mark.parametrize("shift", [0.0, 10.0], ids=["at_zero", "moved"])
def test_a_lens_that_agrees_is_not_written(set_test_backend, shift):
    """Mutations: the comparison left out, or made exact; surface 1 moved also
    when no value was changed.
    """
    lens = samples.CookeTriplet()
    for surface in lens.surfaces.surfaces:
        surface.geometry.cs.z = surface.geometry.cs.z + shift
    if shift == 0.0:
        # a gap that the difference of the positions does not give bit for bit
        assert _gaps(lens)[3] != _stored(lens)[3] == 0.99997
    stored = [s.thickness for s in lens.surfaces.surfaces]
    places = _places(lens)
    links.gaps_from_positions(lens)
    assert all(
        s.thickness is value
        for s, value in zip(lens.surfaces.surfaces, stored, strict=True)
    )
    assert _places(lens) == places


def test_a_stored_value_that_is_no_single_number_is_written(set_test_backend):
    """Mutation: the stored value is not caught when it is no single number."""
    lens = samples.CookeTriplet()
    lens.surfaces[3].thickness = be.array([0.0, 0.0])
    links.gaps_from_positions(lens)
    assert type(lens.surfaces[3].thickness) is float
    assert math.isclose(lens.surfaces[3].thickness, 0.99997, rel_tol=1e-9)


def test_a_stale_stored_value_is_written(set_test_backend):
    """Mutation: the tolerance loosened to 1e-3."""
    lens = samples.CookeTriplet()
    lens.surfaces[3].thickness = 0.99998
    links.gaps_from_positions(lens)
    assert math.isclose(lens.surfaces[3].thickness, 0.99997, rel_tol=1e-9)


@contextlib.contextmanager
def _torch_32():
    """Torch with 32 bits, as Optiland's window can be set."""
    pytest.importorskip("torch")
    backend = be.get_backend()
    be.set_backend("torch")
    try:
        precision = be.get_precision()
        be.set_precision("float32")
        try:
            yield
        finally:
            be.set_precision(f"float{precision}")
    finally:
        be.set_backend(backend)


@pytest.mark.parametrize(
    "name", ["CookeTriplet", "HubbleTelescope", "NavarroWideAngleEye"]
)
def test_a_right_lens_in_32_bits_is_not_written(name):
    """Mutations: the tolerance does not grow with the position (abs_tol=1e-9);
    a stored 0 is written also where the gap is 0, as on a cemented surface.
    """
    with _torch_32():
        lens = getattr(samples, name)()
        stored = [s.thickness for s in lens.surfaces.surfaces]
        places = _places(lens)
        if name == "NavarroWideAngleEye":  # it has the cemented surface
            assert places[3] == places[4] and _value(stored[3]) == 0
        links.gaps_from_positions(lens)
        assert all(
            s.thickness is value
            for s, value in zip(lens.surfaces.surfaces, stored, strict=True)
        )
        assert _places(lens) == places


@pytest.mark.usefixtures("numpy_entry")
def test_a_zeroed_lens_in_32_bits_gets_its_gaps():
    """Mutation: the positions read without be.to_numpy (a tensor is no number,
    and the lens is left alone).
    """
    built = _stored(samples.CookeTriplet())
    with _torch_32():
        lens = _zeroed(samples.CookeTriplet())
        links.gaps_from_positions(lens)
        found = _stored(lens)
    assert found[0] == math.inf
    assert found[1:] == pytest.approx(built[1:], rel=0, abs=1e-5)


def test_a_file_made_in_32_bits_is_read_with_its_stored_values(tmp_path):
    """Mutation: the tolerance does not grow with the position (abs_tol=1e-9)."""
    with _torch_32():
        data = samples.CookeTriplet().to_dict()
        (tmp_path / "a.json").write_text(json.dumps(data, default=float), "utf-8")
    written = [
        float(s["thickness"])
        for s in _read(tmp_path / "a.json")["surface_group"]["surfaces"]
    ]
    before = be.get_backend()
    be.set_backend("numpy")
    try:
        session = DesignSession(tmp_path)
        lens = session._lenses[session.load_lens(path="a.json")["handle"]]
        assert _stored(lens) == written[:-1]
    finally:
        be.set_backend(before)


def _far(first, second, third):
    """Built from positions: the object at infinity, three surfaces, the image."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, z=-be.inf)
    for index, z in enumerate((first, second, third, 1e6 + 10.0), 1):
        add(index=index, z=z)
    return lens


@pytest.mark.parametrize(
    "positions, small, other",
    [
        ((1e6, 1e6 + 0.1, 1e6 + 5.0), 1, 2),
        ((0.0, 1e6, 1e6 + 0.1), 2, 3),
    ],
    ids=["surface_1_far", "surface_1_at_0"],
)
def test_a_missing_gap_that_is_small_against_its_position_is_written(
    set_test_backend, positions, small, other
):
    """Mutation: the tolerance also for a stored 0."""
    lens = _far(*positions)
    assert _stored(lens)[1:] == [0.0] * 3
    gaps = _gaps(lens)
    links.gaps_from_positions(lens)
    assert _stored(lens)[1:] == pytest.approx(gaps[1:], rel=0, abs=1e-9)
    lens.updater.set_thickness(20.0, other)
    assert _gaps(lens)[small] == pytest.approx(0.1, rel=0, abs=1e-9)


# -- 6: the other ways in ----------------------------------------------------


def _old_wire() -> dict:
    """The triplet as the window holds an old file: every stored value is 0."""
    data = _without_gaps(samples.CookeTriplet().to_dict())
    return _wire(Optic.from_dict(data))


def _pull(make, zoom_table=None):
    def answer(number, _viewer):
        reply = _ok(number, _old_wire())
        if zoom_table is not None:
            reply["zoom"] = zoom_table
        return reply

    session, _fake = make(answer)
    return session


def _window_table(first):
    return {"names": ["a", "b"], "surfaces": [2, 6], "gaps": [first, [5.0, 43.0]]}


@pytest.mark.usefixtures("numpy_entry")
@pytest.mark.parametrize("table", [None, TRIPLET_GAPS], ids=["plain", "table"])
def test_the_lens_of_the_window_comes_with_its_gaps(make, table):  # noqa: F811
    """Mutation: the call in _viewer_lens left out."""
    session = _pull(make, None if table is None else _window_table(table))
    result = session.get_viewer_lens()
    lens = session._lenses[result["handle"]]
    assert _close(_stored(lens), _stored(samples.CookeTriplet()))
    assert ("zoom" in result) == (table is not None)
    assert not [w for w in result["warnings"] if w.startswith("zoom_not_taken")]


@pytest.mark.usefixtures("numpy_entry")
def test_a_table_read_from_the_stored_zeros_is_refused(make):  # noqa: F811
    """Mutation: the call in _viewer_lens left out."""
    session = _pull(make, _window_table([0.0, 0.0]))
    with pytest.raises(ValueError, match=r"^\[viewer_failed\] "):
        session.get_viewer_lens()


@pytest.mark.usefixtures("numpy_entry")
def test_a_window_file_with_a_table_loads_as_a_zoom(tmp_path):
    """Mutation: the call in _table_zoom left out."""
    table = {
        "schema": 1,
        "fits": True,
        "names": ["a", "b"],
        "surfaces": [2, 6],
        "gaps": [TRIPLET_GAPS, [5.0, 43.0]],
        "active": 0,
    }

    def with_table(data):
        data["gui"] = {"schema": 1, "multi_configuration": table}

    _files(tmp_path, samples.CookeTriplet(), with_table)
    session = DesignSession(tmp_path)
    good = session.load_lens(path="good.json")
    old = session.load_lens(path="old.json")
    assert good["zoom_positions"] == old["zoom_positions"] == 2
    assert old["warnings"] == good["warnings"]
    assert _close(
        _stored(session._lenses[old["handle"]]),
        _stored(session._lenses[good["handle"]]),
    )


@pytest.mark.usefixtures("numpy_entry")
def test_a_zoom_file_with_a_stored_0_for_the_object_loads(tmp_path):
    """Mutations: the call in _keep_zoom left out (the object shows 0); the rule
    run before the zoom file is compared (the file is refused).
    """
    session = DesignSession(tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.set_zoom(
        handle,
        [
            {"name": "a", "gaps": {"2": 6.0, "6": 42.0}},
            {"name": "b", "gaps": {"2": 5.0, "6": 43.0}},
        ],
    )
    session.save_lens(handle, "zoom.json")
    data = _read(tmp_path / "zoom.json")
    for configuration in data["configurations"]:
        configuration["surface_group"]["surfaces"][0]["thickness"] = 0.0
    _write(tmp_path / "zoom.json", data)

    loaded = session.load_lens(path="zoom.json")
    rows = session.describe_lens(loaded["handle"])["surface_group"]["surfaces"]
    assert rows[0]["thickness"] == "Infinity"


@pytest.mark.usefixtures("numpy_entry")
def test_an_old_file_with_a_pickup_shows_the_object_at_infinity(tmp_path):
    """Mutation: the call in load_lens left out."""
    lens = samples.CookeTriplet()
    lens.pickups.add(1, "radius", 6, scale=-1)
    _files(tmp_path, lens)
    session = DesignSession(tmp_path)
    handle = session.load_lens(path="old.json")["handle"]
    rows = session.describe_lens(handle)["surface_group"]["surfaces"]
    assert rows[0]["thickness"] == "Infinity"


def _gap_pickup(lens):
    lens.pickups.add(1, "thickness", 5)


def _quick_focus(lens):
    lens.solves.add("quick_focus")


@pytest.mark.usefixtures("numpy_entry")
@pytest.mark.parametrize(
    "link", [_gap_pickup, _quick_focus], ids=["gap_pickup", "quick_focus"]
)
def test_an_old_file_with_a_link_on_a_gap_keeps_its_gaps(tmp_path, link):
    """Mutation: lens_without_links needs the stored thickness again (Optiland
    then loads the file: the pickup runs on zeros, the quick focus recurses).
    """
    built = samples.CookeTriplet()
    link(built)
    built.updater.update()
    _files(tmp_path, built)
    session = DesignSession(tmp_path)
    answer = session.load_lens(path="old.json")
    lens = session._lenses[answer["handle"]]
    assert any(w.startswith("links_fixed: ") for w in answer["warnings"])
    wanted = _gaps(built)
    assert _close(_gaps(lens), wanted), _gaps(lens)
    assert _close(_stored(lens), wanted), _stored(lens)

    session.set_surface(answer["handle"], 2, thickness=6.1)
    wanted[2] = 6.1
    lens = session._lenses[answer["handle"]]
    assert _close(_gaps(lens), wanted), _gaps(lens)


# -- 7: what reads the stored value ------------------------------------------


def _same(old, good, where="") -> None:
    """Numbers within 1e-9 relative, the rest equal; the run time aside."""
    if isinstance(good, dict):
        assert old.keys() == good.keys(), where
        for key in good:
            if key != "run_time_s":
                _same(old[key], good[key], f"{where}.{key}")
    elif isinstance(good, list):
        assert len(old) == len(good), where
        for index, (a, b) in enumerate(zip(old, good, strict=True)):
            _same(a, b, f"{where}[{index}]")
    elif isinstance(good, float):
        assert math.isclose(old, good, rel_tol=1e-9, abs_tol=1e-12), (where, old, good)
    else:
        assert old == good, where


@pytest.mark.usefixtures("numpy_entry")
def test_tolerance_and_verify_answer_as_on_the_file_with_gaps(tmp_path):
    """Mutation: the call in load_lens left out."""
    _files(tmp_path, samples.CookeTriplet())
    found = {}
    for name in ("good", "old"):
        session = DesignSession(tmp_path)
        handle = session.load_lens(path=f"{name}.json")["handle"]
        sensitivity = session.tolerance_sensitivity(
            handle,
            [{"type": "rms_spot_size", "Hx": 0, "Hy": 1}],
            [
                {"type": "thickness", "surface": 2, "limit": 0.05},
                {
                    "type": "element_decenter",
                    "first": 1,
                    "last": 2,
                    "axis": "y",
                    "limit": 0.05,
                },
            ],
            compensator="none",
        )
        found[name] = [sensitivity, session.verify_lens(handle)]
    _same(found["old"], found["good"])
