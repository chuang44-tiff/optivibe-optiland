"""A lens that comes in keeps its values, not its pickups and solves.

The mutations these catch are named in each test. The lens is three groups with
the stop behind the second, at image F/5.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

pytest.importorskip("mcp")

from optiland.fileio import load_optiland_file, save_optiland_file  # noqa: E402
from optiland.mcp.tools import LensSession  # noqa: E402
from optiland.optic import Optic  # noqa: E402

from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland._compat import json_safe  # noqa: E402
from optivibe_optiland.design import links  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from watchfake import FakeViewer  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

MARGINAL_HEIGHT = "MarginalRayHeightThicknessSolve"
CHIEF_HEIGHT = "ChiefRayHeightThicknessSolve"
MARGINAL_ANGLE = "MarginalRayAngleCurvatureSolve"
CHIEF_ANGLE = "ChiefRayAngleCurvatureSolve"


def _value(number) -> float:
    return float(np.ravel(np.asarray(number, dtype=float))[0])


def _base() -> Optic:
    """Surfaces 0 to 8, the stop on 5, the image on 8."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=np.inf)
    add(index=1, radius=80, thickness=4, material="N-BK7")
    add(index=2, radius=-400, thickness=5)
    add(index=3, radius=-40, thickness=2, material="N-BK7")
    add(index=4, radius=40, thickness=20)
    add(index=5, thickness=1, is_stop=True)
    add(index=6, radius=40, thickness=4, material="N-BK7")
    add(index=7, radius=-40, thickness=50)
    add(index=8)
    lens.set_aperture("imageFNO", 5.0)
    lens.fields.set_type("angle")
    for angle in (0, 3):
        lens.fields.add(y=angle)
    lens.wavelengths.add(0.5876, is_primary=True)
    return lens


def _linked(kind: str) -> Optic:
    """A lens with links, settled as Optiland holds it."""
    lens = _base()
    pickups, solves = lens.pickups, lens.solves
    if kind == "radius pickup":
        pickups.add(1, "radius", 6)
    elif kind == "gap pickup":
        pickups.add(2, "thickness", 4, scale=2.0)
    elif kind == "focus solve":
        solves.add("marginal_ray_height", 8, 0.0)
    elif kind == "gap pickup and focus solve":
        pickups.add(2, "thickness", 4, scale=2.0)
        solves.add("marginal_ray_height", 8, 0.0)
    elif kind == "two height solves":
        solves.add("marginal_ray_height", 4, 7.0)
        solves.add("marginal_ray_height", 8, 0.0)
    elif kind == "quick focus":
        solves.add("quick_focus")
    elif kind == "angle solve, pickup, focus":
        solves.add("marginal_ray_angle", 7, -0.08)
        pickups.add(1, "radius", 6, scale=1.1, offset=2.0)
        solves.add("marginal_ray_height", 8, 0.0)
    elif kind in ("finite object, focus solve", "finite object, solve on 1"):
        lens.updater.set_thickness(500.0, 0)
        lens.set_aperture("EPD", 8.0)
        if kind.endswith("on 1"):
            solves.add("marginal_ray_height", 1, 5.0)
        else:
            solves.add("marginal_ray_height", 8, 0.0)
    elif kind == "conic, chief height, glass":
        pickups.add(1, "conic", 6, offset=-0.5)
        solves.add("chief_ray_height", 7, 1.0)
        pickups.add(1, "surfaces.surfaces[i].material_post", 6)
    elif kind == "decenter, focus solve":
        lens.surfaces[3].geometry.cs.x = 0.1
        lens.surfaces[3].geometry.cs.y = 0.2
        solves.add("marginal_ray_height", 8, 0.0)
    elif kind == "no aperture":
        pickups.add(1, "radius", 6)
        lens.aperture = None
    lens.update()
    return lens


def _absolute(first: float) -> Optic:
    """A singlet placed by z, surface 1 at ``first``, with a radius pickup."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, z=-np.inf)
    add(index=1, z=first, radius=60.0, material="N-BK7")
    add(index=2, z=first + 5.0, radius=-60.0)
    add(index=3, z=first + 8.0, is_stop=True)
    add(index=4, z=first + 60.0)
    _system(lens)
    lens.pickups.add(1, "radius", 2, scale=-1.0)
    return lens


def _fold() -> Optic:
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, z=-np.inf)
    add(index=1, z=0.0, radius=60.0, material="N-BK7")
    add(index=2, z=5.0, radius=-60.0)
    add(index=3, z=8.0, is_stop=True)
    add(index=4, z=30.0, rx=math.pi / 4, material="mirror")
    add(index=5, z=30.0, y=27.0, rx=math.pi / 2)
    _system(lens)
    lens.pickups.add(1, "radius", 2, scale=-1.0)
    return lens


def _fold_about_y() -> Optic:
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, z=-np.inf)
    add(index=1, z=0.0, radius=60.0, material="N-BK7")
    add(index=2, z=5.0, radius=-60.0)
    add(index=3, z=8.0, is_stop=True)
    add(index=4, z=30.0, ry=math.pi / 4, material="mirror")
    add(index=5, z=30.0, x=27.0, ry=math.pi / 2)
    _system(lens)
    lens.pickups.add(1, "radius", 2, scale=-1.0)
    return lens


def _system(lens: Optic) -> None:
    lens.set_aperture("EPD", 8.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.fields.add(y=2)
    lens.wavelengths.add(0.5876, is_primary=True)


CASES = {
    kind: (lambda kind=kind: _linked(kind))
    for kind in (
        "radius pickup",
        "gap pickup",
        "focus solve",
        "gap pickup and focus solve",
        "two height solves",
        "quick focus",
        "angle solve, pickup, focus",
        "finite object, focus solve",
        "finite object, solve on 1",
        "conic, chief height, glass",
        "decenter, focus solve",
        "no aperture",
    )
}
CASES["absolute z, first at 10"] = lambda: _absolute(10.0)


@pytest.fixture
def session(tmp_path):
    made = DesignSession(tmp_path)
    yield made
    made.close()


def _rest(warns: list[str]) -> list[str]:
    """The warnings after the one for the aiming load_lens turns on."""
    assert warns[0] == ses._AIMING_ON
    return warns[1:]


def _write(tmp_path, data, name="x.json") -> str:
    (tmp_path / name).write_text(json.dumps(data, default=float), encoding="utf-8")
    return name


def _file(tmp_path, lens: Optic, name="x.json") -> str:
    save_optiland_file(lens, str(tmp_path / name))
    return name


def _positions(lens: Optic) -> list[float]:
    """z of every surface from surface 1, an infinite object left out."""
    first = _value(lens.surfaces[1].geometry.cs.z)
    values = [_value(s.geometry.cs.z) - first for s in lens.surfaces]
    return [v for v in values if math.isfinite(v)]


def _ray(lens: Optic) -> float:
    return _value(lens.trace_generic(0, 1, 0.3, 0.7, 0.5876).y)


def _state(lens: Optic) -> list[list[float]]:
    return [
        [_value(s.geometry.radius), _value(s.thickness), _value(s.geometry.cs.z)]
        for s in lens.surfaces
    ]


def _bare(lens: Optic) -> bool:
    return len(lens.pickups) == 0 and len(lens.solves) == 0


# -- the rebuilt lens ---------------------------------------------------------


@pytest.mark.parametrize("name", list(CASES))
def test_the_lens_keeps_its_values_without_its_links(session, tmp_path, name):
    """Red: gaps not set; gaps set one after another with set_thickness; z of
    surface 1 not taken off; a decenter treated like a tilt."""
    saved = CASES[name]()
    path = _file(tmp_path, saved)
    saved.ray_tracer.set_aiming("robust")  # what load_lens adds, for the rays

    answer = session.load_lens(path=path)
    lens = session._get(answer["handle"])

    assert set(answer) == {"handle", "num_surfaces", "warnings"}
    assert answer["num_surfaces"] == len(saved.surfaces)
    assert _rest(answer["warnings"])[0].startswith("links_fixed: ")
    assert _bare(lens)
    assert _value(lens.surfaces[1].geometry.cs.z) == 0.0
    z = [_value(s.geometry.cs.z) for s in lens.surfaces]
    for k, surface in enumerate(list(lens.surfaces)[:-1]):
        if math.isfinite(z[k]):
            assert _value(surface.thickness) == pytest.approx(z[k + 1] - z[k], abs=1e-9)
    np.testing.assert_allclose(_positions(lens), _positions(saved), atol=1e-9)
    if saved.aperture is not None:
        np.testing.assert_allclose(
            [_value(lens.paraxial.f2()), _ray(lens)],
            [_value(saved.paraxial.f2()), _ray(saved)],
            atol=1e-9,
        )

    image = _value(lens.surfaces[-1].geometry.cs.z)
    first = _value(lens.surfaces[0].geometry.cs.z)
    gap = _value(lens.surfaces[2].thickness)
    session.set_surface(answer["handle"], 2, thickness=gap + 1.0)
    lens = session._get(answer["handle"])

    assert _value(lens.surfaces[-1].geometry.cs.z) - image == pytest.approx(1.0)
    assert _value(lens.surfaces[0].geometry.cs.z) == first
    if saved.aperture is not None:
        session.image_solve(answer["handle"])


# -- the texts ----------------------------------------------------------------


def _pickup(kind, **more):
    return {
        "source_surface_idx": 1,
        "attr_type": kind,
        "target_surface_idx": 6,
        **more,
    }


def _solve(kind, **more):
    return {"type": kind, **more}


MATERIAL = "surfaces.surfaces[i].material_post"
TIMES = {"scale": 2.0, "offset": -0.5}
PICKUP_TEXTS = [
    (_pickup("radius"), "surface 6 copies the radius of surface 1"),
    (
        _pickup("radius", **TIMES),
        "surface 6 copies the radius of surface 1 times 2 plus -0.5",
    ),
    (
        _pickup("conic", scale=1, offset=-0.0),
        "surface 6 copies the conic of surface 1",
    ),
    (
        _pickup("conic", **TIMES),
        "surface 6 copies the conic of surface 1 times 2 plus -0.5",
    ),
    (_pickup("thickness"), "the gap after surface 6 copies the gap after surface 1"),
    (
        _pickup("thickness", **TIMES),
        "the gap after surface 6 copies the gap after surface 1 times 2 plus -0.5",
    ),
    (_pickup(MATERIAL), "surface 6 copies material_post of surface 1"),
    (
        _pickup(MATERIAL, **TIMES),
        "surface 6 copies material_post of surface 1 times 2 plus -0.5",
    ),
    (_pickup("surfaces.surfaces[i]."), "a pickup on surfaces.surfaces[i]."),
    (_pickup("name"), "a pickup on name"),
    (_pickup("name", **TIMES), "a pickup on name times 2 plus -0.5"),
    ({"attr_type": "radius", "source_surface_idx": 1}, "a pickup"),
    (_pickup("radius", scale="two"), "a pickup"),
    (_pickup("radius", offset=None), "a pickup"),
    (_pickup("radius", target_surface_idx=True), "a pickup"),
    (_pickup(""), "a pickup"),
    (_pickup(5), "a pickup"),
    (_pickup("radius", scale=10**400), "a pickup"),
    (_pickup("radius", target_surface_idx=10**400), "a pickup"),
    (None, "a pickup"),
]
SOLVE_TEXTS = [
    (
        _solve(MARGINAL_HEIGHT, surface_idx=8, height=-0.0),
        "the last gap holds the paraxial focus",
    ),
    (
        _solve(MARGINAL_HEIGHT, surface_idx=8, height=2.5),
        "the gap before surface 8 holds the marginal ray height 2.5 mm there",
    ),
    (
        _solve(MARGINAL_HEIGHT, surface_idx=4, height=-0.0),
        "the gap before surface 4 holds the marginal ray height 0 mm there",
    ),
    (
        _solve(CHIEF_HEIGHT, surface_idx=8, height=0.0),
        "the gap before surface 8 holds the chief ray height 0 mm there",
    ),
    (
        _solve(CHIEF_HEIGHT, surface_idx=1, height=1.5),
        "the gap before surface 1 holds the chief ray height 1.5 mm there",
    ),
    (
        _solve(CHIEF_HEIGHT, surface_idx=0, height=1.0),
        f"a solve of type {CHIEF_HEIGHT}",
    ),
    (
        _solve(MARGINAL_ANGLE, surface_idx=7, angle=-0.08),
        "the radius of surface 7 holds the marginal ray angle -0.08",
    ),
    (
        _solve(CHIEF_ANGLE, surface_idx=7, angle=-0.0),
        "the radius of surface 7 holds the chief ray angle 0",
    ),
    (_solve("QuickFocusSolve"), "the last gap holds the best focus"),
    (_solve("NewSolve"), "a solve of type NewSolve"),
    (_solve(MARGINAL_HEIGHT, surface_idx=8), "a solve"),
    (_solve(MARGINAL_ANGLE, surface_idx=8, angle="x"), "a solve"),
    (_solve(MARGINAL_HEIGHT, surface_idx=8, height=10**400), "a solve"),
    (_solve(CHIEF_ANGLE, surface_idx=8, angle=10**400), "a solve"),
    (_solve(""), "a solve"),
    (_solve(None), "a solve"),
    ({}, "a solve"),
]


def _with(pickups=(), solves=()):
    data = _base().to_dict()
    data["pickups"] = list(pickups)
    data["solves"] = {"solves": list(solves)}
    return data


@pytest.mark.parametrize(("entry", "text"), PICKUP_TEXTS)
def test_the_text_of_a_pickup(entry, text):
    """Red: each text swapped, left out, or scale and offset dropped."""
    assert links.lens_without_links(_with(pickups=[entry]))[1] == [text]


@pytest.mark.parametrize(("entry", "text"), SOLVE_TEXTS)
def test_the_text_of_a_solve(entry, text):
    assert links.lens_without_links(_with(solves=[entry]))[1] == [text]


def test_pickups_come_before_solves_and_the_dict_given_is_not_changed():
    data = _with(pickups=[_pickup("radius")], solves=[_solve("QuickFocusSolve")])
    before = json.dumps(data, default=float)

    _, texts = links.lens_without_links(data)

    assert texts == [
        "surface 6 copies the radius of surface 1",
        "the last gap holds the best focus",
    ]
    assert json.dumps(data, default=float) == before


@pytest.mark.parametrize(
    "data",
    [{}, {"pickups": [], "solves": {"solves": []}}, {"pickups": {}, "solves": []}, []],
)
def test_no_links(data):
    assert not links.has_links(data)


@pytest.mark.parametrize(
    "data", [{"pickups": [{}]}, {"solves": {"solves": [{}]}, "pickups": []}]
)
def test_links(data):
    assert links.has_links(data)


FIELDS = ("thickness", "x", "y", "z", "rx", "ry", "rz")


def _set_field(row: dict, field: str, value) -> None:
    """Write ``value`` as the thickness or a coordinate of a surface's row."""
    place = row if field == "thickness" else row["geometry"]["cs"]
    place[field] = value


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize(
    "value",
    [
        True,
        [True],
        np.array(True),
        np.bool_(True),
        "4",
        [4.0, 4.0],
        [],
        [[4.0]],
        np.zeros((1, 1)),
        None,
        10**400,
    ],
)
def test_a_value_that_is_not_one_real_number_raises(field, value):
    """Red: coordinates left as they are; bool asked before unwrapping."""
    data = _with(pickups=[_pickup("radius")])
    _set_field(data["surface_group"]["surfaces"][2], field, value)

    with pytest.raises(TypeError, match="not one real number"):
        links.lens_without_links(data)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize(
    "value", [4, [4.0], np.float64(4.0), np.array(4.0), np.array([4.0])]
)
def test_one_real_number_is_unwrapped(field, value):
    data = _with(pickups=[_pickup("radius")])
    _set_field(data["surface_group"]["surfaces"][-1], field, value)

    lens, _ = links.lens_without_links(data)

    last = lens.surfaces[-1]
    if field == "thickness":
        assert type(last.thickness) is float
        assert last.thickness == 4.0
    else:  # Optiland holds a coordinate as an array: of no dimension, from a number
        found = getattr(last.geometry.cs, field)
        assert np.ndim(found) == 0
        assert found == 4.0


@pytest.mark.parametrize(
    ("pickups", "solves", "texts"),
    [
        ([_pickup("name")], [1], ["a pickup on name"]),
        ([_pickup("name")], "x", ["a pickup on name"]),
        ([_pickup("name")], {"solves": "x"}, ["a pickup on name"]),
        ("x", {"solves": [_solve("NewSolve")]}, ["a solve of type NewSolve"]),
        (7, {"solves": [_solve("NewSolve")]}, ["a solve of type NewSolve"]),
    ],
)
def test_what_is_no_list_counts_as_no_link(pickups, solves, texts):
    """Red: the links read without the guards of has_links."""
    data = _base().to_dict()
    data["pickups"], data["solves"] = pickups, solves

    assert links.has_links(data)
    assert links.lens_without_links(data)[1] == texts


def test_ten_links_give_eight_texts_and_the_warning_is_first(
    session, tmp_path, monkeypatch
):
    """Red: the warning appended instead of put first; all ten listed."""
    pickups = [_pickup("radius", offset=float(n)) for n in range(10)]
    data = _linked("radius pickup").to_dict()
    data["pickups"] = [{**p, "scale": 1.0} for p in pickups]
    path = _write(tmp_path, data)
    monkeypatch.setattr(ses, "_loose_glass_warnings", lambda lens: ["other"])

    warns = _rest(session.load_lens(path=path)["warnings"])

    one = "surface 6 copies the radius of surface 1"
    listed = "; ".join([one] + [f"{one} plus {n}" for n in range(1, 8)])
    assert warns == [
        f"links_fixed: {listed}; and 2 more. These links are taken off here and "
        "every value stays as it is in the file, so a later edit or optimize does "
        "not move the linked values along. The file is unchanged; save under "
        "another name to keep its links. Tell the user.",
        "other",
    ]


def test_eight_links_give_no_more(session, tmp_path):
    data = _linked("radius pickup").to_dict()
    data["pickups"] = data["pickups"] * 8
    path = _write(tmp_path, data)

    warning = _rest(session.load_lens(path=path)["warnings"])[0]

    assert " more." not in warning
    assert warning.count("copies the radius") == 8


# -- the formats Optiland reads with links, and a sample ----------------------


def _zmx_with_a_pickup(session, tmp_path) -> str:
    """A .zmx from our save_lens whose surface 6 picks up the radius of 1."""
    handle = session._store(_base())["handle"]
    session.save_lens(handle, "plain.zmx")
    raw = (tmp_path / "plain.zmx").read_bytes()
    coding = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8"
    parts = raw.decode(coding).split("SURF 6")
    assert len(parts) == 2
    lines = parts[1].split("\n")
    at = next(i for i, line in enumerate(lines) if line.lstrip().startswith("CURV"))
    indent = lines[at][: len(lines[at]) - len(lines[at].lstrip())]
    end = "\r" if lines[at].endswith("\r") else ""
    lines[at] = f"{indent}CURV {1 / 80:.12f} 4 1 1 0{end}"
    text = parts[0] + "SURF 6" + "\n".join(lines)
    (tmp_path / "linked.zmx").write_bytes(text.encode(coding))
    return "linked.zmx"


def test_a_zmx_with_a_pickup_comes_in_without_it(session, tmp_path):
    """Red: only .json handled."""
    path = _zmx_with_a_pickup(session, tmp_path)

    answer = session.load_lens(path=path)

    assert _bare(session._get(answer["handle"]))
    assert set(answer) == {"handle", "num_surfaces", "warnings"}
    assert _rest(answer["warnings"])[0].startswith(
        "links_fixed: surface 6 copies the radius of surface 1. These links"
    )


def test_a_lens_that_cannot_be_rebuilt_is_refused_and_not_kept(
    session, tmp_path, monkeypatch
):
    """Red: the handle kept."""
    path = _zmx_with_a_pickup(session, tmp_path)
    before = list(session._lenses)

    def broken(data):
        raise RuntimeError("boom")

    monkeypatch.setattr(ses.links, "lens_without_links", broken)

    with pytest.raises(ValueError, match=r"^\[optic_refused\] the links of this") as e:
        session.load_lens(path=path)

    assert "the links of this lens could not be taken off: boom" in str(e.value)
    assert list(session._lenses) == before


def test_a_sample_with_links_comes_in_without_them(session, monkeypatch):
    """Red: the links taken off files only."""
    monkeypatch.setattr(
        ses.samples, "CookeTriplet", lambda: _linked("radius pickup")
    )

    answer = session.load_lens(sample="CookeTriplet")

    assert _bare(session._get(answer["handle"]))
    assert _rest(answer["warnings"])[0] == (
        "links_fixed: surface 6 copies the radius of surface 1. These links are "
        "taken off here and every value stays as it is in the sample, so a later "
        "edit or optimize does not move the linked values along. The sample itself "
        "keeps its links. Tell the user."
    )
    assert not session._linked_files


# -- the file's values stand --------------------------------------------------


def test_a_solve_that_disagrees_leaves_the_files_values(session, tmp_path):
    """Red: the lens built with its solves."""
    data = _linked("focus solve").to_dict()
    data["surface_group"]["surfaces"][1]["geometry"]["radius"] = 70.0
    path = _write(tmp_path, data)
    image = _value(data["surface_group"]["surfaces"][-1]["geometry"]["cs"]["z"])

    lens = session._get(session.load_lens(path=path)["handle"])
    lens.updater.update()

    assert _value(lens.surfaces[-1].geometry.cs.z) == pytest.approx(image, abs=1e-12)
    assert _value(lens.surfaces[1].geometry.radius) == 70.0


def _with_reference() -> dict:
    """A lens with a radius pickup whose surface 3 hangs on a reference_cs."""
    data = _linked("radius pickup").to_dict()
    surfaces = data["surface_group"]["surfaces"]
    cs = surfaces[3]["geometry"]["cs"]
    cs["reference_cs"] = {
        "x": 0.0,
        "y": 0.0,
        "z": 2.0,
        "rx": 0.0,
        "ry": 0.0,
        "rz": 0.0,
        "reference_cs": None,
    }
    surfaces[7]["thickness"] = 33.0
    return data


@pytest.mark.parametrize(
    "make",
    [lambda: _fold().to_dict(), lambda: _fold_about_y().to_dict(), _with_reference],
    ids=["fold", "fold about y", "reference_cs"],
)
def test_a_folded_or_referenced_lens_keeps_every_stored_value(
    session, tmp_path, make
):
    """Red: the gaps set here too."""
    path = _write(tmp_path, make())
    raw = json.loads((tmp_path / path).read_text())["surface_group"]["surfaces"]

    lens = session._get(session.load_lens(path=path)["handle"])

    assert _bare(lens)
    for surface, row in zip(lens.surfaces, raw, strict=True):
        assert _value(surface.thickness) == _value(row["thickness"])
        assert _value(surface.geometry.cs.z) == _value(row["geometry"]["cs"]["z"])
        assert _value(surface.geometry.cs.x) == _value(row["geometry"]["cs"]["x"])
        assert _value(surface.geometry.cs.y) == _value(row["geometry"]["cs"]["y"])


# -- the window's lens --------------------------------------------------------


def test_the_windows_lens_comes_in_without_links(tmp_path, monkeypatch):
    """Red: the dict taken before json_restore; links kept; the file's words; the
    warning appended."""
    monkeypatch.setattr(ses, "_loose_glass_warnings", lambda lens: ["other"])
    source = _linked("gap pickup and focus solve")
    wire = json.loads(json.dumps(json_safe(source.to_dict()), allow_nan=False))
    text = json.dumps(wire)
    assert '"Infinity"' in text and '"-Infinity"' in text

    def answer(viewer, event):
        if event.get("event") == "request":
            viewer.send(
                {
                    "cmd": "reply",
                    "id": event["id"],
                    "ok": True,
                    "optic": wire,
                    "source": "edited",
                    "kept_left": 0,
                }
            )

    viewer = FakeViewer(tmp_path, on_event=answer)
    session = DesignSession(tmp_path)
    try:
        result = session.get_viewer_lens()
    finally:
        session.close()
        viewer.close()
    lens = session._get(result["handle"])

    assert _bare(lens)
    np.testing.assert_allclose(_positions(lens), _positions(source), atol=1e-9)
    assert result["warnings"][1:] == ["other"]
    assert result["warnings"][0] == (
        "links_fixed: the gap after surface 4 copies the gap after surface 2 times "
        "2; the last gap holds the paraxial focus. These links are taken off here "
        "and every value stays as it is in the window, so a later edit or optimize "
        "does not move the linked values along. The window keeps its links. Tell "
        "the user."
    )


def _pull(tmp_path, source: Optic, table: dict):
    """The session and its answer for ``source`` in a window that holds ``table``."""
    wire = json.loads(json.dumps(json_safe(source.to_dict()), allow_nan=False))

    def answer(viewer, event):
        if event.get("event") == "request":
            viewer.send(
                {
                    "cmd": "reply",
                    "id": event["id"],
                    "ok": True,
                    "optic": wire,
                    "zoom": table,
                    "source": "edited",
                    "kept_left": 0,
                }
            )

    viewer = FakeViewer(tmp_path, on_event=answer)
    session = DesignSession(tmp_path)
    try:
        return session, session.get_viewer_lens()
    finally:
        session.close()
        viewer.close()


def _table(surface_gaps: dict[int, tuple[float, float]]) -> dict:
    """A window's table of two positions, from each surface's two gaps."""
    return {
        "names": ["wide", "tele"],
        "surfaces": list(surface_gaps),
        "gaps": [list(row) for row in zip(*surface_gaps.values(), strict=True)],
    }


FIXED_IN_WINDOW = (
    "links_fixed: {text}. These links are taken off here and every value stays as "
    "it is in the window, so a later edit or optimize does not move the linked "
    "values along. {kept} Tell the user."
)


def test_a_table_of_a_linked_lens_makes_a_zoom(tmp_path):
    """Red: the sentence of the other positions left out."""
    source = _linked("radius pickup")
    table = _table({2: (5.0, 8.0), 4: (20.0, 17.0)})

    session, result = _pull(tmp_path, source, table)
    handle = result["handle"]

    assert result["warnings"][0] == FIXED_IN_WINDOW.format(
        text="surface 6 copies the radius of surface 1",
        kept="The window keeps its links; the other positions here differ from "
        "the first in the gaps of the table only.",
    )
    assert [row["gaps"] for row in result["zoom"]] == [
        {"2": 5.0, "4": 20.0},
        {"2": 8.0, "4": 17.0},
    ]
    for position in (0, 1):
        lens, _ = session._position(handle, position)
        assert _bare(lens)
        assert _value(lens.surfaces[6].geometry.radius) == 80.0


def _height_solve() -> Optic:
    """A height solve on the moving gap after surface 4, its stored value stale."""
    lens = _base()
    lens.solves.add("marginal_ray_height", 5, 8.0)
    lens.update()
    return lens


def test_a_first_row_of_the_stated_gap_takes_the_rebuilt_one(tmp_path):
    """Red: the first row asked of the rebuilt lens alone; the stale gap kept."""
    source = _height_solve()
    z = [_value(s.geometry.cs.z) for s in source.surfaces]
    held = z[5] - z[4]
    assert _value(source.surfaces[4].thickness) == 20.0
    assert abs(held - 20.0) > 1.0

    session, result = _pull(tmp_path, source, _table({4: (20.0, 25.0)}))

    assert result["handle"] in session._zooms
    assert result["zoom"][0]["gaps"]["4"] == pytest.approx(held, abs=1e-9)
    assert result["zoom"][1]["gaps"]["4"] == 25.0
    lens = session._get(result["handle"])
    assert _value(lens.surfaces[4].thickness) == pytest.approx(held, abs=1e-9)


def test_a_first_row_of_the_rebuilt_gap_is_taken(tmp_path):
    """Red: with links only the stated thickness asked."""
    source = _height_solve()
    held = _value(source.surfaces[5].geometry.cs.z) - _value(
        source.surfaces[4].geometry.cs.z
    )

    session, result = _pull(tmp_path, source, _table({4: (held, 25.0)}))

    assert result["handle"] in session._zooms
    assert result["zoom"][0]["gaps"]["4"] == pytest.approx(held, abs=1e-9)
    lens = session._get(result["handle"])
    assert _value(lens.surfaces[4].thickness) == pytest.approx(held, abs=1e-9)


@pytest.mark.parametrize("z", ["NaN", "Infinity"])
def test_a_rebuilt_gap_that_is_not_finite_is_refused(tmp_path, z):
    """Red: the stated thickness taken for a rebuilt gap that is no number."""
    source = _linked("radius pickup")
    wire = json.loads(json.dumps(json_safe(source.to_dict()), allow_nan=False))
    rows = wire["surface_group"]["surfaces"]
    rows[5]["geometry"]["cs"]["z"] = z  # the gap after surface 4 ends there
    assert rows[4]["thickness"] == 20.0
    table = _table({4: (20.0, 17.0)})

    def answer(viewer, event):
        if event.get("event") == "request":
            viewer.send(
                {
                    "cmd": "reply",
                    "id": event["id"],
                    "ok": True,
                    "optic": wire,
                    "zoom": table,
                    "source": "edited",
                    "kept_left": 0,
                }
            )

    viewer = FakeViewer(tmp_path, on_event=answer)
    session = DesignSession(tmp_path)
    try:
        with pytest.raises(ValueError, match=r"^\[viewer_failed\] the viewer sent"):
            session.get_viewer_lens()
        session.status()  # its call event comes after anything the pull sent
        viewer.wait_for(
            lambda events: any(
                e.get("event") == "call" and e.get("tool") == "status" for e in events
            ),
            timeout=20.0,
        )
    finally:
        session.close()
        viewer.close()

    assert not session._lenses
    assert not session._zooms
    assert not [e for e in viewer.events if e.get("event") == "taken"]


def test_a_first_row_that_fits_neither_is_refused(tmp_path):
    """Red: the first row not checked on a lens with links."""
    with pytest.raises(ValueError, match=r"^\[viewer_failed\] the viewer sent a bad"):
        _pull(tmp_path, _height_solve(), _table({4: (21.0, 25.0)}))


def test_a_refused_table_of_a_linked_lens_is_warned_of_after_the_links(
    tmp_path, monkeypatch
):
    """Red: the zoom's sentence without a zoom; links_fixed appended."""
    monkeypatch.setattr(ses, "_loose_glass_warnings", lambda lens: ["other"])
    table = _table({1: (4.0, 3.0)})  # a gap filled with glass

    session, result = _pull(tmp_path, _linked("radius pickup"), table)

    assert result["handle"] not in session._zooms
    fixed, other, refused = result["warnings"]
    assert other == "other"
    assert fixed == FIXED_IN_WINDOW.format(
        text="surface 6 copies the radius of surface 1",
        kept="The window keeps its links.",
    )
    assert refused.startswith("zoom_not_taken: ")


# -- saving over the file -----------------------------------------------------


def _lost(path: str) -> str:
    return (
        f"links_lost: {path} held pickups or solves when it was loaded; now it "
        "holds fixed values only. Tell the user."
    )


def _is_lost(answer) -> bool:
    return any(w.startswith("links_lost") for w in answer["warnings"])


def _load(session, tmp_path, name="x.json", kind="radius pickup") -> str:
    return session.load_lens(path=_file(tmp_path, _linked(kind), name))["handle"]


def test_saving_over_the_file_warns_once_and_first(session, tmp_path):
    """Red: the path never removed; no warning."""
    handle = _load(session, tmp_path)

    first = session.save_lens(handle, "x.json", overwrite=True)
    second = session.save_lens(handle, "x.json", overwrite=True)

    assert first["warnings"][0] == _lost("x.json")
    assert not _is_lost(second)


def test_saving_from_a_copy_warns_too(session, tmp_path):
    handle = session.copy_lens(_load(session, tmp_path))["handle"]

    answer = session.save_lens(handle, "x.json", overwrite=True)

    assert answer["warnings"][0] == _lost("x.json")


def test_saving_under_another_name_does_not_warn(session, tmp_path):
    handle = _load(session, tmp_path)

    assert not _is_lost(session.save_lens(handle, "y.json"))
    assert _is_lost(session.save_lens(handle, "x.json", overwrite=True))


def test_a_refused_or_failed_write_keeps_the_path(session, tmp_path, monkeypatch):
    """Red: the path removed before the write."""
    handle = _load(session, tmp_path)

    with pytest.raises(ValueError, match=r"^\["):
        session.save_lens(handle, "x.json")

    def broken(lens, path):
        raise RuntimeError("no")

    with monkeypatch.context() as patched:
        patched.setattr(ses, "save_optiland_file", broken)
        with pytest.raises(ValueError, match=r"^\[write_failed\]"):
            session.save_lens(handle, "x.json", overwrite=True)

    assert _is_lost(session.save_lens(handle, "x.json", overwrite=True))


def test_a_file_replaced_by_one_without_links_does_not_warn(session, tmp_path):
    """Red: a load without links does not remove the path."""
    _load(session, tmp_path)
    _file(tmp_path, _base())
    handle = session.load_lens(path="x.json")["handle"]

    assert not _is_lost(session.save_lens(handle, "x.json", overwrite=True))


def _zoom_text(session, tmp_path) -> str:
    """The text of a zoom file that save_lens wrote."""
    handle = session._store(_base())["handle"]
    session.set_zoom(
        handle,
        [{"name": "a", "gaps": {"2": 5.0}}, {"name": "b", "gaps": {"2": 7.0}}],
    )
    session.save_lens(handle, "zoom.json")
    return (tmp_path / "zoom.json").read_text(encoding="utf-8")


def test_a_file_replaced_by_a_zoom_file_does_not_warn(session, tmp_path):
    """Red: a zoom load does not remove the path."""
    _load(session, tmp_path)
    (tmp_path / "x.json").write_text(_zoom_text(session, tmp_path), encoding="utf-8")
    handle = session.load_lens(path="x.json")["handle"]

    assert not _is_lost(session.save_lens(handle, "x.json", overwrite=True))


def test_a_refused_zoom_file_keeps_the_path(session, tmp_path):
    """Red: the path removed before the zoom is stored."""
    handle = _load(session, tmp_path)
    data = json.loads(_zoom_text(session, tmp_path))
    data["links"] = [1]
    _write(tmp_path, data)

    with pytest.raises(ValueError, match=r"^\[unsupported_system\]"):
        session.load_lens(path="x.json")

    assert _is_lost(session.save_lens(handle, "x.json", overwrite=True))


def test_a_deleted_file_saved_again_does_not_warn(session, tmp_path):
    """Red: the path never removed; the file not asked to exist."""
    handle = _load(session, tmp_path)
    (tmp_path / "x.json").unlink()

    first = session.save_lens(handle, "x.json")
    second = session.save_lens(handle, "x.json", overwrite=True)

    assert not _is_lost(first)
    assert not _is_lost(second)


def test_the_lost_warning_is_neither_cut_nor_counted(
    session, tmp_path, monkeypatch
):
    """Red: the warning put among the writer's texts."""
    name = "n" * 100 + ".zmx"
    session.save_lens(session._store(_base())["handle"], name)
    raw = (tmp_path / _zmx_with_a_pickup(session, tmp_path)).read_bytes()
    (tmp_path / name).write_bytes(raw)
    handle = session.load_lens(path=name)["handle"]
    session._get(handle).ray_tracer.ray_aiming_config = {"mode": "iterative"}
    writer = ses.fileio.save_zemax_file

    def noisy(lens, path):
        writer(lens, path)
        return [f"note {n}" for n in range(25)]

    monkeypatch.setattr(ses.fileio, "save_zemax_file", noisy)

    warns = session.save_lens(handle, name, overwrite=True)["warnings"]

    assert len(_lost(name)) > 200
    assert warns[0] == _lost(name)
    assert warns[1].startswith("ray_aiming: ")
    assert warns[-1] == "... 5 more"
    assert len(warns) == 23


# -- a file without links -----------------------------------------------------


def test_a_file_without_links_is_read_as_today(session, tmp_path):
    """Red: the gaps set without links.

    The lens agrees with its positions; one that does not is in
    test_old_json_gaps.py.
    """
    built = Optic()
    add = built.surfaces.add
    add(index=0, thickness=np.inf)
    add(index=1, thickness=5.0, radius=60.0, material="N-BK7")
    add(index=2, thickness=3.0, radius=-60.0)
    add(index=3, thickness=52.0, is_stop=True)
    add(index=4)
    _system(built)
    for surface in built.surfaces:
        surface.geometry.cs.z = surface.geometry.cs.z + 10.0
    path = _write(tmp_path, built.to_dict())

    answer = session.load_lens(path=path)
    lens = session._get(answer["handle"])
    today = load_optiland_file(str(tmp_path / path))
    today.ray_tracer.set_aiming("robust")  # what load_lens adds

    assert set(answer) == {"handle", "num_surfaces", "warnings"}
    assert _rest(answer["warnings"]) == []
    assert _state(lens) == _state(today)
    assert _value(lens.surfaces[1].geometry.cs.z) == 10.0
    assert json.dumps(lens.to_dict(), default=float) == json.dumps(
        today.to_dict(), default=float
    )


@pytest.mark.parametrize(
    "data",
    [{"name": "x"}, {"name": "x", "pickups": [{}]}, [1]],
    ids=["no pickups key", "pickups key", "a list"],
)
def test_a_broken_file_gives_todays_error(session, tmp_path, data):
    """Red: an error of ours let through."""
    path = _write(tmp_path, data)
    with pytest.raises(Exception) as today:  # noqa: PT011 - whatever Optiland says
        LensSession.load_lens(session, path=path)

    with pytest.raises(type(today.value)) as ours:
        session.load_lens(path=path)

    assert str(ours.value) == str(today.value)
    assert not session._lenses


# -- the tools after such a load ----------------------------------------------


def test_after_each_edit_an_update_moves_nothing(session, tmp_path):
    """Red: the links kept on load."""
    handle = _load(session, tmp_path, kind="gap pickup and focus solve")

    def settled(name):
        lens = session._get(name)
        before = _state(lens)
        lens.updater.update()
        np.testing.assert_allclose(_state(lens), before, atol=1e-9)

    session.scale_lens(handle, 50.0)
    settled(handle)
    session.insert_surface(handle, 2, "Infinity", 1.0, "air")
    settled(handle)
    settled(session.lens_at_temperature(handle, 60.0)["handle"])
    session.optimize(
        handle,
        variables=[{"type": "radius", "surface": 1}],
        operands=[{"name": "f2", "target": 52.0, "weight": 1.0}],
        floors=None,
        max_seconds=10,
    )
    settled(handle)
    session.set_zoom(
        handle,
        [{"name": "a", "gaps": {"3": 4.0}}, {"name": "b", "gaps": {"3": 6.0}}],
    )
    settled(handle)
