"""save_lens writes Zemax, CODE V and OSLO files.

The mutations these catch: a suffix map that is swapped (round trips, format),
case-sensitive (format), or falls back to JSON for an unknown suffix (bad
type), an overwrite check skipped for the new formats, a catch of OSError only
or a temp file left behind (writer failures), an OSLO writer's returned list
ignored, a warning registry that swallows repeats, a missing cut or cap on the
warning list, a str suffix treated as a sequence of characters, and a
description or instructions text that does not name the new formats. For the
read-back of a .zmx: no check or a check after the replace, a straight lens
read or one with a tilt not read, a place or axes compared wrongly, a number
that is not finite passed over, and the reader's warnings reaching the user.
"""

from __future__ import annotations

import asyncio
import json
import math
import warnings

import numpy as np
import pytest

pytest.importorskip("mcp")

import optiland.backend as be  # noqa: E402
from optiland import fileio  # noqa: E402
from optiland.coordinate_system import CoordinateSystem  # noqa: E402
from optiland.fileio import save_optiland_file  # noqa: E402
from optiland.optic import Optic  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402
from optiland.samples.telescopes import HubbleTelescope  # noqa: E402
from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland.server import create_server  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

FORMATS = {".zmx": "zemax", ".seq": "codev", ".len": "oslo"}


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _dumps(value):
    return json.dumps(value, allow_nan=False)


def _surfaces(session, handle):
    rows = session.describe_lens(handle)["surface_group"]["surfaces"]
    return [
        (
            float(row["geometry"]["radius"]) if "radius" in row["geometry"] else None,
            float(row["thickness"]),
            row["material_post"].get("name", row["material_post"].get("index")),
        )
        for row in rows
        if "geometry" in row
    ]


def _assert_same(first, second, *, materials):
    assert len(first) == len(second)
    for (r1, t1, m1), (r2, t2, m2) in zip(first, second, strict=True):
        for a, b in ((r1, r2), (t1, t2)):
            if a is None or b is None or math.isinf(a) or math.isinf(b):
                assert a == b
            else:
                assert a == pytest.approx(b, rel=1e-6)
        if materials:
            assert m1 == m2


def _round_trip(session, sample, suffix, *, materials):
    handle = session.load_lens(sample=sample)["handle"]
    saved = session.save_lens(handle, f"out{suffix}")
    assert saved["format"] == FORMATS[suffix]
    back = session.load_lens(path=f"out{suffix}")["handle"]
    _assert_same(
        _surfaces(session, handle), _surfaces(session, back), materials=materials
    )


@pytest.mark.parametrize("suffix", FORMATS)
@pytest.mark.parametrize("sample", ["CookeTriplet", "DoubleGauss"])
def test_geometry_round_trips(session, sample, suffix):
    _round_trip(session, sample, suffix, materials=False)


@pytest.mark.parametrize(
    ("sample", "suffix"),
    [
        ("CookeTriplet", ".zmx"),
        ("CookeTriplet", ".len"),
        ("DoubleGauss", ".zmx"),
        ("DoubleGauss", ".seq"),
        ("DoubleGauss", ".len"),
        pytest.param(
            "CookeTriplet",
            ".seq",
            marks=pytest.mark.xfail(
                strict=True,
                reason="the .seq file of this lens does not keep the glass name",
            ),
        ),
    ],
)
def test_materials_round_trip(session, sample, suffix):
    _round_trip(session, sample, suffix, materials=True)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("a.json", "optiland-json"),
        ("a.JSON", "optiland-json"),
        ("a.zmx", "zemax"),
        ("a.ZMX", "zemax"),
        ("a.seq", "codev"),
        ("a.Seq", "codev"),
        ("a.len", "oslo"),
        ("a.LEN", "oslo"),
    ],
)
def test_format_for_each_suffix(session, name, expected):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    result = session.save_lens(handle, name)
    assert result["format"] == expected
    assert isinstance(result["warnings"], list)
    _dumps(result)


def test_unknown_suffix_names_all_four(session, tmp_path):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    with pytest.raises(ValueError, match=r"\[bad_file_type\]") as err:
        session.save_lens(handle, "a.txt")
    for suffix in (".json", ".zmx", ".seq", ".len"):
        assert f"'{suffix}'" in str(err.value)
    assert not list(tmp_path.iterdir())


def test_refusal_order(session):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    for name in ("../x.zmx", "../x.txt"):
        with pytest.raises(ValueError, match=r"\[outside_root\]"):
            session.save_lens(handle, name)
    with pytest.raises(ValueError, match=r"\[bad_input\]"):
        session.save_lens(handle, "a\x00.txt")


def test_overwrite_rules_for_zmx(session, tmp_path):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.save_lens(handle, "a.zmx")
    before = (tmp_path / "a.zmx").read_bytes()
    with pytest.raises(ValueError, match=r"\[exists\]"):
        session.save_lens(handle, "a.zmx")
    assert (tmp_path / "a.zmx").read_bytes() == before
    other = session.load_lens(sample="DoubleGauss")["handle"]
    result = session.save_lens(other, "a.zmx", overwrite=True)
    assert result["overwritten"] is True
    assert (tmp_path / "a.zmx").read_bytes() != before


def test_writer_failure_leaves_target_and_no_temp(session, tmp_path, monkeypatch):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    (tmp_path / "a.zmx").write_bytes(b"old")

    def boom(optic, path):
        raise ValueError("bad glass")

    monkeypatch.setattr(fileio, "save_zemax_file", boom)
    with pytest.raises(ValueError, match=r"\[write_failed\]") as err:
        session.save_lens(handle, "a.zmx", overwrite=True)
    assert "zemax writer could not write this lens: bad glass" in str(err.value)
    assert "or save as .json" in str(err.value)
    assert (tmp_path / "a.zmx").read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["a.zmx"]


def test_writer_failure_message_is_cut_and_named(session, monkeypatch):
    handle = session.load_lens(sample="CookeTriplet")["handle"]

    def boom(optic, path):
        raise RuntimeError("x" * 500)

    monkeypatch.setattr(fileio, "save_codev_file", boom)
    with pytest.raises(ValueError, match=r"\[write_failed\]") as err:
        session.save_lens(handle, "a.seq")
    text = str(err.value)
    assert "codev writer" in text
    assert "x" * 300 in text and "x" * 301 not in text


def test_empty_exception_message_uses_type_name(session, monkeypatch):
    handle = session.load_lens(sample="CookeTriplet")["handle"]

    def boom(optic, path):
        raise KeyError

    monkeypatch.setattr(fileio, "save_oslo_file", boom)
    with pytest.raises(ValueError, match="KeyError"):
        session.save_lens(handle, "a.len")


def test_json_writer_failure_omits_save_as_json(session, monkeypatch):
    from optivibe_optiland import session as session_module

    handle = session.load_lens(sample="CookeTriplet")["handle"]

    def boom(optic, path):
        raise ValueError("nope")

    monkeypatch.setattr(session_module, "save_optiland_file", boom)
    with pytest.raises(ValueError, match=r"\[write_failed\]") as err:
        session.save_lens(handle, "a.json")
    assert "optiland-json writer" in str(err.value)
    assert "save as .json" not in str(err.value)
    assert str(err.value).endswith("Fix: fix what the message names")


def test_keyboard_interrupt_propagates_and_cleans_up(session, tmp_path, monkeypatch):
    handle = session.load_lens(sample="CookeTriplet")["handle"]

    def boom(optic, path):
        raise KeyboardInterrupt

    monkeypatch.setattr(fileio, "save_zemax_file", boom)
    with pytest.raises(KeyboardInterrupt):
        session.save_lens(handle, "a.zmx")
    assert not list(tmp_path.iterdir())


def test_oslo_returned_list_is_deduplicated(session, monkeypatch):
    handle = session.load_lens(sample="CookeTriplet")["handle"]

    def fake(optic, path):
        open(path, "w").close()
        return ["w1", "w1", "w2"]

    monkeypatch.setattr(fileio, "save_oslo_file", fake)
    assert session.save_lens(handle, "a.len")["warnings"] == ["w1", "w2"]


def test_python_warnings_are_reported_every_time(session, monkeypatch):
    handle = session.load_lens(sample="CookeTriplet")["handle"]

    def fake(optic, path):
        open(path, "w").close()
        warnings.warn("x")

    monkeypatch.setattr(fileio, "save_zemax_file", fake)
    for name in ("a.zmx", "b.zmx"):
        assert "x" in session.save_lens(handle, name)["warnings"]


def test_warnings_are_reported_under_error_filter(session, monkeypatch):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.set_system(handle, ray_aiming="paraxial")  # no aiming warning

    def fake(optic, path):
        open(path, "w").close()
        warnings.warn("x")

    monkeypatch.setattr(fileio, "save_zemax_file", fake)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert session.save_lens(handle, "a.zmx")["warnings"] == ["x"]


def test_long_warnings_are_cut_then_deduplicated(session, monkeypatch):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.set_system(handle, ray_aiming="paraxial")  # no aiming warning

    def fake(optic, path):
        open(path, "w").close()
        warnings.warn("a" * 200 + "1")
        warnings.warn("a" * 200 + "2")
        warnings.warn("b" * 500)

    monkeypatch.setattr(fileio, "save_zemax_file", fake)
    assert session.save_lens(handle, "a.zmx")["warnings"] == ["a" * 200, "b" * 200]


def test_warning_list_is_capped(session, monkeypatch):
    handle = session.load_lens(sample="CookeTriplet")["handle"]

    def fake(optic, path):
        open(path, "w").close()
        return [f"w{i}" for i in range(25)]

    monkeypatch.setattr(fileio, "save_oslo_file", fake)
    got = session.save_lens(handle, "a.len")["warnings"]
    assert got == [f"w{i}" for i in range(20)] + ["... 5 more"]


def test_no_warnings_is_an_empty_list(session):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    assert session.save_lens(handle, "a.json")["warnings"] == []


def test_str_suffix_is_one_suffix(session):
    with pytest.raises(ValueError) as err:
        session._resolve_write("x.txt", False, suffix=".json")
    assert "only '.json' files are written here; 'x.txt' does not name one." in str(
        err.value
    )
    assert str(err.value).endswith("Fix: use a '.json' file name under the root")


def test_description_and_instructions_name_the_formats(tmp_path):
    doc = DesignSession.save_lens.__doc__
    for suffix in (".zmx", ".seq", ".len"):
        assert suffix in doc
    server = create_server(tmp_path)
    for suffix in (".zmx", ".seq", ".len"):
        assert suffix in server.instructions
    tools = {t.name: t for t in asyncio.run(server.list_tools())}
    assert ".zmx" in tools["save_lens"].description


def test_oslo_returned_and_python_warnings_are_merged(session, monkeypatch):
    handle = session.load_lens(sample="CookeTriplet")["handle"]

    def fake(optic, path):
        open(path, "w").close()
        warnings.warn("w2")
        warnings.warn("w3")
        return ["w1", "w2"]

    monkeypatch.setattr(fileio, "save_oslo_file", fake)
    assert session.save_lens(handle, "a.len")["warnings"] == ["w1", "w2", "w3"]


def test_os_error_from_writer_is_a_write_failure_and_leaves_no_temp(
    session, tmp_path, monkeypatch
):
    handle = session.load_lens(sample="CookeTriplet")["handle"]

    def boom(optic, path):
        raise OSError("disk full")

    monkeypatch.setattr(fileio, "save_zemax_file", boom)
    with pytest.raises(ValueError) as err:
        session.save_lens(handle, "a.zmx")
    assert str(err.value) == (
        "[write_failed] Could not write 'a.zmx': disk full. "
        "Fix: choose another path under the root that the server can write"
    )
    assert not list(tmp_path.iterdir())


def test_exactly_twenty_warnings_have_no_more_entry(session, monkeypatch):
    handle = session.load_lens(sample="CookeTriplet")["handle"]

    def fake(optic, path):
        open(path, "w").close()
        return [f"w{i}" for i in range(20)]

    monkeypatch.setattr(fileio, "save_oslo_file", fake)
    got = session.save_lens(handle, "a.len")["warnings"]
    assert got == [f"w{i}" for i in range(20)]


# The .zmx is read back. Each lens below has an object at infinity unless said.


def _lens(*rows):
    lens = Optic()
    lens.set_aperture("EPD", 5)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.fields.add(y=2)
    lens.wavelengths.add(0.55, is_primary=True)
    for index, row in enumerate(rows):
        lens.surfaces.add(index=index, **row)
    return lens


_GLASS = {"is_stop": True, "radius": 100, "material": "N-BK7"}


def _by_gap(first=None, second=None):
    return _lens(
        {"thickness": be.inf},
        {"thickness": 5, **_GLASS, **(first or {})},
        {"thickness": 95, **(second or {})},
        {},
    )


def _by_z(*rows):
    return _lens({"z": -be.inf}, {"z": 0, **_GLASS}, *rows)


def _fold():
    return _by_z(
        {"z": 5},
        {"z": 40, "rx": -np.pi / 4, "material": "mirror"},
        {"y": 60, "z": 40, "rx": -np.pi / 2},
    )


def _decentered():
    return _by_gap({"dy": 0.5}, {"dy": 0.5})


def _near_object():
    lens = _decentered()
    lens.surfaces[0].thickness = 500.0
    lens.surfaces[0].geometry.cs.z = be.array(-500.0)
    return lens


def _tilted_image():
    lens = _by_gap()
    lens.surfaces[3].geometry.cs.rx = be.array(0.1)
    return lens


def _turned():
    lens = _by_gap()
    lens.surfaces[1].geometry.cs.rz = be.array(0.3)
    return lens


def _tilted_about_y():
    return _set(_by_gap(), 3, ry=0.1)


_NOT_STRAIGHT = {
    "fold": _fold,
    "tilted_by_z": lambda: _by_z({"z": 5, "rx": 0.05}, {"z": 100}),
    "tilted_by_gap": lambda: _by_gap(second={"rx": 0.05, "dy": 0.3}),
    "decentered": _decentered,
    "tilted_image": _tilted_image,
    "turned": _turned,
}


def _frames(lens):
    """Places (z from surface 1) and axes of all surfaces."""
    places, axes = [], []
    for surface in lens.surfaces:
        cs = surface.geometry.cs
        places.append([float(np.ravel(be.to_numpy(v))[0]) for v in cs.position_in_gcs])
        axes.append(np.asarray(be.to_numpy(cs.get_effective_transform()[1]), float))
    places = np.array(places)
    places[:, 2] -= places[1, 2]
    return places, np.array(axes)


def _assert_file_holds(path, lens):
    for got, want in zip(
        _frames(fileio.load_zemax_file(str(path))), _frames(lens), strict=True
    ):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)


def _count_reads(monkeypatch):
    reads = []
    read = fileio.load_zemax_file

    def counted(path):
        reads.append(path)
        return read(path)

    monkeypatch.setattr(fileio, "load_zemax_file", counted)
    return reads


def _files(folder):
    return sorted(p.name for p in folder.iterdir())


def test_zmx_of_a_fold_is_refused_and_nothing_is_written(session, tmp_path):
    save_optiland_file(_fold(), str(tmp_path / "fold.json"))
    handle = session.load_lens(path="fold.json")["handle"]
    with pytest.raises(ValueError, match=r"\[write_failed\]") as err:
        session.save_lens(handle, "a.zmx")
    text = str(err.value)
    assert "would hold another lens: surface " in text
    assert "save as .json" in text
    assert _files(tmp_path) == ["fold.json"]
    (tmp_path / "a.zmx").write_bytes(b"old")
    with pytest.raises(ValueError, match="would hold another lens"):
        session.save_lens(handle, "a.zmx", overwrite=True)
    assert (tmp_path / "a.zmx").read_bytes() == b"old"
    assert _files(tmp_path) == ["a.zmx", "fold.json"]


@pytest.mark.parametrize("name", _NOT_STRAIGHT)
def test_zmx_is_refused_or_holds_the_places(session, tmp_path, name):
    lens = _NOT_STRAIGHT[name]()
    handle = session._store(lens)["handle"]
    try:
        session.save_lens(handle, "a.zmx")
    except ValueError as err:
        assert str(err).startswith("[write_failed] a .zmx file of this lens")
        assert not list(tmp_path.iterdir())
    else:
        _assert_file_holds(tmp_path / "a.zmx", lens)


@pytest.mark.parametrize(
    "make", [_decentered, _near_object, _tilted_image, _tilted_about_y, _turned]
)
def test_zmx_with_right_places_is_read_once_and_written(
    session, tmp_path, monkeypatch, make
):
    lens = make()
    handle = session._store(lens)["handle"]
    reads = _count_reads(monkeypatch)
    session.save_lens(handle, "a.zmx")
    assert len(reads) == 1
    monkeypatch.undo()
    _assert_file_holds(tmp_path / "a.zmx", lens)


@pytest.mark.parametrize("name", ["cooke", "coaxial_mirrors", "placed_by_z"])
def test_zmx_of_a_straight_lens_is_not_read(session, tmp_path, monkeypatch, name):
    if name == "placed_by_z":
        save_optiland_file(_by_z({"z": 5}, {"z": 100}), str(tmp_path / "in.json"))
        handle = session.load_lens(path="in.json")["handle"]
    else:
        lens = {"cooke": CookeTriplet, "coaxial_mirrors": HubbleTelescope}[name]()
        handle = session._store(lens)["handle"]
    reads = _count_reads(monkeypatch)
    session.save_lens(handle, "a.zmx")
    assert reads == []
    monkeypatch.undo()
    if name == "placed_by_z":
        _assert_file_holds(tmp_path / "a.zmx", session._lenses[handle])


def test_zmx_of_a_lens_with_a_reference_cs_is_read(session, monkeypatch):
    lens = _by_gap()
    lens.surfaces[2].geometry.cs.reference_cs = CoordinateSystem()
    handle = session._store(lens)["handle"]
    reads = _count_reads(monkeypatch)
    session.save_lens(handle, "a.zmx")
    assert len(reads) == 1


def _refusal(session, monkeypatch, lens, read):
    """The text of the refusal when the reader gives what ``read`` returns."""
    handle = session._store(lens)["handle"]
    monkeypatch.setattr(fileio, "load_zemax_file", read)
    with pytest.raises(ValueError, match=r"\[write_failed\]") as err:
        session.save_lens(handle, "a.zmx")
    assert not list(session.root.iterdir())
    return str(err.value)


def _set(lens, surface, **values):
    for name, value in values.items():
        setattr(lens.surfaces[surface].geometry.cs, name, be.array(value))
    return lens


def _far_object():
    lens = _decentered()
    lens.surfaces[0].thickness = 1e8
    return _set(lens, 0, z=-1e8)


@pytest.mark.parametrize("make", [_decentered, _far_object])
def test_zmx_one_place_off_is_named(session, monkeypatch, make):
    text = _refusal(session, monkeypatch, make(), lambda path: _set(make(), 2, y=0.501))
    assert (
        "would hold another lens: surface 2 would stand at x = 0, y = 0.501, "
        "z = 5 mm (z from surface 1), not at x = 0, y = 0.5, z = 5: " in text
    )
    assert "save as .json" in text


def test_zmx_object_is_named_last(session, monkeypatch):
    def read(path):
        return _set(_set(_decentered(), 0, x=3.0), 2, y=0.501)

    text = _refusal(session, monkeypatch, _decentered(), read)
    assert "surface 2 would stand at " in text


def test_zmx_place_within_the_tolerance_is_written(session, monkeypatch):
    handle = session._store(_decentered())["handle"]
    monkeypatch.setattr(
        fileio, "load_zemax_file", lambda path: _set(_decentered(), 3, z=100.00005)
    )
    session.save_lens(handle, "a.zmx")


def test_zmx_rounding_noise_prints_as_zero(session, monkeypatch):
    def read(path):
        return _set(_decentered(), 3, y=-3.6e-15, z=100.001)

    text = _refusal(session, monkeypatch, _decentered(), read)
    assert "surface 3 would stand at x = 0, y = 0, z = 100.001 mm" in text


def test_zmx_object_at_a_distance_in_place_of_infinity(session, monkeypatch):
    text = _refusal(
        session, monkeypatch, _decentered(), lambda path: _set(_decentered(), 0, z=0.0)
    )
    assert "would hold another lens: surface 0 would stand at " in text
    assert "not at x = 0, y = 0, z = -infinity: " in text


def test_zmx_object_moved_sideways_at_infinity(session, monkeypatch):
    text = _refusal(
        session, monkeypatch, _decentered(), lambda path: _set(_decentered(), 0, x=3.0)
    )
    assert "surface 0 would stand at x = 3, y = 0, z = -infinity mm" in text


def test_zmx_other_axes_only(session, monkeypatch):
    text = _refusal(
        session,
        monkeypatch,
        _decentered(),
        lambda path: _set(_decentered(), 2, rz=0.01),
    )
    assert "would hold another lens: surface 2 would be turned another way: " in text


def _no_axes():
    """A lens with places and, on surface 2, no matrix of finite numbers."""
    lens = _decentered()
    matrix = be.array(np.full((3, 3), np.nan))
    lens.surfaces[2].geometry.cs.get_effective_transform = lambda: (None, matrix)
    return lens


_NOT_FINITE = " of the file has a place or tilt that is not a finite number"


def _raising(exc):
    def read(path):
        raise exc

    return read


@pytest.mark.parametrize(
    ("read", "reason"),
    [
        (
            lambda path: _lens({"thickness": be.inf}, {"thickness": 5, **_GLASS}, {}),
            "it reads back with 3 surfaces, not 4",
        ),
        (lambda path: _set(_decentered(), 2, y=np.nan), "surface 2" + _NOT_FINITE),
        (lambda path: _no_axes(), "surface 2" + _NOT_FINITE),
        (lambda path: _set(_decentered(), 0, z=np.inf), "surface 0" + _NOT_FINITE),
        (lambda path: _set(_decentered(), 2, z=-np.inf), "surface 2" + _NOT_FINITE),
        (_raising(ValueError("no such glass")), "no such glass"),
        (_raising(OSError("cannot open")), "cannot open"),
        (_raising(KeyError()), "KeyError"),
        (_raising(RuntimeError("x" * 500)), "x" * 150),
    ],
    ids=[
        "count",
        "nan",
        "nan_axes",
        "object_plus_inf",
        "minus_inf",
        "value_error",
        "os_error",
        "no_text",
        "long_text",
    ],
)
def test_zmx_that_cannot_be_compared(session, monkeypatch, read, reason):
    text = _refusal(session, monkeypatch, _decentered(), read)
    assert f"a .zmx file of this lens could not be checked ({reason}), and " in text
    assert "could not be confirmed" in text
    assert "could not write" not in text.lower()


def test_zmx_of_a_lens_with_one_surface_cannot_be_compared(session, monkeypatch):
    def one():
        return _lens({"z": 0, "x": 1.0})

    monkeypatch.setattr(fileio, "save_zemax_file", lambda lens, path: None)
    text = _refusal(
        session,
        monkeypatch,
        one(),
        lambda path: _lens({"z": 0, "x": 1.0}, {"z": 5}),
    )
    assert "could not be checked (it has fewer than 2 surfaces)" in text


def test_zmx_reader_warnings_reach_nobody(session, tmp_path, monkeypatch):
    handle = session._store(_decentered())["handle"]
    read = fileio.load_zemax_file

    def noisy(path):
        warnings.warn("from the reader", stacklevel=2)
        return read(path)

    monkeypatch.setattr(fileio, "load_zemax_file", noisy)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = session.save_lens(handle, "a.zmx")
        # the caller's filter is back; asked of the check itself, because every
        # tool restores the filters around its whole call
        session_module._check_written_zemax(str(tmp_path / "a.zmx"), _decentered())
        with pytest.raises(UserWarning):
            warnings.warn("after", stacklevel=1)
    assert "from the reader" not in " ".join(result["warnings"])


def _assert_lens_not_finite(text, surface):
    assert (
        f"could not be checked (surface {surface} of the lens has a place or tilt "
        "that is not a finite number)" in text
    )
    assert text.endswith("Fix: give that surface finite numbers, then save again")
    assert "save as .json" not in text


@pytest.mark.parametrize(
    ("surface", "name", "value"),
    [
        (2, "x", np.nan),
        (2, "z", np.nan),
        (1, "z", np.nan),
        (0, "z", np.inf),
        (2, "z", -np.inf),
    ],
)
def test_zmx_number_that_is_not_finite_in_the_lens(
    session, monkeypatch, surface, name, value
):
    def make():
        return _set(_by_gap(), surface, **{name: value})

    monkeypatch.setattr(fileio, "save_zemax_file", lambda lens, path: None)
    text = _refusal(session, monkeypatch, make(), lambda path: make())
    _assert_lens_not_finite(text, surface)


def test_zmx_lens_is_looked_at_before_the_file_is_read(session, tmp_path):
    # the real reader fails on the file of this lens
    handle = session._store(_set(_decentered(), 2, rx=np.nan))["handle"]
    with pytest.raises(ValueError, match=r"\[write_failed\]") as err:
        session.save_lens(handle, "a.zmx")
    _assert_lens_not_finite(str(err.value), 2)
    assert not list(tmp_path.iterdir())


def test_zmx_with_torch_active(session, tmp_path):
    pytest.importorskip("torch")
    for name, make in (("decentered", _decentered), ("fold", _fold)):
        save_optiland_file(make(), str(tmp_path / f"{name}.json"))
    be.set_backend("torch")
    gradients = be.grad_mode.requires_grad
    try:
        be.grad_mode.enable()
        handle = session.load_lens(path="decentered.json")["handle"]
        session.save_lens(handle, "a.zmx")
        handle = session.load_lens(path="fold.json")["handle"]
        with pytest.raises(ValueError, match=r"would hold another lens: surface \d"):
            session.save_lens(handle, "b.zmx")
        assert be.get_backend() == "torch"
        assert be.grad_mode.requires_grad
    finally:
        be.set_backend("torch")
        if not gradients:
            be.grad_mode.disable()
        be.set_backend("numpy")
    assert _files(tmp_path) == ["a.zmx", "decentered.json", "fold.json"]


def test_json_of_a_fold_is_saved_as_before(session, tmp_path):
    lens = _fold()
    handle = session._store(lens)["handle"]
    session.save_lens(handle, "a.json")
    back = session._lenses[session.load_lens(path="a.json")["handle"]]
    for got, want in zip(_frames(back), _frames(lens), strict=True):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)
