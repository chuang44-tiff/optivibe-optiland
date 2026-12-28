"""save_lens writes Zemax, CODE V and OSLO files.

The mutations these catch: a suffix map that is swapped (round trips, format),
case-sensitive (format), or falls back to JSON for an unknown suffix (bad
type), an overwrite check skipped for the new formats, a catch of OSError only
or a temp file left behind (writer failures), an OSLO writer's returned list
ignored, a warning registry that swallows repeats, a missing cut or cap on the
warning list, a str suffix treated as a sequence of characters, and a
description or instructions text that does not name the new formats.
"""

from __future__ import annotations

import asyncio
import json
import math
import warnings

import pytest

pytest.importorskip("mcp")

from optiland import fileio  # noqa: E402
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
