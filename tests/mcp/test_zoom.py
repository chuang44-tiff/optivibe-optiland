"""A zoom is one lens plus a table of gaps: reading it, and refusing the rest.

The mutations these catch are named in each test. The lens is three groups with
two moving gaps (after surfaces 2 and 4), at image F/5.
"""

from __future__ import annotations

import asyncio
import copy
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mcp")

from optiland.fileio import (  # noqa: E402
    load_optiland_file,
    save_obj_to_json,
    save_optiland_file,
)
from optiland.materials import Material  # noqa: E402
from optiland.multiconfig import MultiConfiguration  # noqa: E402
from optiland.optic import Optic  # noqa: E402
from optiland.paraxial import Paraxial  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402

from optivibe_optiland import server as srv  # noqa: E402
from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.design import zoom as zoom_module  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_folded_lens import _double  # noqa: E402
from utils import assert_allclose  # noqa: E402
from watchfake import FakeViewer  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

NAMES = ("wide", "mid", "tele")
# (gap after surface 2, gap after surface 4); the built lens has (5, 20), so
# position 0 differs from it, and the sum, and so the track, is the same.
GAPS = ((8.0, 17.0), (12.0, 13.0), (20.0, 5.0))
ZOOM_WARNING = (
    "zoom: check and first-order values here are of position 0, wide; verify_lens "
    "judges all positions."
)
DRAWN_ROW = {
    "code": "zoom_sizes",
    "text": "The elements are drawn as large as this position's own beam needs; a "
    "real element has one size, the largest over all positions "
    "(largest_semi_diameters of verify_lens).",
}


def _base() -> Optic:
    """The three-group lens, stop behind the second group."""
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
    for value, primary in ((0.4861, False), (0.5876, True), (0.6563, False)):
        lens.wavelengths.add(value, is_primary=primary)
    return lens


def _positions(gaps=GAPS, names=NAMES):
    return [
        {"name": name, "gaps": {"2": two, "4": four}}
        for name, (two, four) in zip(names, gaps, strict=False)
    ]


def _bytes(lens: Optic) -> str:
    """The lens as text, with the semi-apertures, which to_dict leaves out."""
    semi = [
        None if s.semi_aperture is None else float(np.ravel(s.semi_aperture)[0])
        for s in lens.surfaces
    ]
    return json.dumps([lens.to_dict(), semi], sort_keys=True, default=float)


def _strict(value):
    json.dumps(value, allow_nan=False)
    return value


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _put(session, lens=None) -> str:
    return session._store(_base() if lens is None else lens)["handle"]


def _zoom(session, gaps=GAPS) -> str:
    handle = _put(session)
    _strict(session.set_zoom(handle, _positions(gaps)))
    return handle


def _plain(session, gaps) -> str:
    """A plain lens edited to those two gaps with set_surface."""
    handle = _put(session)
    for surface, value in zip((2, 4), gaps, strict=True):
        if (
            float(np.ravel(session._get(handle).surfaces[surface].thickness)[0])
            != value
        ):
            session.set_surface(handle, surface, thickness=value)
    return handle


def _plain_stop_sizes(gaps, aperture=("imageFNO", 5.0)) -> list[float]:
    """The stop's semi-diameter of a plain lens built at each pair of gaps."""
    sizes = []
    for two, four in gaps:
        lens = _base()
        lens.set_aperture(*aperture)
        lens.updater.set_thickness(two, 2)
        lens.updater.set_thickness(four, 4)
        lens.updater.update_paraxial()
        sizes.append(float(np.ravel(lens.surfaces[5].semi_aperture)[0]))
    return sizes


def _stop_text(names, sizes) -> str:
    listed = ", ".join(f"{n} {v:.4g}" for n, v in zip(names, sizes, strict=True))
    return (
        f"stop_size: the stop's semi-diameter is {listed} mm, so it needs an iris "
        "that changes with the zoom."
    )


def _largest(reports) -> dict[str, float]:
    """The largest semi-diameter of every surface over some verify_lens answers."""
    out: dict[str, float] = {}
    for report in reports:
        for surface, size in report["semi_diameters"].items():
            out[surface] = max(out.get(surface, 0.0), size)
    return out


def _refused(call, code: str) -> str:
    with pytest.raises(ValueError) as info:
        call()
    text = str(info.value)
    assert text.startswith(f"[{code}] "), text
    return text


# --- the gate --------------------------------------------------------------------


def _least(node, defs):
    """A value that the schema node accepts, for a required argument."""
    if "$ref" in node:
        return _least(defs[node["$ref"].rsplit("/", 1)[1]], defs)
    if "enum" in node:
        return node["enum"][0]
    if "anyOf" in node:
        return _least(node["anyOf"][0], defs)
    return {
        "integer": 1,
        "number": 1.0,
        "string": "x",
        "array": [],
        "object": {},
        "boolean": False,
    }[node["type"]]


def _tree(root):
    return sorted(str(path.relative_to(root)) for path in root.rglob("*"))


def test_every_tool_with_a_handle_reads_the_zoom_or_refuses_it(tmp_path, monkeypatch):
    """Mutations: the gate as a list of refused tools; gate on inner calls too."""
    save_optiland_file(_base(), str(tmp_path / "base.json"))
    ran = []
    monkeypatch.setattr(ses, "optimize_and_verify", lambda *a, **k: ran.append(a))
    server = srv.create_server(tmp_path)

    async def call(tool, **arguments):
        result = await server.call_tool(tool, arguments)
        return result.structured_content

    async def run():
        handle = (await call("load_lens", path="base.json"))["handle"]
        await call("set_zoom", handle=handle, positions=_positions())
        before = await call("describe_lens", handle=handle)
        files = _tree(tmp_path)
        seen = set()
        for tool in await server.list_tools():
            schema = tool.input_schema
            if "handle" not in schema.get("properties", {}):
                continue
            if tool.name in ses._ZOOM_TOOLS:
                continue
            arguments = {
                name: _least(schema["properties"][name], schema.get("$defs", {}))
                for name in schema.get("required", [])
            }
            arguments["handle"] = handle
            try:
                await server.call_tool(tool.name, arguments)
            except Exception as exc:  # the SDK's ToolError
                said = str(exc)
            else:
                said = "not refused"
            text = (
                f"[unsupported_system] {tool.name} does not work on a zoom lens yet; "
                f"{handle} has 3 positions. Fix: read it with evaluate, grade, "
                "verify_lens, first_order or render_layout and a position; or "
                "copy_lens, then set_zoom with positions null, to work on position 0 "
                "as a plain lens"
            )
            assert text in said, f"{tool.name}: {said}"
            seen.add(tool.name)
        assert await call("describe_lens", handle=handle) == before
        assert _tree(tmp_path) == files
        saved = await call("save_lens", handle=handle, path="zoom.json")
        assert saved["zoom_positions"] == 3
        return seen

    seen = asyncio.run(run())
    assert ran == []
    assert seen >= {"check_lens", "analyze", "build_lens"}
    assert "save_lens" not in seen and "optimize" not in seen
    assert seen >= {"ramp_aperture", "lens_at_temperature"}


def test_the_zoom_tools_are_the_ones_the_table_names():
    assert ses._ZOOM_TOOLS == {
        "set_zoom",
        "copy_lens",
        "describe_lens",
        "first_order",
        "evaluate",
        "grade",
        "verify_lens",
        "render_layout",
        "set_surface",
        "set_asphere",
        "set_system",
        "save_lens",
        "optimize",
        "insert_surface",
        "remove_surface",
        "scale_lens",
        "tolerance_sensitivity",
        "tolerance_monte_carlo",
        "tolerance_inverse",
    }


def test_a_tool_of_tomorrow_is_refused_by_position_and_by_name(session):
    """Mutations: the gate as a list of refused tools; keyword only."""
    handle = _zoom(session)
    ran = []

    def fake(self, handle):
        ran.append(handle)
        return {}

    wrapped = ses._watched_tool("fake", fake)
    for call in (
        lambda: wrapped(session, handle),
        lambda: wrapped(session, handle=handle),
    ):
        assert "fake does not work on a zoom lens yet" in _refused(
            call, "unsupported_system"
        )
    assert ran == []
    plain = _put(session)
    wrapped(session, plain)
    assert ran == [plain]


def test_a_handle_that_is_no_text_is_left_to_the_tool(session):
    """Mutation: the handle looked up in the zooms without the check for text."""
    _zoom(session)

    def fake(self, handle):
        return {"got": handle}

    assert ses._watched_tool("fake", fake)(session, ["lens-1"]) == {"got": ["lens-1"]}


# --- the positions are the plain lenses ------------------------------------------


def test_each_position_equals_the_plain_lens_edited_to_its_gaps(session):
    """Mutations: no refresh at position 0; position_lens changes its lens."""
    from optivibe_optiland.design.zoom import position_lens

    handle = _put(session)
    answer = _strict(session.set_zoom(handle, _positions()))
    assert answer["handle"] == handle
    assert answer["warnings"] == [_stop_text(NAMES, _plain_stop_sizes(GAPS))]
    assert [row["name"] for row in answer["positions"]] == list(NAMES)
    zoom = session._zooms[handle]
    assert zoom.names == NAMES
    assert zoom.surfaces == (2, 4)
    assert len(zoom.gaps) == 2  # position 0 stands in the lens only

    for index, (row, gaps) in enumerate(zip(answer["positions"], GAPS, strict=True)):
        other = _plain(session, gaps)
        first = session.first_order(other)
        assert row["index"] == index
        assert row["gaps"] == {"2": gaps[0], "4": gaps[1]}
        assert set(row) == {
            "index",
            "name",
            "gaps",
            "efl_mm",
            "fno",
            "epd_mm",
            "total_track_mm",
        }
        for key, value in (
            ("efl_mm", first["EFL"]),
            ("fno", first["FNO"]),
            ("epd_mm", first["EPD"]),
            ("total_track_mm", session._get(other).total_track),
        ):
            assert_allclose(row[key], value, rtol=1e-9, atol=0)

        lens = session._get(handle)
        before = _bytes(lens)
        assert _bytes(position_lens(lens, zoom, index)) == _bytes(session._get(other))
        assert _bytes(lens) == before

    assert _bytes(session._get(handle)) == _bytes(
        session._get(_plain(session, GAPS[0]))
    )
    assert session._get(handle).surfaces[1].semi_aperture is not None


def test_a_moving_track_and_a_failed_refresh_are_said(session, monkeypatch):
    """Mutations: no track_moves warning; the refresh warning without the name."""
    handle = _put(session)
    answer = session.set_zoom(handle, _positions(((5.0, 20.0), (6.0, 25.0))))
    (warning, stop) = answer["warnings"]
    sizes = _plain_stop_sizes(((5.0, 20.0), (6.0, 25.0)))
    assert stop == _stop_text(NAMES[:2], sizes)
    assert warning.startswith("track_moves: mid: total_track_mm is ")
    first, second = (row["total_track_mm"] for row in answer["positions"])
    assert f"{second:.10g}" in warning and f"{first:.10g}" in warning
    assert second - first == pytest.approx(6.0)

    monkeypatch.setattr(
        zoom_module, "refresh_paraxial", lambda lens, warns: warns.append("boom")
    )
    answer = session.set_zoom(handle, _positions(((5.0, 20.0), (6.0, 19.0))))
    assert answer["warnings"] == ["wide: boom", "mid: boom"]


def test_the_stop_on_surface_1_is_warned_of(session):
    lens = _base()
    lens.surfaces.stop_index = 1
    handle = _put(session, lens)
    assert session.set_zoom(handle, _positions())["warnings"][-1] == (
        ses._STOP_ON_SURFACE_1_WARNING
    )


def test_status_counts_positions_and_null_ends_the_zoom(session):
    handle = _zoom(session)
    plain = _put(session)
    rows = {row["handle"]: row for row in session.status()["handles"]}
    assert rows[handle]["zoom_positions"] == 3
    assert "zoom_positions" not in rows[plain]
    before = _bytes(session._get(handle))

    assert session.set_zoom(handle, None) == {
        "handle": handle,
        "positions": [],
        "warnings": [],
    }
    assert _bytes(session._get(handle)) == before
    assert handle not in session._zooms
    assert "diagnostics" in session.check_lens(handle)
    assert "zoom" not in session.describe_lens(handle)
    _refused(lambda: session.set_zoom(handle, None), "no_effect")
    assert "set_zoom" in ses._WATCH_LENS_TOOLS


def test_the_window_hears_of_the_zoom_and_of_a_refusal(tmp_path):
    """Mutations: set_zoom publishes no lens; the gate outside the published call."""
    viewer = FakeViewer(tmp_path)
    session = DesignSession(tmp_path)
    try:
        handle = _zoom(session)
        _refused(lambda: session.check_lens(handle), "unsupported_system")
        viewer.wait_for(
            lambda events: any(
                e.get("event") == "call" and e.get("tool") == "check_lens"
                for e in events
            ),
            timeout=20.0,
        )
        (call,) = [e for e in viewer.events if e.get("tool") == "check_lens"]
        assert (call["ok"], call["code"]) == (False, "unsupported_system")
        (lens,) = [e for e in viewer.events if e.get("event") == "lens"]
        assert (lens["tool"], lens["handle"]) == ("set_zoom", handle)
    finally:
        session.close()
        viewer.close()


# --- edits change every position -------------------------------------------------


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("set_surface", {"index": 1, "radius": 70.0}),
        ("set_surface", {"index": 3, "material": "N-SF11"}),
        ("set_surface", {"index": 1, "thickness": 6.0}),
        ("set_surface", {"index": 2, "radius": -300.0}),
        ("set_asphere", {"index": 1, "coefficients": [1e-7]}),
        (
            "set_system",
            {
                "aperture_type": "imageFNO",
                "aperture_value": 6.0,
                "field_type": "angle",
                "fields": [0.0, 2.0],
                "wavelengths": [0.5876],
                "primary_index": 0,
            },
        ),
    ],
)
def test_an_edit_of_the_zoom_is_an_edit_of_every_position(session, tool, arguments):
    """Mutations: the table holds its own lenses; the edit reaches position 0 only;
    no warning.
    """
    from optivibe_optiland.design.zoom import position_lens

    handle = _zoom(session)
    for index in range(3):
        session.first_order(handle, position=index)  # nothing may keep these
    answer = _strict(getattr(session, tool)(handle, **arguments))
    assert answer["warnings"] == [ZOOM_WARNING]
    for index, gaps in enumerate(GAPS):
        other = _plain(session, gaps)
        getattr(session, tool)(other, **arguments)
        view = position_lens(session._get(handle), session._zooms[handle], index)
        assert _bytes(view) == _bytes(session._get(other))
    plain = getattr(session, tool)(_plain(session, GAPS[1]), **arguments)
    assert plain["warnings"] == []


# --- reading a position ----------------------------------------------------------


def _criteria(root) -> str:
    row = {
        "class": "required",
        "comparator": "within",
        "sources": [{"section": "s", "quote": "q"}],
        "note": "",
    }
    spec = {
        "task_id": "zoom",
        "approved_by": None,
        "system": {
            "aperture_type": "FNO",
            "aperture_value": 5.0,
            "aperture_rel_tol": 0.02,
            "field_type": "angle",
            "field_max_deg": 3.0,
            "field_rel_tol": 0.01,
            "wavelengths_um": [0.4861, 0.5876, 0.6563],
            "primary_wavelength_um": 0.5876,
            "wavelength_weights": [1.0, 1.0, 1.0],
            "field_grid": [0.0, 1.0],
            "require_real_glass": True,
        },
        "criteria": [
            {
                **row,
                "id": "efl",
                "metric": "efl_mm",
                "field_fraction": None,
                "threshold": [1.0, 5000.0],
            }
        ],
    }
    (root / "crit.json").write_text(json.dumps(spec), encoding="utf-8")
    return "crit.json"


def _readers(session, root):
    path = _criteria(root)
    return {
        "first_order": lambda h, **k: session.first_order(h, **k),
        "evaluate": lambda h, **k: session.evaluate(h, ["efl_mm", "rms_spot_um"], **k),
        "grade": lambda h, **k: session.grade(h, path, **k),
        "render_layout": lambda h, **k: session.render_layout(h, **k),
        "verify_lens": lambda h, **k: session.verify_lens(h, **k),
    }


@pytest.mark.parametrize(
    "tool", ["first_order", "evaluate", "grade", "render_layout", "verify_lens"]
)
def test_a_position_reads_as_the_plain_lens_with_those_gaps(session, tmp_path, tool):
    """Mutations: position ignored; null another position; semi-apertures of
    position 0 kept.
    """
    read = _readers(session, tmp_path)[tool]
    handle = _zoom(session)

    def split(answer):
        if tool == "render_layout":
            summary, png = answer
            return dict(summary), png
        return dict(answer), None

    plains = [_plain(session, gaps) for gaps in GAPS]
    sizes = _largest([session.verify_lens(h) for h in plains])
    at_least = {int(surface): size for surface, size in sizes.items()}

    for index in (2, 1, 0):
        got, png = split(read(handle, position=index))
        _strict(got)
        assert got.pop("position") == {"index": index, "name": NAMES[index]}
        other = plains[index]
        want, want_png = split(read(other))
        assert "position" not in want
        if tool == "render_layout":
            assert got["disclosures"].pop() == DRAWN_ROW
        if tool in ("verify_lens", "grade"):
            assert got.pop("largest_semi_diameters") == sizes
            own = want["system"] if tool == "grade" else want
            lens = session._get(other)
            if tool == "grade":
                raw = (tmp_path / "crit.json").read_bytes()
                want = ses.assess.grade_result(lens, raw, "crit.json", at_least)
                judged = want["system"]
            else:
                judged = want = ses.assess.verify_result(lens, at_least)
            assert judged["semi_diameters"] == own["semi_diameters"]
        assert got == want
        assert png == want_png
    if tool != "verify_lens":
        got = split(read(handle))
        assert got[0]["position"] == {"index": 0, "name": "wide"}
        assert got == split(read(handle, position=0))

    plain = _put(session)
    text = _refused(lambda: read(plain, position=0), "bad_input")
    assert "no zoom" in text
    for bad in (True, False, 1.5, "1"):
        _refused(lambda bad=bad: read(handle, position=bad), "bad_input")
    for bad in (-1, 3):
        text = _refused(lambda bad=bad: read(handle, position=bad), "out_of_range")
        assert "0 wide, 1 mid, 2 tele" in text


def test_describe_lens_shows_the_table(session):
    """Mutations: no zoom key; position 0's gaps kept from the first set_zoom."""
    handle = _zoom(session)

    def table(gaps):
        return [
            {"index": i, "name": n, "gaps": {"2": two, "4": four}}
            for i, (n, (two, four)) in enumerate(zip(NAMES, gaps, strict=False))
        ]

    answer = _strict(session.describe_lens(handle))
    assert answer["zoom"] == table(GAPS)
    changed = ((9.0, 16.0), (11.0, 14.0))
    session.set_zoom(handle, _positions(changed))
    assert session.describe_lens(handle=handle)["zoom"] == table(changed)
    assert "zoom" not in session.describe_lens(_put(session))


# --- verify_lens over all positions ----------------------------------------------


def test_verify_lens_judges_every_position(session):
    """Mutation: position 0 only."""
    handle = _zoom(session)
    good = _strict(session.verify_lens(handle))
    assert set(good) == {
        "verdict",
        "why",
        "positions",
        "warnings",
        "largest_semi_diameters",
    }
    assert good["verdict"] == "pass", good["why"]
    assert good["why"] == "all 3 positions pass"
    one = session.verify_lens(_plain(session, GAPS[0]))
    for index, row in enumerate(good["positions"]):
        assert set(row) == {"index", "name", *one}
        assert (row["index"], row["name"]) == (index, NAMES[index])
        assert row["verdict"] == "pass"

    session.set_zoom(handle, _positions(((8.0, 17.0), (0.0, 25.0), (20.0, 5.0))))
    bad = _strict(session.verify_lens(handle))
    assert bad["verdict"] == "fail"
    assert [row["verdict"] for row in bad["positions"]] == ["pass", "fail", "pass"]
    assert bad["why"] == f"mid: {bad['positions'][1]['why']}"
    assert bad["warnings"] == [
        f"{row['name']}: {warning}"
        for row in bad["positions"]
        for warning in row["warnings"]
    ]


def test_the_verdicts_of_the_positions_combine(session, monkeypatch):
    """Mutations: refused beats fail; a refused position passes; a warning lost."""
    handle = _zoom(session)
    for verdicts, want in (
        (("pass", "refused", "fail"), "fail"),
        (("pass", "refused", "pass"), "refused"),
    ):
        left = iter(verdicts)

        def report(lens, at_least=None, beams=None, rim=None, left=left):
            verdict = next(left)
            return {"verdict": verdict, "why": f"w-{verdict}", "warnings": ["careful"]}

        monkeypatch.setattr(ses.assess, "verify_result", report)
        answer = session.verify_lens(handle)
        assert answer["verdict"] == want
        assert answer["why"] == "; ".join(
            f"{name}: w-{v}"
            for name, v in zip(NAMES, verdicts, strict=True)
            if v != "pass"
        )
        assert answer["warnings"] == [f"{name}: careful" for name in NAMES]


# --- the refusals of set_zoom ----------------------------------------------------


def _with(index, **change):
    positions = _positions()
    positions[index].update(change)
    return positions


def _gaps(*rows):
    return [{"name": n, "gaps": g} for n, g in zip(NAMES, rows, strict=False)]


def _many(count):
    return [
        {"name": f"p{i}", "gaps": {"2": 5.0 + i, "4": 20.0 - i}} for i in range(count)
    ]


BAD = [
    ("bad_input", "x", "list"),
    ("bad_input", {"name": "a"}, "list"),
    ("bad_input", [_positions()[0], "x"], "name and gaps"),
    ("bad_input", _with(1, extra=1), "name and gaps"),
    ("bad_input", [{"name": "a"}, {"name": "b"}], "name and gaps"),
    ("bad_input", _with(1, name=3), "name"),
    ("bad_input", _with(1, name="   "), "name"),
    ("bad_input", _with(1, name="x" * 33), "name"),
    ("bad_input", _with(1, name=" wide "), "twice"),
    ("bad_input", _with(1, gaps=[1, 2]), "gaps"),
    ("bad_input", _gaps({"02": 5, "4": 20}, {"02": 6, "4": 19}), "surface number"),
    ("bad_input", _gaps({" 2": 5}, {" 2": 6}), "surface number"),
    ("bad_input", _gaps({"two": 5}, {"two": 6}), "surface number"),
    ("bad_input", _gaps({2: 5}, {2: 6}), "surface number"),
    ("bad_input", _gaps({"2": "5"}, {"2": 6}), "finite number"),
    ("bad_input", _gaps({"2": float("nan")}, {"2": 6}), "finite number"),
    ("bad_input", _gaps({"2": float("inf")}, {"2": 6}), "finite number"),
    ("bad_input", _gaps({"2": 10**400}, {"2": 6}), "finite number"),
    ("bad_input", _gaps({"2": True}, {"2": 6}), "finite number"),
    ("bad_input", _gaps({"2": 5}, {"2": False}), "finite number"),
    ("bad_input", _gaps({"2": 5, "4": 20}, {"2": 6}), "same surfaces"),
    ("bad_input", _gaps({"2": 5}, {"4": 6}), "same surfaces"),
    ("bad_input", _gaps({"1": 4}, {"1": 6}), "glass"),
    ("bad_input", _gaps({"2": 5, "4": 20}, {"2": 6, "4": 20}), "does not"),
    ("out_of_range", _many(1), "2 to 8"),
    ("out_of_range", _many(9), "2 to 8"),
    ("out_of_range", _gaps({}, {}), "1 to 8"),
    (
        "out_of_range",
        _gaps({str(i): 1 for i in range(1, 10)}, {str(i): 2 for i in range(1, 10)}),
        "1 to 8",
    ),
    ("out_of_range", _gaps({"0": 5}, {"0": 6}), "from 1 to 7"),
    ("out_of_range", _gaps({"8": 5}, {"8": 6}), "from 1 to 7"),
    ("out_of_range", _gaps({"9" * 5000: 5}, {"9" * 5000: 6}), "from 1 to 7"),
    ("out_of_range", _gaps({"2": -0.5}, {"2": 6}), "below 0"),
]


@pytest.mark.parametrize("zoomed", [False, True], ids=["plain", "zoom"])
def test_every_refusal_leaves_lens_and_table(session, zoomed):
    """Mutations: a check dropped; the lens written before the checks."""
    handle = _zoom(session) if zoomed else _put(session)
    before = _bytes(session._get(handle))
    table = session._zooms.get(handle)
    for code, positions, said in BAD:
        text = _refused(lambda p=positions: session.set_zoom(handle, p), code)
        assert said in text, (positions, text)
        assert _bytes(session._get(handle)) == before, text
        assert session._zooms.get(handle) is table, text


def test_eight_positions_and_a_name_of_32_are_taken(session):
    handle = _put(session)
    positions = _many(8)
    positions[0]["name"] = "  " + "n" * 32 + "  "
    answer = session.set_zoom(handle, positions)
    assert len(answer["positions"]) == 8
    assert answer["positions"][0]["name"] == "n" * 32
    assert session._zooms[handle].names[0] == "n" * 32


def test_the_lens_itself_is_asked_after_the_handle_and_null(session):
    _refused(lambda: session.set_zoom("lens-9", None), "unknown_handle")
    empty = session.new_lens()["handle"]
    _refused(lambda: session.set_zoom(empty, None), "no_effect")
    _refused(lambda: session.set_zoom(empty, "x"), "no_stop")
    bare = _base()
    bare.aperture = None
    handle = _put(session, bare)
    _refused(lambda: session.set_zoom(handle, "x"), "unsupported_system")


def test_a_folded_lens_and_a_mirror_lens_are_unsupported(session, monkeypatch):
    handle = _put(session)
    before = _bytes(session._get(handle))
    monkeypatch.setattr(ses, "fold_note", lambda lens: "it is turned")
    text = _refused(
        lambda: session.set_zoom(handle, _positions()), "unsupported_system"
    )
    assert "it is turned" in text and ses.FOLD_FIX in text
    assert _bytes(session._get(handle)) == before
    monkeypatch.undo()

    mirrors = _put(session, _double())  # two folds, back along +z
    assert ses.fold_note(session._get(mirrors)) is None
    before = _bytes(session._get(mirrors))
    positions = _gaps({"3": 15.0}, {"3": 16.0})
    text = _refused(lambda: session.set_zoom(mirrors, positions), "unsupported_system")
    assert "global z" in text
    assert _bytes(session._get(mirrors)) == before
    assert mirrors not in session._zooms


# --- copy_lens -------------------------------------------------------------------


def test_a_copy_has_its_own_lens_and_table(session):
    """Mutation: the table not copied."""
    first = _zoom(session)
    second = session.copy_lens(first)["handle"]
    assert session.describe_lens(second)["zoom"] == session.describe_lens(first)["zoom"]

    table = session.describe_lens(first)["zoom"]
    session.set_zoom(second, _positions(((9.0, 16.0), (11.0, 14.0))))
    assert session.describe_lens(first)["zoom"] == table
    session.set_zoom(first, None)
    assert len(session.describe_lens(second)["zoom"]) == 2

    third = session.copy_lens(second)["handle"]
    before = _bytes(session._get(third))
    session.set_surface(second, 1, radius=70.0)
    assert _bytes(session._get(third)) == before
    kept = _bytes(session._get(second))
    session.set_surface(third, 1, radius=90.0)
    assert _bytes(session._get(second)) == kept


# --- set_surface on a zoom -------------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    [
        {"index": 2, "thickness": 7.0},
        {"index": 4, "thickness": 17.0},
        {"index": 2, "material": "N-BK7"},
        {"index": 4, "material": "N-SF11"},
    ],
)
def test_set_surface_leaves_the_moving_gaps_to_set_zoom(session, arguments):
    """Mutations: no refusal of the thickness; no refusal of the glass."""
    handle = _zoom(session)
    before = _bytes(session._get(handle))
    text = _refused(lambda: session.set_surface(handle, **arguments), "bad_input")
    if "thickness" in arguments:
        assert "set_zoom sets the moving gaps" in text
    else:
        assert "air" in text
    assert _bytes(session._get(handle)) == before


# --- the window's lens -----------------------------------------------------------


@pytest.fixture
def window(tmp_path):
    """A session with a viewer that answers every request with one plain lens."""
    wire = _plain_wire()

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
    yield session
    session.close()
    viewer.close()


def _plain_wire():
    lens = _base()
    lens.updater.set_radius(70.0, 1)
    return json.loads(json.dumps(ses.json_safe(lens.to_dict()), allow_nan=False))


def test_the_window_lens_is_plain_and_the_zooms_are_named(window):
    """Mutations: warned once only; warned only for a lens of the zoom; the pull
    made a zoom.
    """
    assert window.get_viewer_lens()["warnings"] == []
    first, second = _zoom(window), _zoom(window)
    before = _bytes(window._get(first))
    table = window._zooms[first]
    for _ in range(2):
        answer = _strict(window.get_viewer_lens())
        assert answer["warnings"] == [
            "zoom_not_taken: this handle is a plain lens without positions. The "
            "window shows one position of a zoom at most; the zooms of this session "
            f"({first}, {second}) are unchanged. If this lens came from one of them, "
            "set its positions again with set_zoom. Tell the user."
        ]
        assert answer["handle"] not in window._zooms
    assert _bytes(window._get(first)) == before
    assert window._zooms[first] is table


# --- pickups, and numbers that are not finite ------------------------------------


@pytest.mark.parametrize("offset", [9.0, 1.0], ids=["position 0", "position 1"])
def test_a_pickup_that_fits_one_position_only_is_refused(session, offset):
    """Mutation: the gaps read back at positions 1 and up only."""
    lens = _base()
    # the gap after 4 follows the gap after 2: it fits (8, 17) or (12, 13)
    lens.pickups.add(2, "thickness", 4, scale=1, offset=offset)
    handle = _put(session, lens)
    before = _bytes(session._get(handle))
    text = _refused(
        lambda: session.set_zoom(handle, _positions(GAPS[:2])), "optic_refused"
    )
    assert "surface 4" in text and "Fix: remove the pickup or solve" in text
    assert _bytes(session._get(handle)) == before
    assert handle not in session._zooms


def test_a_pickup_added_later_is_refused_when_the_position_is_read(session):
    """Mutation: no read back in position_lens."""
    handle = _zoom(session)
    session._get(handle).pickups.add(2, "thickness", 4, scale=1, offset=9.0)
    assert session.first_order(handle)["position"]["index"] == 0
    text = _refused(lambda: session.first_order(handle, 1), "optic_refused")
    assert "surface 4" in text and "13.0" in text and "21.0" in text


def test_a_number_that_is_not_finite_is_null(session, monkeypatch):
    real = Paraxial.f2

    def afocal(self):
        if float(np.ravel(self.optic.surfaces[2].thickness)[0]) == 12.0:
            return np.array([np.inf])
        return real(self)

    monkeypatch.setattr(Paraxial, "f2", afocal)
    handle = _put(session)
    answer = _strict(session.set_zoom(handle, _positions()))
    efl = [row["efl_mm"] for row in answer["positions"]]
    assert efl[1] is None and None not in (efl[0], efl[2])


# --- the published texts ---------------------------------------------------------


def test_first_order_keeps_optilands_text():
    from optiland.mcp.tools import LensSession

    ours = DesignSession.first_order.__doc__
    theirs = LensSession.first_order.__doc__.rstrip()
    assert ours.startswith(theirs)
    assert "position" in ours[len(theirs) :]


# --- an element has one size ------------------------------------------------------

# Three singlets on a zoom: the gaps after surfaces 2, 4 and 6.
NARROW = (0.3, 1.0, 60.0)  # a small air space s2-s3 and a small beam there
WIDE = (20.0, 60.0, 55.0)  # a large beam at surfaces 1 to 6
BLIND = (400.0, 60.0, 55.0)  # no ray gets through


def _case(gaps=NARROW) -> Optic:
    """Three singlets, EPD 6, stop on the third; fine at NARROW on its own."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=np.inf)
    add(index=1, radius=110, thickness=5, material="N-BK7")
    add(index=2, radius=-110, thickness=gaps[0])
    add(index=3, radius=-18, thickness=2, material="N-BK7")
    add(index=4, radius=32, thickness=gaps[1])
    add(index=5, radius=36, thickness=5, material="N-BK7", is_stop=True)
    add(index=6, radius=-36, thickness=gaps[2])
    add(index=7)
    lens.set_aperture("EPD", 6.0)
    lens.fields.set_type("angle")
    for angle in (0, 2, 3):
        lens.fields.add(y=angle)
    lens.wavelengths.add(0.5876, is_primary=True)
    lens.updater.update_paraxial()
    return lens


def _case_zoom(session, *gaps, names=None) -> str:
    names = names or [f"p{i}" for i in range(len(gaps))]
    handle = _put(session, _case(gaps[0]))
    session.set_zoom(
        handle,
        [
            {"name": n, "gaps": {"2": g[0], "4": g[1], "6": g[2]}}
            for n, g in zip(names, gaps, strict=True)
        ],
    )
    return handle


def _failed_checks(report) -> list[str]:
    return [c["name"] for c in report["checks"] if c["status"] == "fail"]


def _wide_air_height(session) -> str:
    """The height of the space s2-s3 with the beam of WIDE, as `why` says it."""
    semi = session.verify_lens(_put(session, _case(WIDE)))["semi_diameters"]
    return f"at semi-diameter {min(semi['2'], semi['3']):.3f} mm"


def _case_criteria(root) -> str:
    path = root / _criteria(root)
    spec = json.loads(path.read_text(encoding="utf-8"))
    spec["system"].update(
        aperture_type="EPD",
        aperture_value=6.0,
        wavelengths_um=[0.5876],
        wavelength_weights=[1.0],
    )
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path.name


def test_a_position_is_judged_with_the_sizes_of_all(session):
    """Mutations: the sizes of position 0 only, of the earlier positions only, or
    its own when a position is given.
    """
    height = _wide_air_height(session)
    assert session.verify_lens(_put(session, _case(NARROW)))["verdict"] == "pass"
    for gaps, narrow in (((NARROW, WIDE), 0), ((WIDE, NARROW), 1)):
        handle = _case_zoom(session, *gaps)
        answer = _strict(session.verify_lens(handle))
        assert answer["verdict"] == "fail"
        verdicts = [row["verdict"] for row in answer["positions"]]
        assert verdicts == (["fail", "pass"] if narrow == 0 else ["pass", "fail"])
        assert answer["why"].startswith(f"p{narrow}: ")
        alone = _strict(session.verify_lens(handle, position=narrow))
        for report in (answer["positions"][narrow], alone):
            assert report["verdict"] == "fail"
            assert _failed_checks(report) == ["edge_thickness_air_s2"]
            assert height in report["why"], report["why"]
        assert session.verify_lens(handle, position=1 - narrow)["verdict"] == "pass"


def test_a_bad_position_or_file_is_refused_before_a_position_is_traced(
    session, monkeypatch
):
    """Mutations: the sizes read before the position or the file is checked."""
    handle = _case_zoom(session, NARROW, WIDE)
    traced = []
    for name in ("trace_beams", "verify_system"):

        def spy(*args, real=getattr(design_verify, name), **kwargs):
            traced.append(1)
            return real(*args, **kwargs)

        monkeypatch.setattr(design_verify, name, spy)
    _refused(lambda: session.verify_lens(handle, position=2), "out_of_range")
    _refused(lambda: session.grade(handle, "none.json"), "not_found")
    assert traced == []
    session.verify_lens(handle)
    assert traced


def test_grade_judges_with_the_sizes_of_all(session, tmp_path):
    """Mutation: the sizes not handed on to the system check of grade."""
    path = _case_criteria(tmp_path)
    plain = session.grade(_put(session, _case(NARROW)), path)
    assert plain["system"]["verdict"] == "pass", plain["why"]
    assert "largest_semi_diameters" not in plain
    handle = _case_zoom(session, NARROW, WIDE)
    answer = _strict(session.grade(handle, path, position=0))
    assert answer["verdict"] == answer["system"]["verdict"] == "fail"
    assert _failed_checks(answer["system"]) == ["edge_thickness_air_s2"]
    assert [row["verdict"] for row in answer["rows"]] == ["refused"]
    assert answer["warnings"] == []


def _thin_element(gap: float) -> Optic:
    """A converging beam through a thin element whose faces meet at 7.7 mm."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=np.inf)
    add(index=1, radius=100, thickness=5, material="N-BK7", is_stop=True)
    add(index=2, radius=-100, thickness=gap)
    add(index=3, radius=60, thickness=1.0, material="N-BK7")
    add(index=4, radius=-60, thickness=40)
    add(index=5)
    lens.set_aperture("EPD", 20.0)
    lens.fields.set_type("angle")
    for angle in (0, 1):
        lens.fields.add(y=angle)
    lens.wavelengths.add(0.5876, is_primary=True)
    lens.updater.update_paraxial()
    return lens


def test_a_glass_edge_is_judged_with_the_sizes_of_all(session):
    """Mutation: the sizes handed to the air check only."""
    assert session.verify_lens(_put(session, _thin_element(60.0)))["verdict"] == "pass"
    handle = _put(session, _thin_element(60.0))
    session.set_zoom(
        handle,
        [{"name": "far", "gaps": {"2": 60.0}}, {"name": "near", "gaps": {"2": 5.0}}],
    )
    for report in session.verify_lens(handle)["positions"]:
        assert report["verdict"] == "fail"
        assert _failed_checks(report) == ["edge_thickness_s3"]


def test_the_report_keeps_its_own_sizes_and_the_largest_stand_apart(session, tmp_path):
    """Mutations: semi_diameters overwritten with the largest; no largest key."""
    path = _case_criteria(tmp_path)
    plain = [session.verify_lens(_put(session, _case(g))) for g in (NARROW, WIDE)]
    sizes = _largest(plain)
    # neither position is the largest everywhere
    assert all(sizes != report["semi_diameters"] for report in plain)

    handle = _case_zoom(session, NARROW, WIDE)
    answer = _strict(session.verify_lens(handle))
    assert answer["largest_semi_diameters"] == sizes
    for report, own in zip(answer["positions"], plain, strict=True):
        assert report["semi_diameters"] == own["semi_diameters"]
        assert "largest_semi_diameters" not in report
    for index, own in enumerate(plain):
        for got in (
            session.verify_lens(handle, position=index),
            session.grade(handle, path, position=index),
        ):
            assert got["largest_semi_diameters"] == sizes
        alone = session.verify_lens(handle, position=index)
        assert alone["semi_diameters"] == own["semi_diameters"]


def _missing(names: str) -> str:
    return (
        "zoom_sizes: not traced or judged, so without a beam in the sizes used "
        f"here: {names}."
    )


def test_a_position_without_a_trace_is_named_once(session, tmp_path):
    """Mutations: the missing positions not said, or said in every position."""
    path = _case_criteria(tmp_path)
    height = _wide_air_height(session)
    handle = _case_zoom(
        session, NARROW, BLIND, WIDE, BLIND, names=["p0", "b1", "p2", "b3"]
    )
    said = _missing("b1, b3")

    answer = _strict(session.verify_lens(handle))
    first = answer["positions"][0]
    assert answer["verdict"] == "fail"
    assert [row["verdict"] for row in answer["positions"]] == [
        "fail",
        "fail",
        "pass",
        "fail",
    ]
    assert answer["positions"][1]["semi_diameters"] == {}
    assert height in first["why"], first["why"]
    assert answer["warnings"][-1] == said
    assert sum("zoom_sizes" in w for w in answer["warnings"]) == 1
    for report in answer["positions"]:
        assert not any("zoom_sizes" in w for w in report["warnings"])

    alone = _strict(session.verify_lens(handle, position=0))
    assert height in alone["why"], alone["why"]
    assert alone["warnings"][-1] == said
    assert sum("zoom_sizes" in w for w in alone["warnings"]) == 1

    graded = _strict(session.grade(handle, path, position=0))
    assert height in graded["system"]["why"], graded["why"]
    assert graded["warnings"] == [said]
    assert not any("zoom_sizes" in w for w in graded["system"]["warnings"])


def test_the_picture_of_a_position_says_the_size_it_draws(session):
    """Mutations: no row; the row on a plain lens; the picture changed."""
    handle = _case_zoom(session, NARROW, WIDE)
    for index, gaps in enumerate((NARROW, WIDE)):
        summary, png = session.render_layout(handle, position=index)
        plain, plain_png = session.render_layout(_put(session, _case(gaps)))
        _strict(summary)
        assert summary["disclosures"] == [*plain["disclosures"], DRAWN_ROW]
        assert all(row["code"] != "zoom_sizes" for row in plain["disclosures"])
        assert png == plain_png
    summary, _ = session.render_layout(handle)
    assert summary["disclosures"][-1] == DRAWN_ROW


@pytest.mark.parametrize("aperture", [("EPD", 8.0), ("imageFNO", 5.0)])
def test_a_stop_that_changes_size_is_said(session, aperture):
    """Mutations: no stop_size; said before track_moves; more digits."""
    lens = _base()
    lens.set_aperture(*aperture)
    handle = _put(session, lens)
    gaps = ((8.0, 17.0), (12.0, 20.0), (20.0, 5.0))
    answer = _strict(session.set_zoom(handle, _positions(gaps)))
    sizes = _plain_stop_sizes(gaps, aperture)
    assert max(sizes) - min(sizes) > 0.01 * max(sizes)
    assert [w.split(":")[0] for w in answer["warnings"]] == [
        "track_moves",
        "stop_size",
    ]
    assert answer["warnings"][1] == _stop_text(NAMES, sizes)


def _stop_sizes(monkeypatch, sizes) -> None:
    """Give the stop these semi-apertures, keyed by the gap after surface 2."""
    real = zoom_module.refresh_paraxial

    def refresh(lens, warns):
        real(lens, warns)
        gap = float(np.ravel(lens.surfaces[2].thickness)[0])
        lens.surfaces[5].semi_aperture = sizes[gap]

    monkeypatch.setattr(zoom_module, "refresh_paraxial", refresh)


@pytest.mark.parametrize(
    ("sizes", "said"),
    [
        ((2.0, 2.0, 2.0), False),
        ((2.0, 2.019, 2.0), False),
        ((2.0, 2.03, 2.0), True),
        ((2.0, 2.014, 1.986), True),  # each within 1 % of the first
        ((99.0, 100.0, 100.0), False),  # 1 % of the largest, not of the smallest
    ],
    ids=["same", "under 1 %", "over 1 %", "the outer two", "1 %"],
)
def test_the_stop_size_limit_is_1_percent(session, monkeypatch, sizes, said):
    """Mutations: the limit 0 or 0.02; each position compared with the first."""
    _stop_sizes(monkeypatch, {two: s for (two, _), s in zip(GAPS, sizes, strict=True)})
    answer = session.set_zoom(_put(session), _positions())
    assert answer["warnings"] == ([_stop_text(NAMES, sizes)] if said else [])


@pytest.mark.parametrize("bad", [None, 0.0, -1.0, float("nan"), float("inf")])
def test_no_stop_size_without_a_size_at_every_position(session, monkeypatch, bad):
    """Mutation: a position without a size left out of the comparison."""
    _stop_sizes(monkeypatch, {GAPS[0][0]: 2.0, GAPS[1][0]: bad, GAPS[2][0]: 4.0})
    assert session.set_zoom(_put(session), _positions())["warnings"] == []


def test_no_stop_size_from_a_size_that_was_not_refreshed(session, monkeypatch):
    """Mutations: the warning of the refresh ignored; a failed refresh raised or
    reported when a position is read.
    """
    lens = _base()
    handle = _put(session, lens)
    updater = type(lens.updater)
    real = updater.update_paraxial

    def update(self):
        if float(np.ravel(self.optic.surfaces[2].thickness)[0]) == GAPS[1][0]:
            raise RuntimeError("boom")
        real(self)

    monkeypatch.setattr(updater, "update_paraxial", update)
    (warning,) = session.set_zoom(handle, _positions())["warnings"]
    assert warning.startswith("mid: update_paraxial failed: RuntimeError: boom")
    read = _strict(session.first_order(handle, 1))
    assert read["position"] == {"index": 1, "name": "mid"}
    assert "boom" not in json.dumps(read)


# --- save and load of a zoom -----------------------------------------------------


def _file_warning(count: int) -> str:
    return (
        f"zoom_file: this file holds {count} positions. load_lens reads it back as a "
        "zoom, and so does Optiland's MultiConfiguration; Optiland's window and "
        "load_optiland_file cannot open it. Tell the user."
    )


def _asphere(object_distance=np.inf) -> Optic:
    """The three-group lens with an even asphere on surface 1."""
    data = json.loads(json.dumps(_base().to_dict(), default=float))
    lens = Optic.from_dict(data)
    lens.surfaces.remove(1)
    lens.surfaces.add(
        index=1,
        surface_type="even_asphere",
        radius=80,
        thickness=4,
        material="N-BK7",
        coefficients=[0.0, 1.1e-7, 3e-10],
    )
    lens.updater.set_thickness(object_distance, 0)
    return lens


def _views(session, handle):
    lens, zoom = session._get(handle), session._zooms[handle]
    return [zoom_module.position_lens(lens, zoom, i) for i in range(len(zoom.names))]


def _dicts(session, handle) -> list[str]:
    return [
        json.dumps(view.to_dict(), sort_keys=True, default=float)
        for view in _views(session, handle)
    ]


def _efl(lens) -> float:
    return float(np.ravel(lens.paraxial.f2())[0])


@pytest.mark.parametrize(
    ("build", "evaluates"),
    [
        (_base, True),
        (_asphere, True),
        (lambda: _asphere(500.0), False),
    ],
    ids=["three groups", "asphere", "asphere, finite object"],
)
def test_a_zoom_is_saved_and_loaded_as_a_zoom(tmp_path, build, evaluates):
    """Mutations: links written; no key of ours; position 0 written for all;
    load_lens stores no table or drops the warnings of set_zoom.
    """
    first = DesignSession(tmp_path)
    handle = _put(first, build())
    first._get(handle).ray_tracer.set_aiming("robust")  # as a loaded lens has it
    made = first.set_zoom(handle, _positions())
    saved = _strict(first.save_lens(handle, "z.json"))
    assert set(saved) == {
        "path",
        "overwritten",
        "readback",
        "format",
        "warnings",
        "zoom_positions",
    }
    assert saved["format"] == "optiland-json"
    assert saved["zoom_positions"] == 3
    assert saved["warnings"] == [_file_warning(3)]

    data = json.loads((tmp_path / "z.json").read_text(encoding="utf-8"))
    assert set(data) == {"version", "configurations", "links", "optivibe_zoom"}
    assert data["links"] == []
    assert data["optivibe_zoom"] == {"names": list(NAMES), "surfaces": [2, 4]}
    planes = [
        i
        for i, s in enumerate(data["configurations"][0]["surface_group"]["surfaces"])
        if s.get("geometry", {}).get("type") == "Plane"
    ]
    assert 5 in planes
    for config in data["configurations"][1:]:
        for index in planes:
            geometry = config["surface_group"]["surfaces"][index]["geometry"]
            assert geometry["type"] == "Plane"

    second = DesignSession(tmp_path)
    loaded = _strict(second.load_lens(path="z.json"))
    other = loaded["handle"]
    assert loaded == {
        "handle": other,
        "num_surfaces": 9,
        "zoom_positions": 3,
        "warnings": made["warnings"],
    }
    assert made["warnings"], "a lens whose stop_size warning load_lens passes on"
    assert second._zooms[other].names == NAMES
    assert second.describe_lens(other)["zoom"] == first.describe_lens(handle)["zoom"]
    assert _dicts(second, other) == _dicts(first, handle)
    for index in range(3):
        assert second.first_order(other, index) == first.first_order(handle, index)
        if evaluates:
            names = ["efl_mm", "rms_spot_um"]
            assert second.evaluate(other, names, position=index) == first.evaluate(
                handle, names, position=index
            )

    theirs = MultiConfiguration.from_dict(data)
    assert_allclose(
        [_efl(lens) for lens in theirs.configurations],
        [_efl(view) for view in _views(first, handle)],
        rtol=1e-9,
        atol=0,
    )
    with pytest.raises(KeyError, match="aperture"):
        Optic.from_dict(data)
    with pytest.raises(KeyError, match="aperture"):
        load_optiland_file(str(tmp_path / "z.json"))


def test_a_loose_glass_of_a_zoom_file_is_warned_of(tmp_path):
    """Mutation: no loose-glass warnings for a zoom file."""
    lens = _base()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lens.updater.set_material(Material("n-bk"), 1)
    session = DesignSession(tmp_path)
    handle = _put(session, lens)
    session._get(handle).ray_tracer.set_aiming("robust")  # no aiming warning
    made = session.set_zoom(handle, _positions())
    session.save_lens(handle, "z.json")
    warnings_ = session.load_lens(path="z.json")["warnings"]
    assert warnings_[:-1] == made["warnings"]
    assert warnings_[-1].startswith('loose_glass: surface 1: "n-bk"')


def _saved(session, gaps=GAPS, names=NAMES, lens=None, name="z.json") -> dict:
    """Save a zoom and return the file as data."""
    handle = _put(session, lens)
    session.set_zoom(handle, _positions(gaps, names))
    session.save_lens(handle, name, overwrite=True)
    return json.loads((session.root / name).read_text(encoding="utf-8"))


def _fake_writer(monkeypatch, data) -> None:
    """Make the writer of a zoom file write ``data`` in place of its own."""

    def write(obj, path):
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(data(obj.to_dict()) if callable(data) else data, stream)

    monkeypatch.setattr(ses, "save_obj_to_json", write)


def _another_radius(data):
    data = copy.deepcopy(data)
    data["configurations"][1]["surface_group"]["surfaces"][1]["geometry"]["radius"] *= (
        1 + 1e-6
    )
    return data


@pytest.mark.parametrize(
    "other",
    [
        "radius",
        "names",
        "gaps",
        "surfaces",
        "gap 0",
        "unreadable",
    ],
)
def test_a_write_that_does_not_read_back_is_refused(tmp_path, monkeypatch, other):
    """Mutations: no read-back; names or gaps not compared with the session's;
    position 0's gaps not compared, or with a wider limit; the read-back after
    the replace.
    """
    session = DesignSession(tmp_path)
    if other == "radius":
        written = _another_radius
    elif other == "names":
        written = _saved(session, names=("wide", "mid", "long"), name="o.json")
    elif other == "gaps":
        moved = ((8.0, 17.0), (12.0 + 1e-6, 13.0 - 1e-6), (20.0, 5.0))
        written = _saved(session, moved, name="o.json")
    elif other == "gap 0":
        moved = ((8.0 + 1e-8, 17.0 - 1e-8), (12.0, 13.0), (20.0, 5.0))
        written = _saved(session, moved, name="o.json")
    elif other == "surfaces":
        # the lens's own gaps at 2 and 4, and one surface more that moves
        handle = _put(session)
        more = _positions()
        for i, position in enumerate(more):
            position["gaps"]["7"] = 50.0 + i
        session.set_zoom(handle, more)
        session.save_lens(handle, "o.json")
        written = json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))
    else:
        written = [1]
    handle = _zoom(session)
    target = tmp_path / "z.json"
    target.write_text("old", encoding="utf-8")
    files = _tree(tmp_path)
    _fake_writer(monkeypatch, written)
    text = _refused(
        lambda: session.save_lens(handle, "z.json", overwrite=True), "write_failed"
    )
    assert "does not read back" in text
    said = {
        "radius": "position 1 is not position 0 with other air gaps: "
        "/surface_group/surfaces/1/geometry/radius",
        "names": "its names or moving surfaces are not the lens's",
        "surfaces": "its names or moving surfaces are not the lens's",
        "gaps": "the gap after surface 2 at mid is not the lens's",
        "gap 0": "the gap after surface 2 at wide is not the lens's",
    }
    assert said.get(other, "") in text, text
    assert text.endswith(
        ". Fix: tell the user the reason; to keep position 0 alone: copy_lens, "
        "set_zoom with positions null, and save that"
    ), text
    assert target.read_text(encoding="utf-8") == "old"
    assert _tree(tmp_path) == files


def test_a_position_that_cannot_be_built_keeps_its_refusal(session, tmp_path):
    """Mutation: the position lenses built inside the writer's guard."""
    handle = _zoom(session)
    session._get(handle).pickups.add(2, "thickness", 4, scale=1, offset=9.0)
    _refused(lambda: session.save_lens(handle, "z.json"), "optic_refused")
    assert _tree(tmp_path) == []


@pytest.mark.parametrize(
    ("path", "suffix"),
    [
        ("a.zmx", ".zmx"),
        ("a.seq", ".seq"),
        ("a.len", ".len"),
        ("A.ZMX", ".zmx"),
        ("a.zmx/", ".zmx"),
        ("a.zmx/sub/..", ".zmx"),
        ("../a.seq", ".seq"),
        ("there.zmx", ".zmx"),
    ],
)
def test_a_zoom_is_not_saved_as_a_one_lens_format(session, tmp_path, path, suffix):
    """Mutations: the suffix of the raw text; the check after the path checks."""
    (tmp_path / "there.zmx").write_text("old", encoding="utf-8")
    handle = _zoom(session)
    files = _tree(tmp_path)
    text = _refused(lambda: session.save_lens(handle, path), "unsupported_system")
    assert text == (
        f"[unsupported_system] a {suffix} file would hold position 0 only. Fix: "
        "save as .json; or copy_lens, set_zoom with positions null, and save that"
    )
    assert _tree(tmp_path) == files
    assert (tmp_path / "there.zmx").read_text(encoding="utf-8") == "old"


def test_the_other_path_refusals_of_a_zoom_name_json_only(session, tmp_path):
    """Mutation: every suffix left open to a zoom."""
    handle = _zoom(session)
    for path in (3, "a\x00.zmx"):
        _refused(lambda path=path: session.save_lens(handle, path), "bad_input")
    text = _refused(lambda: session.save_lens(handle, "a.txt"), "bad_file_type")
    assert "only '.json' files are written here" in text
    assert _tree(tmp_path) == []
    assert session.save_lens(handle, "a.zmx.json")["zoom_positions"] == 3


def _at(data, *keys):
    for key in keys:
        data = data[key]
    return data


def _set(*keys, value):
    def change(data):
        _at(data, *keys[:-1])[keys[-1]] = value(data) if callable(value) else value

    return change


def _drop(*keys):
    def change(data):
        del _at(data, *keys[:-1])[keys[-1]]

    return change


def _config(index, *keys):
    return ("configurations", index, *keys)


def _surface(index, surface, *keys):
    return _config(index, "surface_group", "surfaces", surface, *keys)


def _own(key, value):
    return _set("optivibe_zoom", key, value=value)


def _every(change):
    def every(data):
        for config in data["configurations"]:
            change(config)

    return every


def _count(number):
    def change(data):
        first = data["configurations"][0]
        data["configurations"] = [copy.deepcopy(first) for _ in range(number)]
        data["optivibe_zoom"]["names"] = [f"p{i}" for i in range(number)]

    return change


def _pickup(config):
    """A pickup the values of the lens already satisfy: -400 = -5 * 80."""
    config["pickups"] = [
        {
            "source_surface_idx": 1,
            "attr_type": "radius",
            "target_surface_idx": 2,
            "scale": -5,
            "offset": 0,
        }
    ]


def _solve(config):
    """A solve the values of the lens already satisfy, in front of the gaps."""
    lens = Optic.from_dict(config)
    height = float(np.ravel(lens.paraxial.marginal_ray()[0][2])[0])
    config["solves"] = {
        "solves": [
            {
                "type": "MarginalRayHeightThicknessSolve",
                "surface_idx": 2,
                "height": height,
            }
        ]
    }


_GLASS = _surface(1, 3, "material_post", "name")
_RADIUS = _surface(1, 3, "geometry", "radius")
_R6 = _surface(1, 1, "geometry", "coefficients", 2)
_Z = _surface(0, 3, "geometry", "cs", "z")


def _path(keys) -> str:
    return "position {} is not position 0 with other air gaps: /{}".format(
        keys[1], "/".join(str(k) for k in keys[2:])
    )


def _two_keys(data):
    """Change the aperture of position 1 and add many keys that sort after it."""
    config = data["configurations"][1]
    config["aperture"]["value"] = 7.0
    config.update({f"z{i:02d}": 1 for i in range(40)})


_LINKED = "configuration {}: pickups and solves must be there and empty"


# name: (change of the file, words the refusal holds)
BAD_FILES = {
    "link": (_set("links", value=[[1, 0, 0]]), "links"),
    "link on 0": (_set("links", value=[[0, 0, 1]]), "links"),
    "glass": (_set(*_GLASS, value="N-SF11"), _path(_GLASS)),
    "radius": (_set(*_RADIUS, value=lambda d: _at(d, *_RADIUS) * (1 + 1e-6)), None),
    "r^6": (_set(*_R6, value=5e-10), _path(_R6)),
    "lens name": (_set(*_config(1, "name"), value="x"), _path(_config(1, "name"))),
    "field": (
        _set(*_config(1, "fields", "fields", 1, "y"), value=2.5),
        "/fields/fields/1/y",
    ),
    "one field more": (
        lambda d: _at(d, *_config(1, "fields", "fields")).append(
            _at(d, *_config(1, "fields", "fields", 1))
        ),
        _path(_config(1, "fields", "fields")),
    ),
    "aperture": (
        _set(*_config(1, "aperture", "value"), value=7.0),
        _path(_config(1, "aperture", "value")),
    ),
    "a key less": (
        _drop(*_config(2, "fields", "telecentric")),
        _path(_config(2, "fields", "telecentric")),
    ),
    "0 for false": (
        _set(*_surface(1, 1, "is_stop"), value=0),
        _path(_surface(1, 1, "is_stop")),
    ),
    "400 digits, 1": (_set(*_RADIUS, value=10**400), _path(_RADIUS)),
    "400 digits, 0": (
        _set(*_surface(0, 3, "geometry", "radius"), value=10**400),
        "configuration 0",
    ),
    "pickup on 1": (
        lambda d: _pickup(d["configurations"][1]),
        _LINKED.format(1),
    ),
    "pickup on all": (_every(_pickup), _LINKED.format(0)),
    "solve on all": (_every(_solve), _LINKED.format(0)),
    "no pickups": (_drop(*_config(1, "pickups")), _LINKED.format(1)),
    "pickups null": (_set(*_config(1, "pickups"), value=None), _LINKED.format(1)),
    "no solves": (_drop(*_config(1, "solves")), _LINKED.format(1)),
    "solves null": (_set(*_config(1, "solves"), value=None), _LINKED.format(1)),
    "a leading blank": (_own("names", [" wide", "mid", "tele"]), "names"),
    "two keys differ": (_two_keys, _path(_config(1, "aperture", "value"))),
    "a surface less": (
        _drop(*_surface(1, 7)),
        "configuration 1 has 8 surfaces, not 9",
    ),
    "version missing": (_drop("version"), "keys"),
    "version 2": (_set("version", value=2), "version"),
    "version true": (_set("version", value=True), "version"),
    "version 1.0": (_set("version", value=1.0), "version"),
    "links missing": (_drop("links"), "keys"),
    "links null": (_set("links", value=None), "links"),
    "links {}": (_set("links", value={}), "links"),
    "one more key": (_set("note", value=1), "keys"),
    "a blank": (_own("names", ["wide", "mid ", "tele"]), "names"),
    "no list": (_set("configurations", value={"a": 1}), "configurations"),
    "empty": (_set("configurations", value=[]), "configurations"),
    "no dict": (_set("configurations", value=[1, 2, 3]), "configurations"),
    "one, three names": (
        lambda d: d["configurations"].__delitem__(slice(1, 3)),
        "names",
    ),
    "ours no dict": (_set("optivibe_zoom", value=[1]), "optivibe_zoom"),
    "no names": (_drop("optivibe_zoom", "names"), "optivibe_zoom"),
    "no surfaces": (_drop("optivibe_zoom", "surfaces"), "optivibe_zoom"),
    "ours more": (_own("other", 1), "optivibe_zoom"),
    "names text": (_own("names", "abc"), "names"),
    "names short": (_own("names", ["wide", "mid"]), "names"),
    "names number": (_own("names", ["wide", 2, "tele"]), "names"),
    "surfaces text": (_own("surfaces", "24"), "surfaces"),
    "surfaces a number": (_own("surfaces", 2), "surfaces must be"),
    "a number": (_set("configurations", value=5), "configurations is not a list"),
    "no surface_group": (
        _drop(*_config(1, "surface_group")),
        "configuration 1 has no surfaces",
    ),
    "no thickness": (
        _drop(*_surface(1, 2, "thickness")),
        "the zoom file could not be read: KeyError",
    ),
    "surfaces true": (_own("surfaces", [True, 2, 4]), "surfaces"),
    "surfaces 2.0": (_own("surfaces", [2.0, 4]), "surfaces"),
    "surfaces down": (_own("surfaces", [4, 2]), "surfaces"),
    "surfaces twice": (_own("surfaces", [2, 2, 4]), "surfaces"),
    "surfaces none": (_own("surfaces", []), "surfaces"),
    "surface 0": (_own("surfaces", [0, 2, 4]), "surfaces"),
    "surface 8": (_own("surfaces", [2, 4, 8]), "surfaces"),
    "unknown key in 0": (
        _set(*_config(0, "extra"), value=1),
        _path(_config(0, "extra")),
    ),
    "z in 0": (
        _set(*_Z, value=lambda d: _at(d, *_Z) + 1e-3),
        _path(_Z),
    ),
}
# The refusals that are set_zoom's own, with its codes and texts.
BAD_ZOOMS = {
    "of one": (_count(1), "out_of_range", "2 to 8 positions, got 1"),
    "of nine": (_count(9), "out_of_range", "2 to 8 positions, got 9"),
    "gap below 0": (
        _set(*_surface(1, 2, "thickness"), value=-1.0),
        "out_of_range",
        "below 0",
    ),
    "equal gaps": (
        lambda d: d.__setitem__(
            "configurations",
            [copy.deepcopy(d["configurations"][0]) for _ in range(3)],
        ),
        "bad_input",
        "does not",
    ),
    "one name twice": (_own("names", ["a", "a", "b"]), "bad_input", "twice"),
}


@pytest.fixture(scope="module")
def zoom_file(tmp_path_factory):
    """The file of a zoom with an even asphere, as data."""
    session = DesignSession(tmp_path_factory.mktemp("zoom_file"))
    with ses.numpy_backend():
        lens = _asphere()
        lens.set_aperture("EPD", 6.0)
        return _saved(session, lens=lens)


def _load(tmp_path, data):
    (tmp_path / "bad.json").write_text(json.dumps(data), encoding="utf-8")
    session = DesignSession(tmp_path)
    return session, session.load_lens(path="bad.json")


@pytest.mark.parametrize("case", [*BAD_FILES, *BAD_ZOOMS])
def test_a_zoom_file_that_save_lens_did_not_write_is_refused(tmp_path, zoom_file, case):
    """Mutations: each check of read_zoom left out; position 0 not compared; an
    absolute tolerance; a bool taken for a number.
    """
    if case in BAD_FILES:
        change, words = BAD_FILES[case]
        code = "unsupported_system"
        if words is None:
            words = _path(_RADIUS)
    else:
        change, code, words = BAD_ZOOMS[case]
    data = copy.deepcopy(zoom_file)
    change(data)
    (tmp_path / "bad.json").write_text(json.dumps(data), encoding="utf-8")
    session = DesignSession(tmp_path)
    text = _refused(lambda: session.load_lens(path="bad.json"), code)
    assert words in text, text
    if case != "no thickness":  # a refusal of read_zoom is not wrapped again
        assert "the zoom file could not be read:" not in text, text
    if code == "unsupported_system":
        assert text.endswith(
            "Fix: load a zoom file written by save_lens, or load one lens and use "
            "set_zoom"
        ), text
    assert session._lenses == {} and session._zooms == {}


@pytest.mark.parametrize(
    "change",
    [
        lambda d: None,
        _set(*_RADIUS, value=lambda d: _at(d, *_RADIUS) * (1 + 1e-10)),
        _set(*_surface(1, 1, "geometry", "radius"), value=80),
        _set(*_surface(0, 1, "geometry", "cs", "z"), value=5e-10),
        _set(*_surface(1, 8, "thickness"), value=5e-10),
    ],
    ids=["as written", "1e-10 relative", "80 for 80.0", "z 5e-10", "gap 5e-10"],
)
def test_a_zoom_file_within_the_tolerance_is_taken(tmp_path, zoom_file, change):
    """Mutations: exact comparison only; no 1e-9 mm for thickness and z."""
    data = copy.deepcopy(zoom_file)
    change(data)
    _, loaded = _load(tmp_path, data)
    assert loaded["zoom_positions"] == 3


# --- a file of 0.7.1 and the keys a lens has besides --------------------------


def _file_of_071() -> dict:
    """A Cooke triplet with two positions, as save_lens wrote it on 0.7.1."""
    path = Path(__file__).parent / "files" / "zoom_071.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_a_zoom_file_of_071_loads_with_its_names_and_gaps(tmp_path):
    """Mutation (on a later Optiland): the rule for a None key left out."""
    session, loaded = _load(tmp_path, _file_of_071())
    table = session.describe_lens(loaded["handle"])["zoom"]
    assert [row["name"] for row in table] == ["wide", "tele"]
    assert [row["gaps"] for row in table] == [
        pytest.approx({"2": 6.0, "4": 4.7}),
        pytest.approx({"2": 9.0, "4": 7.0}),
    ]


@pytest.mark.parametrize(
    ("change", "keys"),
    [
        (_set, ("geometry", "radius")),
        (_set, ("material_post", "name")),
        (_drop, ("geometry", "conic")),
        (_drop, ("thickness",)),
        (_set, ("later_key",)),
    ],
    ids=["radius", "glass", "no conic", "no thickness", "a None key more"],
)
def test_a_changed_file_of_071_is_refused_with_the_path(tmp_path, change, keys):
    """Mutations: every key the file lacks passed; a None key that only the file
    has passed as well.
    """
    keys = _surface(1, 1, *keys)
    data = _file_of_071()
    if change is _drop:
        _drop(*keys)(data)
    else:
        new = {"radius": 23.0, "name": "N-BK7", "later_key": None}[keys[-1]]
        _set(*keys, value=new)(data)
    (tmp_path / "bad.json").write_text(json.dumps(data), encoding="utf-8")
    session = DesignSession(tmp_path)
    text = _refused(lambda: session.load_lens(path="bad.json"), "unsupported_system")
    assert _path(keys) + ". Fix:" in text, text


@pytest.mark.parametrize("value", [0.0, False, "", []], ids=repr)
def test_only_a_none_key_that_the_file_lacks_is_no_difference(value):
    """Mutations: the rule left out; every key the file lacks passed; ``not``
    in place of ``is None``; a None key that only the file has passed as well;
    a key that both have passed when the lens holds None; ``return None`` in
    place of ``continue``.
    """
    difference = zoom_module._difference
    short = {"a": 1}
    assert difference({"a": 1, "b": None}, short) is None
    assert difference({"a": 1, "b": value}, short) == "/b"
    assert difference(short, {"a": 1, "b": None}) == "/b"
    assert difference({"a": 1, "b": None}, {"a": 1, "b": value}) == "/b"
    assert difference({"s": [{"a": 1, "b": None}]}, {"s": [short]}) is None
    assert difference({"s": [{"a": 1, "b": value}]}, {"s": [short]}) == "/s/0/b"
    assert difference({"s": [short]}, {"s": [{"a": 1, "b": None}]}) == "/s/0/b"
    held = {"s": [{"a": 1, "b": value}]}
    assert difference({"s": [{"a": 1, "b": None}]}, held) == "/s/0/b"
    assert difference({"a": None, "b": 1}, {"b": 2}) == "/b"
    assert difference({"s": [{"a": None, "b": 1}]}, {"s": [{"b": 2}]}) == "/s/0/b"


def test_only_the_kind_of_an_ideal_lens_that_the_file_lacks_is_no_difference():
    """Mutations: the rule left out; the rule for every key; for every kind; a
    kind that is null in the file taken as missing.
    """
    difference = zoom_module._difference
    ideal = {"a": 1, "surface_type": "paraxial"}
    assert difference(ideal, {"a": 1}) is None
    assert difference({"s": [ideal]}, {"s": [{"a": 1}]}) is None
    assert difference({"radius": 50.0}, {}) == "/radius"
    assert difference({"surface_type": "standard"}, {}) == "/surface_type"
    assert difference(ideal, {"a": 1, "surface_type": "standard"}) == "/surface_type"
    assert difference(ideal, {"a": 1, "surface_type": None}) == "/surface_type"


# An ideal lens of 60 mm, 10 mm to the stop, then a glass lens (n = 1.5, R = 40
# on its front: 80 mm, principal plane there) at g = 15 or 40 mm behind the stop:
# f = 60 * 80 / (60 + 80 - (10 + g)); the stop's semi-diameter is f / 5 / 2 (the
# image F/5 beam) * (1 - 10 / 60).
_IDEAL_EFL = [4800 / 115, 4800 / 90]
_IDEAL_STOP = (
    "stop_size: the stop's semi-diameter is wide 3.478, tele 4.444 mm, so it needs "
    "an iris that changes with the zoom."
)


def _ideal_zoom_of_071() -> dict:
    """The zoom of that lens, as save_lens wrote it on 0.7.1."""
    path = Path(__file__).parent / "files" / "zoom_ideal_071.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "surface_type" not in path.read_text(encoding="utf-8")
    return data


def _efls(session, handle) -> list[float]:
    return [
        session.evaluate(handle, ["efl_mm"], position=i)["rows"][0]["value"]
        for i in (0, 1)
    ]


def test_a_zoom_file_with_an_ideal_lens_keeps_its_focal_lengths(tmp_path):
    """Mutations: the call in read_zoom left out; on a later Optiland, the rule
    for a surface_type the file lacks left out.
    """
    session, loaded = _load(tmp_path, _ideal_zoom_of_071())
    assert loaded["zoom_positions"] == 2
    assert loaded["warnings"] == [_IDEAL_STOP]
    assert _efls(session, loaded["handle"]) == pytest.approx(_IDEAL_EFL, rel=1e-6)


def test_a_zoom_with_an_ideal_lens_is_saved_and_loaded_the_same(tmp_path):
    """Mutation: the call in read_zoom left out."""
    session, loaded = _load(tmp_path, _ideal_zoom_of_071())
    session.save_lens(loaded["handle"], "again.json")
    again = session.load_lens(path="again.json")
    assert again["warnings"] == loaded["warnings"] == [_IDEAL_STOP]
    assert _efls(session, again["handle"]) == pytest.approx(_IDEAL_EFL, rel=1e-6)


def _thicknesses(*values) -> dict:
    return {"surface_group": {"surfaces": [{"thickness": v} for v in values]}}


def test_only_a_stored_0_for_the_object_is_no_difference():
    """Mutations: the second rule left out; the second rule for every surface;
    ``held <= 0``; a float 0 only; the rule for every value of the object's surface.
    """
    difference = zoom_module._difference
    object_path = "/surface_group/surfaces/0/thickness"
    for built in (np.inf, 200.0):
        assert difference(_thicknesses(built), _thicknesses(0.0)) is None
        assert difference(_thicknesses(built), _thicknesses(0)) is None
        assert difference(_thicknesses(built), _thicknesses(-5.0)) == object_path
        assert difference(_thicknesses(built), _thicknesses(5.0)) == object_path
    assert difference(_thicknesses(0.0), _thicknesses(5.0)) == object_path
    assert difference(_thicknesses(200.0), _thicknesses(False)) == object_path
    assert difference(_thicknesses(1.0, 200.0), _thicknesses(1.0, 0.0)) == (
        "/surface_group/surfaces/1/thickness"
    )
    near, moved = (
        {"surface_group": {"surfaces": [{"geometry": {"cs": {"z": z}}}]}}
        for z in (-200.0, 0.0)
    )
    assert difference(near, moved) == "/surface_group/surfaces/0/geometry/cs/z"


def test_a_file_of_multiconfiguration_itself_is_refused(tmp_path):
    lens = _base()
    theirs = MultiConfiguration(lens)
    theirs.add_configuration()
    theirs.set_thickness(2, 9.0, [1])
    save_obj_to_json(theirs, str(tmp_path / "theirs.json"))
    session = DesignSession(tmp_path)
    text = _refused(lambda: session.load_lens(path="theirs.json"), "unsupported_system")
    assert "keys" in text and "optivibe_zoom" in text
    assert session._lenses == {}


# --- a plain lens is saved and loaded as a plain lens ----------------------------


def test_a_plain_json_keeps_its_keys_and_bytes(session, tmp_path):
    """Mutation: every .json file read or written as a zoom file."""
    handle = _put(session)
    saved = session.save_lens(handle, "plain.json")
    assert set(saved) == {"path", "overwritten", "readback", "format", "warnings"}
    assert saved["warnings"] == []
    save_optiland_file(session._get(handle), str(tmp_path / "theirs.json"))
    assert (tmp_path / "plain.json").read_bytes() == (
        tmp_path / "theirs.json"
    ).read_bytes()
    loaded = session.load_lens(path="plain.json")
    assert set(loaded) == {"handle", "num_surfaces", "warnings"}
    assert loaded["handle"] not in session._zooms
    for text, error in (("[1]", AttributeError), ("{", json.JSONDecodeError)):
        (tmp_path / "broken.json").write_text(text, encoding="utf-8")
        with pytest.raises(error):
            session.load_lens(path="broken.json")


# --- the sizes of the beam that fills the real stop -------------------------------

NARROW_ONLY = "only the sizes of the paraxial aiming, whose beam can be narrower."
MISSING_B = "not traced or judged, so without a beam in the sizes used here: b."


def _cooke_zoom(session) -> str:
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    # the sizes these tests name are those of paraxial aiming
    session._get(handle).ray_tracer.set_aiming("paraxial")
    session.set_zoom(
        handle,
        [{"name": n, "gaps": {"2": g}} for n, g in zip("abc", (6.0, 6.5, 7.0))],
    )
    return handle


def _lose(monkeypatch, *lost):
    """The trace of these (gap after surface 2, aiming) pairs fails."""
    real = design_verify._trace_all

    def trace_all(lens, wavelengths, primary):
        traces = real(lens, wavelengths, primary)
        gap = float(lens.surfaces[2].thickness)
        if (gap, lens.ray_tracer.ray_aiming_config["mode"]) in lost:
            traces.failures.append(design_verify.Check("trace_error", "fail", "lost"))
        return traces

    monkeypatch.setattr(design_verify, "_trace_all", trace_all)


def _entries(answer) -> list[str]:
    return [w for w in answer["warnings"] if w.startswith("zoom_sizes:")]


def test_the_largest_sizes_are_those_of_the_beam_that_fills_the_stop(session):
    """Mutation: the zoom's sizes traced with the paraxial aiming."""
    lens = CookeTriplet()
    lens.updater.set_thickness(7.0, 2)
    sizes = {}
    for mode in ("paraxial", "robust"):
        lens.ray_tracer.set_aiming(mode)
        with ses.numpy_backend():
            traces = design_verify._trace_all(lens, [0.48, 0.55, 0.65], 0.55)
        sizes[mode] = traces.radii[1]
    assert sizes["robust"] > 1.05 * sizes["paraxial"]
    answer = _strict(session.verify_lens(_cooke_zoom(session)))
    assert answer["largest_semi_diameters"]["1"] == pytest.approx(sizes["robust"])
    assert _entries(answer) == []


@pytest.mark.parametrize("first_too", [False, True], ids=["c", "a_and_c"])
def test_another_position_with_paraxial_sizes_only_is_named(
    session, monkeypatch, tmp_path, first_too
):
    """Mutations: not named; named for itself or without a position of verify_lens;
    two entries; grade without a position silent, or naming position 0.
    """
    handle = _cooke_zoom(session)
    path = _criteria(tmp_path)
    lost = [(6.5, "paraxial"), (7.0, "robust")]
    if first_too:
        lost.append((6.0, "robust"))
    _lose(monkeypatch, *lost)
    missing = f"zoom_sizes: {MISSING_B}"

    every = session.verify_lens(handle)
    assert _entries(every) == [missing]
    assert len(every["warnings"]) > 1 and every["warnings"][-1] == missing
    assert any(w.startswith("c: real_aiming: ") for w in every["warnings"])

    seen_from_a = [f"{missing} c: {NARROW_ONLY}"]
    seen_from_c = [f"{missing} a: {NARROW_ONLY}" if first_too else missing]
    assert _entries(session.verify_lens(handle, position=0)) == seen_from_a
    third = session.verify_lens(handle, position=2)
    assert _entries(third) == seen_from_c
    assert len(third["warnings"]) > 1 and third["warnings"][-1] == seen_from_c[0]
    assert _entries(session.grade(handle, path)) == seen_from_a
    assert _entries(session.grade(handle, path, position=0)) == seen_from_a
    last = session.grade(handle, path, position=2)
    assert _entries(last) == seen_from_c
    assert any(w.startswith("real_aiming: ") for w in last["system"]["warnings"])


@pytest.mark.parametrize(
    "narrow, asked, named",
    [((7.0,), 0, "c"), ((6.0, 6.5), 2, "a, b")],
    ids=["one", "two"],
)
def test_paraxial_sizes_are_named_when_no_position_is_missing(
    session, monkeypatch, tmp_path, narrow, asked, named
):
    """Mutations: the sentence only beside a missing position; one name only."""
    handle = _cooke_zoom(session)
    _lose(monkeypatch, *[(gap, "robust") for gap in narrow])
    entry = [f"zoom_sizes: {named}: {NARROW_ONLY}"]
    assert _entries(session.verify_lens(handle, position=asked)) == entry
    graded = session.grade(handle, _criteria(tmp_path), position=asked)
    assert _entries(graded) == entry


# --- insert, remove and scale ----------------------------------------------------


def _table_of(session, handle):
    zoom = session._zooms[handle]
    return zoom.surfaces, session.describe_lens(handle)["zoom"]


def _new_surface(index):
    return {"index": index, "radius": 200.0, "thickness": 1.5, "material": "air"}


@pytest.mark.parametrize(
    ("tool", "arguments", "surfaces"),
    [
        ("insert_surface", _new_surface(1), (3, 5)),
        ("insert_surface", _new_surface(2), (3, 5)),
        ("insert_surface", _new_surface(3), (2, 5)),
        ("insert_surface", _new_surface(4), (2, 5)),
        ("insert_surface", _new_surface(5), (2, 4)),
        ("insert_surface", _new_surface(8), (2, 4)),
        ("remove_surface", {"index": 1}, (1, 3)),
        ("remove_surface", {"index": 3}, (2, 3)),
        ("remove_surface", {"index": 6}, (2, 4)),
        ("remove_surface", {"index": 7}, (2, 4)),
    ],
)
def test_an_insert_or_a_removal_keeps_every_position(
    session, tool, arguments, surfaces
):
    """Mutations: a number not shifted; `>` for `>=`; surfaces shifted, gaps not."""
    handle = _zoom(session)
    answer = _strict(getattr(session, tool)(handle, **arguments))
    assert ZOOM_WARNING in answer["warnings"]
    moving, rows = _table_of(session, handle)
    assert moving == surfaces
    assert [row["gaps"] for row in rows] == [
        {str(surfaces[0]): two, str(surfaces[1]): four} for two, four in GAPS
    ]
    for index, gaps in enumerate(GAPS):
        other = _plain(session, gaps)
        getattr(session, tool)(other, **arguments)
        view = zoom_module.position_lens(
            session._get(handle), session._zooms[handle], index
        )
        plain = session._get(other)
        assert _bytes(view) == _bytes(plain)
        assert_allclose(_efl(view), _efl(plain), rtol=1e-9, atol=0)


@pytest.mark.parametrize(
    ("index", "code"), [(2, "bad_input"), (4, "bad_input"), (5, "stop_remove")]
)
def test_a_moving_surface_and_the_stop_are_not_removed(session, index, code):
    """Mutation: a surface whose gap moves removed."""
    handle = _zoom(session)
    before = _bytes(session._get(handle))
    table = session._zooms[handle]
    text = _refused(lambda: session.remove_surface(handle, index), code)
    if code == "bad_input":
        assert text == (
            f"[bad_input] the gap after surface {index} moves in this zoom, so the "
            "surface cannot be removed. Fix: end the zoom with set_zoom and "
            "positions null, remove the surface, then set the positions again"
        )
    assert _bytes(session._get(handle)) == before
    assert session._zooms[handle] is table


def test_the_stop_is_refused_first_when_its_own_gap_moves(session):
    """Mutation: the moving surface looked at before the stop."""
    handle = _put(session)
    session.set_zoom(
        handle,
        [{"name": "a", "gaps": {"5": 1.0}}, {"name": "b", "gaps": {"5": 3.0}}],
    )
    _refused(lambda: session.remove_surface(handle, 5), "stop_remove")


_EDITS = [
    ("insert_surface", _new_surface(1)),
    ("remove_surface", {"index": 1}),
    ("scale_lens", {"efl": 80.0}),
]


@pytest.mark.parametrize(
    ("tool", "arguments", "nth", "position"),
    # scale_lens builds a position for its rows first, then in _finish_edit
    [
        (*_EDITS[0], 1, 1),
        (*_EDITS[0], 1, 2),
        (*_EDITS[1], 1, 1),
        (*_EDITS[1], 1, 2),
        (*_EDITS[2], 1, 1),
        (*_EDITS[2], 2, 1),
        (*_EDITS[2], 2, 2),
    ],
)
def test_a_position_that_cannot_be_built_leaves_lens_and_table(
    session, monkeypatch, tool, arguments, nth, position
):
    """Mutations: the lens stored before the positions are built; the table
    stored before them; no _zoom_errors; the last position not built.
    """
    handle = _zoom(session)
    before = _bytes(session._get(handle))
    table = session._zooms[handle]
    assert len(table.names) == 3
    real = ses.position_lens
    calls = []

    def build(lens, zoom, index):
        if index == position:
            calls.append(1)
            if len(calls) == nth:
                raise zoom_module.ZoomGapError("no gap")
        return real(lens, zoom, index)

    monkeypatch.setattr(ses, "position_lens", build)
    text = _refused(
        lambda: getattr(session, tool)(handle, **arguments), "optic_refused"
    )
    assert "no gap" in text
    assert len(calls) == nth
    assert _bytes(session._get(handle)) == before
    assert session._zooms[handle] is table


def test_a_zoom_edit_that_does_not_check_leaves_lens_and_table(
    session, monkeypatch
):
    """Mutation: the table stored before the check."""
    handle = _zoom(session)
    before = _bytes(session._get(handle))
    table = session._zooms[handle]

    def check_lens(handle):
        raise RuntimeError("no check")

    monkeypatch.setattr(session, "check_lens", check_lens)
    text = _refused(
        lambda: session.insert_surface(**_new_surface(1), handle=handle),
        "optic_refused",
    )
    assert "no check" in text
    assert _bytes(session._get(handle)) == before
    assert session._zooms[handle] is table


def test_the_positions_are_built_between_the_refresh_and_the_check(
    session, monkeypatch
):
    """Mutations: the positions built before the refresh or after the check."""
    handle = _zoom(session)
    done = []

    def spy(name, real):
        def call(*args):
            done.append(name)
            return real(*args)

        return call

    monkeypatch.setattr(
        ses, "_update_paraxial", spy("refresh", ses._update_paraxial)
    )
    monkeypatch.setattr(ses, "position_lens", spy("position", ses.position_lens))
    monkeypatch.setattr(session, "check_lens", spy("check", session.check_lens))
    session.insert_surface(**_new_surface(1), handle=handle)
    assert done == ["refresh", "position", "position", "check"]


def _raise_once(monkeypatch, owner, name):
    """Make ``owner.name`` raise at its first call."""
    real = getattr(owner, name)
    calls = []

    def call(*args):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("no warning")
        return real(*args)

    monkeypatch.setattr(owner, name, call)
    return calls


_ROWS = [{"radius": 40.0, "thickness": 4.0, "material": "N-BK7", "is_stop": True}]


@pytest.mark.parametrize(
    ("name", "tool", "arguments", "zoomed"),
    [
        ("glass_range_warnings", "insert_surface", _new_surface(1), True),
        ("glass_range_warnings", "set_surface", {"index": 1, "radius": 70.0}, True),
        ("glass_range_warnings", "build_lens", {"surfaces": _ROWS}, False),
        ("_stop_warnings", "insert_surface", _new_surface(1), True),
        ("_zoom_note", "insert_surface", _new_surface(1), True),
    ],
    ids=["glass, insert", "glass, set", "glass, build", "stop", "zoom note"],
)
def test_a_warning_that_fails_leaves_lens_and_table(
    session, monkeypatch, name, tool, arguments, zoomed
):
    """Mutations: a warning made after lens and table are stored."""
    handle = _zoom(session) if zoomed else _put(session)
    before = _bytes(session._get(handle))
    table = session._zooms.get(handle)
    calls = _raise_once(monkeypatch, session if name == "_zoom_note" else ses, name)
    with pytest.raises(RuntimeError, match="no warning"):
        getattr(session, tool)(handle=handle, **arguments)
    assert calls == [1]
    assert _bytes(session._get(handle)) == before
    assert session._zooms.get(handle) is table


_FULL_SYSTEM = {
    "aperture_type": "EPD",
    "aperture_value": 7.0,
    "field_type": "angle",
    "fields": [0.0, 3.0],
    "wavelengths": [0.55],
    "primary_index": 0,
}


@pytest.mark.parametrize("zoomed", [False, True], ids=["plain", "zoom"])
@pytest.mark.parametrize(
    "arguments", [_FULL_SYSTEM, {"ray_aiming": "iterative"}], ids=["full", "aiming"]
)
@pytest.mark.parametrize(
    "name", ["_stop_warnings", "_zoom_note", "glass_range_warnings"]
)
def test_a_set_system_warning_that_fails_leaves_lens_and_table(
    session, monkeypatch, name, arguments, zoomed
):
    """Mutation: a warning of set_system made after the lens is stored."""
    handle = _zoom(session) if zoomed else _put(session)
    before = _bytes(session._get(handle))
    table = session._zooms.get(handle)
    calls = _raise_once(monkeypatch, session if name == "_zoom_note" else ses, name)
    with pytest.raises(RuntimeError, match="no warning"):
        session.set_system(handle=handle, **arguments)
    assert calls == [1]
    assert _bytes(session._get(handle)) == before
    assert session._zooms.get(handle) is table


@pytest.mark.parametrize("factor", [1.7, 0.4])
def test_a_scaled_zoom_has_every_focal_length_scaled(session, factor):
    """Mutations: the table not scaled; the rows of the old lens or table."""
    handle = _zoom(session)
    before = [_efl(view) for view in _views(session, handle)]
    fnos = [float(np.ravel(v.paraxial.FNO())[0]) for v in _views(session, handle)]
    target = factor * before[0]
    answer = _strict(session.scale_lens(handle, target))
    assert ZOOM_WARNING in answer["warnings"]
    assert answer["changed"]["efl_mm"] == pytest.approx(target)
    assert answer["readback"]["efl_mm"] == pytest.approx(target)
    views = _views(session, handle)
    assert_allclose(
        [_efl(view) for view in views],
        [factor * efl for efl in before],
        rtol=1e-9,
        atol=0,
    )
    assert_allclose(
        [float(np.ravel(v.paraxial.FNO())[0]) for v in views], fnos, rtol=1e-9, atol=0
    )

    other = _plain(session, GAPS[0])
    session.scale_lens(other, target)
    gaps = tuple((factor * two, factor * four) for two, four in GAPS)
    want = session.set_zoom(other, _positions(gaps))["positions"]
    assert [set(row) for row in answer["positions"]] == [set(row) for row in want]
    for got, row in zip(answer["positions"], want, strict=True):
        assert (got["index"], got["name"]) == (row["index"], row["name"])
        assert got["gaps"] == pytest.approx(row["gaps"], rel=1e-9)
        for key in ("efl_mm", "fno", "epd_mm", "total_track_mm"):
            assert got[key] == pytest.approx(row[key], rel=1e-9)


_NOT_SCALED = (
    "[optic_refused] scaling would leave the gap after surface {} not finite or "
    "equal at every position; the handle is unchanged. Fix: pass a target efl "
    "closer to the lens's current focal length"
)


def _two_gaps(*rows):
    """Positions of the gaps after surfaces 2 and 7."""
    return [
        {"name": name, "gaps": {"2": two, "7": seven}}
        for name, (two, seven) in zip(NAMES, rows, strict=False)
    ]


@pytest.mark.parametrize(
    ("positions", "factor", "surface", "scaled"),
    [
        (_positions(), 1e-12, 2, True),
        (
            [{"name": "a", "gaps": {"7": 1e300}}, {"name": "b", "gaps": {"7": 50.0}}],
            1e10,
            7,
            False,
        ),
        (
            [{"name": "a", "gaps": {"7": 50.0}}, {"name": "b", "gaps": {"7": 1e300}}],
            1e10,
            7,
            True,
        ),
        (_two_gaps((8.0, 1e300), (12.0, 50.0)), 1e10, 7, False),
        (_two_gaps((8.0, 50.0), (12.0, 1e300)), 1e10, 7, True),
        (_two_gaps((8.0, 50.0), (20.0, 50.00000001)), 1e-2, 7, True),
        # a spread of exactly the limit: 5e-10 mm times 2
        (_two_gaps((0.0, 50.0), (5e-10, 60.0)), 2.0, 2, True),
    ],
    ids=[
        "equal",
        "not finite at position 0",
        "not finite in the table",
        "the second not finite at position 0",
        "the second not finite in the table",
        "the second equal",
        "a spread of 1e-9",
    ],
)
def test_a_scale_that_leaves_no_zoom_is_refused(
    session, monkeypatch, positions, factor, surface, scaled
):
    """Mutations: no check of the table; no check before scale_system; position
    0's gap left out of the check.
    """
    handle = _put(session)
    session.set_zoom(handle, positions)
    before = _bytes(session._get(handle))
    table = session._zooms[handle]
    updater = type(session._get(handle).updater)
    real = updater.scale_system
    calls = []

    def scale_system(self, scale):
        calls.append(scale)
        real(self, scale)

    monkeypatch.setattr(updater, "scale_system", scale_system)
    target = factor * _efl(session._get(handle))
    text = _refused(lambda: session.scale_lens(handle, target), "optic_refused")
    assert text == _NOT_SCALED.format(surface)
    assert bool(calls) is scaled
    assert _bytes(session._get(handle)) == before
    assert session._zooms[handle] is table


def test_position_0_takes_part_in_the_check_of_equal_gaps(session):
    """Mutation: the table checked without position 0's gap."""
    handle = _put(session)
    session.set_zoom(
        handle,
        [
            {"name": "a", "gaps": {"2": 8.0}},
            {"name": "b", "gaps": {"2": 12.0}},
            {"name": "c", "gaps": {"2": 12.0}},
        ],
    )
    table = session._zooms[handle]
    answer = _strict(session.scale_lens(handle, 2 * _efl(session._get(handle))))
    assert [row["gaps"]["2"] for row in answer["positions"]] == pytest.approx(
        [16.0, 24.0, 24.0]
    )
    assert session._zooms[handle] is not table


def test_a_factor_of_1_changes_nothing_of_a_zoom(session, monkeypatch):
    """Mutations: the table stored before the check for no_effect; the rows built
    for a lens that does not change.
    """
    handle = _zoom(session)
    before = _bytes(session._get(handle))
    table = session._zooms[handle]
    efl = _efl(session._get(handle))
    built = []
    monkeypatch.setattr(ses, "position_lens", lambda *args: built.append(args))
    _refused(lambda: session.scale_lens(handle, efl), "no_effect")
    assert built == []
    assert _bytes(session._get(handle)) == before
    assert session._zooms[handle] is table


def test_a_spread_above_the_limit_is_a_zoom_still(session):
    """Mutation: a wider limit for equal gaps."""
    handle = _put(session)
    session.set_zoom(handle, _two_gaps((8.0, 50.0), (8.0 + 2e-7, 60.0)))
    answer = _strict(session.scale_lens(handle, 1e-2 * _efl(session._get(handle))))
    first, second = (row["gaps"]["2"] for row in answer["positions"])
    assert second - first == pytest.approx(2e-9, rel=1e-6)


def test_equal_gaps_are_refused_before_a_factor_of_1(session):
    """Mutation: no_effect looked at before the gaps of the zoom."""
    handle = _put(session)
    session.set_zoom(handle, _two_gaps((8.0, 50.0), (8.0 + 5e-10, 60.0)))
    efl = _efl(session._get(handle))
    text = _refused(lambda: session.scale_lens(handle, efl), "optic_refused")
    assert text == _NOT_SCALED.format(2)


@pytest.mark.parametrize("broken", ["efl", "position 0"])
def test_the_gaps_are_checked_after_the_scale_and_before_the_efl(
    session, monkeypatch, broken
):
    """Mutations: the gaps checked after the EFL; position 0 left out of the
    check for a finite gap.
    """
    handle = _zoom(session)
    table = session._zooms[handle]
    target = _efl(session._get(handle)) * (1e-12 if broken == "efl" else 2.0)
    updater = type(session._get(handle).updater)
    real = updater.scale_system

    def scale_system(self, scale):
        real(self, scale)
        if broken == "efl":
            monkeypatch.setattr(Paraxial, "f2", lambda self: np.array([np.inf]))
        else:
            self.set_thickness(np.inf, 2)

    monkeypatch.setattr(updater, "scale_system", scale_system)
    text = _refused(lambda: session.scale_lens(handle, target), "optic_refused")
    assert text == _NOT_SCALED.format(2)
    assert session._zooms[handle] is table


@pytest.mark.parametrize(("tool", "arguments"), _EDITS)
def test_a_plain_lens_is_edited_with_the_keys_of_before(session, tool, arguments):
    """Mutation: positions in the answer of a plain lens."""
    handle = _put(session)
    answer = _strict(getattr(session, tool)(handle, **arguments))
    assert set(answer) == {"handle", "changed", "readback", "check", "warnings"}
    assert ZOOM_WARNING not in answer["warnings"]
    assert handle not in session._zooms


# --- a saved zoom is the lens in the session -------------------------------------


def _wrong_everywhere(data):
    data = copy.deepcopy(data)
    for config in data["configurations"]:
        config["surface_group"]["surfaces"][1]["geometry"]["radius"] += 1e-3
    return data


def test_a_value_written_wrong_at_every_position_is_seen(tmp_path, monkeypatch):
    """Mutation: the comparison with the session's lens left out."""
    session = DesignSession(tmp_path)
    handle = _zoom(session)
    target = tmp_path / "z.json"
    target.write_text("old", encoding="utf-8")
    files = _tree(tmp_path)
    _fake_writer(monkeypatch, _wrong_everywhere)
    text = _refused(
        lambda: session.save_lens(handle, "z.json", overwrite=True), "write_failed"
    )
    assert (
        "the written file does not read back as this zoom: position 0 is not the "
        "lens in the session: /surface_group/surfaces/1/geometry/radius. Fix: "
    ) in text, text
    assert target.read_text(encoding="utf-8") == "old"
    assert _tree(tmp_path) == files


def test_an_upper_case_json_is_a_zoom_file_and_another_suffix_is_not(
    tmp_path, monkeypatch
):
    """Mutations: the suffix compared with its case; every file read as a zoom."""
    session = DesignSession(tmp_path)
    _saved(session)
    (tmp_path / "z.json").rename(tmp_path / "Z.JSON")
    assert session.load_lens(path="Z.JSON")["zoom_positions"] == 3

    read = []
    monkeypatch.setattr(DesignSession, "_load_zoom", lambda self, data: read.append(1))
    (tmp_path / "z.txt").write_text('{"configurations": []}', encoding="utf-8")
    with pytest.raises(Exception):  # noqa: B017 - Optiland's own refusal
        session.load_lens(path="z.txt")
    assert read == []


# --- what a position that cannot be built or read answers -----------------------


def test_one_position_is_not_judged_when_another_cannot_be_built(session, tmp_path):
    """Mutation: the sizes built without _zoom_errors."""
    path = _criteria(tmp_path)
    handle = _zoom(session)
    session._get(handle).pickups.add(2, "thickness", 4, scale=1, offset=9.0)
    for call in (
        lambda: session.verify_lens(handle, position=0),
        lambda: session.grade(handle, path, position=0),
    ):
        assert "surface 4" in _refused(call, "optic_refused")


@pytest.mark.parametrize("at", [0, 1], ids=["position 0", "position 1"])
def test_a_total_track_that_is_not_finite_is_null(session, monkeypatch, at):
    """Mutations: the None guard of track_moves dropped, or one side of it."""
    real = Optic.total_track

    def track(self):
        if float(np.ravel(self.surfaces[2].thickness)[0]) == GAPS[at][0]:
            return np.inf
        return real.fget(self)

    monkeypatch.setattr(Optic, "total_track", property(track))
    answer = _strict(session.set_zoom(_put(session), _positions()))
    tracks = [row["total_track_mm"] for row in answer["positions"]]
    assert [track is None for track in tracks] == [i == at for i in range(3)]
    assert not any(w.startswith("track_moves") for w in answer["warnings"])
