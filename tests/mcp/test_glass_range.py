"""Infrared materials can be named, and a wavelength outside a glass's data is said.

The mutations these catch are named in each test.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import optiland.backend as be
import pandas as pd
import pytest

pytest.importorskip("mcp")

from optiland.materials import (  # noqa: E402
    AbbeMaterial,
    IdealMaterial,
    Material,
    MaterialAtConditions,
)
from optiland.optic import Optic  # noqa: E402

from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland._compat import json_safe  # noqa: E402
from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.design.glass_range import glass_range_warnings  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_zoom import _base, _positions  # noqa: E402
from watchfake import FakeViewer  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

VISIBLE = [0.48, 0.55, 0.66]
INFRARED = [8.0, 10.0, 12.0]
# Just beyond N-BK7's 2.5 um: its formula still gives an index, so all traces.
BEYOND = [2.6, 2.7]
BURNETT = ["Ge", "Burnett"]
BEYOND_LINE = (
    "glass_range: surface 1, N-BK7: 2.6 and 2.7 um lie outside its data "
    "(0.3 to 2.5 um), so its index there is not reliable. Tell the user."
)


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _system(wavelengths) -> dict:
    return {
        "aperture_type": "EPD",
        "aperture_value": 5.0,
        "field_type": "angle",
        "fields": [0.0, 3.0],
        "wavelengths": list(wavelengths),
        "primary_index": 0,
    }


def _rows(first="air", second="air") -> list[dict]:
    return [
        {"radius": 40.0, "thickness": 3.0, "material": first},
        {"radius": -60.0, "thickness": 2.0, "material": "air", "is_stop": True},
        {"radius": 50.0, "thickness": 3.0, "material": second},
        {"radius": -70.0, "thickness": 40.0, "material": "air"},
    ]


def _lens(session, wavelengths, first="air", second="air") -> str:
    handle = session.new_lens()["handle"]
    session.build_lens(handle, _rows(first, second), system=_system(wavelengths))
    return handle


def _glass(result) -> list[str]:
    return [w for w in result["warnings"] if "glass_range" in w]


def _said(result, line=BEYOND_LINE) -> None:
    """The line is there once, and last."""
    assert _glass(result) == [line]
    assert result["warnings"][-1] == line
    json.dumps(result, allow_nan=False)


def _index_at(session, handle, surface, wavelength) -> float:
    material = session._get(handle).surfaces[surface].material_post
    return float(np.ravel(material.n(wavelength))[0])


def _file(material) -> str:
    return Path(material.filename).as_posix().split("data-nk/")[1]


def _refusal(call) -> str:
    with pytest.raises(ValueError, match=r"^\[unknown_material\] ") as info:
        call()
    return str(info.value)


def _listed(text: str) -> list[str]:
    """The authors a refusal lists."""
    body = text.split("Name one, like ")[1].split("]: ", 1)[1].split(" Fix: ")[0]
    body = re.sub(r"^none covers [^:]*: ", "", body).rstrip(".")
    body = body.removesuffix(", and more")
    return [re.sub(r" \(.*\)$", "", part) for part in body.split(", ")]


# --- [name, author] ----------------------------------------------------------


@pytest.mark.parametrize(
    ("material", "index", "within"),
    [
        (BURNETT, 4.004, 0.001),
        (["ge", "burnett"], 4.004, 0.001),
        (["ZnSe", "Querry"], 2.399, 0.002),
    ],
)
def test_a_data_set_is_named_by_its_author(session, material, index, within):
    # mutation: no second try by reference
    handle = _lens(session, INFRARED)
    session.set_surface(handle, 1, material=material)
    assert _index_at(session, handle, 1, 10.0) == pytest.approx(index, abs=within)


@pytest.mark.parametrize("author", ["Li", "Burnet", "schott"])
def test_an_author_that_is_no_data_set_is_refused_with_the_list(session, author):
    # mutation: the reference tried without asking whether it is a data set
    handle = _lens(session, INFRARED)
    text = _refusal(lambda: session.set_surface(handle, 1, material=["Ge", author]))
    assert text.startswith(
        f'[unknown_material] Unknown material ["Ge", "{author}"]: "Ge" has no usable '
        'data set of that name. Name one, like ["Ge", "Burnett"]: '
        "Burnett (2 to 14 um), "
    )
    assert "catalog" not in text.lower()


@pytest.mark.parametrize(
    ("asked", "given"),
    [
        # another file of the folder; the same author's file of another material
        ("Burnett", ("Ge", "Li-293K")),
        ("Li-293K", ("Si", "Li-293K")),
    ],
)
def test_another_file_than_the_named_one_is_not_taken(
    session, monkeypatch, asked, given
):
    # mutation: the file of the resolved material not compared, or only its stem
    real = ses.Material

    def other(name, *args, **kwargs):
        if kwargs.get("reference") == asked:
            name, kwargs["reference"] = given
        return real(name, *args, **kwargs)

    handle = _lens(session, INFRARED)
    monkeypatch.setattr(ses, "Material", other)
    text = _refusal(lambda: session.set_surface(handle, 1, material=["Ge", asked]))
    assert f"{asked} (" not in text


# --- the list ----------------------------------------------------------------


@pytest.mark.parametrize("tool", ["set_surface", "insert_surface"])
def test_the_list_holds_the_sets_that_cover_the_lens(session, tool):
    # mutation: band not passed
    def ask(handle):
        if tool == "set_surface":
            return session.set_surface(handle, 1, material="Ge")
        return session.insert_surface(handle, 1, 40.0, 1.0, "Ge")

    text = _refusal(lambda: ask(_lens(session, INFRARED)))
    assert text.startswith(
        '[unknown_material] Unknown material "Ge": it has data sets by author. '
        'Name one, like ["Ge", "Burnett"]: Burnett (2 to 14 um), '
    )
    assert "Aspnes" not in text and "none covers" not in text
    assert "catalog" not in text.lower()
    for author in _listed(text):
        assert _file(ses._material_value(["Ge", author])) == f"main/Ge/{author}.yml"

    visible = _refusal(lambda: ask(_lens(session, VISIBLE)))
    assert "Aspnes (0.2066 to 0.8266 um)" in visible
    assert "Burnett" not in visible
    # a set the database holds twice is named once
    assert visible.count("Aspnes (") == 1


def test_the_list_stops_at_12_names(session):
    # mutation: no limit; no ", and more"
    handle = session.new_lens()["handle"]
    text = _refusal(lambda: session.insert_surface(handle, 1, 40.0, 1.0, "Ge"))
    assert len(_listed(text)) == 12
    assert ", and more. Fix: " in text
    few = _refusal(lambda: session.insert_surface(handle, 1, 40.0, 1.0, "ZnSe"))
    assert "and more" not in few


@pytest.mark.parametrize(
    ("wavelengths", "words"),
    [(INFRARED, "none covers 8 to 12 um"), ([10.0], "none covers 10 um")],
)
def test_no_set_covers_the_band(session, wavelengths, words):
    # mutation: nothing listed when no set holds the band
    handle = _lens(session, wavelengths)
    text = _refusal(lambda: session.set_surface(handle, 1, material="MgF2"))
    assert f'Name one, like ["MgF2", "Dodge-o"]: {words}: Dodge-o (0.2 to 7 um)' in text


def test_the_band_holds_with_a_tolerance(session):
    # mutation: tolerance 0 in the list
    handle = _lens(session, [2.0 * (1 - 5e-7), 14.0 * (1 + 5e-7)])
    text = _refusal(lambda: session.set_surface(handle, 1, material="Ge"))
    assert "Burnett (" in text


def test_build_lens_lists_by_the_wavelengths_it_brings(session):
    # mutation: the lens's own band used although system brings wavelengths;
    # system validated after the rows
    handle = _lens(session, VISIBLE)
    text = _refusal(
        lambda: session.build_lens(handle, _rows("Ge"), system=_system(INFRARED))
    )
    assert "Burnett (" in text and "Aspnes" not in text
    # mutation: no band without system
    own = _lens(session, INFRARED)
    text = _refusal(lambda: session.build_lens(own, _rows("Ge")))
    assert "Burnett (" in text and "Aspnes" not in text


@pytest.mark.parametrize("material", ["schott", ["schott", "N-SF66"]])
def test_a_catalog_is_not_a_material_with_data_sets(session, material):
    handle = _lens(session, INFRARED)
    text = _refusal(lambda: session.set_surface(handle, 1, material=material))
    assert "Name one" not in text and "data set" not in text
    assert "material database" in text or "Top candidates" in text


def test_only_the_main_folder_of_the_name_holds_data_sets():
    # mutation: glass/ searched; nested folders searched
    assert ses._data_sets("schott") == []
    assert ses._data_sets("air") == []
    names = [author for author, _, _ in ses._data_sets("gE")]
    assert names[:2] == ["Aspnes", "Amotchkina"]
    assert len(names) == len(set(names))


def test_covering_sets_that_do_not_resolve_give_all_sets(session, monkeypatch):
    # mutation: today's refusal when the covering sets give no name
    monkeypatch.setattr(
        ses, "_data_sets", lambda _: [("Burnett", 2.0, 14.0), ("Nobody", 0.4, 0.7)]
    )
    handle = _lens(session, VISIBLE)
    text = _refusal(lambda: session.set_surface(handle, 1, material="Ge"))
    assert "none covers 0.48 to 0.66 um: Burnett (2 to 14 um). Fix: " in text


def test_no_set_that_resolves_keeps_todays_refusal(session, monkeypatch):
    # mutation: an empty list instead of today's refusal
    monkeypatch.setattr(ses, "_data_sets", lambda _: [("Nobody", 1.0, 2.0)])
    handle = _lens(session, VISIBLE)
    text = _refusal(lambda: session.set_surface(handle, 1, material="Ge"))
    assert "multiple catalogs" in text and "Name one" not in text


def test_a_row_without_a_range_holds_no_band(session, monkeypatch):
    # mutation: a row without range counts as holding the band; "(nan to nan um)"
    nan = math.nan
    rows = [("Burnett", nan, nan), ("Icenogle", 2.5, 12.0)]
    monkeypatch.setattr(ses, "_data_sets", lambda _: rows)
    handle = _lens(session, INFRARED)
    text = _refusal(lambda: session.set_surface(handle, 1, material="Ge"))
    assert _listed(text) == ["Icenogle"]
    visible = _lens(session, VISIBLE)
    text = _refusal(lambda: session.set_surface(visible, 1, material="Ge"))
    assert "none covers 0.48 to 0.66 um: Burnett, Icenogle (2.5 to 12 um)" in text


def test_a_name_that_is_a_glass_of_two_catalogs_names_them_first():
    # mutation: the catalogs left out
    assert _refusal(lambda: ses._material_value("SF6")) == (
        '[unknown_material] Unknown material "SF6": it is a glass in several '
        "catalogs, give [name, catalog] with hikari or schott; it also has data "
        'sets by author. Name one, like ["SF6", "Vukovic"]: Vukovic (0.6 to '
        "1.3 um). Fix: give [name, catalog] or [name, author] with one of those "
        "listed"
    )
    for catalog in ("hikari", "schott"):
        assert _file(ses._material_value(["SF6", catalog])) == (
            f"glass/{catalog}/SF6.yml"
        )


def test_a_name_that_is_a_glass_of_one_catalog_gives_the_pair():
    # mutation: one catalog said like several
    text = _refusal(lambda: ses._material_value("BaF2"))
    assert text.startswith(
        '[unknown_material] Unknown material "BaF2": it is a glass in the catalog '
        'cdgm, give ["BaF2", "cdgm"]; it also has data sets by author. Name one, '
        'like ["BaF2", '
    )
    assert _file(ses._material_value(["BaF2", "cdgm"])) == "glass/cdgm/BAF2.yml"


def test_a_name_without_a_catalog_glass_names_no_catalog():
    text = _refusal(lambda: ses._material_value("Ge"))
    assert "catalog" not in text.lower()


def test_a_glass_file_has_the_whole_name():
    # mutation: glass/ matched by a part of the name
    assert ses._glass_catalogs("Ag") == []
    assert ses._glass_catalogs("Ge") == []
    assert ses._glass_catalogs("sf6") == ["hikari", "schott"]
    assert ses._glass_catalogs("GaN") == ["misc"]


def test_only_a_catalog_that_resolves_the_name_is_named(monkeypatch):
    # mutation: the pair not tried
    monkeypatch.setattr(ses, "_glass_catalogs", lambda _: ["nobody", "schott"])
    text = _refusal(lambda: ses._material_value("SF6"))
    assert 'in the catalog schott, give ["SF6", "schott"];' in text
    assert "nobody" not in text


@pytest.mark.parametrize(
    ("pair", "glass"),
    [
        (
            ["SF6", "schot"],
            '"SF6" is a glass in several catalogs, give [name, catalog] with hikari '
            "or schott; it also has data sets by author. Name one, like "
            '["SF6", "Vukovic"]: Vukovic (0.6 to 1.3 um).',
        ),
        (
            ["BaF2", "schott"],
            '"BaF2" is a glass in the catalog cdgm, give ["BaF2", "cdgm"]; it also '
            'has data sets by author. Name one, like ["BaF2", "Kaiser"]: Kaiser '
            "(10 to 80 um), Querry (0.22 to 166.667 um), Malitson (0.2652 to "
            "10.346 um).",
        ),
    ],
)
def test_a_refused_pair_of_a_catalog_glass_names_its_catalogs(pair, glass):
    # mutation: the catalogs named for the bare name only
    assert _refusal(lambda: ses._material_value(pair)) == (
        f"[unknown_material] Unknown material {json.dumps(pair)}: no catalog or "
        f"data set of that name fits. {glass} Fix: give [name, catalog] or "
        "[name, author] with one of those listed"
    )


@pytest.mark.parametrize(("material", "scans"), [("Ge", 1), (["Ge", "Li"], 2)])
def test_the_table_is_scanned_a_fixed_number_of_times(monkeypatch, material, scans):
    # mutation: each listed set found by another scan
    real = ses._data_sets
    calls = []
    monkeypatch.setattr(ses, "_data_sets", lambda n: calls.append(n) or real(n))
    assert len(_listed(_refusal(lambda: ses._material_value(material)))) == 12
    assert len(calls) == scans


def test_a_listed_author_is_not_tried_as_a_catalog_and_no_row_twice(monkeypatch):
    # mutation: the catalog try first; all rows tried again after the band's
    real = ses.Material
    calls = []

    def seen(name, *args, **kwargs):
        calls.append((kwargs.get("catalog"), kwargs.get("reference")))
        return real(name, *args, **kwargs)

    rows = [("Nobody", 0.4, 0.7), ("Burnett", 2.0, 14.0)]
    monkeypatch.setattr(ses, "_data_sets", lambda _: rows)
    monkeypatch.setattr(ses, "Material", seen)
    _refusal(lambda: ses._material_value("Ge", band=(0.5, 0.6)))
    assert calls.count((None, "Nobody")) == 1
    assert not any(catalog for catalog, _ in calls)


@pytest.mark.parametrize(
    ("band", "start"),
    [
        # one set holds each end alone, one set holds both
        ((0.5, 10.0), '["Ge", "Amotchkina-film"]: Amotchkina-film (0.4 to 15 um).'),
        ((0.5, 16.0), '["Ge", "Aspnes"]: none covers 0.5 to 16 um: Aspnes ('),
    ],
)
def test_a_set_covers_both_ends_of_the_band(band, start):
    # mutation: all -> any
    text = _refusal(lambda: ses._material_value("Ge", band=band))
    assert f"Name one, like {start}" in text


def test_a_nested_file_is_no_data_set(monkeypatch):
    # mutation: len(parts) < 3
    table = pd.DataFrame(
        {
            "filename": ["main/Ge/sub/x.yml", "main/Ge/Burnett.yml"],
            "min_wavelength": [1.0, 2.0],
            "max_wavelength": [3.0, 14.0],
        }
    )
    registry = SimpleNamespace(built_in_df=table)
    monkeypatch.setattr(ses.MaterialRegistry, "instance", lambda: registry)
    assert ses._data_sets("Ge") == [("Burnett", 2.0, 14.0)]


def test_a_file_outside_main_is_not_taken(monkeypatch):
    # mutation: only the folder and the stem compared
    real = ses.Material

    def other(name, *args, **kwargs):
        if kwargs.get("reference") == "Burnett":
            return SimpleNamespace(filename="data-nk/other/Ge/Burnett.yml")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(ses, "Material", other)
    text = _refusal(lambda: ses._material_value(["Ge", "Burnett"]))
    assert "Burnett (" not in text


def test_the_author_is_kept_as_the_file_spells_it():
    # mutation: reference=catalog
    assert ses._material_value(["ge", "burnett"]).reference == "Burnett"


def test_exactly_12_sets_have_no_more(monkeypatch):
    # mutation: ", and more" whenever the list is full
    listed = _listed(_refusal(lambda: ses._material_value("Ge")))
    rows = [row for row in ses._data_sets("Ge") if row[0] in listed]
    assert len(rows) == 12
    monkeypatch.setattr(ses, "_data_sets", lambda _: rows)
    text = _refusal(lambda: ses._material_value("Ge"))
    assert len(_listed(text)) == 12
    assert "and more" not in text


# --- names and their files, an ambiguous name, the author form ---------------


@pytest.mark.parametrize(
    ("material", "file"),
    [
        ("N-BK7", "glass/schott/N-BK7.yml"),
        ("IRG26", "glass/schott/infrared/IRG26.yml"),
        (["SF11", "schott"], "glass/schott/SF11.yml"),
        ("Germanium (Ge)", "main/Ge/Aspnes.yml"),
    ],
)
def test_names_that_resolved_give_the_same_file(material, file):
    assert _file(ses._material_value(material, band=(8.0, 12.0))) == file


def test_a_glass_of_several_catalogs_keeps_its_refusal():
    text = _refusal(lambda: ses._material_value("SF11", band=(8.0, 12.0)))
    assert "multiple catalogs" in text and "schott" in text


def test_the_material_argument_names_the_author_form():
    for tool in ("set_surface", "insert_surface", "build_lens"):
        doc = " ".join(getattr(DesignSession, tool).__doc__.split())
        assert (
            "or [name, author] for a material with several data sets, such as "
            '["Ge", "Burnett"]' in doc
        ), tool


# --- save and load -----------------------------------------------------------


def test_a_named_data_set_survives_save_and_load(session):
    # mutation: the reference dropped
    handle = _lens(session, INFRARED, first=BURNETT)
    session.save_lens(handle, "ge.json")
    loaded = session.load_lens(path="ge.json")
    assert loaded["warnings"] == []
    assert _index_at(session, loaded["handle"], 1, 10.0) == _index_at(
        session, handle, 1, 10.0
    )


# --- the line ----------------------------------------------------------------


def test_one_line_per_data_set_with_its_surfaces(session):
    # mutation: one line per surface
    handle = session.new_lens()["handle"]
    result = session.build_lens(
        handle, _rows("N-BK7", "N-BK7"), system=_system(INFRARED)
    )
    _said(
        result,
        "glass_range: surface 1 and 3, N-BK7: 8, 10 and 12 um lie outside its data "
        "(0.3 to 2.5 um), so its index there is not reliable; at 10 um it has none. "
        "Tell the user.",
    )


@pytest.mark.parametrize(
    ("wavelength", "ending"),
    [
        # mutation: nan not told apart
        (10.0, "not reliable; at 10 um it has none. Tell the user."),
        (8.0, "not reliable. Tell the user."),
    ],
)
def test_one_wavelength(session, wavelength, ending):
    handle = _lens(session, [wavelength])
    result = session.set_surface(handle, 1, material="N-BK7")
    _said(
        result,
        f"glass_range: surface 1, N-BK7: {wavelength:g} um lies outside its data "
        f"(0.3 to 2.5 um), so its index there is {ending}",
    )


def test_a_named_data_set_is_told_by_its_author(session):
    handle = _lens(session, [1.0], first=BURNETT)
    result = session.set_surface(handle, 3, material=["Ge", "Icenogle"])
    assert _glass(result) == [
        f"glass_range: surface {surface}, Ge, {author}: 1 um lies outside its data "
        f"({limits} um), so its index there is not reliable. Tell the user."
        for surface, author, limits in (
            (1, "Burnett", "2 to 14"),
            (3, "Icenogle", "2.5 to 12"),
        )
    ]


# --- the seven tools ---------------------------------------------------------


def test_set_surface_says_it_until_the_glass_is_changed(session):
    # mutation: set_surface left out
    handle = session.new_lens()["handle"]
    session.build_lens(handle, _rows(), system=_system(BEYOND))
    _said(session.set_surface(handle, 1, material="N-BK7"))
    assert _glass(session.set_surface(handle, 1, material=BURNETT)) == []


def test_the_line_is_behind_the_other_warnings(session):
    # mutation: the line put in front
    handle = _lens(session, BEYOND, first="N-BK7")
    result = session.set_surface(handle, 1, is_stop=True)
    assert len(result["warnings"]) > 1
    _said(result)


def test_insert_surface_says_it(session):
    # mutation: insert_surface left out
    handle = _lens(session, BEYOND)
    _said(session.insert_surface(handle, 1, 80.0, 1.0, "N-BK7"))
    assert _glass(session.set_surface(handle, 1, material=BURNETT)) == []


def test_build_lens_says_it(session):
    # mutation: build_lens left out
    handle = session.new_lens()["handle"]
    _said(session.build_lens(handle, _rows("N-BK7"), system=_system(BEYOND)))
    assert _glass(session.build_lens(handle, _rows(BURNETT))) == []


def test_set_system_says_it(session):
    # mutation: set_system left out
    handle = _lens(session, VISIBLE, first="N-BK7")
    _said(session.set_system(handle, **_system(BEYOND)))
    _said(session.set_system(handle, ray_aiming="iterative"))
    assert _glass(session.set_system(handle, **_system(VISIBLE))) == []


def test_load_lens_says_it(session):
    # mutation: load_lens left out
    handle = _lens(session, BEYOND, first="N-BK7")
    session.save_lens(handle, "bk7.json")
    _said(session.load_lens(path="bk7.json"))
    session.set_surface(handle, 1, material=BURNETT)
    session.save_lens(handle, "ge.json")
    assert _glass(session.load_lens(path="ge.json")) == []


def test_verify_lens_says_it_and_verify_system_does_not(session):
    # mutation: verify_lens left out; the line put into verify_system
    handle = _lens(session, BEYOND, first="N-BK7")
    _said(session.verify_lens(handle))
    lens = session._get(handle)
    assert not any(
        "glass_range" in w for w in design_verify.verify_system(lens).warnings
    )
    session.set_surface(handle, 1, material=BURNETT)
    assert _glass(session.verify_lens(handle)) == []


def test_the_other_edits_do_not_say_it(session):
    # mutation: the line added in _finish_edit
    handle = _lens(session, BEYOND, first="N-BK7", second="N-BK7")
    for result in (
        session.set_asphere(handle, 1, [1e-7]),
        session.image_solve(handle),
        session.scale_lens(handle, 80.0),
        session.remove_surface(handle, 4),
    ):
        assert _glass(result) == []


def test_get_viewer_lens_says_it_at_the_end(tmp_path):
    # mutation: get_viewer_lens left out; the line in front of zoom_not_taken
    lenses = []

    def answer(viewer, event):
        if event.get("event") == "request":
            wire = json_safe(lenses[-1].to_dict())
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
        handle = _lens(session, BEYOND, first="N-BK7")
        lenses.append(session._get(handle))
        _said(session.get_viewer_lens())
        zoomed = session._store(_base())["handle"]
        session.set_zoom(zoomed, _positions())
        result = session.get_viewer_lens()
        assert result["warnings"][0].startswith("zoom_not_taken:")
        _said(result)
        session.set_surface(handle, 1, material=BURNETT)
        lenses.append(session._get(handle))
        assert _glass(session.get_viewer_lens()) == []
    finally:
        session.close()
        viewer.close()


def _zoomed(session, wavelengths) -> str:
    handle = session._store(_base())["handle"]
    session.set_zoom(handle, _positions())
    session.set_system(
        handle, "imageFNO", 5.0, "angle", [0.0, 3.0], list(wavelengths), 0
    )
    return handle


def _zoom_line(wavelength: str, ending: str) -> str:
    return (
        f"glass_range: surface 1, 3 and 6, N-BK7: {wavelength} um lies outside its "
        f"data (0.3 to 2.5 um), so its index there is {ending}"
    )


def test_a_loaded_zoom_says_it(session):
    # mutation: _load_zoom left out
    handle = _zoomed(session, [0.5876, 2.6])
    session.save_lens(handle, "zoom.json")
    loaded = session.load_lens(path="zoom.json")
    assert loaded["zoom_positions"] == 3
    _said(loaded, _zoom_line("2.6", "not reliable. Tell the user."))


@pytest.mark.parametrize("position", [None, 1])
def test_verify_lens_of_a_zoom_says_it_once(session, position):
    # mutation: one of the two zoom branches left out; said per position
    handle = _zoomed(session, [0.5876, 2.6])
    result = session.verify_lens(handle, position)
    _said(result, _zoom_line("2.6", "not reliable. Tell the user."))
    for report in result.get("positions", []):
        assert _glass(report) == []


@pytest.mark.parametrize("position", [None, 1])
def test_zoom_sizes_stays_last(session, position):
    # mutation: the line behind zoom_sizes
    handle = _zoomed(session, [0.5876, 10.0])
    result = session.verify_lens(handle, position)
    assert result["warnings"][-1].startswith("zoom_sizes: ")
    line = _zoom_line("10", "not reliable; at 10 um it has none. Tell the user.")
    assert result["warnings"][-2] == line
    assert _glass(result) == [line]


def test_the_seven_tools_name_the_warning():
    for tool in (
        "set_surface",
        "insert_surface",
        "build_lens",
        "set_system",
        "load_lens",
        "get_viewer_lens",
        "verify_lens",
    ):
        assert "glass_range" in getattr(DesignSession, tool).__doc__, tool


# --- the helper alone --------------------------------------------------------


def _plain(material, wavelengths, surface: int = 1) -> Optic:
    lens = Optic()
    lens.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    lens.surfaces.add(index=1, radius=50.0, thickness=3.0)
    lens.surfaces.add(index=2)
    lens.updater.set_material(material, surface)
    for i, wavelength in enumerate(wavelengths):
        lens.wavelengths.add(wavelength, is_primary=i == 0)
    return lens


def test_the_ends_of_a_range_are_inside():
    # mutation: tolerance 0
    ends = [0.3, 2.5, 0.3 * (1 - 5e-7), 2.5 * (1 + 5e-7)]
    assert glass_range_warnings(_plain(Material("N-BK7"), ends)) == []
    for beyond in (0.3 * (1 - 1e-4), 2.5 * (1 + 1e-4)):
        lines = glass_range_warnings(_plain(Material("N-BK7"), [beyond]))
        assert len(lines) == 1 and f"{beyond:g} um lies outside" in lines[0]


def test_the_object_medium_counts_and_the_image_medium_does_not():
    # mutation: from surface 1; the image surface included
    lens = _plain(Material("N-BK7"), [3.0], surface=0)
    assert glass_range_warnings(lens)[0].startswith("glass_range: surface 0, N-BK7: ")
    assert glass_range_warnings(_plain(Material("N-BK7"), [3.0], surface=2)) == []


@pytest.mark.parametrize(
    "material",
    [
        IdealMaterial(n=1.0),
        IdealMaterial(n=1.5),
        AbbeMaterial(1.6, 50.0, model="buchdahl"),
        # mutation: the air data set judged like a glass
        Material("air"),
    ],
    ids=["air", "ideal", "model", "air data"],
)
def test_no_range_or_air_says_nothing(material):
    assert glass_range_warnings(_plain(material, [10.0])) == []


def test_a_lens_without_wavelengths_says_nothing():
    assert glass_range_warnings(_plain(Material("N-BK7"), [])) == []


def test_a_material_that_raises_says_nothing(monkeypatch):
    # mutation: no guard around the range
    def boom(self, property_name="n"):
        raise RuntimeError("no data")

    lens = _plain(Material("N-BK7"), [10.0])
    monkeypatch.setattr(Material, "spectral_range", boom)
    assert glass_range_warnings(lens) == []


@pytest.mark.parametrize(
    "limits",
    [(math.nan, math.nan), (math.nan, 2.5), (0.3, math.nan), (-math.inf, 2.5)],
)
def test_a_range_that_is_not_finite_is_none(monkeypatch, limits):
    # mutations: no test of finite ends; one end only; nan alone
    lens = _plain(Material("N-BK7"), [10.0])
    monkeypatch.setattr(Material, "spectral_range", lambda self, name="n": limits)
    assert glass_range_warnings(lens) == []


@pytest.mark.skipif(
    "torch" not in be.list_available_backends(), reason="torch is not installed"
)
def test_the_range_is_read_on_numpy_and_the_backend_put_back(monkeypatch):
    # mutation: on_numpy left out
    lens = _plain(Material("N-BK7"), [3.0])
    real = Material.spectral_range
    inside = []

    def noted(self, property_name="n"):
        inside.append(be.get_backend())
        return real(self, property_name)

    monkeypatch.setattr(Material, "spectral_range", noted)
    be.set_backend("torch")
    try:
        assert len(glass_range_warnings(lens)) == 1
        assert be.get_backend() == "torch"
    finally:
        be.set_backend("numpy")
    assert inside == ["numpy"]


def test_an_index_that_cannot_be_read_is_none(monkeypatch):
    # mutation: an index that raises drops the line
    def boom(self, wavelength, **kwargs):
        raise RuntimeError("no data")

    lens = _plain(Material("N-BK7"), [8.0])
    monkeypatch.setattr(Material, "n", boom)
    assert "at 8 um it has none" in glass_range_warnings(lens)[0]


def test_a_glass_at_a_temperature_keeps_its_name():
    # mutation: the wrapper's display name taken
    glass = MaterialAtConditions(ses._material_value(BURNETT), 40.0)
    assert ", Ge, Burnett: 1 um" in glass_range_warnings(_plain(glass, [1.0]))[0]


# --- a glass name that several catalogs hold ------------------------------------


def _catalog_refusal(name):
    return _refusal(lambda: ses._material_value(name))


@pytest.mark.parametrize(
    ("name", "catalogs"),
    [("SF2", ["hikari", "schott"]), ("F2", ["cdgm", "hikari", "schott"])],
)
def test_a_glass_of_several_catalogs_lists_them(name, catalogs):
    # mutation: today's message
    text = _catalog_refusal(name)
    example = json.dumps([name, catalogs[0]])
    assert text == (
        f'[unknown_material] "{name}" is in several catalogs. Name one, like '
        f"{example}: {', '.join(catalogs)}. Fix: give [name, catalog] with one of "
        "those listed"
    )
    assert Path(ses._material_value(json.loads(example)).filename).parent.name == (
        catalogs[0]
    )


def test_a_name_in_one_catalog_or_with_a_catalog_resolves():
    assert _file(ses._material_value("N-BK7")) == "glass/schott/N-BK7.yml"
    assert _file(ses._material_value(["SF2", "schott"])) == "glass/schott/SF2.yml"


@pytest.mark.parametrize("name", [["SF2", "nosuch"], "SF22x", "Ge"])
def test_other_refusals_keep_todays_message(name):
    # mutation: the guard on the given catalog dropped
    assert "is in several catalogs. Name one" not in _catalog_refusal(name)


def test_a_name_with_author_data_sets_keeps_its_list():
    # SF6 is in two catalogs and has a data set by an author
    # mutation: the new check before _data_set_refusal
    text = _catalog_refusal("SF6")
    assert "it is a glass in several catalogs" in text
    assert "Vukovic" in text


def test_a_catalog_that_does_not_resolve_is_not_listed(monkeypatch):
    # mutation: a catalog that does not resolve is listed
    monkeypatch.setattr(ses, "_glass_catalogs", lambda _: ["hikari", "hoya", "schott"])
    text = _catalog_refusal("SF2")
    assert 'like ["SF2", "hikari"]: hikari, schott. Fix: ' in text


def test_one_catalog_that_resolves_keeps_todays_message(monkeypatch):
    # mutation: one catalog is enough for the new message
    monkeypatch.setattr(ses, "_glass_catalogs", lambda _: ["hoya", "schott"])
    assert "multiple catalogs" in _catalog_refusal("SF2")


def test_a_list_that_cannot_be_read_keeps_todays_message(monkeypatch):
    # mutation: the error of the list passed on
    def unreadable(_):
        raise KeyError("filename")

    monkeypatch.setattr(ses, "_glass_catalogs", unreadable)
    text = _catalog_refusal("SF2")
    assert text.startswith("[unknown_material] Unknown material 'SF2': ")
    assert "multiple catalogs" in text
