"""``find_glasses`` over Optiland's own ``GlassTable``.

``glasses.find(table, ...)`` is the pure reader (three modes, seven validation steps,
first failing step wins); ``DesignSession.find_glasses`` is the read-only tool over
``GlassTable.load()``. Facts of the real table: N-BK7 schott nd 1.5168 / vd 64.17, SF5
in hikari and schott, AMTIR-1 ami with no values at all, the N-SF5 partner top NICF-A.
Synthetic tables are built by ``_table`` below. Every test names in a comment the
mutation that must make it fail.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import re

import pandas as pd
import pytest

pytest.importorskip("mcp")

import optiland.backend as be  # noqa: E402
from optiland.materials import GlassTable  # noqa: E402
from optivibe_optiland import glasses  # noqa: E402
from optivibe_optiland.refusals import FIX, Refusal  # noqa: E402
from optivibe_optiland.server import (  # noqa: E402
    _ANNOTATIONS,
    _DESIGN_TOOLS,
    _GLASSES_NOTE,
    create_server,
)
from optivibe_optiland.session import DesignSession  # noqa: E402

_COLUMNS = [
    "name",
    "catalog",
    "nd",
    "ne",
    "vd",
    "ve",
    "pgf",
    "dpgf",
    "dn_dt",
    "density",
    "lambda_min",
    "lambda_max",
    "has_k",
    "provenance_nd",
    "provenance_ne",
    "provenance_vd",
    "provenance_ve",
    "provenance_pgf",
    "provenance_dpgf",
    "provenance_dn_dt",
    "provenance_density",
]
_ROW_KEYS = {
    "name",
    "catalog",
    "nd",
    "vd",
    "pgf",
    "dpgf",
    "lambda_min_um",
    "lambda_max_um",
    "provenance",
}
_RESULT_KEYS = {
    "mode",
    "total_matches",
    "truncated",
    "reference",
    "excluded_missing",
    "rows",
}


@pytest.fixture
def table():
    """The shared cached table; these tests read it and never write it."""
    return GlassTable.load()


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _record(name, catalog="cand", **over):
    """One synthetic row with sane defaults; ``over`` overrides a field."""
    row = {
        "name": name,
        "catalog": catalog,
        "nd": 1.5,
        "vd": 60.0,
        "pgf": 0.5,
        "dpgf": 0.0,
        "lambda_min": 0.3,
        "lambda_max": 2.5,
        "provenance_nd": "catalog",
        "provenance_vd": "catalog",
        "provenance_pgf": "catalog",
        "provenance_dpgf": "catalog",
    }
    row.update(over)
    return row


def _table(rows, index=None):
    """A synthetic GlassTable: absent fields read NaN, as the CSV's gaps do."""
    filled = []
    for row in rows:
        record = dict.fromkeys(_COLUMNS, float("nan"))
        record.update(row)
        filled.append(record)
    frame = pd.DataFrame(filled, columns=_COLUMNS)
    if index is not None:
        frame.index = index
    return GlassTable(frame)


def _refusal(text):
    """The code between the brackets of a refusal."""
    assert text.startswith("["), text
    end = text.find("]")
    assert 0 < end, text
    return text[1:end]


def _partner_rows():
    """One reference plus a hand-ranked candidate set (figures exact).

    Reference REF/refc: vd 60.0, pgf 0.5. Candidates (|delta_vd|, figure):
    Beta 20 / 0.00625; gamma 15 / 0.0041666..; Alpha(SiO2) and alpha(ami)
    40 / 0.00625; REF(other) 20 / 0.00625; delta 9.99 (under the default
    floor); Broken, NoPgf and Gone miss vd or pgf.
    """
    return [
        _record("REF", "refc"),
        _record("Beta", "cand", vd=80.0, pgf=0.625),
        _record("Broken", "cand", vd=float("nan"), pgf=0.55),
        _record("NoPgf", "cand", vd=90.0, pgf=float("nan")),
        _record("Gone", "skip", vd=float("nan"), pgf=0.55),
        _record("delta", "cand", vd=69.99, pgf=0.55),
        _record("gamma", "cand", vd=45.0, pgf=0.4375),
        _record("Alpha", "SiO2", vd=100.0, pgf=0.75),
        _record("alpha", "ami", vd=100.0, pgf=0.75),
        _record("REF", "other", vd=80.0, pgf=0.625),
    ]


def _independent_partner_ranking(table, ref_name, ref_catalog):
    """Rank the partners straight off the frame."""
    records = table.frame[["name", "catalog", "vd", "pgf"]].to_dict("records")
    positions = [
        i
        for i, r in enumerate(records)
        if r["name"] == ref_name and r["catalog"] == ref_catalog
    ]
    assert positions, f"{ref_name}/{ref_catalog} must be in the table"
    ref = records[positions[0]]
    ref_vd = float(ref["vd"])
    ref_pgf = float(ref["pgf"])
    ranked = []
    for i, r in enumerate(records):
        if i == positions[0]:
            continue
        vd, pgf = r["vd"], r["pgf"]
        if vd is None or pgf is None:
            continue
        vd, pgf = float(vd), float(pgf)
        if not math.isfinite(vd) or not math.isfinite(pgf):
            continue
        delta_vd = vd - ref_vd
        delta_pgf = pgf - ref_pgf
        if abs(delta_vd) < 10.0:
            continue
        ranked.append(
            (
                abs(delta_pgf) / abs(delta_vd),
                -abs(delta_vd),
                str(r["name"]).casefold(),
                str(r["catalog"]).casefold(),
                i,
                r["name"],
                r["catalog"],
            )
        )
    ranked.sort()
    return ranked


# --- the N-BK7 row is the table's own row --------------------------------------


def test_nbk7_row_equals_the_stored_lookup_fields(table):
    # mutation: a vd computed from the dispersion formula instead of read
    # from the row; a provenance hard-coded to "catalog".
    expected = table.lookup("N-BK7")
    result = glasses.find(table, name="N-BK7")
    (row,) = result["rows"]
    for key, column in (
        ("nd", "nd"),
        ("vd", "vd"),
        ("pgf", "pgf"),
        ("dpgf", "dpgf"),
        ("lambda_min_um", "lambda_min"),
        ("lambda_max_um", "lambda_max"),
    ):
        assert row[key] == float(expected[column]), key
    assert row["nd"] == 1.5168
    assert row["vd"] == 64.17
    assert row["provenance"] == {
        "nd": "catalog",
        "vd": "catalog",
        "pgf": "derived",
        "dpgf": "catalog",
    }
    assert row["name"] == "N-BK7" and row["catalog"] == "schott"
    json.dumps(result, allow_nan=False)


# --- name mode, casefold on both sides -----------------------------------------


def test_sf5_name_mode_returns_exactly_the_two_catalogs(table):
    # mutation: deduplicating by name, which would drop one of the two SF5s.
    result = glasses.find(table, name="SF5")
    assert result["mode"] == "name"
    assert result["total_matches"] == 2
    assert [(r["name"], r["catalog"]) for r in result["rows"]] == [
        ("SF5", "hikari"),
        ("SF5", "schott"),
    ]


def test_query_casefold_matches_stored_case(table):
    # mutation: .lower() vs stored "SiO2" on one side only, so "n-bk7" finds
    # nothing or "SCHOTT" narrows to nothing.
    (row,) = glasses.find(table, name="n-bk7")["rows"]
    assert row["name"] == "N-BK7"
    result = glasses.find(table, name="sf5", catalog="SCHOTT")
    assert [(r["name"], r["catalog"]) for r in result["rows"]] == [("SF5", "schott")]


def test_sio2_catalog_found_under_both_spellings(table):
    # mutation: one-sided casefold on the catalog: "sio2" finds no rows.
    lower = glasses.find(table, catalog="sio2")
    upper = glasses.find(table, catalog="SIO2")
    assert lower == upper
    assert lower["rows"], "the SiO2 catalog must have rows"
    assert all(r["catalog"] == "SiO2" for r in lower["rows"])
    assert any(r["name"] == "Malitson" for r in lower["rows"])


def test_casefold_reaches_beyond_lower():
    # mutation: .lower() instead of .casefold(): "STRASSE" would not find
    # the stored "Straße" (casefold folds ß to ss, lower does not).
    synthetic = _table([_record("Straße", "c1")])
    result = glasses.find(synthetic, name="STRASSE")
    assert result["total_matches"] == 1
    assert result["rows"][0]["name"] == "Straße"
    json.dumps(result, allow_nan=False)


# --- a missing value is null, never 0 ------------------------------------------


def test_amtir1_missing_values_are_null_with_missing_provenance(table):
    # mutation: NaN coerced to 0.0 in the row.
    (row,) = glasses.find(table, name="AMTIR-1")["rows"]
    assert row["nd"] is None and row["vd"] is None
    assert row["pgf"] is None and row["dpgf"] is None
    assert row["provenance"] == {
        "nd": "missing",
        "vd": "missing",
        "pgf": "missing",
        "dpgf": "missing",
    }
    assert row["lambda_min_um"] == 1.0 and row["lambda_max_um"] == 14.0
    json.dumps({"row": row}, allow_nan=False)


def test_nd_bound_excludes_the_missing_nd_row(table):
    # mutation: NaN treated as 0 — 0.0 would pass 0 <= nd <= 2 and AMTIR-1
    # would be back in the answer (every ami row misses nd, so the schott
    # box is the positive control that the box itself returns rows).
    ami = glasses.find(table, nd_min=0.0, nd_max=2.0, catalog="ami")
    assert "AMTIR-1" not in [r["name"] for r in ami["rows"]]
    # limit=200 covers every schott row (the catalog holds 171), so a
    # missing row here is the bound, never the truncation.
    schott = glasses.find(table, nd_min=0.0, nd_max=2.0, catalog="schott", limit=200)
    assert "N-BK7" in [r["name"] for r in schott["rows"]]


# --- search equals a pandas mask; inclusive; truncation ------------------------


def test_search_equals_an_independent_pandas_mask(table):
    # mutation: strict < instead of <=, or no notna test on the bounded
    # column: the mask here settles count and names.
    frame = table.frame
    box = (
        (frame["nd"] >= 1.6)
        & (frame["nd"] <= 1.7)
        & (frame["vd"] >= 50.0)
        & (frame["vd"] <= 60.0)
    )
    expected = [
        (str(n).casefold(), str(c).casefold())
        for n, c in zip(frame.loc[box, "name"], frame.loc[box, "catalog"], strict=True)
    ]
    expected.sort()
    result = glasses.find(
        table, nd_min=1.6, nd_max=1.7, vd_min=50.0, vd_max=60.0, limit=200
    )
    assert result["mode"] == "search"
    assert result["total_matches"] == len(expected)
    got = [(r["name"].casefold(), r["catalog"].casefold()) for r in result["rows"]]
    # The returned head is the ordered head of the mask, whether or not the
    # limit bit in; total_matches pins the count either way.
    assert got == expected[: len(got)]
    assert result["truncated"] is (len(got) < len(expected))


def test_exact_bound_rows_are_inclusive(table):
    # mutation: nd_min <= nd changed to nd_min < nd (and the mirror at
    # nd_max), which drops the row standing exactly on the bound.
    frame = table.frame
    mask = (frame["catalog"] == "schott") & (frame["nd"] == 1.5168)
    expected = sorted(str(n).casefold() for n in frame.loc[mask, "name"])
    result = glasses.find(table, nd_min=1.5168, nd_max=1.5168, catalog="schott")
    assert sorted(r["name"].casefold() for r in result["rows"]) == expected
    assert "n-bk7" in expected  # the pinned row stands on both bounds at once


def test_catalog_only_search_works(table):
    # mutation: a numeric bound required, refusing a catalog-only search.
    result = glasses.find(table, catalog="hoya")
    assert result["mode"] == "search"
    count = int((table.frame["catalog"] == "hoya").sum())
    assert result["total_matches"] == count
    assert all(r["catalog"] == "hoya" for r in result["rows"])


def test_limit_truncates_with_total_intact(table):
    # mutation: total_matches counted after truncation, or truncated stuck
    # at False.
    small = glasses.find(table, nd_min=1.0, limit=5)
    wide = glasses.find(table, nd_min=1.0, limit=200)
    assert len(small["rows"]) == 5
    assert small["total_matches"] == wide["total_matches"] > 200
    assert small["truncated"] is True
    assert wide["truncated"] is True


# --- synthetic ordering, provenance honesty ------------------------------------


def test_search_order_follows_casefold_not_ascii():
    # mutation: plain sort: "Banana" before "apple", "SiO2" before "ami".
    synthetic = _table(
        [
            _record("apple"),
            _record("Banana"),
            _record("Cherry", "SiO2"),
            _record("Cherry", "ami"),
            _record("Excluded", nd=2.0),
        ]
    )
    result = glasses.find(synthetic, nd_min=1.4, nd_max=1.6)
    assert [(r["name"], r["catalog"]) for r in result["rows"]] == [
        ("apple", "cand"),
        ("Banana", "cand"),
        ("Cherry", "ami"),
        ("Cherry", "SiO2"),
    ]


def test_user_provenance_is_reported_as_user():
    # mutation: provenance hard-coded to one of catalog/derived/missing.
    synthetic = _table(
        [
            _record(
                "USR",
                provenance_nd="user",
                provenance_vd="user",
                provenance_pgf="user",
                provenance_dpgf="user",
            )
        ]
    )
    (row,) = glasses.find(synthetic, name="USR")["rows"]
    assert row["provenance"] == {
        "nd": "user",
        "vd": "user",
        "pgf": "user",
        "dpgf": "user",
    }


def test_nan_value_with_catalog_provenance_reports_missing():
    # mutation: trusting the provenance column over the value it describes.
    synthetic = _table([_record("FAKE", vd=float("nan"), pgf=float("nan"))])
    (row,) = glasses.find(synthetic, name="FAKE")["rows"]
    assert row["vd"] is None and row["pgf"] is None
    assert row["provenance"]["vd"] == "missing"
    assert row["provenance"]["pgf"] == "missing"
    assert row["provenance"]["nd"] == "catalog"


def test_nan_dpgf_and_lambdas_are_null():
    # mutation: NaN surviving into the row, so json.dumps(allow_nan=False)
    # raises on the answer.
    synthetic = _table(
        [
            _record(
                "HOLE",
                dpgf=float("nan"),
                lambda_min=float("nan"),
                lambda_max=float("nan"),
            )
        ]
    )
    (row,) = glasses.find(synthetic, name="HOLE")["rows"]
    assert row["dpgf"] is None and row["provenance"]["dpgf"] == "missing"
    assert row["lambda_min_um"] is None and row["lambda_max_um"] is None
    json.dumps({"row": row}, allow_nan=False)


# --- the partner search --------------------------------------------------------


def test_partner_n_sf5_top_matches_independent_ranking(table):
    # mutation: rank by |delta_vd| only, rank by delta_pgf without abs, or
    # drop the reference exclusion — each changes this order or these values.
    ranked = _independent_partner_ranking(table, "N-SF5", "schott")
    result = glasses.find(table, partner_of=["N-SF5", "schott"], limit=6)
    assert result["mode"] == "partner"
    assert [(r["name"], r["catalog"]) for r in result["rows"]] == [
        (name, catalog) for *_, name, catalog in ranked[:6]
    ]
    for row, entry in zip(result["rows"], ranked[:6], strict=True):
        assert row["figure"] == pytest.approx(entry[0])
    # the Ground anchor: NICF-A hikari leads with figure 0.000943.
    assert result["rows"][0]["name"] == "NICF-A"
    assert result["rows"][0]["figure"] == pytest.approx(0.000943, abs=1e-6)


def test_partner_full_ranking_and_tie_breaks():
    # mutation: tie by figure alone (Beta would precede the 40s by input
    # order), by catalog with plain sort (SiO2 would precede ami), or by
    # name without casefold ("Alpha" would precede "Beta" wrongly placed).
    result = glasses.find(_table(_partner_rows()), partner_of=["REF", "refc"])
    assert [(r["name"], r["catalog"]) for r in result["rows"]] == [
        ("gamma", "cand"),
        ("alpha", "ami"),
        ("Alpha", "SiO2"),
        ("Beta", "cand"),
        ("REF", "other"),
    ]
    assert result["excluded_missing"] == 3
    assert result["total_matches"] == 5
    assert result["truncated"] is False
    assert "delta" not in [r["name"] for r in result["rows"]]
    assert result["reference"]["name"] == "REF"
    assert result["reference"]["catalog"] == "refc"


def test_partner_deltas_are_signed():
    # mutation: store |delta_vd| / |delta_pgf| instead of the signed
    # candidate minus reference.
    result = glasses.find(_table(_partner_rows()), partner_of=["REF", "refc"])
    gamma = next(r for r in result["rows"] if r["name"] == "gamma")
    assert gamma["delta_vd"] == -15.0
    assert gamma["delta_pgf"] == -0.0625
    assert gamma["figure"] == pytest.approx(0.0625 / 15.0)
    beta = next(r for r in result["rows"] if r["name"] == "Beta")
    assert beta["delta_vd"] == 20.0
    assert beta["delta_pgf"] == 0.125


def test_partner_excludes_reference_keeps_same_name():
    # mutation: exclude the reference by name instead of by frame index,
    # which would also drop the same-name glass of another catalog.
    result = glasses.find(_table(_partner_rows()), partner_of=["REF", "refc"])
    assert all(
        (r["name"], r["catalog"]) != ("REF", "refc") for r in result["rows"]
    )
    assert ("REF", "other") in [(r["name"], r["catalog"]) for r in result["rows"]]


def test_excluded_missing_counted_after_narrowing():
    # mutation: count the missing rows before the catalog filter.
    synthetic = _table(_partner_rows())
    whole = glasses.find(synthetic, partner_of=["REF", "refc"])
    assert whole["excluded_missing"] == 3
    cand = glasses.find(synthetic, partner_of=["REF", "refc"], catalog="cand")
    assert cand["excluded_missing"] == 2
    assert [r["name"] for r in cand["rows"]] == ["gamma", "Beta"]
    skip = glasses.find(synthetic, partner_of=["REF", "refc"], catalog="skip")
    assert skip["excluded_missing"] == 1
    assert skip["rows"] == []


def test_bound_excluded_missing_rows_are_not_counted():
    # mutation: count every row with any missing value regardless of the
    # narrowing: M misses only nd, so the nd bound drops it before the
    # missing check and it must NOT be counted.
    synthetic = _table(
        [
            _record("REF", "refc"),
            _record("M", "cand", nd=float("nan"), vd=80.0, pgf=0.625),
            _record("P", "cand", nd=1.5, vd=85.0, pgf=float("nan")),
        ]
    )
    bounded = glasses.find(synthetic, partner_of=["REF", "refc"], nd_min=1.0)
    assert bounded["excluded_missing"] == 1
    assert bounded["rows"] == []
    plain = glasses.find(synthetic, partner_of=["REF", "refc"])
    assert plain["excluded_missing"] == 1
    assert [r["name"] for r in plain["rows"]] == ["M"]
    assert plain["rows"][0]["nd"] is None


def test_min_delta_vd_default_is_ten_and_boundary_inclusive():
    # mutation: default floor 0 (the 9.995 row stays), or strict < at the
    # boundary (the exactly-10 row goes).
    rows = [
        _record("REF", "refc"),
        _record("edge", "cand", vd=70.0, pgf=0.625),
        _record("under", "cand", vd=69.995, pgf=0.625),
    ]
    synthetic = _table(rows)
    default = glasses.find(synthetic, partner_of=["REF", "refc"])
    assert [r["name"] for r in default["rows"]] == ["edge"]
    lowered = glasses.find(synthetic, partner_of=["REF", "refc"], min_delta_vd=9.99)
    assert [r["name"] for r in lowered["rows"]] == ["edge", "under"]


def test_max_delta_pgf_boundary_inclusive():
    # mutation: strict < instead of <= at the cap.
    rows = [
        _record("REF", "refc"),
        _record("at", "cand", vd=80.0, pgf=0.625),
        _record("over", "cand", vd=80.0, pgf=0.65),
    ]
    result = glasses.find(
        _table(rows), partner_of=["REF", "refc"], max_delta_pgf=0.125
    )
    assert [r["name"] for r in result["rows"]] == ["at"]


def test_partner_catalog_and_nd_bound_narrow_candidates():
    # mutation: the catalog or a bound applied to the reference instead of
    # the candidates, or not applied at all.
    synthetic = _table(_partner_rows())
    result = glasses.find(
        synthetic, partner_of=["REF", "refc"], catalog="cand", nd_min=1.45
    )
    assert [r["name"] for r in result["rows"]] == ["gamma", "Beta"]
    assert result["reference"]["catalog"] == "refc"
    wide = glasses.find(synthetic, partner_of=["REF", "refc"], nd_min=1.55)
    assert wide["rows"] == []
    assert wide["excluded_missing"] == 0


# --- mode, reference and excluded_missing exact --------------------------------


def test_result_shape_per_mode(table):
    # mutation: reference/excluded_missing set outside partner, "returned"
    # back in the key set, a row key added or dropped.
    name_result = glasses.find(table, name="N-BK7")
    search_result = glasses.find(table, catalog="hoya")
    partner_result = glasses.find(table, partner_of=["N-BK7", "schott"])
    assert name_result["mode"] == "name"
    assert search_result["mode"] == "search"
    assert partner_result["mode"] == "partner"
    for result in (name_result, search_result, partner_result):
        assert set(result) == _RESULT_KEYS
    for result in (name_result, search_result):
        assert result["reference"] is None
        assert result["excluded_missing"] is None
    assert partner_result["reference"] is not None
    assert isinstance(partner_result["excluded_missing"], int)
    assert set(partner_result["reference"]) == _ROW_KEYS
    for row in name_result["rows"] + search_result["rows"][:2]:
        assert set(row) == _ROW_KEYS
    for row in partner_result["rows"][:2]:
        assert set(row) == _ROW_KEYS | {"delta_vd", "delta_pgf", "figure"}
    json.dumps(partner_result, allow_nan=False)


def test_session_tool_matches_the_pure_find(table, session):
    # mutation: the tool drops or renames an argument between the session
    # and glasses.find.
    direct = glasses.find(table, nd_min=1.6, nd_max=1.7, limit=4)
    assert session.find_glasses(nd_min=1.6, nd_max=1.7, limit=4) == direct


# --- refusals, one step at a time ----------------------------------------------


@pytest.mark.parametrize(
    "kwargs,arg",
    [
        ({"name": 5}, "name"),
        ({"partner_of": ["a"]}, "partner_of"),
        ({"limit": 20.0}, "limit"),
        ({"limit": True}, "limit"),
        ({"nd_min": "1"}, "nd_min"),
    ],
    ids=repr,
)
def test_type_arguments_are_refused(table, kwargs, arg):
    # mutation: coercing (float(name), int(limit)) instead of refusing; the
    # name assertion dies on a step-1 message that omits the argument.
    with pytest.raises(ValueError) as info:
        glasses.find(table, **kwargs)
    text = str(info.value)
    assert _refusal(text) == "bad_input"
    assert arg in text


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "N-BK7", "partner_of": "N-SF5"},
        {"name": "N-BK7", "nd_min": 1.5},
        {"name": "N-BK7", "vd_max": 60.0},
        {"min_delta_vd": 12.0},
        {"max_delta_pgf": 0.01},
        # mutation: the guard skipped when only a catalog is given
        {"catalog": "schott", "min_delta_vd": 12.0},
        {"catalog": "schott", "max_delta_pgf": 0.01},
    ],
    ids=repr,
)
def test_mode_combinations_are_refused(table, kwargs):
    # mutation: filling min_delta_vd's default before the mode check, so a
    # plain search is refused; or quietly allowing name plus a bound.
    with pytest.raises(ValueError) as info:
        glasses.find(table, **kwargs)
    assert _refusal(str(info.value)) == "bad_input"


def test_nothing_given_names_the_four_ways_in(table):
    # mutation: defaulting to a full-table search instead of refusing.
    with pytest.raises(ValueError) as info:
        glasses.find(table)
    text = str(info.value)
    assert _refusal(text) == "bad_input"
    assert "give name, partner_of, a bound or a catalog" in text


@pytest.mark.parametrize(
    "kwargs",
    [
        {"nd_min": math.nan},
        {"nd_min": 1.7, "nd_max": 1.6},
        {"vd_min": math.nan},
        {"vd_min": 61.0, "vd_max": 60.0},
        {"catalog": "schott", "limit": 0},
        {"catalog": "schott", "limit": 201},
        {"partner_of": "N-BK7", "min_delta_vd": 0.0},
        {"partner_of": "N-BK7", "max_delta_pgf": -1.0},
    ],
    ids=repr,
)
def test_values_out_of_range_are_refused(table, kwargs):
    # mutation: NaN slipping through as a bound, inverted bounds accepted,
    # limit 0 allowed, a negative cap allowed.
    with pytest.raises(ValueError) as info:
        glasses.find(table, **kwargs)
    assert _refusal(str(info.value)) == "out_of_range"


def test_unknown_catalog_is_refused_with_suggestions(table):
    # mutation: no did_you_mean, or the catalog list dropped from the
    # message.
    with pytest.raises(ValueError) as info:
        glasses.find(table, catalog="schot")
    text = str(info.value)
    assert _refusal(text) == "unknown_name"
    assert "Did you mean: schott?" in text
    assert "hikari" in text and "sumita" in text


def test_unknown_glass_offers_n_bk7(table):
    # mutation: the suggestion pool is the catalogs, or empty.
    with pytest.raises(ValueError) as info:
        glasses.find(table, name="N-BK")
    text = str(info.value)
    assert _refusal(text) == "unknown_material"
    suggested = text.split("Did you mean: ")[1]
    assert "N-BK7," in suggested or "N-BK7?" in suggested


def test_known_glass_outside_named_catalog_names_the_holders(table):
    # mutation: refused as unknown_name, or naming every catalog instead of
    # the ones that hold it.
    with pytest.raises(ValueError) as info:
        glasses.find(table, name="N-BK7", catalog="ohara")
    text = str(info.value)
    assert _refusal(text) == "unknown_material"
    assert "ohara" in text and "schott" in text
    assert "hikari" not in text


def test_bare_partner_of_across_catalogs_is_ambiguous(table):
    # mutation: the top-level catalog silently picks the reference, so the
    # ambiguity never surfaces.
    with pytest.raises(ValueError) as info:
        glasses.find(table, partner_of="SF5")
    text = str(info.value)
    assert _refusal(text) == "ambiguous_name"
    assert "hikari" in text and "schott" in text
    result = glasses.find(table, partner_of=["SF5", "schott"])
    assert result["mode"] == "partner"
    assert result["reference"]["catalog"] == "schott"


def test_synthetic_reference_nan_pgf_refuses_missing_data():
    # mutation: no step-7 check, so the ranking divides on NaN.
    synthetic = _table([_record("R", "c1", pgf=float("nan"))])
    with pytest.raises(ValueError) as info:
        glasses.find(synthetic, partner_of=["R", "c1"])
    text = str(info.value)
    assert _refusal(text) == "missing_data"
    assert "pgf" in text


def test_type_error_beats_unknown_catalog(table):
    # mutation: the catalog checked before the types, so a bad type gets
    # [unknown_name].
    with pytest.raises(ValueError) as info:
        glasses.find(table, catalog="bogus", name=5)
    assert _refusal(str(info.value)) == "bad_input"


# --- the shared frame is never modified -----------------------------------------


def test_shared_frame_is_never_touched(table):
    # mutation: an in-place filter (drop/loc assignment on table.frame).
    frame = table.frame
    before = frame.copy()
    glasses.find(table, name="SF5")
    glasses.find(table, catalog="schott", nd_min=1.5, limit=3)
    glasses.find(table, partner_of=["N-SF5", "schott"], catalog="ohara")
    with pytest.raises(ValueError):
        glasses.find(table, partner_of="SF5")
    assert table.frame is frame
    assert table.frame.equals(before)


# --- a torch caller gets the NumPy answer --------------------------------------


def test_torch_caller_gets_the_numpy_result(tmp_path):
    # mutation: the body runs outside _exclusive, so the caller's backend
    # reaches the computation or is left switched.
    if "torch" not in be.list_available_backends():
        pytest.skip("PyTorch is not installed")
    session = DesignSession(tmp_path)
    numpy_call = session.find_glasses(partner_of=["N-SF5", "schott"], limit=4)
    be.set_backend("torch")
    try:
        assert be.get_backend() == "torch"
        assert session.find_glasses(partner_of=["N-SF5", "schott"], limit=4) == (
            numpy_call
        )
        assert be.get_backend() == "torch"
    finally:
        be.set_backend("numpy")


# --- strict JSON, registration, FIX entries -------------------------------------


def test_every_answer_is_strict_json(table):
    # mutation: NaN or numpy scalars leaking into the rows.
    for kwargs in (
        {"name": "AMTIR-1"},
        {"catalog": "ami"},
        {"nd_min": 1.4, "nd_max": 1.45},
        {"partner_of": ["N-SF5", "schott"]},
    ):
        json.dumps(glasses.find(table, **kwargs), allow_nan=False)


def test_find_glasses_is_registered_read_only(tmp_path):
    # mutation: registered with the edit/write annotation set, or with a
    # description override.
    (entry,) = [row for row in _DESIGN_TOOLS if row[0] == "find_glasses"]
    assert entry[1] is _ANNOTATIONS
    tools = asyncio.run(create_server(tmp_path).list_tools())
    (tool,) = [t for t in tools if t.name == "find_glasses"]
    note = tool.annotations
    assert (
        note.read_only_hint,
        note.destructive_hint,
        note.idempotent_hint,
        note.open_world_hint,
    ) == (True, None, None, False)
    assert tool.description == inspect.getdoc(DesignSession.find_glasses)


def test_new_codes_have_fixes_and_appear_in_the_instructions(tmp_path):
    # mutation: a code added without a FIX entry, or dropped from the
    # instructions' code list, or the sentence on find_glasses reworded.
    assert FIX[Refusal.AMBIGUOUS_NAME] == (
        "pass the pair [name, catalog] to say which glass"
    )
    assert FIX[Refusal.MISSING_DATA] == (
        "pick a reference glass whose catalog has the value the message names"
    )
    text = create_server(tmp_path).instructions
    match = re.search(r"the code one of ([^;]+);", text)
    assert match is not None
    codes = [code.strip() for code in match.group(1).split(",")]
    assert "ambiguous_name" in codes and "missing_data" in codes
    assert len(codes) == len(Refusal)
    assert _GLASSES_NOTE in text
    assert (
        "find_glasses looks a glass up by name, searches by nd/vd range, or "
        "ranks achromat partners for partner_of by |delta_pgf|/|delta_vd|; a "
        "value the catalog lacks is null (never 0), and nd, vd, pgf and dpgf "
        "each carry their provenance."
    ) in text


# --- a duplicate pair resolves to the built-in (first) row ----------------------


def test_pair_resolves_to_the_builtin_first_row():
    # mutation: take the LAST matching row (the user one), or refuse the
    # duplicate pair as ambiguous.
    rows = [
        _record("DUP", "schott", nd=1.5, vd=60.0, pgf=0.5),
        _record(
            "DUP",
            "schott",
            nd=1.9,
            vd=90.0,
            pgf=0.7,
            provenance_nd="user",
            provenance_vd="user",
            provenance_pgf="user",
            provenance_dpgf="user",
        ),
    ]
    synthetic = _table(rows)
    result = glasses.find(synthetic, partner_of=["DUP", "schott"])
    assert result["reference"]["nd"] == 1.5
    assert result["reference"]["provenance"]["nd"] == "catalog"
    assert [r["name"] for r in result["rows"]] == ["DUP"]
    assert result["rows"][0]["provenance"]["nd"] == "user"
    assert glasses.find(synthetic, name="DUP")["total_matches"] == 2


# --- the top-level catalog filters candidates only ------------------------------


def test_top_level_catalog_never_picks_the_reference(table):
    # mutation: the catalog picks the reference (SF5+schott would succeed),
    # or the reference is checked against it (N-BK7+ohara would be refused).
    with pytest.raises(ValueError) as info:
        glasses.find(table, partner_of="SF5", catalog="schott")
    assert _refusal(str(info.value)) == "ambiguous_name"
    result = glasses.find(table, partner_of="N-BK7", catalog="ohara")
    assert result["mode"] == "partner"
    assert result["reference"]["catalog"] == "schott"
    assert result["rows"], "ohara must offer candidates"
    assert all(r["catalog"] == "ohara" for r in result["rows"])


# --- steps 4 and 5 also police the partner_of pair -------------------------------


def test_partner_pair_with_unknown_catalog_is_unknown_name(table):
    # mutation: steps 4-5 checked only on the name and the top-level
    # catalog, so a bogus pair catalog slips past or gets the wrong code.
    with pytest.raises(ValueError) as info:
        glasses.find(table, partner_of=["SF5", "bogus"])
    assert _refusal(str(info.value)) == "unknown_name"


def test_partner_of_unknown_glass_offers_suggestions(table):
    # mutation: no did_you_mean on the partner_of name refusal.
    with pytest.raises(ValueError) as info:
        glasses.find(table, partner_of="NOPE")
    assert _refusal(str(info.value)) == "unknown_material"
    with pytest.raises(ValueError) as info:
        glasses.find(table, partner_of="N-SF55")
    text = str(info.value)
    assert _refusal(text) == "unknown_material"
    suggested = text.split("Did you mean: ")[1]
    assert "N-SF5," in suggested or "N-SF5?" in suggested


def test_partner_pair_outside_named_catalog_names_the_holders(table):
    # mutation: the pair never checked against its catalog (this would
    # succeed, ranking against an arbitrary N-BK7 row).
    with pytest.raises(ValueError) as info:
        glasses.find(table, partner_of=["N-BK7", "ohara"])
    text = str(info.value)
    assert _refusal(text) == "unknown_material"
    assert "ohara" in text and "schott" in text


# --- reference data and the isfinite rule ----------------------------------------


def test_amtir1_partner_refuses_missing_data_naming_both(table):
    # mutation: only pgf checked at step 7, or the reference ranked on NaN.
    with pytest.raises(ValueError) as info:
        glasses.find(table, partner_of="AMTIR-1")
    text = str(info.value)
    assert _refusal(text) == "missing_data"
    assert "vd" in text and "pgf" in text


def test_reference_with_infinite_vd_names_vd_only():
    # mutation: only pgf checked (an infinite vd would be ranked), or isnan
    # instead of isfinite (inf is not NaN).
    synthetic = _table([_record("R", "c1", vd=math.inf, pgf=0.5)])
    with pytest.raises(ValueError) as info:
        glasses.find(synthetic, partner_of=["R", "c1"])
    text = str(info.value)
    assert _refusal(text) == "missing_data"
    assert "vd" in text and "pgf" not in text


def test_infinite_nd_is_null_and_fails_its_bound():
    # mutation: isnan instead of isfinite: +inf reads as a value and passes
    # the lower bound.
    synthetic = _table([_record("InfND", "t", nd=math.inf), _record("Reg", "t")])
    (row,) = glasses.find(synthetic, name="InfND")["rows"]
    assert row["nd"] is None and row["provenance"]["nd"] == "missing"
    result = glasses.find(synthetic, nd_min=0.0, catalog="t")
    assert [r["name"] for r in result["rows"]] == ["Reg"]


# --- the step 1-3 branches -------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs,code,arg",
    [
        ({"nd_min": math.inf}, "out_of_range", "nd_min"),
        ({"nd_min": 10**400}, "out_of_range", "nd_min"),
        ({"nd_min": True}, "bad_input", "nd_min"),
        ({"limit": None}, "bad_input", "limit"),
        ({"catalog": 123}, "bad_input", "catalog"),
        ({"partner_of": ["SF5", 123]}, "bad_input", "partner_of"),
        ({"partner_of": "N-BK7", "min_delta_vd": -5.0}, "out_of_range", "min_delta_vd"),
        ({"vd_min": 61.0, "vd_max": 60.0}, "out_of_range", "vd_min"),
    ],
    ids=repr,
)
def test_step_branches(table, kwargs, code, arg):
    # mutation: any one of these branches answered with the wrong code; the
    # name assertion dies on a message that omits the offending argument.
    with pytest.raises(ValueError) as info:
        glasses.find(table, **kwargs)
    text = str(info.value)
    assert _refusal(text) == code
    assert arg in text


def test_tuple_partner_and_zero_cap_are_accepted(table):
    # mutation: only a list accepted (a tuple refused), or max_delta_pgf=0
    # treated as omitted and then refused.
    listed = glasses.find(table, partner_of=["SF5", "schott"])
    tupled = glasses.find(table, partner_of=("SF5", "schott"))
    assert tupled == listed
    capped = glasses.find(table, partner_of="N-BK7", max_delta_pgf=0)
    assert capped["mode"] == "partner"


# --- limits, reference shape, catalog list order ----------------------------------


def test_name_limit_truncates_sf5(table):
    # mutation: total_matches counted after the limit.
    result = glasses.find(table, name="SF5", limit=1)
    assert result["total_matches"] == 2
    assert len(result["rows"]) == 1
    assert result["truncated"] is True


def test_partner_limit_takes_the_top_of_the_full_ranking(table):
    # mutation: truncate before ranking, so the "top 3" are the first three
    # rows of scan order rather than of figure order.
    full = glasses.find(table, partner_of=["N-SF5", "schott"], limit=200)
    top = glasses.find(table, partner_of=["N-SF5", "schott"], limit=3)
    assert top["rows"] == full["rows"][:3]
    assert top["total_matches"] == full["total_matches"]
    assert top["truncated"] is True


def test_reference_has_no_delta_keys(table):
    # mutation: the reference row also carries delta_vd/delta_pgf/figure.
    result = glasses.find(table, partner_of=["N-BK7", "schott"])
    assert set(result["reference"]) == _ROW_KEYS
    for key in ("delta_vd", "delta_pgf", "figure"):
        assert key not in result["reference"]


def test_partner_vd_bounds_narrow_candidates(table):
    # mutation: the vd bounds ignored in partner mode.
    result = glasses.find(
        table, partner_of=["N-SF5", "schott"], vd_min=90.0, vd_max=100.0
    )
    assert result["rows"], "the high-vd window must keep the NICF group"
    assert all(90.0 <= r["vd"] <= 100.0 for r in result["rows"])


def test_unknown_catalog_lists_catalogs_by_casefold(table):
    # mutation: plain sorted(), which parks "SiO2" before "schott".
    with pytest.raises(ValueError) as info:
        glasses.find(table, catalog="qqq")
    text = str(info.value)
    assert _refusal(text) == "unknown_name"
    assert "schott, SiO2, sumita" in text


# --- which FIX each step-5 refusal carries ----------------------------------------


def test_name_refusals_carry_the_call_site_fix(table):
    # mutation: the default unknown_material FIX here instead of the
    # name-specific one.
    call_site = (
        "Fix: pass a glass name the table knows and, if you give a catalog, "
        "one that holds it"
    )
    for kwargs in ({"name": "N-BK"}, {"name": "N-BK7", "catalog": "ohara"}):
        with pytest.raises(ValueError) as info:
            glasses.find(table, **kwargs)
        text = str(info.value)
        assert text.endswith(call_site), text
        assert FIX[Refusal.UNKNOWN_MATERIAL] not in text


def test_partner_refusals_keep_the_default_fix(table):
    # mutation: the call-site fix swapped onto the partner_of refusals.
    default = "Fix: " + FIX[Refusal.UNKNOWN_MATERIAL]
    for kwargs in (
        {"partner_of": "N-SF55"},
        {"partner_of": ["N-BK7", "ohara"]},
    ):
        with pytest.raises(ValueError) as info:
            glasses.find(table, **kwargs)
        text = str(info.value)
        assert text.endswith(default), text
        assert "pass a glass name the table knows" not in text


# --- duplicated index labels are not the row identity -----------------------------


def test_duplicated_index_labels_give_the_same_partner_answer():
    # mutation: exclude the reference (and break ties) by index LABEL, which
    # a [7, 7, ...] index defeats.
    rows = _partner_rows()
    plain = glasses.find(_table(rows), partner_of=["REF", "refc"])
    sevens = glasses.find(
        _table(rows, index=[7] * len(rows)), partner_of=["REF", "refc"]
    )
    assert sevens == plain


# --- infinite candidates and an exact-match cap ------------------------------------


def test_infinite_candidates_counted_and_json_safe():
    # mutation: isna instead of isfinite — a +inf candidate is ranked, its
    # figure is inf, and allow_nan=False refuses the answer.
    rows = _partner_rows() + [
        _record("HiVd", "cand", vd=math.inf, pgf=0.55),
        _record("HiPgf", "cand", vd=80.0, pgf=math.inf),
    ]
    result = glasses.find(_table(rows), partner_of=["REF", "refc"])
    assert result["excluded_missing"] == 5
    names = [r["name"] for r in result["rows"]]
    assert "HiVd" not in names and "HiPgf" not in names
    json.dumps(result, allow_nan=False)


def test_max_delta_pgf_zero_keeps_only_exact_matches():
    # mutation: `if max_delta_pgf:` — 0 is falsy, the cap is skipped and the
    # near miss stays.
    rows = [
        _record("REF", "refc"),
        _record("twin", "cand", vd=80.0, pgf=0.5),
        _record("near", "cand", vd=80.0, pgf=0.5000001),
    ]
    result = glasses.find(_table(rows), partner_of=["REF", "refc"], max_delta_pgf=0)
    assert [r["name"] for r in result["rows"]] == ["twin"]
    assert result["rows"][0]["figure"] == 0.0


# --- the refusal steps keep their order ----------------------------------------------


def test_refusal_step_order_pairs(table):
    # mutation: step 3 before 2 (the NaN wins over the mode error), step 4
    # before 3, step 5 before 4, or a three-long pair reaching step 6.
    with pytest.raises(ValueError) as info:
        glasses.find(table, name="N-BK7", nd_min=math.nan)
    assert _refusal(str(info.value)) == "bad_input"
    with pytest.raises(ValueError) as info:
        glasses.find(table, catalog="bogus", limit=0)
    assert _refusal(str(info.value)) == "out_of_range"
    with pytest.raises(ValueError) as info:
        glasses.find(table, name="N-BK77", catalog="bogus")
    assert _refusal(str(info.value)) == "unknown_name"
    with pytest.raises(ValueError) as info:
        glasses.find(table, partner_of=["N-BK7", "schott", "x"])
    assert _refusal(str(info.value)) == "bad_input"


# --- a user duplicate of a single-catalog glass ---------------------------------------


def test_bare_partner_resolves_over_a_single_catalog_duplicate():
    # mutation: step 6 refuses whenever two or more ROWS share the name,
    # though R2 counts only two or more distinct catalogs.
    rows = [
        _record("QUARTZ", "quartzb", nd=1.5, vd=60.0, pgf=0.5),
        _record(
            "QUARTZ",
            "quartzb",
            nd=1.9,
            vd=90.0,
            pgf=0.7,
            provenance_nd="user",
            provenance_vd="user",
            provenance_pgf="user",
            provenance_dpgf="user",
        ),
    ]
    result = glasses.find(_table(rows), partner_of="QUARTZ")
    assert result["reference"]["nd"] == 1.5
    assert [r["name"] for r in result["rows"]] == ["QUARTZ"]
    assert result["rows"][0]["provenance"]["nd"] == "user"


# --- the catalog lists dedupe by casefold ------------------------------------------


def test_unknown_catalog_lists_a_casefold_duplicate_once():
    # mutation: _catalogs deduplicates by exact spelling, so the message
    # lists both "schott" and "Schott"; the assertion on WHICH spelling
    # survives kills a dedupe that keeps the last one instead of the first
    # by frame position.
    one = _table([_record("A", "schott"), _record("B", "Schott")])
    with pytest.raises(ValueError) as info:
        glasses.find(one, catalog="zzz")
    text = str(info.value)
    assert _refusal(text) == "unknown_name"
    assert text.split("Available: ")[1].split(".")[0] == "schott"
    two = _table([_record("A", "Schott"), _record("B", "schott")])
    with pytest.raises(ValueError) as info:
        glasses.find(two, catalog="zzz")
    assert str(info.value).split("Available: ")[1].split(".")[0] == "Schott"


def test_name_in_two_catalog_spellings_resolves_as_partner():
    # mutation: the step-6 distinct set drops its .casefold(), so "schott"
    # and "Schott" count as two catalogs and the call is refused
    # [ambiguous_name]; one casefolded catalog must resolve instead.
    synthetic = _table(
        [
            _record("GLASS", "schott"),
            _record("GLASS", "Schott", vd=80.0, pgf=0.625),
        ]
    )
    result = glasses.find(synthetic, partner_of="GLASS")
    assert result["mode"] == "partner"
    assert result["reference"]["catalog"] == "schott"
    pairs = [(r["name"], r["catalog"]) for r in result["rows"]]
    assert pairs == [("GLASS", "Schott")]
    json.dumps(result, allow_nan=False)


# --- an overflowing difference is dropped, not counted ------------------------------


def test_overflowing_delta_vd_is_dropped_not_counted():
    # mutation: no isfinite guard on delta_vd/delta_pgf/figure after the
    # deltas — 1e308 minus -1e308 overflows to inf, the row is returned and
    # json.dumps(allow_nan=False) refuses the answer; a variant that counts
    # the drop would push excluded_missing to 2.
    rows = [
        _record("R", "ref", vd=-1e308, pgf=0.5),
        _record("Drown", "cand", vd=1e308, pgf=0.5),
        _record("NoVd", "cand", vd=float("nan"), pgf=0.5),
    ]
    result = glasses.find(_table(rows), partner_of=["R", "ref"])
    assert [r["name"] for r in result["rows"]] == []
    assert result["total_matches"] == 0
    # NoVd's vd is genuinely missing and still counts; Drown's inf is a
    # difference, not a missing value.
    assert result["excluded_missing"] == 1
    json.dumps(result, allow_nan=False)


# --- partner-only arguments refused beside a name -----------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [{"min_delta_vd": 5.0}, {"max_delta_pgf": 0.05}],
    ids=repr,
)
def test_partner_arguments_are_refused_with_a_name(table, kwargs):
    # mutation: the step-2 guard removed — with a name given the "nothing
    # given" branch cannot fire to mask it, so the call would succeed.
    with pytest.raises(ValueError) as info:
        glasses.find(table, name="N-BK7", **kwargs)
    text = str(info.value)
    assert _refusal(text) == "bad_input"
    assert next(iter(kwargs)) in text


# --- a same-catalog figure tie ranks by casefold name -------------------------------


def test_partner_tie_inside_one_catalog_ranks_by_name():
    # mutation: name dropped from the rank key — "Banana" sits at the
    # earlier _pos, so frame order answers; a plain (non-casefold) sort
    # fails the same way, and the two pins below show the pair is a true
    # tie on figure and |delta_vd| before name decides.
    rows = [
        _record("REF", "refc"),
        _record("Banana", "cand", vd=80.0, pgf=0.625),
        _record("apple", "cand", vd=80.0, pgf=0.625),
    ]
    result = glasses.find(_table(rows), partner_of=["REF", "refc"])
    assert [r["name"] for r in result["rows"]] == ["apple", "Banana"]
    assert result["rows"][0]["figure"] == result["rows"][1]["figure"]
    assert result["rows"][0]["delta_vd"] == result["rows"][1]["delta_vd"] == 20.0


# --- the tie ranks by larger ABSOLUTE delta_vd ---------------------------------------


def test_negative_delta_vd_tie_ranks_by_absolute_size():
    # mutation: -delta_vd instead of -abs(delta_vd) in the rank key — both
    # differences here are negative, so the flip puts the smaller one
    # first. The dyadic values keep the figures exactly equal (0.125/25.0
    # and 0.25/50.0 are the same float), so |delta_vd| really decides.
    rows = [
        _record("REF", "refc"),
        _record("smallNeg", "cand", vd=35.0, pgf=0.375),  # delta_vd -25.0
        _record("bigNeg", "cand", vd=10.0, pgf=0.25),  # delta_vd -50.0
    ]
    result = glasses.find(_table(rows), partner_of=["REF", "refc"])
    assert [r["name"] for r in result["rows"]] == ["bigNeg", "smallNeg"]
    assert result["rows"][0]["delta_vd"] == -50.0
    assert result["rows"][1]["delta_vd"] == -25.0
    assert result["rows"][0]["figure"] == result["rows"][1]["figure"]


# --- the delta_pgf cap compares absolute values --------------------------------------


def test_max_delta_pgf_caps_negative_deltas_by_size():
    # mutation: abs dropped in the cap comparison — a negative delta_pgf
    # is never above a positive cap, so "deep" would stay in the answer.
    rows = [
        _record("REF", "refc"),
        _record("deep", "cand", vd=80.0, pgf=0.25),  # delta_pgf -0.25
        _record("shallow", "cand", vd=80.0, pgf=0.4375),  # delta_pgf -0.0625
    ]
    result = glasses.find(_table(rows), partner_of=["REF", "refc"], max_delta_pgf=0.1)
    assert [r["name"] for r in result["rows"]] == ["shallow"]
    assert result["rows"][0]["delta_pgf"] == -0.0625


# --- sharp-s catalog, and a missing vd under a 0.0 bound ------------------------------


def test_catalog_with_sharp_s_matches_its_casefold_spelling():
    # mutation: .lower() on catalog matching — "straße".lower() stays
    # "straße" and never equals "STRASSE".casefold() (which is "strasse"),
    # so step 4 would refuse the catalog as unknown.
    synthetic = _table([_record("G", "straße"), _record("H", "cand")])
    result = glasses.find(synthetic, catalog="STRASSE")
    assert result["mode"] == "search"
    assert [(r["name"], r["catalog"]) for r in result["rows"]] == [("G", "straße")]
    json.dumps(result, allow_nan=False)


def test_vd_min_zero_excludes_the_missing_vd_row():
    # mutation: a missing vd read as 0 — 0.0 would pass vd_min=0.0 and
    # "Gap" would be back in the answer, where only the stored 0.0 of
    # "Low" belongs (the bound itself stays inclusive).
    synthetic = _table(
        [
            _record("Gap", "t", vd=float("nan")),
            _record("Low", "t", vd=0.0),
            _record("High", "t", vd=30.0),
        ]
    )
    result = glasses.find(synthetic, vd_min=0.0, catalog="t")
    assert [r["name"] for r in result["rows"]] == ["High", "Low"]
    assert result["total_matches"] == 2
    json.dumps(result, allow_nan=False)


# --- |delta_vd| beats the name in the tie-break ------------------------------------


def test_partner_tie_prefers_larger_delta_vd_over_earlier_name():
    # mutation: the -abs(delta_vd) key deleted from the rank — the tie is
    # then broken by casefold name, putting "a" (|delta_vd| 20) before "b"
    # (40), against larger-|delta_vd|-first. The figures are the
    # same float (0.125/20.0 and 0.25/40.0 are two roundings of 1/160), so
    # only |delta_vd| may decide, and its order opposes the name order.
    rows = [
        _record("REF", "refc"),
        _record("a", "cand", vd=80.0, pgf=0.625),  # delta_vd 20.0
        _record("b", "cand", vd=100.0, pgf=0.75),  # delta_vd 40.0
    ]
    result = glasses.find(_table(rows), partner_of=["REF", "refc"])
    assert [r["name"] for r in result["rows"]] == ["b", "a"]
    assert result["rows"][0]["figure"] == result["rows"][1]["figure"]
    assert result["rows"][0]["delta_vd"] == 40.0
    assert result["rows"][1]["delta_vd"] == 20.0
    json.dumps(result, allow_nan=False)


# --- the tie ranks by name before catalog --------------------------------------------


def test_partner_tie_ranks_by_name_before_catalog():
    # mutation: name and catalog swapped in the rank — the tie then breaks
    # on catalog first, putting "b" (catalog "a") before "a" (catalog "z").
    # "b" also stands earlier in the frame, so dropping both keys and
    # settling by frame index fails this assertion the same way; the pins
    # show the pair is a true tie on figure and |delta_vd| first.
    rows = [
        _record("REF", "refc"),
        _record("b", "a", vd=80.0, pgf=0.625),
        _record("a", "z", vd=80.0, pgf=0.625),
    ]
    result = glasses.find(_table(rows), partner_of=["REF", "refc"])
    assert [(r["name"], r["catalog"]) for r in result["rows"]] == [
        ("a", "z"),
        ("b", "a"),
    ]
    assert result["rows"][0]["figure"] == result["rows"][1]["figure"]
    assert result["rows"][0]["delta_vd"] == result["rows"][1]["delta_vd"] == 20.0
    json.dumps(result, allow_nan=False)


# --- the step-5 holders list dedupes by casefold --------------------------------------


def test_step5_holder_listed_once_across_spellings():
    # mutation: _holders deduplicates by exact spelling, so the step-5
    # "not in catalog" message lists both "schott" and "Schott"; the table
    # holds a third catalog ("ami") so step 4 lets the call reach step 5,
    # and the second half swaps the row order to pin the surviving spelling
    # to the first row by frame position (keep-the-last fails that).
    one = _table(
        [
            _record("X", "schott"),
            _record("X", "Schott"),
            _record("Y", "ami"),
        ]
    )
    with pytest.raises(ValueError) as info:
        glasses.find(one, name="X", catalog="ami")
    text = str(info.value)
    assert _refusal(text) == "unknown_material"
    assert "'ami'" in text
    assert text.split("it is held by ")[1].split(" Fix:")[0] == "schott."
    two = _table(
        [
            _record("X", "Schott"),
            _record("X", "schott"),
            _record("Y", "ami"),
        ]
    )
    with pytest.raises(ValueError) as info:
        glasses.find(two, name="X", catalog="ami")
    assert str(info.value).split("it is held by ")[1].split(" Fix:")[0] == "Schott."


# --- partner-only arguments refused in search mode ------------------------------------


@pytest.mark.parametrize(
    "kwargs,arg",
    [
        ({"nd_min": 1.5, "min_delta_vd": 5.0}, "min_delta_vd"),
        ({"nd_min": 1.5, "max_delta_pgf": 0.1}, "max_delta_pgf"),
    ],
    ids=repr,
)
def test_partner_arguments_are_refused_in_search_mode(table, kwargs, arg):
    # mutation: the step-2 guard narrowed to name mode — a bound is given,
    # so the "nothing given" branch cannot mask the gap and the call would
    # quietly return a search result instead of refusing.
    with pytest.raises(ValueError) as info:
        glasses.find(table, **kwargs)
    text = str(info.value)
    assert _refusal(text) == "bad_input"
    assert arg in text


# --- an overflowing delta_pgf is dropped ----------------------------------------------


def test_overflowing_delta_pgf_is_dropped_not_returned():
    # mutation: the post-delta isfinite guard checks only delta_vd — here
    # delta_vd is a plain 20.0 while 1e308 minus -1e308 overflows
    # delta_pgf to inf (and the figure with it), so under that mutation the
    # candidate is returned and json.dumps(allow_nan=False) refuses the
    # answer. Q shares the reference's finite-but-huge pgf yet its own
    # figure (1e308/20.0) is finite, so it must stay.
    rows = [
        _record("R", "ref", vd=60.0, pgf=-1e308),
        _record("P", "cand", vd=80.0, pgf=1e308),  # delta_pgf overflows
        _record("Q", "cand", vd=80.0, pgf=0.625),
    ]
    result = glasses.find(_table(rows), partner_of=["R", "ref"])
    names = [r["name"] for r in result["rows"]]
    assert "P" not in names
    assert names == ["Q"]
    assert result["total_matches"] == 1
    # P's stored vd and pgf are finite; the overflow is a difference, not
    # a missing value, so excluded_missing stays 0.
    assert result["excluded_missing"] == 0
    json.dumps(result, allow_nan=False)


# --- an overflowing figure, and the order of the holders ----------------------


def test_a_partner_whose_figure_overflows_is_dropped_and_not_missing():
    # mutation: math.isfinite(figure) removed. 1e308 over a delta_vd of 0.1 is
    # infinite, which strict JSON cannot carry.
    synthetic = _table(
        [
            _record("REF", "refc", vd=60.0, pgf=0.0),
            _record("Far", "cand", vd=60.1, pgf=1e308),
        ]
    )
    result = glasses.find(synthetic, partner_of=["REF", "refc"], min_delta_vd=0.1)
    assert result["rows"] == []
    assert result["excluded_missing"] == 0
    json.dumps(result, allow_nan=False)


def test_the_holders_of_a_glass_are_named_in_casefold_order():
    # mutations: a plain sort (SiO2 first) or no sort (the table's order)
    synthetic = _table(
        [_record("G", "SiO2"), _record("G", "schott"), _record("G", "ami")]
    )
    with pytest.raises(ValueError) as info:
        glasses.find(synthetic, partner_of="G")
    text = str(info.value)
    assert _refusal(text) == "ambiguous_name"
    assert "ami, schott, SiO2" in text
