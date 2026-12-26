"""Read-only glass finder over Optiland's own ``GlassTable``.

:func:`find` answers three questions about the glasses Optiland knows. With
``name`` it looks a glass up and returns every row of it; with the nd/vd
bounds and/or a ``catalog`` it searches the table inclusively; with
``partner_of`` it ranks every other glass as an achromat partner of the
reference by ``|delta_pgf| / |delta_vd|``. The table is an argument, not a
global: the session passes ``GlassTable.load()`` and a test passes a
synthetic ``GlassTable(frame)``. Nothing here mutates the shared cached
frame, and nothing here imports ``mcp``.

A value the table lacks is ``null`` with provenance ``missing``, never ``0``;
names and catalogs match by ``str.casefold()`` on both sides. All validation
and refusals live here: a refusal is a ``ValueError`` of the form
``[code] problem. Fix: remedy`` built by :func:`refuse`, and the steps run in
a fixed order, first failing step wins.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from optivibe_optiland._compat import did_you_mean
from optivibe_optiland.refusals import Refusal, refuse

if TYPE_CHECKING:
    from optiland.materials import GlassTable

# The closed range of ``limit``, the default floor on |delta_vd| for a
# partner candidate (a smaller Abbe difference gives no achromat, and a
# floor of 0 would divide the figure by zero), and the call-site remedy of
# the step-5 refusals raised for ``name``.
_LIMIT_RANGE = (1, 200)
_MIN_DELTA_VD_DEFAULT = 10.0
_NAME_FIX = (
    "pass a glass name the table knows and, if you give a catalog, one that holds it"
)
_VALUE_FIELDS = ("nd", "vd", "pgf", "dpgf")
_ROW_COLUMNS = (
    "name",
    "catalog",
    "nd",
    "vd",
    "pgf",
    "dpgf",
    "lambda_min",
    "lambda_max",
    "provenance_nd",
    "provenance_vd",
    "provenance_pgf",
    "provenance_dpgf",
)


def _finite(value: Any) -> float | None:
    """Return ``value`` as a finite float, or None when it is not one.

    ``None``, ``True``/``False``, NaN, the infinities and anything
    ``float()`` refuses all read as missing: a value the table cannot stand
    behind is null, never 0.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _records(table: GlassTable) -> list[dict[str, Any]]:
    """Copy the table's rows out positionally, leaving the frame untouched.

    ``to_dict("records")`` copies each row, so no downstream filter can write
    through to the shared cached frame; ``_pos`` carries the positional row
    number, which is what "frame index" means here — the frame's own index
    labels never enter, duplicated ones included.
    """
    records = table.frame[list(_ROW_COLUMNS)].to_dict("records")
    for position, record in enumerate(records):
        record["_pos"] = position
    return records


def _row(record: dict[str, Any]) -> dict[str, Any]:
    """The public row: the stored values, with nulls and honest provenance.

    A non-finite value becomes ``null`` and its provenance ``missing``,
    whatever the provenance column said; a provenance that is not a string
    reads as ``missing`` too, so the answer stays strict JSON. The
    ``lambda_*`` columns carry values but no provenance of their own.
    """
    values = {field: _finite(record[field]) for field in _VALUE_FIELDS}
    provenance = {}
    for field in _VALUE_FIELDS:
        stored = record[f"provenance_{field}"]
        good = values[field] is not None and isinstance(stored, str)
        provenance[field] = stored if good else "missing"
    return {
        "name": str(record["name"]),
        "catalog": str(record["catalog"]),
        **values,
        "lambda_min_um": _finite(record["lambda_min"]),
        "lambda_max_um": _finite(record["lambda_max"]),
        "provenance": provenance,
    }


def _check_text(what: str, value: Any) -> None:
    """Step 1: ``what`` must be null or a string."""
    if value is not None and not isinstance(value, str):
        raise refuse(
            Refusal.BAD_INPUT, f"{what} must be null or a string, got {value!r}."
        )


def _check_partner_of(value: Any) -> None:
    """Step 1: ``partner_of`` is null, a name, or a [name, catalog] pair."""
    if value is None or isinstance(value, str):
        return
    if (
        isinstance(value, list | tuple)
        and len(value) == 2
        and all(isinstance(item, str) for item in value)
    ):
        return
    raise refuse(
        Refusal.BAD_INPUT,
        f"partner_of must be null, a glass name, or a [name, catalog] pair, "
        f"got {value!r}.",
    )


def _check_number(what: str, value: Any) -> None:
    """Step 1: a number argument is null, an int or a float; never a bool."""
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise refuse(
            Refusal.BAD_INPUT, f"{what} must be null or a number, got {value!r}."
        )


def _number(what: str, value: Any) -> float | None:
    """Step 3: the given number as a finite float, or an ``[out_of_range]``.

    An ``int`` too large for a float overflows here rather than escaping
    uncoded; it is not a finite value either.
    """
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise refuse(
            Refusal.OUT_OF_RANGE, f"{what} must be a finite number, got {value!r}."
        ) from exc
    if not math.isfinite(number):
        raise refuse(
            Refusal.OUT_OF_RANGE, f"{what} must be a finite number, got {value!r}."
        )
    return number


def _catalogs(records: list[dict[str, Any]]) -> list[str]:
    """Every catalog the table holds, deduplicated by casefold, then sorted.

    Two spellings of one catalog (``schott`` and ``Schott``) are one entry:
    the first spelling in frame (positional) order is kept, so a message
    reads as the table reads and never depends on set iteration order.
    """
    kept: dict[str, str] = {}
    for record in records:
        catalog = str(record["catalog"])
        kept.setdefault(catalog.casefold(), catalog)
    return sorted(kept.values(), key=str.casefold)


def _names(records: list[dict[str, Any]]) -> list[str]:
    """Every unique name the table holds, sorted by casefold, spelling second.

    ``(casefold, spelling)`` makes the order deterministic even when two
    stored names casefold to the same key.
    """
    return sorted({str(r["name"]) for r in records}, key=lambda s: (s.casefold(), s))


def _matching(
    records: list[dict[str, Any]],
    name: str,
    catalog: str | None = None,
) -> list[dict[str, Any]]:
    """The rows of ``name``, casefold-matched, optionally in one catalog."""
    want = name.casefold()
    rows = [r for r in records if str(r["name"]).casefold() == want]
    if catalog is not None:
        cat = catalog.casefold()
        rows = [r for r in rows if str(r["catalog"]).casefold() == cat]
    return rows


def _holders(records: list[dict[str, Any]], name: str) -> list[str]:
    """The catalogs that hold ``name``, deduplicated by casefold, then sorted.

    As in :func:`_catalogs`: spellings that casefold together are one entry
    and the first one in frame (positional) order is kept.
    """
    want = name.casefold()
    kept: dict[str, str] = {}
    for record in records:
        if str(record["name"]).casefold() == want:
            catalog = str(record["catalog"])
            kept.setdefault(catalog.casefold(), catalog)
    return sorted(kept.values(), key=str.casefold)


def _check_catalog(what: str, value: str | None, catalogs: list[str]) -> None:
    """Step 4: a named catalog must be one the table knows."""
    if value is None:
        return
    if not any(c.casefold() == value.casefold() for c in catalogs):
        raise refuse(
            Refusal.UNKNOWN_NAME,
            f"Unknown {what} {value!r}. Available: {', '.join(catalogs)}."
            f"{did_you_mean(value, catalogs)}",
        )


def _require_known(
    records: list[dict[str, Any]],
    glass: str,
    catalog: str | None,
    fix: str | None,
) -> None:
    """Step 5: the named glass exists, and ``catalog`` holds it if given.

    ``fix`` is the call-site remedy of the ``name`` refusals; ``None`` keeps
    the default of ``unknown_material``, which is what a ``partner_of``
    refusal should carry.
    """
    if not _matching(records, glass):
        raise refuse(
            Refusal.UNKNOWN_MATERIAL,
            f"Unknown glass {glass!r}.{did_you_mean(glass, _names(records))}",
            fix=fix,
        )
    if catalog is not None and not _matching(records, glass, catalog):
        raise refuse(
            Refusal.UNKNOWN_MATERIAL,
            f"Unknown glass {glass!r} in catalog {catalog!r}; it is held by "
            f"{', '.join(_holders(records, glass))}.",
            fix=fix,
        )


def _within_bounds(
    record: dict[str, Any],
    nd_low: float | None,
    nd_high: float | None,
    vd_low: float | None,
    vd_high: float | None,
) -> bool:
    """Whether the row passes every given bound, inclusively.

    A non-finite value never passes a bound on its column: a missing nd is
    not an nd of zero, and it is not an nd of any other number either.
    """
    for column, low, high in (("nd", nd_low, nd_high), ("vd", vd_low, vd_high)):
        if low is None and high is None:
            continue
        value = _finite(record[column])
        if value is None:
            return False
        if (low is not None and value < low) or (high is not None and value > high):
            return False
    return True


def _by_name(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows in name order: casefold name, casefold catalog, frame index."""
    return sorted(
        records,
        key=lambda r: (
            str(r["name"]).casefold(),
            str(r["catalog"]).casefold(),
            r["_pos"],
        ),
    )


def _result(
    mode: str,
    total_matches: int,
    rows: list[dict[str, Any]],
    *,
    reference: dict[str, Any] | None = None,
    excluded_missing: int | None = None,
) -> dict[str, Any]:
    """The one answer shape, with truncation read off what was returned."""
    return {
        "mode": mode,
        "total_matches": total_matches,
        "truncated": total_matches > len(rows),
        "reference": reference,
        "excluded_missing": excluded_missing,
        "rows": rows,
    }


def find(
    table: GlassTable,
    *,
    name: str | None = None,
    catalog: str | None = None,
    nd_min: float | None = None,
    nd_max: float | None = None,
    vd_min: float | None = None,
    vd_max: float | None = None,
    partner_of: str | list[str] | None = None,
    min_delta_vd: float | None = None,
    max_delta_pgf: float | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Search a glass table by name, by nd/vd bound, or for an achromat partner.

    Three modes, named by what the caller gives, validated in seven steps,
    first failing step wins; the table's frame is read, never modified. The
    full rules — modes, bounds, the partner ranking and tie-breaks,
    casefold matching, nulls and provenance — are stated once in
    ``DesignSession.find_glasses`` and not repeated here.

    Args:
        table: The glass table to read.
        name: A glass name, for name mode.
        catalog: A catalog to narrow the name, the search or the candidates.
        nd_min: Lowest nd accepted, inclusive.
        nd_max: Highest nd accepted, inclusive.
        vd_min: Lowest vd accepted, inclusive.
        vd_max: Highest vd accepted, inclusive.
        partner_of: The reference glass, as a name or [name, catalog].
        min_delta_vd: Smallest |delta_vd| worth ranking. Default 10.
        max_delta_pgf: Largest |delta_pgf| worth ranking; 0 allows only an
            exact match. Omit for no cap.
        limit: At most this many rows are returned, 1 to 200. Default 20.

    Returns:
        ``mode``, ``total_matches``, ``truncated``, ``reference`` and
        ``excluded_missing`` (the last two in partner mode only), and
        ``rows``, each with its stored values (a non-finite one is ``None``)
        and a provenance per value; partner rows add the signed
        ``delta_vd``, ``delta_pgf`` and ``figure``. The answer is strict
        JSON.

    Raises:
        ValueError: one of ``[bad_input]``, ``[out_of_range]``,
            ``[unknown_name]``, ``[unknown_material]``, ``[ambiguous_name]``
            or ``[missing_data]``; the code and message name the offending
            argument or value.
    """
    # Step 1: every argument's type, before any other question is asked.
    _check_text("name", name)
    _check_text("catalog", catalog)
    _check_partner_of(partner_of)
    for what, value in (
        ("nd_min", nd_min),
        ("nd_max", nd_max),
        ("vd_min", vd_min),
        ("vd_max", vd_max),
        ("min_delta_vd", min_delta_vd),
        ("max_delta_pgf", max_delta_pgf),
    ):
        _check_number(what, value)
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise refuse(Refusal.BAD_INPUT, f"limit must be an integer, got {limit!r}.")

    # Step 2: the mode, on the arguments as the caller gave them.
    bounds = (nd_min, nd_max, vd_min, vd_max)
    if name is not None and partner_of is not None:
        raise refuse(
            Refusal.BAD_INPUT,
            "give name or partner_of, not both: a lookup and a partner "
            "search are different calls.",
        )
    if name is not None and any(value is not None for value in bounds):
        raise refuse(
            Refusal.BAD_INPUT,
            "name mode takes no nd/vd bounds; drop them, or search by bound "
            "without name.",
        )
    if partner_of is None and (min_delta_vd is not None or max_delta_pgf is not None):
        raise refuse(
            Refusal.BAD_INPUT,
            "min_delta_vd and max_delta_pgf only mean something beside a "
            "partner_of reference.",
        )
    if (
        name is None
        and partner_of is None
        and catalog is None
        and all(value is None for value in bounds)
    ):
        raise refuse(Refusal.BAD_INPUT, "give name, partner_of, a bound or a catalog.")

    # Step 3: the numbers, converted once they are known to be numbers.
    nd_low = _number("nd_min", nd_min)
    nd_high = _number("nd_max", nd_max)
    vd_low = _number("vd_min", vd_min)
    vd_high = _number("vd_max", vd_max)
    delta_vd_floor = _number("min_delta_vd", min_delta_vd)
    delta_pgf_cap = _number("max_delta_pgf", max_delta_pgf)
    if nd_low is not None and nd_high is not None and nd_low > nd_high:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"nd_min must be at most nd_max, got {nd_low} and {nd_high}.",
        )
    if vd_low is not None and vd_high is not None and vd_low > vd_high:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"vd_min must be at most vd_max, got {vd_low} and {vd_high}.",
        )
    if not _LIMIT_RANGE[0] <= limit <= _LIMIT_RANGE[1]:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"limit must be from {_LIMIT_RANGE[0]} to {_LIMIT_RANGE[1]}, got {limit}.",
        )
    if delta_vd_floor is not None and delta_vd_floor <= 0:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"min_delta_vd must be greater than 0 (it sits under the "
            f"figure's divisor), got {delta_vd_floor}.",
        )
    if delta_pgf_cap is not None and delta_pgf_cap < 0:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"max_delta_pgf must be 0 or more, got {delta_pgf_cap}.",
        )

    records = _records(table)
    catalogs = _catalogs(records)

    # Step 4: the catalogs the caller named, the pair's included, before any
    # glass is looked up.
    _check_catalog("catalog", catalog, catalogs)
    pair: tuple[str, str] | None = None
    partner_name = partner_of
    partner_catalog = None
    if partner_of is not None and not isinstance(partner_of, str):
        pair = (partner_of[0], partner_of[1])
        partner_name, partner_catalog = pair
        _check_catalog("partner_of catalog", partner_catalog, catalogs)

    # Step 5: the glasses the caller named. The top-level catalog narrows
    # candidates only — a partner_of name is never checked against it.
    if name is not None:
        _require_known(records, name, catalog, _NAME_FIX)
    if partner_of is not None:
        _require_known(records, partner_name, partner_catalog, None)

    # Step 6: a bare partner_of name is ambiguous when two or more catalogs
    # hold it; a pair takes the first matching row by position, as lookup
    # does, even when a user row duplicates it.
    reference = None
    if partner_of is not None:
        if pair is None:
            matches = _matching(records, partner_name)
            distinct = {str(r["catalog"]).casefold() for r in matches}
            if len(distinct) >= 2:
                raise refuse(
                    Refusal.AMBIGUOUS_NAME,
                    f"{partner_name!r} is held by the catalogs "
                    f"{', '.join(_holders(records, partner_name))}.",
                )
        else:
            matches = _matching(records, partner_name, partner_catalog)
        reference = matches[0]

    # Step 7: the reference must have the numbers the ranking divides by.
    if reference is not None:
        missing = [f for f in ("vd", "pgf") if _finite(reference[f]) is None]
        if missing:
            raise refuse(
                Refusal.MISSING_DATA,
                f"the reference glass {reference['name']!r} "
                f"({reference['catalog']}) has no {' and '.join(missing)}.",
            )

    if name is not None:
        rows = _by_name(_matching(records, name, catalog))
        return _result("name", len(rows), [_row(r) for r in rows[:limit]])
    if partner_of is None:
        pool = records
        if catalog is not None:
            cat = catalog.casefold()
            pool = [r for r in pool if str(r["catalog"]).casefold() == cat]
        pool = [r for r in pool if _within_bounds(r, nd_low, nd_high, vd_low, vd_high)]
        rows = _by_name(pool)
        return _result("search", len(rows), [_row(r) for r in rows[:limit]])

    # Partner mode: every row but the reference (by position, so a same-name
    # glass of another catalog stays a candidate), narrowed, then ranked.
    ref_vd = _finite(reference["vd"])
    ref_pgf = _finite(reference["pgf"])
    floor = _MIN_DELTA_VD_DEFAULT if delta_vd_floor is None else delta_vd_floor
    wanted = None if catalog is None else catalog.casefold()
    excluded_missing = 0
    ranked: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    for record in records:
        if record["_pos"] == reference["_pos"]:
            continue
        if wanted is not None and str(record["catalog"]).casefold() != wanted:
            continue
        if not _within_bounds(record, nd_low, nd_high, vd_low, vd_high):
            continue
        vd = _finite(record["vd"])
        pgf = _finite(record["pgf"])
        if vd is None or pgf is None:
            excluded_missing += 1
            continue
        delta_vd = vd - ref_vd
        delta_pgf = pgf - ref_pgf
        if abs(delta_vd) < floor:
            continue
        if delta_pgf_cap is not None and abs(delta_pgf) > delta_pgf_cap:
            continue
        figure = abs(delta_pgf) / abs(delta_vd)
        # The floor is positive, so the division stood; two finite values
        # can still overflow to an infinite difference (vd -1e308 against
        # 1e308). Such a candidate is dropped like any other unusable row,
        # but it is not missing data, so excluded_missing does not count it.
        if not (
            math.isfinite(delta_vd)
            and math.isfinite(delta_pgf)
            and math.isfinite(figure)
        ):
            continue
        row = _row(record)
        row["delta_vd"] = delta_vd
        row["delta_pgf"] = delta_pgf
        row["figure"] = figure
        rank = (
            row["figure"],
            -abs(delta_vd),
            row["name"].casefold(),
            row["catalog"].casefold(),
            record["_pos"],
        )
        ranked.append((rank, row))
    ranked.sort(key=lambda entry: entry[0])
    rows = [row for _, row in ranked[:limit]]
    return _result(
        "partner",
        len(ranked),
        rows,
        reference=_row(reference),
        excluded_missing=excluded_missing,
    )
