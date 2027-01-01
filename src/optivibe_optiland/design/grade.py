"""Grade a lens against a task's criteria.

``grade`` first verifies the system (a lens that does not trace, or does not match the
task's aperture, field, object distance and wavelengths, is not measured at all),
then measures every graded row and compares it with its threshold. Every row carries
the value, the basis it was measured on and the reason for its verdict. A metric that
cannot be measured is ``refused``, never a pass; so is one whose value cannot be
trusted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from optivibe_optiland.design.criteria import METRICS, Criteria, Criterion
from optivibe_optiland.design.metrics import measure
from optivibe_optiland.design.result import SystemReport, Verdict, on_numpy
from optivibe_optiland.design.verify import verify_system

if TYPE_CHECKING:
    from collections.abc import Mapping

    from optiland.optic import Optic

    from optivibe_optiland.design.verify import Beams

__all__ = ["GradeResult", "GradeRow", "grade"]

RowVerdict = Literal["pass", "fail", "refused", "not_graded"]


@dataclass(frozen=True)
class GradeRow:
    """The outcome for one criterion.

    Attributes:
        criterion_id: Identifier of the criterion.
        metric: Metric name.
        klass: ``"required"``, ``"target"`` or ``"not_graded"``.
        comparator: ``"ge"``, ``"le"`` or ``"within"``; ``None`` for ``not_graded``.
        threshold: A number, or ``(lo, hi)`` for ``"within"``; ``None`` for
            ``not_graded``.
        value: The measured value; ``None`` when refused or not graded, except on
            an unreliable MTF row, which is refused and keeps its value.
        basis: What was measured (field, wavelength, sampling, governing grid field).
        verdict: ``"pass"``, ``"fail"``, ``"refused"`` or ``"not_graded"``.
        why: The comparison, or the reason for a refusal.
        unreliable: Why the value cannot be trusted (an MTF with too much lateral
            color, or a blur too wide for its PSF window), else empty.
        fix: The remedy, set only when the lens is folded, else empty.
        unreliable_kinds: ``"lateral color"`` and ``"blur"``, those found on any
            field of the row, in this order.
    """

    criterion_id: str
    metric: str
    klass: str
    comparator: str | None
    threshold: float | tuple[float, float] | None
    value: float | None
    basis: str
    verdict: RowVerdict
    why: str
    unreliable: str = ""
    fix: str = ""
    unreliable_kinds: tuple[str, ...] = ()


@dataclass(frozen=True)
class GradeResult:
    """Outcome of :func:`grade`.

    Attributes:
        verdict: ``"pass"`` iff every required row passes; ``"fail"`` if any required
            row fails; ``"refused"`` otherwise. If the system check does not pass, its
            verdict (``"fail"`` or ``"refused"``) is returned unchanged and no metric is
            measured.
        why: One-line summary; it names the rows that were not graded because
            their MTF is unreliable, and the causes, whatever the verdict.
        system: The system report the rows were graded under.
        rows: One row per criterion, in file order.
    """

    verdict: Verdict
    why: str
    system: SystemReport
    rows: tuple[GradeRow, ...]


def _compare(crit: Criterion, value: float) -> bool:
    if crit.comparator == "ge":
        return value >= crit.threshold  # type: ignore[operator]
    if crit.comparator == "le":
        return value <= crit.threshold  # type: ignore[operator]
    lo, hi = crit.threshold  # type: ignore[misc]
    return lo <= value <= hi


def _row(
    crit: Criterion,
    value: float | None,
    basis: str,
    verdict: RowVerdict,
    why: str,
    unreliable: str = "",
    fix: str = "",
    unreliable_kinds: tuple[str, ...] = (),
) -> GradeRow:
    return GradeRow(
        criterion_id=crit.id,
        metric=crit.metric,
        klass=crit.klass,
        comparator=crit.comparator,
        threshold=crit.threshold,
        value=value,
        basis=basis,
        verdict=verdict,
        why=why,
        unreliable=unreliable,
        fix=fix,
        unreliable_kinds=unreliable_kinds,
    )


def _grade_row(
    lens: Optic, crit: Criteria, c: Criterion, report: SystemReport
) -> GradeRow:
    if c.klass == "not_graded":
        return _row(c, None, "", "not_graded", c.note or "not graded")
    if c.metric not in METRICS:
        return _row(c, None, "", "refused", f"unknown metric {c.metric!r}")
    m = measure(lens, c, crit.system, report=report)
    if m.value is None:
        return _row(c, None, m.basis, "refused", m.why, fix=m.fix)
    if m.unreliable:
        why = f"not graded: {m.unreliable}"
        return _row(
            c,
            m.value,
            m.basis,
            "refused",
            why,
            m.unreliable,
            unreliable_kinds=m.unreliable_kinds,
        )
    ok = _compare(c, m.value)
    symbol = {"ge": ">=", "le": "<=", "within": "within"}[c.comparator]  # type: ignore[index]
    why = f"{m.value:.6g} {'meets' if ok else 'misses'} {symbol} {c.threshold}"
    return _row(c, m.value, m.basis, "pass" if ok else "fail", why)


@on_numpy
def grade(
    lens: Optic,
    criteria: Criteria,
    at_least: Mapping[int, float] | None = None,
    beams: Beams | None = None,
) -> GradeResult:
    """Grade a lens against a task's criteria.

    With a mounting rim in ``criteria.system.rim`` the edges are judged there.

    The lens is not modified. If the system check does not pass, no metric is measured:
    every graded row is refused with the system's reason and the overall verdict is the
    system's.

    Args:
        lens: The lens to grade.
        criteria: The task's system definition and rows.
        at_least: Semi-diameters the surfaces have at the least, for the system
            check, as :func:`verify_system` takes them.
        beams: The traced rays of this lens for the system check, as
            :func:`verify_system` takes them.

    Returns:
        The overall verdict, the system report and one row per criterion. A
        required or target row whose MTF is unreliable is ``refused`` and keeps
        its value and basis.
    """
    report = verify_system(lens, criteria.system, at_least, beams)
    if report.verdict != "pass":
        rows = tuple(
            _row(c, None, "", "not_graded", c.note or "not graded")
            if c.klass == "not_graded"
            else _row(
                c, None, "", "refused", f"system check {report.verdict}: {report.why}"
            )
            for c in criteria.criteria
        )
        return GradeResult(
            report.verdict, f"system check {report.verdict}: {report.why}", report, rows
        )

    rows = tuple(_grade_row(lens, criteria, c, report) for c in criteria.criteria)
    required = [r for r in rows if r.klass == "required"]
    failed = [r for r in required if r.verdict == "fail"]
    refused = [r for r in required if r.verdict == "refused"]
    verdict: Verdict
    if failed:
        verdict = "fail"
        why = "required row(s) fail: " + ", ".join(r.criterion_id for r in failed)
    elif refused:
        verdict = "refused"
        why = "required row(s) refused: " + ", ".join(r.criterion_id for r in refused)
    else:
        verdict = "pass"
        why = f"all {len(required)} required row(s) pass"
    unreliable = [r for r in rows if r.unreliable]
    if unreliable:
        found = {kind for r in unreliable for kind in r.unreliable_kinds}
        named = ", ".join(k for k in ("lateral color", "blur") if k in found)
        ids = ", ".join(r.criterion_id for r in unreliable)
        why += f"; MTF not graded, unreliable ({named}): {ids}"
    return GradeResult(verdict, why, report, rows)
