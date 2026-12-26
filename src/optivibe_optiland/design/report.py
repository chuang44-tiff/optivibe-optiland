"""Markdown report of a graded lens: system check, prescription and every row."""

from __future__ import annotations

from typing import TYPE_CHECKING

import optiland.backend as be
from optiland.materials import IdealMaterial

from optivibe_optiland.design.result import on_numpy

if TYPE_CHECKING:
    from optiland.optic import Optic

    from optivibe_optiland.design.grade import GradeResult, GradeRow

__all__ = ["report"]


def _f(value: object) -> float:
    import numpy as np

    return float(np.ravel(be.to_numpy(value))[0])


def _material(surface: object, wavelength: float | None) -> str:
    material = surface.material_post  # type: ignore[attr-defined]
    name = getattr(material, "name", None)
    if name:
        return str(name)
    if wavelength is None:
        return type(material).__name__
    try:
        n = _f(material.n(wavelength))
        k = _f(material.k(wavelength))
    except Exception:  # noqa: BLE001 - a model out of its range must not break the report
        return f"{type(material).__name__} (n unavailable @ {wavelength:g} um)"
    if isinstance(material, IdealMaterial) and abs(n - 1.0) < 1e-12 and k == 0:
        return "air"
    return f"model n={n:.5f} @ {wavelength:g} um"


def _primary(lens: Optic) -> float | None:
    try:
        return float(lens.primary_wavelength)
    except (ValueError, IndexError, AttributeError):
        return None


def _prescription(lens: Optic, grade: GradeResult) -> list[str]:
    wl = _primary(lens)
    lines = [
        "Semi-diameters are the traced clear semi-diameter (maximum radial height of "
        "the "
        "unvignetted rays at fields 0, 0.7 and 1.0, all wavelengths); `-` means not "
        "traced.",
        "",
        "| surface | radius (mm) | thickness (mm) | material | semi-diameter (mm) |",
        "|---|---|---|---|---|",
    ]
    semi = grade.system.semi_diameters
    for k, surf in enumerate(lens.surfaces.surfaces):
        radius = (
            _f(surf.geometry.radius)
            if hasattr(surf.geometry, "radius")
            else float("nan")
        )
        stop = " (stop)" if surf.is_stop else ""
        sd = f"{semi[k]:.3f}" if k in semi else "-"
        cells = (
            f"{k}{stop}",
            f"{radius:.5g}",
            f"{_f(surf.thickness):.5g}",
            _material(surf, wl),
            sd,
        )
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _threshold(row: GradeRow) -> str:
    if row.threshold is None:
        return "-"
    if isinstance(row.threshold, tuple):
        return f"[{row.threshold[0]:g}, {row.threshold[1]:g}]"
    return f"{row.comparator} {row.threshold:g}"


@on_numpy
def report(lens: Optic, grade: GradeResult) -> str:
    """Render a graded lens as markdown.

    Every number carries the basis it was measured on; refused rows carry their reason.

    Args:
        lens: The graded lens (read only).
        grade: Its :class:`~optivibe_optiland.design.grade.GradeResult`.

    Returns:
        The markdown text.
    """
    out = [f"# Lens report: {grade.verdict}", "", grade.why, "", "## System check", ""]
    out.append(f"Verdict: **{grade.system.verdict}**. {grade.system.why}")
    out.append("")
    for c in grade.system.checks:
        out.append(f"- `{c.name}` {c.verdict}: {c.why}")
    out += ["", "### Warnings", ""]
    out += [f"- {w}" for w in grade.system.warnings] or ["- none"]
    out += ["", "## Prescription", ""] + _prescription(lens, grade)

    graded = [r for r in grade.rows if r.verdict in ("pass", "fail")]
    refused = [r for r in grade.rows if r.verdict == "refused"]
    skipped = [r for r in grade.rows if r.verdict == "not_graded"]
    out += ["", "## Graded rows", ""]
    for r in graded:
        out.append(
            f"- `{r.criterion_id}` ({r.klass}) **{r.verdict}**: {r.metric} = "
            f"{r.value:.6g}, "
            f"threshold {_threshold(r)}. Basis: {r.basis}"
        )
    out += ["", "## Refused rows", ""]
    out += [
        f"- `{r.criterion_id}` ({r.klass}) {r.metric}: {r.why}" for r in refused
    ] or ["- none"]
    out += ["", "## Not graded", ""]
    out += [f"- `{r.criterion_id}` {r.metric}: {r.why}" for r in skipped] or ["- none"]
    return "\n".join(out) + "\n"
