"""Worked example: a 100 mm f/4 Double-Gauss, from a sample to a graded design.

This is the recipe of ``skills/optiland-design/SKILL.md`` as code. The brief is
invented for the example: a 100 mm objective at image-space f/4 over a 14 degree
half field, C/d/F light with d primary, real catalog glass. The starting form is
Optiland's own Double-Gauss sample, which is f/5, so the speed is ramped.

``run(fast=True)`` is the version the test suite runs (15 evaluations, one pass
per stage, a two-step ramp f/5 to f/4). ``run()`` is the real recipe (250
evaluations, two passes per stage, the three-step ramp); it takes minutes.
"""

from __future__ import annotations

import copy
import math
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import optiland.backend as be
from optiland.fileio import save_optiland_file
from optiland.optimization import OptimizationProblem
from optiland.samples.objectives import DoubleGauss

from optivibe_optiland.design import (
    Criteria,
    Criterion,
    GradeResult,
    OptimizeOutcome,
    SystemReport,
    SystemSpec,
    grade,
    optimize_and_verify,
    report,
    verify_system,
)
from optivibe_optiland.design.criteria import Source

if TYPE_CHECKING:
    from pathlib import Path

    from optiland.optic import Optic

EFL_MM = 100.0
FIELD_DEG = 14.0
TARGET_FNO = 4.0
WAVELENGTHS = (0.4861, 0.5876, 0.6563)  # F, d, C; d is primary
# (image-space F/#, full field in degrees): aperture and field move together.
RAMP = ((5.0, FIELD_DEG), (4.5, FIELD_DEG), (TARGET_FNO, FIELD_DEG))


def _f(x: object) -> float:
    """Convert a backend scalar or array to a Python float (the helpers' idiom)."""
    return float(np.ravel(be.to_numpy(x))[0])


@dataclass
class Stage:
    """One optimization stage of the ramp."""

    name: str
    fno: float
    outcome: OptimizeOutcome
    problem: OptimizationProblem
    stop_index: int


@dataclass
class DesignRun:
    """Everything the example produced."""

    lens: Optic
    grade: GradeResult
    final_check: SystemReport
    stages: list[Stage]
    kept: bool


def make_criteria() -> Criteria:
    """Build the brief's criteria: the system and the graded rows."""
    system = SystemSpec(
        aperture_type="FNO",
        aperture_value=TARGET_FNO,
        aperture_rel_tol=0.02,
        field_type="angle",
        field_max_deg=FIELD_DEG,
        field_rel_tol=0.01,
        wavelengths_um=WAVELENGTHS,
        primary_wavelength_um=0.5876,
        wavelength_weights=(1.0, 1.0, 1.0),
        field_grid=(0.0, 0.7, 1.0),
    )

    def row(cid, metric, fraction, comparator, threshold, sample=None):
        return Criterion(
            id=cid,
            metric=metric,
            field_fraction=fraction,
            sample=sample or {},
            comparator=comparator,
            threshold=threshold,
            klass="required",
            sources=(Source("acceptance", f"example requirement {cid}"),),
            note="",
        )

    rows = (
        row("efl", "efl_mm", None, "within", (98.0, 102.0)),
        row("mtf_axis", "mtf_poly", 0.0, "ge", 0.30, {"frequency_lpmm": 20.0}),
        row("mtf_full", "mtf_poly", 1.0, "ge", 0.10, {"frequency_lpmm": 20.0}),
        row("distortion", "distortion_pct", 1.0, "le", 3.0),
        row("lateral_color", "lateral_color_um", 1.0, "le", 30.0),
    )
    return Criteria(task_id="example", system=system, criteria=rows, approved_by=None)


def set_spec(lens: Optic, fno: float, field_deg: float) -> None:
    """Set the image-space F/# and the three fields, then refresh the paraxial data."""
    lens.fields.fields.clear()
    for y in (0.0, 0.7 * field_deg, field_deg):
        lens.fields.add(y=y)
    lens.set_aperture("imageFNO", fno)
    lens.updater.update_paraxial()  # edge_thickness operands read semi-apertures


def make_problem(lens: Optic) -> OptimizationProblem:
    """Radii, all thicknesses (both stop gaps and back focus), spot and EFL operands."""
    problem = OptimizationProblem()
    planar = {
        k
        for k in range(1, len(lens.surfaces.surfaces) - 1)
        if math.isinf(_f(lens.surfaces[k].geometry.radius))
    }
    for k in range(1, len(lens.surfaces.surfaces) - 1):
        if k not in planar:
            problem.add_variable(lens, "radius", surface_number=k)
    for k in range(1, len(lens.surfaces.surfaces) - 1):
        t = _f(lens.surfaces[k].thickness)
        problem.add_variable(
            lens, "thickness", surface_number=k, min_val=0.5 * t, max_val=2.0 * t
        )
    problem.add_operand("f2", target=EFL_MM, weight=1, input_data={"optic": lens})
    for hy in (0.0, 0.7, 1.0):
        for w in WAVELENGTHS:
            problem.add_operand(
                "rms_spot_size",
                target=0.0,
                weight=1.0,
                input_data={
                    "optic": lens,
                    "surface_number": -1,
                    "Hx": 0,
                    "Hy": hy,
                    "wavelength": w,
                    "distribution": "uniform",
                    "num_rays": 12,
                },
            )
    # Thickness floors, one-sided: zero while the part is thick enough.
    for k in range(1, len(lens.surfaces.surfaces) - 1):
        t = _f(lens.surfaces[k].thickness)
        glass = _f(lens.surfaces[k].material_post.n(0.5876)) > 1.0001
        if glass:
            problem.add_operand(
                "center_thickness",
                min_val=0.4 * t,
                weight=3,
                input_data={"optic": lens, "surface_number": k},
            )
        problem.add_operand(
            "edge_thickness",
            min_val=(0.2 if glass else 0.1) * t,
            weight=3,
            input_data={"optic": lens, "surface_number": k},
        )
    return problem


def _passed(result: GradeResult) -> int:
    return sum(1 for r in result.rows if r.klass == "required" and r.verdict == "pass")


def run(fast: bool = False, save_to: str | Path | None = None) -> DesignRun:
    """Run the recipe and return the lens, its grade and every stage.

    Args:
        fast: Use the capped settings the test suite runs.
        save_to: Optional path for ``save_optiland_file``.

    Returns:
        The finished run. ``kept`` is False when the keep rule reverted the lens.
    """
    maxiter, passes = (15, 1) if fast else (250, 2)
    ramp = (RAMP[0], RAMP[-1]) if fast else RAMP
    criteria = make_criteria()

    # 1. The starting form: the sample at the brief's scale and field.
    lens = DoubleGauss()
    lens.updater.scale_system(EFL_MM / float(lens.paraxial.f2()))
    set_spec(lens, *RAMP[0])
    assert verify_system(lens).verdict == "pass", "the starting form must trace"
    start = copy.deepcopy(lens)

    # 2. The keep rule, written before any optimizing: keep the optimized lens only
    # if it verifies and passes at least as many required rows as the start does
    # once the start is set to the target speed. A start that cannot trace there
    # passes none.
    set_spec(start, TARGET_FNO, FIELD_DEG)
    baseline = _passed(grade(start, criteria))

    # 3. Staged optimization along the ramp, two passes per stage in full mode.
    stages: list[Stage] = []
    for fno, field_deg in ramp:
        set_spec(lens, fno, field_deg)
        for k in range(passes):
            problem = make_problem(lens)
            outcome = optimize_and_verify(problem, lens, tol=1e-9, maxiter=maxiter)
            name = f"f/{fno:g} pass {k + 1}"
            stages.append(Stage(name, fno, outcome, problem, lens.surfaces.stop_index))

    # 4. Verify against the brief, grade, and apply the keep rule.
    final_check = verify_system(lens, criteria.system)
    result = grade(lens, criteria)
    kept = final_check.verdict == "pass" and _passed(result) >= baseline
    if not kept:
        lens = start
        set_spec(lens, TARGET_FNO, FIELD_DEG)
        final_check = verify_system(lens, criteria.system)
        result = grade(lens, criteria)

    # 5. Save and report.
    if save_to is not None:
        save_optiland_file(lens, str(save_to))
    text = report(lens, result)
    assert text.startswith("# Lens report")
    return DesignRun(lens, result, final_check, stages, kept)


if __name__ == "__main__":
    finished = run(fast="--fast" in sys.argv)
    print(report(finished.lens, finished.grade))
