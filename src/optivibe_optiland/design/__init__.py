"""Fail-closed helpers for the ``optiland-design`` agent skill.

The helpers verify a lens before trusting it, measure and grade it against a set of
criteria, run an optimizer and refuse its result unless the lens still verifies, and
render a report. Verdicts are always computed on the NumPy backend; the caller's
backend is restored on return. Importing this package registers the operands
``lateral_color``, ``rms_wavefront_all`` and ``rms_spot_all`` in Optiland's
``operand_registry``.
"""

from __future__ import annotations

# tolerance registers the _all operands; optimize, below, registers lateral_color
from optivibe_optiland.design import tolerance as _tolerance  # noqa: F401
from optivibe_optiland.design.criteria import (
    Criteria,
    Criterion,
    SystemSpec,
    load_criteria,
    parse_criteria,
)
from optivibe_optiland.design.grade import GradeResult, GradeRow, grade
from optivibe_optiland.design.metrics import (
    MetricRefused,
    measure,
    polychromatic_mtf,
    rms_wfe_by_wavelength,
    rms_wfe_polychromatic,
)
from optivibe_optiland.design.optimize import OptimizeOutcome, optimize_and_verify
from optivibe_optiland.design.report import report
from optivibe_optiland.design.result import SystemReport, numpy_backend
from optivibe_optiland.design.verify import verify_system

__all__ = [
    "Criteria",
    "Criterion",
    "GradeResult",
    "GradeRow",
    "MetricRefused",
    "OptimizeOutcome",
    "SystemReport",
    "SystemSpec",
    "grade",
    "load_criteria",
    "measure",
    "numpy_backend",
    "optimize_and_verify",
    "parse_criteria",
    "polychromatic_mtf",
    "report",
    "rms_wfe_by_wavelength",
    "rms_wfe_polychromatic",
    "verify_system",
]
