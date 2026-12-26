"""The helpers give verdicts on NumPy and hand the caller's backend back."""

from __future__ import annotations

import sys
from types import MappingProxyType

import pytest

import optiland.backend as be
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem
from optiland.samples.objectives import DoubleGauss
from optivibe_optiland.design import (  # noqa: E402
    Criteria,
    Criterion,
    SystemSpec,
    grade,
    measure,
    optimize_and_verify,
    polychromatic_mtf,
    report,
    rms_wfe_by_wavelength,
    rms_wfe_polychromatic,
    verify_system,
)
from optivibe_optiland.design.criteria import (  # noqa: E402
    METRICS,
    SCALAR_METRICS,
    Source,
)

# The package re-exports the ``report`` function, which shadows the submodule name.
report_module = sys.modules["optivibe_optiland.design.report"]
grade_module = sys.modules["optivibe_optiland.design.grade"]
metrics_module = sys.modules["optivibe_optiland.design.metrics"]

pytestmark = pytest.mark.skipif(
    "torch" not in be.list_available_backends(), reason="PyTorch is not installed"
)

SYSTEM = SystemSpec(
    aperture_type="FNO",
    aperture_value=5.0,
    aperture_rel_tol=0.05,
    field_type="angle",
    field_max_deg=14.0,
    field_rel_tol=0.01,
    wavelengths_um=(0.4861, 0.5876, 0.6563),
    primary_wavelength_um=0.5876,
    wavelength_weights=(1.0, 1.0, 1.0),
    field_grid=(0.0, 1.0),
)


def _criterion(metric: str, comparator: str | None = None) -> Criterion:
    scalar = metric in SCALAR_METRICS
    sample = {"frequency_lpmm": 10.0} if metric == "mtf_poly" else {}
    if comparator is None:
        comparator = "ge" if metric in ("mtf_poly", "relative_illumination") else "le"
    threshold = 0.0 if comparator == "ge" else 1e9
    return Criterion(
        id=metric,
        metric=metric,
        field_fraction=None if scalar else 1.0,
        sample=MappingProxyType(sample),
        comparator=comparator,
        threshold=threshold,
        klass="required",
        sources=(Source("acceptance", "synthetic requirement"),),
        note="",
    )


def _criteria(*metrics: str) -> Criteria:
    rows = tuple(_criterion(m) for m in (metrics or ("mtf_poly",)))
    return Criteria(task_id="t", system=SYSTEM, criteria=rows, approved_by=None)


@pytest.fixture(autouse=True)
def _entry_backend():
    """Run each test from NumPy and hand back whatever backend it started in."""
    entry = be.get_backend()
    be.set_backend("numpy")
    try:
        yield
    finally:
        be.set_backend(entry)


def _optimize(lens: Optic):
    problem = OptimizationProblem()
    problem.add_variable(lens, "radius", surface_number=1)
    problem.add_operand(
        operand_type="rms_spot_size",
        target=0,
        weight=1,
        input_data={
            "optic": lens,
            "surface_number": -1,
            "Hx": 0,
            "Hy": 0,
            "num_rays": 3,
            "wavelength": 0.5876,
            "distribution": "hexapolar",
        },
    )
    return optimize_and_verify(problem, lens, maxiter=3)


def _call(name: str, lens: Optic):
    """Call one helper and check that it returned a real, non-refused answer."""
    if name == "verify_system":
        out = verify_system(lens)
        assert out.verdict == "pass", out.why
    elif name == "grade":
        out = grade(lens, _criteria(*sorted(METRICS)))
        assert out.verdict == "pass", out.why
    elif name == "measure":
        out = measure(lens, _criterion("mtf_poly"), SYSTEM)
        assert out.value is not None, out.why
    elif name == "polychromatic_mtf":
        out = polychromatic_mtf(lens, SYSTEM, 1.0, 10.0)
        assert all(0.0 <= v <= 1.0 for v in out)
    elif name == "rms_wfe_by_wavelength":
        out = rms_wfe_by_wavelength(lens, 1.0)
        assert len(out) == 3
        assert all(v >= 0.0 for v in out.values())
    elif name == "rms_wfe_polychromatic":
        out = rms_wfe_polychromatic(lens, 0.0, 1.0)
        assert type(out) is float
        assert out > 0.0
    elif name == "optimize_and_verify":
        out = _optimize(lens)
        assert out.verdict != "refused", out.why
    else:
        out = report(lens, grade(lens, _criteria()))
        assert out.startswith("# Lens report:")
    return out


HELPERS = [
    "verify_system",
    "grade",
    "measure",
    "polychromatic_mtf",
    "rms_wfe_by_wavelength",
    "rms_wfe_polychromatic",
    "optimize_and_verify",
    "report",
]


def _spy(seen: list[str], original):
    def wrapper(*args, **kwargs):
        seen.append(be.get_backend())
        return original(*args, **kwargs)

    return wrapper


@pytest.mark.parametrize("name", HELPERS)
def test_helpers_restore_backend(name, monkeypatch):
    lens = DoubleGauss()  # built under NumPy (the fixture sets it)
    seen: list[str] = []
    if name == "report":
        grade_result = grade(lens, _criteria())  # NumPy, before the switch
        monkeypatch.setattr(
            report_module, "_prescription", _spy(seen, report_module._prescription)
        )
    else:
        monkeypatch.setattr(Optic, "trace", _spy(seen, Optic.trace))
        monkeypatch.setattr(Optic, "trace_generic", _spy(seen, Optic.trace_generic))
    be.set_backend("torch")
    if name == "report":
        out = report(lens, grade_result)
        assert out.startswith("# Lens report:")
    else:
        _call(name, lens)
    assert be.get_backend() == "torch"
    assert seen, f"{name} made no traced call, so the spy proves nothing"
    assert set(seen) == {"numpy"}, f"{name} ran under {set(seen)}"


def test_grade_body_runs_on_numpy(monkeypatch):
    """``grade`` itself, not only the helpers it calls, runs on NumPy."""
    lens = DoubleGauss()
    seen: list[str] = []
    monkeypatch.setattr(grade_module, "_grade_row", _spy(seen, grade_module._grade_row))
    be.set_backend("torch")
    out = grade(lens, _criteria("efl_mm", "mtf_poly"))
    assert out.verdict == "pass", out.why
    assert be.get_backend() == "torch"
    assert seen == ["numpy", "numpy"]


@pytest.mark.parametrize("metric", sorted(METRICS))
def test_measure_body_runs_on_numpy(metric, monkeypatch):
    """Every metric ``measure`` grades is computed on NumPy and restores the caller."""
    lens = DoubleGauss()
    seen: list[str] = []
    monkeypatch.setattr(metrics_module, "_finish", _spy(seen, metrics_module._finish))
    be.set_backend("torch")
    out = measure(lens, _criterion(metric), SYSTEM)
    assert out.value is not None, out.why
    assert be.get_backend() == "torch"
    assert seen == ["numpy"], f"{metric} finished under {seen}"


def test_numpy_backend_restores_on_raise():
    from optivibe_optiland.design.result import numpy_backend

    be.set_backend("torch")
    with pytest.raises(RuntimeError), numpy_backend():
        assert be.get_backend() == "numpy"
        raise RuntimeError("boom")
    assert be.get_backend() == "torch"
