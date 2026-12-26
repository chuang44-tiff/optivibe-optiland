"""report(): markdown with refusals, warnings, bases and a prescription table."""

from __future__ import annotations

import pytest

from optiland.physical_apertures import RadialAperture
from optiland.samples.objectives import CookeTriplet

pytestmark = pytest.mark.usefixtures("numpy_entry")

from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.design.criteria import (  # noqa: E402
    Criteria,
    Criterion,
    Source,
    SystemSpec,
)
from optivibe_optiland.design.grade import grade  # noqa: E402
from optivibe_optiland.design.report import report  # noqa: E402
from optivibe_optiland.design.result import numpy_backend  # noqa: E402

SYSTEM = SystemSpec(
    "FNO", 5.0, 0.02, "angle", 20.0, 0.005, (0.48, 0.55, 0.65), 0.55, (1.0, 1.0, 1.0)
)


def _row(cid, metric, fraction, comparator, threshold, klass="required"):
    graded = klass != "not_graded"
    return Criterion(
        cid,
        metric,
        fraction,
        {},
        comparator if graded else None,
        threshold if graded else None,
        klass,
        (Source("acceptance", "q"),),
        "a note",
    )


@pytest.fixture(scope="module")
def graded():
    with numpy_backend():  # module scope runs before the per-test NumPy fixture
        return _graded_lens()


def _graded_lens():
    lens = CookeTriplet()
    wavelengths = [float(w) for w in lens.wavelengths.get_wavelengths()]
    primary = float(lens.primary_wavelength)
    # the paraxial beam, whose vignetted share is the one graded
    semi = design_verify._trace_all(lens, wavelengths, primary).radii[1]
    lens.surfaces[1].aperture = RadialAperture(r_max=0.9 * semi)
    rows = (
        _row("efl", "efl_mm", None, "within", (49.0, 51.0)),
        _row("dist", "distortion_pct", 1.0, "le", 5.0),
        _row(
            "ri", "relative_illumination", 1.0, "ge", 0.1
        ),  # refused: the ring is vignetted
        _row("n", "element_count", None, None, None, klass="not_graded"),
    )
    return lens, grade(lens, Criteria("t", SYSTEM, rows, None))


def test_report_lists_refusals_and_warnings(graded):
    lens, result = graded
    text = report(lens, result)
    assert "## Refused rows" in text and "`ri`" in text and "vignetted" in text
    assert "vignetting: field 1.0" in text  # the system warning
    assert "## Not graded" in text and "`n`" in text and "a note" in text


def test_report_states_basis_for_every_number(graded):
    lens, result = graded
    text = report(lens, result)
    for row in result.rows:
        if row.verdict in ("pass", "fail"):
            line = next(ln for ln in text.splitlines() if f"`{row.criterion_id}`" in ln)
            assert f"{row.value:.6g}" in line and f"Basis: {row.basis}" in line
            assert row.basis


def test_report_has_prescription_table(graded):
    lens, result = graded
    text = report(lens, result)
    assert (
        "| surface | radius (mm) | thickness (mm) | material | semi-diameter (mm) |"
        in text
    )
    table = [ln for ln in text.splitlines() if ln.startswith("| ") and "stop" in ln]
    assert table and "SK16" in text and "air" in text
    assert len([ln for ln in text.splitlines() if ln.startswith("| ")]) >= 1 + 8


def test_report_states_system_verdict_checks_and_row_verdicts(graded):
    lens, result = graded
    text = report(lens, result)
    assert f"Verdict: **{result.system.verdict}**" in text
    for check in result.system.checks:
        assert f"`{check.name}` {check.verdict}" in text
    efl = next(ln for ln in text.splitlines() if "`efl`" in ln)
    assert "**pass**" in efl and "[49, 51]" in efl
    dist = next(ln for ln in text.splitlines() if "`dist`" in ln)
    assert "le 5" in dist


def test_report_prints_numeric_semi_diameters_and_a_basis_note(graded):
    lens, result = graded
    text = report(lens, result)
    assert "traced clear semi-diameter" in text and "unvignetted" in text
    for k, value in result.system.semi_diameters.items():
        row = next(
            ln
            for ln in text.splitlines()
            if ln.startswith(f"| {k} ") or ln.startswith(f"| {k}(")
        )
        assert f"{value:.3f}" in row


def test_report_leaves_the_lens_unchanged(graded):
    lens, result = graded
    before = lens.to_dict()
    report(lens, result)
    assert lens.to_dict() == before


def test_report_survives_a_lens_without_wavelengths():
    lens = CookeTriplet()
    result = grade(
        lens, Criteria("t", SYSTEM, (_row("efl", "efl_mm", None, "ge", 1.0),), None)
    )
    lens.wavelengths.wavelengths.clear()
    text = report(lens, result)
    assert "| surface |" in text


def test_report_does_not_call_an_absorbing_medium_air():
    from optiland.materials import IdealMaterial

    lens = CookeTriplet()
    result = grade(
        lens, Criteria("t", SYSTEM, (_row("efl", "efl_mm", None, "ge", 1.0),), None)
    )
    lens.updater.set_material(IdealMaterial(n=1.0, k=1e-6), 2)
    gap = next(ln for ln in report(lens, result).splitlines() if ln.startswith("| 2 "))
    assert "air" not in gap and "model n=1.00000 @ 0.55 um" in gap


def test_report_survives_a_model_material_outside_its_range():
    from optiland.materials import AbbeMaterial

    lens = CookeTriplet()
    result = grade(
        lens, Criteria("t", SYSTEM, (_row("efl", "efl_mm", None, "ge", 1.0),), None)
    )
    lens.updater.set_material(AbbeMaterial(n=1.6, abbe=50.0, model="polynomial"), 1)
    lens.wavelengths.wavelengths[
        1
    ]._value_in_um = 1.0  # primary outside the polynomial's 0.38-0.75 um
    text = report(lens, result)
    assert "n unavailable @ 1 um" in text
