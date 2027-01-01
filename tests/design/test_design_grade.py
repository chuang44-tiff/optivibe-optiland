"""grade(): field fractions, comparators, aggregation and refusal paths."""

from __future__ import annotations

import dataclasses
from types import MappingProxyType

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
from optivibe_optiland.design.metrics import measure  # noqa: E402
from optivibe_optiland.design.verify import verify_system  # noqa: E402

SYSTEM = SystemSpec(
    aperture_type="FNO",
    aperture_value=5.0,
    aperture_rel_tol=0.02,
    field_type="angle",
    field_max_deg=20.0,
    field_rel_tol=0.005,
    wavelengths_um=(0.48, 0.55, 0.65),
    primary_wavelength_um=0.55,
    wavelength_weights=(1.0, 1.0, 1.0),
    field_grid=(0.0, 0.5, 1.0),
)


def _row(
    cid="r",
    metric="distortion_pct",
    fraction=1.0,
    comparator="le",
    threshold=10.0,
    klass="required",
    sample=None,
):
    graded = klass != "not_graded"
    return Criterion(
        id=cid,
        metric=metric,
        field_fraction=fraction,
        sample=MappingProxyType(sample or {}),
        comparator=comparator if graded else None,
        threshold=threshold if graded else None,
        klass=klass,
        sources=(Source("acceptance", "q"),),
        note="a note",
    )


def _criteria(*rows, system=SYSTEM):
    return Criteria(task_id="t", system=system, criteria=tuple(rows), approved_by=None)


def test_grade_evaluates_at_fraction_not_index():
    lens = CookeTriplet()
    lens.fields.fields[1].y = 10.0  # fields 0/10/20 deg: index 1 is Hy = 0.5
    assert [f.y for f in lens.fields.fields] == [0.0, 10.0, 20.0]
    row = _row(metric="lateral_color_um", fraction=0.7, comparator="le", threshold=99.0)
    result = grade(lens, _criteria(row))
    assert result.verdict == "pass", result.why
    got = result.rows[0]
    assert "Hy = 0.7" in got.basis
    at_index_1 = grade(lens, _criteria(_row(metric="lateral_color_um", fraction=0.5)))
    assert got.value != at_index_1.rows[0].value
    assert "Hy = 0.5" in at_index_1.rows[0].basis


def test_grade_refuses_unknown_metric():
    result = grade(CookeTriplet(), _criteria(_row(metric="strehl")))
    assert result.rows[0].verdict == "refused"
    assert "strehl" in result.rows[0].why
    assert result.verdict == "refused"


def test_grade_refuses_all_rows_on_system_fail():
    lens = CookeTriplet()
    lens.set_aperture("EPD", 12.5)  # f/4 against an f/5 task, so the system check fails
    rows = (_row("a"), _row("b", klass="target"), _row("c", klass="not_graded"))
    system = dataclasses.replace(SYSTEM, aperture_value=2.8)
    result = grade(lens, _criteria(*rows, system=system))
    assert result.verdict == "fail" and result.system.verdict == "fail"
    assert [r.verdict for r in result.rows] == ["refused", "refused", "not_graded"]
    assert all("system check fail" in r.why for r in result.rows[:2])
    assert all(r.value is None for r in result.rows)


def test_none_fraction_takes_worst_over_grid():
    lens = CookeTriplet()
    values = {
        f: measure(lens, _row(fraction=f), SYSTEM).value
        for f in SYSTEM.field_grid
        if f != 0.0  # distortion skips the axis
    }
    for comparator, pick in (("le", max), ("ge", min)):
        row = _row(fraction=None, comparator=comparator, threshold=1.0)
        got = grade(lens, _criteria(row)).rows[0]
        assert got.value == pytest.approx(pick(values.values()), abs=1e-12)
        governing = pick(values, key=values.get)
        assert f"fraction {governing:g}" in got.basis


def test_not_graded_rows_pass_through():
    row = _row(metric="element_count", fraction=None, klass="not_graded")
    result = grade(CookeTriplet(), _criteria(row))
    got = result.rows[0]
    assert got.verdict == "not_graded"
    assert (got.comparator, got.threshold, got.value) == (None, None, None)
    assert result.verdict == "pass"


@pytest.mark.parametrize(
    ("comparator", "threshold", "value_side", "expected"),
    [
        ("ge", 30.0, "above", "pass"),
        ("ge", 70.0, "below", "fail"),
        ("le", 70.0, "below", "pass"),
        ("le", 30.0, "above", "fail"),
        ("within", (49.0, 51.0), "inside", "pass"),
        ("within", (10.0, 20.0), "above", "fail"),
        ("within", (60.0, 70.0), "below", "fail"),
    ],
)
def test_comparators(comparator, threshold, value_side, expected):
    row = _row(
        metric="efl_mm", fraction=None, comparator=comparator, threshold=threshold
    )
    got = grade(CookeTriplet(), _criteria(row)).rows[0]
    assert got.verdict == expected, value_side
    assert got.comparator == comparator and got.threshold == threshold
    assert got.value == pytest.approx(50.0, abs=0.01)
    assert str(threshold) in got.why and f"{got.value:.6g}" in got.why


def test_failing_target_does_not_fail_overall():
    rows = (_row("ok"), _row("t", klass="target", comparator="le", threshold=1e-9))
    result = grade(CookeTriplet(), _criteria(*rows))
    assert [r.verdict for r in result.rows] == ["pass", "fail"]
    assert result.verdict == "pass"


def test_failing_required_fails_overall():
    rows = (_row("ok"), _row("bad", comparator="le", threshold=1e-9))
    result = grade(CookeTriplet(), _criteria(*rows))
    assert result.verdict == "fail" and "bad" in result.why


def test_fno_total_track_and_worst_wavelength():
    lens = CookeTriplet()
    rows = (
        _row("fno", metric="fno", fraction=None, comparator="ge", threshold=0.0),
        _row(
            "tt", metric="total_track_mm", fraction=None, comparator="ge", threshold=0.0
        ),
        _row(
            "wfe_primary",
            metric="rms_wfe_waves",
            fraction=0.0,
            sample={"wavelength": "primary"},
        ),
        _row(
            "wfe_worst",
            metric="rms_wfe_waves",
            fraction=0.0,
            sample={"wavelength": "worst"},
        ),
    )
    rows_by_id = {r.criterion_id: r for r in grade(lens, _criteria(*rows)).rows}
    assert rows_by_id["fno"].value == pytest.approx(float(lens.paraxial.FNO()))
    assert rows_by_id["tt"].value == pytest.approx(float(lens.total_track))
    from optivibe_optiland.design.metrics import rms_wfe_by_wavelength

    per_wl = rms_wfe_by_wavelength(lens, 0.0)
    assert rows_by_id["wfe_worst"].value == pytest.approx(max(per_wl.values()))
    assert rows_by_id["wfe_primary"].value == pytest.approx(per_wl[0.55])
    assert rows_by_id["wfe_worst"].value >= rows_by_id["wfe_primary"].value


def test_refused_grid_point_refuses_row(monkeypatch):
    import optivibe_optiland.design.metrics as metrics

    real = metrics._distortion

    def flaky(lens, system, hy, crit):
        if abs(hy - 0.5) < 1e-9:
            raise metrics.MetricRefused("lost chief ray at Hy = 0.5")
        return real(lens, system, hy, crit)

    monkeypatch.setitem(metrics._FIELD_METRICS, "distortion_pct", flaky)
    got = grade(CookeTriplet(), _criteria(_row(fraction=None))).rows[0]
    assert got.verdict == "refused" and got.value is None
    assert "lost chief ray at Hy = 0.5" in got.why


def _paraxial_size(lens):
    """Semi-diameter of surface 1 as the paraxial aiming alone traces it."""
    wavelengths = [float(w) for w in lens.wavelengths.get_wavelengths()]
    primary = float(lens.primary_wavelength)
    return design_verify._trace_all(lens, wavelengths, primary).radii[1]


def test_vignetted_ring_refuses_ri_only():
    lens = CookeTriplet()
    semi = _paraxial_size(lens)  # the vignetted share is that of this beam
    lens.surfaces[1].aperture = RadialAperture(
        r_max=0.9 * semi
    )  # clips the marginal ring
    rows = (
        _row(
            "ri",
            metric="relative_illumination",
            fraction=1.0,
            comparator="ge",
            threshold=0.1,
        ),
        _row(
            "efl",
            metric="efl_mm",
            fraction=None,
            comparator="within",
            threshold=(40.0, 60.0),
        ),
        _row(
            "dist",
            metric="distortion_pct",
            fraction=1.0,
            comparator="le",
            threshold=50.0,
        ),
    )
    result = grade(lens, _criteria(*rows))
    verdicts = {r.criterion_id: r.verdict for r in result.rows}
    assert verdicts == {"ri": "refused", "efl": "pass", "dist": "pass"}
    assert "vignetted" in result.rows[0].why
    assert result.verdict == "refused"


def test_field_beyond_the_lens_is_refused_not_clamped():
    # a 20 deg lens against a 30 deg brief: fraction 1.0 would need Hy = 1.5
    system = dataclasses.replace(SYSTEM, field_max_deg=30.0, field_rel_tol=0.2)
    m = measure(CookeTriplet(), _row(fraction=1.0), system)
    assert m.value is None and "field tolerance" in m.why
    # within the tolerance it is clamped, and the basis says so
    near = dataclasses.replace(SYSTEM, field_max_deg=20.05, field_rel_tol=0.005)
    m = measure(CookeTriplet(), _row(fraction=1.0), near)
    assert m.value is not None and "clamped" in m.basis


def test_none_fraction_within_takes_the_value_furthest_from_the_interval():
    lens = CookeTriplet()
    v = {
        f: measure(lens, _row(metric="lateral_color_um", fraction=f), SYSTEM).value
        for f in (0.5, 1.0)
    }
    assert v[1.0] > v[0.5]
    centre = v[0.5]  # so the full-field value is furthest from the interval
    row = _row(
        metric="lateral_color_um",
        fraction=None,
        comparator="within",
        threshold=(centre - 1e-6, centre + 1e-6),
    )
    got = grade(lens, _criteria(row)).rows[0]
    assert got.value == pytest.approx(v[1.0], abs=1e-12)
    assert "fraction 1 " in got.basis


def test_field_clamp_follows_the_system_check_rule_at_the_boundary():
    system = dataclasses.replace(SYSTEM, field_rel_tol=0.01)
    inside = CookeTriplet()
    inside.fields.fields[2].y = 19.8  # exactly 1 % below the brief's 20 deg
    assert verify_system(inside, system).verdict == "pass"
    m = measure(inside, _row(fraction=1.0), system)
    assert m.value is not None and "clamped" in m.basis
    outside = CookeTriplet()
    outside.fields.fields[2].y = 19.7
    assert verify_system(outside, system).verdict == "fail"
    assert measure(outside, _row(fraction=1.0), system).value is None


def test_grade_judges_the_edges_at_the_brief_s_rim():
    """Caught: the rim of the criteria file not read."""
    row = _row(metric="min_edge_glass_mm", fraction=None, comparator="ge", threshold=0)
    plain = grade(CookeTriplet(), _criteria(row))
    rim = design_verify.Rim(margin_mm=0.5)
    system = dataclasses.replace(SYSTEM, rim=rim)
    rimmed = grade(CookeTriplet(), _criteria(row, system=system))
    assert plain.system.rim is None
    assert rimmed.system.rim == rim
    assert rimmed.rows[0].value < plain.rows[0].value
    assert rimmed.rows[0].basis.endswith("at a rim of beam + 0.5 mm")
    assert plain.rows[0].basis.endswith("a mounting rim is not included")
