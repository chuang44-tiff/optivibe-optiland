"""The read-only assessment tools, called in-process.

``verify_lens``, ``evaluate`` and ``grade`` on ``DesignSession``, and the logic
behind them in ``optivibe_optiland.assess``: the system read out of the lens,
the unit of every metric, and the rows the three tools answer with. Every
criteria file a test writes here is synthetic, written into ``tmp_path``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import pytest

pytest.importorskip("mcp")

import optiland.backend as be  # noqa: E402
from optiland.optic import Optic  # noqa: E402
from optiland.samples.objectives import CookeTriplet, DoubleGauss  # noqa: E402
from optivibe_optiland import assess  # noqa: E402
from optivibe_optiland.design import metrics as design_metrics  # noqa: E402
from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.design import numpy_backend  # noqa: E402
from optivibe_optiland.design.criteria import (  # noqa: E402
    FIELD_GRID,
    METRICS,
    SCALAR_METRICS,
    Criterion,
    SystemSpec,
)
from optivibe_optiland.design.result import Check, SystemReport  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from utils import assert_allclose  # noqa: E402

SYSTEM = {
    "aperture_type": "EPD",
    "aperture_value": 5.0,
    "field_type": "angle",
    "fields": [0.0, 10.0],
    "wavelengths": [0.48, 0.55, 0.65],
    "primary_index": 1,
}
ROWS = [
    {"radius": 30.0, "thickness": 4.0, "material": "N-BK7"},
    {"radius": -50.0, "thickness": 1.0, "material": "air", "is_stop": True},
    {"radius": 60.0, "thickness": 6.0, "material": "N-BK7"},
    {"radius": -80.0, "thickness": 5.0, "material": "air"},
]
RESULT_KEYS = {
    "verify_lens": {
        "verdict",
        "why",
        "checks",
        "warnings",
        "vignetted_fraction",
        "semi_diameters",
    },
    "evaluate": {"system", "rows", "warnings"},
    "grade": {
        "verdict",
        "why",
        "approved",
        "criteria_sha256",
        "system",
        "rows",
        "warnings",
    },
}
CHECK_KEYS = {"name", "status", "why", "code", "fix"}
ROW_KEYS = {
    "metric",
    "field",
    "value",
    "unit",
    "basis",
    "why",
    "code",
    "fix",
    "by_wavelength",
    "by_wavelength_why",
}
GRADE_ROW_KEYS = {
    "criterion_id",
    "metric",
    "klass",
    "verdict",
    "value",
    "threshold",
    "comparator",
    "basis",
    "why",
    "code",
    "fix",
}
SYSTEM_SPEC_KEYS = {
    "aperture_type",
    "aperture_value",
    "aperture_rel_tol",
    "field_type",
    "field_max_deg",
    "field_rel_tol",
    "wavelengths_um",
    "primary_wavelength_um",
    "wavelength_weights",
    "wavelength_tol_um",
    "field_grid",
    "require_real_glass",
    "object_distance_mm",
    "object_distance_rel_tol",
}


def _dumps(result):
    return json.dumps(result, allow_nan=False)


def _lens(session, handle):
    """The ``Optic`` a handle holds, so a test can read or change it directly."""
    return session._lenses[handle]


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def triplet(set_test_backend, session):
    """CookeTriplet: the lens the helper tests already know verifies clean."""
    return session.load_lens(sample="CookeTriplet")["handle"]


# --- reading the system out of the lens -------------------------------------


def _system_lens(
    *,
    aperture=("EPD", 10.0),
    field_type="angle",
    fields=((0.0, 0.0), (10.0, 0.0)),
    wavelengths=(0.48, 0.55, 0.65),
    weights=None,
    primary=1,
    stop=True,
    object_distance=math.inf,
):
    """A small lens in the shape the helpers read, with one thing changed.

    ``fields`` is a sequence of ``(y, x)`` pairs and ``weights`` one weight per
    wavelength (all ones when omitted); everything else is the plain
    angle-field, infinite-object lens the design helpers cover.
    """
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=object_distance)
    lens.surfaces.add(
        index=1, radius=30.0, thickness=4.0, material="N-BK7", is_stop=stop
    )
    lens.surfaces.add(index=2)
    if aperture is not None:
        lens.set_aperture(*aperture)
    if field_type is not None:
        lens.fields.set_type(field_type)
    for y, x in fields:
        lens.fields.add(y=y, x=x)
    for value in wavelengths:
        lens.wavelengths.add(value=value)
    given = (1.0,) * len(wavelengths) if weights is None else tuple(weights)
    for wave, weight in zip(lens.wavelengths, given, strict=True):
        wave.weight = weight
    if primary is not None:
        lens.wavelengths.primary_index = primary
    return lens


class _Wave:
    """One wavelength, for a group a real ``Wavelength`` will not hold."""

    def __init__(self, value):
        self.value = value
        self.is_primary = True


class _WaveGroup:
    """A stand-in wavelength group: it can say what Optiland's refuses to.

    ``Wavelength`` validates its own weight and always keeps one primary, so
    the guards around those two values are tested against a group that can
    report them: ``weights`` is whatever the test asks for, and
    ``primary_wavelength`` raises the way the real group does when nothing is
    primary.
    """

    def __init__(self, values, weights, *, broken_primary=False, primary=None):
        self._values = [float(value) for value in values]
        self.weights = tuple(float(weight) for weight in weights)
        if broken_primary:
            self._primary = True
        else:
            self._primary = _Wave(
                self._values[0] if primary is None else float(primary)
            )

    def __len__(self):
        return len(self._values)

    def __iter__(self):
        return (_Wave(value) for value in self._values)

    def get_wavelengths(self):
        return list(self._values)

    @property
    def primary_wavelength(self):
        if self._primary is True:
            raise ValueError("No primary wavelength is defined.")
        return self._primary


def _expected_spec(lens, **changes):
    """The ``SystemSpec`` the values read off ``lens`` would build."""
    base = {
        "aperture_type": "FNO" if lens.aperture.ap_type == "imageFNO" else "EPD",
        "aperture_value": float(lens.aperture.value),
        "aperture_rel_tol": 0.0,
        "field_type": "angle",
        "field_max_deg": float(lens.fields.max_field),
        "field_rel_tol": 0.0,
        "wavelengths_um": tuple(float(w) for w in lens.wavelengths.get_wavelengths()),
        "primary_wavelength_um": float(lens.primary_wavelength),
        "wavelength_weights": tuple(float(w) for w in lens.wavelengths.weights),
        "wavelength_tol_um": 0.0,
        "field_grid": FIELD_GRID,
        "require_real_glass": False,
    }
    base.update(changes)
    return SystemSpec(**base)


def _unequal_weights_triplet():
    """CookeTriplet with weights no two of which are equal, primary not first."""
    lens = CookeTriplet()
    for wave, weight in zip(lens.wavelengths, (1.0, 2.0, 0.5), strict=True):
        wave.weight = weight
    lens.wavelengths.primary_index = 1
    assert lens.wavelengths.weights == (1.0, 2.0, 0.5)
    assert lens.wavelengths.primary_index == 1
    return lens


def test_system_from_lens_reads_an_imageFNO_sample(set_test_backend):
    lens = DoubleGauss()
    assert lens.aperture.ap_type == "imageFNO"
    spec = assess._system_from_lens(lens)
    assert spec == _expected_spec(lens)
    assert spec.aperture_type == "FNO"  # the name SystemSpec gives imageFNO
    assert spec.field_type == "angle"
    assert spec.field_max_deg == pytest.approx(float(lens.fields.max_field))


def test_system_from_lens_reads_an_EPD_sample_with_unequal_weights(set_test_backend):
    lens = _unequal_weights_triplet()
    assert lens.aperture.ap_type == "EPD"
    spec = assess._system_from_lens(lens)
    assert spec == _expected_spec(lens)
    assert spec.aperture_type == "EPD"
    assert spec.wavelength_weights == (1.0, 2.0, 0.5)
    assert spec.primary_wavelength_um == 0.55


def test_system_from_lens_is_not_one_of_three_mutations(set_test_backend):
    """A spec read from the lens differs from three plausible mis-reads."""
    lens = _unequal_weights_triplet()
    truth = assess._system_from_lens(lens)
    assert truth == _expected_spec(lens)
    assert truth != _expected_spec(lens, primary_wavelength_um=0.48)
    assert truth != _expected_spec(lens, wavelength_weights=(1.0, 1.0, 1.0))
    assert truth != _expected_spec(
        lens, aperture_type="FNO", aperture_value=5.0
    )


def test_system_from_lens_full_system_spec(triplet, session):
    """Every field of the spec."""
    spec = assess._system_from_lens(_lens(session, triplet))
    assert spec == SystemSpec(
        aperture_type="EPD",
        aperture_value=10.0,
        aperture_rel_tol=0.0,
        field_type="angle",
        field_max_deg=20.0,
        field_rel_tol=0.0,
        wavelengths_um=(0.48, 0.55, 0.65),
        primary_wavelength_um=0.55,
        wavelength_weights=(1.0, 1.0, 1.0),
        wavelength_tol_um=0.0,
        field_grid=FIELD_GRID,
        require_real_glass=False,
    )
    assert spec.wavelength_tol_um == 0.0
    assert spec.require_real_glass is False


def _missing_object_lens(monkeypatch):
    lens = _system_lens()
    monkeypatch.setattr(Optic, "object_surface", property(lambda self: None))
    return lens


def _waves_lens(values, weights, *, broken_primary=False, primary=None):
    lens = _system_lens()
    lens.wavelengths = _WaveGroup(
        values, weights, broken_primary=broken_primary, primary=primary
    )
    return lens


def _field_y_lens(index, value):
    lens = _system_lens()
    lens.fields.fields[index].y = value
    return lens


def _max_field_lens(monkeypatch, value):
    """A lens whose group reports one value as its maximum field."""
    lens = _system_lens()
    monkeypatch.setattr(
        type(lens.fields), "max_field", property(lambda self: value)
    )
    return lens


_SYSTEM_REFUSALS = [
    ("no stop", lambda mp: _system_lens(stop=False), "no_stop", "aperture stop"),
    ("unset aperture", lambda mp: _system_lens(aperture=None), "unsupported_system", "aperture is unset"),
    ("no fields", lambda mp: _system_lens(fields=()), "unsupported_system", "no fields"),
    (
        "no wavelengths",
        lambda mp: _system_lens(wavelengths=(), primary=None),
        "unsupported_system",
        "no wavelengths",
    ),
    ("objectNA", lambda mp: _system_lens(aperture=("objectNA", 0.2)), "unsupported_system", "objectNA"),
    (
        "float by stop size",
        lambda mp: _system_lens(aperture=("float_by_stop_size", 3.0)),
        "unsupported_system",
        "float_by_stop_size",
    ),
    (
        "object height field",
        lambda mp: _system_lens(field_type="object_height"),
        "unsupported_system",
        "object_height needs an object at a finite distance",
    ),
    (
        "object distance 0",
        lambda mp: _system_lens(object_distance=0.0),
        "unsupported_system",
        "must be above 0",
    ),
    (
        "no field definition",
        lambda mp: _system_lens(field_type=None),
        "unsupported_system",
        "none",
    ),
    (
        "negative object distance",
        lambda mp: _system_lens(object_distance=-5.0),
        "unsupported_system",
        "must be above 0",
    ),
    ("missing object", _missing_object_lens, "unsupported_system", "no object surface"),
    (
        "x field",
        lambda mp: _system_lens(fields=((0.0, 0.0), (10.0, 3.0))),
        "unsupported_system",
        "non-zero x",
    ),
    (
        "on axis only",
        lambda mp: _system_lens(fields=((0.0, 0.0),)),
        "unsupported_system",
        "no off-axis field",
    ),
    (
        "zero aperture",
        lambda mp: _system_lens(aperture=("EPD", 0.0)),
        "unsupported_system",
        "greater than 0",
    ),
    (
        "negative aperture",
        lambda mp: _system_lens(aperture=("EPD", -2.0)),
        "unsupported_system",
        "greater than 0",
    ),
    (
        "not finite aperture",
        lambda mp: _system_lens(aperture=("EPD", math.nan)),
        "unsupported_system",
        "must be finite",
    ),
    (
        "aperture value is not a number",
        lambda mp: _system_lens(aperture=("EPD", "ten")),
        "unsupported_system",
        "is not a number",
    ),
    (
        "not finite field y",
        lambda mp: _field_y_lens(1, math.nan),
        "unsupported_system",
        "must be finite",
    ),
    (
        "not finite max field",
        lambda mp: _max_field_lens(mp, math.inf),
        "unsupported_system",
        "must be finite",
    ),
    (
        "max field is not a number",
        lambda mp: _max_field_lens(mp, "twenty"),
        "unsupported_system",
        "is not a number",
    ),
    (
        "zero wavelength",
        lambda mp: _system_lens(wavelengths=(0.0, 0.55, 0.65)),
        "unsupported_system",
        "greater than 0",
    ),
    (
        "not finite wavelength",
        lambda mp: _system_lens(wavelengths=(math.inf, 0.55, 0.65)),
        "unsupported_system",
        "must be finite",
    ),
    (
        "negative weight",
        lambda mp: _waves_lens((0.48, 0.55, 0.65), (-1.0, 1.0, 1.0)),
        "unsupported_system",
        "weights",
    ),
    (
        "not finite weight",
        lambda mp: _waves_lens((0.48, 0.55, 0.65), (math.nan, 1.0, 1.0)),
        "unsupported_system",
        "must be finite",
    ),
    (
        "all weights zero",
        lambda mp: _waves_lens((0.48, 0.55, 0.65), (0.0, 0.0, 0.0)),
        "unsupported_system",
        "weights",
    ),
    (
        "no primary",
        lambda mp: _waves_lens(
            (0.48, 0.55, 0.65), (1.0, 1.0, 1.0), broken_primary=True
        ),
        "unsupported_system",
        "primary",
    ),
    (
        "primary not listed",
        lambda mp: _waves_lens(
            (0.48, 0.55, 0.65), (1.0, 1.0, 1.0), primary=0.7
        ),
        "unsupported_system",
        "is not one of the lens's wavelengths",
    ),
]


@pytest.mark.parametrize(
    ("case", "build", "code", "naming"),
    _SYSTEM_REFUSALS,
    ids=[entry[0] for entry in _SYSTEM_REFUSALS],
)
def test_system_from_lens_refusals(case, build, code, naming, monkeypatch):
    """Each guard refuses with its code and names the value it refused."""
    lens = build(monkeypatch)
    assert case
    with pytest.raises(ValueError, match=rf"^\[{code}\]") as info:
        assess._system_from_lens(lens)
    assert str(info.value).startswith(f"[{code}]")
    assert naming in str(info.value)


def test_system_from_lens_needs_a_stop_before_anything_else():
    """A stopless lens is [no_stop], not the other thing wrong with it."""
    lens = _system_lens(stop=False, aperture=None, fields=())
    with pytest.raises(ValueError, match=r"^\[no_stop\]"):
        assess._system_from_lens(lens)


def test_require_stop_agrees_with_the_stop_flag(session):
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError, match=r"^\[no_stop\]"):
        assess.require_stop(_lens(session, handle))
    session.build_lens(handle, ROWS, system=SYSTEM)
    assess.require_stop(_lens(session, handle))


# --- verify_lens -------------------------------------------------------------


def test_verify_lens_healthy_sample_passes(triplet, session):
    result = session.verify_lens(triplet)
    assert result["verdict"] == "pass", result["why"]
    assert set(result) == RESULT_KEYS["verify_lens"]
    assert all(row["status"] == "pass" for row in result["checks"])
    assert all(row["code"] is None for row in result["checks"])
    assert all(set(row) == CHECK_KEYS for row in result["checks"])
    assert sorted(result["vignetted_fraction"]) == ["0.0", "0.7", "1.0"]
    assert all(0.0 <= value <= 1.0 for value in result["vignetted_fraction"].values())
    assert all(key.isdigit() for key in result["semi_diameters"])
    assert result["semi_diameters"]["1"] > 0.0
    assert isinstance(result["warnings"], list)


def test_verify_lens_negative_edge_fails_naming_the_check(triplet, session):
    lens = _lens(session, triplet)
    with numpy_backend():
        # Session lenses are only ever built on NumPy, as here: the tools make them.
        lens.updater.set_thickness(0.3, 1)  # thin biconvex first element, so it crosses
    result = session.verify_lens(triplet)
    assert result["verdict"] == "fail"
    edge = [row for row in result["checks"] if row["name"] == "edge_thickness_s1"]
    assert edge, [row["name"] for row in result["checks"]]
    assert edge[0]["status"] == "fail"
    assert edge[0]["code"] is None
    assert "<= 0" in edge[0]["why"]
    assert "edge thickness" in result["why"]  # the summary names what failed


def test_verify_lens_forced_refused_check_stays_out_of_the_verdict(
    triplet, session, monkeypatch
):
    """A refused check is not_evaluated with the metric_refused code."""
    report = SystemReport(
        "refused",
        "outside the supported scope",
        (Check("scope", "refused", "the object is at a finite distance"),),
        ("a note",),
        {},
        {},
    )

    def refused(lens, system=None, at_least=None, beams=None, rim=None):
        return report

    monkeypatch.setattr(design_verify, "verify_system", refused)
    result = session.verify_lens(triplet)
    assert result["verdict"] == "refused"  # the helper's three values, unchanged
    assert [row["status"] for row in result["checks"]] == ["not_evaluated"]
    assert result["checks"][0]["code"] == "metric_refused"
    assert "finite distance" in result["checks"][0]["why"]
    assert result["warnings"] == ["a note"]
    assert result["vignetted_fraction"] == {}
    assert result["semi_diameters"] == {}
    _dumps(result)


def test_verify_lens_maps_the_helper_verdicts_only(set_test_backend):
    """pass stays pass, fail stays fail, refused becomes not_evaluated."""
    report = SystemReport(
        "fail",
        "two rows",
        (
            Check("a", "pass", ""),
            Check("b", "fail", "no"),
            Check("c", "refused", "cannot tell"),
        ),
        (),
        {0.7: 0.25},
        {3: 4.5},
    )
    result = assess._system_report_dict(report)
    assert result["verdict"] == "fail"
    assert [(row["name"], row["status"], row["code"]) for row in result["checks"]] == [
        ("a", "pass", None),
        ("b", "fail", None),
        ("c", "not_evaluated", "metric_refused"),
    ]
    assert result["vignetted_fraction"] == {"0.7": 0.25}
    assert result["semi_diameters"] == {"3": 4.5}
    _dumps(result)


def test_verify_lens_stopless_lens_is_refused_with_no_stop(session):
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError, match=r"^\[no_stop\]"):
        session.verify_lens(handle)


def test_verify_lens_result_is_strict_json(triplet, session):
    _dumps(session.verify_lens(triplet))


def test_verify_lens_does_not_change_the_lens(triplet, session):
    lens = _lens(session, triplet)
    before = lens.to_dict()
    session.verify_lens(triplet)
    assert lens.to_dict() == before


def test_verify_lens_unknown_handle_is_refused(session):
    with pytest.raises(ValueError, match=r"^\[unknown_handle\]"):
        session.verify_lens("lens-9")


# --- evaluate ----------------------------------------------------------------


def _criterion(metric, fraction, frequency=None, cid="check"):
    """The criterion ``evaluate`` builds for one row, spelled out here."""
    return Criterion(
        id=cid,
        metric=metric,
        field_fraction=fraction,
        sample={} if frequency is None else {"frequency_lpmm": frequency},
        comparator="le",
        threshold=0.0,
        klass="target",
        sources=(),
        note="",
    )


def test_evaluate_efl_mm_equals_paraxial_f2(triplet, session):
    result = session.evaluate(triplet, ["efl_mm"])
    (row,) = result["rows"]
    assert row["metric"] == "efl_mm"
    assert row["field"] is None
    assert row["unit"] == "mm"
    assert row["code"] is None
    assert row["why"] == ""
    want = float(_lens(session, triplet).paraxial.f2())
    assert_allclose(row["value"], want, rtol=1e-12, atol=0.0)


def test_evaluate_scalar_rows_have_a_null_field_even_with_fields(triplet, session):
    result = session.evaluate(
        triplet, ["efl_mm", "fno", "rms_spot_um"], fields=[0.0, 0.7]
    )
    by_metric = {}
    for row in result["rows"]:
        by_metric.setdefault(row["metric"], []).append(row)
    assert sorted(by_metric) == ["efl_mm", "fno", "rms_spot_um"]
    for metric in SCALAR_METRICS & set(by_metric):
        assert [row["field"] for row in by_metric[metric]] == [None]
    assert [row["field"] for row in by_metric["rms_spot_um"]] == [0.0, 0.7]


def test_evaluate_rms_spot_equals_measure_with_the_same_criterion(triplet, session):
    lens = _lens(session, triplet)
    system = assess._system_from_lens(lens)
    want = design_metrics.measure(lens, _criterion("rms_spot_um", 0.7), system)
    result = session.evaluate(triplet, ["rms_spot_um"], fields=[0.7])
    (row,) = result["rows"]
    assert want.value is not None, want.why
    assert row["value"] == pytest.approx(want.value, rel=1e-12)
    assert row["basis"] == want.basis
    assert row["unit"] == "um"
    assert row["field"] == 0.7


def test_evaluate_mtf_poly_at_two_frequencies_equals_measure(triplet, session):
    lens = _lens(session, triplet)
    system = assess._system_from_lens(lens)
    result = session.evaluate(
        triplet, ["mtf_poly"], fields=[0.7], frequencies=[30.0, 60.0]
    )
    assert [row["frequency"] for row in result["rows"]] == [30.0, 60.0]
    assert [row["field"] for row in result["rows"]] == [0.7, 0.7]
    assert [row["unit"] for row in result["rows"]] == ["1", "1"]
    for row, frequency in zip(result["rows"], [30.0, 60.0], strict=True):
        want = design_metrics.measure(
            lens, _criterion("mtf_poly", 0.7, frequency), system
        )
        assert want.value is not None, want.why
        assert row["value"] == pytest.approx(want.value, rel=1e-12)
        assert row["code"] is None


def test_evaluate_mixed_metrics_and_frequencies_give_one_row_each(triplet, session):
    result = session.evaluate(
        triplet,
        ["rms_spot_um", "mtf_poly"],
        fields=[0.0, 0.7],
        frequencies=[30.0],
    )
    assert [(r["metric"], r["field"], r.get("frequency")) for r in result["rows"]] == [
        ("rms_spot_um", 0.0, None),
        ("rms_spot_um", 0.7, None),
        ("mtf_poly", 0.0, 30.0),
        ("mtf_poly", 0.7, 30.0),
    ]
    assert all("frequency" not in r for r in result["rows"][:2])
    _dumps(result)


def test_evaluate_ignores_frequencies_for_metrics_that_are_not_mtf(
    triplet, session
):
    result = session.evaluate(
        triplet, ["distortion_pct"], fields=[0.7], frequencies=[30.0, 60.0]
    )
    assert len(result["rows"]) == 1
    assert "frequency" not in result["rows"][0]


def test_evaluate_wfe_row_has_one_by_wavelength_per_lens_wavelength(
    triplet, session
):
    lens = _lens(session, triplet)
    system = assess._system_from_lens(lens)
    result = session.evaluate(triplet, ["rms_wfe_waves"], fields=[0.7])
    (row,) = result["rows"]
    assert row["unit"] == "waves"
    assert row["by_wavelength_why"] is None
    assert sorted(row["by_wavelength"]) == sorted(
        str(float(value)) for value in lens.wavelengths.get_wavelengths()
    )
    hy, _ = design_metrics._hy_for(lens, system, 0.7)
    want = design_metrics.rms_wfe_by_wavelength(lens, hy)
    assert len(want) == len(lens.wavelengths)
    for wave, value in want.items():
        assert row["by_wavelength"][str(float(wave))] == pytest.approx(
            value, rel=1e-12
        )


def test_evaluate_by_wavelength_failure_gives_null_and_a_reason(
    triplet, session, monkeypatch
):
    def broken(lens, hy):
        raise RuntimeError("fewer than four usable pupil rays")

    monkeypatch.setattr(design_metrics, "rms_wfe_by_wavelength", broken)
    result = session.evaluate(triplet, ["rms_wfe_waves"], fields=[0.7])
    (row,) = result["rows"]
    assert row["by_wavelength"] is None
    assert "fewer than four usable pupil rays" in row["by_wavelength_why"]
    assert row["value"] is not None  # the row itself is still measured
    assert row["code"] is None
    _dumps(result)


def test_evaluate_by_wavelength_is_null_for_the_other_metrics(triplet, session):
    result = session.evaluate(
        triplet,
        ["efl_mm", "rms_spot_um", "mtf_poly", "distortion_pct"],
        fields=[0.7],
        frequencies=[30.0],
    )
    assert len(result["rows"]) == 4
    for row in result["rows"]:
        assert row["by_wavelength"] is None
        assert row["by_wavelength_why"] is None
    assert set(result["rows"][0]) == ROW_KEYS


def test_evaluate_forced_refused_metric_is_a_null_row_not_a_failure(
    triplet, session, monkeypatch
):
    def flaky(lens, system, hy, crit):
        raise design_metrics.MetricRefused("the marginal ring is gone")

    monkeypatch.setitem(design_metrics._FIELD_METRICS, "distortion_pct", flaky)
    result = session.evaluate(triplet, ["distortion_pct"], fields=[0.7])
    (row,) = result["rows"]
    assert row["value"] is None
    assert row["code"] == "metric_refused"
    assert row["unit"] == "%"
    assert "marginal ring" in row["why"]
    _dumps(result)


def test_evaluate_fields_none_uses_the_lens_own_field_fractions(triplet, session):
    result = session.evaluate(triplet, ["distortion_pct"])
    assert [row["field"] for row in result["rows"]] == [0.0, 0.7, 1.0]


def test_evaluate_field_fractions_are_absolute_and_deduplicated():
    lens = _system_lens(fields=((10.0, 0.0), (-10.0, 0.0), (0.0, 0.0)))
    spec = assess._system_from_lens(lens)
    assert assess._field_fractions(lens, spec) == [0.0, 1.0]


def test_evaluate_a_negative_field_y_gives_a_non_negative_fraction(session):
    handle = session.new_lens()["handle"]
    session.build_lens(handle, ROWS, system={**SYSTEM, "fields": [0.0, -10.0]})
    result = session.evaluate(handle, ["distortion_pct"])
    assert [row["field"] for row in result["rows"]] == [0.0, 1.0]


def test_evaluate_result_is_strict_json_and_has_the_named_keys(triplet, session):
    result = session.evaluate(
        triplet, ["efl_mm", "rms_spot_um"], fields=[0.0, 0.7]
    )
    _dumps(result)
    assert set(result) == RESULT_KEYS["evaluate"]
    assert set(result["system"]) == SYSTEM_SPEC_KEYS
    for row in result["rows"]:
        assert set(row) == ROW_KEYS


def test_evaluate_system_is_the_spec_read_from_the_lens(triplet, session):
    result = session.evaluate(triplet, ["efl_mm"])
    assert set(result["system"]) == SYSTEM_SPEC_KEYS
    assert result["system"]["aperture_type"] == "EPD"
    assert result["system"]["field_max_deg"] == 20.0
    assert result["system"]["wavelengths_um"] == [0.48, 0.55, 0.65]
    assert result["system"]["primary_wavelength_um"] == 0.55
    assert result["system"]["wavelength_tol_um"] == 0.0
    assert result["system"]["require_real_glass"] is False
    assert result["system"]["field_grid"] == list(FIELD_GRID)


def test_evaluate_stopless_lens_is_refused_with_no_stop(session):
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError, match=r"^\[no_stop\]"):
        session.evaluate(handle, ["efl_mm"])


def test_evaluate_unsupported_system_is_refused(triplet, session):
    _lens(session, triplet).set_aperture("objectNA", 0.2)
    with pytest.raises(ValueError, match=r"^\[unsupported_system\]") as info:
        session.evaluate(triplet, ["efl_mm"])
    assert "objectNA" in str(info.value)


def test_evaluate_unknown_handle_is_refused(session):
    with pytest.raises(ValueError, match=r"^\[unknown_handle\]"):
        session.evaluate("lens-9", ["efl_mm"])


def test_evaluate_numbers_the_criterion_of_every_row(triplet, session, monkeypatch):
    """Each row's criterion carries its own id, so a row can be named back."""
    seen = []
    real_measure = design_metrics.measure

    def spy(lens, criterion, system, **kwargs):
        # the ray aiming comparison measures again, on a copy
        if lens is _lens(session, triplet):
            seen.append(criterion.id)
        return real_measure(lens, criterion, system, **kwargs)

    monkeypatch.setattr(design_metrics, "measure", spy)
    session.evaluate(triplet, ["efl_mm", "fno", "rms_spot_um"], fields=[0.0, 0.7])
    assert seen == [
        "eval_efl_mm_0",
        "eval_fno_1",
        "eval_rms_spot_um_2",
        "eval_rms_spot_um_3",
    ]
    assert len(set(seen)) == len(seen)


_BAD_METRICS = [
    ("bare string", "efl_mm", "bad_input", "must be a list"),
    ("empty list", [], "bad_input", "1 to 17"),
    ("eighteen metrics", ["efl_mm"] * 18, "bad_input", "1 to 17"),
    ("a number in the list", ["efl_mm", 3], "bad_input", "must be a string"),
    ("a bool in the list", [True], "bad_input", "must be a string"),
    ("unknown metric", ["strehl"], "unknown_name", "Available:"),
    ("misspelled metric", ["eflmm"], "unknown_name", "Did you mean"),
]


@pytest.mark.parametrize(
    ("case", "metrics", "code", "naming"),
    _BAD_METRICS,
    ids=[entry[0] for entry in _BAD_METRICS],
)
def test_evaluate_metric_list_validations(session, case, metrics, code, naming):
    handle = session.new_lens()["handle"]
    assert case
    with pytest.raises(ValueError, match=rf"^\[{code}\]") as info:
        session.evaluate(handle, metrics)
    assert str(info.value).startswith(f"[{code}]")
    assert naming in str(info.value)


def test_evaluate_unknown_metric_lists_the_whole_valid_set(session):
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError, match=r"^\[unknown_name\]") as info:
        session.evaluate(handle, ["rms_wavefront"])
    text = str(info.value)
    for metric in sorted(METRICS):
        assert metric in text


_BAD_ARGS = [
    ("mtf without frequencies", ["mtf_poly"], None, None, "bad_input", "frequencies"),
    (
        "mtf with empty frequencies",
        ["mtf_poly"],
        None,
        [],
        "bad_input",
        "frequencies",
    ),
    ("inf frequency", ["mtf_poly"], None, [math.inf], "out_of_range", "frequencies"),
    ("zero frequency", ["mtf_poly"], None, [0.0], "out_of_range", "frequencies"),
    (
        "nine frequencies",
        ["mtf_poly"],
        None,
        [30.0] * 9,
        "out_of_range",
        "frequencies",
    ),
    (
        "mtf check runs before the field list",
        ["mtf_poly"],
        [2.0],
        None,
        "bad_input",
        "frequencies",
    ),
    (
        "empty frequencies without mtf",
        ["efl_mm"],
        None,
        [],
        "out_of_range",
        "frequencies",
    ),
    ("frequencies not a list", ["efl_mm"], None, "30", "bad_input", "frequencies"),
    (
        "a frequency that is not a number",
        ["mtf_poly"],
        None,
        ["30"],
        "bad_input",
        "frequencies[0]",
    ),
    ("empty fields", ["efl_mm"], [], None, "out_of_range", "fields"),
    ("fields above one", ["efl_mm"], [1.5], None, "out_of_range", "fields"),
    ("fields below zero", ["efl_mm"], [-0.1], None, "out_of_range", "fields"),
    ("an inf field", ["efl_mm"], [math.inf], None, "out_of_range", "fields"),
    ("thirteen fields", ["efl_mm"], [0.0] * 13, None, "out_of_range", "fields"),
    ("fields not a list", ["efl_mm"], 0.5, None, "bad_input", "fields"),
    ("a field that is not a number", ["efl_mm"], ["0.5"], None, "bad_input", "fields[0]"),
    ("a bool field", ["efl_mm"], [True], None, "bad_input", "fields[0]"),
]


@pytest.mark.parametrize(
    ("case", "metrics", "fields", "frequencies", "code", "naming"),
    _BAD_ARGS,
    ids=[entry[0] for entry in _BAD_ARGS],
)
def test_evaluate_field_and_frequency_validations(
    session, case, metrics, fields, frequencies, code, naming
):
    handle = session.new_lens()["handle"]
    assert case
    with pytest.raises(ValueError, match=rf"^\[{code}\]") as info:
        session.evaluate(handle, metrics, fields, frequencies)
    assert str(info.value).startswith(f"[{code}]")
    assert naming in str(info.value)


def test_evaluate_validations_run_before_the_lens_is_read(session):
    """A bad call is refused even by a handle whose lens could not be read."""
    handle = session.new_lens()["handle"]  # no stop, no aperture, no fields
    with pytest.raises(ValueError, match=r"^\[bad_input\]"):
        session.evaluate(handle, "efl_mm")
    with pytest.raises(ValueError, match=r"^\[out_of_range\]"):
        session.evaluate(handle, ["efl_mm"], fields=[2.0])
    with pytest.raises(ValueError, match=r"^\[no_stop\]"):
        session.evaluate(handle, ["efl_mm"])


def test_evaluate_row_unit_comes_from_the_table(session, triplet):
    for metric in sorted(SCALAR_METRICS):
        result = session.evaluate(triplet, [metric])
        (row,) = result["rows"]
        assert row["unit"] == assess._METRIC_UNITS[metric]


# --- units table -------------------------------------------------------------


def test_metric_units_keys_are_exactly_the_metrics_the_helpers_know():
    assert set(assess._METRIC_UNITS) == set(METRICS)


def test_metric_units_table_gives_every_metric_its_unit():
    assert assess._METRIC_UNITS == {
        "efl_mm": "mm",
        "bfd_mm": "mm",
        "total_track_mm": "mm",
        "min_edge_glass_mm": "mm",
        "min_center_glass_mm": "mm",
        "min_center_air_mm": "mm",
        "min_edge_air_mm": "mm",
        "fno": "1",
        "working_fno": "1",
        "mtf_poly": "1",
        "relative_illumination": "1",
        "rms_spot_um": "um",
        "lateral_color_um": "um",
        "rms_wfe_waves": "waves",
        "rms_wfe_poly_waves": "waves",
        "distortion_pct": "%",
        "chief_ray_angle_deg": "deg",
    }


# --- grade -------------------------------------------------------------------


def _criteria_document(rows, *, approved_by=None, **system_changes):
    """A synthetic criteria file for CookeTriplet (f/5, 20 deg, 3 wavelengths)."""
    system = {
        "aperture_type": "FNO",
        "aperture_value": 5.0,
        "aperture_rel_tol": 0.02,
        "field_type": "angle",
        "field_max_deg": 20.0,
        "field_rel_tol": 0.005,
        "wavelengths_um": [0.48, 0.55, 0.65],
        "primary_wavelength_um": 0.55,
        "wavelength_weights": [1.0, 1.0, 1.0],
        "require_real_glass": True,
    }
    system.update(system_changes)
    document = {"task_id": "synthetic-assess", "system": system, "criteria": rows}
    if approved_by is not None:
        document["approved_by"] = approved_by
    return document


def _criteria_row(
    cid,
    metric,
    *,
    fraction=None,
    comparator="le",
    threshold=1.0,
    klass="required",
    sample=None,
    note="",
):
    row = {
        "id": cid,
        "metric": metric,
        "class": klass,
        "sources": [{"section": "acceptance", "quote": f"{cid}, in the brief"}],
    }
    if fraction is not None:
        row["field_fraction"] = fraction
    if comparator is not None:
        row["comparator"] = comparator
    if threshold is not None:
        row["threshold"] = threshold
    if sample is not None:
        row["sample"] = sample
    if note:
        row["note"] = note
    return row


def _write(path, document):
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _passing_document(**changes):
    return _criteria_document(
        [
            _criteria_row(
                "efl", "efl_mm", comparator="within", threshold=[49.0, 51.0]
            ),
            _criteria_row(
                "notes",
                "element_count",
                comparator=None,
                threshold=None,
                klass="not_graded",
                note="counted by hand",
            ),
        ],
        **changes,
    )


def test_grade_passes_a_matching_lens(triplet, session, tmp_path):
    path = _write(tmp_path / "task.criteria.json", _passing_document())
    result = session.grade(triplet, path.name)
    assert set(result) == RESULT_KEYS["grade"]
    assert result["verdict"] == "pass", result["why"]
    assert [row["verdict"] for row in result["rows"]] == ["pass", "not_graded"]
    assert [row["criterion_id"] for row in result["rows"]] == ["efl", "notes"]
    assert [row["code"] for row in result["rows"]] == [None, None]
    assert result["rows"][0]["comparator"] == "within"
    assert result["rows"][0]["threshold"] == [49.0, 51.0]
    assert result["rows"][0]["value"] == pytest.approx(50.0, rel=5e-3)
    assert result["rows"][1]["value"] is None
    assert result["rows"][1]["why"] == "counted by hand"
    assert all(set(row) == GRADE_ROW_KEYS for row in result["rows"])
    assert set(result["system"]) == RESULT_KEYS["verify_lens"]


def test_grade_fails_a_required_row_and_reports_which(triplet, session, tmp_path):
    document = _criteria_document(
        [
            _criteria_row("efl", "efl_mm", comparator="within", threshold=[49.0, 51.0]),
            _criteria_row("fast", "fno", comparator="le", threshold=1e-9),
        ]
    )
    path = _write(tmp_path / "task.criteria.json", document)
    result = session.grade(triplet, path.name)
    assert result["verdict"] == "fail"
    assert [row["verdict"] for row in result["rows"]] == ["pass", "fail"]
    assert "fast" in result["why"]
    assert result["rows"][1]["value"] > result["rows"][1]["threshold"]


@pytest.mark.parametrize("approved_by", [None, "the owner"], ids=["draft", "approved"])
def test_grade_reports_approval_and_the_hash_of_the_bytes(
    triplet, session, tmp_path, approved_by
):
    path = _write(
        tmp_path / "task.criteria.json",
        _passing_document(approved_by=approved_by),
    )
    result = session.grade(triplet, path.name)
    assert result["approved"] is (approved_by is not None)
    assert result["criteria_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(result["criteria_sha256"]) == 64


def test_grade_refused_row_carries_the_metric_refused_code(triplet, session, tmp_path):
    document = _criteria_document(
        [
            _criteria_row("efl", "efl_mm", comparator="within", threshold=[49.0, 51.0]),
            _criteria_row("sharp", "strehl", fraction=0.7, threshold=0.8, klass="target"),
        ]
    )
    path = _write(tmp_path / "task.criteria.json", document)
    result = session.grade(triplet, path.name)
    assert result["verdict"] == "pass"  # a refused target row cannot fail the grade
    row = result["rows"][1]
    assert row["verdict"] == "refused"
    assert row["code"] == "metric_refused"
    assert row["value"] is None
    assert "strehl" in row["why"]
    assert result["rows"][0]["code"] is None


def test_grade_system_check_failure_makes_the_verdict_and_refuses_the_rows(
    triplet, session, tmp_path
):
    document = _passing_document(aperture_value=2.8)  # an f/2.8 task on an f/5 lens
    path = _write(tmp_path / "task.criteria.json", document)
    result = session.grade(triplet, path.name)
    assert result["verdict"] == "fail"
    assert result["system"]["verdict"] == "fail"
    assert [row["verdict"] for row in result["rows"]] == ["refused", "not_graded"]
    assert result["rows"][0]["code"] == "metric_refused"
    assert "system check fail" in result["rows"][0]["why"]
    assert result["rows"][0]["value"] is None


def test_grade_result_is_strict_json(triplet, session, tmp_path):
    path = _write(
        tmp_path / "task.criteria.json",
        _criteria_document(
            [_criteria_row("spot", "rms_spot_um", fraction=0.7, threshold=1e4)]
        ),
    )
    _dumps(session.grade(triplet, path.name))


def test_grade_does_not_change_the_lens(triplet, session, tmp_path):
    path = _write(tmp_path / "task.criteria.json", _passing_document())
    lens = _lens(session, triplet)
    before = lens.to_dict()
    session.grade(triplet, path.name)
    assert lens.to_dict() == before


def test_grade_stopless_lens_is_refused_before_the_path_is_read(session, tmp_path):
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError, match=r"^\[no_stop\]"):
        session.grade(handle, "nowhere.criteria.json")
    assert not (tmp_path / "nowhere.criteria.json").exists()


def test_grade_missing_file_is_not_found(triplet, session):
    with pytest.raises(ValueError, match=r"^\[not_found\]") as info:
        session.grade(triplet, "absent.criteria.json")
    assert "absent.criteria.json" in str(info.value)


def test_grade_a_directory_is_is_directory(triplet, session, tmp_path):
    (tmp_path / "folder.criteria.json").mkdir()
    with pytest.raises(ValueError, match=r"^\[is_directory\]"):
        session.grade(triplet, "folder.criteria.json")


def test_grade_a_directory_without_the_suffix_is_still_a_directory(
    triplet, session, tmp_path
):
    (tmp_path / "folder.txt").mkdir()
    with pytest.raises(ValueError, match=r"^\[is_directory\]"):
        session.grade(triplet, "folder.txt")


def test_grade_a_file_that_is_not_json_is_bad_file_type(triplet, session, tmp_path):
    _write(tmp_path / "task.criteria.yaml", _passing_document())
    with pytest.raises(ValueError, match=r"^\[bad_file_type\]"):
        session.grade(triplet, "task.criteria.yaml")


def test_grade_outside_the_root_is_refused(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    session = DesignSession(root)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    _write(tmp_path / "outside.criteria.json", _passing_document())
    with pytest.raises(ValueError, match=r"^\[outside_root\]") as info:
        session.grade(handle, "../outside.criteria.json")
    assert "outside the root" in str(info.value)


def test_grade_a_link_out_of_the_root_is_refused(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    session = DesignSession(root)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    _write(tmp_path / "real.criteria.json", _passing_document())
    link = root / "link.criteria.json"
    try:
        os.symlink(tmp_path / "real.criteria.json", link)
    except (OSError, NotImplementedError):
        pytest.skip("this OS cannot create symbolic links here")
    with pytest.raises(ValueError, match=r"^\[outside_root\]"):
        session.grade(handle, "link.criteria.json")


def test_grade_malformed_json_is_bad_input_with_the_helper_message(
    triplet, session, tmp_path
):
    path = tmp_path / "task.criteria.json"
    path.write_text('{"task_id": "x", ', encoding="utf-8")
    with pytest.raises(ValueError, match=r"^\[bad_input\]") as info:
        session.grade(triplet, path.name)
    assert "invalid JSON" in str(info.value)


def test_grade_criteria_the_helper_rejects_is_bad_input(triplet, session, tmp_path):
    document = _passing_document()
    document["criteria"][0]["threshold"] = [51.0, 49.0]  # not an ordered pair
    path = _write(tmp_path / "task.criteria.json", document)
    with pytest.raises(ValueError, match=r"^\[bad_input\]") as info:
        session.grade(triplet, path.name)
    assert "ordered pair" in str(info.value)


def test_grade_bytes_that_are_not_utf8_are_bad_input(triplet, session, tmp_path):
    path = tmp_path / "task.criteria.json"
    path.write_bytes(b'{"task_id": "\xff\xfe"}')
    with pytest.raises(ValueError, match=r"^\[bad_input\]") as info:
        session.grade(triplet, path.name)
    assert "UTF-8" in str(info.value)


@pytest.mark.parametrize("path", [42, None, "a\x00.json"], ids=["int", "none", "nul"])
def test_grade_a_path_that_cannot_be_a_name_is_bad_input(triplet, session, path):
    with pytest.raises(ValueError, match=r"^\[bad_input\]"):
        session.grade(triplet, path)


def test_grade_an_empty_path_names_the_root_a_directory(triplet, session):
    with pytest.raises(ValueError, match=r"^\[is_directory\]"):
        session.grade(triplet, "")


def test_grade_a_folder_that_only_cannot_be_read_is_bad_input(
    triplet, session, tmp_path, monkeypatch
):
    _write(tmp_path / "task.criteria.json", _passing_document())

    def refuse_read(self):
        raise OSError(13, "Permission denied")

    monkeypatch.setattr(Path, "read_bytes", refuse_read)
    with pytest.raises(ValueError, match=r"^\[bad_input\]") as info:
        session.grade(triplet, "task.criteria.json")
    assert "Permission denied" in str(info.value)


def test_grade_the_suffix_is_read_case_insensitively(triplet, session, tmp_path):
    _write(tmp_path / "TASK.CRITERIA.JSON", _passing_document())
    target, raw = session._resolve_criteria("TASK.CRITERIA.JSON")
    assert target.name == "TASK.CRITERIA.JSON"
    assert json.loads(raw)["task_id"] == "synthetic-assess"


def test_grade_a_criteria_in_a_folder_with_spaces(triplet, session, tmp_path):
    folder = tmp_path / "a folder with spaces"
    folder.mkdir()
    path = _write(folder / "my task.criteria.json", _passing_document())
    result = session.grade(triplet, "a folder with spaces/my task.criteria.json")
    assert result["verdict"] == "pass", result["why"]
    assert result["criteria_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_grade_reads_the_criteria_bytes_once_and_hashes_what_it_read(
    triplet, session, tmp_path, monkeypatch
):
    path = _write(tmp_path / "task.criteria.json", _passing_document())
    raw = path.read_bytes()
    reads = []
    original = Path.read_bytes

    def spy(self):
        if self.name == "task.criteria.json":
            reads.append(self.name)
            return raw
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", spy)
    result = session.grade(triplet, path.name)
    assert reads == ["task.criteria.json"]
    assert result["criteria_sha256"] == hashlib.sha256(raw).hexdigest()


# --- backend parity and restore ----------------------------------------------


def _on_backend(backend, call):
    """Run one call with ``backend`` set, checking the tool puts it back.

    The torch branch is set up the way ``tests/conftest.py``'s
    ``set_test_backend`` sets it up, so a tool that forgot to compute on NumPy
    would be measured at the same precision as one that remembered.
    """
    previous = be.get_backend()
    be.set_backend(backend)
    if backend == "torch":
        be.set_device("cpu")
        be.grad_mode.enable()
        be.set_precision("float64")
    try:
        result = call()
        assert be.get_backend() == backend, f"{backend} was not restored"
        return result
    finally:
        be.set_backend(previous)


def _assert_close(left, right, path="$", rel=1e-9):
    """Compare two results leaf by leaf, numbers within ``rel``."""
    if isinstance(left, bool) or left is None or isinstance(left, str):
        assert left == right, path
    elif isinstance(left, dict):
        assert set(left) == set(right), path
        for key in left:
            _assert_close(left[key], right[key], f"{path}.{key}", rel)
    elif isinstance(left, list):
        assert len(left) == len(right), path
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            _assert_close(a, b, f"{path}[{index}]", rel)
    elif isinstance(left, int | float):
        assert left == right or math.isclose(left, right, rel_tol=rel, abs_tol=0.0), (
            path
        )
    else:  # pragma: no cover - a result is made of the types above
        raise AssertionError(f"unexpected {type(left)} at {path}")


@pytest.fixture
def plain_triplet(session):
    """A handle on CookeTriplet, without the backend parametrization."""
    return session.load_lens(sample="CookeTriplet")["handle"]


def _skip_without_torch():
    if "torch" not in be.list_available_backends():
        pytest.skip("PyTorch is not installed")


def test_verify_lens_backend_parity_and_restore(session, plain_triplet):
    _skip_without_torch()
    on_numpy = _on_backend("numpy", lambda: session.verify_lens(plain_triplet))
    on_torch = _on_backend("torch", lambda: session.verify_lens(plain_triplet))
    _assert_close(on_numpy, on_torch)


def test_evaluate_backend_parity_and_restore(session, plain_triplet):
    _skip_without_torch()

    def call():
        return session.evaluate(
            plain_triplet, ["efl_mm", "fno", "rms_spot_um"], fields=[0.0, 0.7]
        )

    _assert_close(_on_backend("numpy", call), _on_backend("torch", call))


def test_grade_backend_parity_and_restore(session, plain_triplet, tmp_path):
    _skip_without_torch()
    path = _write(tmp_path / "task.criteria.json", _passing_document())

    def call():
        return session.grade(plain_triplet, path.name)

    _assert_close(_on_backend("numpy", call), _on_backend("torch", call))


def test_parity_refusal_leaves_the_caller_backend_set(session, plain_triplet):
    """A tool that refuses on a torch caller still leaves it on torch."""
    _skip_without_torch()
    handle = session.new_lens()["handle"]
    previous = be.get_backend()
    be.set_backend("torch")
    try:
        for call in (
            lambda: session.verify_lens(handle),
            lambda: session.evaluate(handle, ["efl_mm"]),
            lambda: session.grade(handle, "absent.criteria.json"),
        ):
            with pytest.raises(ValueError, match=r"^\[no_stop\]"):
                call()
            assert be.get_backend() == "torch"
        for call in (
            lambda: session.verify_lens("lens-9"),
            lambda: session.evaluate("lens-9", ["efl_mm"]),
            lambda: session.grade("lens-9", "absent.criteria.json"),
        ):
            with pytest.raises(ValueError, match=r"^\[unknown_handle\]"):
                call()
            assert be.get_backend() == "torch"
    finally:
        be.set_backend(previous)


# --- bad paths, huge numbers, NaN, the NumPy body, and the refusal order ----


def _fail_on_name(monkeypatch, method, name, error):
    """Make ``Path.<method>`` raise ``error`` for the one file called ``name``."""
    real = getattr(Path, method)

    def patched(self, *args, **kwargs):
        if self.name == name:
            raise error
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, method, patched)


@pytest.mark.parametrize(
    ("method", "error"),
    [
        ("resolve", OSError(36, "File name too long")),
        ("resolve", OSError(40, "Too many levels of symbolic links")),
        ("resolve", RuntimeError("Symlink loop from 'loop.criteria.json'")),
        ("exists", PermissionError(13, "Permission denied")),
        ("is_dir", OSError(13, "Permission denied")),
    ],
    ids=["resolve-toolong", "resolve-eloop", "resolve-runtime", "exists", "is_dir"],
)
def test_grade_a_path_the_filesystem_cannot_answer_is_bad_input(
    triplet, session, tmp_path, monkeypatch, method, error
):
    """The path probes raise OSError or RuntimeError; each is a coded refusal."""
    _write(tmp_path / "loop.criteria.json", _passing_document())
    _fail_on_name(monkeypatch, method, "loop.criteria.json", error)
    with pytest.raises(ValueError, match=r"^\[bad_input\]") as info:
        session.grade(triplet, "loop.criteria.json")
    assert "loop.criteria.json" in str(info.value)


_HUGE = 10**400  # an int no float can hold: float(_HUGE) raises OverflowError


@pytest.mark.parametrize(
    ("metrics", "fields", "frequencies", "naming"),
    [
        (["efl_mm"], [_HUGE], None, "fields"),
        (["efl_mm"], [0.5, -_HUGE], None, "fields[1]"),
        (["mtf_poly"], None, [_HUGE], "frequencies"),
    ],
    ids=["huge-field", "huge-negative-field", "huge-frequency"],
)
def test_evaluate_a_huge_integer_is_out_of_range(
    session, metrics, fields, frequencies, naming
):
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError, match=r"^\[out_of_range\]") as info:
        session.evaluate(handle, metrics, fields, frequencies)
    assert naming in str(info.value)


def test_assess_number_refuses_a_huge_integer():
    with pytest.raises(ValueError, match=r"^\[unsupported_system\]") as info:
        assess._number("the aperture value", _HUGE)
    assert "the aperture value" in str(info.value)


def test_system_from_lens_refuses_a_huge_aperture_value():
    lens = _system_lens(aperture=("EPD", _HUGE))
    with pytest.raises(ValueError, match=r"^\[unsupported_system\]"):
        assess._system_from_lens(lens)


def test_a_lens_number_too_large_is_unsupported(session):
    """An overflowing int set straight onto the lens is named, not dumped."""
    handle = session.new_lens()["handle"]
    session.build_lens(handle, ROWS, system=SYSTEM)
    _lens(session, handle).fields.fields[0].x = _HUGE
    with pytest.raises(ValueError, match=r"^\[unsupported_system\]") as info:
        session.evaluate(handle, ["efl_mm"])
    message = str(info.value)
    assert "the x component of field 0" in message
    assert "too large" in message
    assert "10000000000" not in message


@pytest.mark.parametrize(
    "document",
    [
        _passing_document(aperture_value=_HUGE),
        _criteria_document(
            [
                _criteria_row(
                    "efl", "efl_mm", comparator="within", threshold=[1.0, _HUGE]
                )
            ]
        ),
        _criteria_document([_criteria_row("efl", "efl_mm", threshold=_HUGE)]),
    ],
    ids=["system-number", "threshold-pair", "threshold"],
)
def test_grade_a_huge_integer_in_the_criteria_is_bad_input(
    triplet, session, tmp_path, document
):
    path = _write(tmp_path / "task.criteria.json", document)
    with pytest.raises(ValueError, match=r"^\[bad_input\]"):
        session.grade(triplet, path.name)


def test_grade_result_refuses_an_overflowing_number_with_bad_input(triplet, session):
    """The same, one level down: the bytes are parsed by ``grade_result``."""
    raw = json.dumps(_passing_document(aperture_value=_HUGE)).encode("utf-8")
    with pytest.raises(ValueError, match=r"^\[bad_input\]"):
        assess.grade_result(_lens(session, triplet), raw, "task.criteria.json")


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("verify_lens", ()),
        ("evaluate", (["efl_mm"],)),
        ("grade", ("task.criteria.json",)),
    ],
)
def test_each_assessment_tool_runs_its_own_body_on_numpy(
    session, plain_triplet, tmp_path, monkeypatch, tool, args
):
    """The spy sits in the tool's body, before any helper's own ``on_numpy``."""
    _skip_without_torch()
    _write(tmp_path / "task.criteria.json", _passing_document())
    seen = []
    spied = "_system_from_lens" if tool == "evaluate" else "require_stop"
    real = getattr(assess, spied)

    def spy(*spy_args, **spy_kwargs):
        seen.append(be.get_backend())
        return real(*spy_args, **spy_kwargs)

    monkeypatch.setattr(assess, spied, spy)
    result = _on_backend("torch", lambda: getattr(session, tool)(plain_triplet, *args))
    assert result
    assert seen
    assert set(seen) == {"numpy"}


def test_grade_a_missing_path_outside_the_root_is_outside_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    session = DesignSession(root)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    for path in ("../missing.json", "../absent.yaml"):
        with pytest.raises(ValueError, match=r"^\[outside_root\]"):
            session.grade(handle, path)


def test_grade_a_missing_file_of_the_wrong_type_is_not_found(triplet, session):
    with pytest.raises(ValueError, match=r"^\[not_found\]") as info:
        session.grade(triplet, "absent.yaml")
    assert "absent.yaml" in str(info.value)


@pytest.mark.parametrize(
    "rows",
    [{}, {0.55: math.nan}, {0.48: 0.1, 0.55: math.inf}],
    ids=["empty", "nan", "inf"],
)
def test_evaluate_by_wavelength_empty_or_not_finite_gives_null_and_a_reason(
    triplet, session, monkeypatch, rows
):
    monkeypatch.setattr(
        design_metrics, "rms_wfe_by_wavelength", lambda lens, hy: dict(rows)
    )
    result = session.evaluate(triplet, ["rms_wfe_waves"], fields=[0.7])
    (row,) = result["rows"]
    assert row["by_wavelength"] is None
    assert row["by_wavelength_why"]
    assert "empty or not finite" in row["by_wavelength_why"]
    assert row["value"] is not None
    _dumps(result)


@pytest.mark.parametrize(
    ("metrics", "fields", "frequencies", "naming"),
    [
        (["efl_mm"], [math.nan], None, "fields"),
        (["mtf_poly"], None, [math.nan], "frequencies"),
    ],
    ids=["nan-field", "nan-frequency"],
)
def test_evaluate_a_nan_is_out_of_range(session, metrics, fields, frequencies, naming):
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError, match=r"^\[out_of_range\]") as info:
        session.evaluate(handle, metrics, fields, frequencies)
    assert naming in str(info.value)


def _two_faults(monkeypatch, *, wavelengths=True, **changes):
    """A lens with ``changes`` and an x field, so a later fault is always there."""
    kwargs = {"fields": ((0.0, 0.0), (10.0, 3.0))}
    if not wavelengths:
        kwargs.update(wavelengths=(), primary=None)
    kwargs.update(changes)
    return _system_lens(**kwargs)


# Each row breaks the named step and every step after it; the message must
# name the earliest. Together the rows pin every adjacent pair of refusals in
# _system_from_lens, in the order of its code: no stop, an unreadable group,
# the aperture type, the aperture value, the field type, no object surface, a
# distance not above 0, an x field.
_ORDER_CASES = [
    ("stop", dict(stop=False, wavelengths=False), "no_stop", "aperture stop"),
    (
        "group",
        dict(
            wavelengths=False,
            aperture=("float_by_stop_size", 3.0),
            field_type=None,
            object_distance=0.0,
        ),
        "unsupported_system",
        "no wavelengths",
    ),
    (
        "ap type",
        dict(
            aperture=("float_by_stop_size", 0.0),
            field_type=None,
            object_distance=0.0,
        ),
        "unsupported_system",
        "float_by_stop_size",
    ),
    (
        "ap value",
        dict(aperture=("EPD", 0.0), field_type=None, object_distance=0.0),
        "unsupported_system",
        "greater than 0",
    ),
    (
        "field type",
        dict(field_type=None, object_distance=0.0),
        "unsupported_system",
        "field type none",
    ),
    (
        "object distance",
        dict(object_distance=0.0),
        "unsupported_system",
        "object distance is 0 mm",
    ),
    ("x field", dict(), "unsupported_system", "non-zero x"),
]


@pytest.mark.parametrize(
    ("case", "changes", "code", "naming"),
    _ORDER_CASES,
    ids=[entry[0] for entry in _ORDER_CASES],
)
def test_system_from_lens_refuses_the_earliest_of_several_faults(
    case, changes, code, naming, monkeypatch
):
    lens = _two_faults(monkeypatch, **changes)
    assert case
    with pytest.raises(ValueError, match=rf"^\[{code}\]") as info:
        assess._system_from_lens(lens)
    assert naming in str(info.value)


def test_system_from_lens_missing_object_beats_the_x_field(monkeypatch):
    """The object surface is looked at before the fields (and before it is read)."""
    lens = _two_faults(monkeypatch)
    monkeypatch.setattr(Optic, "object_surface", property(lambda self: None))
    with pytest.raises(ValueError, match=r"^\[unsupported_system\]") as info:
        assess._system_from_lens(lens)
    assert "no object surface" in str(info.value)


def test_system_from_lens_x_field_beats_the_missing_off_axis_field(monkeypatch):
    lens = _two_faults(monkeypatch)
    monkeypatch.setattr(type(lens.fields), "max_field", property(lambda self: 0.0))
    with pytest.raises(ValueError, match=r"^\[unsupported_system\]") as info:
        assess._system_from_lens(lens)
    assert "non-zero x" in str(info.value)
