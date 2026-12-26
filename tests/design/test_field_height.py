"""Fields by paraxial image height in SystemSpec, verify_system and distortion.

The mutations each test catches are named in it.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest

from optiland.fields.field_types import AngleField
from optiland.samples.objectives import CookeTriplet

pytestmark = pytest.mark.usefixtures("numpy_entry")

from optivibe_optiland import assess  # noqa: E402
from optivibe_optiland.design import metrics as design_metrics  # noqa: E402
from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.design.criteria import SystemSpec  # noqa: E402
from optivibe_optiland.design.verify import verify_system  # noqa: E402

FULL_MM = 12.0


def _spec(**changes):
    base = {
        "aperture_type": "EPD",
        "aperture_value": 10.0,
        "aperture_rel_tol": 0.02,
        "field_type": "paraxial_image_height",
        "field_max_deg": None,
        "field_rel_tol": 0.005,
        "wavelengths_um": (0.48, 0.55, 0.65),
        "primary_wavelength_um": 0.55,
        "wavelength_weights": (1.0, 1.0, 1.0),
        "require_real_glass": False,
        "field_max_mm": 8.0,
    }
    base.update(changes)
    return SystemSpec(**base)


def _angle_spec(**changes):
    base = {"field_type": "angle", "field_max_deg": 8.0, "field_max_mm": None}
    base.update(changes)
    return _spec(**base)


def _by_height(full=FULL_MM, lens=None):
    lens = CookeTriplet() if lens is None else lens
    lens.fields.set_type("paraxial_image_height")
    for field, fraction in zip(lens.fields, (0.0, 0.7, 1.0), strict=True):
        field.y = fraction * full
    return lens


def _by_angle(full_deg):
    lens = CookeTriplet()
    for field, fraction in zip(lens.fields, (0.0, 0.7, 1.0), strict=True):
        field.y = fraction * full_deg
    return lens


def _spoil(monkeypatch, lens, cosine, value):
    """Make the object surface's direction cosine ``cosine`` read ``value``."""
    group = type(lens.surfaces)
    real = getattr(group, cosine).fget

    def spoiled(self):
        out = np.array(real(self), dtype=float)
        out[0] = value
        return out

    monkeypatch.setattr(group, cosine, property(spoiled))


# --- the spec -------------------------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"field_type": "angle", "field_max_deg": None},
        {"field_type": "angle", "field_max_deg": 0.0},
        {"field_type": "angle", "field_max_deg": float("nan")},
        {"field_max_mm": None},
        {"field_max_mm": 0.0},
        {"field_max_mm": -8.0},
        {"field_max_mm": float("nan")},
    ],
)
def test_a_spec_without_its_size_is_refused(changes):
    """Mutation: __post_init__ left out, or one of its two arms."""
    with pytest.raises(ValueError, match="field_max"):
        _spec(**changes)


def test_field_max_is_in_the_unit_of_the_type():
    assert _spec().field_max == 8.0
    assert _angle_spec(field_max_deg=20.0).field_max == 20.0
    assert _spec(field_max_deg=13.0).field_max == 8.0


# --- the same lens by height and by angle ---------------------------------------


def test_height_and_angle_lenses_agree(numpy_entry):
    """Mutations: mm read as degrees in _distortion; fractions by degrees."""
    high = _by_height()
    theta = assess._system_from_lens(high).field_max_deg
    assert theta == pytest.approx(13.55, abs=0.01)
    low = _by_angle(theta)
    names = ["rms_spot_um", "rms_wfe_waves", "mtf_poly", "distortion_pct"]
    one = assess.evaluate_result(high, names, [0.0, 1.0], [30.0])
    two = assess.evaluate_result(low, names, [0.0, 1.0], [30.0])
    assert len(one["rows"]) == len(two["rows"]) == 8
    for a, b in zip(one["rows"], two["rows"], strict=True):
        assert (a["metric"], a["field"]) == (b["metric"], b["field"])
        assert a["value"] is not None, a
        assert a["value"] == pytest.approx(b["value"], rel=0.01, abs=1e-9), a
    assert one["rows"][-1]["value"] > 0.01

    own = assess.evaluate_result(high, ["rms_spot_um"])
    assert [row["field"] for row in own["rows"]] == pytest.approx([0.0, 0.7, 1.0])


# --- the denominators of distortion (the values: tests/mcp, on a zoom) ---------


@pytest.mark.parametrize("bad", [0.0, float("nan")])
def test_distortion_refuses_a_denominator_without_a_value(monkeypatch, bad):
    lens = _by_height()
    system = assess._system_from_lens(lens)
    _spoil(monkeypatch, lens, "N", bad)
    with pytest.raises(design_metrics.MetricRefused, match="denominator"):
        design_metrics._distortion(lens, system, 1.0, None)


@pytest.mark.parametrize("zero", [0, 1], ids=["near-axis ray", "field ray"])
def test_distortion_refuses_a_zero_tan_of_either_ray(monkeypatch, zero):
    """Mutations: the plate scale or the distortion divided without _ratio."""
    lens = _by_height()
    system = assess._system_from_lens(lens)
    real = design_metrics._object_tan
    calls = []

    def object_tan(of):
        calls.append(1)
        return 0.0 if len(calls) - 1 == zero else real(of)

    monkeypatch.setattr(design_metrics, "_object_tan", object_tan)
    with pytest.raises(design_metrics.MetricRefused, match="denominator"):
        design_metrics._distortion(lens, system, 1.0, None)


def test_a_negative_launch_angle_is_given_as_an_angle(monkeypatch):
    """Mutation: the abs of the full field's angle left out."""
    lens = _by_height()
    _spoil(monkeypatch, lens, "M", -0.2)
    _spoil(monkeypatch, lens, "N", 0.9)
    spec = assess._system_from_lens(lens)
    assert spec.field_max_deg == pytest.approx(math.degrees(math.atan2(0.2, 0.9)))


# --- the system block -----------------------------------------------------------


def test_the_system_block_of_a_height_lens():
    result = assess.evaluate_result(_by_height(), ["efl_mm"])
    block = result["system"]
    assert block["field_type"] == "paraxial_image_height"
    assert block["field_max_mm"] == FULL_MM
    assert block["field_max_deg"] == pytest.approx(13.55, abs=0.01)
    json.dumps(result, allow_nan=False)


def test_an_angle_lens_has_no_field_max_mm():
    block = assess.evaluate_result(CookeTriplet(), ["efl_mm"])["system"]
    assert "field_max_mm" not in block
    assert block["field_max_deg"] == 20.0


@pytest.mark.parametrize("how", ["raises", "nan M", "nan N"])
def test_a_chief_ray_that_does_not_trace_gives_no_angle(monkeypatch, how):
    lens = _by_height()

    def trace(*args, **kwargs):
        raise ValueError("no ray")

    if how == "raises":
        monkeypatch.setattr(lens, "trace_generic", trace)
    else:
        _spoil(monkeypatch, lens, how[-1], np.nan)
    spec = assess._system_from_lens(lens)
    assert spec.field_max_deg is None
    assert spec.field_max_mm == FULL_MM
    json.dumps(assess._system_spec_dict(spec), allow_nan=False)


def test_an_object_height_at_infinity_is_not_read_as_a_system():
    lens = CookeTriplet()
    lens.fields.set_type("object_height")
    with pytest.raises(ValueError) as info:
        assess._system_from_lens(lens)
    text = str(info.value)
    assert text.startswith("[unsupported_system] ")
    assert "object_height needs an object at a finite distance" in text


def test_a_real_image_height_is_read_in_mm():
    lens = _by_height()
    lens.fields.set_type("real_image_height")
    spec = assess._system_from_lens(lens)
    assert (spec.field_type, spec.field_max_mm) == ("real_image_height", FULL_MM)


# --- verify_system --------------------------------------------------------------


def _match(report):
    (check,) = [c for c in report.checks if c.name == "match_field"]
    return check


def test_a_height_spec_is_matched_in_mm():
    lens = _by_height(8.0)
    good = verify_system(lens, _spec(field_max_mm=8.0))
    assert good.verdict == "pass", good.why
    assert "full field (mm) is 8, " in _match(good).why
    bad = verify_system(lens, _spec(field_max_mm=9.0))
    assert bad.verdict == "fail"
    assert "full field (mm) is 8, the task needs 9 " in _match(bad).why


def test_hy_for_is_in_mm():
    """Mutation: _hy_for by degrees."""
    lens = _by_height(8.0)
    hy, basis = design_metrics._hy_for(lens, _spec(field_max_mm=8.0), 0.5)
    assert hy == pytest.approx(0.5)
    assert basis == "Hy = 0.5 (fraction 0.5 of 8 mm)"
    with pytest.raises(design_metrics.MetricRefused) as info:
        design_metrics._hy_for(lens, _spec(field_max_mm=9.0), 1.0)
    text = str(info.value)
    assert "fraction 1 of 9 mm needs Hy = 1.125" in text
    assert "past the lens's own field (8 mm)" in text
    near = dataclasses.replace(_spec(field_max_mm=8.02), field_rel_tol=0.005)
    hy, basis = design_metrics._hy_for(lens, near, 1.0)
    assert hy == 1.0 and "clamped" in basis


@pytest.mark.parametrize(
    ("make", "name"),
    [(lambda: _by_height(), "paraxial image height"), (CookeTriplet, "angle")],
)
def test_the_scope_check_names_the_field_type(make, name):
    report = verify_system(make())
    (scope,) = [c for c in report.checks if c.name == "scope"]
    assert scope.why == f"{name} field, EPD, imageFNO or objectNA aperture, object at infinity"


class _OtherField(AngleField):
    """A field definition that is none of the four; it traces like angles."""


def _of_another_type():
    lens = CookeTriplet()
    lens.fields.field_definition = _OtherField()
    return lens


def _without_the_old_words(text):
    assert "infinite-conjugate" not in text
    assert "those two" not in text


def test_assess_names_the_four_types_it_reads():
    """Mutation: one name dropped from the text."""
    with pytest.raises(ValueError) as info:
        assess._system_from_lens(_of_another_type())
    text = str(info.value)
    assert text.startswith(
        "[unsupported_system] the field type _OtherField is not one of AngleField, "
        "ParaxialImageHeightField, ObjectHeightField, RealImageHeightField, which is "
        "as far as the helpers reach."
    )
    _without_the_old_words(text)


def test_verify_system_names_the_four_types_it_judges():
    """Mutations: one name dropped from the scope, or from the problem."""
    report = verify_system(_of_another_type())
    assert report.verdict == "refused"
    assert report.why == (
        "outside the supported scope (angle, paraxial image height, object height or "
        "real image height fields, and an EPD, imageFNO or objectNA aperture): field type "
        "_OtherField is not an angle, paraxial image height, object height or real "
        "image height field"
    )
    _without_the_old_words(report.why)


def test_outside_the_scope_an_object_height_at_infinity_is_said():
    lens = CookeTriplet()
    lens.fields.set_type("object_height")
    why = verify_system(lens).why
    assert why.startswith(
        "outside the supported scope (angle, paraxial image height, object height or "
        "real image height fields"
    )
    assert "object_height needs an object at a finite distance" in why


# --- a system of the other type -------------------------------------------------


@pytest.mark.parametrize(
    ("lens", "spec", "why"),
    [
        (
            lambda: _by_height(8.0),
            _angle_spec(),
            "the lens has its fields by paraxial image height, the task by angle; "
            "use a criteria file with the lens's field type, or change the lens's "
            "field type",
        ),
        (
            CookeTriplet,
            _spec(),
            "the lens has its fields by angle, the task by paraxial image height; "
            "use a criteria file with the lens's field type, or change the lens's "
            "field type",
        ),
    ],
    ids=["height lens", "angle lens"],
)
def test_a_system_of_the_other_type_is_refused_before_any_trace(
    monkeypatch, lens, spec, why
):
    """Mutation: the field type is not compared (8 mm would match 8 degrees)."""

    def boom(*args, **kwargs):
        raise AssertionError("traced")

    monkeypatch.setattr(design_verify, "_trace_all", boom)
    report = verify_system(lens(), spec)
    assert report.verdict == "refused"
    assert report.why == why
    assert [(c.name, c.verdict, c.why) for c in report.checks] == [
        ("scope", "refused", why)
    ]


def test_the_lens_s_own_scope_comes_first():
    lens = _by_height(8.0)
    lens.updater.set_thickness(0.0, 0)
    report = verify_system(lens, _angle_spec())
    assert report.verdict == "refused"
    assert report.why.startswith("outside the ")
    assert "the object distance is 0 mm" in report.why
    assert math.isfinite(lens.surfaces[0].thickness)


# --- the texts ------------------------------------------------------------------


def test_no_text_says_that_a_criteria_file_takes_angles_only():
    root = Path(__file__).resolve().parents[2]
    files = [*(root / "src").rglob("*.py"), *(root / "skills").rglob("*.*")]
    assert len(files) > 20
    for path in files:
        if path.suffix not in (".py", ".md"):
            continue
        text = " ".join(path.read_text(encoding="utf-8").split())
        assert "angle fields only" not in text, path
        assert "by angle only" not in text, path


def test_the_spec_s_texts_name_the_height():
    said = " ".join(inspect.getdoc(SystemSpec).split())
    assert (
        "For the three heights it is the angle of the full field's chief ray "
        "in object space, None for a criteria file or when that ray does not trace."
    ) in said
    root = Path(__file__).resolve().parents[2] / "skills" / "optiland-design"
    skill = " ".join((root / "SKILL.md").read_text(encoding="utf-8").split())
    assert '`"field_type": "paraxial_image_height", "field_max_mm": 8.0`' in skill
    assert "a fraction of the full field, `field_max_deg` or `field_max_mm`" in skill
    assert (
        '`"paraxial_image_height"` (mm on the image, full field in `field_max_mm`)'
    ) in skill
    grading = (root / "references" / "grading-and-acceptance.md").read_text(
        encoding="utf-8"
    )
    assert (
        '`field_type="paraxial_image_height", field_max_deg=None, field_max_mm=8.0`'
        in " ".join(grading.split())
    )
