"""Verify, evaluate, grade and optimize a lens whose object is at a finite distance.

R is two achromats back to back with the stop between them; with the object and the
image at the same distance it images at magnification -1, so its distortion is 0 by
symmetry. The mutations each test catches are named in it.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import optiland.backend as be
from optiland.analysis import Distortion
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.samples.objectives import CookeTriplet, DoubleGauss
from optiland.utils import get_working_FNO

pytestmark = pytest.mark.usefixtures("numpy_entry")

from optivibe_optiland import assess  # noqa: E402
from optivibe_optiland.design import Criteria, grade  # noqa: E402
from optivibe_optiland.design import metrics as design_metrics  # noqa: E402
from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.design.criteria import (  # noqa: E402
    Criterion,
    SystemSpec,
    parse_criteria,
)
from optivibe_optiland.design.verify import verify_system  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

D = 92.5938605908786  # object and image distance of R at magnification -1
WL = 0.5876
HEIGHT_TYPES = ("paraxial_image_height", "object_height", "real_image_height")
FULL = {
    "angle": 5.0,
    "object_height": 10.0,
    "paraxial_image_height": 10.0,
    "real_image_height": 10.0,
}
_FRONT = [(129.94, 2.5, "SF2"), (44.64, 6.0, "N-BK7"), (-61.47, 10.0, "air")]
_BACK = [(61.47, 6.0, "N-BK7"), (-44.64, 2.5, "SF2")]


def _number(value):
    return float(np.ravel(be.to_numpy(value))[0])


def _fields(lens, kind, full):
    lens.fields.set_type(kind)
    for y in (0.0, 0.7 * full, full):
        lens.fields.add(y=y)


def _relay(
    field_type="object_height",
    *,
    full=None,
    epd=2.0,
    distance=D,
    image=D,
    aiming="robust",
):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=distance)
    rows = [
        *_FRONT,
        (np.inf, 10.0, "air"),
        *_BACK,
        (-129.94, image, "air"),
    ]
    for k, (radius, thickness, material) in enumerate(rows, start=1):
        lens.surfaces.add(
            index=k,
            radius=radius,
            thickness=thickness,
            material=material,
            is_stop=k == 4,
        )
    lens.surfaces.add(index=len(rows) + 1)
    lens.set_aperture("EPD", epd)
    _fields(lens, field_type, FULL[field_type] if full is None else full)
    lens.wavelengths.add(WL, is_primary=True)
    lens.ray_tracer.set_aiming(aiming)
    return lens


def _twice():
    """R imaged once more by R without a stop: upright, and not symmetric."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=D)
    one = [*_FRONT, (np.inf, 10.0, "air"), *_BACK, (-129.94, 2 * D, "air")]
    two = [*_FRONT, (np.inf, 10.0, "air"), *_BACK, (-129.94, D, "air")]
    for k, (radius, thickness, material) in enumerate(one + two, start=1):
        lens.surfaces.add(
            index=k,
            radius=radius,
            thickness=thickness,
            material=material,
            is_stop=k == 4,
        )
    lens.surfaces.add(index=len(one + two) + 1)
    lens.set_aperture("EPD", 1.0)
    _fields(lens, "object_height", 4.0)
    lens.wavelengths.add(WL, is_primary=True)
    lens.ray_tracer.set_aiming("robust")
    return lens


def _near_cooke(distance=150.0):
    """A triplet with real distortion for a near object, fields by object height."""
    lens = CookeTriplet()
    lens.updater.set_thickness(distance, 0)
    lens.fields.set_type("object_height")
    for field, y in zip(lens.fields, (0.0, 35.0, 50.0), strict=True):
        field.y = y
    lens.ray_tracer.set_aiming("iterative")
    return lens


def _spec(field_type="object_height", *, distance=D, tol=0.01, **changes):
    full = FULL[field_type]
    base = {
        "aperture_type": "EPD",
        "aperture_value": 2.0,
        "aperture_rel_tol": 0.02,
        "field_type": field_type,
        "field_max_deg": full if field_type == "angle" else None,
        "field_max_mm": None if field_type == "angle" else full,
        "field_rel_tol": 0.01,
        "wavelengths_um": (WL,),
        "primary_wavelength_um": WL,
        "wavelength_weights": (1.0,),
        "require_real_glass": False,
        "object_distance_mm": distance,
        "object_distance_rel_tol": 0.0 if distance is None else tol,
    }
    base.update(changes)
    return SystemSpec(**base)


def _row(metric, *, klass="target", fraction=None, sample=None, comparator="le"):
    graded = klass != "not_graded"
    return Criterion(
        id=metric,
        metric=metric,
        field_fraction=fraction,
        sample=sample or {},
        comparator=comparator if graded else None,
        threshold=1e9 if graded else None,
        klass=klass,
        sources=(),
        note="",
    )


# --- the criteria file ------------------------------------------------------------


def _document(rows=None, **system):
    base = {
        "aperture_type": "EPD",
        "aperture_value": 2.0,
        "aperture_rel_tol": 0.02,
        "field_type": "object_height",
        "field_max_mm": 10.0,
        "field_rel_tol": 0.01,
        "wavelengths_um": [WL],
        "primary_wavelength_um": WL,
        "object_distance_mm": D,
        "object_distance_rel_tol": 0.01,
        "require_real_glass": True,
    }
    base.update(system)
    rows = rows or [
        {
            "id": "efl",
            "metric": "efl_mm",
            "class": "target",
            "comparator": "le",
            "threshold": 1000.0,
            "sources": [{"section": "s", "quote": "q"}],
        }
    ]
    return {
        "task_id": "near",
        "system": {k: v for k, v in base.items() if v is not _GONE},
        "criteria": rows,
    }


_GONE = object()


def _parse(document):
    return parse_criteria(json.dumps(document)).system


def test_a_near_file_loads():
    system = _parse(_document())
    assert system.object_distance_mm == D
    assert system.object_distance_rel_tol == 0.01
    assert (system.field_type, system.field_max, system.field_unit) == (
        "object_height",
        10.0,
        "mm",
    )
    assert system.field_max_deg is None
    assert _parse(_document(object_distance_rel_tol=0)).object_distance_rel_tol == 0


def test_a_file_without_a_distance_has_the_object_at_infinity():
    """Mutation: the distance defaults to 0."""
    system = _parse(
        _document(
            field_type="angle",
            field_max_deg=5.0,
            field_max_mm=_GONE,
            object_distance_mm=_GONE,
            object_distance_rel_tol=_GONE,
        )
    )
    assert system.object_distance_mm is None
    built = SystemSpec("EPD", 2.0, 0.0, "angle", 5.0, 0.0, (WL,), WL, (1.0,))
    assert built.object_distance_mm is None
    assert built.object_distance_rel_tol == 0.0


@pytest.mark.parametrize(
    "changes",
    [
        {"object_distance_mm": _GONE},
        {"object_distance_rel_tol": _GONE},
        {"object_distance_mm": 0},
        {"object_distance_mm": -5.0},
        {"object_distance_mm": math.nan},
        {"object_distance_mm": math.inf},
        {"object_distance_mm": None},
        {"object_distance_mm": True},
        {"object_distance_rel_tol": -0.01},
        {"object_distance_rel_tol": math.inf},
        {"object_distance_rel_tol": None},
        {"object_distance_rel_tol": True},
        {"object_distance_rel_tol": math.nan},
    ],
)
def test_a_bad_distance_is_refused_by_the_file(changes):
    with pytest.raises(ValueError, match="object_distance|non-finite"):
        _parse(_document(**changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"object_distance_mm": 0.0},
        {"object_distance_mm": -5.0},
        {"object_distance_mm": math.nan},
        {"object_distance_mm": math.inf},
        {"object_distance_mm": True},
        {"object_distance_rel_tol": -0.01},
        {"object_distance_rel_tol": math.nan},
        {"object_distance_rel_tol": math.inf},
        {"object_distance_rel_tol": True},
    ],
)
def test_a_bad_distance_is_refused_by_the_spec(changes):
    """Mutation: the bounds checked by the loader only."""
    with pytest.raises(ValueError, match="object_distance"):
        _spec(**changes)


@pytest.mark.parametrize("field_type", HEIGHT_TYPES)
@pytest.mark.parametrize("bad", [None, 0.0, -1.0, math.nan])
def test_a_height_without_its_size_is_refused_by_the_spec(field_type, bad):
    with pytest.raises(ValueError, match="field_max_mm"):
        _spec(field_type, field_max_mm=bad)


def test_an_object_height_needs_a_distance():
    with pytest.raises(ValueError, match="object_distance_mm"):
        _spec(distance=None)
    with pytest.raises(ValueError, match="object_distance_mm"):
        _parse(_document(object_distance_mm=_GONE, object_distance_rel_tol=_GONE))
    system = _parse(
        _document(
            field_type="real_image_height",
            object_distance_mm=_GONE,
            object_distance_rel_tol=_GONE,
        )
    )
    assert system.object_distance_mm is None


@pytest.mark.parametrize("field_type", HEIGHT_TYPES)
def test_each_height_type_takes_field_max_mm(field_type):
    system = _parse(_document(field_type=field_type))
    assert (system.field_max, system.field_unit) == (10.0, "mm")
    article = "a" if field_type != "object_height" else "an"
    with pytest.raises(ValueError) as info:
        _parse(_document(field_type=field_type, field_max_deg=5.0))
    assert str(info.value) == (
        f"system: {article} {field_type} field takes field_max_mm, not field_max_deg"
    )


def test_an_unknown_field_type_names_the_four():
    with pytest.raises(ValueError) as info:
        _parse(_document(field_type="x_angle"))
    assert str(info.value) == (
        "system.field_type 'x_angle' is outside the supported scope (field_type 'angle', "
        "'paraxial_image_height', 'object_height' or 'real_image_height')"
    )


# --- the match of the distance ----------------------------------------------------


def _distance_row(report):
    (check,) = [c for c in report.checks if c.name == "match_object_distance"]
    return check


@pytest.mark.parametrize(
    ("lens_distance", "want", "tol", "verdict", "why"),
    [
        (
            math.inf,
            None,
            0.0,
            "pass",
            "the object is at infinity, as the task needs",
        ),
        (500.0, 500.0, 0.01, "pass", "the object is at 500 mm, the task needs it"),
        (504.9, 500.0, 0.01, "pass", "the task needs it at 500 mm +/- 1 %"),
        (505.0, 500.0, 0.01, "pass", "the object is at 505 mm"),
        (505.1, 500.0, 0.01, "fail", "the object is at 505.1 mm, the task needs it"),
        (494.9, 500.0, 0.01, "fail", "the object is at 494.9 mm"),
        (500.0, 500.0, 0.0, "pass", "+/- 0 %"),
        (500.5, 500.0, 0.0, "fail", "the object is at 500.5 mm"),
        (
            math.inf,
            500.0,
            0.01,
            "fail",
            "the object is at infinity, the task needs it at 500 mm +/- 1 %",
        ),
        (
            500.0,
            None,
            0.0,
            "fail",
            "the object is at 500 mm, the task needs it at infinity",
        ),
    ],
)
def test_the_distance_is_matched(lens_distance, want, tol, verdict, why):
    """Mutations: the row skipped when either is infinite; < for the bound."""
    lens = CookeTriplet()
    if math.isfinite(lens_distance):
        lens.updater.set_thickness(lens_distance, 0)
    spec = _spec("angle", distance=want, tol=tol, field_max_deg=20.0)
    report = verify_system(lens, spec)
    check = _distance_row(report)
    assert check.verdict == verdict, check.why
    assert why in check.why


@pytest.mark.parametrize(
    ("lens_distance", "want"), [(math.inf, 500.0), (500.0, None)]
)
def test_grade_measures_nothing_at_another_distance(lens_distance, want):
    lens = CookeTriplet()
    if math.isfinite(lens_distance):
        lens.updater.set_thickness(lens_distance, 0)
    spec = _spec("angle", distance=want, field_max_deg=20.0)
    result = grade(lens, Criteria("t", spec, (_row("efl_mm"),), None))
    assert result.verdict == "fail"
    assert [r.value for r in result.rows] == [None]


# --- distortion -------------------------------------------------------------------


def _heights(lens, hy):
    """y of the chief ray on the object and on the image."""
    ray = lens.trace_generic(0.0, hy, 0.0, 0.0, float(lens.primary_wavelength))
    return _number(lens.surfaces.y[0]), _number(ray.y)


def _by_heights(lens, hy):
    """The distortion in percent against the near-axis magnification."""
    (o0, i0), (o1, i1), (o2, i2) = (_heights(lens, h) for h in (0.0, 1e-5, hy))
    m0 = (i1 - i0) / (o1 - o0)
    ideal = m0 * (o2 - o0)
    return abs((i2 - i0 - ideal) / ideal) * 100.0, m0


def _distortion(lens, hy):
    system = assess._system_from_lens(lens)
    return design_metrics._distortion(lens, system, hy, None)


@pytest.mark.parametrize("field_type", list(FULL))
@pytest.mark.parametrize("hy", [0.7, 1.0])
def test_a_symmetric_relay_has_no_distortion(field_type, hy):
    """Mutations: angles at a finite distance; m0 from f2."""
    value, basis = _distortion(_relay(field_type), hy)
    assert value == pytest.approx(0.0, abs=1e-6)
    assert basis == (
        "distortion against the magnification of a near-axis ray at 0.5876 um, "
        "|percent|"
    )


def _of_optiland(lens, index):
    data = Distortion(lens, wavelengths="primary", num_points=3).data[0]
    return abs(float(be.to_numpy(data)[index]))


@pytest.mark.parametrize(("hy", "index"), [(0.5, 1), (1.0, 2)])
def test_distortion_at_a_near_object_is_optiland_s_own(hy, index):
    lens = _near_cooke()
    value, _ = _distortion(lens, hy)
    assert value > 0.05
    assert value == pytest.approx(_of_optiland(lens, index), rel=1e-4)


def test_a_negative_field_has_the_same_distortion():
    lens = _near_cooke()
    assert _heights(lens, -1.0)[0] < 0.0
    assert _distortion(lens, -1.0)[0] == pytest.approx(
        _distortion(lens, 1.0)[0], rel=1e-9
    )


def test_distortion_of_an_upright_image():
    lens = _twice()
    expected, m0 = _by_heights(lens, 1.0)
    assert m0 > 0.0
    assert expected > 1e-3
    value = _distortion(lens, 1.0)[0]
    assert value == pytest.approx(expected, rel=1e-6)
    assert value == pytest.approx(_of_optiland(lens, 2), rel=1e-4)


def test_distortion_of_a_decentred_lens():
    """Mutations: y_img(0) dropped; y_obj(0) dropped."""
    lens = _relay("angle", aiming="iterative")
    # y_obj(0) leaves 0 only with the object surface itself off the axis
    lens.surfaces.surfaces[0].geometry.cs.y = 0.2
    for surface in (1, 2, 3):
        lens.surfaces.surfaces[surface].geometry.cs.y = 0.1
    y_obj, y_img = _heights(lens, 0.0)
    assert abs(y_obj) > 1e-3
    assert abs(y_img) > 1e-3
    expected, _ = _by_heights(lens, 1.0)
    assert _distortion(lens, 1.0)[0] == pytest.approx(expected, rel=1e-6)


def test_an_image_height_that_does_not_change_is_refused(monkeypatch):
    """Mutation: a plain division by the ideal height."""
    lens = _near_cooke()
    system = assess._system_from_lens(lens)
    real = design_metrics._chief

    def still(*args):
        real(*args)  # the object height is that of this ray
        return 0.0, 1.0

    monkeypatch.setattr(design_metrics, "_chief", still)
    with pytest.raises(design_metrics.MetricRefused, match="denominator"):
        design_metrics._distortion(lens, system, 1.0, None)


def test_an_object_height_that_does_not_change_is_refused(monkeypatch):
    lens = _near_cooke()
    system = assess._system_from_lens(lens)
    group = type(lens.surfaces)
    real = group.y.fget

    def still(self):
        out = np.array(real(self), dtype=float)
        out[0] = 1.0
        return out

    monkeypatch.setattr(group, "y", property(still))
    with pytest.raises(design_metrics.MetricRefused, match="denominator"):
        design_metrics._distortion(lens, system, 1.0, None)


def _typed(lens, field_type, ys):
    lens.fields.set_type(field_type)
    for field, y in zip(lens.fields, ys, strict=True):
        field.y = y
    return lens


@pytest.mark.parametrize(
    ("make", "heights", "pinned"),
    [
        (CookeTriplet, None, (0.031408607120512085, 0.062024772277623985)),
        (DoubleGauss, None, (0.47600645477389963, 1.058659196406631)),
        (
            CookeTriplet,
            (0.0, 8.4, 12.0),
            (0.013848644135069508, 0.029239176907595366),
        ),
        (
            DoubleGauss,
            (0.0, 8.4, 12.0),
            (0.10737855284359554, 0.22252470997162396),
        ),
    ],
    ids=["cooke angle", "gauss angle", "cooke height", "gauss height"],
)
def test_distortion_at_infinity_is_what_it_was(make, heights, pinned):
    lens = make()
    if heights is not None:
        _typed(lens, "paraxial_image_height", heights)
    for hy, value in zip((0.7, 1.0), pinned, strict=True):
        got, basis = _distortion(lens, hy)
        assert got == pytest.approx(value, rel=1e-9)
        assert basis.startswith("f-tan distortion at ")


@pytest.mark.parametrize("make", [CookeTriplet, DoubleGauss])
def test_a_real_image_height_at_infinity_is_the_angle_of_its_ray(make):
    high = _typed(make(), "real_image_height", (0.0, 8.4, 12.0))
    theta = assess._system_from_lens(high).field_max_deg
    low = _typed(make(), "angle", (0.0, 0.7 * theta, theta))
    assert _distortion(high, 1.0)[0] == pytest.approx(
        _distortion(low, 1.0)[0], rel=1e-4
    )


def test_distortion_of_a_tilted_element():
    lens = _relay("angle")
    for surface in (1, 2, 3):
        lens.surfaces.surfaces[surface].geometry.cs.rx = 0.03
    assert abs(_heights(lens, 0.0)[1]) > 1e-3
    expected, _ = _by_heights(lens, 1.0)
    assert expected > 1e-2
    assert _distortion(lens, 1.0)[0] == pytest.approx(expected, rel=1e-6)


def test_a_lost_chief_ray_at_the_field_gives_no_number():
    """Mutation: the heights read off the trace without asking for the ray."""
    lens = _relay()
    system = assess._system_from_lens(lens)
    # the chief ray of the full field crosses surface 1 at 1.56 mm
    lens.surfaces.surfaces[1].aperture = RadialAperture(r_max=1.0)
    with pytest.raises(design_metrics.MetricRefused, match="lost at Hy = 1,"):
        design_metrics._distortion(lens, system, 1.0, None)
    row = _row("distortion_pct", fraction=1.0)
    assert design_metrics.measure(lens, row, system).value is None


@pytest.mark.parametrize("make", [lambda: _relay(), CookeTriplet])
def test_distortion_on_the_axis_is_0(make):
    value, basis = _distortion(make(), 0.0)
    assert (value, basis) == (0.0, "distortion is defined as 0 on axis")


# --- the MTF of a near object ------------------------------------------------------


def _perfect(q):
    return 2 / math.pi * (math.acos(q) - q * math.sqrt(1 - q * q))


def test_the_mtf_of_a_relay_at_epd_2_is_that_of_a_perfect_lens():
    """Mutation: the PSF pitch from the paraxial F-number."""
    lens = _relay(epd=2.0)
    working = float(be.to_numpy(get_working_FNO(lens, (0, 0), WL)))
    assert working == pytest.approx(54.9, abs=0.1)  # twice |f2| / EPD = 27.4
    cut = 1000.0 / (WL * working)
    system = assess._system_from_lens(lens)
    for q in (0.2, 0.5, 0.9, 1.05):
        row = _row("mtf_poly", fraction=0.0, sample={"frequency_lpmm": q * cut})
        value = design_metrics.measure(lens, row, system).value
        if q > 1:
            assert value < 0.001
        else:
            assert value == pytest.approx(_perfect(q), abs=0.003)


# --- the warning about the F-number -------------------------------------------------


_FNO_TEXT = (
    "paraxial_fno: this F/# is focal length over entrance pupil, not the working "
    "F/#, which differs at a finite object distance; working_fno gives the working "
    "one. Tell the user."
)


def _fno_warnings(result):
    return [w for w in result["warnings"] if w.startswith("paraxial_fno:")]


@pytest.mark.parametrize(
    ("near", "metrics", "count"),
    [
        (True, ["fno", "efl_mm"], 1),
        (True, ["efl_mm"], 0),
        (False, ["fno"], 0),
    ],
)
def test_evaluate_says_that_fno_is_paraxial(near, metrics, count):
    lens = _relay() if near else CookeTriplet()
    result = assess.evaluate_result(lens, metrics)
    assert _fno_warnings(result) == [_FNO_TEXT] * count
    if "fno" in metrics:
        row = result["rows"][0]
        assert row["basis"] == (
            "paraxial image-space F/# (focal length over entrance pupil)"
        )


def _fno_document(near, *, aperture, klass, matches=True):
    lens = _relay() if near else _typed(CookeTriplet(), "angle", (0.0, 14.0, 20.0))
    rows = [
        {
            "id": "efl",
            "metric": "efl_mm",
            "class": "target",
            "comparator": "le",
            "threshold": 1000.0,
            "sources": [{"section": "s", "quote": "q"}],
        }
    ]
    if klass is not None:
        row = {
            "id": "speed",
            "metric": "fno",
            "class": klass,
            "sources": [{"section": "s", "quote": "q"}],
        }
        if klass != "not_graded":
            row.update(comparator="le", threshold=1000.0)
        rows.append(row)
    fno = abs(_number(lens.paraxial.FNO()))
    value = fno if aperture == "FNO" else _number(lens.paraxial.EPD())
    system = {
        "aperture_type": aperture,
        "aperture_value": value if matches else 2 * value,
        "require_real_glass": False,
        "wavelengths_um": [float(w) for w in lens.wavelengths.get_wavelengths()],
        "primary_wavelength_um": float(lens.primary_wavelength),
    }
    if not near:
        system.update(
            field_type="angle",
            field_max_deg=20.0,
            field_max_mm=_GONE,
            object_distance_mm=_GONE,
            object_distance_rel_tol=_GONE,
        )
    return lens, json.dumps(_document(rows, **system)).encode()


def test_grade_says_nothing_of_fno_when_the_system_check_is_refused():
    """Mutation: the warning for every verdict that is not "fail"."""
    lens, raw = _fno_document(True, aperture="EPD", klass="target")
    lens.set_aperture("float_by_stop_size", 2.0)
    result = assess.grade_result(lens, raw, "c.json")
    assert result["system"]["verdict"] == "refused", result["why"]
    assert _fno_warnings(result) == []


@pytest.mark.parametrize(
    ("near", "aperture", "klass", "matches", "count"),
    [
        (True, "EPD", "target", True, 1),
        (True, "FNO", None, True, 1),
        (True, "FNO", "required", True, 1),
        (True, "EPD", None, True, 0),
        (True, "EPD", "not_graded", True, 0),
        (False, "FNO", "target", True, 0),
        (True, "FNO", "target", False, 0),
    ],
    ids=[
        "graded fno row",
        "aperture by FNO",
        "both",
        "neither",
        "fno not graded",
        "at infinity",
        "system check fails",
    ],
)
def test_grade_says_that_fno_is_paraxial(near, aperture, klass, matches, count):
    lens, raw = _fno_document(near, aperture=aperture, klass=klass, matches=matches)
    result = assess.grade_result(lens, raw, "c.json")
    assert (result["system"]["verdict"] == "pass") is matches, result["why"]
    assert _fno_warnings(result) == [_FNO_TEXT] * count


# --- verify_lens and the system block ---------------------------------------------


def _scope(report):
    (check,) = [c for c in report.checks if c.name == "scope"]
    return check


@pytest.mark.parametrize("field_type", list(FULL))
def test_the_scope_says_where_the_object_is(field_type):
    report = verify_system(_relay(field_type))
    assert report.verdict == "pass", report.why
    name = field_type.replace("_", " ")
    assert _scope(report).why == (
        f"{name} field, EPD, imageFNO or objectNA aperture, object at 92.5939 mm"
    )


def test_the_scope_of_a_lens_at_infinity():
    assert _scope(verify_system(CookeTriplet())).why == (
        "angle field, EPD, imageFNO or objectNA aperture, object at infinity"
    )


def test_a_distance_of_0_is_refused():
    report = verify_system(_relay(distance=0.0, field_type="angle"))
    assert report.verdict == "refused"
    assert "the object distance is 0 mm; it must be above 0" in report.why


def test_an_object_behind_the_first_surface_fails():
    lens = _relay()
    lens.updater.set_thickness(-5.0, 0)
    report = verify_system(lens)
    assert report.verdict == "fail"
    assert "OPT010" in report.why


def test_an_object_height_at_infinity_is_refused():
    lens = CookeTriplet()
    lens.fields.set_type("object_height")
    report = verify_system(lens)
    assert report.verdict == "refused"
    assert "object_height needs an object at a finite distance" in report.why


@pytest.mark.parametrize(
    ("field_type", "near"),
    [
        ("object_height", True),
        ("real_image_height", True),
        ("real_image_height", False),
    ],
)
def test_the_system_block_has_the_distance(field_type, near):
    lens = (
        _relay(field_type)
        if near
        else _typed(CookeTriplet(), field_type, (0.0, 8.4, 12.0))
    )
    result = assess.evaluate_result(lens, ["efl_mm"])
    block = result["system"]
    assert block["field_type"] == field_type
    assert block["field_max_mm"] == (10.0 if near else 12.0)
    assert block["field_max_deg"] > 1.0
    assert block["object_distance_mm"] == (pytest.approx(D) if near else None)
    assert block["object_distance_rel_tol"] == 0.0
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    ("make", "text"),
    [
        (
            lambda: _relay("angle", distance=0.0),
            "the object distance is 0 mm; it must be above 0",
        ),
        (
            lambda: _negative_distance(),
            "the object distance is -5 mm; it must be above 0",
        ),
        (
            lambda: _typed(CookeTriplet(), "object_height", (0.0, 8.4, 12.0)),
            "object_height needs an object at a finite distance",
        ),
    ],
    ids=["0", "negative", "object height at infinity"],
)
def test_evaluate_refuses_a_distance_it_cannot_use(make, text):
    with pytest.raises(ValueError) as info:
        assess.evaluate_result(make(), ["efl_mm"])
    assert str(info.value).startswith("[unsupported_system] ")
    assert text in str(info.value)


def _negative_distance():
    lens = _relay("angle")
    lens.updater.set_thickness(-5.0, 0)
    return lens


def test_a_lens_of_one_surface_is_refused(monkeypatch):
    # such a lens can hold no stop, so that refusal is looked past
    monkeypatch.setattr(assess, "require_stop", lambda lens: None)
    lens = Optic()
    lens.surfaces.add(index=0, thickness=10.0, is_stop=True)
    lens.set_aperture("EPD", 1.0)
    _fields(lens, "angle", 1.0)
    lens.wavelengths.add(WL, is_primary=True)
    with pytest.raises(ValueError, match="fewer than two surfaces"):
        assess._system_from_lens(lens)


# --- a distance that is not a number, and no object --------------------------------


def test_a_distance_that_is_not_a_number_is_refused():
    lens = _relay("angle")
    lens.updater.set_thickness(math.nan, 0)
    report = verify_system(lens)
    assert report.verdict == "refused"
    assert "the object distance is nan mm; it must be above 0" in report.why
    with pytest.raises(ValueError, match=r"^\[unsupported_system\] the object dist"):
        assess.evaluate_result(lens, ["efl_mm"])


def test_a_file_without_an_object_surface_is_refused(tmp_path):
    """Mutation: the distance asked of a lens that has no object."""
    session = DesignSession(tmp_path)
    handle = session._store(CookeTriplet())["handle"]
    session.save_lens(handle, "lens.json")
    data = json.loads((tmp_path / "lens.json").read_text(encoding="utf-8"))
    data["surface_group"]["surfaces"][0]["type"] = "Surface"
    (tmp_path / "bare.json").write_text(json.dumps(data), encoding="utf-8")
    bare = session.load_lens(path="bare.json")["handle"]
    result = _strict(session.verify_lens(bare))
    assert result["verdict"] == "refused"
    assert "the lens has no object surface" in result["why"]


# --- an object at minus infinity ---------------------------------------------------


def _behind(tmp_path):
    """A session and a lens with its object at minus infinity, as a file can bring."""
    session = DesignSession(tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session._get(handle).updater.set_thickness(-math.inf, 0)
    return session, handle


def test_an_object_at_minus_infinity_is_refused(tmp_path):
    """Mutation: the sign of an infinite distance dropped."""
    session, handle = _behind(tmp_path)
    text = "the object distance is -inf mm; it must be above 0"
    result = _strict(session.verify_lens(handle))
    assert result["verdict"] == "refused"
    assert text in result["why"]
    with pytest.raises(ValueError, match=r"^\[unsupported_system\] ") as info:
        session.evaluate(handle, ["efl_mm"])
    assert text in str(info.value)
    lens = session._get(handle)
    rows = (_row("efl_mm"),)
    spec = _spec("angle", distance=None, field_max_deg=20.0)
    graded = grade(lens, Criteria("t", spec, rows, None))
    assert graded.verdict == "refused"
    assert [row.value for row in graded.rows] == [None]


def test_the_match_row_does_not_take_minus_infinity_for_infinity(tmp_path):
    """Mutation: either infinity passes a task with the object at infinity.

    The scope check refuses such a lens before any row is matched, so the row is
    asked for directly.
    """
    session, handle = _behind(tmp_path)
    spec = _spec("angle", distance=None, field_max_deg=20.0)
    check = design_verify._distance_check(session._get(handle), spec)
    assert check.verdict == "fail"
    assert check.why == "the object is at -inf mm, the task needs it at infinity"


def test_build_lens_makes_no_lens_with_an_object_at_minus_infinity(tmp_path):
    session = DesignSession(tmp_path)
    handle = session.new_lens()["handle"]
    row = {"radius": 50.0, "thickness": 4.0, "material": "N-BK7", "is_stop": True}
    with pytest.raises(ValueError, match=r"^\[out_of_range\] "):
        session.build_lens(handle, [row], object_distance="-Infinity")
    assert session._get(handle).object_surface.geometry.cs.z < 0


_BEHIND_TEXT = (
    "[out_of_range] the object distance must not be -Infinity: that is behind the "
    'lens. Fix: give "Infinity" for an object far away'
)


@pytest.mark.parametrize("value", ["-Infinity", -math.inf], ids=["text", "float"])
def test_no_tool_puts_the_object_at_minus_infinity(tmp_path, value):
    """Mutations: only the text checked; a check behind the change."""
    session = DesignSession(tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    before = json.dumps(session.describe_lens(handle))
    row = {"radius": 50.0, "thickness": 4.0, "material": "N-BK7", "is_stop": True}
    for call in (
        lambda: session.set_surface(handle, 0, thickness=value),
        lambda: session.build_lens(handle, [row], object_distance=value),
    ):
        with pytest.raises(ValueError) as info:
            call()
        assert str(info.value).startswith(_BEHIND_TEXT), str(info.value)
    assert json.dumps(session.describe_lens(handle)) == before


def test_other_infinities_and_finite_distances_stay(tmp_path):
    """Mutation: every -Infinity, or every negative distance, refused."""
    session = DesignSession(tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    result = session.set_surface(handle, 0, thickness=-50.0)
    assert result["readback"]["surfaces"][0]["thickness"] == -50.0
    session.set_surface(handle, 0, thickness="Infinity")
    result = session.set_surface(handle, 1, radius="-Infinity")
    assert result["changed"]["radius"] == "-Infinity"
    row = {"radius": "-Infinity", "thickness": 4.0, "material": "N-BK7"}
    built = session.build_lens(
        handle, [dict(row, is_stop=True)], object_distance="Infinity"
    )
    # a plane holds no signed infinity, so build_lens reads it back unsigned
    assert built["changed"][0]["radius"] == "Infinity"
    # as before: Optiland itself does not rebuild a chain folded off +z
    with pytest.raises(ValueError, match=r"^\[optic_refused\] "):
        session.build_lens(handle, [dict(row, is_stop=True)], object_distance=-50.0)


# --- the tools that change the lens ------------------------------------------------


def _strict(value):
    json.dumps(value, allow_nan=False)
    return value


@pytest.fixture
def near(tmp_path):
    """A session with R out of focus, its handle and the root."""
    session = DesignSession(tmp_path)
    handle = session._store(_relay(image=D + 3.0, full=5.0))["handle"]
    return session, handle, tmp_path


def _distance(session, handle):
    return _number(session._get(handle).surfaces.surfaces[0].thickness)


_FOCUS = [{"type": "thickness", "surface": 7}]


def test_optimize_keeps_a_run_at_a_near_object(near):
    """Mutation: a finite object outside the scope again."""
    session, handle, _ = near
    result = _strict(
        session.optimize(handle, _FOCUS, default_merit={"kind": "spot"}, maxiter=20)
    )
    assert result["verdict"] == "pass", result["why"]
    assert result["restored"] is False
    assert result["merit_after"] < result["merit_before"]
    assert _distance(session, handle) == D


def test_ramp_aperture_keeps_a_step_at_a_near_object(near):
    session, handle, _ = near
    result = _strict(
        session.ramp_aperture(
            handle, 2.4, _FOCUS, default_merit={"kind": "spot"}, maxiter=20
        )
    )
    assert result["reached_target"] is True, result
    assert result["final_value"] == pytest.approx(2.4)
    assert _distance(session, handle) == D


def test_save_candidate_grades_a_near_lens(near):
    session, handle, root = near
    document = _document(field_max_mm=5.0)
    (root / "near.json").write_text(json.dumps(document), encoding="utf-8")
    result = _strict(
        session.save_candidate(handle, "near", criteria_path="near.json")
    )
    assert result["verify"]["verdict"] == "pass", result["verify"]["why"]
    assert result["grade"]["verdict"] == "pass", result["grade"]["why"]
    assert _distance(session, handle) == D


# --- the tools that do not take a near object -------------------------------------


def _unchanged_after_refusal(session, handle, call, fix):
    held = list(session._lenses)
    before = json.dumps(session._get(handle).to_dict(), default=str)
    with pytest.raises(ValueError) as info:
        call()
    text = str(info.value)
    assert text.startswith("[unsupported_system] "), text
    assert fix in text
    assert list(session._lenses) == held
    assert json.dumps(session._get(handle).to_dict(), default=str) == before


@pytest.mark.parametrize("field_type", ["angle", "object_height"])
def test_lens_at_temperature_refuses_a_near_object(tmp_path, field_type):
    """Mutation: the refusal dropped."""
    session = DesignSession(tmp_path)
    handle = session._store(_relay(field_type))["handle"]
    # 500 degrees is out of range: the object is looked at before any argument
    _unchanged_after_refusal(
        session,
        handle,
        lambda: session.lens_at_temperature(handle, 500.0),
        "Fix: tell the user that a lens for a near object cannot be taken to "
        "another temperature yet",
    )


@pytest.mark.parametrize("field_type", HEIGHT_TYPES)
def test_scale_lens_refuses_a_near_object_with_fields_by_height(tmp_path, field_type):
    """Mutation: the refusal dropped."""
    session = DesignSession(tmp_path)
    handle = session._store(_relay(field_type))["handle"]
    _unchanged_after_refusal(
        session,
        handle,
        lambda: session.scale_lens(handle, 100.0),
        "Fix: scale it with the object at infinity or with fields by angle, then set "
        "the distance and the fields",
    )


def test_scale_lens_scales_a_near_lens_with_fields_by_angle(tmp_path):
    """Mutation: every near object refused."""
    session = DesignSession(tmp_path)
    handle = session._store(_relay("angle"))["handle"]

    def measured():
        lens = session._get(handle)
        spot = design_metrics.rms_spot_polychromatic(lens, 0.0, 1.0)
        return spot, _distortion(lens, 1.0)[0], _distance(session, handle)

    spot, distortion, distance = measured()
    f2 = _number(session._get(handle).paraxial.f2())
    _strict(session.scale_lens(handle, 2 * f2))
    after = measured()
    assert after[0] == pytest.approx(2 * spot, rel=1e-5)
    assert after[1] == pytest.approx(distortion, abs=1e-6)
    assert after[2] == pytest.approx(2 * distance)


@pytest.mark.parametrize("field_type", ["angle", "paraxial_image_height"])
def test_both_tools_work_at_infinity(tmp_path, field_type):
    """Mutations: the finite object left out of either condition."""
    session = DesignSession(tmp_path)
    ys = (0.0, 8.4, 12.0)
    handle = session._store(_typed(CookeTriplet(), field_type, ys))["handle"]
    warm = _strict(session.lens_at_temperature(handle, 40.0))
    assert warm["handle"] != handle
    scaled = _strict(session.scale_lens(handle, 100.0))
    assert scaled["changed"]["efl_mm"] == pytest.approx(100.0)
