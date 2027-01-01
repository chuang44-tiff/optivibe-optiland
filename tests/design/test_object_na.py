"""An aperture given on the object side: ``objectNA``.

The mutations each test catches are named in it.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import replace

import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem
from optiland.paraxial import Paraxial
from optiland.samples.objectives import CookeTriplet

pytestmark = pytest.mark.usefixtures("numpy_entry")

from optivibe_optiland import assess  # noqa: E402
from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design import Criteria, grade  # noqa: E402
from optivibe_optiland.design.metrics import working_fno  # noqa: E402
from optivibe_optiland.design.optimize import LateralColorBlock  # noqa: E402
from optivibe_optiland.design.verify import verify_system  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_near_object import (  # noqa: E402
    _GONE,
    D,
    WL,
    _document,
    _number,
    _parse,
    _relay,
    _row,
    _spec,
)


def _na_of(lens):
    """The object-side sine of the rim ray aimed at the paraxial pupil."""
    lens.trace_generic(Hx=0.0, Hy=0.0, Px=0.0, Py=1.0, wavelength=WL)
    return abs(_number(lens.surfaces.M[0]))


def _na_relay(value=0.05):
    lens = _relay()
    lens.set_aperture("objectNA", value)
    lens.updater.update_paraxial()
    return lens


def _na_spec(value, **changes):
    return _spec(aperture_type="objectNA", aperture_value=value, **changes)


def _check(lens, spec, name="match_aperture"):
    report = verify_system(lens, spec)
    (found,) = [c for c in report.checks if c.name == name]
    return found


def _scope(report):
    assert report.verdict == "refused", report.why
    (check,) = report.checks
    assert check.name == "scope"
    assert report.why.startswith("outside the supported scope (")
    assert "EPD, imageFNO or objectNA aperture" in report.why
    return report.why


# --- the criteria -------------------------------------------------------------------


@pytest.mark.parametrize("value", [0.0, 1.0, -0.1, 1.5, math.nan])
def test_the_spec_takes_an_na_above_0_and_below_1(value):
    """Mutations: a bound let in; NaN let in."""
    with pytest.raises(ValueError, match="aperture_value"):
        _na_spec(value)


def test_the_spec_takes_no_na_without_a_distance():
    """Mutation: objectNA at infinity."""
    with pytest.raises(ValueError, match="objectNA aperture needs object_distance_mm"):
        _na_spec(0.05, distance=None, field_type="angle")


def test_the_loader_takes_an_na():
    document = _document(aperture_type="objectNA", aperture_value=0.05)
    spec = _parse(document)
    assert (spec.aperture_type, spec.aperture_value) == ("objectNA", 0.05)


@pytest.mark.parametrize("value", [0, 1, -0.1])
def test_the_loader_names_the_key_of_a_bad_na(value):
    document = _document(aperture_type="objectNA", aperture_value=value)
    with pytest.raises(ValueError, match="aperture_value"):
        _parse(document)


def test_the_loader_takes_no_na_without_a_distance():
    document = _document(
        aperture_type="objectNA",
        aperture_value=0.05,
        field_type="angle",
        field_max_deg=5.0,
        field_max_mm=_GONE,
        object_distance_mm=_GONE,
        object_distance_rel_tol=_GONE,
    )
    with pytest.raises(ValueError, match="objectNA aperture needs object_distance_mm"):
        _parse(document)


# --- the scope ----------------------------------------------------------------------


def test_verify_takes_an_objectNA_lens_at_a_finite_distance():
    report = verify_system(_na_relay())
    assert report.verdict == "pass", report.why
    (scope,) = [c for c in report.checks if c.name == "scope"]
    assert scope.why == (
        "object height field, EPD, imageFNO or objectNA aperture, object at "
        "92.5939 mm"
    )


@pytest.mark.parametrize("value", [0.0, 1.0, 1.5, -0.1, math.nan, math.inf])
def test_verify_refuses_an_na_outside_0_to_1(value):
    """Mutation: the value left to Optiland, which fails or traces it."""
    lens = _na_relay()
    lens.set_aperture("objectNA", value)
    assert "the objectNA value must be above 0 and below 1" in _scope(
        verify_system(lens)
    )


def test_verify_refuses_an_objectNA_lens_at_infinity():
    lens = CookeTriplet()
    lens.set_aperture("objectNA", 0.1)
    assert "objectNA needs an object at a finite distance" in _scope(
        verify_system(lens)
    )


def _in_water(lens):
    lens.object_surface.material_post = IdealMaterial(n=1.333)
    return lens


@pytest.mark.parametrize("aperture", ["objectNA", "EPD"])
def test_an_object_space_that_is_not_air_is_refused_for_objectNA(aperture):
    """Mutation: the medium asked of an objectNA lens alone."""
    lens = _in_water(_na_relay() if aperture == "objectNA" else _relay())
    why = _scope(verify_system(lens, _na_spec(0.02)))
    assert "objectNA needs air in object space" in why


@pytest.mark.parametrize("file", [None, "FNO"])
def test_an_objectNA_lens_in_water_is_refused_without_an_na_file(file):
    """Mutation: the medium asked by the file's kind alone."""
    spec = None if file is None else _spec(aperture_type=file, aperture_value=5.0)
    why = _scope(verify_system(_in_water(_na_relay()), spec))
    assert "objectNA needs air in object space" in why


def test_an_EPD_lens_in_water_is_as_before_without_an_na():
    """Mutation: air asked of every lens."""
    report = verify_system(_in_water(_relay()), _spec())
    assert any(c.name == "match_aperture" for c in report.checks), report.why


def test_real_air_in_object_space_is_taken():
    lens = _na_relay()
    lens.object_surface.material_post = IdealMaterial(n=1.00027)
    assert verify_system(lens).verdict == "pass"


_TELECENTRIC = "a lens set as telecentric in object space needs an objectNA aperture"


def _flagged_epd():
    """A lens with the telecentric setting and an aperture Optiland has no trace for."""
    lens = _relay()
    lens.obj_space_telecentric = True
    return lens


def test_verify_refuses_a_telecentric_object_space():
    """Mutation: the flag not asked by the scope."""
    assert _TELECENTRIC in _scope(verify_system(_flagged_epd()))


def test_evaluate_refuses_a_telecentric_object_space():
    """Mutation: the flag not asked by the system read."""
    with pytest.raises(ValueError, match=rf"^\[unsupported_system\] {_TELECENTRIC}"):
        assess.evaluate_result(_flagged_epd(), ["efl_mm"])


def test_a_ramp_refuses_a_telecentric_object_space(tmp_path):
    """Mutation: the flag not asked by the ramp."""
    text = _refused(tmp_path, _flagged_epd(), 4.0, "unsupported_system")
    assert _TELECENTRIC in text


def test_a_pupil_at_infinity_without_the_flag_is_judged():
    """Mutation: the pupil asked in place of the flag."""
    lens = _lens_of(50.0, ("objectNA", 0.05), 80.0)
    assert not lens.obj_space_telecentric
    assert math.isinf(_number(lens.paraxial.entrance_pupil_axial_position()))
    report = verify_system(lens)
    assert report.verdict != "refused", report.why
    assert assess.evaluate_result(lens, ["efl_mm"])["rows"][0]["value"] is not None


# --- match_aperture -------------------------------------------------------------------


def _as(kind):
    lens = _relay()
    if kind == "imageFNO":
        lens.set_aperture("imageFNO", 12.0)
    lens.updater.update_paraxial()
    na = _na_of(lens)
    if kind == "objectNA":
        lens = _na_relay(na)
    return lens, na


@pytest.mark.parametrize("kind", ["EPD", "imageFNO", "objectNA"])
@pytest.mark.parametrize(("factor", "verdict"), [(1.019, "pass"), (1.025, "fail")])
def test_an_na_file_matches_every_aperture(kind, factor, verdict):
    """Mutations: the diameter not halved; tan for sine; the file's value kept."""
    lens, na = _as(kind)
    check = _check(lens, _na_spec(na * factor))
    assert check.verdict == verdict, check.why
    assert check.why.startswith(f"object-side NA is {na:.5g}, the task needs")


def _lens_of(rows, aperture, distance):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=distance)
    lens.surfaces.add(index=1, surface_type="paraxial", f=50.0, thickness=rows)
    lens.surfaces.add(index=2, thickness=50.0, is_stop=True)
    lens.surfaces.add(index=3)
    lens.set_aperture(*aperture)
    lens.fields.set_type("object_height")
    lens.fields.add(y=0.0)
    lens.fields.add(y=5.0)
    lens.wavelengths.add(WL, is_primary=True)
    return lens


def test_a_virtual_entrance_pupil():
    """The stop behind f = 50 at 60 mm: the pupil is behind the object."""
    lens = _lens_of(60.0, ("EPD", 10.0), 80.0)
    z = abs(_number(lens.paraxial.entrance_pupil_axial_position()) + 80.0)
    assert z == pytest.approx(220.0)
    na = math.sin(math.atan2(5.0, z))
    check = _check(lens, _na_spec(na, distance=80.0))
    assert check.verdict == "pass", check.why
    assert check.why.startswith(f"object-side NA is {na:.5g}, the task needs")


def test_an_entrance_pupil_at_the_object(monkeypatch):
    lens = _relay()
    monkeypatch.setattr(
        Paraxial,
        "entrance_pupil_axial_position",
        lambda self: self.optic.object_surface.geometry.cs.z,
    )
    check = _check(lens, _na_spec(0.02))
    assert (check.verdict, check.why) == ("fail", "the entrance pupil is at the object")


def test_an_entrance_pupil_position_that_is_NaN(monkeypatch):
    """Mutation: the position not checked for NaN."""
    lens = _relay()
    monkeypatch.setattr(
        Paraxial, "entrance_pupil_axial_position", lambda self: math.nan
    )
    check = _check(lens, _na_spec(0.02))
    why = "the entrance pupil position is not finite"
    assert (check.verdict, check.why) == ("fail", why)


def test_an_na_file_on_a_lens_at_infinity():
    spec = _na_spec(0.02, field_type="angle", field_max_deg=20.0)
    check = _check(CookeTriplet(), spec)
    assert check.verdict == "fail"
    assert check.why == (
        "the lens has its object at infinity, so it has no object-side NA"
    )


def test_an_na_file_on_a_telecentric_EPD_lens():
    """Mutation: atan2 with z infinite, which gives NA 0."""
    lens = _lens_of(50.0, ("EPD", 5.0), 80.0)
    assert math.isinf(_number(lens.paraxial.entrance_pupil_axial_position()))
    check = _check(lens, _na_spec(0.05, distance=80.0))
    assert (check.verdict, check.why) == ("fail", "the entrance pupil is at infinity")


def test_an_na_file_on_a_telecentric_objectNA_lens():
    """Mutation: the lens's own NA not read, and its pupil asked instead."""
    lens = _lens_of(50.0, ("objectNA", 0.05), 80.0)
    check = _check(lens, _na_spec(0.05, distance=80.0))
    assert check.verdict == "pass", check.why


@pytest.mark.parametrize(
    ("diameter", "why"),
    [
        (math.inf, "the entrance pupil is at infinity"),
        (math.nan, "the entrance pupil diameter is not finite"),
    ],
)
def test_an_na_file_and_a_diameter_that_is_not_finite(monkeypatch, diameter, why):
    """Mutation: atan2 of an infinite diameter, which gives a number."""
    monkeypatch.setattr(Paraxial, "EPD", lambda self: diameter)
    check = _check(_relay(), _na_spec(0.02))
    assert (check.verdict, check.why) == ("fail", why)


@pytest.mark.parametrize("aperture", ["FNO", "EPD"])
def test_a_file_of_another_kind_on_a_telecentric_objectNA_lens(aperture):
    """Mutation: "F/# is 0" for a pupil at infinity."""
    lens = _lens_of(50.0, ("objectNA", 0.05), 80.0)
    value = 10.0
    spec = _spec(aperture_type=aperture, aperture_value=value, distance=80.0)
    check = _check(lens, spec)
    assert (check.verdict, check.why) == ("fail", "the entrance pupil is at infinity")


@pytest.mark.parametrize(
    ("diameter", "why"),
    [
        (0.0, "the entrance pupil is at the object"),
        (math.nan, "the entrance pupil diameter is not finite"),
    ],
)
@pytest.mark.parametrize("aperture", ["FNO", "EPD"])
def test_a_file_of_another_kind_on_a_pupil_without_size(
    monkeypatch, aperture, diameter, why
):
    lens = _na_relay()
    monkeypatch.setattr(Paraxial, "EPD", lambda self: diameter)
    spec = _spec(aperture_type=aperture, aperture_value=10.0)
    check = _check(lens, spec)
    assert (check.verdict, check.why) == ("fail", why)


def test_a_file_of_another_kind_matches_an_objectNA_lens():
    lens = _na_relay()
    fno = _number(lens.paraxial.FNO())
    check = _check(lens, _spec(aperture_type="FNO", aperture_value=fno))
    assert check.verdict == "pass", check.why


@pytest.mark.parametrize(
    ("aperture", "reading"),
    [
        ("FNO", "FNO"),
        ("EPD", "EPD"),
        ("objectNA", "EPD"),
        ("objectNA", "entrance_pupil_axial_position"),
    ],
)
def test_a_paraxial_reading_that_raises_is_a_failed_row(
    monkeypatch, aperture, reading
):
    """Mutation: the exception left to the caller."""

    def fail(self, *args, **kwargs):
        raise ZeroDivisionError("no pupil")

    lens = _relay()
    monkeypatch.setattr(Paraxial, reading, fail)
    value = 0.02 if aperture == "objectNA" else 2.0
    check = _check(lens, _spec(aperture_type=aperture, aperture_value=value))
    assert check.verdict == "fail"
    assert "ZeroDivisionError: no pupil" in check.why


# --- evaluate and grade --------------------------------------------------------------


def test_evaluate_reads_the_na():
    result = assess.evaluate_result(_na_relay(), ["working_fno", "efl_mm"])
    system = result["system"]
    assert (system["aperture_type"], system["aperture_value"]) == ("objectNA", 0.05)
    assert result["rows"][0]["value"] == pytest.approx(9.984, rel=1e-3)


def _infinity():
    lens = CookeTriplet()
    lens.set_aperture("objectNA", 0.1)
    return lens


@pytest.mark.parametrize(
    ("make", "text"),
    [
        (_infinity, "objectNA needs an object at a finite distance"),
        (lambda: _in_water(_na_relay()), "objectNA needs air in object space"),
        (lambda: _na_relay_set(1.5), "below 1"),
        (lambda: _na_relay_set(1.0), "below 1"),
    ],
    ids=["infinity", "water", "1.5", "1"],
)
def test_evaluate_refuses_with_a_code(make, text):
    """Mutation: a ValueError of SystemSpec's, without a code."""
    with pytest.raises(ValueError, match=r"^\[unsupported_system\] ") as info:
        assess.evaluate_result(make(), ["efl_mm"])
    assert text in str(info.value)


def _na_relay_set(value):
    lens = _na_relay()
    lens.set_aperture("objectNA", value)
    return lens


@pytest.mark.parametrize("fno_row", [False, True])
def test_grade_by_an_na_file(fno_row):
    """Mutation: the paraxial_fno warning for an objectNA file."""
    rows = None
    if fno_row:
        rows = [
            {
                "id": "speed",
                "metric": "fno",
                "class": "target",
                "comparator": "le",
                "threshold": 1000.0,
                "sources": [{"section": "s", "quote": "q"}],
            }
        ]
    lens = _na_relay()
    document = _document(
        rows,
        aperture_type="objectNA",
        aperture_value=0.05,
        require_real_glass=False,
    )
    result = assess.grade_result(lens, json.dumps(document).encode(), "c.json")
    assert result["system"]["verdict"] == "pass", result["why"]
    assert result["verdict"] == "pass", result["why"]
    found = [w for w in result["warnings"] if w.startswith("paraxial_fno:")]
    assert len(found) == int(fno_row)


def test_grade_fails_a_wrong_na():
    spec = _na_spec(0.04)
    graded = grade(_na_relay(), Criteria("t", spec, (_row("efl_mm"),), None))
    assert graded.verdict == "fail"


# --- the tools that change the lens ----------------------------------------------------


def _strict(value):
    json.dumps(value, allow_nan=False)
    return value


_FOCUS = [{"type": "thickness", "surface": 7}]


def _session(tmp_path, lens):
    session = DesignSession(tmp_path)
    return session, session._store(lens)["handle"]


def _out_of_focus(value=0.02):
    lens = _relay(image=D + 3.0, full=5.0)
    lens.set_aperture("objectNA", value)
    lens.updater.update_paraxial()
    return lens


def _na(session, handle):
    return float(be.to_numpy(session._get(handle).aperture.value))


def test_optimize_keeps_a_run_on_an_objectNA_lens(tmp_path):
    session, handle = _session(tmp_path, _out_of_focus())
    result = _strict(
        session.optimize(handle, _FOCUS, default_merit={"kind": "spot"}, maxiter=20)
    )
    assert result["verdict"] == "pass", result["why"]
    assert result["merit_after"] < result["merit_before"]
    assert session._get(handle).aperture.ap_type == "objectNA"


def test_ramp_aperture_walks_an_na(tmp_path):
    session, handle = _session(tmp_path, _out_of_focus())
    result = _strict(
        session.ramp_aperture(
            handle, 0.025, _FOCUS, default_merit={"kind": "spot"}, maxiter=20
        )
    )
    assert result["reached_target"] is True, result
    assert _na(session, handle) == pytest.approx(0.025)


def test_save_candidate_grades_an_objectNA_lens(tmp_path):
    session, handle = _session(tmp_path, _na_relay(0.02))
    document = _document(aperture_type="objectNA", aperture_value=0.02)
    (tmp_path / "na.json").write_text(json.dumps(document), encoding="utf-8")
    result = _strict(session.save_candidate(handle, "na", criteria_path="na.json"))
    assert result["verify"]["verdict"] == "pass", result["verify"]["why"]
    assert result["grade"]["verdict"] == "pass", result["grade"]["why"]


def _refused(tmp_path, lens, target, code):
    session, handle = _session(tmp_path, lens)
    with pytest.raises(ValueError, match=rf"^\[{code}\] ") as info:
        session.ramp_aperture(
            handle, target, _FOCUS, default_merit={"kind": "spot"}, maxiter=5
        )
    return str(info.value)


@pytest.mark.parametrize("target", [1.0, 1.2])
def test_a_ramp_to_an_na_of_1_or_more_is_refused(tmp_path, target):
    """Mutation: the target left to the steps."""
    text = _refused(tmp_path, _na_relay(), target, "out_of_range")
    assert "below 1" in text


@pytest.mark.parametrize(
    ("make", "text"),
    [
        (_infinity, "objectNA needs an object at a finite distance"),
        (lambda: _in_water(_na_relay()), "objectNA needs air in object space"),
        (lambda: _na_relay_set(1.5), "below 1"),
        (lambda: _na_relay_set(1.0), "below 1"),
        (lambda: _na_relay_set(0.0), "below 1"),
        (lambda: _na_relay_set(math.nan), "below 1"),
        (lambda: _na_at(0.0), "the object distance is 0 mm; it must be above 0"),
        (lambda: _na_at(-5.0), "the object distance is -5 mm; it must be above 0"),
        (lambda: _one_surface(), "the lens has fewer than two surfaces"),
    ],
    ids=["infinity", "water", "1.5", "1", "0", "nan", "at 0", "behind", "1 surface"],
)
def test_a_ramp_of_an_objectNA_lens_outside_the_scope(tmp_path, make, text):
    assert text in _refused(tmp_path, make(), 0.06, "unsupported_system")


def _na_at(distance):
    lens = _na_relay()
    lens.updater.set_thickness(distance, 0)
    return lens


def _one_surface():
    lens = Optic()
    lens.surfaces.add(index=0, thickness=100.0)
    lens.surfaces.surfaces[0].is_stop = True
    lens.set_aperture("objectNA", 0.05)
    lens.fields.set_type("object_height")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(WL, is_primary=True)
    return lens


def test_a_ramp_refuses_an_objectNA_lens_without_an_object(tmp_path, monkeypatch):
    """Mutation: the distance asked of a lens that has no object."""
    session, handle = _session(tmp_path, _na_relay())
    monkeypatch.setattr(Optic, "object_surface", property(lambda self: None))
    with pytest.raises(ValueError, match=r"^\[unsupported_system\] ") as info:
        session.ramp_aperture(handle, 0.06, _FOCUS, default_merit={"kind": "spot"})
    assert "the lens has no object surface" in str(info.value)


@pytest.mark.parametrize("aperture", ["EPD", "imageFNO", "float_by_stop_size"])
def test_a_ramp_refuses_a_telecentric_lens_of_every_aperture(tmp_path, aperture):
    """Mutation: the flag asked of an objectNA lens alone."""
    lens = _relay()
    lens.set_aperture(aperture, 3.0)
    lens.obj_space_telecentric = True
    text = _refused(tmp_path, lens, 4.0, "unsupported_system")
    assert _TELECENTRIC in text


def test_the_ramp_names_objectNA_in_its_refusal(tmp_path):
    lens = _relay()
    lens.set_aperture("float_by_stop_size", 2.0)
    text = _refused(tmp_path, lens, 3.0, "unsupported_system")
    assert "it needs EPD, imageFNO or objectNA." in text
    assert "set an EPD, imageFNO or objectNA aperture with set_system first" in text


# --- floors in two stages ----------------------------------------------------------


def _made_float_by_stop(lens):
    lens.set_aperture("float_by_stop_size", 2.0)  # traces, but is out of the scope


@pytest.mark.parametrize(
    "leave_scope", [_in_water, _made_float_by_stop], ids=["water", "stop size"]
)
def test_no_firm_stage_for_a_lens_that_cannot_be_checked(
    tmp_path, monkeypatch, leave_scope
):
    """Mutation: the firm stage run after a refused light one.

    ``optimize`` refuses a start outside the scope, so the lens leaves it as
    the run begins.
    """
    session, handle = _session(tmp_path, _out_of_focus())
    before = session._get(handle)
    real, ran = ses.optimize_and_verify, []

    def run(*args, **kwargs):
        if not ran:
            leave_scope(args[1])
        ran.append(real(*args, **kwargs))
        if len(ran) == 1:
            return ran[0]
        # a firm stage that fails on another ground
        return replace(ran[-1], verdict="fail", why="the merit got worse; restored")

    monkeypatch.setattr(ses, "optimize_and_verify", run)
    result = _strict(
        session.optimize(
            handle,
            _FOCUS,
            floors={"min_center_glass": 1.0},
            default_merit={"kind": "spot", "rings": 2},
            maxiter=40,
        )
    )
    assert len(ran) == 1
    assert result["verdict"] == "refused", result["why"]
    assert result["why"] == ran[0].why
    assert "outside the supported scope" in result["why"]
    assert [stage["floors"] for stage in result["stages"]] == ["light"]
    assert not any(w.startswith("floors_light") for w in result["warnings"])
    assert session._get(handle) is before


_BLUE_UM = 0.4861
_BENDING = [
    {"type": "radius", "surface": 1},
    {"type": "radius", "surface": 7},
    *_FOCUS,
]


class _Rows:
    def __init__(self):
        self.blocks = []

    def add_residual_block(self, block):
        self.blocks.append(block)


def _color_of(problem):
    return [b for b in problem.residual_blocks if isinstance(b, LateralColorBlock)]


def _weights_made_for(lens):
    """The color row weights this lens would get on its own."""
    rows = _Rows()
    ses._color_rows(rows, lens, {"kind": "wavefront", "weight": 1.0})
    return [block.weight for block in rows.blocks]


def _image_merit(lens, color_rows):
    """The wavefront merit of a lens with the given color rows, without floors."""
    problem = OptimizationProblem(batching=False)
    problem.add_default_merit(lens, kind="wavefront", rings=2)
    for row in color_rows:
        problem.add_residual_block(LateralColorBlock(lens, *row[:4], weight=row[4]))
    return _number(problem.sum_squared())


@pytest.mark.parametrize(
    "make",
    [_out_of_focus, lambda: _relay(image=D + 3.0, full=5.0)],
    ids=["objectNA", "finite object"],
)
def test_both_stages_of_a_near_lens_read_one_color_scale(tmp_path, monkeypatch, make):
    """Mutation: the firm stage makes its own color rows."""
    lens = make()
    lens.wavelengths.add(_BLUE_UM)
    start = copy.deepcopy(lens)
    session, handle = _session(tmp_path, lens)
    real, builds = DesignSession._build_optimize, []

    def build(self, *args, **kwargs):
        made = real(self, *args, **kwargs)
        rows = [b.weight for b in _color_of(made.problem)]
        builds.append((made, rows, _weights_made_for(copy.deepcopy(made.lens))))
        return made

    monkeypatch.setattr(DesignSession, "_build_optimize", build)
    result = _strict(
        session.optimize(
            handle,
            _BENDING,
            floors={"min_center_glass": 1.0},
            default_merit={"kind": "wavefront", "rings": 2},
            maxiter=200,  # enough for a second pass on both lenses
        )
    )
    assert result["verdict"] == "pass", result["why"]
    kept = [stage["kept"] for stage in result["stages"]]
    assert kept[:2] == [True, True] and len(kept) == 4
    (light, light_rows, _), (_, firm_rows, firm_own), *again = builds
    # the second pass, light and firm, holds the rows of the first
    assert [rows for _, rows, _ in again] == [light_rows, light_rows]
    # per field off the axis: one color beside the primary, one axis
    expected = 250.0 / (working_fno(copy.deepcopy(start)) * _BLUE_UM)
    assert light_rows
    assert light_rows == pytest.approx([expected] * len(light_rows))
    assert firm_rows == light_rows
    # the light stage changed the working F/#, so rows made again would differ
    assert firm_own != pytest.approx(light_rows, rel=1e-6)
    stored = session._get(handle)
    for name, judged in (("quality_before", start), ("quality_after", stored)):
        merit = _image_merit(copy.deepcopy(judged), light.color_rows)
        assert result[name] == pytest.approx(merit, rel=1e-6), name
