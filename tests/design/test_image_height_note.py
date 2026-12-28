"""The ``image_height`` warning: fields by real image height that land elsewhere.

With real ray aiming, Optiland 0.7.1 finds the object field of a real image
height with the chief ray through the paraxial pupil, so that the traced chief ray
can land at another height. The mutations each test catches are named in it.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pytest

from optiland.optic import Optic
from optiland.samples.objectives import (
    CookeTriplet,
    ProjectionLens120FOV,
    WideAngle100FOV,
    WideAngle170FOV,
)

pytestmark = pytest.mark.usefixtures("numpy_entry")

from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.design.verify import trace_beams, verify_system  # noqa: E402

PROJECTION_MM = (0.0, 0.83832, 1.0479, 0.73353)


def _by_height(make, heights, aiming="robust"):
    """A sample lens with its fields by real image height; a height can be (x, y)."""
    lens = make()
    lens.fields.set_type("real_image_height")
    lens.fields.fields.clear()
    for height in heights:
        x, y = height if isinstance(height, tuple) else (0.0, height)
        lens.fields.add(y=y, x=x)
    lens.ray_tracer.set_aiming(aiming)
    return lens


def _said(warnings):
    return [w for w in warnings if w.startswith("image_height:")]


def _asked_reached(text):
    found = re.search(r"asked (\S+) mm, reached (\S+) mm", text)
    return float(found[1]), float(found[2])


def _count_traces(monkeypatch):
    """Count the calls of the two public traces of every lens."""
    calls = []
    for name in ("trace", "trace_generic"):
        real = getattr(Optic, name)

        def spy(self, *args, _name=name, _real=real, **kwargs):
            calls.append(_name)
            return _real(self, *args, **kwargs)

        monkeypatch.setattr(Optic, name, spy)
    return calls


def _land(monkeypatch, xs, ys):
    """Let the chief rays of the fields land at these points."""

    def stub(self, *args, **kwargs):
        return SimpleNamespace(x=np.array(xs, float), y=np.array(ys, float))

    monkeypatch.setattr(Optic, "trace_generic", stub)


# --- real lenses ----------------------------------------------------------------


def test_the_worst_field_of_a_wide_lens_is_said():
    """Also the alarm for the next Optiland release: with Optiland's pull request
    #1465 in the pin the miss is 0 and this test goes red. The warning and its
    tests can then go.

    Mutations: the first field over its bound taken; the last field taken.
    """
    report = verify_system(_by_height(ProjectionLens120FOV, PROJECTION_MM))
    assert report.verdict == "pass", report.why
    (text,) = _said(report.warnings)
    asked, reached = _asked_reached(text)
    assert asked == 1.048
    assert reached == pytest.approx(0.8169, abs=1e-3)
    assert "(22 % off)" in text
    assert text.startswith(
        "image_height: with real ray aiming, fields by real image height land at "
        "other heights than asked here. The worst: asked 1.048 mm, reached "
    )
    assert text.endswith(
        "What the rays say about this lens is for the heights reached. Fields by "
        "angle, or by object height for a near object, do not have this; a criteria "
        "file must then name the same field type. Tell the user."
    )


def test_negative_heights_keep_their_sign():
    """Mutation: the absolute value of y."""
    lens = _by_height(ProjectionLens120FOV, [-y for y in PROJECTION_MM])
    (text,) = _said(verify_system(lens).warnings)
    asked, reached = _asked_reached(text)
    assert asked == -1.048
    assert reached == pytest.approx(-0.817, abs=1e-3)


def test_a_miss_of_a_few_percent_is_said():
    """Mutation: a relative bound of 10 %."""
    lens = _by_height(WideAngle170FOV, (0.0, 0.12314))
    (text,) = _said(verify_system(lens).warnings)
    assert "(4.2 % off)" in text


def test_an_ordinary_lens_has_no_warning():
    """Mutation: both parts of the bound divided by 100."""
    report = verify_system(_by_height(CookeTriplet, (0.0, 18.14)))
    assert report.verdict == "pass", report.why
    assert _said(report.warnings) == []


def test_the_advice_holds_fields_by_angle_land_where_asked():
    """It checks what the text advises; no mutation."""
    lens = ProjectionLens120FOV()
    lens.ray_tracer.set_aiming("robust")
    assert float(np.ravel(lens.fields.max_field)[0]) == 60.0
    ray = lens.trace_generic(0.0, 1.0, 0.0, 0.0, lens.primary_wavelength)
    assert float(np.ravel(ray.y)[0]) == pytest.approx(1.0479, abs=1e-3)
    assert _said(verify_system(lens).warnings) == []


# --- lenses it does not ask -----------------------------------------------------


def _paraxial():
    return _by_height(ProjectionLens120FOV, PROJECTION_MM, aiming="paraxial")


def _by_angle():
    lens = CookeTriplet()
    lens.ray_tracer.set_aiming("robust")
    return lens


def _by_paraxial_height():
    lens = CookeTriplet()
    lens.fields.set_type("paraxial_image_height")
    lens.ray_tracer.set_aiming("robust")
    return lens


def _by_object_height():
    lens = CookeTriplet()
    lens.updater.set_thickness(200.0, 0)
    lens.fields.set_type("object_height")
    lens.ray_tracer.set_aiming("robust")
    return lens


@pytest.mark.parametrize(
    "make", [_paraxial, _by_angle, _by_paraxial_height, _by_object_height]
)
def test_other_lenses_are_not_traced_by_the_note(monkeypatch, make):
    """Mutations: the aiming mode not asked; only AngleField left out."""
    lens = make()
    calls = _count_traces(monkeypatch)
    assert design_verify._height_note(lens) is None
    assert calls == []
    assert _said(verify_system(lens).warnings) == []


def test_fields_all_zero_are_not_traced(monkeypatch):
    """Mutation: the largest height not asked first."""
    lens = _by_height(CookeTriplet, (0.0, -0.0))
    calls = _count_traces(monkeypatch)
    assert design_verify._height_note(lens) is None
    assert calls == []


def test_heights_that_would_underflow_are_not_traced(monkeypatch):
    """Mutation: the largest height compared with 0 only."""
    lens = _by_height(CookeTriplet, (0.0, 1e-200))
    calls = _count_traces(monkeypatch)
    assert design_verify._height_note(lens) is None
    assert calls == []


def test_a_skew_field_of_a_real_lens_has_no_warning():
    """Mutation: Hx 0 for every field."""
    lens = _by_height(CookeTriplet, (0.0, (8.0, 10.0)))
    assert design_verify._height_note(lens) is None


def test_iterative_aiming_is_asked_too(monkeypatch):
    """Mutation: only robust aiming asked."""
    lens = _by_height(ProjectionLens120FOV, PROJECTION_MM, aiming="iterative")
    calls = _count_traces(monkeypatch)
    design_verify._height_note(lens)
    assert calls == ["trace_generic"]


def test_a_lens_that_does_not_trace_is_not_asked(monkeypatch):
    """Mutation: the failed traces not asked before the note."""
    asked = []
    real = design_verify._height_note
    monkeypatch.setattr(
        design_verify, "_height_note", lambda lens: asked.append(1) or real(lens)
    )
    beams = trace_beams(_by_height(WideAngle100FOV, (0.0, 0.53)))
    assert beams.failures
    assert beams.height_note is None
    assert asked == []


# --- the bound and the text, with stubbed landings ------------------------------


def test_a_field_near_the_axis_has_an_absolute_bound(monkeypatch):
    """Mutation: no absolute part of the bound."""
    lens = _by_height(CookeTriplet, (0.0, 0.1, 10.0))
    _land(monkeypatch, [0.0, 0.0, 0.0], [0.0, 0.103, 10.0])
    assert design_verify._height_note(lens) is None


def test_the_field_on_the_axis_is_asked_and_has_no_percent(monkeypatch):
    """Mutations: the field on the axis left out; -0.0 written as it is."""
    lens = _by_height(CookeTriplet, (-0.0, 7.0, 10.0))
    _land(monkeypatch, [0.0, 0.0, 0.0], [0.1, 7.0, 10.0])
    text = design_verify._height_note(lens)
    assert "asked 0 mm, reached 0.1 mm (0.1 mm off). What the rays" in text
    assert "%" not in text


def test_a_skew_field_is_written_with_x_and_y(monkeypatch):
    """Mutation: y only."""
    lens = _by_height(CookeTriplet, (0.0, (3.0, 4.0)))
    _land(monkeypatch, [0.0, 3.5], [0.0, 4.0])
    text = design_verify._height_note(lens)
    assert "asked (3, 4) mm, reached (3.5, 4) mm (10 % off)" in text


def test_a_ray_that_lands_beside_the_meridian_is_written_with_x_and_y(monkeypatch):
    """Mutation: only the wanted x asked."""
    lens = _by_height(CookeTriplet, (0.0, 10.0))
    _land(monkeypatch, [0.0, 0.5], [0.0, 10.0])
    text = design_verify._height_note(lens)
    assert "asked (0, 10) mm, reached (0.5, 10) mm (5 % off)" in text


def test_a_skew_field_with_a_negative_x_is_written_with_x_and_y(monkeypatch):
    """Mutation: no absolute value of x in the skew test."""
    lens = _by_height(CookeTriplet, (0.0, (-3.0, 4.0)))
    _land(monkeypatch, [0.0, -3.5], [0.0, 4.0])
    text = design_verify._height_note(lens)
    assert "asked (-3, 4) mm, reached (-3.5, 4) mm (10 % off)" in text


def test_a_percent_from_100_on_is_written_in_full(monkeypatch):
    """Mutation: two significant digits for every percent."""
    lens = _by_height(CookeTriplet, (0.0, 10.0))
    _land(monkeypatch, [0.0, 0.0], [0.0, 25.0])
    assert "(150 % off)" in design_verify._height_note(lens)


def test_a_miss_of_one_percent_is_said(monkeypatch):
    """Mutation: a relative bound of 3 %."""
    lens = _by_height(CookeTriplet, (0.0, 10.0))
    _land(monkeypatch, [0.0, 0.0], [0.0, 10.1])
    assert "(1 % off)" in design_verify._height_note(lens)


def test_another_number_of_rays_is_a_warning(monkeypatch):
    """Mutation: fields and rays paired outside the try."""
    lens = _by_height(CookeTriplet, (0.0, 7.0, 10.0))
    _land(monkeypatch, [0.0], [0.0])
    assert "could not be checked (ValueError" in design_verify._height_note(lens)


def test_the_worst_field_is_ranked_against_its_bound(monkeypatch):
    """Mutation: the fields ranked by their miss."""
    lens = _by_height(CookeTriplet, (0.0, 2.0, 10.0))
    _land(monkeypatch, [0.0, 0.0, 0.0], [0.0, 2.2, 10.5])
    text = design_verify._height_note(lens)
    assert "asked 2 mm, reached 2.2 mm (10 % off)" in text


def test_a_ray_that_does_not_come_through_does_not_end_the_search(monkeypatch):
    """Mutation: a height that is not finite ends the search."""
    lens = _by_height(CookeTriplet, (0.0, 7.0, 10.0))
    _land(monkeypatch, [0.0, 0.0, 0.0], [0.0, np.nan, 9.0])
    text = design_verify._height_note(lens)
    assert "asked 10 mm, reached 9 mm (10 % off)" in text


def test_fields_that_could_not_be_checked_are_said(monkeypatch):
    """Mutation: heights not asked whether they are finite."""
    lens = _by_height(CookeTriplet, (0.0, 7.0, 10.0))
    _land(monkeypatch, [0.0, 0.0, 0.0], [0.0, np.nan, 10.0])
    assert design_verify._height_note(lens) == (
        "image_height: the height of 1 of 3 fields could not be checked: its chief "
        "ray does not come through. Tell the user."
    )
    _land(monkeypatch, [0.0, 0.0, 0.0], [np.inf, np.nan, 10.0])
    assert design_verify._height_note(lens) == (
        "image_height: the heights of 2 of 3 fields could not be checked: their "
        "chief ray does not come through. Tell the user."
    )


def test_a_trace_that_raises_is_a_warning(monkeypatch):
    """Mutation: the exception let through."""
    lens = _by_height(CookeTriplet, (0.0, 12.0, 18.14))
    without = verify_system(lens)
    real = Optic.trace_generic

    def raises(self, Hx, Hy, Px, Py, wavelength):
        # the note's call: one chief ray per field
        if np.size(Px) == 3 and not np.any(Px):
            raise RuntimeError("x" * 200)
        return real(self, Hx=Hx, Hy=Hy, Px=Px, Py=Py, wavelength=wavelength)

    monkeypatch.setattr(Optic, "trace_generic", raises)
    report = verify_system(lens)
    assert (report.verdict, report.checks) == (without.verdict, without.checks)
    assert _said(report.warnings) == [
        "image_height: the heights the fields reach could not be checked "
        f"(RuntimeError: {'x' * 120}). Tell the user."
    ]


# --- how often it traces --------------------------------------------------------


def test_one_trace_for_all_fields(monkeypatch):
    """Mutations: one call per field; one per wavelength."""
    lens = _by_height(CookeTriplet, (0.0, 5.0, 10.0, 15.0, 18.14))
    assert len(lens.wavelengths.get_wavelengths()) == 3
    calls = _count_traces(monkeypatch)
    assert design_verify._height_note(lens) is None
    assert calls == ["trace_generic"]


def test_the_beams_carry_the_warning(monkeypatch):
    """Mutation: the warning not kept in Beams."""
    lens = _by_height(ProjectionLens120FOV, PROJECTION_MM)
    beams = trace_beams(lens)
    calls = _count_traces(monkeypatch)
    (text,) = _said(verify_system(lens, beams=beams).warnings)
    assert text == beams.height_note
    # ``trace`` is called by Optiland's ``check_system``
    assert "trace_generic" not in calls
