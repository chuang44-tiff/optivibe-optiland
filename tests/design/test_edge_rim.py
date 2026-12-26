"""A glass edge where one hollow face ends before the other's beam.

Each case is one element; the semi-diameters are handed to ``verify_system``
through ``at_least``, far above what the lens's own small beam needs. The
mutations each test catches are named in it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import optiland.backend as be
from optiland.optic import Optic

pytestmark = pytest.mark.usefixtures("numpy_entry")

from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.design.verify import verify_system  # noqa: E402

CHECK = "edge_thickness_s1"


def _element(front, back, thickness):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=np.inf)
    lens.surfaces.add(
        index=1,
        radius=front,
        thickness=thickness,
        material="N-BK7",
        is_stop=True,
    )
    lens.surfaces.add(index=2, radius=back, thickness=30.0)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 1.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.fields.add(y=1.0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _sag(radius, height):
    """Sag of a sphere, positive towards +z."""
    if not math.isfinite(radius):
        return 0.0
    return math.copysign(abs(radius) - math.sqrt(radius**2 - height**2), radius)


def _check(report):
    (check,) = [c for c in report.checks if c.name == CHECK]
    return check


def _rim_warnings(report):
    return [w for w in report.warnings if w.startswith("edge_rim:")]


def _judge(front, back, thickness, sizes):
    lens = _element(front, back, thickness)
    return verify_system(lens, at_least=dict(zip((1, 2), sizes, strict=True)))


def test_a_hollow_back_without_a_sag_passes_with_a_flat_rim(monkeypatch):
    """Mutations: no rim; the warning after real_aiming; only T(h) read."""
    big, own = 20.57, 17.06
    monkeypatch.setattr(
        design_verify,
        "_aimed_radii",
        lambda *args: ({}, False, "real_aiming: a made-up reason."),
    )
    report = _judge(50.0, 18.0, 2.0, (big, own))
    at_own = 2.0 + _sag(18.0, own) - _sag(50.0, own)
    at_big = 2.0 + _sag(18.0, own) - _sag(50.0, big)
    edge = min(at_own, at_big)
    assert at_big < at_own
    check = _check(report)
    assert check.verdict == "pass"
    assert check.why == f"edge thickness {edge:.4f} mm with a flat rim on surface 2"
    assert _rim_warnings(report) == [
        "edge_rim: the element at surface 1 is judged with a flat rim: surface 2 "
        f"(radius 18.00 mm) ends before the {big:.2f} mm of surface 1; its own beam "
        f"needs {own:.2f} mm. Edge with the rim {edge:.2f} mm. Tell the user."
    ]
    assert report.warnings.index(_rim_warnings(report)[0]) < report.warnings.index(
        "real_aiming: a made-up reason."
    )
    assert report.warnings[-1].startswith("real_aiming:")


def test_a_hollow_back_with_a_rim_that_is_too_thin_fails():
    report = _judge(21.0, 19.0, 1.0, (20.57, 12.0))
    edge = 1.0 + _sag(19.0, 12.0) - _sag(21.0, 20.57)
    assert edge < 0
    check = _check(report)
    assert check.verdict == "fail"
    assert check.why == (
        f"edge thickness {edge:.4f} mm <= 0 with a flat rim on surface 2"
    )
    assert _rim_warnings(report) == []


def test_a_hollow_front_is_the_same_with_the_signs_exchanged():
    """Mutation: the hollow test reads one sign for both faces."""
    big, own = 20.57, 17.06
    report = _judge(-18.0, -50.0, 2.0, (own, big))
    at_own = 2.0 + _sag(-50.0, own) - _sag(-18.0, own)
    at_big = 2.0 + _sag(-50.0, big) - _sag(-18.0, own)
    edge = min(at_own, at_big)
    assert edge > 0
    assert _check(report).why == (
        f"edge thickness {edge:.4f} mm with a flat rim on surface 1"
    )
    (warning,) = _rim_warnings(report)
    assert "surface 1 (radius 18.00 mm) ends before the 20.57 mm of surface 2" in (
        warning
    )

    thin = _judge(-19.0, -21.0, 1.0, (12.0, big))
    assert _check(thin).verdict == "fail"
    assert "<= 0 with a flat rim on surface 1" in _check(thin).why


def test_a_bulging_face_takes_no_rim():
    """Mutation: the hollow test left out (R -20.0 would show about +8 mm)."""
    finite = _judge(np.inf, -20.6, 12.0, (20.57, 12.0))
    assert _check(finite).verdict == "fail"
    assert "<= 0 at semi-diameter 20.570 mm" in _check(finite).why

    ends = _judge(np.inf, -20.0, 12.0, (20.57, 12.0))
    assert _check(ends).verdict == "fail"
    assert _check(ends).why == (
        "edge thickness of the element at surface 1 is not finite: the beam is "
        "larger than the radius of surface 2 allows"
    )
    assert _rim_warnings(ends) == []


def test_a_face_without_a_sag_at_its_own_size_takes_no_rim():
    """Mutation: the sign of the radius read in place of the sag at h."""
    report = _judge(50.0, 18.0, 2.0, (20.57, 19.0))
    check = _check(report)
    assert check.verdict == "fail"
    assert check.why.endswith(
        "not finite: the beam is larger than the radius of surface 2 allows"
    )


@pytest.mark.parametrize("value", [np.nan, -np.inf], ids=["nan", "minus_inf"])
def test_the_other_face_without_a_value_at_h_fails(monkeypatch, value):
    """Mutation: the smaller thickness taken before the finite test (only the
    -inf sag catches it: the edge at the own size is then +inf).
    """
    own = 17.06
    lens = _element(50.0, 18.0, 2.0)
    front = lens.surfaces[1].geometry
    real = front.sag
    monkeypatch.setattr(
        front,
        "sag",
        lambda x=0, y=0: be.array(value) if y == own else real(x, y),
    )
    checks, warnings = design_verify._thickness_checks(
        lens, [1], {1: 20.57, 2: own}
    )
    assert [c.verdict for c in checks] == ["fail"]
    assert checks[0].why == (
        "edge thickness of the element at surface 1 is not finite (sag NaN)"
    )
    assert warnings == []


def test_a_raising_sag_at_the_rim_fails(monkeypatch):
    own = 17.06
    lens = _element(50.0, 18.0, 2.0)
    front = lens.surfaces[1].geometry
    real = front.sag

    def sag(x=0, y=0):
        if y == own:
            raise ValueError("no sag")
        return real(x, y)

    monkeypatch.setattr(front, "sag", sag)
    checks, _ = design_verify._thickness_checks(lens, [1], {1: 20.57, 2: own})
    assert [c.verdict for c in checks] == ["fail"]
    assert checks[0].why == f"sag at height {own:.3f} mm raised ValueError: no sag"


def test_an_edge_that_is_finite_at_the_common_height_is_judged_as_today():
    """Mutation: a rim for every element (-11.9 mm here)."""
    report = _judge(21.0, 20.6, 1.0, (20.57, 12.0))
    edge = 1.0 + _sag(20.6, 20.57) - _sag(21.0, 20.57)
    assert edge == pytest.approx(3.72, abs=0.01)
    check = _check(report)
    assert check.verdict == "pass"
    assert check.why == f"edge thickness {edge:.4f} mm at semi-diameter 20.570 mm"
    assert _rim_warnings(report) == []


def test_the_thinner_place_can_be_at_the_short_face_s_own_size():
    """Mutation: only T(H) read."""
    big, own = 20.57, 17.06
    report = _judge(-50.0, 18.0, 2.0, (big, own))
    at_own = 2.0 + _sag(18.0, own) - _sag(-50.0, own)
    at_big = 2.0 + _sag(18.0, own) - _sag(-50.0, big)
    assert at_own < at_big
    assert _check(report).why == (
        f"edge thickness {at_own:.4f} mm with a flat rim on surface 2"
    )


def test_a_geometry_without_a_finite_radius_loses_the_bracket(monkeypatch):
    lens = _element(np.inf, np.inf, 2.0)
    back = lens.surfaces[2].geometry
    monkeypatch.setattr(
        back,
        "sag",
        lambda x=0, y=0: be.array(3.0 if y <= 12.0 else np.nan),
    )
    checks, warnings = design_verify._thickness_checks(
        lens, [1], {1: 20.0, 2: 12.0}
    )
    assert [c.verdict for c in checks] == ["pass"]
    assert warnings == [
        "edge_rim: the element at surface 1 is judged with a flat rim: surface 2 "
        "ends before the 20.00 mm of surface 1; its own beam needs 12.00 mm. Edge "
        "with the rim 5.00 mm. Tell the user."
    ]


def test_a_bulging_front_face_takes_no_rim():
    """Mutation: the hollow test asks nothing of a front face."""
    report = _judge(20.0, np.inf, 12.0, (12.0, 20.57))
    check = _check(report)
    assert check.verdict == "fail"
    assert check.why.endswith(
        "not finite: the beam is larger than the radius of surface 1 allows"
    )
    assert _rim_warnings(report) == []


def test_a_hollow_front_can_be_thinnest_at_its_own_size():
    """Mutation: only T(H) read behind a hollow front."""
    big, own = 20.57, 17.06
    report = _judge(-18.0, 50.0, 2.0, (own, big))
    at_own = 2.0 + _sag(50.0, own) - _sag(-18.0, own)
    at_big = 2.0 + _sag(50.0, big) - _sag(-18.0, own)
    assert at_own < at_big
    assert _check(report).why == (
        f"edge thickness {at_own:.4f} mm with a flat rim on surface 1"
    )


class _NoRadius:
    """A geometry that has a sag up to 12 mm and no radius attribute."""

    def sag(self, x=0, y=0):
        return be.array(3.0 if y <= 12.0 else np.nan)


def test_a_geometry_without_a_radius_attribute_loses_the_bracket():
    """Mutation: the radius read without getattr's default."""
    lens = _element(np.inf, np.inf, 2.0)
    lens.surfaces[2].geometry = _NoRadius()
    checks, warnings = design_verify._thickness_checks(
        lens, [1], {1: 20.0, 2: 12.0}
    )
    assert [c.verdict for c in checks] == ["pass"]
    assert warnings == [
        "edge_rim: the element at surface 1 is judged with a flat rim: surface 2 "
        "ends before the 20.00 mm of surface 1; its own beam needs 12.00 mm. Edge "
        "with the rim 5.00 mm. Tell the user."
    ]


# --- element_edge: the same edge as a number ----------------------------------


def _edge(front, back, thickness, sizes):
    lens = _element(front, back, thickness)
    return design_verify.element_edge(lens, 1, dict(zip((1, 2), sizes, strict=True)))


@pytest.mark.parametrize(
    ("front", "back", "thickness", "sizes", "short"),
    [
        (50.0, 18.0, 2.0, (20.57, 17.06), 2),
        (-18.0, -50.0, 2.0, (17.06, 20.57), 1),
        (21.0, 20.6, 1.0, (20.57, 12.0), None),
    ],
    ids=["hollow_back", "hollow_front", "no_rim"],
)
def test_element_edge_is_the_number_of_verify_system(
    front, back, thickness, sizes, short
):
    """Mutations: no rim; the size of the front surface alone; the face lost."""
    edge, face = _edge(front, back, thickness, sizes)
    assert face == short
    where = "at semi-diameter 20.570 mm"
    if short is not None:
        where = f"with a flat rim on surface {short}"
    report = _judge(front, back, thickness, sizes)
    assert _check(report).why == f"edge thickness {edge:.4f} mm {where}"


def test_element_edge_names_the_face_where_no_rim_is_possible():
    """Mutation: the face given only with an edge."""
    assert _edge(np.inf, -20.0, 12.0, (20.57, 12.0)) == (None, 2)


def test_element_edge_of_two_short_faces_is_nan():
    """Mutation: a rim on one of two faces without a sag."""
    edge, face = _edge(20.0, -20.0, 2.0, (25.0, 25.0))
    assert math.isnan(edge) and face is None
