"""The shape of an element at a mounting rim, and the edges read there.

Each lens is small and built here; the semi-diameters are handed to
``verify_system`` through ``at_least``, far above what the lens's own narrow
beam needs, so every expected number follows from the circle's formula. The
mutations each test catches are named in it.
"""

from __future__ import annotations

import dataclasses
import math
from types import MappingProxyType

import numpy as np
import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.samples.telescopes import HubbleTelescope

pytestmark = pytest.mark.usefixtures("numpy_entry")

from optivibe_optiland.design.criteria import (  # noqa: E402
    Criterion,
    Source,
    SystemSpec,
)
from optivibe_optiland.design.metrics import measure  # noqa: E402
from optivibe_optiland.design.verify import (  # noqa: E402
    Rim,
    rim_shape,
    scope_refusal,
    shape_edge,
    trace_beams,
    verify_system,
)

INF = math.inf
NO_MIRRORS = "a rim is for lenses without mirrors; take the rim off"


def G(radius, thickness):
    """A glass after a surface."""
    return (radius, thickness, IdealMaterial(1.5))


def A(radius, thickness):
    """Air after a surface."""
    return (radius, thickness, None)


def _lens(*rows, stop=1, epd=1.0, fields=(0.0, 1.0)):
    """Surfaces 1 to n from ``rows``, then 30 mm of air to the image."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=np.inf)
    for index, (radius, thickness, material) in enumerate(rows, start=1):
        kwargs = {} if material is None else {"material": material}
        lens.surfaces.add(
            index=index,
            radius=radius,
            thickness=thickness,
            is_stop=index == stop,
            **kwargs,
        )
    lens.surfaces.add(index=len(rows) + 1)
    lens.set_aperture("EPD", epd)
    lens.fields.set_type("angle")
    for y in fields:
        lens.fields.add(y=y)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _sag(radius, height):
    """Sag of a sphere, positive towards +z."""
    if not math.isfinite(radius):
        return 0.0
    return math.copysign(abs(radius) - math.sqrt(radius**2 - height**2), radius)


def _judge(lens, sizes, rim):
    report = verify_system(lens, at_least=sizes, rim=rim)
    assert "trace" in [c.name for c in report.checks], report.why
    return report


def _check(report, name):
    (check,) = [c for c in report.checks if c.name == name]
    return check


def _glass(report, surface):
    (edge,) = [e for e in report.glass_edges if e.surface == surface]
    return edge


HALF = Rim(margin_mm=0.5)


# --- Rim.size -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("rim", "beam", "size"),
    [
        (Rim(), 3.0, 3.0),
        (Rim(margin_mm=0.5), 3.0, 3.5),
        (Rim(ratio=0.9), 9.0, 10.0),
        # caught: min for max, both added
        (Rim(margin_mm=0.5, ratio=0.9), 2.7, 3.2),
        (Rim(margin_mm=0.5, ratio=0.9), 9.0, 10.0),
    ],
    ids=["none", "margin", "ratio", "margin_larger", "ratio_larger"],
)
def test_size_is_the_larger_of_beam_and_margin_and_beam_over_ratio(rim, beam, size):
    assert rim.size(beam) == pytest.approx(size)


# --- the edge of a glass ------------------------------------------------------

# name: front, back, thickness, beams, sizes of the glass, the two cuts
_GLASSES = {
    # caught: a convex face cut at its beam
    "two_convex": (20.0, -20.0, 8.0, (5.0, 4.0), 5.5, (5.5, 5.5)),
    # caught: hollow curved to H
    "hollow_front": (-20.0, -15.0, 5.0, (3.0, 6.0), 6.5, (3.5, 6.5)),
    "hollow_back": (15.0, 12.0, 5.0, (6.0, 3.0), 6.5, (6.5, 3.5)),
    # caught: the smallest taken at H only, the rim told as the place
    "two_hollow": (-20.0, 20.0, 5.0, (3.0, 6.0), 6.5, (3.5, 6.5)),
    "plate": (INF, INF, 5.0, (3.0, 4.0), 4.5, (4.5, 4.5)),
    # caught: a flat back face taken as hollow and cut at its beam
    "plate_back_smaller": (INF, INF, 5.0, (4.0, 3.0), 4.5, (4.5, 4.5)),
    # caught: the back face's cut left out of the heights
    "two_hollow_back_smaller": (-20.0, 20.0, 5.0, (6.0, 3.0), 6.5, (6.5, 3.5)),
}


def _expected(front, back, thickness, size, cuts):
    heights = sorted({*cuts, size})
    values = [
        thickness + _sag(back, min(h, cuts[1])) - _sag(front, min(h, cuts[0]))
        for h in heights
    ]
    return min(zip(values, heights, strict=True))


@pytest.mark.parametrize("name", list(_GLASSES))
def test_a_glass_is_read_at_its_cuts_and_its_size(name):
    front, back, thickness, beams, size, cuts = _GLASSES[name]
    lens = _lens(G(front, thickness), A(back, 30.0))
    sizes = {1: beams[0], 2: beams[1]}

    shape = rim_shape(lens, sizes, HALF)
    assert dict(shape.sizes) == {1: size}
    assert dict(shape.cuts) == {1: cuts[0], 2: cuts[1]}

    report = _judge(lens, sizes, HALF)
    value, height = _expected(front, back, thickness, size, cuts)
    assert _glass(report, 1).edge_mm == pytest.approx(value)
    check = _check(report, "edge_thickness_s1")
    assert check.verdict == "pass"
    assert (
        check.why
        == f"edge thickness {value:.4f} mm at {height:.3f} mm, rim {size:.3f} mm"
    )


def test_two_hollow_faces_are_thinnest_at_the_smaller_cut():
    front, back, thickness, beams, size, cuts = _GLASSES["two_hollow"]
    report = _judge(_lens(G(front, thickness), A(back, 30.0)), {1: 3.0, 2: 6.0}, HALF)
    assert "at 3.500 mm, rim 6.500 mm" in _check(report, "edge_thickness_s1").why


def test_a_failing_glass_edge_says_the_height_the_rim_and_the_surfaces():
    lens = _lens(G(20.0, 0.5), A(-20.0, 30.0))
    report = _judge(lens, {1: 5.0, 2: 5.0}, HALF)
    value = 0.5 + _sag(-20.0, 5.5) - _sag(20.0, 5.5)
    check = _check(report, "edge_thickness_s1")
    assert value < 0
    assert check.verdict == "fail"
    assert check.why == (
        f"edge thickness {value:.4f} mm <= 0 at 5.500 mm, rim 5.500 mm "
        "(centre 0.5000 mm, surfaces 1-2)"
    )


def test_a_cemented_doublet_keeps_a_size_each_and_shares_the_smaller():
    """Caught: the shared face at the larger size; one size for every element."""
    lens = _lens(G(30.0, 4.0), G(-25.0, 3.0), A(-40.0, 30.0))
    sizes = {1: 3.0, 2: 4.0, 3: 6.0}
    shape = rim_shape(lens, sizes, HALF)
    assert dict(shape.sizes) == {1: 4.5, 2: 6.5}
    assert dict(shape.cuts) == {1: 4.5, 2: 4.5, 3: 6.5}

    report = _judge(lens, sizes, HALF)
    first = 4.0 + _sag(-25.0, 4.5) - _sag(30.0, 4.5)
    second = min(3.0 + _sag(-40.0, h) - _sag(-25.0, min(h, 4.5)) for h in (4.5, 6.5))
    assert _glass(report, 1).edge_mm == pytest.approx(first)
    assert _glass(report, 2).edge_mm == pytest.approx(second)


def test_a_shared_face_is_not_cut_at_its_own_beam():
    """Caught: the rim of the shared face's beam, smaller than both glasses'."""
    lens = _lens(G(30.0, 4.0), G(-25.0, 3.0), A(-40.0, 30.0))
    shape = rim_shape(lens, {1: 6.0, 2: 3.0, 3: 6.0}, HALF)
    assert dict(shape.sizes) == {1: 6.5, 2: 6.5}
    assert shape.cuts[2] == 6.5


def test_the_middle_glass_of_a_triplet_has_two_shared_faces():
    lens = _lens(G(40.0, 3.0), G(-30.0, 3.0), G(35.0, 3.0), A(-50.0, 30.0))
    sizes = {1: 3.0, 2: 3.0, 3: 4.0, 4: 6.0}
    shape = rim_shape(lens, sizes, HALF)
    assert dict(shape.sizes) == {1: 3.5, 2: 4.5, 3: 6.5}
    assert dict(shape.cuts) == {1: 3.5, 2: 3.5, 3: 4.5, 4: 6.5}
    value = min(
        3.0 + _sag(35.0, min(h, 4.5)) - _sag(-30.0, min(h, 3.5)) for h in (3.5, 4.5)
    )
    assert _glass(_judge(lens, sizes, HALF), 2).edge_mm == pytest.approx(value)


def test_a_stop_on_a_glass_is_a_face_and_a_dummy_has_no_cut():
    lens = _lens(A(INF, 2.0), G(20.0, 5.0), A(-20.0, 30.0), stop=3)
    shape = rim_shape(lens, {1: 5.0, 2: 3.0, 3: 4.0}, HALF)
    assert dict(shape.sizes) == {2: 4.5}
    assert set(shape.cuts) == {2, 3}


# --- faces that end before the rim --------------------------------------------

LONG = Rim(margin_mm=1.5)
FLAT_RING = (
    "edge_rim: surface 1 ends before its rim, so it is read with a flat ring from "
    "3.00 mm on"
)


def _ends(front, sizes, thickness=5.0, back=-30.0):
    return _judge(_lens(G(front, thickness), A(back, 30.0)), sizes, LONG)


def test_a_hollow_face_without_a_sag_at_its_cut_takes_a_flat_ring_from_its_beam():
    report = _ends(-4.0, {1: 3.0, 2: 6.0})
    value = min(5.0 + _sag(-30.0, h) - _sag(-4.0, min(h, 3.0)) for h in (3.0, 7.5))
    assert _glass(report, 1).edge_mm == pytest.approx(value)
    assert _check(report, "edge_thickness_s1").verdict == "pass"
    assert FLAT_RING in report.warnings


def test_the_flat_ring_is_said_when_the_edge_fails_too():
    report = _ends(-4.0, {1: 3.0, 2: 6.0}, thickness=0.2, back=-12.0)
    assert _check(report, "edge_thickness_s1").verdict == "fail"
    assert FLAT_RING in report.warnings


def _cannot(surface, height):
    return (
        f"surface {surface} ends before the rim of {height:.2f} mm: weaken it or give "
        "a smaller rim"
    )


def test_a_convex_face_that_ends_before_its_rim_cannot_be_made():
    report = _ends(4.0, {1: 3.0, 2: 3.0})
    check = _check(report, "edge_thickness_s1")
    assert (check.verdict, check.why) == ("fail", _cannot(1, 4.5))
    assert _glass(report, 1).edge_mm is None


def test_a_hollow_face_without_a_sag_at_its_beam_cannot_be_made():
    """Caught: hollow by the sign of the radius, with a ring where there is none."""
    report = _ends(-2.0, {1: 3.0, 2: 3.0})
    assert _check(report, "edge_thickness_s1").why == _cannot(1, 4.5)
    assert not [w for w in report.warnings if w.startswith("edge_rim:")]


def test_both_faces_that_end_early_are_named():
    report = _ends(4.0, {1: 3.0, 2: 3.0}, back=-4.0)
    assert (
        _check(report, "edge_thickness_s1").why
        == f"{_cannot(1, 4.5)}; {_cannot(2, 4.5)}"
    )


def test_a_shared_face_that_ends_early_fails_both_glasses():
    lens = _lens(G(30.0, 4.0), G(4.0, 3.0), A(-40.0, 30.0))
    report = _judge(lens, {1: 3.0, 2: 3.0, 3: 3.0}, LONG)
    for name in ("edge_thickness_s1", "edge_thickness_s2"):
        assert _check(report, name).why == _cannot(2, 4.5)


# --- hollow is read from the sag ----------------------------------------------


def _asphere(coefficients, beams):
    front = Optic()
    front.surfaces.add(index=0, thickness=np.inf)
    front.surfaces.add(
        index=1,
        surface_type="even_asphere",
        radius=np.inf,
        coefficients=coefficients,
        thickness=8.0,
        material=IdealMaterial(1.5),
        is_stop=True,
    )
    front.surfaces.add(index=2, radius=INF, thickness=30.0)
    front.surfaces.add(index=3)
    front.set_aperture("EPD", 1.0)
    front.fields.set_type("angle")
    front.fields.add(y=0.0)
    front.wavelengths.add(0.55, is_primary=True)
    return front, rim_shape(front, {1: beams[0], 2: beams[1]}, HALF)


@pytest.mark.parametrize(
    ("coefficients", "cut", "edge"),
    [
        # caught: the sign of the radius, which is infinite here
        ([-0.02], 3.5, 8.0 + 0.02 * 3.5**2),
        ([0.01], 8.5, 8.0 - 0.01 * 8.5**2),
        # hollow at its own size and turned back before H; caught: read at H
        ([-0.02, 0.0005], 3.5, 8.0 + 0.02 * 3.5**2 - 0.0005 * 3.5**4),
    ],
    ids=["thickens", "thins", "turns_back"],
)
def test_an_asphere_on_a_plane_is_taken_as_it_is(coefficients, cut, edge):
    lens, shape = _asphere(coefficients, (3.0, 8.0))
    assert shape.cuts[1] == pytest.approx(cut)
    report = _judge(lens, {1: 3.0, 2: 8.0}, HALF)
    assert _glass(report, 1).edge_mm == pytest.approx(edge)


@pytest.mark.parametrize("front", [-15.0, -4.0])
def test_a_hollow_face_without_a_beam_is_cut_at_no_height(front):
    """Caught: the bend read at the height 0, where every face is flat."""
    lens = _lens(G(front, 5.0), A(INF, 30.0))
    rim = Rim(ratio=0.9)
    radii = {1: 0.0, 2: 5.0}
    shape = rim_shape(lens, radii, rim)
    assert shape.cuts[1] == 0.0
    assert dict(shape.unmade) == {}
    traced = trace_beams(lens)
    merged = MappingProxyType({**traced.radii, **radii})
    beams = dataclasses.replace(traced, radii=merged)
    report = verify_system(lens, beams=beams, rim=rim)
    assert _check(report, "edge_thickness_s1").verdict == "pass"
    assert _glass(report, 1).edge_mm == pytest.approx(5.0)


def test_hollow_is_read_at_the_rim_of_the_beam_not_at_the_beam():
    """Caught: the bend read at the beam, where this asphere is still hollow."""
    lens, _ = _asphere([-0.02, 0.0005], (5.5, 8.0))
    shape = rim_shape(lens, {1: 5.5, 2: 8.0}, Rim(margin_mm=1.5))
    assert shape.cuts[1] == 9.5


def test_a_glass_edge_of_exactly_zero_fails():
    """Caught: less than 0 only."""
    front = _lens(G(20.0, 1.0), A(INF, 30.0))
    thickness = float(front.surfaces.surfaces[1].geometry.sag(0.0, 5.5))
    report = _judge(_lens(G(20.0, thickness), A(INF, 30.0)), {1: 5.0, 2: 5.0}, HALF)
    check = _check(report, "edge_thickness_s1")
    assert _glass(report, 1).edge_mm == 0.0
    assert check.verdict == "fail"
    assert check.why.startswith("edge thickness 0.0000 mm <= 0 at 5.500 mm")


def test_an_air_edge_of_exactly_zero_fails():
    """Caught: less than 0 only."""
    back = _lens(G(-20.0, 1.0), A(INF, 30.0))
    gap = -float(back.surfaces.surfaces[1].geometry.sag(0.0, 5.5))
    lens = _pair(INF, INF, gap, -20.0)
    report = _judge(lens, {1: 5.0, 2: 5.0, 3: 5.0, 4: 5.0}, HALF)
    check = _check(report, "edge_thickness_air_s2")
    assert _air(report).edge_mm == 0.0
    assert check.verdict == "fail"
    assert check.why.startswith("air space s2-s3 edge 0.0000 mm <= 0 at 5.500 mm")


# --- the air between two elements ---------------------------------------------


def _pair(r1, r2, air, r3, r4=INF, stop_between=None):
    between = [A(r2, air)]
    if stop_between is not None:
        between = [A(r2, air / 2), A(stop_between, air / 2)]
    rows = (G(r1, 3.0), *between, G(r3, 3.0), A(r4, 30.0))
    return _lens(*rows, stop=3 if stop_between is not None else 1)


def _air(report):
    (space,) = report.air_spaces
    return space


# name: r2, r3, air, the beams of surfaces 1 to 4, the rim, the two cuts, h
_AIRS = {
    # caught: read at the smaller cut only
    "two_hollow": (20.0, -20.0, 3.0, (6.0, 3.0, 4.0, 5.0), HALF, (3.5, 4.5), 5.5),
    # caught: at the size only
    "hollow_and_flatter_convex": (
        10.0, 30.0, 3.0, (8.0, 3.0, 8.0, 8.0), HALF, (3.5, 8.5), 8.5,
    ),
    # a flat ring from 3.0 mm on against a face that curves on beyond it
    "flat_ring": (4.0, -20.0, 6.0, (8.0, 3.0, 8.0, 8.0), LONG, (3.0, 9.5), 9.5),
    # caught: the larger size
    "beyond_the_smaller_size": (
        10.0, 30.0, 3.0, (3.0, 6.0, 3.0, 3.0), HALF, (6.5, 3.5), 3.5,
    ),
    # caught: the back face read at its cut, beyond the smaller size
    "back_cut_beyond_the_smaller_size": (
        30.0, -30.0, 3.0, (3.0, 3.0, 6.0, 6.0), HALF, (3.5, 6.5), 3.5,
    ),
}  # fmt: skip


@pytest.mark.parametrize("name", list(_AIRS))
def test_an_air_space_is_read_at_the_cuts_and_at_the_smaller_size(name):
    r2, r3, air, beams, rim, cuts, size = _AIRS[name]
    report = _judge(_pair(INF, r2, air, r3), dict(enumerate(beams, start=1)), rim)
    heights = sorted({min(cuts[0], size), min(cuts[1], size), size})
    value, height = min(
        (air + _sag(r3, min(h, cuts[1])) - _sag(r2, min(h, cuts[0])), h)
        for h in heights
    )
    assert _air(report).edge_mm == pytest.approx(value)
    assert _air(report).height_mm == pytest.approx(height)


def test_an_air_space_that_crosses_says_the_height_and_the_rim():
    report = _judge(_pair(INF, 10.0, 0.3, 30.0), {1: 8.0, 2: 3.0, 3: 8.0, 4: 8.0}, HALF)
    value = 0.3 + _sag(30.0, 3.5) - _sag(10.0, 3.5)
    assert value < 0
    assert _check(report, "edge_thickness_air_s2").why == (
        f"air space s2-s3 edge {value:.4f} mm <= 0 at 3.500 mm, rim 8.500 mm (air "
        "0.3000 mm on axis): the elements touch or cross"
    )


def test_the_text_of_a_crossing_names_the_smaller_of_two_sizes():
    """Caught: the larger size."""
    report = _judge(_pair(INF, 10.0, 0.3, 30.0), {1: 3.0, 2: 3.0, 3: 8.0, 4: 8.0}, HALF)
    value = 0.3 + _sag(30.0, 3.5) - _sag(10.0, 3.5)
    assert value < 0
    assert _check(report, "edge_thickness_air_s2").why == (
        f"air space s2-s3 edge {value:.4f} mm <= 0 at 3.500 mm, rim 3.500 mm (air "
        "0.3000 mm on axis): the elements touch or cross"
    )


@pytest.mark.parametrize(
    ("r2", "r3", "faces"),
    [(-4.0, INF, [2]), (INF, 4.0, [3]), (-4.0, 4.0, [2, 3])],
    ids=["front", "back", "both"],
)
def test_an_air_space_next_to_a_face_that_cannot_be_made_says_so(r2, r3, faces):
    """Caught: only the front face asked."""
    report = _judge(_pair(INF, r2, 6.0, r3), {1: 3.0, 2: 3.0, 3: 3.0, 4: 3.0}, LONG)
    why = "; ".join(_cannot(face, 4.5) for face in faces)
    assert _check(report, "edge_thickness_air_s2").why == why
    assert _air(report).edge_mm is None


def test_a_free_stop_between_two_elements_is_passed_over():
    lens = _pair(INF, 20.0, 4.0, -20.0, stop_between=INF)
    report = _judge(lens, {1: 4.0, 2: 4.0, 4: 4.0, 5: 4.0}, HALF)
    assert (_air(report).first, _air(report).last) == (2, 4)
    value = 4.0 - 2 * _sag(20.0, 4.5)
    assert _air(report).edge_mm == pytest.approx(value)


# --- the one edge function ----------------------------------------------------


def test_shape_edge_holds_the_slope_on_both_backends(set_test_backend):
    lens = _lens(G(-20.0, 5.0), A(-15.0, 30.0))
    radius, thickness = -20.0, 5.0
    if be.get_backend() == "torch":
        radius = be.array(radius).requires_grad_(True)
        thickness = be.array(thickness).requires_grad_(True)
    lens.updater.set_radius(radius, 1)
    lens.updater.set_thickness(thickness, 1)
    value, height = shape_edge(
        lens.surfaces.surfaces, 1, 2, heights=[3.5, 6.5], cuts={1: 3.5, 2: 6.5}
    )
    expected = 5.0 + _sag(-15.0, 6.5) - _sag(-20.0, 3.5)
    assert float(be.to_numpy(value)) == pytest.approx(expected)
    assert height == 6.5
    if be.get_backend() == "torch":
        value.backward()
        step = 1e-5
        slope = -(_sag(-20.0 + step, 3.5) - _sag(-20.0 - step, 3.5)) / (2 * step)
        assert float(radius.grad) == pytest.approx(slope, rel=1e-6)
        assert float(thickness.grad) == pytest.approx(1.0)


def test_shape_edge_puts_a_height_without_a_sag_before_every_number():
    """Caught: the number taken; a face without a sag counted as far away."""
    lens = _lens(G(INF, 5.0), A(4.0, 30.0))
    value, height = shape_edge(
        lens.surfaces.surfaces, 1, 2, heights=[1.0, 6.0], cuts={2: 6.0}
    )
    assert math.isnan(float(value))
    assert height == 6.0


def test_of_two_equal_edges_the_smaller_height_is_told():
    """Caught: the heights read in the order given, or in a set's."""
    lens = _lens(G(INF, 5.0), A(INF, 30.0))
    surfaces = lens.surfaces.surfaces
    value, height = shape_edge(surfaces, 1, 2, heights=[8.0, 3.0], cuts={})
    assert (float(value), height) == (5.0, 3.0)


# --- the report, the lens with a mirror ----------------------------------------


def _spec(**kw):
    base = {
        "aperture_type": "EPD",
        "aperture_value": 1.0,
        "aperture_rel_tol": 0.02,
        "field_type": "angle",
        "field_max_deg": 1.0,
        "field_rel_tol": 0.005,
        "wavelengths_um": (0.55,),
        "primary_wavelength_um": 0.55,
        "wavelength_weights": (1.0,),
        "require_real_glass": False,
    }
    base.update(kw)
    return SystemSpec(**base)


def test_the_rim_is_put_on_once_and_after_at_least():
    """Caught: the rim on the narrow position; the rim put on twice."""
    lens = _lens(G(20.0, 8.0), A(-20.0, 30.0))
    report = _judge(lens, {1: 6.0, 2: 6.0}, HALF)
    assert "rim 6.500 mm" in _check(report, "edge_thickness_s1").why
    assert report.rim == HALF
    assert report.semi_diameters[1] < 1.0  # what the rays need, not the rim


def test_the_system_s_rim_stands_unless_one_is_given():
    """Caught: ``system.rim`` not read."""
    lens = _lens(G(20.0, 8.0), A(-20.0, 30.0))
    spec = _spec(rim=Rim(margin_mm=2.0))
    of_system = verify_system(lens, spec, at_least={1: 4.0})
    assert of_system.rim == Rim(margin_mm=2.0)
    assert "rim 6.000 mm" in _check(of_system, "edge_thickness_s1").why
    given = verify_system(lens, spec, {1: 4.0}, rim=HALF)
    assert "rim 4.500 mm" in _check(given, "edge_thickness_s1").why


def test_a_report_without_a_trace_tells_the_rim_too():
    rows = (G(20.0, 8.0), A(-20.0, 30.0))
    by_height = _spec(
        field_type="paraxial_image_height", field_max_deg=None, field_max_mm=1.0
    )
    for lens, system in ((_lens(*rows, fields=()), None), (_lens(*rows), by_height)):
        report = verify_system(lens, system, rim=HALF)
        assert "trace" not in [c.name for c in report.checks]
        assert report.rim == HALF


def test_without_a_rim_nothing_is_cut_and_no_rim_is_reported():
    lens = _lens(G(20.0, 8.0), A(-20.0, 30.0))
    report = verify_system(lens, at_least={1: 4.0, 2: 4.0})
    assert report.rim is None
    assert report.stop_spaces == ()
    assert "at semi-diameter 4.000 mm" in _check(report, "edge_thickness_s1").why


def test_a_lens_with_a_mirror_takes_no_rim():
    lens = HubbleTelescope()
    assert scope_refusal(lens) is None
    assert scope_refusal(lens, rim=HALF) == NO_MIRRORS
    assert scope_refusal(lens, _spec(rim=HALF)) == NO_MIRRORS
    report = verify_system(lens, rim=HALF)
    assert (report.verdict, report.why) == ("refused", NO_MIRRORS)
    assert report.rim == HALF
    assert verify_system(lens).verdict != "refused"


# --- the metrics --------------------------------------------------------------


def _metric(metric):
    return Criterion(
        id="r",
        metric=metric,
        field_fraction=None,
        sample=MappingProxyType({}),
        comparator="ge",
        threshold=0.0,
        klass="required",
        sources=(Source("acceptance", "q"),),
        note="",
    )


@pytest.mark.parametrize(
    ("rim", "words"),
    [
        (Rim(margin_mm=0.5), "at a rim of beam + 0.5 mm"),
        (Rim(ratio=0.9), "at a rim of beam / 0.9"),
        (
            Rim(margin_mm=0.5, ratio=0.9),
            "at a rim of the larger of beam + 0.5 mm and beam / 0.9",
        ),
    ],
    ids=["margin", "ratio", "both"],
)
def test_the_edge_metrics_without_a_report_read_the_system_s_rim_alone(rim, words):
    """Caught: rim not passed; the whole system passed (another field type)."""
    lens = _lens(G(20.0, 8.0), A(-20.0, 3.0), G(20.0, 8.0), A(-20.0, 30.0))
    lens.fields.set_type("paraxial_image_height")
    spec = _spec(rim=rim)
    beam = verify_system(lens).semi_diameters
    size = rim.size(max(beam[1], beam[2]))
    glass = measure(lens, _metric("min_edge_glass_mm"), spec)
    value = 8.0 + _sag(-20.0, size) - _sag(20.0, size)
    assert glass.value is not None, glass.why
    assert glass.value <= value + 1e-9
    assert glass.basis.endswith(words)
    assert "mounting rim" not in glass.basis
    air = measure(lens, _metric("min_edge_air_mm"), spec)
    assert air.value is not None, air.why
    assert air.basis.endswith(words)
    assert "smaller beam" not in air.basis
    plain = measure(lens, _metric("min_edge_glass_mm"), _spec())
    assert plain.basis.endswith("a mounting rim is not included")


def test_the_report_of_verify_is_the_one_the_metrics_read():
    """Caught: the system's rim asked although a report is given."""
    lens = _lens(G(20.0, 8.0), A(-20.0, 30.0))
    report = verify_system(lens, rim=HALF)
    glass = measure(lens, _metric("min_edge_glass_mm"), _spec(), report=report)
    assert glass.basis.endswith("at a rim of beam + 0.5 mm")


@pytest.mark.parametrize("metric", ["min_edge_glass_mm", "min_edge_air_mm"])
def test_a_report_without_a_rim_is_read_at_the_beam(metric):
    """Caught: the system's rim taken where the report has none."""
    lens = _lens(G(20.0, 8.0), A(-20.0, 3.0), G(20.0, 8.0), A(-20.0, 30.0))
    report = verify_system(lens)
    spec = _spec(rim=Rim(margin_mm=2.0))
    measured = measure(lens, _metric(metric), spec, report=report)
    assert measured.value == measure(lens, _metric(metric), _spec()).value
    assert "at a rim" not in measured.basis


@pytest.mark.parametrize("stop", [2, 3], ids=["back_of_first", "front_of_second"])
def test_a_stop_on_a_glass_is_not_called_free(stop):
    """Caught: any space that ends at the stop taken for a free stop's."""
    rows = (G(20.0, 5.0), A(-20.0, 2.0), G(20.0, 5.0), A(-20.0, 30.0))
    lens = _lens(*rows, stop=stop)
    measured = measure(lens, _metric("min_edge_air_mm"), _spec(rim=HALF))
    assert measured.value is not None, measured.why
    assert measured.basis.startswith("air between surfaces 2 and 3 at ")
    assert "free stop" not in measured.basis


@pytest.mark.parametrize(
    ("stop", "r2", "r3"),
    [(2, -4.0, INF), (3, INF, 4.0)],
    ids=["back_of_first", "front_of_second"],
)
def test_a_refusal_of_a_stop_on_a_glass_is_not_called_free(stop, r2, r3):
    lens = _lens(G(INF, 3.0), A(r2, 6.0), G(r3, 3.0), A(INF, 30.0), stop=stop)
    spec = _spec(rim=Rim(margin_mm=5.0))
    measured = measure(lens, _metric("min_edge_air_mm"), spec)
    assert measured.value is None
    assert measured.why == (
        "air between surfaces 2 and 3 has no edge and could be the smallest; see "
        "verify_lens"
    )


def test_one_element_without_a_free_stop_has_no_air_with_a_rim():
    lens = _lens(G(20.0, 8.0), A(-20.0, 30.0))
    measured = measure(lens, _metric("min_edge_air_mm"), _spec(rim=HALF))
    assert measured.value is None
    assert measured.why == (
        "the lens has no air space between two elements and no free stop beside a glass"
    )
