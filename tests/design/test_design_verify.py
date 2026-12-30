"""verify_system: scope, traces, thickness, system match and the stop warning."""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
import pytest

import optiland.backend as be
import optiland.samples
from optiland.diagnostics import check_system
from optiland.fileio import load_optiland_file, save_optiland_file
from optiland.materials import AbbeMaterial, IdealMaterial
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.samples.lithography import UVProjectionLens
from optiland.samples.objectives import CookeTriplet
from optiland.samples.telescopes import HubbleTelescope

pytestmark = pytest.mark.usefixtures("numpy_entry")

from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.design.criteria import (  # noqa: E402
    Criteria,
    Criterion,
    Source,
    SystemSpec,
)
from optivibe_optiland.design.grade import grade  # noqa: E402
from optivibe_optiland.design.verify import verify_system  # noqa: E402


def _spec(**kw):
    base = {
        "aperture_type": "FNO",
        "aperture_value": 5.0,
        "aperture_rel_tol": 0.02,
        "field_type": "angle",
        "field_max_deg": 20.0,
        "field_rel_tol": 0.005,
        "wavelengths_um": (0.48, 0.55, 0.65),
        "primary_wavelength_um": 0.55,
        "wavelength_weights": (1.0, 1.0, 1.0),
    }
    base.update(kw)
    return SystemSpec(**base)


def _failed(report):
    return [c for c in report.checks if c.verdict == "fail"]


def test_verify_passes_cooke_triplet():
    report = verify_system(CookeTriplet())
    assert report.verdict == "pass", report.why
    assert not _failed(report)
    assert set(report.vignetted_fraction) == {0.0, 0.7, 1.0}
    assert report.semi_diameters[1] > 0


def test_verify_passes_with_matching_system():
    report = verify_system(CookeTriplet(), _spec())
    assert report.verdict == "pass", report.why
    names = {c.name for c in report.checks}
    assert {"match_aperture", "match_field", "match_wavelengths", "real_glass"} <= names


def test_verify_does_not_modify_the_lens():
    lens = CookeTriplet()
    before = lens.to_dict()
    verify_system(lens, _spec())
    assert lens.to_dict() == before


def test_failed_rays_fail_naming_field():
    lens = CookeTriplet()
    lens.updater.set_radius(3.0, 2)  # steep radius: full-field rays miss downstream
    report = verify_system(lens)
    assert report.verdict == "fail"
    named = [
        c
        for c in _failed(report)
        if "field 1.0" in c.why and "wavelength 0.48" in c.why
    ]
    assert named, [c.why for c in report.checks]


def _paraxial_size(lens):
    """Semi-diameter of surface 1 as the paraxial aiming alone traces it."""
    wavelengths = [float(w) for w in lens.wavelengths.get_wavelengths()]
    primary = float(lens.primary_wavelength)
    return design_verify._trace_all(lens, wavelengths, primary).radii[1]


def test_vignetting_is_a_warning_not_a_failure():
    lens = CookeTriplet()
    semi = _paraxial_size(lens)  # the vignetted share is that of this beam
    lens.surfaces[1].aperture = RadialAperture(r_max=0.9 * semi)
    report = verify_system(lens)
    assert report.verdict == "pass", report.why
    assert report.vignetted_fraction[1.0] > 0
    assert any(w.startswith("vignetting") and "field 1.0" in w for w in report.warnings)


def test_negative_edge_thickness_fails():
    lens = CookeTriplet()
    lens.updater.set_thickness(0.3, 1)  # thin biconvex first element
    report = verify_system(lens)
    assert report.verdict == "fail"
    edge = [c for c in _failed(report) if c.name == "edge_thickness_s1"]
    assert edge, [c.name for c in report.checks]
    assert "<= 0" in edge[0].why


def test_check_system_errors_fail():
    no_stop = CookeTriplet()
    for s in no_stop.surfaces.surfaces:
        s.is_stop = False
    report = verify_system(no_stop)
    assert report.verdict == "fail"
    assert any("OPT004" in c.why for c in _failed(report))

    no_aperture = CookeTriplet()
    no_aperture.aperture = None
    report = verify_system(no_aperture)
    assert report.verdict == "fail"
    assert any("OPT003" in c.why for c in _failed(report))


def test_fully_blocked_field_fails():
    lens = CookeTriplet()
    # the full-field chief ray lands at y = 50 tan(20 deg) = 18.2 mm; 0.7 field is at
    # 12.5 mm
    lens.surfaces[7].aperture = RadialAperture(r_max=15.0)
    report = verify_system(lens)
    assert report.verdict == "fail"
    blocked = [c for c in _failed(report) if c.name == "field_blocked"]
    assert blocked and all("field 1.0" in c.why for c in blocked)


def test_out_of_scope_is_refused():
    lens = CookeTriplet()
    lens.fields.set_type("object_height")
    report = verify_system(lens)
    assert report.verdict == "refused"
    assert "outside the supported scope (" in report.why

    lens = CookeTriplet()
    lens.set_aperture("objectNA", 0.1)
    report = verify_system(lens)
    assert report.verdict == "refused"
    assert "outside the supported scope (" in report.why and "objectNA" in report.why


def test_system_mismatch_fails():
    lens = CookeTriplet()
    cases = {
        "match_aperture": _spec(aperture_value=2.8),
        "match_field": _spec(field_max_deg=25.0),
        "match_wavelengths": _spec(
            wavelengths_um=(0.48, 0.55), wavelength_weights=(1.0, 1.0)
        ),
    }
    for name, spec in cases.items():
        report = verify_system(lens, spec)
        assert report.verdict == "fail", name
        assert [c.name for c in _failed(report)] == [name], name
    # an extra wavelength in the spec is a missing one on the lens
    spec = _spec(
        wavelengths_um=(0.48, 0.55, 0.65, 0.7), wavelength_weights=(1.0, 1.0, 1.0, 1.0)
    )
    assert verify_system(lens, spec).verdict == "fail"
    # f/4 lens against an f/2.8 task
    slow = CookeTriplet()
    slow.set_aperture("EPD", 12.5)
    assert verify_system(slow, _spec(aperture_value=2.8)).verdict == "fail"


def test_epd_aperture_match():
    assert (
        verify_system(
            CookeTriplet(), _spec(aperture_type="EPD", aperture_value=10.0)
        ).verdict
        == "pass"
    )
    assert (
        verify_system(
            CookeTriplet(), _spec(aperture_type="EPD", aperture_value=12.0)
        ).verdict
        == "fail"
    )


def test_model_glass_fails_when_real_required():
    lens = CookeTriplet()
    lens.updater.set_material(AbbeMaterial(n=1.6, abbe=50.0, model="polynomial"), 1)
    required = verify_system(lens, _spec(require_real_glass=True))
    assert required.verdict == "fail"
    assert any(c.name == "real_glass" for c in _failed(required))
    relaxed = verify_system(lens, _spec(require_real_glass=False, aperture_rel_tol=1.0))
    assert not any(c.name == "real_glass" for c in relaxed.checks)
    assert relaxed.verdict == "pass", relaxed.why


def test_stop_on_first_surface_warns():
    # a small pupil keeps every edge thickness positive when the stop moves to the front
    base_lens = CookeTriplet()
    base_lens.set_aperture("EPD", 4.0)
    base = verify_system(base_lens)
    lens = CookeTriplet()
    lens.set_aperture("EPD", 4.0)
    lens.surfaces.stop_index = 1
    report = verify_system(lens)
    assert base.verdict == "pass", base.why
    assert report.verdict == base.verdict, report.why
    assert any(w.startswith("stop_on_first_surface") for w in report.warnings)
    assert not any(w.startswith("stop_on_first_surface") for w in base.warnings)


def _zero_gap_lens():
    lens = CookeTriplet()
    # a flat dummy surface in air with zero thickness: a real zero air gap that survives
    lens.surfaces.add(index=3, radius=np.inf, thickness=0.0, material="air")
    return lens


def test_zero_thickness_air_gap_is_not_a_failure():
    lens = _zero_gap_lens()
    assert any(d.code == "OPT010" for d in check_system(lens)), (
        "fixture must trigger OPT010"
    )
    report = verify_system(lens)
    assert report.verdict == "pass", report.why
    assert not any("OPT010" in c.why for c in report.checks)
    assert not any("OPT010" in w for w in report.warnings)


def test_zero_thickness_glass_still_fails():
    lens = CookeTriplet()
    lens.updater.set_thickness(0.0, 1)  # the first element has no centre thickness
    report = verify_system(lens)
    assert report.verdict == "fail"
    names = {c.name for c in _failed(report)}
    assert (
        "check_system_OPT010" in names
    )  # OPT010 is dropped for air only, never for glass


def test_absorbing_index_one_medium_is_not_air():
    lens = CookeTriplet()
    lens.updater.set_material(
        IdealMaterial(n=1.0, k=1e-6), 2
    )  # the air gap after element 1
    report = verify_system(lens, _spec())
    assert any(c.name == "real_glass" for c in _failed(report))


def test_negative_air_thickness_fails():
    lens = CookeTriplet()
    lens.updater.set_thickness(-1.0, 2)
    report = verify_system(lens)
    assert report.verdict == "fail"
    assert any("OPT010" in c.why for c in _failed(report))


@pytest.mark.parametrize("frac", [0.0, 0.7, 1.0])
def test_vignetted_fraction_is_zero_for_open_lens(frac):
    assert verify_system(CookeTriplet()).vignetted_fraction[frac] == 0.0


def _grade_row(cid, metric, fraction, comparator, threshold):
    return Criterion(
        cid,
        metric,
        fraction,
        MappingProxyType({}),
        comparator,
        threshold,
        "required",
        (Source("acceptance", "q"),),
        "",
    )


def test_json_round_trip_still_verifies_and_grades_identically(tmp_path):
    original = CookeTriplet()
    path = tmp_path / "cooke.json"
    save_optiland_file(original, str(path))
    loaded = load_optiland_file(str(path))
    report = verify_system(loaded, _spec())
    assert report.verdict == "pass", report.why
    base = verify_system(original, _spec())
    assert [c.verdict for c in report.checks] == [c.verdict for c in base.checks]
    assert dict(report.semi_diameters) == pytest.approx(dict(base.semi_diameters))
    rows = (
        _grade_row("efl", "efl_mm", None, "within", (49.0, 51.0)),
        _grade_row("dist", "distortion_pct", 1.0, "le", 5.0),
        _grade_row("spot", "rms_spot_um", 0.7, "le", 50.0),
    )
    criteria = Criteria("t", _spec(), rows, None)
    a, b = grade(original, criteria), grade(loaded, criteria)
    assert a.verdict == b.verdict == "pass"
    for ra, rb in zip(a.rows, b.rows, strict=True):
        assert (ra.verdict, ra.basis) == (rb.verdict, rb.basis)
        assert ra.value == pytest.approx(rb.value, rel=1e-9)


def test_finite_object_is_in_scope():
    lens = CookeTriplet()
    lens.updater.set_thickness(1000.0, 0)
    report = verify_system(lens)
    assert report.verdict == "pass", report.why
    (scope,) = [c for c in report.checks if c.name == "scope"]
    assert scope.why.endswith("object at 1000 mm")


def test_duplicate_wavelength_fails_match():
    lens = CookeTriplet()
    lens.wavelengths.add(0.55)  # a 4th wavelength that duplicates the primary
    assert len(lens.wavelengths.get_wavelengths()) == 4
    report = verify_system(lens, _spec())
    assert report.verdict == "fail"
    assert any(c.name == "match_wavelengths" for c in _failed(report))


def test_wrong_primary_wavelength_fails():
    report = verify_system(CookeTriplet(), _spec(primary_wavelength_um=0.48))
    assert report.verdict == "fail"
    failed = [c for c in _failed(report) if c.name == "match_wavelengths"]
    assert failed and "primary" in failed[0].why


def test_opt008_opt011_opt012_each_fail():
    nan_radius = CookeTriplet()
    nan_radius.updater.set_radius(float("nan"), 2)
    r = verify_system(nan_radius)
    assert r.verdict == "fail" and any("OPT008" in c.why for c in _failed(r))

    stop_on_image = CookeTriplet()
    for surf in stop_on_image.surfaces.surfaces:
        surf.is_stop = False
    stop_on_image.surfaces.surfaces[-1].is_stop = True
    r = verify_system(stop_on_image)
    assert r.verdict == "fail" and any("OPT011" in c.why for c in _failed(r))

    blocked = CookeTriplet()
    blocked.surfaces[1].aperture = RadialAperture(r_max=100.0, r_min=50.0)
    r = verify_system(blocked)
    assert r.verdict == "fail" and any("OPT012" in c.why for c in _failed(r))


def test_ideal_material_with_index_above_one_fails_real_glass():
    lens = CookeTriplet()
    lens.updater.set_material(IdealMaterial(n=1.5), 1)
    report = verify_system(lens, _spec(aperture_rel_tol=1.0))
    assert report.verdict == "fail"
    assert any(c.name == "real_glass" for c in _failed(report))


def _singlet():
    lens = Optic()
    lens.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    lens.surfaces.add(index=1, radius=50, thickness=4, material="N-BK7", is_stop=True)
    lens.surfaces.add(index=2, radius=-50, thickness=45)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 8)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.fields.add(y=5)
    lens.wavelengths.add(value=0.55, is_primary=True)
    return lens


def test_front_stop_on_a_single_element_gives_no_warning():
    report = verify_system(_singlet())
    assert report.verdict == "pass", report.why
    assert not any(w.startswith("stop_on_first_surface") for w in report.warnings)


def test_vignetting_warning_never_shows_zero_percent():
    lens = CookeTriplet()
    semi = _paraxial_size(lens)  # the vignetted share is that of this beam
    lens.surfaces[1].aperture = RadialAperture(r_max=0.999 * semi)
    report = verify_system(lens)
    vignetting = [w for w in report.warnings if w.startswith("vignetting")]
    assert vignetting, report.warnings
    assert all(" 0.0% " not in w and " 0% " not in w for w in vignetting), vignetting


# --- air spaces between elements must not touch or cross ----------------------

from optivibe_optiland.design.verify import (  # noqa: E402
    _air_space_checks,
    _is_air,
)


def _system_of(lens):
    """The one-wavelength angle-field system the direct-rule builders share."""
    lens.set_aperture("EPD", 8)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.fields.add(y=5)
    lens.wavelengths.add(value=0.55, is_primary=True)
    return lens


def _touch_lens():
    """Two biconvex N-BK7 singlets facing each other across air of thickness 0.

    Surfaces: 0 object; 1 and 2 element A; 3 and 4 element B (the stop on 3);
    5 image. The convex faces s2 (radius -200) and s3 (radius 200) touch at
    the vertex across air t = 0.0; the edge at any h > 0 stays positive.
    """
    lens = Optic()
    lens.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    lens.surfaces.add(index=1, radius=200, thickness=4, material="N-BK7")
    lens.surfaces.add(index=2, radius=-200, thickness=0.0)
    lens.surfaces.add(
        index=3, radius=200, thickness=4, material="N-BK7", is_stop=True
    )
    lens.surfaces.add(index=4, radius=-200, thickness=40)
    lens.surfaces.add(index=5)
    lens.set_aperture("EPD", 8)
    lens.fields.set_type("angle")
    for y in (0, 5, 10):
        lens.fields.add(y=y)
    lens.wavelengths.add(value=0.48)
    lens.wavelengths.add(value=0.55, is_primary=True)
    lens.wavelengths.add(value=0.65)
    return lens


def _plano_pair_lens():
    """Two singlets, the judged space s2-s3 with flat back face k = 2.

    Element A is plano-convex on its back (s2 flat), element B curved on its
    front (s3, radius 150); the air gap t is 0.8 mm.
    """
    lens = Optic()
    lens.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    lens.surfaces.add(index=1, radius=200, thickness=4, material="N-BK7")
    lens.surfaces.add(index=2, radius=np.inf, thickness=0.8)
    lens.surfaces.add(index=3, radius=150, thickness=4, material="N-BK7")
    lens.surfaces.add(index=4, radius=np.inf, thickness=40)
    lens.surfaces.add(index=5)
    return _system_of(lens)


def test_air_edge_exactly_zero_fails(monkeypatch):
    # Mutation: `edge < 0` instead of `edge <= 0`.
    # The judged space s2-s3 (glass on both sides, flat back face k, curved
    # front face j+1, air t > 0) gets the sag of surface 3 forced to exactly
    # -t at the tested height, so edge is exactly 0.0.
    lens = _plano_pair_lens()
    radii = {2: 4.0, 3: 4.0}
    t = float(lens.surfaces[2].thickness)
    assert t > 0.0
    monkeypatch.setattr(lens.surfaces[3].geometry, "sag", lambda x, y: -t)
    checks = _air_space_checks(lens, radii)
    assert [c.name for c in checks] == ["edge_thickness_air_s2"]
    assert checks[0].verdict == "fail"
    assert "edge 0.0000 mm <= 0" in checks[0].why
    assert f"(air {t:.4f} mm on axis): the elements touch or cross" in checks[0].why
    # returning -t + 1e-6 leaves the edge positive: no air check at all
    monkeypatch.setattr(lens.surfaces[3].geometry, "sag", lambda x, y: -t + 1e-6)
    assert _air_space_checks(lens, radii) == []


def test_air_vertex_touch_fails():
    # Mutation: only the edge is tested. Two convex
    # faces facing across air t = 0.0 have a positive edge; only the on-axis
    # (vertex) rule catches this lens through verify_system.
    lens = _touch_lens()
    report = verify_system(lens)
    assert report.verdict == "fail"
    failed = _failed(report)
    assert [c.name for c in failed] == ["edge_thickness_air_s2"], [
        c.name for c in report.checks
    ]
    assert "at the vertex" in failed[0].why
    # the edge itself is positive at the traced semi-diameters: the vertex
    # rule fired, not the edge rule
    h = min(report.semi_diameters[2], report.semi_diameters[3])
    surf = lens.surfaces.surfaces
    edge = (
        float(surf[3].geometry.sag(0.0, h)) - float(surf[2].geometry.sag(0.0, h))
    )
    assert edge > 0.0


def test_crossing_cooke_air_gap_fails_named():
    # Mutation: the rule is not wired into verify_system.
    # Cooke's first air gap (surface 2) is halved until the edge at the
    # lens's own traced semi-diameters is negative while the centre stays
    # positive; the preconditions are asserted on the thinned lens.
    lens = CookeTriplet()
    surf = lens.surfaces.surfaces
    t = float(surf[2].thickness)
    for _ in range(40):
        report = verify_system(lens)
        assert "trace" in {c.name for c in report.checks}, report.why
        radii = report.semi_diameters
        h = min(radii.get(2, 0.0), radii.get(3, 0.0))
        edge = (
            t
            + float(surf[3].geometry.sag(0.0, h))
            - float(surf[2].geometry.sag(0.0, h))
        )
        if edge < 0.0:
            break
        t *= 0.5
        lens.updater.set_thickness(t, 2)
    else:
        pytest.fail("thinning never made the Cooke air-space edge negative")
    assert t > 0.0 and edge < 0.0 and h > 0.0
    air = [c for c in _failed(report) if c.name == "edge_thickness_air_s2"]
    assert air, [c.name for c in report.checks]
    assert "the elements touch or cross" in air[0].why
    assert "at the vertex" not in air[0].why  # edge flavour, centre positive
    glass = [
        c
        for c in report.checks
        if c.name.startswith(("edge_thickness_s", "center_thickness_s"))
    ]
    assert {c.name for c in glass} == {
        "edge_thickness_s1",
        "edge_thickness_s3",
        "edge_thickness_s5",
    }
    assert all(c.verdict == "pass" for c in glass), [c.why for c in glass]


def test_air_space_h_uses_min_not_max():
    # Mutation: h = max instead of h = min. A judged
    # space (glass on both sides) whose back face k = 2 is small and steep
    # (radius 10, tested at semi-diameter 2) facing a larger flat front face
    # j+1 = 3 (tested at semi-diameter 6): real clearance passes at min,
    # while the same numbers measured at max are <= 0.
    lens = Optic()
    lens.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    lens.surfaces.add(index=1, radius=40, thickness=3, material="N-BK7")
    lens.surfaces.add(index=2, radius=10, thickness=1.0)
    lens.surfaces.add(index=3, radius=np.inf, thickness=3, material="N-BK7")
    lens.surfaces.add(index=4, radius=-40, thickness=30)
    lens.surfaces.add(index=5)
    _system_of(lens)
    surf = lens.surfaces.surfaces
    t = float(surf[2].thickness)
    sag_lo = float(surf[2].geometry.sag(0.0, 2.0))
    sag_hi = float(surf[2].geometry.sag(0.0, 6.0))
    assert sag_lo < t <= sag_hi  # the two heights genuinely differ in outcome
    assert t - sag_hi <= 0.0  # measured at max(r) this space would fail
    assert t - sag_lo > 0.0  # measured at min(r) it passes
    assert _air_space_checks(lens, {2: 2.0, 3: 6.0}) == []
    # the space is judged at all: thin the centre until the min-height edge
    # turns <= 0 and the failing check appears
    lens.updater.set_thickness(sag_lo * 0.5, 2)
    checks = _air_space_checks(lens, {2: 2.0, 3: 6.0})
    assert [c.name for c in checks] == ["edge_thickness_air_s2"]


def test_air_space_h_uses_min_when_first_surface_is_larger():
    # Mutation: h taken from one side only, here h = radii[k]. Mirror of
    # test_air_space_h_uses_min_not_max: the judged space s2-s3 has
    # the LARGER traced semi-diameter on the back face k = 2 (radii[2] = 6.0
    # > radii[3] = 2.0) and the small steep surface (radius -10) on the
    # facing front face j+1 = 3, so h = min = radii[3] = 2.0; taking
    # h = radii[k] alone would judge the space at 6.0 and fail it, though at
    # its own h it has clearance.
    lens = Optic()
    lens.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    lens.surfaces.add(index=1, radius=40, thickness=3, material="N-BK7")
    lens.surfaces.add(index=2, radius=np.inf, thickness=1.0)
    lens.surfaces.add(index=3, radius=-10, thickness=3, material="N-BK7")
    lens.surfaces.add(index=4, radius=-40, thickness=30)
    lens.surfaces.add(index=5)
    _system_of(lens)
    surf = lens.surfaces.surfaces
    t = float(surf[2].thickness)
    sag_at_min = float(surf[3].geometry.sag(0.0, 2.0))  # -0.2020 mm
    sag_at_max = float(surf[3].geometry.sag(0.0, 6.0))  # -2.0000 mm
    assert sag_at_min > -t >= sag_at_max  # the two heights differ in outcome
    assert t + sag_at_max <= 0.0  # measured at radii[k] = 6.0 this would fail
    assert t + sag_at_min > 0.0  # measured at min = radii[3] = 2.0 it passes
    assert _air_space_checks(lens, {2: 6.0, 3: 2.0}) == []
    # the space is judged at all: thin the centre until the min-height edge
    # turns <= 0 with t still > 0, so the failing edge check appears
    lens.updater.set_thickness(0.1, 2)
    checks = _air_space_checks(lens, {2: 6.0, 3: 2.0})
    assert [c.name for c in checks] == ["edge_thickness_air_s2"]
    assert checks[0].verdict == "fail"
    assert "the elements touch or cross" in checks[0].why
    assert "at the vertex" not in checks[0].why  # edge branch, t = 0.1 > 0


def _multi_gap_lens(t1, t2, t3):
    """A three-gap judged space s2-s5 with a flat stop (3) and dummy (4) in it.

    Element A is plano-convex on its back (s2 flat); element B is concave on
    its front (s5, radius -25), so the facing surfaces cross at semi-diameter
    5 unless the interior thicknesses are summed in. All three air gaps
    (t1 after s2, t2 after the stop s3, t3 after the dummy s4) are positive,
    so a sum over fewer than the full run changes the verdict.
    """
    lens = Optic()
    lens.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    lens.surfaces.add(index=1, radius=50, thickness=4, material="N-BK7")
    lens.surfaces.add(index=2, radius=np.inf, thickness=t1)
    lens.surfaces.add(index=3, radius=np.inf, thickness=t2, is_stop=True)
    lens.surfaces.add(index=4, radius=np.inf, thickness=t3)
    lens.surfaces.add(index=5, radius=-25, thickness=4, material="N-BK7")
    lens.surfaces.add(index=6, radius=np.inf, thickness=30)
    lens.surfaces.add(index=7)
    return _system_of(lens)


def test_three_gap_space_sums_all_thicknesses():
    # Three gaps, so that the run merge is a loop.
    # Mutations: first gap only; per-gap checks instead of one per space;
    # the sum capped at two gaps, i.e.
    # range(k, k + 2). All three gaps are strictly positive, so every sum
    # over a strict subset of them crosses at h = 5 while the full run does
    # not -- each subset is asserted <= 0 below and the full sum > 0.
    radii = {2: 5.0, 5: 5.0}
    lens = _multi_gap_lens(0.15, 0.15, 0.30)
    surf = lens.surfaces.surfaces
    t1 = float(surf[2].thickness)
    t2 = float(surf[3].thickness)
    t3 = float(surf[4].thickness)
    assert t1 > 0.0 and t2 > 0.0 and t3 > 0.0  # a 0-thickness gap escapes
    total = t1 + t2 + t3
    sag5 = float(surf[5].geometry.sag(0.0, 5.0))
    assert t1 + sag5 <= 0.0 < total + sag5  # first-gap-only would fail here
    assert t1 + t2 + sag5 <= 0.0  # range(k, k + 2) would fail here
    assert t2 + t3 + sag5 <= 0.0  # dropping the first gap would fail here
    assert _air_space_checks(lens, radii) == []
    # the colliding variant: the summed thickness crosses too, and why shows
    # the summed t of all three gaps, one check for the whole space
    colliding = _multi_gap_lens(0.1, 0.1, 0.1)
    checks = _air_space_checks(colliding, radii)
    assert [c.name for c in checks] == ["edge_thickness_air_s2"]
    assert checks[0].verdict == "fail"
    assert f"(air {0.3:.4f} mm on axis): the elements touch or cross" in (
        checks[0].why
    )


def test_cooke_plus_dummy_check_list_pinned():
    # A regression pin only, no mutation claim (as in
    # test_back_focal_distance_zero_passes). The Cooke + dummy report must be
    # byte-identical to the one without the check of air spaces: the names,
    # verdicts and order of the checks, and every why text exactly. The
    # glass-edge whys are recomputed here with _thickness_checks' own
    # arithmetic and format specifiers from the lens and the report's traced
    # radii, so any wording or formatting change in that code fails this pin.
    lens = _zero_gap_lens()
    report = verify_system(lens)
    assert report.verdict == "pass", report.why
    surf = lens.surfaces.surfaces
    radii = report.semi_diameters

    def _edge_why(k):
        t = float(surf[k].thickness)
        h = max(radii.get(k, 0.0), radii.get(k + 1, 0.0))
        front = float(surf[k].geometry.sag(0.0, h))
        back = float(surf[k + 1].geometry.sag(0.0, h))
        return f"edge thickness {t + back - front:.4f} mm at semi-diameter {h:.3f} mm"

    assert [(c.name, c.verdict) for c in report.checks] == [
        ("scope", "pass"),
        ("trace", "pass"),
        ("edge_thickness_s1", "pass"),
        ("edge_thickness_s4", "pass"),
        ("edge_thickness_s6", "pass"),
    ]
    assert [c.why for c in report.checks] == [
        "angle field, EPD, imageFNO or objectNA aperture, object at infinity",
        "all traced rays are finite and every traced field (0, 0.7, 1.0) is open",
        _edge_why(1),
        _edge_why(4),
        _edge_why(6),
    ]
    assert not any(c.name.startswith("edge_thickness_air_") for c in report.checks)


def test_reflective_surface_skips_air_checks(monkeypatch):
    # Mutations: the reflective skip removed, or the
    # skip tested through the nonexistent surface.is_reflective (patching the
    # interaction_model would then not silence anything).
    lens = _touch_lens()
    radii = {2: 4.0, 3: 4.0}
    pre = _air_space_checks(lens, radii)
    assert [c.name for c in pre] == ["edge_thickness_air_s2"]  # judged failing
    assert "at the vertex" in pre[0].why
    monkeypatch.setattr(lens.surfaces[3].interaction_model, "is_reflective", True)
    assert _air_space_checks(lens, radii) == []


def test_hubble_telescope_keeps_its_verdict_and_no_air_checks():
    # A regression pin: the s1-s3 air space of the Hubble runs backwards
    # after the mirrors (edge -7.86 by this formula); the reflective skip must
    # keep the report as it is without the check of air spaces.
    report = verify_system(HubbleTelescope())
    assert report.verdict == "pass", report.why
    assert not any(c.name.startswith("edge_thickness_air_") for c in report.checks)


def test_air_space_sag_raise_and_nan_fail(monkeypatch):
    # Mutation: a sag failure is silently skipped
    # (a full report would mask it behind the glass checks, so the private
    # rule is called directly).
    lens = _plano_pair_lens()
    radii = {2: 4.0, 3: 4.0}
    assert _air_space_checks(lens, radii) == []  # baseline: clear space

    def boom(x, y):
        raise RuntimeError("sag exploded")

    monkeypatch.setattr(lens.surfaces[2].geometry, "sag", boom)
    checks = _air_space_checks(lens, radii)
    assert [c.name for c in checks] == ["edge_thickness_air_s2"]
    assert checks[0].verdict == "fail"
    assert "sag at height 4.000 mm raised RuntimeError: sag exploded" in checks[0].why
    monkeypatch.setattr(lens.surfaces[2].geometry, "sag", lambda x, y: float("nan"))
    checks = _air_space_checks(lens, radii)
    # Mutation: the NaN branch emits a
    # pass or nothing -- the name list pins "nothing", the verdict pins "a
    # pass", and "raised" must not have taken the NaN sag down the except arm.
    assert [c.name for c in checks] == ["edge_thickness_air_s2"]
    assert checks[0].verdict == "fail"
    assert "raised" not in checks[0].why
    assert "edge is not finite (sag NaN)" in checks[0].why


def test_sag_raise_wins_over_vertex_touch(monkeypatch):
    # Mutation: the on-axis t <= 0 check is
    # evaluated before the sag. The judged space s2-s3 of the vertex-touch
    # lens has t = 0.0 and a positive edge, so alone it fails with the
    # "at the vertex" why; when a bounding sag also raises, the "raised" why
    # must win, pinning the order of the outcomes in _air_space_checks.
    lens = _touch_lens()
    radii = {2: 4.0, 3: 4.0}
    baseline = _air_space_checks(lens, radii)
    assert [c.name for c in baseline] == ["edge_thickness_air_s2"]
    assert baseline[0].verdict == "fail"
    assert "at the vertex" in baseline[0].why  # t = 0.0 pins the vertex flavour
    assert float(lens.surfaces.surfaces[2].thickness) == 0.0

    def boom(x, y):
        raise RuntimeError("sag exploded")

    # patch the geometry's sag (what _air_space_checks calls), not the surface
    monkeypatch.setattr(lens.surfaces[3].geometry, "sag", boom)
    checks = _air_space_checks(lens, radii)
    assert [c.name for c in checks] == ["edge_thickness_air_s2"]
    assert checks[0].verdict == "fail"
    assert "sag at height 4.000 mm raised RuntimeError: sag exploded" in checks[0].why
    assert "at the vertex" not in checks[0].why


def test_trace_failure_emits_no_air_checks():
    # Mutation: `radii or {}`, which would emit the
    # vertex failure of the t = 0 space with h = 0 even though no trace
    # succeeded. A judged vertex-touch lens with a fully blocked field.
    lens = _touch_lens()
    lens.surfaces[4].aperture = RadialAperture(r_max=0.001)
    report = verify_system(lens)
    assert report.verdict == "fail"
    blocked = [c for c in _failed(report) if c.name == "field_blocked"]
    assert blocked, [c.name for c in report.checks]  # the trace really failed
    assert not any(c.name.startswith("edge_thickness_air_") for c in report.checks)
    # control: the same lens's judged space does fail once radii exist
    control = _air_space_checks(_touch_lens(), {2: 4.0, 3: 4.0})
    assert [c.name for c in control] == ["edge_thickness_air_s2"]


# set as telecentric in object space, which its stop does not make it: it has a
# test of its own below
_APART = "UVProjectionLens"


@pytest.mark.parametrize("sample_name", sorted(set(optiland.samples.__all__) - {_APART}))
def test_no_sample_gains_an_air_check(sample_name):
    # Every sample in optiland.samples.__all__ but the one above, so that a new
    # one is covered. Mutation: any of the above off by a sign. Measured on the
    # 24 others: no refractive sample has an air-space edge <= 0 or a non-finite
    # one, and the reflective samples must add nothing either. One test per sample
    # so the -n 8 scheduler spreads the 24 full system traces instead of one
    # worker holding a minute-long straggler (the wall-clock-budgeted
    # ramp tests share this machine).
    report = verify_system(getattr(optiland.samples, sample_name)())
    assert not any(
        c.name.startswith("edge_thickness_air_") for c in report.checks
    ), sample_name


def _parallel_beam_sizes(lens):
    """The semi-diameters of the beam that the lens's own aiming launches."""
    sizes = {}
    for hy in (0.0, 0.7, 1.0):
        lens.trace(
            Hx=0.0,
            Hy=hy,
            wavelength=lens.primary_wavelength,
            num_rays=64,
            distribution="ring",
        )
        x = np.asarray(be.to_numpy(lens.surfaces.x)).reshape(len(lens.surfaces), -1)
        y = np.asarray(be.to_numpy(lens.surfaces.y)).reshape(len(lens.surfaces), -1)
        for k in range(1, len(lens.surfaces) - 1):
            heights = np.hypot(x[k], y[k])
            assert np.isfinite(heights).all() and heights.max() > 0.0, (hy, k)
            sizes[k] = max(sizes.get(k, 0.0), float(heights.max()))
    return sizes


def test_the_telecentric_sample_fails_on_the_beam_through_its_stop():
    # This sample was refused when the samples above were measured. Its stop
    # does not make it telecentric, and the beam that fills the stop is wider
    # than the edges allow; the parallel beam of the setting is not. Mutations:
    # the telecentric warning out; the sizes taken from the lens's own aiming;
    # the sign of a sag.
    report = verify_system(UVProjectionLens())
    assert report.verdict == "fail", report.why
    assert sorted(c.name for c in _failed(report)) == sorted(
        [
            "edge_thickness_s31",
            "edge_thickness_s33",
            "edge_thickness_s35",
            "edge_thickness_s37",
            "edge_thickness_air_s28",
        ]
    )
    assert any(w.startswith("telecentric:") for w in report.warnings)

    lens = UVProjectionLens()
    assert lens.ray_tracer.ray_aiming_config["mode"] == "paraxial"
    sizes = _parallel_beam_sizes(lens)
    slabs = design_verify._glass_slabs(lens)
    glass = design_verify._thickness_checks(lens, slabs, sizes)[0]
    assert [c.name for c in glass if c.verdict != "pass"] == []
    assert design_verify._air_space_checks(lens, sizes) == []


def test_front_stop_on_object_side_air_not_judged():
    # The leading-air case. Mutations: judging k = 1;
    # looping from k = 2 with the k-1 glass test dropped. s1 is a flat dummy
    # in air, s2 a flat stop at thickness 0 on the concave front vertex of
    # s3: the run k=1..j=2 starts in object-side air and is never judged.
    lens = Optic()
    lens.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    lens.surfaces.add(index=1, radius=np.inf, thickness=0.0)
    lens.surfaces.add(index=2, radius=np.inf, thickness=0.0, is_stop=True)
    lens.surfaces.add(index=3, radius=-30, thickness=4, material="N-BK7")
    lens.surfaces.add(index=4, radius=40, thickness=30)
    lens.surfaces.add(index=5)
    _system_of(lens)
    surf = lens.surfaces.surfaces
    wl = lens.primary_wavelength
    assert _is_air(surf[1].material_post, wl) and _is_air(surf[2].material_post, wl)
    assert float(surf[1].thickness) == 0.0 and float(surf[2].thickness) == 0.0
    assert _air_space_checks(lens, {1: 4.0, 2: 4.0, 3: 4.0}) == []


def test_rear_stop_on_air_side_not_judged():
    # Mutation: dropping the j+1 glass test. A rear
    # stop at thickness 0 sits on the concave back vertex of element B, so
    # the space s4-s5 is bounded by air on the stop's right and is never
    # judged; the element-to-element space s2-s3 stays clear.
    lens = Optic()
    lens.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    lens.surfaces.add(index=1, radius=40, thickness=3, material="N-BK7")
    lens.surfaces.add(index=2, radius=-30, thickness=5.0)
    lens.surfaces.add(index=3, radius=30, thickness=4, material="N-BK7")
    lens.surfaces.add(index=4, radius=-30, thickness=0.0)
    lens.surfaces.add(index=5, radius=np.inf, thickness=5.0, is_stop=True)
    lens.surfaces.add(index=6)
    _system_of(lens)
    surf = lens.surfaces.surfaces
    wl = lens.primary_wavelength
    assert _is_air(surf[4].material_post, wl) and _is_air(surf[5].material_post, wl)
    assert float(surf[4].thickness) == 0.0  # the mutation would fail on this
    assert _air_space_checks(lens, {2: 4.0, 3: 4.0, 4: 4.0, 5: 4.0}) == []


def test_back_focal_distance_zero_passes():
    # Regression only, no mutation claim. The gap
    # to the image (N-2) is never part of a space: a lens whose last surface
    # sits on the image (back focal distance 0) passes with no air check.
    lens = Optic()
    lens.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    lens.surfaces.add(index=1, radius=60, thickness=4, material="N-BK7")
    lens.surfaces.add(index=2, radius=-60, thickness=6.0)
    lens.surfaces.add(
        index=3, radius=60, thickness=4, material="N-BK7", is_stop=True
    )
    lens.surfaces.add(index=4, radius=-60, thickness=0.0)
    lens.surfaces.add(index=5)
    lens.set_aperture("EPD", 8)
    lens.fields.set_type("angle")
    for y in (0, 5, 10):
        lens.fields.add(y=y)
    lens.wavelengths.add(value=0.55, is_primary=True)
    assert float(lens.surfaces.surfaces[4].thickness) == 0.0  # BFD 0 pinned
    report = verify_system(lens)
    assert report.verdict == "pass", report.why
    assert not any(c.name.startswith("edge_thickness_air_") for c in report.checks)


def test_two_failing_air_spaces_come_in_surface_order():
    # Mutation: returning after the first failing
    # space. Three elements: s2-s3 touches at the vertex (t = 0.0) and s4-s5
    # crosses at the edge (t > 0, edge <= 0); both are reported, first the
    # lower surface.
    lens = Optic()
    lens.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    lens.surfaces.add(index=1, radius=40, thickness=3, material="N-BK7")
    lens.surfaces.add(index=2, radius=np.inf, thickness=0.0)
    lens.surfaces.add(index=3, radius=np.inf, thickness=4, material="N-BK7")
    lens.surfaces.add(index=4, radius=10, thickness=0.3)
    lens.surfaces.add(index=5, radius=np.inf, thickness=4, material="N-BK7")
    lens.surfaces.add(index=6, radius=-40, thickness=30)
    lens.surfaces.add(index=7)
    _system_of(lens)
    checks = _air_space_checks(lens, {2: 4.0, 3: 4.0, 4: 4.0, 5: 4.0})
    assert [c.name for c in checks] == ["edge_thickness_air_s2", "edge_thickness_air_s4"]
    assert all(c.verdict == "fail" for c in checks)
    assert "at the vertex" in checks[0].why  # s2-s3: on axis at 0.0
    assert "the elements touch or cross" in checks[1].why  # s4-s5: at the edge


def test_air_check_sits_between_the_glass_and_match_checks():
    # Mutation: wired elsewhere than right after the
    # thickness checks. With a SystemSpec the air check follows every
    # edge_thickness_s / center_thickness_s check and precedes the match
    # checks.
    lens = _touch_lens()
    report = verify_system(
        lens,
        _spec(aperture_type="EPD", aperture_value=8.0, field_max_deg=10.0),
    )
    names = [c.name for c in report.checks]
    assert "edge_thickness_air_s2" in names
    air = names.index("edge_thickness_air_s2")
    glass = [
        i
        for i, name in enumerate(names)
        if name.startswith(("edge_thickness_s", "center_thickness_s"))
    ]
    match = [i for i, name in enumerate(names) if name.startswith("match_")]
    assert glass and match, names
    assert air > max(glass)
    assert air < min(match)
    assert report.verdict == "fail"
    assert [c.name for c in _failed(report)] == ["edge_thickness_air_s2"]


def test_air_edge_subtracts_the_back_face_sag():
    # Mutations: `- sag_k` dropped, or its sign
    # flipped. The judged space's back face k = 2 is curved (sag_k > 0 at
    # h) facing a flat front face: the edge is t - sag_k(h) and fails when
    # that is <= 0. Dropping or flipping the term would make the edge
    # positive and hide the failure.
    lens = Optic()
    lens.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    lens.surfaces.add(index=1, radius=40, thickness=3, material="N-BK7")
    lens.surfaces.add(index=2, radius=10, thickness=0.3)
    lens.surfaces.add(index=3, radius=np.inf, thickness=4, material="N-BK7")
    lens.surfaces.add(index=4, radius=-40, thickness=30)
    lens.surfaces.add(index=5)
    _system_of(lens)
    surf = lens.surfaces.surfaces
    expected_edge = 0.3 + float(
        surf[3].geometry.sag(0.0, 4.0)
    ) - float(surf[2].geometry.sag(0.0, 4.0))
    assert expected_edge <= 0.0  # with the term dropped/flipped it would not
    checks = _air_space_checks(lens, {2: 4.0, 3: 4.0})
    assert [c.name for c in checks] == ["edge_thickness_air_s2"]
    assert f"edge {expected_edge:.4f} mm <= 0" in checks[0].why
    assert "(air 0.3000 mm on axis): the elements touch or cross" in checks[0].why


# --- sizes the surfaces have at the least -----------------------------------------


def _same(a, b):
    assert (a.verdict, a.why, a.checks, a.warnings) == (
        b.verdict,
        b.why,
        b.checks,
        b.warnings,
    )
    assert dict(a.semi_diameters) == dict(b.semi_diameters)


def _edges(report):
    return [c for c in report.checks if c.name.startswith("edge_thickness")]


def _others(report):
    return [c for c in report.checks if not c.name.startswith("edge_thickness")]


@pytest.mark.parametrize("factor", [0.5, 0.0, -2.0, float("nan"), float("inf")])
def test_at_least_below_the_traced_or_no_size_changes_nothing(factor):
    # Mutations: at_least replaces the traced size; a value that is not finite
    # taken.
    lens = CookeTriplet()
    plain = verify_system(lens)
    at_least = {k: factor * r for k, r in plain.semi_diameters.items()}
    at_least[max(at_least)] = factor
    _same(verify_system(lens, at_least=at_least), plain)


def test_a_larger_at_least_changes_the_edge_checks_only():
    # Mutations: semi_diameters of the report taken from at_least.
    lens = CookeTriplet()
    plain = verify_system(lens)
    larger = {k: 1.1 * r for k, r in plain.semi_diameters.items()}
    got = verify_system(lens, at_least=larger)
    assert got.checks != plain.checks
    assert _others(got) == _others(plain)
    for check, before in zip(_edges(got), _edges(plain), strict=True):
        assert check.why != before.why, check.why
    assert dict(got.semi_diameters) == dict(plain.semi_diameters)
    assert got.warnings == plain.warnings


def test_a_surface_that_only_at_least_has_counts(monkeypatch):
    # Mutation: at_least read for the traced surfaces only.
    lens = CookeTriplet()
    semi = verify_system(lens).semi_diameters
    size = 1.05 * max(semi[1], semi[2])
    real = design_verify._trace_all

    def without_surface_1(*args):
        traces = real(*args)
        del traces.radii[1]
        return traces

    monkeypatch.setattr(design_verify, "_trace_all", without_surface_1)
    (first, *_) = _edges(verify_system(lens, at_least={1: size}))
    assert first.name == "edge_thickness_s1"
    assert f"at semi-diameter {size:.3f} mm" in first.why, first.why


def test_at_least_is_not_used_when_a_trace_failed():
    # Mutation: edge checks made from at_least alone.
    lens = CookeTriplet()
    lens.updater.set_radius(3.0, 2)
    plain = verify_system(lens)
    assert plain.verdict == "fail"
    assert not _edges(plain)
    _same(verify_system(lens, at_least={1: 9.0, 2: 9.0}), plain)


# --- the order of the air-space outcomes, and the shared height --------------


def test_a_sag_of_nan_wins_over_vertex_touch(monkeypatch):
    # Mutation: the not-finite branch and t <= 0 exchanged.
    lens = _touch_lens()
    assert float(lens.surfaces.surfaces[2].thickness) == 0.0
    monkeypatch.setattr(lens.surfaces[2].geometry, "sag", lambda x, y: float("nan"))
    checks = _air_space_checks(lens, {2: 4.0, 3: 4.0})
    assert [c.name for c in checks] == ["edge_thickness_air_s2"]
    assert "edge is not finite (sag NaN)" in checks[0].why
    assert "at the vertex" not in checks[0].why


def test_air_space_h_is_the_smaller_radius_not_the_mean():
    # Mutation: the mean of the two radii. Surface 2 (radius 10) sags 0.202 mm
    # at the smaller radius 2 and 0.835 mm at the mean 4; the air is 0.5 mm.
    lens = Optic()
    lens.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    lens.surfaces.add(index=1, radius=40, thickness=3, material="N-BK7")
    lens.surfaces.add(index=2, radius=10, thickness=0.5)
    lens.surfaces.add(index=3, radius=np.inf, thickness=3, material="N-BK7")
    lens.surfaces.add(index=4, radius=-40, thickness=30)
    lens.surfaces.add(index=5)
    _system_of(lens)
    sag = lens.surfaces.surfaces[2].geometry.sag
    assert float(sag(0.0, 2.0)) < 0.5 < float(sag(0.0, 4.0))
    assert _air_space_checks(lens, {2: 2.0, 3: 6.0}) == []
