"""A lens that lets in less light than its aperture asks for does not pass.

Each lens goes through the whole check; the share it reads is never handed in. The
mutations each test catches are named in it. On Optiland 0.7.2a0 the strong lens at
19 mm fails by rays lost off the axis, so without ``axial_beam``.
"""

from __future__ import annotations

import math

import numpy as np
import optiland.backend as be
import pytest
from optiland import samples
from optiland.coordinate_system import CoordinateSystem
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture

import optivibe_optiland.design.verify as design_verify
from optivibe_optiland.design.result import numpy_backend
from optivibe_optiland.design.verify import trace_beams, verify_system

pytestmark = pytest.mark.usefixtures("numpy_entry")

WL = 0.5876
MODES = ("paraxial", "iterative", "robust")


def _glass(n=1.5168):
    return IdealMaterial(n)


def _finish(lens, aperture, kind, fields, mode="robust", vig=None, wl=WL):
    lens.set_aperture(*aperture)
    lens.fields.set_type(kind)
    for y in fields:
        lens.fields.add(y=y, **(vig or {}).get(y, {}))
    lens.wavelengths.add(wl, is_primary=True)
    lens.ray_tracer.set_aiming(mode)
    return lens


def _strong(
    epd,
    *,
    fields=(0.0, 1.0),
    mode="robust",
    vig=None,
    t0=np.inf,
    kind="angle",
    ap="EPD",
):
    """One glass of radius 10 mm and a flat back, the free stop 4 mm behind it."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=t0)
    add(index=1, radius=10.0, thickness=8.0, material=_glass())
    add(index=2, radius=np.inf, thickness=4.0)
    add(index=3, thickness=6.0, is_stop=True)
    add(index=4)
    return _finish(lens, (ap, epd), kind, fields, mode, vig)


def _two_glasses(epd, fields=(0.0, 0.5)):
    """A second lens whose pupil folds: two glasses, both in front of the stop."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=np.inf)
    add(index=1, radius=20.0, thickness=7.0, material=_glass(1.62))
    add(index=2, radius=-30.0, thickness=1.0)
    add(index=3, radius=14.0, thickness=6.0, material=_glass(1.75))
    add(index=4, radius=np.inf, thickness=4.0)
    add(index=5, thickness=5.0, is_stop=True)
    add(index=6)
    return _finish(lens, ("EPD", epd), "angle", fields)


def _near(value, t0, ap="EPD", lift=0.0):
    """The strong lens with a near object, all of it moved ``lift`` mm along z."""
    lens = _strong(value, t0=t0, ap=ap, kind="object_height", fields=(0.0, 0.5))
    for surface in lens.surfaces.surfaces:
        surface.geometry.cs.z = surface.geometry.cs.z + lift
    return lens


def _names(report):
    return [check.name for check in report.checks]


def _share(lens):
    return trace_beams(lens).axial_share


def _assert_short(lens, share=None):
    report = verify_system(lens)
    assert report.verdict == "fail"
    assert "axial_beam" in _names(report), report.why
    if share is not None:
        assert _share(lens) == pytest.approx(share, abs=0.005)
    return report


def _assert_full(lens, abs=1e-5):
    report = verify_system(lens)
    assert report.verdict == "pass", report.why
    assert "axial_beam" not in _names(report)
    share = _share(lens)
    assert share is not None
    assert share == pytest.approx(1.0, abs=abs)


# caught: no check; the check at the end of the list
def test_the_strong_lens_passes_at_14_and_fails_at_19(set_test_backend):
    entry = be.get_backend()
    # a lens built on torch is refused by check_system before the check of ours
    with numpy_backend():
        sound, folded = _strong(14.0), _strong(19.0)
    _assert_full(sound)
    report = _assert_short(folded, 0.601)
    assert be.get_backend() == entry
    names = _names(report)
    at = names.index("axial_beam")
    assert names[at - 1] == "trace"
    assert names[at + 1].startswith("edge_thickness")
    check = report.checks[at]
    assert check.verdict == "fail"
    assert check.why.startswith(
        "on the axis the beam that fills the stop is only 60.1% of the one the "
        "aperture asks for: take a smaller aperture"
    )


# caught: no check
def test_a_lens_of_two_glasses_folds_too():
    report = _assert_short(_two_glasses(11.0), 0.408)
    assert [c.name for c in report.checks if c.verdict != "pass"] == ["axial_beam"]
    # smaller, it loses rays off the axis for another reason
    _assert_full(_two_glasses(7.0, fields=(0.0,)))


# caught: the lens's own aiming used; the lens itself set to robust
@pytest.mark.parametrize("mode, epd", [("paraxial", 19.0), ("iterative", 18.5)])
def test_a_lens_without_robust_aiming_fails_too_and_keeps_its_own(mode, epd):
    lens = _strong(epd, mode=mode)
    _assert_short(lens)
    assert lens.ray_tracer.ray_aiming_config["mode"] == mode


# caught: EPL() in place of the distance from the object; reach 0
@pytest.mark.parametrize(
    "ap, full, full_at, short, short_at, share",
    [
        ("EPD", 8.0, 60.0, 19.5, 200.0, 0.804),
        ("objectNA", 0.06, 60.0, 0.14, 60.0, 0.721),
        ("imageFNO", 2.0, 60.0, 1.0, 200.0, 0.836),
    ],
)
def test_a_near_object(ap, full, full_at, short, short_at, share):
    _assert_full(_near(full, full_at, ap, lift=30.0))
    _assert_short(_near(short, short_at, ap, lift=30.0), share)


# caught: a limit of 0.9; a limit of 0.999
def test_the_limit_is_near_099():
    assert _share(_strong(17.15, fields=(0.0,))) == pytest.approx(0.9914, abs=5e-4)
    _assert_full(_strong(17.15, fields=(0.0,)), abs=0.0095)
    assert _share(_strong(17.18, fields=(0.0,))) == pytest.approx(0.9878, abs=5e-4)
    _assert_short(_strong(17.18, fields=(0.0,)))


def _back_focus_lens(gap):
    """A singlet whose stop is ``gap`` mm behind it, for a near object."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=60.0)
    add(index=1, radius=60.0, thickness=5.0, material=_glass(1.6))
    add(index=2, radius=-60.0, thickness=gap)
    add(index=3, thickness=30.0, is_stop=True)
    add(index=4)
    return _finish(lens, ("objectNA", 0.08), "object_height", (0.0, 3.0))


# caught: the condition on the pupil taken out
@pytest.mark.parametrize("gap", [60.0, 80.0])
def test_a_pupil_behind_the_object_is_not_judged(gap):
    lens = _back_focus_lens(gap)
    pupil = float(np.ravel(lens.paraxial.entrance_pupil_axial_position())[0])
    # the object is at z = -60
    assert pupil < -61.0
    report = verify_system(lens)
    assert report.verdict == "pass", report.why
    assert "axial_beam" not in _names(report)
    assert _share(lens) is None


def test_a_pupil_at_infinity_is_not_judged(monkeypatch):
    """The stop at the back focus of an ideal lens: both numbers are powers of two."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=64.0)
    add(index=1, surface_type="paraxial", f=32.0, thickness=32.0)
    add(index=2, thickness=32.0, is_stop=True)
    add(index=3)
    _finish(lens, ("objectNA", 0.08), "object_height", (0.0, 3.0))
    assert math.isinf(float(np.ravel(lens.paraxial.entrance_pupil_axial_position())[0]))
    with monkeypatch.context() as patch:
        patch.setattr(design_verify, "_axial_share", lambda lens: None)
        before = verify_system(lens)
    report = verify_system(lens)
    assert (report.verdict, _names(report)) == (before.verdict, _names(before))
    # the aimer raises: no chief ray converges on such a pupil
    assert design_verify._axial_share(lens) is None


# caught: the rays launched with the lens's own generator, which applies the factor
def test_a_vignetting_factor_on_the_axis_is_no_narrow_beam():
    _assert_full(_strong(14.0, vig={0.0: {"vx": 0.3, "vy": 0.3}}))


# caught: a lens with factors, or without a field on the axis, left out
@pytest.mark.parametrize(
    "kw",
    [
        {"vig": {1.0: {"vy": 0.3}}},
        {"vig": {0.0: {"vx": 0.3, "vy": 0.3}}},
        {"fields": (0.5, 1.0)},
    ],
    ids=["factor off the axis", "factor on the axis", "no field on the axis"],
)
def test_vignetting_factors_and_the_field_list_do_not_hide_a_fold(kw):
    _assert_short(_strong(19.0, **kw), 0.601)


def _assert_left_out(lens):
    report = verify_system(lens)
    assert "axial_beam" not in _names(report), report.why
    # asked directly: a lens that loses a ray has no share in its beams anyway
    assert design_verify._axial_share(lens) is None


# caught: each of the six conditions taken out
@pytest.mark.parametrize("what", ["x", "y", "rx", "ry", "rz", "reference_cs"])
def test_a_moved_surface_before_the_stop_is_not_judged(what):
    lens = _strong(19.0)
    _assert_short(lens)
    frame = lens.surfaces.surfaces[1].geometry.cs
    setattr(frame, what, CoordinateSystem() if what == "reference_cs" else 0.01)
    _assert_left_out(lens)


# caught: a value at or below 0 taken for none
def test_a_surface_moved_the_other_way_is_not_judged_either():
    lens = _strong(19.0)
    _assert_short(lens)
    lens.surfaces.surfaces[1].geometry.cs.x = -0.01
    _assert_left_out(lens)


# caught: surfaces[:stop]
@pytest.mark.parametrize("what", ["x", "rx"])
def test_a_moved_stop_is_not_judged(what):
    lens = _strong(19.0)
    _assert_short(lens)
    setattr(lens.surfaces.surfaces[3].geometry.cs, what, 0.01)
    _assert_left_out(lens)


# caught: surfaces[1:stop + 1]
def test_a_tilted_near_object_is_not_judged():
    lens = _near(19.5, 200.0)
    _assert_short(lens)
    lens.object_surface.geometry.cs.rx = 0.01
    _assert_left_out(lens)


# caught: all surfaces asked
@pytest.mark.parametrize("what", ["x", "rx"])
def test_a_moved_image_behind_the_stop_is_judged(what):
    lens = _strong(19.0)
    setattr(lens.surfaces.surfaces[4].geometry.cs, what, 0.01)
    _assert_short(lens, 0.601)


# caught: the field type not asked
def test_with_fields_by_real_image_height_every_surface_counts():
    lens = _strong(19.0, kind="real_image_height", fields=(0.0, 0.2))
    _assert_short(lens, 0.601)
    lens.surfaces.surfaces[4].geometry.cs.rx = 0.01
    _assert_left_out(lens)


def _record(lens):
    return [np.shape(surface.y) for surface in lens.surfaces.surfaces]


# caught: the share read after the traces; the lens itself set to robust
@pytest.mark.parametrize("mode", MODES)
def test_the_lens_is_left_as_it_was(mode, monkeypatch):
    today = _strong(14.0, mode=mode)
    with monkeypatch.context() as patch:
        patch.setattr(design_verify, "_axial_share", lambda lens: None)
        verify_system(today)
    lens = _strong(14.0, mode=mode)
    before = lens.to_dict()
    assert verify_system(lens).verdict == "pass"
    assert _record(lens) == _record(today)
    assert lens.ray_tracer.ray_aiming_config["mode"] == mode
    assert lens.to_dict() == before


class _Aimer:
    def __init__(self, value):
        self.value = value

    def aim_rays(self, *args):
        if self.value is None:
            raise ValueError("no ray")
        if isinstance(self.value, tuple):
            return self.value
        return tuple(np.full(3, self.value) for _ in range(6))


def _rays(x=(0.0, 0.0, 0.0), y=(0.0, 0.1, -0.1), z=0.0, along=1.0):
    """Three rays parallel to the axis or against it, 0.1 mm apart at the pupil."""
    zero = np.zeros(3)
    return (
        np.array(x),
        np.array(y),
        np.full(3, z),
        zero,
        zero,
        np.full(3, along),
    )


def _stand_in(monkeypatch, rays):
    aimer = _Aimer(rays)
    monkeypatch.setattr(design_verify, "create_ray_aimer", lambda *args: aimer)
    return aimer


# caught: the error goes through
@pytest.mark.parametrize("value", [None, math.nan], ids=["raises", "nan"])
def test_a_launch_that_fails_leaves_the_other_checks(value, monkeypatch):
    lens = _strong(19.0)
    names = _names(verify_system(lens))
    assert "axial_beam" in names
    names.remove("axial_beam")
    monkeypatch.setattr(design_verify, "create_ray_aimer", lambda *args: _Aimer(value))
    try:
        report = verify_system(lens)
    except ValueError as exc:
        pytest.fail(f"the error went through: {exc}")
    assert _names(report) == names
    assert _share(lens) is None


# caught: a ray that does not run forward read; one forward ray taken for all
@pytest.mark.parametrize("along", [-1.0, (1.0, 1.0, -1.0)], ids=["all", "one"])
def test_rays_that_run_backwards_are_not_read(along, monkeypatch):
    lens = _strong(19.0)
    stand_in = _stand_in(monkeypatch, _rays())
    # forwards, these rays make the lens short
    assert "axial_beam" in _names(verify_system(lens))
    stand_in.value = _rays(along=along)
    assert "axial_beam" not in _names(verify_system(lens))
    assert _share(lens) is None


# caught: the width taken from y alone
def test_rays_apart_in_x_are_read(monkeypatch):
    lens = _strong(19.0)
    _stand_in(monkeypatch, _rays(x=(0.0, 0.1, -0.1), y=(0.0, 0.0, 0.0)))
    assert design_verify._axial_share(lens) == pytest.approx(0.2 / 19.0)


# caught: a pupil at the object judged
def test_a_pupil_at_the_object_is_not_judged(monkeypatch):
    lens = _near(8.0, 60.0)
    pupil = float(np.ravel(lens.paraxial.entrance_pupil_axial_position())[0])
    # the rays start where the pupil is: no way from them to it
    stand_in = _stand_in(monkeypatch, _rays(z=pupil - 1.0))
    assert design_verify._axial_share(lens) == pytest.approx(0.2 / 8.0)
    stand_in.value = _rays(z=pupil)
    assert design_verify._axial_share(lens) is None


# caught: a pupil diameter that is not finite divided by; with a ray that is not a
# number, a share that is not finite handed on
@pytest.mark.parametrize(
    "diameter, x",
    [(math.nan, 0.0), (math.inf, 0.0), (0.0, 0.0), (19.0, math.nan)],
    ids=["nan", "inf", "0", "a ray that is nan"],
)
def test_a_share_that_cannot_be_had_is_none(diameter, x, monkeypatch):
    lens = _strong(19.0)
    stand_in = _stand_in(monkeypatch, _rays())
    assert design_verify._axial_share(lens) == pytest.approx(0.2 / 19.0)
    stand_in.value = _rays(x=(x, x, x))
    monkeypatch.setattr(lens.paraxial, "EPD", lambda: diameter)
    assert design_verify._axial_share(lens) is None


# caught: the first color in place of the primary one
def test_the_share_is_that_of_the_primary_color():
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=np.inf)
    add(index=1, radius=10.0, thickness=8.0, material="N-SF6")
    add(index=2, thickness=4.0)
    add(index=3, thickness=6.0, is_stop=True)
    add(index=4)
    lens.set_aperture("EPD", 15.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.4861)
    lens.wavelengths.add(0.6563, is_primary=True)
    lens.ray_tracer.set_aiming("robust")
    # 0.577 at the first color
    _assert_short(lens, 0.523)


def _grating(angle, turn=1.0, ap=("EPD", 6.0)):
    """A grating in front of the stop, for an object 60 mm away."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=60.0)
    add(
        index=1,
        surface_type="grating",
        grating_order=1,
        grating_period=5.0,
        groove_orientation_angle=angle,
        interaction_type="diffractive",
        thickness=10.0,
    )
    add(index=2, thickness=5.0, is_stop=True)
    add(index=3, radius=turn * 40.0, thickness=5.0, material=_glass(1.6))
    add(index=4, radius=-turn * 60.0, thickness=30.0)
    add(index=5)
    return _finish(lens, ap, "object_height", (0.0, 1.0))


# caught: reach 0; a limit above 1
@pytest.mark.parametrize(
    "angle, turn, ap",
    [
        (0.0, 1.0, ("EPD", 6.0)),
        (math.pi / 2, 1.0, ("EPD", 6.0)),
        (0.0, -1.0, ("imageFNO", 6.0)),
    ],
    ids=["lines in x", "lines in y", "a diverging group behind it"],
)
def test_a_grating_with_a_near_object_is_full(angle, turn, ap):
    _assert_full(_grating(angle, turn, ap), abs=0.003)


# caught: Py = 1 alone, which reads 0.79 here; the angle between the rays
def test_the_larger_side_is_the_one_behind_an_asymmetric_surface():
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=60.0)
    add(
        index=1,
        surface_type="grating",
        grating_order=1,
        grating_period=1.8,
        groove_orientation_angle=0.0,
        interaction_type="diffractive",
        thickness=5.0,
    )
    add(index=2, surface_type="paraxial", f=15.0, thickness=30.0)
    add(index=3, thickness=5.0, is_stop=True)
    add(index=4, surface_type="paraxial", f=20.0, thickness=20.0)
    add(index=5)
    _finish(lens, ("EPD", 4.0), "object_height", (0.0,), wl=0.55)
    _assert_full(lens)


# caught: Py = -1 alone, which reads 0.96 here
def test_the_larger_side_is_the_one_the_marginal_ray_is_on():
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=15.0)
    add(
        index=1,
        surface_type="grating",
        grating_order=-1,
        grating_period=1.2,
        groove_orientation_angle=0.0,
        interaction_type="diffractive",
        thickness=5.0,
    )
    add(index=2, surface_type="paraxial", f=15.0, thickness=8.0)
    add(index=3, thickness=5.0, is_stop=True)
    add(index=4, surface_type="paraxial", f=20.0, thickness=20.0)
    add(index=5)
    _finish(lens, ("EPD", 4.0), "object_height", (0.0,), wl=0.55)
    _assert_full(lens)


def _diverging():
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=np.inf)
    add(index=1, radius=-40.0, thickness=3.0, material=_glass(1.6))
    add(index=2, radius=60.0, thickness=5.0)
    add(index=3, thickness=10.0, is_stop=True)
    add(index=4)
    return _finish(lens, ("imageFNO", 5.0), "angle", (0.0, 3.0))


def _obstructed():
    lens = _strong(12.0)
    lens.surfaces.surfaces[1].aperture = RadialAperture(r_max=10.0, r_min=1.5)
    return lens


def _ideal():
    """An ideal lens, which a rebuild from its dict does not give back."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=100.0)
    add(index=1, surface_type="paraxial", f=50.0, thickness=10.0)
    add(index=2, thickness=40.0, is_stop=True)
    add(index=3)
    return _finish(lens, ("EPD", 20.0), "object_height", (0.0, 3.0))


# caught: no abs (the negative EPD); the three rays of a lens rebuilt from its dict
@pytest.mark.parametrize(
    "lens",
    [
        _diverging,
        lambda: _strong(-8.0),
        _obstructed,
        _ideal,
        samples.UVReflectingMicroscope,
        samples.HubbleTelescope,
    ],
    ids=[
        "diverging",
        "negative EPD",
        "obstructed",
        "ideal",
        "UVReflectingMicroscope",
        "HubbleTelescope",
    ],
)
def test_a_sound_lens_is_full(lens):
    _assert_full(lens())


# caught: a limit above 1
@pytest.mark.parametrize("name", sorted(samples.__all__))
def test_no_public_sample_is_short(name):
    assert "axial_beam" not in _names(verify_system(getattr(samples, name)()))


# caught: the share read of a lens whose trace failed
def test_a_failed_trace_says_why_as_before():
    lens = _strong(17.3)
    assert design_verify._axial_share(lens) < 0.98
    report = verify_system(lens)
    assert report.verdict == "fail"
    assert "trace_nonfinite" in _names(report)
    assert "axial_beam" not in _names(report)
    assert "on the axis" not in report.why
    assert trace_beams(lens).axial_share is None
