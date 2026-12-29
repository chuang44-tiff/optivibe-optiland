"""Numbers that need the beam along z are refused on a folded lens.

The mutations these catch: the sign of z counted, only the beam or only the image read,
only rx read, and no angle without the chief ray; the limit moved; a metric left out of
the refusal, the breakdown still filled and efl refused; the sign of z counted in the
limit; an operand or the default merit left out, every row refused, floors forgotten and
the color warning read; the check in each step of a ramp; the check on each trial; the
warning made in ``verify_system``; the fix lost, or put on every row of a folded lens;
and the check in a tool that does not need it.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

import optiland.backend as be

pytest.importorskip("mcp")

from optiland.optic import Optic  # noqa: E402
from optiland.physical_apertures import RadialAperture  # noqa: E402
from optiland.samples.telescopes import HubbleTelescope  # noqa: E402

import optivibe_optiland.design.fold as fold  # noqa: E402
import optivibe_optiland.design.metrics as metrics  # noqa: E402
import optivibe_optiland.session as ses  # noqa: E402
from optivibe_optiland import assess  # noqa: E402
from optivibe_optiland.design.criteria import METRICS  # noqa: E402
from optivibe_optiland.design.verify import verify_system  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

PRIMARY = 0.5876
FIELD_METRICS = (
    "mtf_poly",
    "rms_wfe_waves",
    "rms_wfe_poly_waves",
    "rms_spot_um",
    "distortion_pct",
    "lateral_color_um",
    "relative_illumination",
    "chief_ray_angle_deg",
)
REFUSED = (
    *FIELD_METRICS,
    "working_fno",
    "total_track_mm",
    "bfd_mm",
    "min_edge_glass_mm",
    "min_center_glass_mm",
    "min_center_air_mm",
    "min_edge_air_mm",
)
NOTE_90 = (
    "the beam or the image plane is turned 90.0 degrees from the z axis, and this "
    "tool computes in global x, y and z: its numbers would be wrong"
)
ONE_RADIUS = [{"type": "radius", "surface": 1}]


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _num(value):
    return float(np.ravel(be.to_numpy(value))[0])


def _build(mirrors, image, thickness):
    """A singlet and plane mirrors, placed absolutely: (y, z, rx in radians)."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, z=-np.inf)
    add(index=1, z=0.0, radius=60.0, material="N-BK7")
    add(index=2, z=5.0, radius=-60.0)
    add(index=3, z=8.0, is_stop=True)
    index = 4
    for y, z, rx in mirrors:
        add(index=index, y=y, z=z, rx=rx, material="mirror")
        index += 1
    y, z, rx = image
    add(index=index, y=y, z=z, rx=rx)
    lens.set_aperture("EPD", 8.0)
    lens.fields.set_type("angle")
    for angle in (0, 2, 3):
        lens.fields.add(y=angle)
    for wavelength, primary in ((0.4861, False), (PRIMARY, True), (0.6563, False)):
        lens.wavelengths.add(wavelength, is_primary=primary)
    # the thickness signs a lens with mirrors must have to verify
    for number, value in enumerate(thickness, 1):
        lens.surfaces[number].thickness = value
    return lens


def _straight(tilt=0.0, about="x"):
    """The unfolded twin; ``tilt`` turns the image plane, in degrees."""
    lens = _build([], (0.0, 57.0, 0.0), (5.0, 3.0, 49.0))
    setattr(lens.surfaces[4].geometry.cs, f"r{about}", math.radians(tilt))
    return lens


def _walk(tilts, legs, thickness):
    """Plane mirrors with absolute tilts in degrees; the image faces the beam."""
    y, z, direction = 0.0, 8.0, np.array([0.0, 1.0])
    mirrors = []
    for tilt, leg in zip(tilts, legs, strict=False):
        y, z = y + leg * direction[0], z + leg * direction[1]
        angle = math.radians(tilt)
        normal = np.array([-math.sin(angle), math.cos(angle)])
        mirrors.append((y, z, angle))
        direction = direction - 2 * direction.dot(normal) * normal
    y, z = y + legs[-1] * direction[0], z + legs[-1] * direction[1]
    image = (y, z, math.atan2(-direction[0], direction[1]))
    return _build(mirrors, image, thickness)


def _fold90():
    return _walk([45], [22, 27], (5.0, 3.0, 22.0, -27.0))


def _back():
    """The beam sent back along -z."""
    return _walk([0], [22, 27], (5.0, 3.0, 22.0, -27.0))


def _double():
    """Two folds, back to +z."""
    return _walk([45, 45], [15, 14, 20], (5.0, 3.0, 15.0, -14.0, 20.0))


def _turned(degrees):
    """The beam turned from -z, the image plane left normal to z."""
    angle = math.radians(degrees)
    point = (27 * math.sin(angle), 30.0 - 27 * math.cos(angle), 0.0)
    return _build([(0.0, 30.0, angle / 2)], point, (5.0, 3.0, 22.0, -27.0))


def _put(session, lens):
    handle = session.new_lens()["handle"]
    session._lenses[handle] = lens
    return handle


def _shape(lens):
    return json.dumps(lens.to_dict(), sort_keys=True, default=str)


def _obscured():
    lens = _fold90()
    lens.surfaces[1].aperture = RadialAperture(r_max=10.0, r_min=1.0)
    return lens


# --- the angle and the limit --------------------------------------------------


@pytest.mark.parametrize(
    "make, angle",
    [
        (_straight, 0.0),
        (_back, 0.0),
        (_double, 0.0),
        (lambda: _walk([22.5], [22, 27], (5.0, 3.0, 22.0, -27.0)), 45.0),
        (_fold90, 90.0),
        (lambda: _straight(5.0, "x"), 5.0),
        (lambda: _straight(5.0, "y"), 5.0),
        (lambda: _turned(45.0), 45.0),
        (_obscured, 90.0),
    ],
    ids=[
        "straight",
        "back",
        "double",
        "fold45",
        "fold90",
        "detector_x",
        "detector_y",
        "beam45",
        "chief_ray_lost",
    ],
)
def test_the_angle_from_the_z_line(make, angle):
    lens = make()
    before = _shape(lens)

    assert fold.beam_off_axis(lens) == pytest.approx(angle, abs=1e-6)
    assert _shape(lens) == before


def test_the_obscured_fold_has_lost_its_chief_ray():
    ray = _obscured().trace_generic(0.0, 0.0, 0.0, 0.0, PRIMARY)

    assert not _num(ray.i) > 0.0


def test_an_image_normal_that_cannot_be_read_gives_no_angle():
    assert fold.beam_off_axis(Optic()) is None
    assert fold.fold_note(Optic()) is None


@pytest.mark.parametrize(
    "make",
    [_straight, _turned],
    ids=["tilted_detector", "turned_beam"],
)
def test_the_limit_is_eight_degrees(make):
    assert fold.FOLD_LIMIT_DEG == 8.0
    assert fold.fold_note(make(7.9)) is None
    assert fold.fold_note(make(8.1)) == NOTE_90.replace("90.0", "8.1")


@pytest.mark.parametrize("angle, folded", [(8.0, False), (None, False), (8.001, True)])
def test_the_limit_itself_passes(monkeypatch, angle, folded):
    monkeypatch.setattr(fold, "beam_off_axis", lambda lens: angle)

    assert (fold.fold_note(Optic()) is not None) is folded


def test_an_obscured_chief_ray_does_not_turn_the_beam():
    lens = _turned(45.0)  # the image plane stays normal to z
    lens.surfaces[1].aperture = RadialAperture(r_max=10.0, r_min=1.0)
    ray = lens.trace_generic(0.0, 0.0, 0.0, 0.0, PRIMARY)

    assert not _num(ray.i) > 0.0
    assert fold.beam_off_axis(lens) == pytest.approx(0.0)
    assert fold.fold_note(lens) is None


def test_an_image_normal_of_nan_gives_no_angle():
    lens = _straight()
    lens.surfaces[-1].geometry.cs.rx = math.nan

    assert fold.beam_off_axis(lens) is None
    assert fold.fold_note(lens) is None


def test_a_chief_ray_of_no_finite_direction_is_left_out(monkeypatch):
    lens = _straight()
    # inf and not nan: max(0.0, nan) is 0.0, which would hide it
    ray = SimpleNamespace(
        i=np.array([1.0]),
        L=np.array([np.inf]),
        M=np.array([0.0]),
        N=np.array([1.0]),
    )
    monkeypatch.setattr(lens, "trace_generic", lambda *a: ray)

    assert fold.beam_off_axis(lens) == pytest.approx(0.0)
    assert fold.fold_note(lens) is None


# --- evaluate ------------------------------------------------------------------


def _rows(session, lens, names):
    handle = _put(session, lens)
    return session.evaluate(handle, list(names), frequencies=[5.0])["rows"]


def test_evaluate_refuses_every_metric_that_needs_the_z_axis(session, monkeypatch):
    names = sorted(METRICS)
    straight = {r["metric"]: r for r in _rows(session, _straight(), ("efl_mm", "fno"))}
    traced = []
    for name in metrics._FIELD_METRICS:
        monkeypatch.setitem(
            metrics._FIELD_METRICS, name, lambda *a: traced.append(1) or (1.0, "")
        )
    # the breakdown does not go through _FIELD_METRICS
    monkeypatch.setattr(
        assess, "_by_wavelength", lambda *a: traced.append(2) or (None, None)
    )

    rows = _rows(session, _fold90(), names)

    assert {r["metric"] for r in rows} == set(REFUSED) | {"efl_mm", "fno"}
    assert traced == []
    for row in rows:
        if row["metric"] in ("efl_mm", "fno"):
            continue
        assert row["value"] is None, row
        assert row["why"] == NOTE_90
        assert row["fix"] == fold.FOLD_FIX
        assert row["code"] == "metric_refused"
        assert row["by_wavelength"] is None
        expected = NOTE_90 if row["metric"] == "rms_wfe_waves" else None
        assert row["by_wavelength_why"] == expected, row
    folded = {r["metric"]: r for r in rows}
    assert folded["efl_mm"]["value"] == pytest.approx(-straight["efl_mm"]["value"])
    assert folded["fno"]["value"] == pytest.approx(straight["fno"]["value"])
    assert folded["efl_mm"]["fix"] is None


@pytest.mark.parametrize("make", [_double, _back], ids=["double", "back"])
def test_a_beam_along_z_measures_as_the_straight_twin(session, make):
    straight = _rows(session, _straight(), FIELD_METRICS)
    folded = _rows(session, make(), FIELD_METRICS)

    assert len(folded) == len(straight) == 3 * len(FIELD_METRICS)
    for one, two in zip(straight, folded, strict=True):
        assert one["value"] is not None, one
        if one["metric"] == "distortion_pct":
            expected = pytest.approx(one["value"], abs=1e-3)
        else:
            expected = pytest.approx(one["value"], rel=1e-3, abs=1e-9)
        assert two["value"] == expected, one["metric"]


def test_a_telescope_is_not_folded():
    lens = HubbleTelescope()

    assert fold.beam_off_axis(lens) < 1.0
    assert fold.fold_note(lens) is None


# --- optimize and ramp_aperture ------------------------------------------------


def _f2_row(lens):
    return {"name": "f2", "target": _num(lens.paraxial.f2()) * 1.01}


def _operand(name):
    inputs = {
        "rms_spot_size": {
            "surface_number": -1,
            "Hx": 0,
            "Hy": 0,
            "num_rays": 6,
            "wavelength": PRIMARY,
            "distribution": "hexapolar",
        },
        "rms_wavefront": {"Hx": 0, "Hy": 0, "num_rays": 6, "wavelength": PRIMARY},
        "rms_wavefront_all": {"Hx": 0, "Hy": 0},
        "lateral_color": {"Hx": 0, "Hy": 1, "wavelength": 0.4861},
    }
    return {"name": name, "target": 0.0, **inputs[name]}


MERITS = {
    "default_merit": lambda lens: {
        "default_merit": {"kind": "spot", "rings": 2},
        "floors": None,
    },
    **{
        name: lambda lens, name=name: {"operands": [_operand(name)], "floors": None}
        for name in (
            "rms_spot_size",
            "rms_wavefront",
            "rms_wavefront_all",
            "lateral_color",
        )
    },
    "default_floors": lambda lens: {"operands": [_f2_row(lens)]},
    "given_floors": lambda lens: {
        "operands": [_f2_row(lens)],
        "floors": {"min_center_glass": 1.0},
    },
    "default_merit_wavefront": lambda lens: {
        "default_merit": {"kind": "wavefront", "rings": 2},
        "floors": None,
    },
}


def _no_optimizer(monkeypatch):
    started = []
    monkeypatch.setattr(
        ses, "optimize_and_verify", lambda *a, **k: started.append(1)
    )
    return started


@pytest.mark.parametrize("call", ["optimize", "dry_run", "ramp_aperture"])
@pytest.mark.parametrize("merit", list(MERITS))
def test_optimize_refuses_a_fold_for_a_merit_in_global_axes(
    session, monkeypatch, merit, call
):
    lens = _fold90()
    handle = _put(session, lens)
    extra = MERITS[merit](lens)
    before = _shape(lens)
    started = _no_optimizer(monkeypatch)

    with pytest.raises(ValueError) as info:
        if call == "ramp_aperture":
            session.ramp_aperture(handle, 9.0, ONE_RADIUS, **extra)
        else:
            session.optimize(handle, ONE_RADIUS, dry_run=call == "dry_run", **extra)

    text = str(info.value)
    assert text.startswith(f"[unsupported_system] {NOTE_90}"), text
    assert text.endswith(f"Fix: {fold.FOLD_FIX}"), text
    assert started == []
    assert session._get(handle) is lens
    assert _shape(lens) == before


def test_a_first_order_merit_without_floors_runs_on_a_fold(session, monkeypatch):
    lens = _fold90()
    handle = _put(session, lens)
    read = []
    monkeypatch.setattr(ses, "chief_ray_color_spread", lambda lens: read.append(1))

    result = session.optimize(
        handle, ONE_RADIUS, operands=[_f2_row(lens)], floors=None
    )

    assert result["verdict"] == "pass", result["why"]
    assert read == []
    assert not [w for w in result["warnings"] if w.startswith("fold:")]


def test_the_color_readings_are_taken_on_a_straight_lens(session, monkeypatch):
    lens = _straight()
    handle = _put(session, lens)
    read = []
    monkeypatch.setattr(ses, "chief_ray_color_spread", lambda lens: read.append(1))

    result = session.optimize(
        handle, ONE_RADIUS, operands=[_f2_row(lens)], floors=None
    )

    assert result["verdict"] == "pass", result["why"]
    assert read


def test_a_ramp_judges_its_start_only(session, monkeypatch):
    lens = _straight()
    handle = _put(session, lens)
    asked = []

    def angle(lens):
        asked.append(1)
        return 7.9 if len(asked) == 1 else 8.1

    monkeypatch.setattr(fold, "beam_off_axis", angle)

    result = session.ramp_aperture(
        handle,
        8.4,
        ONE_RADIUS,
        default_merit={"kind": "spot", "rings": 2},
        floors=None,
        step=0.2,
    )

    assert result["reached_target"], result["steps"]
    assert len(result["steps"]) == 2
    assert len(asked) == 1


# --- tolerancing ---------------------------------------------------------------


SPOT = [{"type": "rms_spot_size", "Hx": 0, "Hy": 0}]


def _image_tilt(**limits):
    return [{"type": "surface_tilt", "surface": 4, "axis": "x", **limits}]


@pytest.mark.parametrize(
    "tool, extra",
    [
        ("tolerance_sensitivity", {}),
        ("tolerance_monte_carlo", {"trials": 2}),
        ("tolerance_inverse", {"max_change": [0.01]}),
    ],
)
def test_the_tolerance_tools_refuse_a_fold(session, tool, extra):
    lens = _fold90()
    handle = _put(session, lens)
    before = _shape(lens)
    tolerances = [{"type": "surface_tilt", "surface": 5, "axis": "x", "limit": 1}]

    with pytest.raises(ValueError) as info:
        getattr(session, tool)(handle, SPOT, tolerances=tolerances, **extra)

    text = str(info.value)
    assert text.startswith(f"[unsupported_system] {NOTE_90}"), text
    assert text.endswith(f"Fix: {fold.FOLD_FIX}"), text
    assert _shape(lens) == before


def test_a_tolerance_may_turn_a_straight_lens_past_the_limit(session):
    handle = _put(session, _straight())
    spot = "0: rms spot size"

    sensitivity = session.tolerance_sensitivity(
        handle, SPOT, tolerances=_image_tilt(limit=10), compensator="none"
    )
    assert sensitivity["stop_reason"] == "done"
    assert [r["value"] for r in sensitivity["rows"]] == [-10.0, 10.0]
    assert all(r["results"][0] is not None for r in sensitivity["rows"])

    carlo = session.tolerance_monte_carlo(
        handle,
        SPOT,
        tolerances=_image_tilt(minus=9, plus=11),
        trials=3,
        compensator="none",
        include_trials=True,
    )
    assert carlo["stop_reason"] == "done"
    assert carlo["nan_trials"] == 0
    assert all(abs(t["Tilt X S4"]) > fold.FOLD_LIMIT_DEG for t in carlo["trials"])
    assert all(t[spot] is not None for t in carlo["trials"])

    inverse = session.tolerance_inverse(
        handle, SPOT, [0.01], tolerances=_image_tilt(limit=10), compensator="none"
    )
    assert inverse["stop_reason"] == "done"
    (row,) = inverse["rows"]
    assert row["reason"] is None
    assert row["inverse_plus"] > 10.0


# --- verify_lens ---------------------------------------------------------------


def _fold_warning(angle="90.0"):
    note = NOTE_90.replace("90.0", angle)
    return (
        f"fold: {note}. The semi-diameters and the thickness checks here are in "
        f"global coordinates too. To judge the lens, {fold.FOLD_FIX}. Tell the user."
    )


def _without_thickness():
    """A fold whose system check fails before the lens is judged."""
    lens = _fold90()
    for surface in list(lens.surfaces)[1:]:
        surface.thickness = 0.0
    return lens


@pytest.mark.parametrize(
    "make, early",
    [(_fold90, False), (_without_thickness, True)],
    ids=["judged", "failed_early"],
)
def test_verify_lens_warns_of_a_fold(session, make, early):
    lens = make()
    if not early:
        lens.surfaces[2].aperture = RadialAperture(r_max=3.0)  # for a warning
    system = assess._system_report_dict(verify_system(lens, system=None))

    result = session.verify_lens(_put(session, lens))

    assert (result["verdict"] == "fail") is early
    assert (result["semi_diameters"] == {}) is early
    assert bool(system["warnings"]) is not early
    for key in ("verdict", "why", "checks"):
        assert result[key] == system[key]
    assert result["warnings"] == [*system["warnings"], _fold_warning()]


def test_verify_lens_says_nothing_of_a_straight_lens(session):
    result = session.verify_lens(_put(session, _straight()))

    assert not [w for w in result["warnings"] if w.startswith("fold:")]


# --- grade ---------------------------------------------------------------------


def _criteria(tmp_path):
    def row(cid, metric, threshold, fraction=None):
        out = {
            "id": cid,
            "metric": metric,
            "class": "required",
            "comparator": "le",
            "threshold": threshold,
            "sources": [{"section": "acceptance", "quote": cid}],
        }
        if fraction is not None:
            out["field_fraction"] = fraction
        return out

    document = {
        "task_id": "synthetic-folded",
        "system": {
            "aperture_type": "EPD",
            "aperture_value": 8.0,
            "aperture_rel_tol": 0.02,
            "field_type": "angle",
            "field_max_deg": 3.0,
            "field_rel_tol": 0.005,
            "wavelengths_um": [0.4861, PRIMARY, 0.6563],
            "primary_wavelength_um": PRIMARY,
            "wavelength_weights": [1.0, 1.0, 1.0],
            "require_real_glass": False,
        },
        "criteria": [
            row("spot", "rms_spot_um", 1e6, 1.0),
            row("fno", "fno", 100.0),
        ],
    }
    (tmp_path / "c.json").write_text(json.dumps(document), encoding="utf-8")
    return "c.json"


def _break_fno(monkeypatch):
    real = metrics._scalar

    def scalar(lens, metric):
        if metric == "fno":
            raise metrics.MetricRefused("no F-number today")
        return real(lens, metric)

    monkeypatch.setattr(metrics, "_scalar", scalar)


def test_grade_refuses_a_spot_on_a_fold(session, tmp_path, monkeypatch):
    _break_fno(monkeypatch)

    result = session.grade(_put(session, _fold90()), _criteria(tmp_path))

    assert result["verdict"] == "refused"
    spot, fno = result["rows"]
    assert (spot["verdict"], spot["code"]) == ("refused", "metric_refused")
    assert spot["why"] == NOTE_90
    assert spot["fix"] == fold.FOLD_FIX
    assert (fno["verdict"], fno["why"]) == ("refused", "no F-number today")
    assert fno["fix"] == assess._GRADE_ROW_FIX
    warnings = result["system"]["warnings"]
    assert not [w for w in warnings if w.startswith("fold:")]


def test_evaluate_keeps_its_own_fix_on_another_refusal(session, monkeypatch):
    _break_fno(monkeypatch)

    (row,) = _rows(session, _fold90(), ["fno"])

    assert row["why"] == "no F-number today"
    assert row["fix"] == assess._EVALUATE_ROW_FIX


# --- the tools that stay as they are -------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda s, h: s.first_order(h),
        lambda s, h: s.render_layout(h),
        lambda s, h: s.set_surface(h, 1, radius=61.0),
        lambda s, h: s.analyze(h, "spot"),
    ],
    ids=["first_order", "render_layout", "set_surface", "analyze"],
)
def test_the_other_tools_do_not_ask_about_a_fold(session, monkeypatch, call):
    def seen(result):
        if isinstance(result, dict):
            return {k: seen(v) for k, v in result.items() if k != "handle"}
        if isinstance(result, (list, tuple)):
            return [seen(v) for v in result]
        return result

    first = seen(call(session, _put(session, _fold90())))
    monkeypatch.setattr(fold, "beam_off_axis", lambda lens: None)
    second = seen(call(session, _put(session, _fold90())))

    assert first == second
    assert "from the z axis" not in str(first)
