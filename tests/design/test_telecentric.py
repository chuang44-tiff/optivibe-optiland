"""Lenses set as telecentric in object space.

With real ray aiming the stop decides, not the setting, so such a lens is judged
like any other. What Optiland cannot trace with it stays refused, a stop that
does not make the lens telecentric is said, and set_system takes the setting off
where Optiland does not have it. The mutations each test catches are named in it.
"""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path

import numpy as np
import optiland.backend as be
import pytest
from optiland.fileio import save_optiland_file
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.samples.lithography import UVProjectionLens

pytest.importorskip("mcp")

from optivibe_optiland import assess  # noqa: E402
from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.design.criteria import SystemSpec  # noqa: E402
from optivibe_optiland.design.verify import (  # noqa: E402
    telecentric_problems,
    trace_beams,
    verify_system,
)
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SKILL = Path(__file__).resolve().parents[2] / "skills" / "optiland-design" / "SKILL.md"
# a 1:1 relay of two achromats with the stop in their common focal plane
D = 92.5938605908786  # the object in the front focal plane
G = 92.4275  # the gaps around the stop that make the chief ray parallel
WAVELENGTHS = (0.4861, 0.5876, 0.6563)
NA_TEXT = "a lens set as telecentric in object space needs an objectNA aperture"
ANGLE_TEXT = "a lens set as telecentric in object space cannot have its fields by angle"
OFF_TEXT = (
    "telecentric: the setting of a telecentric object space is off now: Optiland "
    "has it only with objectNA and fields by height. With real ray aiming the stop "
    "decides anyway."
)


def _warning_text(angle):
    return (
        "telecentric: the lens is set as telecentric in object space, but its stop "
        f"does not make it so: a chief ray leaves the object at {angle:.2f} degrees "
        "from the axis. With real ray aiming the stop decides, not the setting. "
        "Move the stop to where rays that leave the object parallel to the axis cross "
        "it, or tell the user that the setting does not hold."
    )


def _relay(
    gap=G,
    *,
    flag=True,
    aiming="robust",
    field_type="object_height",
    distance=D,
    image=D,
):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=distance)
    rows = [
        (129.94, 2.5, ("SF2", "schott")),
        (44.64, 6.0, "N-BK7"),
        (-61.47, gap, "air"),
        (np.inf, gap, "air"),
        (61.47, 6.0, "N-BK7"),
        (-44.64, 2.5, ("SF2", "schott")),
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
    lens.set_aperture("objectNA", 0.05)
    lens.fields.set_type(field_type)
    for y in (0.0, 7.0, 10.0):
        lens.fields.add(y=y)
    for k, value in enumerate(WAVELENGTHS):
        lens.wavelengths.add(value=value, is_primary=k == 1)
    lens.ray_tracer.set_aiming(aiming)
    lens.fields.set_telecentric(flag)
    lens.updater.update_paraxial()
    return lens


def _num(value):
    return float(np.ravel(be.to_numpy(value))[0])


def _chief(lens, hy=1.0, *, px=0.0, py=0.0):
    """The angle in degrees at which a real ray leaves the object; its own trace."""
    lens = copy.deepcopy(lens)
    lens.ray_tracer.set_aiming("robust")
    lens.trace_generic(Hx=0.0, Hy=hy, Px=px, Py=py, wavelength=lens.primary_wavelength)
    sine = math.hypot(_num(lens.surfaces.L[0]), _num(lens.surfaces.M[0]))
    return math.degrees(math.asin(min(1.0, sine)))


def _said(report_or_result):
    if isinstance(report_or_result, dict):
        warnings = report_or_result["warnings"]
    else:
        warnings = report_or_result.warnings
    return [w for w in warnings if w.startswith("telecentric:")]


@pytest.fixture
def session(tmp_path):
    made = DesignSession(tmp_path)
    yield made
    made.close()


def _put(session, lens):
    return session._store(lens)["handle"]


# --- 1 and 2: the flag changes no result -----------------------------------------


METRICS = ["rms_spot_um", "rms_wfe_waves", "distortion_pct", "working_fno", "mtf_poly"]


@pytest.mark.parametrize("field_type", ["object_height", "real_image_height"])
def test_the_flag_changes_no_result(session, field_type):
    """Mutations: the flagged lens traced with paraxial aiming; a refusal left."""
    got = {}
    for flag in (False, True):
        handle = _put(session, _relay(flag=flag, field_type=field_type))
        verified = session.verify_lens(handle)
        rows = session.evaluate(handle, METRICS, [0.0, 0.7, 1.0], [20.0])["rows"]
        got[flag] = verified, rows

    (plain, plain_rows), (flagged, flagged_rows) = got[False], got[True]
    assert plain["verdict"] == "pass", plain["why"]
    assert flagged["verdict"] == plain["verdict"], flagged["why"]
    assert flagged["checks"] == plain["checks"]
    assert flagged["warnings"] == plain["warnings"]
    values = [row["value"] for row in plain_rows]
    assert any(v for v in values)
    assert len(flagged_rows) == len(plain_rows)
    for row, other in zip(flagged_rows, plain_rows, strict=True):
        if other["value"] is None:
            assert row["value"] is None, row
        else:
            assert row["value"] == pytest.approx(other["value"], rel=1e-6, abs=1e-9)


def test_the_relay_is_telecentric():
    """The chief ray is parallel, and a moved object keeps the size of its image."""
    lens = _relay()
    assert _chief(lens) < 0.01
    heights = []
    for thickness in (D, D + 1.0):
        lens = _relay()
        lens.updater.set_thickness(thickness, 0)
        lens.trace_generic(
            Hx=0.0, Hy=1.0, Px=0.0, Py=0.0, wavelength=lens.primary_wavelength
        )
        heights.append(_num(lens.surfaces.y[-1]))
    assert abs(heights[0]) > 9.0
    assert heights[1] == pytest.approx(heights[0], abs=1e-3)


# --- 3: the warning --------------------------------------------------------------


def test_no_warning_on_the_relay():
    """Mutation: a threshold of 0."""
    lens = _relay()
    assert _chief(lens, 0.7) > 0.0
    report = verify_system(lens)
    assert report.verdict == "pass", report.why
    assert _said(report) == []


def test_no_warning_at_a_twentieth_of_a_degree():
    """Mutation: a threshold of 0."""
    lens = _relay(92.6730934)
    assert max(_chief(lens, 0.7), _chief(lens, 1.0)) == pytest.approx(0.05, abs=1e-4)
    assert _said(verify_system(lens)) == []


@pytest.mark.parametrize("aiming", ["robust", "paraxial"])
def test_a_stop_15_mm_off_is_said(aiming):
    """Mutations: a threshold of 90; the paraxially aimed ray; the marginal ray;
    the note made on the lens itself, without a copy.

    The marginal ray leaves at about 2.2 degrees.
    """
    lens = _relay(G - 15.0, aiming=aiming)
    angle = max(_chief(lens, 0.7), _chief(lens, 1.0))
    assert angle == pytest.approx(0.976, abs=1e-3)
    assert _chief(lens, 1.0, py=1.0) > 2.0
    report = verify_system(lens)
    assert report.verdict == "pass", report.why
    assert _said(report) == [_warning_text(angle)]
    assert lens.ray_tracer.ray_aiming_config["mode"] == aiming


def test_no_warning_without_the_flag():
    """Mutation: the flag not asked."""
    report = verify_system(_relay(G - 15.0, flag=False))
    assert report.verdict == "pass", report.why
    assert _said(report) == []


def test_the_larger_angle_is_that_of_field_0_7():
    """Mutation: only the full field asked."""
    lens = _relay(G - 1.3)
    at_07, at_1 = _chief(lens, 0.7), _chief(lens, 1.0)
    assert at_1 < 0.1 < at_07
    assert _said(verify_system(lens)) == [_warning_text(at_07)]


def test_the_sample_fails_and_says_it():
    """Mutation: the sample refused."""
    lens = UVProjectionLens()
    angle = max(_chief(lens, 0.7), _chief(lens, 1.0))
    assert angle == pytest.approx(5.47, abs=0.01)
    report = verify_system(lens)
    assert report.verdict == "fail", report.why
    assert _said(report) == [_warning_text(angle)]


def test_a_second_verify_with_beams_traces_nothing(monkeypatch):
    """Mutation: the note made in verify_system."""
    lens = _relay(G - 15.0)
    beams = trace_beams(lens)
    assert beams is not None and beams.telecentric_note is not None
    calls = []

    def fail(self, *args, **kwargs):
        calls.append(1)
        raise AssertionError("traced again")

    # Optiland's own check_system traces on every call
    monkeypatch.setattr(design_verify, "_check_system_checks", lambda lens: ([], []))
    monkeypatch.setattr(Optic, "trace_generic", fail)
    monkeypatch.setattr(Optic, "trace", fail)

    report = verify_system(lens, beams=beams)

    assert calls == []
    assert _said(report) == [beams.telecentric_note]


def test_the_note_is_made_when_other_traces_fail(monkeypatch):
    """Mutation: the note left out when a trace failed."""

    def fail(self, *args, **kwargs):
        raise RuntimeError("no bundle")

    lens = _relay(G - 15.0)
    angle = max(_chief(lens, 0.7), _chief(lens, 1.0))
    monkeypatch.setattr(Optic, "trace", fail)
    beams = trace_beams(lens)
    assert beams.failures
    assert beams.telecentric_note == _warning_text(angle)


# --- 11: the reason says to settle the setting first -----------------------------


EDGES_TEXT = (
    "the lens is set as telecentric in object space, but its stop does not make it "
    "so; settle that first (see the telecentric warning): "
)


def _thin(lens):
    """An element of the front doublet too thin for its edge."""
    lens.updater.set_thickness(3.0, 2)
    lens.updater.update_paraxial()
    return lens


def _edges(report):
    return [
        c
        for c in report.checks
        if c.verdict == "fail" and c.name.startswith("edge_thickness")
    ]


def test_the_reason_of_the_sample_starts_with_the_setting():
    """Mutation: the sentence out."""
    report = verify_system(UVProjectionLens())
    assert report.why.startswith(EDGES_TEXT + _edges(report)[0].why)


def test_the_reason_starts_with_the_setting_for_a_glass_edge():
    """Mutation: the sentence out."""
    report = verify_system(_thin(_relay(G - 15.0)))
    assert _edges(report), report.why
    assert report.why.startswith(EDGES_TEXT)


def test_the_reason_starts_with_the_setting_for_an_air_edge(monkeypatch):
    """Mutation: the glass edges alone asked."""
    bad = design_verify.Check("edge_thickness_air_s3", "fail", "the elements cross")
    monkeypatch.setattr(design_verify, "_air_space_checks", lambda *args: [bad])
    report = verify_system(_relay(G - 15.0))
    assert report.why == EDGES_TEXT + "the elements cross"


def test_the_reason_names_no_beam_when_the_real_stop_was_not_traced(monkeypatch):
    """Mutation: the sentence that names the beam through the stop.

    The sizes are then those of the paraxial aiming.
    """
    real = Optic.trace

    def trace(self, *args, **kwargs):
        if self.ray_tracer.ray_aiming_config["mode"] == "robust":
            raise RuntimeError("the robust trace fails")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Optic, "trace", trace)
    report = verify_system(_thin(_relay(G - 15.0, aiming="paraxial")))
    assert any(w.startswith("real_aiming:") for w in report.warnings)
    assert _said(report)
    assert report.why.startswith(EDGES_TEXT + _edges(report)[0].why)
    assert "beam" not in report.why


def test_the_reason_names_no_beam_for_a_size_from_outside():
    """Mutation: the sentence that names the beam through the stop."""
    assert verify_system(_relay(G - 15.0)).verdict == "pass"
    report = verify_system(_relay(G - 15.0), at_least={2: 30.0, 3: 30.0})
    assert report.why.startswith(EDGES_TEXT + _edges(report)[0].why)
    assert "semi-diameter 30.000 mm" in report.why
    assert "beam" not in report.why


def _folded():
    """The relay 15 mm off with a plate between two flat mirrors behind the stop.

    Light runs backwards there, so the plate's negative thickness passes
    Optiland's own check and fails the centre thickness, which is no edge; the
    element behind it is too thin for its edge.
    """
    gap = G - 15.0
    lens = Optic()
    lens.surfaces.add(index=0, thickness=D)
    rows = [
        {"radius": 129.94, "thickness": 2.5, "material": ("SF2", "schott")},
        {"radius": 44.64, "thickness": 6.0, "material": "N-BK7"},
        {"radius": -61.47, "thickness": gap},
        {"radius": np.inf, "thickness": 40.0, "is_stop": True},
        {"radius": np.inf, "thickness": -10.0, "material": "mirror"},
        {"radius": np.inf, "thickness": -2.0, "material": "N-BK7"},
        {"radius": np.inf, "thickness": -8.0},
        {"radius": np.inf, "thickness": gap - 60.0, "material": "mirror"},
        {"radius": 61.47, "thickness": 3.0, "material": "N-BK7"},
        {"radius": -44.64, "thickness": 2.5, "material": ("SF2", "schott")},
        {"radius": -129.94, "thickness": D},
    ]
    for k, row in enumerate(rows, start=1):
        lens.surfaces.add(index=k, **row)
    lens.surfaces.add(index=len(rows) + 1)
    lens.set_aperture("objectNA", 0.05)
    lens.fields.set_type("object_height")
    for y in (0.0, 7.0, 10.0):
        lens.fields.add(y=y)
    for k, value in enumerate(WAVELENGTHS):
        lens.wavelengths.add(value=value, is_primary=k == 1)
    lens.ray_tracer.set_aiming("robust")
    lens.fields.set_telecentric(True)
    lens.updater.update_paraxial()
    return lens


def test_the_reason_keeps_its_order_behind_the_setting():
    """A failing check that is no edge stays before the failing edge."""
    report = verify_system(_folded())
    bad = [c for c in report.checks if c.verdict != "pass"]
    assert bad[0].name == "center_thickness_s6", [(c.name, c.why) for c in bad]
    assert _edges(report), report.why
    assert report.why.startswith(EDGES_TEXT + bad[0].why + "; ")


def test_a_fail_on_another_ground_keeps_its_reason():
    """Mutation: the sentence said on every fail."""
    spec = SystemSpec(
        aperture_type="objectNA",
        aperture_value=0.1,
        aperture_rel_tol=0.02,
        field_type="object_height",
        field_max_deg=None,
        field_max_mm=10.0,
        field_rel_tol=0.005,
        object_distance_mm=D,
        object_distance_rel_tol=0.01,
        wavelengths_um=WAVELENGTHS,
        primary_wavelength_um=WAVELENGTHS[1],
        wavelength_weights=(1.0, 1.0, 1.0),
    )
    report = verify_system(_relay(G - 15.0), spec)
    assert report.verdict == "fail", report.why
    assert [c.name for c in report.checks if c.verdict != "pass"] == [
        "match_aperture"
    ]
    assert _said(report)
    assert EDGES_TEXT not in report.why


@pytest.mark.parametrize("flag", [False, True], ids=["no flag", "stop holds"])
def test_an_edge_without_the_warning_keeps_its_reason(flag):
    """Mutation: the sentence said without the warning."""
    lens = _thin(_relay(G - 15.0, flag=False) if not flag else _relay())
    report = verify_system(lens)
    assert _edges(report), report.why
    assert _said(report) == []
    assert report.why.startswith(_edges(report)[0].why)


# --- 9: a chief ray that says nothing --------------------------------------------


def _blocked(aperture):
    lens = _relay(G - 15.0)
    lens.updater.set_thickness(5.0, 0)
    lens.surfaces.add(index=1, radius=np.inf, thickness=D - 5.0, material="air")
    lens.surfaces.surfaces[1].aperture = aperture
    lens.updater.update_paraxial()
    return lens


def test_a_blocked_chief_ray_says_nothing():
    """Mutation: the survival of the ray not asked."""
    lens = _blocked(RadialAperture(r_max=3.0))
    for hy in (0.7, 1.0):
        assert _chief(lens, hy) > 0.1
        rays = lens.trace_generic(
            Hx=0.0, Hy=hy, Px=0.0, Py=0.0, wavelength=lens.primary_wavelength
        )
        assert _num(rays.i) == 0.0
    report = verify_system(lens)
    assert report.verdict == "fail", report.why
    assert _said(report) == []


def test_a_chief_ray_that_raises_says_nothing(monkeypatch):
    """Mutation: the exception left to the caller."""
    real = Optic.trace_generic

    def trace(self, *args, **kwargs):
        if np.ndim(kwargs.get("Px")) == 0 and kwargs.get("Hy"):
            raise RuntimeError("no chief ray")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Optic, "trace_generic", trace)
    report = verify_system(_relay(G - 15.0))
    assert report.verdict == "fail", report.why
    assert _said(report) == []


def _reaches(lens, hy):
    rays = lens.trace_generic(
        Hx=0.0, Hy=hy, Px=0.0, Py=0.0, wavelength=lens.primary_wavelength
    )
    return _num(rays.i) > 0.0


@pytest.mark.parametrize(
    ("silent", "heard", "aperture"),
    [
        # at surface 1 the chief ray of field 0.7 is 6.9 mm up, the full one 9.9 mm
        (1.0, 0.7, RadialAperture(r_max=8.5)),
        (0.7, 1.0, RadialAperture(r_max=100.0) - RadialAperture(r_max=8.5, r_min=5.0)),
    ],
    ids=["full field", "field 0.7"],
)
def test_a_blocked_field_does_not_silence_the_other(silent, heard, aperture):
    """Mutation: a blocked ray ends the loop with nothing."""
    lens = _blocked(aperture)
    lens.ray_tracer.set_aiming("robust")
    assert not _reaches(lens, silent)
    assert _reaches(lens, heard)
    assert _said(verify_system(lens)) == [_warning_text(_chief(lens, heard))]


@pytest.mark.parametrize(
    ("silent", "heard"), [(1.0, 0.7), (0.7, 1.0)], ids=["full field", "field 0.7"]
)
def test_a_raising_field_does_not_silence_the_other(monkeypatch, silent, heard):
    """Mutation: a raising ray ends the loop with nothing."""
    lens = _relay(G - 15.0)
    angle = _chief(lens, heard)
    real = Optic.trace_generic

    def trace(self, *args, **kwargs):
        if np.ndim(kwargs.get("Px")) == 0 and kwargs.get("Hy") == silent:
            raise RuntimeError("no chief ray")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Optic, "trace_generic", trace)
    with pytest.raises(RuntimeError, match="no chief ray"):
        _reaches(lens, silent)
    assert _reaches(lens, heard)
    assert _said(verify_system(lens)) == [_warning_text(angle)]


# --- 5: what Optiland cannot trace -----------------------------------------------


def _cannot(kind):
    if kind == "angle":
        lens = _relay(flag=False)
        lens.fields.set_type("angle")
        for field, y in zip(lens.fields, (0.0, 1.0, 2.0), strict=True):
            field.y = y
        lens.fields.set_telecentric(True)
        return lens, ANGLE_TEXT, 0.06
    lens = _relay()
    lens.set_aperture(kind, 5.0 if kind == "EPD" else 12.0)
    return lens, NA_TEXT, 6.0 if kind == "EPD" else 11.0


KINDS = ["EPD", "imageFNO", "angle"]


@pytest.mark.parametrize("kind", KINDS)
def test_telecentric_problems_names_it(kind):
    lens, text, _ = _cannot(kind)
    assert telecentric_problems(lens) == [text]


def test_telecentric_problems_names_both_and_guards_each():
    """Mutation: a lens without an aperture not asked about its fields."""
    lens, _, _ = _cannot("angle")
    lens.set_aperture("EPD", 5.0)
    assert telecentric_problems(lens) == [NA_TEXT, ANGLE_TEXT]
    lens.aperture = None
    assert telecentric_problems(lens) == [ANGLE_TEXT]
    lens.set_aperture("EPD", 5.0)
    lens.fields.field_definition = None
    assert telecentric_problems(lens) == [NA_TEXT]
    lens.fields.set_telecentric(False)
    assert telecentric_problems(lens) == []
    assert telecentric_problems(_relay()) == []


@pytest.mark.parametrize("kind", KINDS)
def test_verify_refuses_what_cannot_be_traced(kind):
    """Mutation: each text out."""
    lens, text, _ = _cannot(kind)
    report = verify_system(lens)
    assert report.verdict == "refused", report.why
    assert text in report.why


@pytest.mark.parametrize("kind", KINDS)
def test_evaluate_refuses_what_cannot_be_traced(kind):
    """Mutation: each text out."""
    lens, text, _ = _cannot(kind)
    with pytest.raises(ValueError) as info:
        assess.evaluate_result(lens, ["efl_mm"])
    assert str(info.value).startswith(f"[unsupported_system] {text}.")


@pytest.mark.parametrize("kind", KINDS)
def test_a_ramp_and_optimize_refuse_what_cannot_be_traced(session, kind):
    """Mutation: each text out."""
    lens, text, target = _cannot(kind)
    handle = _put(session, lens)
    variables = [{"type": "thickness", "surface": 7}]
    merit = {"kind": "spot"}

    with pytest.raises(ValueError) as info:
        session.ramp_aperture(handle, target, variables, default_merit=merit)
    assert str(info.value).startswith(f"[unsupported_system] {text}.")

    with pytest.raises(ValueError) as info:
        session.optimize(handle, variables, default_merit=merit)
    assert str(info.value).startswith("[unsupported_system] ")
    assert text in str(info.value)


# --- 6: load_lens ----------------------------------------------------------------


def _mode(session, handle):
    return session._get(handle).ray_tracer.ray_aiming_config["mode"]


@pytest.mark.parametrize("source", ["sample", "json"])
def test_a_telecentric_lens_gets_real_aiming(session, tmp_path, source):
    """Mutation: the exception back in load_lens."""
    if source == "sample":
        result = session.load_lens(sample="UVProjectionLens")
    else:
        save_optiland_file(_relay(aiming="paraxial"), str(tmp_path / "flag.json"))
        result = session.load_lens(path="flag.json")
    handle = result["handle"]
    assert _mode(session, handle) == "robust"
    assert result["warnings"][0] == ses._AIMING_ON
    assert session._get(handle).obj_space_telecentric


# --- 7 and 8: design -------------------------------------------------------------


GAPS = [
    {"type": "thickness", "surface": 3, "min": 50.0, "max": 130.0},
    {"type": "thickness", "surface": 4, "min": 50.0, "max": 130.0},
    {"type": "thickness", "surface": 7, "min": 60.0, "max": 130.0},
]


def _skill_operand():
    """The operand of the telecentric paragraph, with the primary wavelength in."""
    text = SKILL.read_text(encoding="utf-8")
    (found,) = re.findall(r'`(\{"name": "real_y_intercept".*?\})`', text)
    operand = json.loads(found)
    assert operand["wavelength"] == WAVELENGTHS[1]
    assert operand["target"] == 10.0  # the relay's largest object height
    assert operand["surface_number"] == 1
    assert operand["weight"] == 1
    return operand


def _skill_heavier_weights():
    """The two weights the paragraph names for a miss that is too large."""
    text = SKILL.read_text(encoding="utf-8")
    ((row, image),) = re.findall(
        r'take weight ([\d.]+), then also `"weight": ([\d.]+)` in `default_merit`', text
    )
    return float(row), float(image)


def _skill_miss_bound():
    """The miss over the distance that the paragraph gives for 0.1 degree."""
    text = SKILL.read_text(encoding="utf-8")
    (found,) = re.findall(r"the angle: ([\d.]+) is 0\.1 degree", text)
    bound = float(found)
    assert bound == pytest.approx(math.radians(0.1), rel=0.05)
    return bound


def test_optimize_holds_the_skill_operand(session):
    """Mutations: a target of -10 in the skill; a weight of .03 (the spot wins)."""
    handle = _put(session, _relay(G - 15.0))
    result = session.optimize(
        handle,
        GAPS,
        operands=[_skill_operand()],
        default_merit={"kind": "spot"},
        max_seconds=60,
    )
    assert result["verdict"] == "pass", result["why"]
    lens = session._get(handle)
    assert max(_chief(lens, 0.7), _chief(lens, 1.0)) < 0.1
    assert _said(session.verify_lens(handle)) == []


def test_a_ramp_walks_the_na_of_a_telecentric_lens(session):
    """Mutations: the refusal left in ramp_aperture; a target of -10 in the skill;
    a weight of .03.
    """
    handle = _put(session, _relay())
    result = session.ramp_aperture(
        handle,
        0.06,
        GAPS,
        operands=[_skill_operand()],
        default_merit={"kind": "spot"},
        step=0.005,
        max_seconds=120,
    )
    assert result["reached_target"] is True, result["why"]
    lens = session._get(handle)
    assert _num(lens.aperture.value) == pytest.approx(0.06)
    assert lens.obj_space_telecentric
    assert _said(session.verify_lens(handle)) == []


# at surface 1 the object is 10 mm away, so the spot pulls harder on the chief ray
NEAR = 10.0
NEAR_GAPS = [*GAPS[:2], {"type": "thickness", "surface": 7, "min": 20.0, "max": 420.0}]


def _near_run(session, weight, image):
    """Optimize the relay with a near object, the stop 15 mm off.

    Returns:
        The lens after the run, and the miss of the operand's row in ``merit_now``
        divided by the object distance.
    """
    handle = _put(session, _relay(G - 15.0, distance=NEAR, image=212.4841))
    operand = {**_skill_operand(), "weight": weight}
    result = session.optimize(
        handle,
        NEAR_GAPS,
        operands=[operand],
        default_merit={"kind": "spot", "weight": image},
        max_seconds=90,
    )
    assert result["verdict"] == "pass", result["why"]
    (row,) = [
        r
        for r in result["merit_now"]["rows"]
        if r.get("name") == "real_y_intercept"
    ]
    return session._get(handle), abs(row["value"] - operand["target"]) / NEAR


def test_the_skill_takes_a_heavier_weight_with_a_near_object(session):
    """Mutations in the skill: 1 in place of 3; 0.017 in place of 0.0017."""
    bound = _skill_miss_bound()
    lens, miss = _near_run(session, _skill_operand()["weight"], 1.0)
    assert miss > bound
    assert math.degrees(miss) == pytest.approx(_chief(lens, 1.0), rel=0.05)

    lens, miss = _near_run(session, *_skill_heavier_weights())
    assert miss < bound
    assert max(_chief(lens, 0.7), _chief(lens, 1.0)) < 0.1


# --- 10: set_system and build_lens -----------------------------------------------


def _system(**changes):
    system = {
        "aperture_type": "objectNA",
        "aperture_value": 0.05,
        "field_type": "object_height",
        "fields": [0.0, 7.0, 10.0],
        "wavelengths": list(WAVELENGTHS),
        "primary_index": 1,
    }
    return {**system, **changes}


ENDS = {
    "EPD": {"aperture_type": "EPD", "aperture_value": 5.0},
    "imageFNO": {"aperture_type": "imageFNO", "aperture_value": 12.0},
    "angle": {"field_type": "angle", "fields": [0.0, 1.0, 2.0]},
}


@pytest.mark.parametrize("kind", ENDS)
def test_set_system_takes_the_flag_off(session, kind):
    """Mutation: the flag left."""
    handle = _put(session, _relay())
    result = session.set_system(handle, **_system(**ENDS[kind]))
    assert not session._get(handle).obj_space_telecentric
    assert _said(result) == [OFF_TEXT]
    verified = session.verify_lens(handle)
    assert verified["verdict"] != "refused", verified["why"]
    assert "telecentric" not in verified["why"]


def test_set_system_keeps_the_flag_where_optiland_has_it(session):
    """Mutation: the flag taken off always."""
    handle = _put(session, _relay())
    result = session.set_system(handle, **_system(aperture_value=0.06))
    assert session._get(handle).obj_space_telecentric
    assert _said(result) == []


def test_taking_the_flag_off_alone_is_a_change(session):
    """Mutation: the call refused with [no_effect]."""
    lens = _relay()
    lens.set_aperture("EPD", 5.0)
    handle = _put(session, lens)
    result = session.set_system(
        handle, **_system(aperture_type="EPD", aperture_value=5.0)
    )
    assert not session._get(handle).obj_space_telecentric
    assert _said(result) == [OFF_TEXT]


def test_a_refused_set_system_leaves_the_flag(session, monkeypatch):
    """Mutation: the flag taken off the lens of the handle."""
    handle = _put(session, _relay())

    def fail(*args, **kwargs):
        raise RuntimeError("no check")

    monkeypatch.setattr(session, "check_lens", fail)
    with pytest.raises(ValueError, match=r"^\[optic_refused\] "):
        session.set_system(handle, **_system(**ENDS["EPD"]))
    assert session._get(handle).obj_space_telecentric


ROWS = [
    {"radius": 129.94, "thickness": 2.5, "material": ["SF2", "schott"]},
    {"radius": 44.64, "thickness": 6.0, "material": "N-BK7"},
    {"radius": -61.47, "thickness": G, "material": "air"},
    {"radius": "Infinity", "thickness": G, "material": "air", "is_stop": True},
    {"radius": 61.47, "thickness": 6.0, "material": "N-BK7"},
    {"radius": -44.64, "thickness": 2.5, "material": ["SF2", "schott"]},
    {"radius": -129.94, "thickness": D, "material": "air"},
]


def test_build_lens_keeps_the_flag_where_optiland_has_it(session):
    """Mutation: the flag taken off always in build_lens."""
    handle = _put(session, _relay())
    result = session.build_lens(
        handle, ROWS, system=_system(aperture_value=0.06), object_distance=D
    )
    assert session._get(handle).obj_space_telecentric
    assert _said(result) == []


def test_build_lens_takes_the_flag_off_too(session):
    """Mutation: the step in set_system alone."""
    handle = _put(session, _relay())
    result = session.build_lens(
        handle, ROWS, system=_system(**ENDS["EPD"]), object_distance=D
    )
    assert not session._get(handle).obj_space_telecentric
    assert _said(result) == [OFF_TEXT]
    assert session.verify_lens(handle)["verdict"] != "refused"


def test_build_lens_that_only_takes_the_flag_off_is_a_change(session):
    """Mutation: the build refused with [no_effect]."""
    handle = _put(session, _relay(flag=False))
    system = _system(**ENDS["EPD"])
    session.build_lens(handle, ROWS, system=system, object_distance=D)
    session._get(handle).fields.set_telecentric(True)
    result = session.build_lens(handle, ROWS, system=system, object_distance=D)
    assert not session._get(handle).obj_space_telecentric
    assert _said(result) == [OFF_TEXT]
