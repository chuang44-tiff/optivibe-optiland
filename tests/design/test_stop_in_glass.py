"""A free stop that stands in the glass: the warning and the air metric.

The lens of the table has a free stop, a gap, and a glass whose front face is a
hollow sphere of R -15 mm. Its one field is on the axis, so the beam at that
face is 3.0 mm; a rim of 0.5 mm makes the element 3.5 mm. The mutations each
test catches are named in it.
"""

from __future__ import annotations

import dataclasses
import json
import math
from types import MappingProxyType

import numpy as np
import pytest

from optiland.fileio import save_optiland_file
from optiland.materials import IdealMaterial
from optiland.optic import Optic

pytestmark = pytest.mark.usefixtures("numpy_entry")

from optivibe_optiland.design.criteria import (  # noqa: E402
    Criterion,
    Source,
    SystemSpec,
)
from optivibe_optiland.design.metrics import measure  # noqa: E402
from optivibe_optiland.design.verify import (  # noqa: E402
    Rim,
    trace_beams,
    verify_system,
)
from optivibe_optiland.session import DesignSession  # noqa: E402

INF = math.inf
HALF = Rim(margin_mm=0.5)
ADVICE = "Move the stop, or widen the gap on that side."
FLAT_RING = "edge_rim:"


def G(radius, thickness):
    return (radius, thickness, IdealMaterial(1.5))


def A(radius, thickness):
    return (radius, thickness, None)


def _lens(*rows, stop=1, epd=6.0, field=0.0):
    """Surfaces 1 to n from ``rows``, then the image."""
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
    lens.fields.add(y=0.0)
    if field:
        lens.fields.add(y=field)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _front(gap, radius=-15.0, **kwargs):
    """The free stop, then the gap, then the hollow face."""
    return _lens(A(INF, gap), G(radius, 3.0), A(INF, 20.0), **kwargs)


def _behind(gap, radius=15.0):
    """The mirrored case: the hollow face, the gap, then the free stop."""
    return _lens(G(INF, 3.0), A(radius, gap), A(INF, 20.0), stop=3)


def _sag(radius, height):
    return math.copysign(abs(radius) - math.sqrt(radius**2 - height**2), radius)


def _said(report):
    return [w for w in report.warnings if w.startswith("stop_in_glass:")]


def _text(stop, glass, distance, height, rim):
    tail = ", at the rim" if rim else ""
    return (
        f"stop_in_glass: the free stop at surface {stop} stands in the glass of "
        f"surface {glass}: distance {distance:.4f} mm at {height:.3f} mm{tail}. {ADVICE}"
    )


@pytest.mark.parametrize(
    ("gap", "rim", "distance"),
    [
        # caught: under 0 left out, less than 0 only
        (0.1, None, -0.2030),
        (0.1, HALF, -0.3140),
        # caught: read at the opening of the stop
        (0.4, None, 0.0970),
        (0.4, HALF, -0.0140),
        (1.0, None, 0.6970),
        (1.0, HALF, 0.5860),
    ],
)
def test_the_table_of_the_hollow_face_behind_the_stop(gap, rim, distance):
    report = verify_system(_front(gap), rim=rim)
    assert report.semi_diameters[2] == pytest.approx(3.0, abs=1e-6)
    height = 3.5 if rim else 3.0
    exact = gap + _sag(-15.0, height)
    assert exact == pytest.approx(distance, abs=5e-4)
    want = [_text(1, 2, exact, height, rim)] if distance <= 0 else []
    assert _said(report) == want
    # caught: a failed check
    assert report.verdict == "pass", report.why
    assert not [c for c in report.checks if "stop" in c.name]


@pytest.mark.parametrize("rim", [None, HALF], ids=["beam", "rim"])
def test_a_hollow_face_before_the_stop(rim):
    """Caught: only the next surface asked."""
    report = verify_system(_behind(0.1), rim=rim)
    beam = max(report.semi_diameters[2], 0.0)
    height = beam + 0.5 if rim else beam
    distance = 0.1 - _sag(15.0, height)
    assert _said(report) == [_text(3, 1, distance, height, rim)]


def test_the_stop_between_two_hollow_faces_warns_on_each_side():
    lens = _lens(
        G(INF, 3.0), A(15.0, 0.1), A(INF, 0.1), G(-15.0, 3.0), A(INF, 20.0), stop=3
    )
    report = verify_system(lens)
    front = report.semi_diameters[2]
    back = report.semi_diameters[4]
    assert _said(report) == [
        _text(3, 1, 0.1 - _sag(15.0, front), front, None),
        _text(3, 4, 0.1 + _sag(-15.0, back), back, None),
    ]


def test_a_flat_face_at_no_distance_warns():
    """Caught: less than 0 only."""
    lens = _lens(A(INF, 0.0), G(INF, 3.0), A(-30.0, 20.0))
    (said,) = _said(verify_system(lens))
    assert "distance 0.0000 mm" in said


def test_a_dummy_between_stop_and_glass_is_passed_over():
    lens = _lens(A(INF, 0.05), A(INF, 0.05), G(-15.0, 3.0), A(INF, 20.0))
    assert _said(verify_system(lens)) == [
        _text(1, 3, 0.1 + _sag(-15.0, 3.0), 3.0, None)
    ]


def test_a_dummy_in_front_of_a_stop_behind_the_glass_is_passed_over():
    """Caught: only the surface before the stop asked."""
    lens = _lens(G(INF, 3.0), A(15.0, 0.05), A(INF, 0.05), A(INF, 20.0), stop=4)
    report = verify_system(lens)
    beam = report.semi_diameters[2]
    assert _said(report) == [_text(4, 1, 0.1 - _sag(15.0, beam), beam, None)]


def test_a_curved_stop_counts_as_flat():
    """Caught: the stop's own sag."""
    lens = _lens(A(15.0, 0.1), G(-15.0, 3.0), A(INF, 20.0))
    assert _said(verify_system(lens)) == [
        _text(1, 2, 0.1 + _sag(-15.0, 3.0), 3.0, None)
    ]


def test_the_height_told_is_the_cut_not_the_size_of_the_glass():
    """Caught: the size told as the place."""
    lens = _front(0.1)
    report = verify_system(lens)
    assert report.semi_diameters[3] > 3.05
    assert "at 3.000 mm" in _said(report)[0]


def test_a_wider_other_face_does_not_move_the_cut():
    report = verify_system(_front(0.1), at_least={3: 6.0})
    assert _said(report) == [_text(1, 2, 0.1 + _sag(-15.0, 3.0), 3.0, None)]


@pytest.mark.parametrize("rim", [None, HALF], ids=["beam", "rim"])
def test_a_merged_size_moves_the_cut_of_a_hollow_face(rim):
    """Caught: the sizes of one position."""
    report = verify_system(_front(0.1), at_least={2: 4.0}, rim=rim)
    height = 4.5 if rim else 4.0
    assert _said(report) == [_text(1, 2, 0.1 + _sag(-15.0, height), height, rim)]


@pytest.mark.parametrize(
    "lens",
    [
        lambda: _front(0.1, radius=15.0),
        # caught: a stop on a glass asked for the glass on its other side
        lambda: _lens(G(INF, 3.0), A(INF, 0.1), G(-15.0, 3.0), A(INF, 20.0), stop=2),
        lambda: _lens(G(INF, 3.0), A(15.0, 0.1), G(INF, 3.0), A(INF, 20.0), stop=3),
        # caught: a stop with a medium on one side asked
        lambda: _lens((INF, 0.1, IdealMaterial(1.33)), G(-15.0, 3.0), A(INF, 20.0)),
        # caught: a mirror asked
        lambda: _lens(A(INF, 0.1), G(-15.0, 3.0), A(INF, 5.0), (INF, -4.0, "mirror")),
        # caught: a failed trace asked
        lambda: _lens(A(INF, 0.0), G(INF, 3.0), A(INF, 2.0), G(2.0, 3.0), A(INF, 9.0)),
    ],
    ids=[
        "bulging",
        "stop_on_a_back",
        "stop_on_a_front",
        "medium",
        "mirror",
        "failed_trace",
    ],
)
def test_no_warning(lens):
    assert _said(verify_system(lens())) == []


@pytest.mark.parametrize("rim", [None, HALF], ids=["beam", "rim"])
@pytest.mark.parametrize("side", ["object", "image"])
def test_a_medium_at_the_object_or_the_image_is_no_element(side, rim):
    """Caught: the space before surface 1 or behind the image taken for a glass."""
    water = IdealMaterial(1.33)
    if side == "object":
        lens = _lens(A(INF, 0.1), A(INF, 0.1), G(-15.0, 3.0), A(INF, 20.0), stop=2)
        lens.surfaces[0].material_post = water
        glasses = [3]
    else:
        lens = _lens(G(INF, 3.0), A(15.0, 0.1), A(INF, 0.1), A(INF, 20.0), stop=3)
        lens.surfaces[-1].material_post = water
        glasses = [1]
    report = verify_system(lens, rim=rim)
    spaces = [(2, 3)]
    assert [(s.first, s.last) for s in report.stop_spaces] == (spaces if rim else [])
    assert "trace" in [c.name for c in report.checks if c.verdict == "pass"]
    said = _said(report)
    assert [f"the glass of surface {k}:" in w for k, w in zip(glasses, said)] == [True]
    assert len(said) == 1


def test_the_cases_with_no_warning_are_what_they_say():
    mirror = verify_system(
        _lens(A(INF, 0.1), G(-15.0, 3.0), A(INF, 5.0), (INF, -4.0, "mirror"))
    )
    assert "trace" in [c.name for c in mirror.checks if c.verdict == "pass"]
    failed = verify_system(
        _lens(A(INF, 0.0), G(INF, 3.0), A(INF, 2.0), G(2.0, 3.0), A(INF, 9.0))
    )
    assert failed.verdict == "fail"
    assert "trace" not in [c.name for c in failed.checks if c.verdict == "pass"]


@pytest.mark.parametrize("rim", [None, HALF], ids=["beam", "rim"])
def test_a_face_without_a_sag_at_its_cut_says_nothing_of_the_stop(rim):
    """Caught: ``not distance > 0``; no NaN and no exception."""
    lens = _lens(A(INF, 0.1), G(4.0, 3.0), A(INF, 20.0))
    report = verify_system(lens, at_least={2: 4.5, 3: 4.5}, rim=rim)
    assert _said(report) == []
    assert not [w for w in report.warnings if "nan" in w.lower()]


def test_a_face_without_a_beam_says_nothing_of_the_stop():
    """Caught: a hollow face without a beam taken for a bulging one."""
    lens = _front(0.1)
    traced = trace_beams(lens)
    radii = MappingProxyType({**traced.radii, 2: 0.0})
    report = verify_system(lens, beams=dataclasses.replace(traced, radii=radii))
    assert _said(report) == []


# --- min_edge_air_mm ------------------------------------------------------------


def _spec(rim):
    return SystemSpec(
        aperture_type="EPD",
        aperture_value=6.0,
        aperture_rel_tol=0.02,
        field_type="angle",
        field_max_deg=1.0,
        field_rel_tol=0.005,
        wavelengths_um=(0.55,),
        primary_wavelength_um=0.55,
        wavelength_weights=(1.0,),
        rim=rim,
    )


AIR = Criterion(
    id="r",
    metric="min_edge_air_mm",
    field_fraction=None,
    sample=MappingProxyType({}),
    comparator="ge",
    threshold=0.0,
    klass="required",
    sources=(Source("acceptance", "q"),),
    note="",
)


@pytest.mark.parametrize(
    "lens",
    [
        lambda: _front(1.0),
        lambda: _lens(A(INF, 0.5), A(INF, 0.5), G(-15.0, 3.0), A(INF, 20.0)),
    ],
    ids=["one_element", "beside_a_dummy"],
)
def test_the_air_metric_counts_a_free_stop_with_a_rim(lens):
    """Caught: the stop left out; summed with one."""
    glass = 2 if len(lens().surfaces.surfaces) == 5 else 3
    measured = measure(lens(), AIR, _spec(HALF))
    assert measured.value == pytest.approx(1.0 + _sag(-15.0, 3.5)), measured.why
    assert measured.basis == (
        f"air between the free stop at surface 1 and the glass of surface {glass} "
        "at 3.500 mm, at a rim of beam + 0.5 mm"
    )


def test_the_air_metric_names_the_glass_in_front_of_the_stop():
    """Caught: the back face told for the glass."""
    measured = measure(_behind(1.0), AIR, _spec(HALF))
    assert measured.value == pytest.approx(1.0 - _sag(15.0, 3.5)), measured.why
    assert measured.basis == (
        "air between the free stop at surface 3 and the glass of surface 1 at "
        "3.500 mm, at a rim of beam + 0.5 mm"
    )


def test_a_report_s_rim_counts_the_free_stop_for_a_brief_without_one():
    """Caught: the system's rim asked although a report is given."""
    lens = _front(1.0)
    report = verify_system(lens, rim=HALF)
    measured = measure(lens, AIR, _spec(None), report=report)
    assert measured.value == pytest.approx(1.0 + _sag(-15.0, 3.5)), measured.why


def test_the_air_metric_without_a_rim_does_not_count_the_stop():
    measured = measure(_front(1.0), AIR, _spec(None))
    assert measured.value is None
    assert measured.why == "the lens has no air space between two elements"


def test_a_face_without_a_sag_refuses_the_air_metric():
    lens = _lens(A(INF, 1.0), G(4.0, 3.0), A(INF, 20.0))
    measured = measure(lens, AIR, _spec(Rim(margin_mm=1.5)))
    assert measured.value is None
    assert measured.why == (
        "air between the free stop at surface 1 and the glass of surface 2 has no "
        "edge and could be the smallest; see verify_lens"
    )


def test_the_air_metric_without_a_rim_keeps_the_stop_summed():
    lens = _lens(
        G(INF, 3.0), A(15.0, 0.5), A(INF, 0.5), G(-15.0, 3.0), A(INF, 20.0), stop=3
    )
    plain = measure(lens, AIR, _spec(None))
    assert "over the stop at semi-diameter" in plain.basis
    rimmed = measure(lens, AIR, _spec(HALF))
    beams = verify_system(lens).semi_diameters
    before = 0.5 - _sag(15.0, beams[2] + 0.5)
    behind = 0.5 + _sag(-15.0, beams[4] + 0.5)
    assert rimmed.value == pytest.approx(min(before, behind))
    assert rimmed.value < plain.value
    assert "free stop" in rimmed.basis


# --- the tools ------------------------------------------------------------------


def _load(tmp_path, gap, name="lens.json"):
    lens = _lens(A(INF, gap), G(-15.0, 3.0), A(-40.0, 20.0), field=1.0)
    save_optiland_file(lens, str(tmp_path / name))
    session = DesignSession(tmp_path)
    return session, session.load_lens(path=name)["handle"]


def _stop_words(warnings):
    return [w for w in warnings if "stop_in_glass:" in w or FLAT_RING in w]


def _positions():
    return [{"name": "a", "gaps": {"1": 0.1}}, {"name": "b", "gaps": {"1": 0.15}}]


# changes the hollow face, and with it the distance in the warning
HOLLOW = {
    "variables": [{"type": "radius", "surface": 2}],
    "operands": [{"name": "f2", "target": -40.0}],
    "floors": None,
}


@pytest.mark.parametrize("zoom", [False, True], ids=["plain", "zoom"])
def test_optimize_hands_the_warning_on(tmp_path, zoom):
    """Caught: the warnings of the check before the run."""
    session, handle = _load(tmp_path, 0.1)
    if zoom:
        session.set_zoom(handle, _positions())
    run = dict(HOLLOW)
    if zoom:
        run["operands"] = [dict(HOLLOW["operands"][0], position=k) for k in (0, 1)]
    before = _stop_words(session.verify_lens(handle)["warnings"])
    result = session.optimize(handle, **run)
    json.dumps(result, allow_nan=False)
    assert result["verdict"] == "pass", result["why"]
    kept = _stop_words(session.verify_lens(handle)["warnings"])
    assert before and kept and kept != before
    assert _stop_words(result["warnings"]) == kept


def test_a_ramp_hands_the_warning_on(tmp_path):
    session, handle = _load(tmp_path, 0.1)
    before = _stop_words(session.verify_lens(handle)["warnings"])
    result = session.ramp_aperture(handle, 6.2, step=0.2, **HOLLOW)
    json.dumps(result, allow_nan=False)
    kept = _stop_words(session.verify_lens(handle)["warnings"])
    assert before and kept and kept != before
    assert _stop_words(result["warnings"]) == kept


def test_grade_reads_a_brief_s_rim(tmp_path):
    session, handle = _load(tmp_path, 0.4)
    brief = {
        "task_id": "t",
        "system": {
            "aperture_type": "EPD",
            "aperture_value": 6.0,
            "aperture_rel_tol": 0.02,
            "field_type": "angle",
            "field_max_deg": 1.0,
            "field_rel_tol": 0.005,
            "wavelengths_um": [0.55],
            "primary_wavelength_um": 0.55,
            "require_real_glass": False,
            "rim": {"margin_mm": 0.5},
        },
        "criteria": [
            {
                "id": "air",
                "metric": "min_edge_air_mm",
                "comparator": "ge",
                "threshold": 0.0,
                "class": "required",
                "sources": [{"section": "acceptance", "quote": "q"}],
                "note": "",
            }
        ],
    }
    (tmp_path / "c.json").write_text(json.dumps(brief), encoding="utf-8")
    result = session.grade(handle, "c.json")
    json.dumps(result, allow_nan=False)
    assert result["rim"] == {"margin_mm": 0.5, "ratio": 1.0}
    assert result["verdict"] == "fail"
    (row,) = result["rows"]
    assert row["value"] < 0
    assert any(w.startswith("stop_in_glass:") for w in result["system"]["warnings"])
    assert "rim" not in result["system"]

    brief["system"].pop("rim")
    (tmp_path / "d.json").write_text(json.dumps(brief), encoding="utf-8")
    assert "rim" not in session.grade(handle, "d.json")

    brief["system"]["rim"] = {"ratio": 0.9}
    (tmp_path / "f.json").write_text(json.dumps(brief), encoding="utf-8")
    assert session.grade(handle, "f.json")["rim"] == {"margin_mm": 0.0, "ratio": 0.9}

    brief["system"]["rim"] = {"margin_mm": 0.5}
    (tmp_path / "e.json").write_text(json.dumps(brief), encoding="utf-8")
    session.set_zoom(handle, _positions())
    zoomed = session.grade(handle, "e.json")
    assert zoomed["rim"] == {"margin_mm": 0.5, "ratio": 1.0}
