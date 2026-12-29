"""The graded metric ``min_edge_glass_mm``: verify's own edge numbers.

The mutations each test catches are named in it.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

pytest.importorskip("mcp")

from optiland.optic import Optic  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402

from optivibe_optiland import assess  # noqa: E402
from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design import Criteria, grade  # noqa: E402
from optivibe_optiland.design import metrics as design_metrics  # noqa: E402
from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.design.criteria import (  # noqa: E402
    Criterion,
    parse_criteria,
)
from optivibe_optiland.design.fold import FOLD_FIX, fold_note  # noqa: E402
from optivibe_optiland.design.verify import verify_system  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_folded_lens import _fold90, _put  # noqa: E402
from test_zoom import _zoom  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

EDGE = "min_edge_glass_mm"
INF = np.inf


def _lens(rows, *, epd, field=1.0):
    """A lens of (radius, thickness, material) rows, the stop on surface 1."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=INF)
    for k, (radius, thickness, material) in enumerate(rows, start=1):
        lens.surfaces.add(
            index=k,
            radius=radius,
            thickness=thickness,
            material=material,
            is_stop=k == 1,
        )
    lens.surfaces.add(index=len(rows) + 1)
    lens.set_aperture("EPD", epd)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.fields.add(y=field)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _triplet():
    lens = CookeTriplet()
    lens.updater.set_thickness(float(np.ravel(lens.surfaces[5].thickness)[0]) - 0.3, 5)
    return lens


def _doublet():
    return _lens(
        [(200.0, 8.0, "N-F2"), (40.0, 2.5, "N-BK7"), (-80.0, 40.0, "air")], epd=14.0
    )


def _negative():
    return _lens(
        [
            (INF, 8.0, "N-BK7"),
            (INF, 3.0, "air"),
            (20.0, 1.0, "N-BK7"),
            (-20.0, 30.0, "air"),
        ],
        epd=14.0,
    )


def _plate_and_hollow():
    """A thick plate, then an element whose back face ends early on a big beam."""
    return _lens(
        [(INF, 15.0, "N-BK7"), (INF, 3.0, "air"), (50.0, 2.0, "N-BK7"), (18.0, 30.0, "air")],
        epd=1.0,
    )


def _noglass():
    return _lens([(INF, 5.0, "air"), (INF, 30.0, "air")], epd=5.0)


def _element(thickness):
    return _lens([(50.0, thickness, "N-BK7"), (-50.0, 40.0, "air")], epd=10.0)


def _edges(report):
    """(surface, value) from the sentences of the edge checks of a report."""
    found = {}
    for check in report.checks:
        match = re.match(r"edge_thickness_s(\d+)$", check.name)
        if match:
            number = re.match(r"edge thickness (-?[\d.]+) mm", check.why)
            found[int(match[1])] = float(number[1])
    return found


def _tuned(edge):
    """One element whose edge verify reads as ``edge``."""
    thickness = 3.0
    for _ in range(8):
        value = min(_edges(verify_system(_element(thickness))).values())
        thickness += edge - value
    return _element(thickness)


def _row(metric=EDGE, comparator="ge", threshold=0.0, fraction=None, cid="edge"):
    return Criterion(
        id=cid,
        metric=metric,
        field_fraction=fraction,
        sample={},
        comparator=comparator,
        threshold=threshold,
        klass="required",
        sources=(),
        note="",
    )


def _graded(lens, *rows, at_least=None):
    system = assess._system_from_lens(lens)
    return grade(lens, Criteria("t", system, rows or (_row(),), None), at_least)


def _strict(value):
    json.dumps(value, allow_nan=False)
    return value


def _count_verifies(monkeypatch):
    calls = []
    real = design_verify._thickness_checks

    def counted(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(design_verify, "_thickness_checks", counted)
    return calls


# --- the value is verify's ---------------------------------------------------------


@pytest.mark.parametrize(
    ("build", "surface", "sizes"),
    [
        (_triplet, 5, None),
        (_doublet, 2, None),
        (_plate_and_hollow, 3, {3: 20.57, 4: 17.06}),
        (_negative, 3, None),
    ],
    ids=["triplet", "cemented doublet", "flat rim", "negative edge"],
)
def test_the_value_is_the_smallest_edge_verify_shows(build, surface, sizes):
    """Mutations: max for min; the last glass left out; bfd_mm fallen through to."""
    lens = build()
    report = verify_system(lens, at_least=sizes)
    edges = _edges(report)
    assert min(edges, key=edges.get) == surface
    assert surface != min(edges)  # the thinnest is not the first glass
    measured = design_metrics.measure(
        lens, _row(), assess._system_from_lens(lens), report=report
    )
    assert measured.value == pytest.approx(edges[surface], abs=5e-5), measured.why
    (entry,) = [e for e in report.glass_edges if e.surface == surface]
    assert entry.edge_mm == measured.value
    assert measured.basis == (
        f"edge of the element at surface {surface}, {entry.where}; of the beam, a "
        "mounting rim is not included"
    )
    check = {c.name: c.why for c in report.checks}[f"edge_thickness_s{surface}"]
    assert entry.where in check
    assert [e.surface for e in report.glass_edges] == sorted(edges)


def test_the_flat_rim_is_named_as_the_check_names_it():
    lens = _plate_and_hollow()
    report = verify_system(lens, at_least={3: 20.57, 4: 17.06})
    measured = design_metrics.measure(
        lens, _row(), assess._system_from_lens(lens), report=report
    )
    assert measured.basis.startswith(
        "edge of the element at surface 3, with a flat rim on surface 4; "
    )


def test_measure_without_a_report_gives_the_same_value():
    """Mutation: measure() without a report refuses."""
    lens = _triplet()
    system = assess._system_from_lens(lens)
    with_report = design_metrics.measure(
        lens, _row(), system, report=verify_system(lens)
    )
    without = design_metrics.measure(lens, _row(), system)
    assert without == with_report
    assert without.value == pytest.approx(min(_edges(verify_system(lens)).values()), abs=5e-5)


# --- a zoom ------------------------------------------------------------------------


def _zoom_system_file(tmp_path, floor):
    document = {
        "task_id": "t",
        "approved_by": None,
        "system": {
            "aperture_type": "FNO",
            "aperture_value": 5.0,
            "aperture_rel_tol": 0.02,
            "field_type": "angle",
            "field_max_deg": 3.0,
            "field_rel_tol": 0.01,
            "wavelengths_um": [0.4861, 0.5876, 0.6563],
            "primary_wavelength_um": 0.5876,
            "require_real_glass": False,
        },
        "criteria": [
            {
                "id": "edge",
                "metric": EDGE,
                "class": "required",
                "comparator": "ge",
                "threshold": floor,
                "sources": [{"section": "s", "quote": "q"}],
            }
        ],
    }
    (tmp_path / "c.json").write_text(json.dumps(document), encoding="utf-8")


def _zoom_edges(session, handle):
    """Position 0's smallest edge with its own beam, and with all positions'."""
    sizes, _, _, _ = session._zoom_sizes(handle)
    lens, _ = session._position(handle, 0)
    own = min(_edges(verify_system(lens)).values())
    merged = min(_edges(verify_system(lens, None, sizes)).values())
    assert merged < own - 0.3  # another position's beam decides
    return merged


def test_evaluate_on_a_zoom_judges_with_the_largest_beam(tmp_path):
    """Mutation: at_least dropped in evaluate."""
    session = DesignSession(tmp_path)
    handle = _zoom(session)
    merged = _zoom_edges(session, handle)
    result = _strict(session.evaluate(handle, [EDGE]))
    (row,) = result["rows"]
    assert row["value"] == pytest.approx(merged, abs=5e-5), row["why"]
    assert result["position"]["index"] == 0
    assert result["largest_semi_diameters"] == (
        session.verify_lens(handle, position=0)["largest_semi_diameters"]
    )
    without = _strict(session.evaluate(handle, ["efl_mm"]))
    assert "largest_semi_diameters" not in without


def test_grade_on_a_zoom_judges_with_the_largest_beam(tmp_path):
    """Mutation: at_least dropped in grade."""
    session = DesignSession(tmp_path)
    handle = _zoom(session)
    merged = _zoom_edges(session, handle)
    _zoom_system_file(tmp_path, merged + 0.1)
    result = _strict(session.grade(handle, "c.json"))
    (row,) = result["rows"]
    assert row["value"] == pytest.approx(merged, abs=5e-5), row["why"]
    assert row["verdict"] == "fail"


def test_a_zoom_says_real_aiming_once(tmp_path, monkeypatch):
    """Mutations: the current position named in zoom_sizes too; no zoom_sizes."""
    session = DesignSession(tmp_path)
    handle = _zoom(session)
    monkeypatch.setattr(
        design_verify,
        "_aimed_radii",
        lambda *args: ({}, False, "real_aiming: a made-up reason."),
    )
    warnings = _strict(session.evaluate(handle, [EDGE], position=1))["warnings"]
    assert warnings[0] == "real_aiming: a made-up reason."
    assert warnings[-1] == (
        "zoom_sizes: wide, tele: only the sizes of the paraxial aiming, whose beam "
        "can be narrower."
    )
    assert len(warnings) == 2


def test_evaluate_on_a_zoom_takes_the_rays_of_its_own_position(tmp_path, monkeypatch):
    """Mutation: the rays of position 0 at every position."""
    session = DesignSession(tmp_path)
    handle = _zoom(session)
    real = design_verify._aimed_radii

    def fails_at_mid(lens, *args):
        # only position 1, "mid", has this gap after surface 2
        if float(np.ravel(lens.surfaces[2].thickness)[0]) == 12.0:
            return {}, False, "real_aiming: a made-up reason."
        return real(lens, *args)

    monkeypatch.setattr(design_verify, "_aimed_radii", fails_at_mid)
    mid = _strict(session.evaluate(handle, [EDGE], position=1))["warnings"]
    assert "real_aiming: a made-up reason." in mid
    tele = _strict(session.evaluate(handle, [EDGE], position=2))["warnings"]
    assert "real_aiming: a made-up reason." not in tele


def test_evaluate_on_a_folded_zoom_traces_no_position(tmp_path, monkeypatch):
    """Mutation: the fold not asked before the positions are traced."""
    session = DesignSession(tmp_path)
    handle = _zoom(session)
    # set_zoom takes no folded lens, so the fold is said of an unfolded one
    for module in (ses, assess, design_metrics):
        monkeypatch.setattr(module, "fold_note", lambda lens: "it is turned")

    def traced(*args):
        raise AssertionError("traced")

    monkeypatch.setattr(DesignSession, "_zoom_sizes", traced)
    calls = _count_verifies(monkeypatch)
    result = _strict(session.evaluate(handle, [EDGE], position=1))
    (row,) = result["rows"]
    assert (row["value"], row["why"]) == (None, "it is turned")
    assert "largest_semi_diameters" not in result
    assert calls == []


# --- grade -------------------------------------------------------------------------


def test_grade_fails_a_floor_that_verify_passes():
    """Mutation: the report not passed on and verify called without at_least."""
    thin, thick = _tuned(0.65), _tuned(0.75)
    assert verify_system(thin).verdict == "pass"
    (row,) = _graded(thin, _row(threshold=0.7)).rows
    assert (row.verdict, row.value) == ("fail", pytest.approx(0.65, abs=1e-3)), row.why
    (row,) = _graded(thick, _row(threshold=0.7)).rows
    assert (row.verdict, row.value) == ("pass", pytest.approx(0.75, abs=1e-3))
    evaluated = assess.evaluate_result(thin, [EDGE])["rows"][0]
    assert evaluated["value"] == _graded(thin).rows[0].value
    assert evaluated["unit"] == "mm"


@pytest.mark.parametrize(
    ("comparator", "threshold", "verdict"),
    [
        ("le", 0.7, "pass"),
        ("le", 0.6, "fail"),
        ("within", (0.6, 0.7), "pass"),
        ("within", (0.7, 0.8), "fail"),
    ],
)
def test_grade_compares_both_ways(comparator, threshold, verdict):
    (row,) = _graded(_tuned(0.65), _row(comparator=comparator, threshold=threshold)).rows
    assert row.verdict == verdict, row.why


def test_grade_with_at_least_reads_the_larger_beam():
    """Mutation: the report not passed on to the rows."""
    lens = _element(3.0)
    plain = _graded(lens).rows[0].value
    large = _graded(lens, at_least={1: 8.0, 2: 8.0}).rows[0].value
    assert large < plain - 0.5


def test_a_field_fraction_is_refused_by_the_file():
    document = {
        "task_id": "t",
        "approved_by": None,
        "system": {
            "aperture_type": "EPD",
            "aperture_value": 5.0,
            "field_type": "angle",
            "field_max_deg": 1.0,
            "wavelengths_um": [0.55],
            "primary_wavelength_um": 0.55,
        },
        "criteria": [
            {
                "id": "edge",
                "metric": EDGE,
                "class": "required",
                "field_fraction": 1.0,
                "comparator": "ge",
                "threshold": 0.7,
                "sources": [{"section": "s", "quote": "q"}],
            }
        ],
    }
    with pytest.raises(ValueError, match="scalar metric min_edge_glass_mm"):
        parse_criteria(json.dumps(document))


def test_grade_verifies_once(monkeypatch):
    """Mutation: the report not passed on."""
    calls = _count_verifies(monkeypatch)
    _graded(_triplet(), _row(), _row(cid="again"))
    assert len(calls) == 1


def test_evaluate_verifies_once_for_a_metric_named_twice(monkeypatch):
    """Mutation: the report not passed on."""
    calls = _count_verifies(monkeypatch)
    result = assess.evaluate_result(_triplet(), [EDGE, EDGE])
    assert len(calls) == 1
    first, second = result["rows"]
    assert first["value"] is not None
    assert first == second


# --- the refusals ------------------------------------------------------------------


def _refused_in_both(lens, why):
    (row,) = assess.evaluate_result(lens, [EDGE])["rows"]
    assert (row["value"], row["code"]) == (None, "metric_refused")
    assert row["why"] == why
    (row,) = _graded(lens).rows
    assert (row.value, row.verdict) == (None, "refused")
    assert row.why == why


def test_a_lens_without_glass_is_refused():
    """Mutation: only an empty list checked."""
    _refused_in_both(_noglass(), "the lens has no glass")


def test_a_folded_lens_is_refused_and_not_traced(monkeypatch):
    """Mutations: evaluate verifies a folded lens; the fold check skipped."""
    lens = _fold90()
    calls = _count_verifies(monkeypatch)
    result = assess.evaluate_result(lens, [EDGE])
    assert calls == []
    (row,) = result["rows"]
    assert row["value"] is None
    why = fold_note(lens)
    assert row["why"] == why
    assert row["fix"] == FOLD_FIX
    assert not [w for w in result["warnings"] if w.startswith(("real_aiming", "edge_rim"))]
    (row,) = _graded(lens).rows
    assert (row.value, row.why) == (None, why)


def test_one_glass_without_a_value_is_named(monkeypatch):
    """Mutations: the glasses without a value left out; only an empty list checked.

    The sag raises at the second of three elements.
    """
    lens = CookeTriplet()
    real = design_verify._common_edge

    def raising(surfaces, k, t, height):
        if k == 3:
            raise ValueError("no sag")
        return real(surfaces, k, t, height)

    monkeypatch.setattr(design_verify, "_common_edge", raising)
    report = verify_system(lens)
    assert [e.edge_mm is None for e in report.glass_edges] == [False, True, False]
    (row,) = assess.evaluate_result(lens, [EDGE])["rows"]
    assert row["value"] is None
    assert row["why"] == (
        "the element at surface 3 has no edge thickness and could be the thinnest; "
        "see verify_lens"
    )


@pytest.mark.parametrize(
    ("front", "sizes"),
    [(INF, {1: 20.57, 2: 12.0}), (20.0, {1: 25.0, 2: 25.0})],
    ids=["one face without a sag", "both faces without a sag"],
)
def test_an_edge_that_is_not_finite_has_no_value(front, sizes):
    """Mutation: a NaN kept as the value."""
    lens = _lens([(front, 12.0, "N-BK7"), (-20.0, 30.0, "air")], epd=1.0)
    report = verify_system(lens, at_least=sizes)
    assert [e.edge_mm for e in report.glass_edges] == [None]
    measured = design_metrics.measure(
        lens, _row(), assess._system_from_lens(lens), report=report
    )
    assert measured.value is None
    assert measured.why.startswith("the element at surface 1 has no edge thickness")


def test_a_centre_of_0_has_no_value_and_a_failed_trace_no_edges():
    """Mutation: edges kept when a trace failed."""
    lens = _lens([(50.0, 4.0, "N-BK7"), (-50.0, 30.0, "air")], epd=5.0)
    lens.surfaces[1].thickness = 0.0
    edges = []
    checks, _ = design_verify._thickness_checks(lens, [1], {1: 1.0, 2: 1.0}, edges)
    assert [(e.surface, e.edge_mm, e.where) for e in edges] == [(1, None, "")]
    assert checks[0].name == "center_thickness_s1"
    edges = []
    design_verify._thickness_checks(lens, [1], None, edges)
    assert edges == []


@pytest.mark.parametrize(
    ("rows", "epd", "check"),
    [
        (
            [(50.0, 4.0, "N-BK7"), (-50.0, 3.0, "air"), (60.0, -0.5, "N-BK7"), (-60.0, 30.0, "air")],
            6.0,
            "check_system_OPT010",
        ),
        ([(INF, 4.0, "N-BK7"), (-10.0, 30.0, "air")], 18.0, "trace_nonfinite"),
    ],
    ids=["check_system fails", "the trace fails"],
)
def test_a_report_without_a_trace_gives_its_why(rows, epd, check):
    """Mutation: the report's why replaced by "the lens has no glass"."""
    lens = _lens(rows, epd=epd)
    report = verify_system(lens)
    assert check in [c.name for c in report.checks]
    assert report.glass_edges == ()
    (row,) = assess.evaluate_result(lens, [EDGE])["rows"]
    assert row["value"] is None
    assert row["why"] == report.why


def test_the_report_field_is_not_in_the_json_of_the_tools(tmp_path):
    session = DesignSession(tmp_path)
    handle = _put(session, _triplet())
    result = session.verify_lens(handle)
    assert "glass_edges" not in json.dumps(result)
    graded = assess.grade_result(
        _triplet(),
        json.dumps(
            {
                "task_id": "t",
                "approved_by": None,
                "system": {
                    "aperture_type": "EPD",
                    "aperture_value": 10.0,
                    "aperture_rel_tol": 0.02,
                    "field_type": "angle",
                    "field_max_deg": 20.0,
                    "field_rel_tol": 0.01,
                    "wavelengths_um": [0.48, 0.55, 0.65],
                    "primary_wavelength_um": 0.55,
                },
                "criteria": [
                    {
                        "id": "edge",
                        "metric": EDGE,
                        "class": "required",
                        "comparator": "ge",
                        "threshold": 0.5,
                        "sources": [{"section": "s", "quote": "q"}],
                    }
                ],
            }
        ).encode(),
        "c.json",
    )
    assert "glass_edges" not in json.dumps(graded)


# --- evaluate ----------------------------------------------------------------------


def test_evaluate_without_the_metric_traces_nothing_more(tmp_path, monkeypatch):
    """Mutations: always verified; _zoom_sizes always called."""
    session = DesignSession(tmp_path)
    handle = _zoom(session)
    calls = _count_verifies(monkeypatch)
    sized = []
    real = DesignSession._zoom_sizes
    monkeypatch.setattr(
        DesignSession,
        "_zoom_sizes",
        lambda self, h: sized.append(h) or real(self, h),
    )
    session.evaluate(handle, ["efl_mm"])
    assert (calls, sized) == ([], [])
    for arguments, code in [
        (([EDGE, "mtf_poly"],), "bad_input"),
        (([EDGE, "nonsense"],), "unknown_name"),
        (([EDGE], [2.0]), "out_of_range"),
        (([EDGE], None, [-1.0]), "out_of_range"),
    ]:
        with pytest.raises(ValueError, match=rf"^\[{code}\] "):
            session.evaluate(handle, *arguments)
    assert (calls, sized) == ([], [])
    session._lenses[handle].surfaces[session._lenses[handle].surfaces.stop_index].is_stop = False
    with pytest.raises(ValueError, match=r"^\[no_stop\] "):
        session.evaluate(handle, [EDGE])
    assert (calls, sized) == ([], [])


def _rim_and_aiming(monkeypatch):
    monkeypatch.setattr(
        design_verify,
        "_aimed_radii",
        lambda *args: (
            {3: 20.57, 4: 17.06},
            False,
            "real_aiming: a made-up reason.",
        ),
    )


def test_evaluate_passes_on_real_aiming_and_edge_rim(monkeypatch):
    """Mutation: the report's warnings dropped."""
    _rim_and_aiming(monkeypatch)
    warnings = assess.evaluate_result(_plate_and_hollow(), [EDGE])["warnings"]
    assert [w.split(":")[0] for w in warnings] == ["edge_rim", "real_aiming"]


@pytest.mark.parametrize("failed", [True, False])
def test_evaluate_gives_the_aiming_warning_the_real_aiming_flag(monkeypatch, failed):
    """Mutation: the flag not passed, so that robust aiming is advised."""
    lens = _element(3.0)
    if failed:
        _rim_and_aiming(monkeypatch)
    monkeypatch.setattr(assess, "_compare_aimed", lambda *args: (None, ["x"]))
    warnings = assess.evaluate_result(lens, [EDGE, "rms_spot_um"])["warnings"]
    (aiming,) = [w for w in warnings if w.startswith("ray_aiming:")]
    assert ('ray_aiming "robust"' in aiming) is not failed
    assert ("see real_aiming" in aiming) is failed


def test_the_tool_takes_seventeen_metrics_and_refuses_eighteen():
    """Mutation: the count left at 13."""
    lens = _triplet()
    assert len(assess.evaluate_result(lens, ["efl_mm"] * 17)["rows"]) == 17
    with pytest.raises(ValueError, match=r"^\[bad_input\] .*1 to 17"):
        assess.evaluate_result(lens, ["efl_mm"] * 18)


def test_the_docstrings_say_the_metric_and_its_warnings():
    evaluate = " ".join(DesignSession.evaluate.__doc__.split())
    assert "1 to 17 metric names" in evaluate
    assert "``min_edge_glass_mm`` is traced" in evaluate
    for name in ("real_aiming", "edge_rim", "zoom_sizes", "largest_semi_diameters"):
        assert name in evaluate
        assert name in assess.evaluate_result.__doc__
    assert "paraxial_fno" in evaluate
    assert "min_edge_glass_mm" in DesignSession.grade.__doc__
