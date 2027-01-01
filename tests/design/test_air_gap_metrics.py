"""The metrics ``min_center_glass_mm``, ``min_center_air_mm``, ``min_edge_air_mm``.

The mutations each test catches are named in it.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

import optiland.backend as be

pytest.importorskip("mcp")

from optiland.optic import Optic  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402

from optivibe_optiland import assess  # noqa: E402
from optivibe_optiland.design import Criteria, grade  # noqa: E402
from optivibe_optiland.design import metrics as design_metrics  # noqa: E402
from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.design.criteria import Criterion  # noqa: E402
from optivibe_optiland.design.fold import FOLD_FIX  # noqa: E402
from optivibe_optiland.design.result import numpy_backend  # noqa: E402
from optivibe_optiland.design.verify import verify_system  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

sys.path.append(str(Path(__file__).parents[1] / "mcp"))
from test_folded_lens import _fold90  # noqa: E402
from test_zoom import GAPS, _zoom  # noqa: E402

GLASS = "min_center_glass_mm"
AIR = "min_center_air_mm"
EDGE_AIR = "min_edge_air_mm"
EDGE_GLASS = "min_edge_glass_mm"
NEW = (GLASS, AIR, EDGE_AIR)
INF = np.inf

pytestmark = pytest.mark.usefixtures("numpy_entry")


def _lens(rows, *, epd, fields=(0.0, 5.0), stop=1):
    """A lens of (radius, thickness, material) rows."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=INF)
    for k, (radius, thickness, material) in enumerate(rows, start=1):
        lens.surfaces.add(
            index=k,
            radius=radius,
            thickness=thickness,
            material=material,
            is_stop=k == stop,
        )
    lens.surfaces.add(index=len(rows) + 1)
    lens.set_aperture("EPD", epd)
    lens.fields.set_type("angle")
    for angle in fields:
        lens.fields.add(y=angle)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _criterion(metric, comparator="le", threshold=0.0):
    return Criterion(
        id=metric,
        metric=metric,
        field_fraction=None,
        sample={},
        comparator=comparator,
        threshold=threshold,
        klass="required",
        sources=(),
        note="",
    )


def _measure(lens, metric, report=None):
    system = assess._system_from_lens(lens)
    return design_metrics.measure(lens, _criterion(metric), system, report=report)


def _rows(lens, names, **kwargs):
    result = assess.evaluate_result(lens, list(names), **kwargs)
    json.dumps(result, allow_nan=False)
    return {row["metric"]: row for row in result["rows"]}, result["warnings"]


def _sag(radius, height):
    """The sag of a sphere, written out here."""
    if math.isinf(radius):
        return 0.0
    return radius - math.copysign(math.sqrt(radius**2 - height**2), radius)


def _no_trace(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("verify_system was called")

    monkeypatch.setattr(design_verify, "verify_system", fail)
    monkeypatch.setattr(design_metrics, "verify_system", fail)


def _thin_cement():
    """The thinnest glass is cemented; front gap and back focus are the smallest."""
    return _lens(
        [
            (INF, 0.2, "air"),
            (60.0, 4.0, "N-BK7"),
            (-60.0, 1.2, "N-F2"),
            (-120.0, 3.0, "air"),
            (80.0, 5.0, "N-BK7"),
            (-80.0, 2.0, "air"),
            (100.0, 4.0, "N-BK7"),
            (-100.0, 0.3, "air"),
        ],
        epd=8.0,
    )


# --- the centre values -------------------------------------------------------


def test_centre_glass_and_air_take_the_smallest_of_what_counts():
    """Mutations: largest taken; cemented glass left out; back focus or front gap."""
    lens = _thin_cement()
    glass, air = _measure(lens, GLASS), _measure(lens, AIR)
    assert glass.value == pytest.approx(1.2)
    assert "surfaces 3 and 4" in glass.basis
    assert air.value == pytest.approx(2.0)
    assert air.basis == "air on axis between surfaces 6 and 7"


def test_the_values_are_those_of_numpy_on_any_backend(set_test_backend):
    """Mutation: a value read on the caller's backend and left there."""
    entry = be.get_backend()
    with numpy_backend():
        lens = CookeTriplet()
        expected = {name: _measure(lens, name).value for name in NEW}
        system = assess._system_from_lens(lens)
    for name in NEW:
        measured = design_metrics.measure(lens, _criterion(name), system)
        assert measured.value == expected[name], measured.why
    assert be.get_backend() == entry


# --- the edge ----------------------------------------------------------------


def _unlike_beams():
    """Two elements whose beams differ at the facing surfaces."""
    return _lens(
        [
            (40.0, 6.0, "N-BK7"),
            (-80.0, 15.0, "air"),
            (60.0, 5.0, "N-BK7"),
            (-60.0, 40.0, "air"),
        ],
        epd=14.0,
    )


def test_the_edge_air_is_read_at_the_smaller_beam():
    """Mutation: the larger beam of the two taken."""
    lens = _unlike_beams()
    sizes = verify_system(lens).semi_diameters
    low, high = sorted((sizes[2], sizes[3]))
    assert high - low > 0.5
    expected = 15.0 + _sag(60.0, low) - _sag(-80.0, low)
    assert abs(expected - (15.0 + _sag(60.0, high) - _sag(-80.0, high))) > 0.1
    measured = _measure(lens, EDGE_AIR)
    assert measured.value == pytest.approx(expected, abs=1e-9)
    assert measured.basis == (
        f"air between surfaces 2 and 3 at semi-diameter {low:.3f} mm, the smaller "
        "beam of the two surfaces; the elements can be larger"
    )


def _stop_between():
    """A dummy stop inside the air space of two elements with curved faces."""
    return _lens(
        [
            (50.0, 5.0, "N-BK7"),
            (-50.0, 6.0, "air"),
            (INF, 6.5, "air"),
            (60.0, 4.0, "N-BK7"),
            (-90.0, 40.0, "air"),
        ],
        epd=4.0,
        fields=(0.0, 15.0),
        stop=3,
    )


def test_a_stop_inside_a_space_is_one_space_read_at_the_glass_beams():
    """Mutations: the space split at the stop; the stop's beam used."""
    lens = _stop_between()
    sizes = verify_system(lens).semi_diameters
    height = min(sizes[2], sizes[4])
    assert sizes[3] < height - 0.3
    centre, edge = _measure(lens, AIR), _measure(lens, EDGE_AIR)
    assert centre.value == pytest.approx(12.5)
    assert centre.basis == "air on axis between surfaces 2 and 4 over the stop"
    expected = 12.5 + _sag(60.0, height) - _sag(-50.0, height)
    assert edge.value == pytest.approx(expected, abs=1e-9)
    assert edge.basis.startswith("air between surfaces 2 and 4 over the stop at ")


@pytest.mark.parametrize("face", [2, 3])
def test_a_stop_on_a_glass_face_is_not_said_to_be_inside(face):
    """Mutation: either face of the space counted as inside it."""
    lens = _unlike_beams()
    lens.surfaces[1].is_stop = False
    lens.surfaces[face].is_stop = True
    for metric in (AIR, EDGE_AIR):
        measured = _measure(lens, metric)
        assert measured.value is not None
        assert "over the stop" not in measured.basis


def test_the_gap_behind_a_stop_on_surface_1_is_not_counted():
    """Mutation: the gap from the stop to the first glass counted."""
    lens = _lens(
        [(INF, 0.1, "air"), (50.0, 5.0, "N-BK7"), (-50.0, 3.0, "air")]
        + [(60.0, 4.0, "N-BK7"), (-90.0, 40.0, "air")],
        epd=4.0,
    )
    assert _measure(lens, AIR).value == pytest.approx(3.0)
    assert "surfaces 3 and 4" in _measure(lens, EDGE_AIR).basis


def test_a_cemented_doublet_has_glass_but_no_air():
    """Mutation: a gap beside the object or the image counted as air."""
    lens = _lens(
        [(200.0, 8.0, "N-F2"), (40.0, 2.5, "N-BK7"), (-80.0, 40.0, "air")], epd=14.0
    )
    rows, _ = _rows(lens, NEW)
    assert rows[GLASS]["value"] == pytest.approx(2.5)
    for metric in (AIR, EDGE_AIR):
        assert rows[metric]["value"] is None
        assert "no air space between two elements" in rows[metric]["why"]


@pytest.mark.parametrize(
    "rows",
    [
        [(50.0, 5.0, "N-BK7"), (-50.0, 3.0, "air"), (INF, 40.0, "air")],
        [
            (200.0, 8.0, "N-F2"),
            (40.0, 2.5, "N-BK7"),
            (-80.0, 3.0, "air"),
            (INF, 40.0, "air"),
        ],
    ],
    ids=["singlet", "doublet"],
)
def test_the_edge_air_without_an_air_space_traces_nothing(rows, monkeypatch):
    """Mutations: the condition left out; asked for the glass metric too."""
    lens = _lens(rows, epd=5.0, stop=len(rows))
    assert assess.needs_trace(lens, [EDGE_AIR]) is False
    assert assess.needs_trace(lens, [EDGE_GLASS]) is True
    assert assess.needs_trace(lens, [EDGE_AIR, EDGE_GLASS]) is True
    assert assess.needs_trace(_unlike_beams(), [EDGE_AIR]) is True
    _no_trace(monkeypatch)
    by_name, warnings = _rows(lens, [EDGE_AIR])
    assert by_name[EDGE_AIR]["value"] is None
    assert by_name[EDGE_AIR]["why"] == "the lens has no air space between two elements"
    assert warnings == []


def _facing(thickness):
    """A back face that bends forward into a flat front one."""
    return _lens(
        [
            (INF, 3.0, "N-BK7"),
            (30.0, thickness, "air"),
            (INF, 3.0, "N-BK7"),
            (-60.0, 40.0, "air"),
        ],
        epd=14.0,
        fields=(0.0, 1.0),
    )


def _criteria(lens, *criteria):
    return Criteria("t", assess._system_from_lens(lens), tuple(criteria), None)


def test_crossed_edges_are_a_negative_value_and_fail_grade_by_the_system():
    """Mutation: a value of 0 or below refused."""
    lens = _facing(0.5)
    report = verify_system(lens)
    (check,) = [c for c in report.checks if c.name == "edge_thickness_air_s2"]
    measured = _measure(lens, EDGE_AIR)
    assert measured.value < 0.0
    assert f"edge {measured.value:.4f} mm <= 0" in check.why
    assert _measure(lens, AIR).value == pytest.approx(0.5)
    result = grade(lens, _criteria(lens, _criterion(EDGE_AIR, "ge", 0.1)))
    assert result.verdict == "fail" and result.system.verdict == "fail"
    assert [row.verdict for row in result.rows] == ["refused"]
    assert check.why in result.rows[0].why


def test_negative_air_on_axis_keeps_the_centre_and_refuses_the_edge():
    """Mutation: the failed system check ignored by the edge metric."""
    lens = _facing(-0.5)
    assert _measure(lens, AIR).value == pytest.approx(-0.5)
    measured = _measure(lens, EDGE_AIR)
    assert measured.value is None
    assert measured.why == verify_system(lens).why


# --- refusals ----------------------------------------------------------------


def test_a_lens_without_glass_refuses_all_three():
    """Mutation: the empty list of glasses or spaces given to min()."""
    lens = _lens([(INF, 5.0, "air"), (INF, 30.0, "air")], epd=5.0)
    rows, _ = _rows(lens, NEW)
    assert rows[GLASS]["why"] == "the lens has no glass"
    for metric in (AIR, EDGE_AIR):
        assert rows[metric]["why"] == "the lens has no air space between two elements"


def test_a_mirror_refuses_all_three_without_a_trace(monkeypatch):
    """Mutations: the reflective check left out; asked after verify."""
    lens = _lens(
        [
            (50.0, 5.0, "N-BK7"),
            (-50.0, 3.0, "air"),
            (80.0, 4.0, "N-BK7"),
            (-80.0, 30.0, "air"),
            (-100.0, -20.0, "mirror"),
        ],
        epd=5.0,
    )
    assert assess.needs_trace(lens, [EDGE_GLASS]) is True
    assert assess.needs_trace(lens, [EDGE_AIR]) is False
    _no_trace(monkeypatch)
    rows, warnings = _rows(lens, NEW)
    for metric in NEW:
        assert rows[metric]["value"] is None
        assert "reflective" in rows[metric]["why"], rows[metric]["why"]
    assert warnings == []


def _turned_image():
    """Folded without a mirror: only the image plane is turned from the z axis."""
    lens = _unlike_beams()
    lens.surfaces[-1].geometry.cs.rx = math.radians(30.0)
    return lens


@pytest.mark.parametrize("make", [_fold90, _turned_image])
def test_a_folded_lens_refuses_all_three(make, monkeypatch):
    """Mutations: the three left out of the scalar metrics; a folded lens traced."""
    lens = make()
    _no_trace(monkeypatch)
    rows, warnings = _rows(lens, NEW)
    for metric in NEW:
        assert rows[metric]["value"] is None
        assert "turned" in rows[metric]["why"] and rows[metric]["fix"] == FOLD_FIX
    assert warnings == []


def test_a_failed_trace_refuses_the_edge_and_not_the_centres(monkeypatch):
    """Mutations: the trace's failure ignored; a centre metric that traces."""
    lens = _unlike_beams()
    lens.set_aperture("EPD", 90.0)
    report = verify_system(lens)
    assert any(
        c.name == "trace_nonfinite" or c.name == "trace_error" for c in report.checks
    )
    measured = _measure(lens, EDGE_AIR)
    assert measured.value is None and measured.why == report.why
    _no_trace(monkeypatch)
    assert _measure(lens, GLASS).value == pytest.approx(5.0)
    assert _measure(lens, AIR).value == pytest.approx(15.0)


def test_a_space_without_an_edge_refuses_and_is_named():
    """Mutation: the space left out of the smallest."""
    lens = CookeTriplet()
    huge = {4: 1000.0, 5: 1000.0}
    report = verify_system(lens, None, huge)
    assert [s.edge_mm is None for s in report.air_spaces] == [False, True]
    measured = _measure(lens, EDGE_AIR, report)
    assert measured.value is None
    assert measured.why == (
        "air space s4-s5 has no edge and could be the smallest; see verify_lens"
    )


@pytest.mark.parametrize("bad", [math.nan, math.inf])
@pytest.mark.parametrize(
    "make, metric, surface",
    [(CookeTriplet, GLASS, 5), (CookeTriplet, AIR, 4), (_stop_between, AIR, 3)],
)
def test_a_thickness_that_is_not_finite_is_refused_and_named(
    make, metric, surface, bad
):
    """Mutations: the value handed to min(), which passes a NaN by; the first
    surface of the space named."""
    lens = make()
    system = assess._system_from_lens(lens)
    lens.surfaces[surface].thickness = bad
    measured = design_metrics.measure(lens, _criterion(metric), system)
    assert measured.value is None
    assert measured.why == f"the thickness of surface {surface} is not finite"


# --- grade -------------------------------------------------------------------


@pytest.mark.parametrize("metric", NEW)
def test_grade_holds_a_limit_on_the_value_of_evaluate(metric):
    """Mutation: the metric missing from the graded names or measured otherwise."""
    lens = CookeTriplet()
    value = _rows(lens, [metric])[0][metric]["value"]
    for shift, verdict in ((-1e-6, "pass"), (1e-6, "fail")):
        result = grade(lens, _criteria(lens, _criterion(metric, "ge", value + shift)))
        (row,) = result.rows
        assert (result.system.verdict, row.verdict) == ("pass", verdict)
        assert row.value == value


# --- a zoom ------------------------------------------------------------------


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _own_edge(session, handle, position, sizes):
    """The smallest edge air of one position at these sizes, and its space."""
    lens, _ = session._position(handle, position)
    spaces = verify_system(lens, None, sizes).air_spaces
    return min(spaces, key=lambda s: s.edge_mm)


def test_a_zoom_reads_the_edge_at_the_largest_beams(session):
    """Mutation: the position's own beam used."""
    handle = _zoom(session)
    sizes, _, _, _ = session._zoom_sizes(handle)
    smaller = []
    for position in range(len(GAPS)):
        lens, _ = session._position(handle, position)
        space = _own_edge(session, handle, position, sizes)
        own = verify_system(lens).semi_diameters
        if min(own[space.first], own[space.last]) < space.height_mm - 0.01:
            smaller.append((position, space))
    assert smaller
    position, space = smaller[0]
    result = session.evaluate(handle, [EDGE_AIR], position=position)
    (row,) = result["rows"]
    assert row["value"] == space.edge_mm
    assert f"semi-diameter {space.height_mm:.3f} mm" in row["basis"]
    assert result["largest_semi_diameters"] == {
        str(k): v for k, v in sorted(sizes.items())
    }


def test_the_centre_metrics_of_a_zoom_trace_no_sizes(session, monkeypatch):
    """Mutation: the sizes traced for every new metric."""
    handle = _zoom(session)

    def fail(*args):
        raise AssertionError("the zoom sizes were traced")

    monkeypatch.setattr(session, "_zoom_sizes", fail)
    result = session.evaluate(handle, [GLASS, AIR], position=1)
    assert all(row["value"] is not None for row in result["rows"])
    assert "largest_semi_diameters" not in result


def test_a_zoom_with_a_mirror_traces_no_sizes_for_the_edge_air(session, monkeypatch):
    """Mutation: the session's condition asking the metric name alone."""
    handle = _zoom(session)
    monkeypatch.setattr(design_verify, "_reflective", lambda lens: True)
    monkeypatch.setattr(design_metrics, "_reflective", lambda lens: True)

    def fail(*args):
        raise AssertionError("the zoom sizes were traced")

    monkeypatch.setattr(session, "_zoom_sizes", fail)
    (row,) = session.evaluate(handle, [EDGE_AIR])["rows"]
    assert "reflective" in row["why"]


# --- one check, and its warnings ---------------------------------------------


def test_both_edge_metrics_make_one_system_check(monkeypatch):
    """Mutation: the report not handed to the edge air row."""
    calls = []
    original = design_verify.verify_system

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(design_verify, "verify_system", counted)
    monkeypatch.setattr(design_metrics, "verify_system", counted)
    rows, _ = _rows(CookeTriplet(), [EDGE_AIR, EDGE_GLASS])
    assert all(row["value"] is not None for row in rows.values())
    assert len(calls) == 1


def test_the_flat_rim_warning_goes_with_the_glass_edge_only(monkeypatch):
    """Mutations: edge_rim said for the air; real_aiming not said for it."""
    monkeypatch.setattr(
        design_verify,
        "_aimed_radii",
        lambda *args: (
            {3: 20.57, 4: 17.06},
            False,
            "real_aiming: a made-up reason.",
        ),
    )
    lens = _lens(
        [
            (INF, 15.0, "N-BK7"),
            (INF, 3.0, "air"),
            (50.0, 2.0, "N-BK7"),
            (18.0, 30.0, "air"),
        ],
        epd=1.0,
        fields=(0.0, 1.0),
    )
    air = _rows(lens, [EDGE_AIR])[1]
    assert [w.split(":")[0] for w in air] == ["real_aiming"]
    both = _rows(lens, [EDGE_AIR, EDGE_GLASS])[1]
    assert [w.split(":")[0] for w in both] == ["edge_rim", "real_aiming"]


# --- what edge_thickness reads -----------------------------------------------


def test_the_operand_reads_negative_where_the_air_is_open(session):
    """Mutation: the metric read at the larger paraxial semi-aperture."""
    lens = _lens(
        [
            (80.0, 4.0, "N-BK7"),
            (15.0, 0.8, "air"),
            (INF, 4.0, "N-BK7"),
            (-60.0, 50.0, "air"),
        ],
        epd=6.0,
        fields=(0.0, 21.0, 30.0),
    )
    handle = session._store(lens)["handle"]
    (row,) = session.evaluate(handle, [EDGE_AIR])["rows"]
    assert row["value"] > 0.08
    answer = session.optimize(
        handle,
        [{"type": "thickness", "surface": 4}],
        [{"name": "edge_thickness", "surface_number": 2, "min": 0.1}],
        dry_run=True,
    )
    assert answer["floors"]
    (read,) = answer["merit_now"]["rows"]
    assert read["value"] < 0.0


# --- the texts ---------------------------------------------------------------


def test_the_tool_texts_say_the_three_and_the_operand():
    evaluate = " ".join(DesignSession.evaluate.__doc__.split())
    listed = evaluate.split("metric names, from")[1].split("fields:")[0]
    for name in NEW:
        assert f"``{name}``" in evaluate.split("Args:")[0]
        assert f"``{name}``" in listed
    assert "not an air space that is smallest in between" in evaluate
    assert f"``{EDGE_GLASS}`` or ``{EDGE_AIR}`` brings" in evaluate
    grade_text = " ".join(DesignSession.grade.__doc__.split())
    assert f"``{EDGE_GLASS}`` or ``{EDGE_AIR}`` row" in grade_text
    optimize = " ".join(DesignSession.optimize.__doc__.split())
    assert (
        "edge_thickness reads both surfaces at the larger of their two "
        "semi-apertures, often beyond the traced beam, so an open air gap can read "
        "negative or have no value: read min_edge_air_mm with evaluate." in optimize
    )
