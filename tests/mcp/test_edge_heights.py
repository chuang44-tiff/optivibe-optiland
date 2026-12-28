"""The edge floors of a plain lens stand at the sizes of the traced beam.

``optimize`` reads them there at the start of a run and judges a kept run at the
sizes of its check; the paraxial beam heights are taken only when the trace of
the start does not give every size. They are explicit for the run; the kept
lens carries derived paraxial heights.
"""

from __future__ import annotations

import copy
import math
import time

import pytest

import optiland.backend as be
from optiland.optic import Optic
from optiland.optic.optic_updater import OpticUpdater
from optiland.optimization import CancelToken
from optiland.optimization.operand.lens import LensOperand
from optiland.physical_apertures import RadialAperture
from optiland.tolerancing import Tolerancing

pytest.importorskip("mcp")

from test_edge_floors import (  # noqa: E402
    FIXED,
    FREE,
    IMAGE_GAP,
    ONE_RADIUS,
    STALE,
    _filled,
    _floor_notes,
    _heights,
    _lens,
    _singlet,
    _steeper,
    _stub_run,
    _Stubbed as _StubResult,
    _surface_1,
    _traced_edge,
    _under,
    _verified_front,
    _wide,
)
from test_tolerance_zoom import _form, _sens  # noqa: E402
from test_zoom import _positions, _zoom  # noqa: E402
from test_zoom_optimize import TRACK, _stub  # noqa: E402

from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design import optimize as opt  # noqa: E402
from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

NARROW = (
    "floor_heights_stale: the beam that fills the stop was not traced; edge floors "
    "use the sizes of the paraxial aiming, whose beam can be narrower. Tell the user."
)
PARAXIAL = (
    "floor_heights_stale: the beam was not traced on every surface; edge floors use "
    "the paraxial beam heights. Tell the user."
)
EDGE = {"min_edge_glass": 0.5}


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _number(value):
    return float(be.to_numpy(be.array(value)).ravel()[0])


def _f2(session, handle):
    return {"name": "f2", "target": _number(session._get(handle).paraxial.f2())}


def _paraxial_heights(lens):
    trial = copy.deepcopy(lens)
    assert ses._refresh_semi_diameters(trial) is None
    return trial


def _stale(lens):
    """Give the inner surfaces beam heights that no beam of the lens has."""
    for k in range(1, len(lens.surfaces) - 1):
        lens.surfaces[k].set_semi_aperture(2.0)
    return lens


def _spy_start(monkeypatch):
    """Record the beam heights and the edge rows of the copy the floors are on."""
    seen = []
    real = ses._drop_dummy_floor_rows

    def spy(problem, group):
        rows = [
            _number(op.value)
            for op in group.added
            if op.operand_type == "edge_thickness"
        ]
        seen.append((_heights(group.lens), rows))
        return real(problem, group)

    monkeypatch.setattr(ses, "_drop_dummy_floor_rows", spy)
    return seen


# --- the floors stand at the traced sizes, at the start and after the run --------

#: the lens, a floor, and whether the edge of the front element breaks it at the
#: traced sizes; at the paraxial heights it is the other way round
BOTH_WAYS = [
    pytest.param(lambda: _wide(40.0), 12.0, True, id="thin when traced"),
    pytest.param(lambda: _wide(120.0, field=45.0), 3.5, False, id="thick when traced"),
]


def _both_edges(lens):
    """The edge of the front element at the traced sizes and at the paraxial."""
    paraxial = _paraxial_heights(lens)
    return _traced_edge(lens), _number(LensOperand.edge_thickness(paraxial, 1))


@pytest.mark.parametrize(("make", "floor", "broken"), BOTH_WAYS)
def test_the_floors_of_the_start_are_at_the_traced_sizes(
    session, monkeypatch, make, floor, broken
):
    """Mutation: the paraxial beam heights at the start."""
    traced, paraxial = _both_edges(make())
    assert (traced < floor < paraxial) if broken else (paraxial < floor < traced)
    seen = _spy_start(monkeypatch)
    handle = session._store(make())["handle"]
    given = session.optimize(
        handle,
        FREE,
        [_f2(session, handle)],
        floors={"min_edge_glass": floor},
        dry_run=True,
    )
    assert seen[0][1][0] == pytest.approx(traced, rel=1e-9)
    starts = [w for w in given["warnings"] if w.startswith("floor_start:")]
    if broken:
        (start,) = starts
        assert (
            f"surface 1: {traced:.4g} mm against its edge floor of {floor:.4g} mm."
            in start
        )
    else:
        assert starts == []
    # a default floor the lens cannot meet is lowered to the traced edge
    share = 1.4 * max(traced, paraxial)
    full = {"min_center_air": 0.1, "min_center_glass": 0.1, "min_edge_glass": share}
    monkeypatch.setattr(ses, "_default_floors", lambda efl: dict(full))
    capped = session.optimize(handle, FREE, [_f2(session, handle)], dry_run=True)
    assert capped["floors"]["min_edge_glass"] == pytest.approx(
        max(0.8 * traced, share / 3), rel=1e-9
    )


@pytest.mark.parametrize(("make", "floor", "broken"), BOTH_WAYS)
def test_a_kept_lens_is_judged_at_the_traced_sizes(
    session, monkeypatch, make, floor, broken
):
    """Mutation: the paraxial beam heights at the judgement."""
    handle = session._store(make())["handle"]
    edge, where = _verified_front(session, handle)
    _stub_run(monkeypatch)
    result = session.optimize(
        handle, FIXED, [_f2(session, handle)], floors={"min_edge_glass": floor}
    )
    assert result["verdict"] == "pass", result["why"]
    assert _surface_1(result) == ([_under(edge, where, floor)] if broken else [])


def test_a_kept_run_that_widens_the_beam_is_judged_at_the_new_sizes(
    session, monkeypatch
):
    """Mutation: the heights of the start taken after a kept run."""
    lens = _filled(_singlet())
    wider = copy.deepcopy(lens)
    wider.set_aperture("EPD", 13.0)
    old, new = _traced_edge(lens), _traced_edge(wider)
    floor = (old + new) / 2
    assert new < floor < old
    _stub_run(monkeypatch, lambda working: working.set_aperture("EPD", 13.0))
    handle = session._store(lens)["handle"]
    result = session.optimize(
        handle,
        ONE_RADIUS,
        [_f2(session, handle)],
        floors={"min_edge_glass": floor},
    )
    assert result["verdict"] == "pass", result["why"]
    assert _floor_notes(result) == [
        f"floor_violation: the gap after surface 1 is {new:.4g} mm, under its "
        f"edge floor {floor:.4g} mm; run optimize again from here, or change the "
        "floor"
    ]


def test_a_restored_lens_is_judged_at_the_heights_of_the_start(session, monkeypatch):
    """Mutations: the heights not set again for a run that is not kept; the ones
    from before the trace taken for those of the start.
    """
    lens = _stale(_singlet())
    value = _traced_edge(lens)
    floor = value / 0.95

    def overwrite(working):
        _steeper(working)
        for k in (1, 2):
            # wider than the beam: the edge thins, so that the run is not kept
            working.surfaces[k].set_semi_aperture(8.0)

    target = _number(lens.paraxial.f2())
    _stub_run(monkeypatch, overwrite)
    handle = session._store(lens)["handle"]
    result = session.optimize(
        handle,
        ONE_RADIUS,
        [{"name": "f2", "target": target}],
        floors={"min_edge_glass": floor},
    )
    assert result["restored"] is True, result["why"]
    assert _floor_notes(result)[1:] == [
        f"floor_violation: the gap after surface 1 is {value:.4g} mm, under its "
        f"edge floor {floor:.4g} mm; this is the lens from before the call"
    ]


# --- what is said when the heights are not those of the beam ---------------------


def _beams(radii, note=None):
    return design_verify.Beams((), {}, radii, note)


def _fake_trace(monkeypatch, answer):
    monkeypatch.setattr(design_verify, "trace_beams", lambda lens: answer)


def _raising_trace(monkeypatch):
    def boom(lens):
        raise RuntimeError("boom")

    monkeypatch.setattr(design_verify, "trace_beams", boom)


def _said(session, monkeypatch, dry_run):
    """The warnings of a run on a singlet that breaks its edge floor at the start."""
    _stub_run(monkeypatch)
    handle = session._store(_stale(_singlet()))["handle"]
    result = session.optimize(
        handle,
        ONE_RADIUS,
        [_f2(session, handle)],
        floors={"min_edge_glass": 100.0},
        dry_run=dry_run,
    )
    _floor_notes(result)  # the answer is strict JSON
    return result["warnings"]


def _first_and_once(warnings, text):
    assert warnings[0] == text, warnings
    assert [w for w in warnings if w.startswith("floor_heights_stale:")] == [text]
    assert warnings[1].startswith("floor_start:")


#: a trace that does not give every size of the singlet's surfaces 1 and 2
NO_SIZES = {
    "no answer": lambda m: _fake_trace(m, None),
    "raises": _raising_trace,
    "no radii": lambda m: _fake_trace(m, _beams(None)),
    "missing": lambda m: _fake_trace(m, _beams({2: 7.0})),
    "none": lambda m: _fake_trace(m, _beams({1: 7.0, 2: None})),
    "zero": lambda m: _fake_trace(m, _beams({1: 0.0, 2: 7.0})),
    "nan": lambda m: _fake_trace(m, _beams({1: 7.0, 2: math.nan})),
    "inf": lambda m: _fake_trace(m, _beams({1: math.inf, 2: 7.0})),
    "negative": lambda m: _fake_trace(m, _beams({1: 7.0, 2: -7.0})),
}


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry run", "real run"])
@pytest.mark.parametrize("trace", NO_SIZES)
def test_without_every_size_the_paraxial_heights_are_taken_and_said(
    session, monkeypatch, trace, dry_run
):
    """Mutations: isfinite left out; a size of 0 or under it taken; the good sizes
    written before a bad one is seen; the old heights left.
    """
    seen = _spy_start(monkeypatch)
    NO_SIZES[trace](monkeypatch)
    warnings = _said(session, monkeypatch, dry_run)
    _first_and_once(warnings, PARAXIAL)
    paraxial = _heights(_paraxial_heights(_singlet()))
    assert seen[0][0] == pytest.approx(paraxial)


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry run", "real run"])
def test_a_failing_paraxial_way_is_said(session, monkeypatch, dry_run):
    def boom(self):
        raise RuntimeError("boom")

    handle = session._store(_filled(_singlet()))["handle"]
    target = _f2(session, handle)
    _stub_run(monkeypatch)
    _raising_trace(monkeypatch)
    monkeypatch.setattr(OpticUpdater, "update_paraxial", boom)
    result = session.optimize(
        handle,
        ONE_RADIUS,
        [target],
        floors={"min_edge_glass": 100.0},
        dry_run=dry_run,
    )
    _first_and_once(result["warnings"], STALE)


@pytest.mark.parametrize(
    "radii",
    [{0: math.nan, 1: 5.0, 2: 5.0, 3: 0.0}, {1: 5.0, 2: 5.0}],
    ids=["bad", "missing"],
)
def test_the_object_and_the_image_need_no_size(session, monkeypatch, radii):
    """Mutation: every surface asked for a size."""
    seen = _spy_start(monkeypatch)
    _fake_trace(monkeypatch, _beams(radii))
    warnings = _said(session, monkeypatch, dry_run=True)
    assert not [w for w in warnings if w.startswith("floor_heights_stale:")]
    assert seen[0][0] == [5.0, 5.0]


@pytest.mark.parametrize(
    ("answer", "text"),
    [(None, PARAXIAL), (_beams({}), None), (_beams(None), PARAXIAL)],
    ids=["none", "empty", "no radii"],
)
def test_a_lens_without_inner_surfaces_does_not_raise(monkeypatch, answer, text):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, is_stop=True)
    lens.set_aperture("EPD", 10.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    _fake_trace(monkeypatch, answer)
    assert ses._set_edge_heights(lens) == text


def _petzval(session):
    handle = session.load_lens(sample="PetzvalLens")["handle"]
    session._get(handle).ray_tracer.set_aiming("paraxial")  # the notes are of it
    return handle, _f2(session, handle)


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry run", "real run"])
def test_the_sizes_of_the_paraxial_aiming_are_said(session, monkeypatch, dry_run):
    """Mutations: the aiming note dropped; said without its sizes taken."""
    handle, target = _petzval(session)
    lens = session._get(handle)
    beams = design_verify.trace_beams(lens)
    assert beams.aiming_note is not None
    sizes = [beams.radii[k] for k in range(1, len(lens.surfaces) - 1)]
    assert sizes != pytest.approx(_heights(_paraxial_heights(lens)), rel=0.01)
    seen = _spy_start(monkeypatch)
    _stub_run(monkeypatch)
    result = session.optimize(
        handle,
        ONE_RADIUS,
        [target],
        floors={"min_edge_glass": 100.0},
        dry_run=dry_run,
    )
    _first_and_once(result["warnings"], NARROW)
    assert seen[0][0] == pytest.approx(sizes)


def test_a_ramp_says_the_sizes_of_the_paraxial_aiming_once(session, monkeypatch):
    """Mutation: the aiming note dropped."""
    handle, target = _petzval(session)
    _stub_run(monkeypatch)
    # its aperture is an imageFNO of 1.4
    result = session.ramp_aperture(
        handle, 1.38, ONE_RADIUS, operands=[target], floors=EDGE, step=0.01
    )
    assert [row["outcome"] for row in result["steps"]] == ["accepted"] * 2, result
    assert result["warnings"].count(NARROW) == 1, result["warnings"]


# --- one trace a run -------------------------------------------------------------


def _count_traces(monkeypatch):
    calls = []
    real = design_verify.trace_beams

    def counted(lens):
        calls.append(1)
        return real(lens)

    monkeypatch.setattr(design_verify, "trace_beams", counted)
    return calls


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry run", "real run"])
@pytest.mark.parametrize(
    ("floors", "traces"),
    [
        (EDGE, 1),
        ({"min_edge_air": 0.1}, 1),
        ({"min_center_glass": 1.0, "min_center_air": 0.3}, 0),
        (None, 0),
    ],
    ids=["glass edge", "air edge", "centres", "none"],
)
def test_one_trace_a_run_with_edge_floors(
    session, monkeypatch, floors, traces, dry_run
):
    """Mutations: always traced; a second trace."""
    _stub_run(monkeypatch)
    handle = session._store(_filled(_singlet()))["handle"]
    target = _f2(session, handle)
    calls = _count_traces(monkeypatch)
    session.optimize(handle, ONE_RADIUS, [target], floors=floors, dry_run=dry_run)
    assert len(calls) == traces


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry run", "real run"])
@pytest.mark.parametrize(("floors", "traces"), [(EDGE, 3), (None, 0)])
def test_a_zoom_traces_each_position_once_as_before(
    session, monkeypatch, floors, traces, dry_run
):
    handle = _zoom(session)
    _stub(monkeypatch, lambda problem: None)
    calls = _count_traces(monkeypatch)
    session.optimize(
        handle,
        [{"type": "radius", "surface": 1}],
        [TRACK],
        floors=floors,
        dry_run=dry_run,
    )
    assert len(calls) == traces


# --- the lens under the handle keeps its paraxial heights ------------------------


def test_the_kept_lens_has_the_paraxial_heights(session, monkeypatch):
    """Mutation: the paraxial heights not put back."""
    handle = session._store(_wide())["handle"]
    target = _f2(session, handle)
    _stub_run(monkeypatch, lambda working: working.updater.set_thickness(61.0, 5))
    result = session.optimize(handle, FIXED, [target], floors=EDGE)
    assert result["verdict"] == "pass", result["why"]
    kept = session._get(handle)
    paraxial = _heights(_paraxial_heights(kept))
    assert _heights(kept) == pytest.approx(paraxial, rel=1e-12)
    traced = design_verify.trace_beams(kept).radii
    assert traced[1] != pytest.approx(paraxial[0], rel=0.05)


def test_a_failing_put_back_keeps_the_lens_and_says_nothing(session, monkeypatch):
    """Mutation: the reason of the put back said."""
    handle = session._store(_wide())["handle"]
    target = _f2(session, handle)
    _stub_run(monkeypatch, lambda working: working.updater.set_thickness(61.0, 5))
    calls = []
    monkeypatch.setattr(
        ses, "_refresh_semi_diameters", lambda lens: calls.append(1) or "boom"
    )
    result = session.optimize(handle, FIXED, [target], floors=EDGE)
    assert result["verdict"] == "pass", result["why"]
    assert calls == [1]
    assert not [w for w in result["warnings"] if "boom" in w or "_stale" in w]
    assert _number(session._get(handle).surfaces[5].thickness) == 61.0


def test_a_run_not_kept_puts_nothing_back(session, monkeypatch):
    """Mutation: the put back without asking for a kept run."""
    handle = session._store(_wide())["handle"]
    target = _f2(session, handle)
    original = session._get(handle)
    before = original.to_dict()
    _stub_run(monkeypatch, lambda working: working.updater.set_radius(35.0, 4))
    calls = []
    real = ses._refresh_semi_diameters
    monkeypatch.setattr(
        ses, "_refresh_semi_diameters", lambda lens: calls.append(1) or real(lens)
    )
    result = session.optimize(
        handle, [{"type": "radius", "surface": 4}], [target], floors=EDGE
    )
    assert result["restored"] is True, result["why"]
    assert calls == []
    assert session._get(handle) is original
    assert original.to_dict() == before


# --- the trace is not part of the run's budget -----------------------------------


def test_a_trace_slower_than_the_budget_does_not_end_the_run(session, monkeypatch):
    """Mutation: the time of the trace counted in max_seconds."""
    now = [1000.0]
    traced = []
    real = design_verify.trace_beams

    def read():
        # each reading moves the clock, so a budget cut short does run out
        now[0] += 0.01
        return now[0]

    def slow(lens):
        traced.append(1)
        now[0] += 100.0
        return real(lens)

    handle = session._store(_filled(_singlet()))["handle"]
    monkeypatch.setattr(time, "monotonic", read)
    monkeypatch.setattr(design_verify, "trace_beams", slow)
    result = session.optimize(
        handle,
        IMAGE_GAP + ONE_RADIUS,
        [{"name": "f2", "target": 60.0}],
        floors=EDGE,
        maxiter=20,
        max_seconds=5,
    )
    assert traced == [1]
    assert result["verdict"] == "pass", result["why"]
    assert result["budget_reached"] is False
    assert result["stop_reason"] != "time_budget"
    assert result["iterations"] > 1


@pytest.mark.parametrize("trace", ["none", "missing"])
def test_with_only_some_sizes_and_no_paraxial_way_the_heights_stay(
    session, monkeypatch, trace
):
    """Mutation: the good sizes written before a bad one is seen."""

    def boom(self):
        raise RuntimeError("boom")

    handle = session._store(_stale(_singlet()))["handle"]
    target = _f2(session, handle)
    seen = _spy_start(monkeypatch)
    _stub_run(monkeypatch)
    NO_SIZES[trace](monkeypatch)
    monkeypatch.setattr(OpticUpdater, "update_paraxial", boom)
    result = session.optimize(
        handle,
        ONE_RADIUS,
        [target],
        floors={"min_edge_glass": 100.0},
        dry_run=True,
    )
    _first_and_once(result["warnings"], STALE)
    assert seen[0][0] == [2.0, 2.0]


# --- a kept lens carries derived paraxial heights that follow later edits ------


def _fresh(lens):
    """The paraxial beam heights of the lens, computed without any stored one."""
    trial = copy.deepcopy(lens)
    for surface in trial.surfaces:
        surface.semi_aperture = None
    trial.updater.update_paraxial()
    return _heights(trial)


def _derived(lens):
    return [s.semi_aperture_is_derived for s in list(lens.surfaces)[1:-1]]


def _follows(lens):
    assert all(_derived(lens)), _derived(lens)
    assert _heights(lens) == pytest.approx(_fresh(lens), rel=1e-12)


def _narrow_system(session, handle):
    session.set_system(handle, "EPD", 4.0, "angle", [0.0, 5.0], [0.55], 0)


def test_the_heights_of_a_kept_run_follow_later_edits(session, monkeypatch):
    """Mutation: the heights of the run, or explicit paraxial ones, stored."""
    handle = session._store(_wide())["handle"]
    target = _f2(session, handle)
    _stub_run(monkeypatch, lambda working: working.updater.set_thickness(61.0, 5))
    result = session.optimize(handle, FIXED, [target], floors=EDGE)
    assert result["verdict"] == "pass", result["why"]
    _follows(session._get(handle))
    before = _heights(session._get(handle))
    _narrow_system(session, handle)
    _follows(session._get(handle))
    assert _heights(session._get(handle)) != pytest.approx(before, rel=0.05)
    before = _heights(session._get(handle))
    session.set_surface(handle, 1, radius=45.0)
    _follows(session._get(handle))
    assert _heights(session._get(handle)) != pytest.approx(before, rel=1e-6)


def _nudge(problem):
    variable = problem.variables[0].variable
    variable.update_value(variable.get_value() + 0.02)


def test_the_heights_of_a_kept_zoom_run_follow_later_edits(session, monkeypatch):
    """Mutations: position 0's heights from before the run put back; the floor
    heights kept on the stored lens.
    """
    handle = _zoom(session)
    _stub(monkeypatch, _nudge)
    result = session.optimize(
        handle, [{"type": "radius", "surface": 1}], [TRACK], floors=EDGE
    )
    assert result["verdict"] == "pass", result["why"]
    _follows(session._get(handle))
    before = _heights(session._get(handle))
    _narrow_system(session, handle)
    _follows(session._get(handle))
    assert _heights(session._get(handle)) != pytest.approx(before, rel=0.05)
    radius = _number(session._get(handle).surfaces[1].geometry.radius)
    session.set_surface(handle, 1, radius=radius * 1.1)
    _follows(session._get(handle))
    session.set_zoom(handle, _positions(((9.0, 16.0), (13.0, 13.0), (19.0, 6.0))))
    _follows(session._get(handle))


@pytest.mark.parametrize("floors", [EDGE, None], ids=["edge floors", "no floors"])
def test_the_heights_of_a_kept_ramp_follow_later_edits(session, monkeypatch, floors):
    """Mutation: the ramp's lens stored as its last step left it."""
    handle = session._store(_filled(_singlet()))["handle"]
    # every step changes the beam's path, as an optimizer's step does
    _stub_run(monkeypatch, lambda working: working.updater.set_thickness(4.5, 1))
    result = session.ramp_aperture(
        handle,
        11.0,
        [{"type": "thickness", "surface": 1}],
        operands=[{"name": "total_track", "target": 100.0}],
        floors=floors,
        step=0.5,
    )
    assert result["stop_reason"] == "target", result
    _follows(session._get(handle))
    session.set_surface(handle, 1, thickness=5.0)
    _follows(session._get(handle))
    _narrow_system(session, handle)
    _follows(session._get(handle))


def test_a_put_back_without_heights_leaves_none(session, monkeypatch):
    """Mutation: the heights of the run left when the paraxial ones fail."""
    handle = session._store(_wide())["handle"]
    target = _f2(session, handle)
    _stub_run(monkeypatch, lambda working: working.updater.set_thickness(61.0, 5))
    monkeypatch.setattr(ses, "_refresh_semi_diameters", lambda lens: "boom")
    result = session.optimize(handle, FIXED, [target], floors=EDGE)
    assert result["verdict"] == "pass", result["why"]
    assert {s.semi_aperture for s in session._get(handle).surfaces} == {None}


def _normalized(kind):
    coefficients = {"zernike": [0.0, 0.0, 0.0, 0.001], "chebyshev": [[0, 0], [0, 1e-3]]}
    lens = _filled(
        _lens(
            {
                "surface_type": kind,
                "coefficients": coefficients[kind],
                "radius": 50.0,
                "thickness": 4.0,
                "material": "N-BK7",
            },
            {"radius": -200.0, "thickness": 2.0},
            {"radius": 80.0, "thickness": 4.0, "material": "N-BK7"},
            {"radius": -80.0, "thickness": 40.0},
        )
    )
    geometry = lens.surfaces[1].geometry
    # still automatic, and not the value the heights would give
    names = ("norm_radius",) if kind == "zernike" else ("norm_x", "norm_y")
    for name in names:
        setattr(geometry, name, 20.0)
    return lens, names


@pytest.mark.parametrize("kind", ["zernike", "chebyshev"])
def test_the_paraxial_way_of_a_run_keeps_the_normalization(
    session, monkeypatch, kind
):
    """Mutations: the heights of the paraxial way left derived, so that
    Optiland's floors replace them; the refresh run on the lens itself.
    """
    lens, names = _normalized(kind)
    seen = []
    real = ses._drop_dummy_floor_rows

    def spy(problem, group):
        geometry = group.lens.surfaces[1].geometry
        seen.append(
            (
                [_number(getattr(geometry, name)) for name in names],
                _derived(group.lens),
            )
        )
        return real(problem, group)

    monkeypatch.setattr(ses, "_drop_dummy_floor_rows", spy)
    _raising_trace(monkeypatch)
    handle = session._store(lens)["handle"]
    session.optimize(
        handle,
        [{"type": "radius", "surface": 3}],
        [{"name": "f2", "target": 50.0}],
        floors={"min_edge_air": 0.5},
        dry_run=True,
    )
    # the heights are the paraxial ones once the floor rows are made
    assert seen == [([20.0] * len(names), [True] * 4)]


def test_the_paraxial_way_of_a_zoom_holds_its_heights(session, monkeypatch):
    """Mutation: the heights of the paraxial way left derived."""
    handle = _zoom(session)
    seen = []
    real = ses._drop_dummy_floor_rows

    def spy(problem, group):
        seen.append(_derived(group.lens))
        return real(problem, group)

    monkeypatch.setattr(ses, "_drop_dummy_floor_rows", spy)
    _fake_trace(monkeypatch, None)
    _stub(monkeypatch, lambda problem: None)
    session.optimize(
        handle, [{"type": "radius", "surface": 1}], [TRACK], floors=EDGE, dry_run=True
    )
    # the first group is position 0's copy, which the edge rows are read on
    assert not any(seen[0]), seen[0]


def _kept_as_it_was(session, handle, run):
    lens = session._get(handle)
    before = (lens.to_dict(), _heights(lens), _derived(lens))
    assert all(before[2])
    run()
    assert session._get(handle) is lens
    assert (lens.to_dict(), _heights(lens), _derived(lens)) == before


@pytest.mark.parametrize("how", ["restored", "refused"])
def test_a_run_not_kept_leaves_the_heights_derived(session, monkeypatch, how):
    """Mutation: the run made on the lens itself."""
    handle = session._store(_filled(_wide()))["handle"]
    target = _f2(session, handle)
    if how == "restored":
        _stub_run(monkeypatch, lambda working: working.updater.set_radius(35.0, 4))

        def run():
            result = session.optimize(
                handle, [{"type": "radius", "surface": 4}], [target], floors=EDGE
            )
            assert result["restored"] is True, result["why"]

    else:

        def boom(*args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(ses, "_drop_dummy_floor_rows", boom)

        def run():
            with pytest.raises(ValueError, match=r"^\[optic_refused\]"):
                session.optimize(handle, FIXED, [target], floors=EDGE)

    _kept_as_it_was(session, handle, run)


def test_a_zoom_run_not_kept_leaves_the_heights_derived(session, monkeypatch):
    """Mutation: the zoom run made on the lens itself."""
    handle = _zoom(session)
    _stub(monkeypatch, lambda problem: problem.variables[0].variable.update_value(9.0))

    def run():
        result = session.optimize(
            handle, [{"type": "radius", "surface": 1}], [TRACK], floors=EDGE
        )
        assert result["verdict"] != "pass", result

    _kept_as_it_was(session, handle, run)


# --- the measured case: a triplet, halved after a kept run ---------------------


def _diameters(path):
    """The DIAM value of every surface block of a .zmx file."""
    data = path.read_bytes()
    text = data.decode("utf-16" if data[:2] == b"\xff\xfe" else "utf-8")
    return [float(x.split()[1]) for x in text.splitlines() if "DIAM " in x]


def test_a_halved_triplet_is_saved_and_toleranced_at_its_new_heights(
    session, monkeypatch, tmp_path
):
    """Mutation: the heights of the run, or explicit paraxial ones, stored."""
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    result = session.optimize(
        handle,
        [{"type": "reciprocal_radius", "surface": 6}],
        [{"name": "f2", "target": 49.0}],
        floors={"min_edge_glass": 0.3},
        default_merit={"kind": "spot"},
        max_seconds=20,
    )
    assert result["verdict"] == "pass", result["why"]
    session.set_system(
        handle, "EPD", 5.0, "angle", [0.0, 10.0], [0.48, 0.55, 0.65], 1
    )
    lens = session._get(handle)
    _follows(lens)
    assert _heights(lens)[0] == pytest.approx(4.53, abs=0.005)

    session.save_lens(handle, "halved.zmx")
    inner = _diameters(tmp_path / "halved.zmx")[1:-1]
    assert inner == pytest.approx(_heights(lens), rel=1e-6)

    traced = design_verify.traced_semi_diameters(lens)[0][1]
    seen = []
    real = Tolerancing.add_tolerance

    def spy(self, *args, **kwargs):
        seen.append(_number(self.optic.surfaces[1].semi_aperture))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Tolerancing, "add_tolerance", spy)
    _sens(session, handle, **_form("fringes", "row", 1))
    assert seen == [pytest.approx(traced, rel=1e-9)]
    assert traced == pytest.approx(4.53, rel=0.03)
    _follows(session._get(handle))


# --- a surface Optiland normalizes by its height -------------------------------

#: surface type: its terms, and the geometry's normalization attributes
BY_HEIGHT = {
    "zernike": ({"coefficients": [0.0, 0.0, 0.0, 0.001]}, ("norm_radius",)),
    "chebyshev": ({"coefficients": [[0, 0], [0, 1e-3]]}, ("norm_x", "norm_y")),
    "forbes_qbfs": ({"radial_terms": {0: 1e-3}}, ("norm_radius",)),
}


def _by_height(kind):
    """Two elements; the last surface is of ``kind``, off the stop.

    There the traced beam and the paraxial one differ.
    """
    return _filled(
        _lens(
            {"radius": 50.0, "thickness": 4.0, "material": "N-BK7"},
            {"radius": -200.0, "thickness": 2.0},
            {"radius": 80.0, "thickness": 4.0, "material": "N-BK7"},
            {
                "surface_type": kind,
                "radius": -80.0,
                "thickness": 40.0,
                **BY_HEIGHT[kind][0],
            },
        )
    )


def _normalization(lens, kind):
    geometry = lens.surfaces[4].geometry
    return [_number(getattr(geometry, name)) for name in BY_HEIGHT[kind][1]]


def _sags(lens):
    geometry = lens.surfaces[4].geometry
    return [_number(geometry.sag(x, y)) for x, y in ((0.0, 3.0), (2.5, 2.0))]


def _verified_sags(monkeypatch):
    """Record the sags of every lens of position 0 the check of a run judges.

    Position 0 is the one with 2 mm after surface 2, as a plain lens has; the
    other position of a zoom has heights and so a normalization of its own.
    """
    seen = []
    real = opt.verify_system

    def spy(lens, *args, **kwargs):
        if _number(lens.surfaces[2].thickness) == 2.0:
            seen.append(_sags(lens))
        return real(lens, *args, **kwargs)

    monkeypatch.setattr(opt, "verify_system", spy)
    return seen


@pytest.mark.parametrize(
    ("kind", "zoom"),
    [
        ("zernike", False),
        ("chebyshev", False),
        ("forbes_qbfs", False),
        # Optiland has no edge of a zernike surface, and a zoom floors glass edges
        ("chebyshev", True),
        ("forbes_qbfs", True),
    ],
)
def test_a_kept_lens_normalized_by_height_keeps_its_shape(
    session, monkeypatch, kind, zoom
):
    """Mutations: the run made at the held traced heights; on a zoom too."""
    lens = _by_height(kind)
    lens.fields.add(y=8.0)
    lens.updater.update_paraxial()
    f2 = {"name": "f2", "target": 1.05 * _number(lens.paraxial.f2())}
    handle = session._store(lens)["handle"]
    if zoom:
        session.set_zoom(
            handle,
            [{"name": n, "gaps": {"2": gap}} for n, gap in (("a", 2.0), ("b", 3.0))],
        )
        f2["position"] = 0
    verified = _verified_sags(monkeypatch)
    result = session.optimize(
        handle,
        [{"type": "radius", "surface": 3}],
        [f2],
        floors={"min_edge_glass": 0.5} if zoom else {"min_edge_air": 0.5},
        maxiter=30,
    )
    assert result["verdict"] == "pass", result["why"]
    kept = session._get(handle)
    _follows(kept)
    height = _heights(kept)[3]
    traced = design_verify.trace_beams(kept).radii[4]
    assert traced != pytest.approx(height, rel=1e-4)
    normalization = _normalization(kept, kind)
    assert normalization == pytest.approx([1.25 * height] * len(normalization), 1e-12)
    sags = _sags(kept)
    assert verified[-1] == pytest.approx(sags, abs=1e-12)
    # a gap behind the surface: no paraxial height up to it moves
    session.set_surface(handle, 4, thickness=41.0)
    edited = session._get(handle)
    assert _heights(edited)[3] == pytest.approx(height, rel=1e-12)
    assert _normalization(edited, kind) == pytest.approx(normalization, abs=1e-12)
    assert _sags(edited) == pytest.approx(sags, abs=1e-12)


def test_a_run_on_a_lens_of_spheres_keeps_the_held_heights(session, monkeypatch):
    """Mutation: every lens given paraxial heights before its run."""
    handle = session._store(_wide())["handle"]
    target = _f2(session, handle)
    seen = []
    _stub_run(monkeypatch, lambda working: seen.append(_derived(working)))
    session.optimize(handle, FIXED, [target], floors=EDGE)
    assert not any(seen[0]), seen[0]


# --- the positions of a zoom after the first ask for no edge -------------------


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry run", "real run"])
def test_a_zoom_whose_paraxial_update_fails_is_warned_not_refused(
    session, monkeypatch, dry_run
):
    """Mutation: the other positions asked for their edge rows too."""

    def boom(self):
        raise RuntimeError("boom")

    handle = _zoom(session)
    _fake_trace(monkeypatch, None)
    _stub(monkeypatch, lambda problem: None)
    monkeypatch.setattr(OpticUpdater, "update_paraxial", boom)
    result = session.optimize(
        handle,
        [{"type": "radius", "surface": 1}],
        [TRACK],
        floors=EDGE,
        dry_run=dry_run,
    )
    assert STALE in result["warnings"], result["warnings"]


# --- the start of a lens normalized by height is read where its run is ---------


def _fielded(kind):
    lens = _by_height(kind)
    lens.fields.add(y=8.0)
    lens.updater.update_paraxial()
    return lens


@pytest.mark.parametrize("how", ["no step", "real run"])
def test_the_positions_of_a_zoom_normalized_by_height_add_up(session, monkeypatch, how):
    """Mutation: the paraxial heights taken after the positions were read."""
    lens = _fielded("chebyshev")
    f2 = {"name": "f2", "target": 1.05 * _number(lens.paraxial.f2()), "position": 0}
    handle = session._store(lens)["handle"]
    session.set_zoom(
        handle,
        [{"name": n, "gaps": {"2": gap}} for n, gap in (("a", 2.0), ("b", 3.0))],
    )
    if how == "no step":
        _stub_run(monkeypatch)
    result = session.optimize(
        handle,
        [{"type": "radius", "surface": 3}],
        [f2],
        floors={"min_edge_glass": 10.0},
        maxiter=30,
    )
    assert any(w.startswith("floor_start:") for w in result["warnings"])
    if how == "no step":
        assert result["iterations"] == 0
    for when in ("before", "after"):
        parts = [row[f"merit_{when}"] for row in result["positions"]]
        assert sum(parts) == pytest.approx(result[f"merit_{when}"], rel=1e-9), when


def _wide_last_surface(norm=None):
    """A lens whose paraxial height on the last surface has no sag.

    A wide aperture there puts that height beyond the radius; the traced beam is
    far inside it.
    """
    lens = _fielded("chebyshev")
    lens.surfaces[4].aperture = RadialAperture(90.0)
    if norm is not None:
        lens.surfaces[4].geometry.norm_x = lens.surfaces[4].geometry.norm_y = norm
    return lens


def _run_wide(session, lens, dry_run):
    handle = session._store(lens)["handle"]
    return session.optimize(
        handle,
        [{"type": "radius", "surface": 3}],
        [{"name": "f2", "target": 1.05 * _number(lens.paraxial.f2())}],
        floors={"min_edge_glass": 0.5},
        maxiter=30,
        dry_run=dry_run,
    )


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry run", "real run"])
def test_an_edge_with_no_value_at_the_heights_of_the_run_is_left_out(session, dry_run):
    """Mutation: the paraxial heights taken after the unread rows were dropped."""
    result = _run_wide(session, _wide_last_surface(norm=200.0), dry_run)
    (left,) = [w for w in result["warnings"] if w.startswith("floor_left_out:")]
    assert "after surface 3 (90 mm)" in left, left
    if not dry_run:
        assert result["verdict"] == "pass", result["why"]
        assert math.isfinite(result["merit_before"])


def test_an_edge_beyond_the_normalization_refuses_the_start(session):
    """Mutation: the paraxial heights taken after the start was read.

    The sag of a chebyshev surface beyond its normalization raises, so the row
    stays and the start is refused, in the dry run as in the real run.
    """
    given = _run_wide(session, _wide_last_surface(), True)
    assert (given["ready"], given["failing_gate"]) == (False, "merit_finite"), given
    with pytest.raises(ValueError, match=r"^\[optic_refused\].*Chebyshev"):
        _run_wide(session, _wide_last_surface(), False)


def test_a_failing_refresh_before_the_run_leaves_the_held_heights(session, monkeypatch):
    """Mutation: the heights cleared when the paraxial ones fail."""
    lens = _fielded("chebyshev")
    traced = design_verify.trace_beams(lens).radii
    handle = session._store(lens)["handle"]
    monkeypatch.setattr(ses, "_refresh_semi_diameters", lambda lens: "boom")
    seen = []
    real = ses._drop_dummy_floor_rows

    def spy(problem, group):
        seen.append((_derived(group.lens), _heights(group.lens)))
        return real(problem, group)

    monkeypatch.setattr(ses, "_drop_dummy_floor_rows", spy)
    session.optimize(
        handle,
        [{"type": "radius", "surface": 3}],
        [_f2(session, handle)],
        floors={"min_edge_air": 0.5},
        dry_run=True,
    )
    ((derived, heights),) = seen
    assert not any(derived)
    assert heights == pytest.approx([traced[k] for k in range(1, 5)])


# --- a ramp step is checked with the normalization of its own aperture ---------


def test_a_ramp_step_without_an_iteration_has_its_own_normalization(
    session, monkeypatch
):
    """Mutation: the trial lens not refreshed after its aperture changed."""
    lens = _fielded("chebyshev")
    handle = session._store(lens)["handle"]
    old = _normalization(lens, "chebyshev")
    _stub_run(monkeypatch)
    result = session.ramp_aperture(
        handle,
        11.0,
        [{"type": "radius", "surface": 3}],
        operands=[_f2(session, handle)],
        floors=None,
        step=1.0,
    )
    assert [(s["outcome"], s["iterations"]) for s in result["steps"]] == [
        ("accepted", 0)
    ], result
    kept = session._get(handle)
    height = _heights(kept)[3]
    normalization = _normalization(kept, "chebyshev")
    assert normalization == pytest.approx([1.25 * height] * 2, rel=1e-12)
    assert normalization != pytest.approx(old, rel=1e-3)
    sags = _sags(kept)
    session.set_surface(handle, 4, thickness=41.0)
    assert _sags(session._get(handle)) == pytest.approx(sags, abs=1e-12)


def test_a_ramp_step_says_a_failed_refresh(session, monkeypatch):
    """Mutation: the reason of the trial's refresh dropped."""

    def boom(self):
        raise RuntimeError("boom")

    handle = session._store(_filled(_singlet()))["handle"]
    target = _f2(session, handle)
    _stub_run(monkeypatch)
    monkeypatch.setattr(OpticUpdater, "update_paraxial", boom)
    result = session.ramp_aperture(
        handle, 11.0, ONE_RADIUS, operands=[target], floors=None, step=1.0
    )
    assert "update_paraxial failed: RuntimeError: boom" in result["warnings"], result


# --- a ramp at its ceiling, a stopped run and a refused zoom run ---------------

LONG = {"name": "total_track", "target": 100.0}


def test_the_heights_of_a_ramp_that_ends_at_a_ceiling_follow(session, monkeypatch):
    """Mutation: the ramp's lens stored as its last step left it."""
    handle = session._store(_filled(_singlet()))["handle"]

    def change(working):
        wide = _number(working.aperture.value) > 11.0
        working.updater.set_thickness(3.0 if wide else 4.5, 1)

    _stub_run(monkeypatch, change)
    result = session.ramp_aperture(
        handle,
        13.0,
        [{"type": "thickness", "surface": 1}],
        operands=[LONG],
        floors=None,
        step=1.0,
        min_step=0.5,
    )
    assert result["stop_reason"] == "ceiling", result
    assert result["final_value"] == pytest.approx(11.0)
    _follows(session._get(handle))
    session.set_surface(handle, 1, radius=45.0)
    _follows(session._get(handle))


def test_the_heights_of_a_stopped_and_kept_run_follow(session, monkeypatch):
    """Mutation: the heights of the run stored."""

    class _Stopped(_StubResult):
        nit = 1

    token = CancelToken()
    monkeypatch.setattr(ses, "_new_cancel_token", lambda: token)
    handle = session._store(_wide())["handle"]
    target = _f2(session, handle)

    def fake(problem, method, **kwargs):
        lens = problem.operands.operands[0].input_data["optic"]
        lens.updater.set_thickness(61.0, 5)
        token.cancel()
        return _Stopped()

    monkeypatch.setattr(opt, "minimize", fake)
    result = session.optimize(handle, FIXED, [target], floors=EDGE)
    assert (result["verdict"], result["stop_reason"]) == ("pass", "cancelled"), result
    _follows(session._get(handle))
    _narrow_system(session, handle)
    _follows(session._get(handle))


def test_a_refused_zoom_run_leaves_the_heights_derived(session, monkeypatch):
    """Mutation: the zoom run made on the lens itself."""
    handle = _zoom(session)

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(ses, "_drop_dummy_floor_rows", boom)

    def run():
        with pytest.raises(ValueError, match=r"^\[optic_refused\]"):
            session.optimize(
                handle, [{"type": "radius", "surface": 1}], [TRACK], floors=EDGE
            )

    _kept_as_it_was(session, handle, run)
