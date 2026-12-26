"""An edge floor with no value at the start is left out of the run and named.

``edge_thickness`` reads an edge at the stored beam height, which ``optimize``
sets to the size of the traced beam. A face whose radius is smaller than the
size of the other face of its element has no sag there. ``optimize`` takes such a
floor row off its merit, says so in a ``floor_left_out`` warning, and judges the
edge again after the run.
"""

from __future__ import annotations

import copy
import json
import math

import optiland.backend as be
import pytest
from optiland.optic import Optic
from optiland.optimization.operand.operand import operand_registry

pytest.importorskip("mcp")

import optivibe_optiland.session as ses  # noqa: E402
from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

F2 = [{"name": "f2", "target": 16.0}]
#: the focal length of ``_rim_lens()``
RIM_F2 = [{"name": "f2", "target": 67.54}]
#: the centre gaps of the two elements of ``_rim_lens()``
RIM_THICK = [{"type": "thickness", "surface": s} for s in (1, 4)]
#: the centre gaps of the two elements: both edge floors can move
THICK = [{"type": "thickness", "surface": s} for s in (1, 3)]
GIVEN = {"min_center_glass": 1.0, "min_edge_glass": 0.5, "min_center_air": 1.0}
BOTH_EDGES = {("edge_thickness", 1), ("edge_thickness", 3)}
#: the "default" floors of ``_rim_lens()``, none of them lowered
DEFAULTS = {
    "min_center_air": 0.675422744,
    "min_center_glass": 2.026268231,
    "min_edge_glass": 1.215760938,
}
TEXT = (
    "floor_left_out: no floor holds these edges in this run, because they have no "
    "value at the beam height used: {}. verify_lens judges glass edges and the air "
    "between elements at the traced beam size."
)
#: the traced beam size on surface 1 of ``_rim_lens()``
WARNING = TEXT.format("after surface 1 (18.91 mm)")


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _lens(r3=6.0):
    """Two N-BK7 elements. At ``r3`` 6 mm the first face of the second element is
    smaller than the paraxial beam height there (6.6 mm), not than the traced one.
    """
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    rows = [
        {"radius": 50.0, "thickness": 8.0, "material": "N-BK7"},
        {"radius": -50.0, "thickness": 25.0},
        {"radius": r3, "thickness": 3.0, "material": "N-BK7"},
        {"radius": -30.0, "thickness": 15.0},
    ]
    for index, row in enumerate(rows, 1):
        lens.surfaces.add(index=index, is_stop=index == 1, **row)
    lens.surfaces.add(index=5)
    lens.set_aperture("EPD", 30.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _rim_lens():
    """A wide-angle lens: the second face of its front element, of radius 16 mm,
    ends before the traced beam of the first face (18.9 mm), so that the edge
    takes a flat rim.
    """
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, radius=80.0, thickness=5.0, material="N-BK7")
    lens.surfaces.add(index=2, radius=16.0, thickness=20.0)
    lens.surfaces.add(index=3, thickness=2.0, is_stop=True)
    lens.surfaces.add(index=4, radius=40.0, thickness=6.0, material="N-BK7")
    lens.surfaces.add(index=5, radius=-40.0, thickness=60.0)
    lens.surfaces.add(index=6)
    lens.set_aperture("EPD", 3.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.fields.add(y=55.0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _spy_entering(monkeypatch, session):
    """Record the traced beam size on surface 1 of each lens a real run starts on."""
    seen = []
    real = session.optimize

    def run(*args, **kwargs):
        if not kwargs.get("dry_run", False):
            lens = session._get(kwargs["handle"])
            seen.append(design_verify.trace_beams(lens).radii[1])
        return real(*args, **kwargs)

    monkeypatch.setattr(session, "optimize", run)
    return seen


def _run(session, lens=None, variables=THICK, operands=F2, floors=GIVEN, **extra):
    handle = session._store(_lens() if lens is None else lens)["handle"]
    extra.setdefault("maxiter", 5)
    result = session.optimize(handle, variables, operands, floors=floors, **extra)
    json.dumps(result, allow_nan=False)
    return result


def _left_out(result):
    return [w for w in result["warnings"] if w.startswith("floor_left_out:")]


def _spy_rows(monkeypatch):
    """Record the floor rows the problem of a real run holds."""
    seen = []
    real = ses.optimize_and_verify

    def run(problem, *args, **kwargs):
        seen.extend(
            (op.operand_type, op.input_data["surface_number"])
            for op in problem.operands.operands
            if op.operand_type.endswith("_thickness")
        )
        return real(problem, *args, **kwargs)

    monkeypatch.setattr(ses, "optimize_and_verify", run)
    return seen


def _patch_row(monkeypatch, operand_type, surface, broken):
    """Give one row no value: nan, inf, -inf, or a raise."""
    real = operand_registry.get

    def get(name):
        metric = real(name)
        if name != operand_type:
            return metric

        def read(optic, surface_number):
            if surface_number != surface:
                return metric(optic, surface_number)
            if broken == "raises":
                raise RuntimeError("no value")
            return float(broken)

        return read

    # the merit and Operand.value both look their function up here
    monkeypatch.setattr(operand_registry, "get", get)


def _set_heights(monkeypatch, heights):
    """Replace beam heights of the run's copy, after the dummy rows are dropped."""
    real = ses._drop_dummy_floor_rows

    def drop(problem, group):
        notes = real(problem, group)
        for surface, height in heights.items():
            group.lens.surfaces[surface].semi_aperture = height
        return notes

    monkeypatch.setattr(ses, "_drop_dummy_floor_rows", drop)


def _verified_edge(session, handle, surface):
    """The edge with a flat rim of the element at ``surface``, as verify_lens
    names it.
    """
    checks = session.verify_lens(handle)["checks"]
    (why,) = [c["why"] for c in checks if c["name"] == f"edge_thickness_s{surface}"]
    assert why.endswith(f" mm with a flat rim on surface {surface + 1}")
    return float(why.split()[2])


def _run_rim(session, variables=RIM_THICK, **extra):
    extra.setdefault("operands", RIM_F2)
    return _run(session, _rim_lens(), variables, **extra)


# --- the run goes on without the row -----------------------------------------


@pytest.mark.parametrize("floors", ["default", GIVEN], ids=["default", "given"])
def test_an_edge_without_a_value_is_left_out_of_the_run(session, monkeypatch, floors):
    rows = _spy_rows(monkeypatch)
    result = _run_rim(session, floors=floors)
    assert _left_out(result) == [WARNING]
    # the floor of a row left out stays in the answer
    if floors == "default":
        assert result["floors"] == pytest.approx(DEFAULTS, rel=1e-6)
    else:
        assert result["floors"] == GIVEN
    assert ("edge_thickness", 1) not in rows
    assert ("edge_thickness", 4) in rows
    assert ("center_thickness", 1) in rows
    # the edge left out is judged on the lens the run left, at its traced size
    assert not any(
        w.startswith("floor_check_failed: the gap after surface 1")
        for w in result["warnings"]
    ), result["warnings"]
    high = _run_rim(session, floors={**GIVEN, "min_edge_glass": 20.0})
    edge = _verified_edge(session, high["handle"], 1)
    assert (
        f"floor_violation: the gap after surface 1 is {edge:.4g} mm (flat rim on "
        "surface 2), under its edge floor 20 mm; run optimize again from here, or "
        "change the floor"
    ) in high["warnings"], high["warnings"]


@pytest.mark.parametrize("value", ["inf", "-inf"])
def test_an_edge_with_an_infinite_value_is_left_out(session, monkeypatch, value):
    """Mutation: isnan in place of isfinite."""
    _patch_row(monkeypatch, "edge_thickness", 3, value)
    rows = _spy_rows(monkeypatch)
    result = _run(session, _lens(r3=20.0))
    (warning,) = _left_out(result)
    assert "after surface 3 (" in warning
    assert ("edge_thickness", 3) not in rows
    assert ("edge_thickness", 1) in rows


# --- the height and the list -------------------------------------------------


@pytest.mark.parametrize(
    ("heights", "shown"),
    [({}, "18.91"), ({1: 3.0, 2: 19.5}, "19.5")],
    ids=["first face", "second face"],
)
def test_the_height_is_the_larger_of_the_two_faces(
    session, monkeypatch, heights, shown
):
    _set_heights(monkeypatch, heights)
    result = _run_rim(session, dry_run=True)
    assert _left_out(result) == [TEXT.format(f"after surface 1 ({shown} mm)")]


def test_every_edge_left_out_is_named_in_row_order(session, monkeypatch):
    # past the radius of surface 4 the edges on both its sides have no value
    _set_heights(monkeypatch, {4: 41.0})
    variables = [{"type": "thickness", "surface": s} for s in (1, 2, 3, 4)]
    result = _run_rim(
        session,
        variables,
        floors={**GIVEN, "min_edge_air": 0.1},
        dry_run=True,
    )
    assert _left_out(result) == [
        TEXT.format(
            "after surface 1 (18.91 mm), after surface 3 (41 mm), "
            "after surface 4 (41 mm)"
        )
    ]


# --- a row of the caller ------------------------------------------------------


def test_the_callers_own_row_without_a_value_is_refused_and_named_alone(session):
    own = {"name": "edge_thickness", "surface_number": 1, "min": 0.1}
    with pytest.raises(ValueError, match=r"^\[optic_refused\]") as refused:
        _run_rim(session, operands=[own], floors="default")
    assert "for operand(s) #0 edge_thickness." in str(refused.value)


# --- the dry run and the order -----------------------------------------------


def test_a_dry_run_is_ready_and_says_it_after_floor_start(session):
    # the front element is 5 mm thick: a floor is broken at the start
    floors = {**GIVEN, "min_center_glass": 5.5}
    dry = _run_rim(session, floors=floors, dry_run=True)
    assert dry["ready"] is True, dry["gates"]
    real = _run_rim(session, floors=floors)
    for result in (dry, real):
        heads = [w.split(":")[0] for w in result["warnings"]]
        assert _left_out(result) == [WARNING]
        assert heads.index("floor_start") + 1 == heads.index("floor_left_out")


# --- a ramp -------------------------------------------------------------------


def test_a_ramp_says_it_once_with_the_height_of_its_last_step(session, monkeypatch):
    handle = session._store(_rim_lens())["handle"]
    entering = _spy_entering(monkeypatch, session)
    result = session.ramp_aperture(
        handle,
        3.6,
        [
            {"type": "thickness", "surface": 1, "min": 4.8, "max": 5.2},
            {"type": "radius", "surface": 5},
        ],
        default_merit={"kind": "spot", "rings": 2},
        step=0.3,
        maxiter=5,
        max_seconds=300,
    )
    json.dumps(result, allow_nan=False)
    assert [row["outcome"] for row in result["steps"]] == ["accepted"] * 2, result
    before, last = (f"{size:.4g}" for size in entering)
    assert last not in (before, "18.91")  # 18.91 is the start's
    assert _left_out(result) == [TEXT.format(f"after surface 1 ({last} mm)")]


# --- a lens whose floors can all be read -------------------------------------


def test_a_face_the_traced_beam_passes_keeps_its_floor(session, monkeypatch):
    """A face smaller than the paraxial height and not than the traced one."""
    rows = _spy_rows(monkeypatch)
    result = _run(session)
    assert _left_out(result) == []
    assert set(rows) >= BOTH_EDGES


def test_floors_that_can_all_be_read_answer_as_before(session, monkeypatch):
    # both glass edges are far under 20 mm: broken, but they have a value
    floors = {**GIVEN, "min_edge_glass": 20.0}
    rows = _spy_rows(monkeypatch)
    result = _run(session, _lens(r3=20.0), floors=floors)
    assert _left_out(result) == []
    assert set(rows) >= BOTH_EDGES
    monkeypatch.setattr(ses, "_drop_unread_floor_rows", lambda *args: None)
    before = _run(session, _lens(r3=20.0), floors=floors)
    for answer in (result, before):
        del answer["run_time_s"], answer["handle"]
        # each kept run has a file of its own number; whether one was written stays
        answer["trail"] = answer["trail"] is None
    assert result == before


# --- other rows without a value are refused ----------------------------------


@pytest.mark.parametrize(
    ("operand_type", "surface", "broken", "said"),
    [
        ("center_thickness", 1, "nan", "non-finite residuals"),
        ("edge_thickness", 3, "raises", "Could not evaluate the start"),
    ],
    ids=["centre nan", "edge raises"],
)
def test_other_rows_without_a_value_are_refused(
    session, monkeypatch, operand_type, surface, broken, said
):
    _patch_row(monkeypatch, operand_type, surface, broken)
    lens = _lens(r3=20.0)
    dry = _run(session, lens, dry_run=True)
    assert dry["ready"] is False
    assert dry["failing_gate"] == "merit_finite"
    assert _left_out(dry) == []
    with pytest.raises(ValueError, match=r"^\[optic_refused\]") as refused:
        _run(session, copy.deepcopy(lens))
    assert said in str(refused.value)


def test_an_edge_without_a_beam_height_is_not_read(session, monkeypatch):
    # it is not read, so that reading changes nothing on the lens
    _set_heights(monkeypatch, {3: None})
    dry = _run(session, dry_run=True)
    assert _left_out(dry) == []
    assert dry["failing_gate"] == "merit_finite"


def test_an_edge_no_variable_can_move_is_not_named(session, monkeypatch):
    """Mutation: rows that were off the merit already are looked at too."""
    rows = _spy_rows(monkeypatch)
    result = _run_rim(session, RIM_THICK[1:])
    assert ("edge_thickness", 1) not in rows
    assert ("edge_thickness", 4) in rows
    assert _left_out(result) == []
