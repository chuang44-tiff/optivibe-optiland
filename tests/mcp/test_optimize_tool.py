"""The ``optimize`` tool — keeps, floors, refusals.

The mutations these catch: restoring a lens on a budget stop, or not storing the copy on
a pass; storing the copy on any verdict; floors not added, the air or the edge floor
dropped, and the floor weight 10x too weak; no dummy filter, a filter that ignores
variables or drops the air test, and a run that skips ``enable_batching``; OptiVibe's
fixed floor values, no ``abs`` on the EFL, merging instead of replacing a floors dict,
and reading the EFL before the floors argument was even checked; a swallowed
``ConfigurationError`` and an evaluation error allowed to escape; and any refusal that
loses its code, its message or its untouched lens. Also: floor rows on gaps no variable
touches kept in the merit, or their ``floor_violation`` warning dropped.

Also: a raise from the problem build, the dummy and untouched-row filter or
``enable_batching`` refuses ``[optic_refused]`` with the handle's lens untouched; a
non-string operand ``name`` refuses ``[bad_input]``, as do unknown operand keys given as
``null`` and ``optic`` given as ``null``; the gain is null rather than an infinity a
strict ``json.dumps`` would choke on; the tests of a worse end and of a raising run also
catch dropping ``copy.deepcopy``; ``_scalar`` reads a one-element array; and every
result the file obtains passes ``json.dumps(result, allow_nan=False)``, the file running
on the NumPy entry like the design tests.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from types import SimpleNamespace

import numpy as np
import pytest

import optiland.backend as be
from optiland import operand_registry
from optiland.paraxial import Paraxial
from optiland.samples.objectives import WideAngle100FOV

pytest.importorskip("mcp")

from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError  # noqa: E402
from optiland.optimization import OptimizationProblem  # noqa: E402
from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design import numpy_backend  # noqa: E402
from optivibe_optiland.design import optimize as opt  # noqa: E402
from optivibe_optiland.design.optimize import _WallClock  # noqa: E402
from optivibe_optiland.refusals import FIX, Refusal  # noqa: E402
from optivibe_optiland.server import _MINUTES_NOTES, create_server  # noqa: E402
from optivibe_optiland.session import (  # noqa: E402
    DesignSession,
    _floor_violation_note,
    _gain_pct,
    _scalar,
)

import optivibe_optiland.design.optimize as opt  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

RMS = {
    "name": "rms_spot_size",
    "surface_number": -1,
    "Hx": 0.0,
    "Hy": 0.0,
    "num_rays": 5,
    "wavelength": 0.55,
    "distribution": "hexapolar",
    "target": 0.0,
}
ONE_RADIUS = [{"type": "radius", "surface": 1}]
THICK_1 = [{"type": "thickness", "surface": 1}]
CT_1 = {"name": "center_thickness", "surface_number": 1, "target": 0.0}
CT_2 = {"name": "center_thickness", "surface_number": 2, "target": 0.0}
EDGE_1 = {"name": "edge_thickness", "surface_number": 1, "target": 0.0}
SIX_RADII = [{"type": "radius", "surface": s} for s in range(1, 7)]
F2_50 = {"name": "f2", "target": 50.0, "weight": 3.0}
# the spot rows under 1: the ratio to the f2 row is 10 to 1
COOKE_OPS = [dict(RMS, Hy=h, weight=0.3) for h in (0.0, 0.7, 1.0)] + [F2_50]
SYSTEM = {
    "aperture_type": "EPD",
    "aperture_value": 5.0,
    "field_type": "angle",
    "fields": [0.0, 10.0],
    "wavelengths": [0.48, 0.55, 0.65],
    "primary_index": 1,
}


def _dumps(result):
    return json.dumps(result, allow_nan=False)


def _shape(lens):
    """A comparable snapshot of a lens: its own ``to_dict``, JSON-rendered."""
    return json.dumps(lens.to_dict(), sort_keys=True, default=str)


def _number(value):
    return float(np.ravel(be.to_numpy(value))[0])


def _thickness(lens, index):
    return _number(lens.surfaces[index].thickness)


def _operand_value(name, **inputs):
    return _number(operand_registry.get(name)(optic=inputs.pop("optic"), **inputs))


class _Steps:
    """A clock that hands out a reading ``step`` seconds after the last one."""

    def __init__(self, step=10.0):
        self.step = step
        self.value = 0.0

    def __call__(self):
        reading = self.value
        self.value += self.step
        return reading


class _FakeTime:
    """A stand-in for ``optimize``'s ``time``, advancing on every read."""

    def __init__(self, step=10.0):
        self.clock = _Steps(step)

    def monotonic(self):
        return self.clock()


class _FakeResult:
    """What ``minimize`` answers, as far as the glue reads it."""

    def __init__(self, status=1, nit=0, message="stubbed run", success=True):
        self.status = status
        self.nit = nit
        self.message = message
        self.success = success


def _stub_run(monkeypatch, result=None):
    """Replace the dls call with one that changes nothing."""
    monkeypatch.setattr(opt, "minimize", lambda problem, method, **kw: result or _FakeResult())


def _user_merit(lens, operands):
    """``sum_squared`` of these operand dicts alone, on this lens, batched."""
    problem = OptimizationProblem(batching=False)
    for row in operands:
        inputs = {
            key: value
            for key, value in row.items()
            if key not in ("name", "weight", "target", "min", "max")
            and value is not None
        }
        problem.add_operand(
            operand_type=row["name"],
            target=row.get("target"),
            min_val=row.get("min"),
            max_val=row.get("max"),
            weight=row.get("weight", 1.0),
            input_data={"optic": lens, **inputs},
        )
    problem.enable_batching()
    return _number(problem.sum_squared())


def _watched_run(session, handle, variables, operands, monkeypatch, *, edge=None, **kwargs):
    """Run ``optimize`` for real; hand back its result and what the run left.

    The dict describes the design as ``minimize`` returned it, **before** this
    tool's own restore: a design the tool throws away because it no longer
    verifies still shows where the run got to, which is what the floor tests
    measure. ``gaps`` maps each gap Optiland puts floors on to its thickness in
    mm; ``edge`` is only computed when ``edge`` names the gap to measure it on.
    """
    real = opt.minimize
    seen = {}

    def spy(problem, method, **call_kwargs):
        lens = problem.operands.operands[0].input_data["optic"]
        seen["lens"] = lens
        result = real(problem, method, **call_kwargs)
        total = len(lens.surfaces)
        seen["gaps"] = {gap: _thickness(lens, gap) for gap in range(1, total - 2)}
        if edge is not None:
            seen["edge"] = _operand_value(
                "edge_thickness", optic=lens, surface_number=edge
            )
        return result

    monkeypatch.setattr(opt, "minimize", spy)
    result = session.optimize(handle, variables, operands, **kwargs)
    return result, seen


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


@pytest.fixture
def rough(session, cooke):
    """The Cooke triplet with surface 1 bent off its optimum: room to improve."""
    session.set_surface(cooke, 1, radius=22.01359 * 1.15)
    return cooke


# --- a kept run is stored, and is the run's own lens -------------------------


def test_a_budget_stop_that_improves_is_kept_and_stored(session, rough, monkeypatch):
    monkeypatch.setattr(opt, "time", _FakeTime(step=10.0))
    before = _shape(session._get(rough))
    result = session.optimize(
        rough, ONE_RADIUS, [RMS], floors=None, maxiter=1000, max_seconds=5
    )
    _dumps(result)
    assert result["verdict"] == "pass", result["why"]
    assert result["restored"] is False
    assert result["budget_reached"] is True
    assert result["stop_reason"] == "time_budget"
    assert result["iterations"] >= 1
    assert result["floors"] is None
    assert result["merit_after"] < result["merit_before"]
    assert result["gain_pct"] == pytest.approx(
        100.0 * (result["merit_before"] - result["merit_after"]) / result["merit_before"]
    )
    stored = session._get(rough)
    assert _shape(stored) != before
    rebuild = OptimizationProblem(batching=False)
    rebuild.add_operand(
        operand_type=RMS["name"],
        target=0.0,
        weight=1.0,
        input_data={"optic": stored, "surface_number": -1, "Hx": 0.0, "Hy": 0.0,
                    "num_rays": 5, "wavelength": 0.55, "distribution": "hexapolar"},
    )
    rebuild.enable_batching()
    assert _number(rebuild.sum_squared()) == pytest.approx(
        result["merit_after"], rel=1e-12
    )


def test_the_result_is_json_strict_and_carries_every_key(session, rough, monkeypatch):
    _stub_run(monkeypatch)
    result = session.optimize(rough, ONE_RADIUS, [RMS], floors=None)
    _dumps(result)
    assert set(result) == {
        "handle",
        "verdict",
        "why",
        "merit_before",
        "merit_after",
        "quality_before",
        "quality_after",
        "gain_pct",
        "stop_reason",
        "budget_reached",
        "iterations",
        "evaluations",
        "run_time_s",
        "optimizer_message",
        "floors",
        "warnings",
        "restored",
        "readback",
        "trail",
        "merit_now",
        "second_pass",
    }
    assert result["handle"] == rough
    assert result["readback"]["num_surfaces"] == len(session._get(rough).surfaces)
    assert result["optimizer_message"] == "stubbed run"


def test_the_tool_hands_the_budget_to_minimize_as_a_wall_clock(
    session, rough, monkeypatch
):
    seen = {}
    real = opt.minimize

    def spy(problem, method, **call_kwargs):
        seen["method"] = method
        seen.setdefault("stops", []).append(call_kwargs.get("stop"))
        return real(problem, method, **call_kwargs)

    monkeypatch.setattr(opt, "minimize", spy)
    result = session.optimize(rough, ONE_RADIUS, [RMS], floors=None, max_seconds=30)
    _dumps(result)
    assert seen["method"] == "dls"
    assert all(isinstance(stop, _WallClock) for stop in seen["stops"])
    # the first run's: a second pass has what the first left
    assert seen["stops"][0].max_seconds == 30.0
    assert all(stop.max_seconds < 30.0 for stop in seen["stops"][1:])


# --- anything not kept leaves the handle alone -------------------------------


def _assert_untouched(session, handle, before, original):
    assert _shape(session._get(handle)) == before
    assert session._get(handle) is original


def test_a_worse_end_is_not_kept(session, rough, monkeypatch):
    original = session._get(rough)
    before = _shape(original)
    real_sum = OptimizationProblem.sum_squared
    worse = {"now": False}
    seen = {}

    def sum_squared(self):
        # the run's own recompute sees a big finite merit; the start does not
        return be.array(1e6) if worse["now"] else real_sum(self)

    def worsen(problem, method, **kwargs):
        # the run moves the lens it was handed on a value its own
        # restore does not undo, so dropping copy.deepcopy(original) leaves
        # the handle's lens behind this test
        seen["problem"] = problem
        problem.variables[0].optic.updater.set_thickness(500.0, 3)
        worse["now"] = True
        return _FakeResult(nit=1)

    monkeypatch.setattr(OptimizationProblem, "sum_squared", sum_squared)
    monkeypatch.setattr(opt, "minimize", worsen)
    result = session.optimize(rough, ONE_RADIUS, [RMS], floors=None)
    _dumps(result)
    assert result["verdict"] == "fail", result["why"]
    assert "worse" in result["why"]
    assert result["restored"] is True
    assert seen["problem"].variables[0].optic is not original
    _assert_untouched(session, rough, before, original)


def test_a_lens_that_stops_verifying_is_not_kept(session, rough, monkeypatch):
    original = session._get(rough)
    before = _shape(original)

    class _Report:
        verdict = "fail"
        why = "forced: the image is gone"
        warnings = ()
        checks = ()

    _stub_run(monkeypatch)
    monkeypatch.setattr(opt, "verify_system", lambda lens: _Report())
    result = session.optimize(rough, ONE_RADIUS, [RMS], floors=None)
    _dumps(result)
    assert result["verdict"] == "fail", result["why"]
    assert "does not verify" in result["why"]
    assert result["restored"] is True
    _assert_untouched(session, rough, before, original)


def test_a_run_that_raises_is_not_kept(session, rough, monkeypatch):
    original = session._get(rough)
    before = _shape(original)
    seen = {}

    def boom(problem, method, **kwargs):
        # mutate before raising, on a value the restore does not
        # undo, so dropping copy.deepcopy(original) leaves the handle's lens
        # behind this test
        seen["problem"] = problem
        problem.variables[0].optic.updater.set_thickness(500.0, 3)
        raise RuntimeError("solver blew up")

    monkeypatch.setattr(opt, "minimize", boom)
    result = session.optimize(rough, ONE_RADIUS, [RMS], floors=None)
    _dumps(result)
    assert result["verdict"] == "fail", result["why"]
    assert "RuntimeError" in result["why"]
    assert result["restored"] is True
    assert result["merit_after"] is None
    assert result["gain_pct"] is None
    assert result["stop_reason"] is None
    assert result["iterations"] is None
    assert seen["problem"].variables[0].optic is not original
    _assert_untouched(session, rough, before, original)


# --- the floors hold --------------------------------------------------------


def test_the_glass_floor_holds_against_a_target_of_zero(session, cooke, monkeypatch):
    result, seen = _watched_run(
        session, cooke, THICK_1, [CT_1], monkeypatch, maxiter=400, max_seconds=120
    )
    _dumps(result)
    floor = result["floors"]["min_center_glass"]
    assert floor == pytest.approx(1.5, rel=5e-2)
    assert seen["gaps"][1] >= 0.995 * floor
    assert seen["gaps"][1] < 3.2  # it was pulled down from 3.25896


def test_the_air_floor_holds_against_a_target_of_zero(session, cooke, monkeypatch):
    result, seen = _watched_run(
        session,
        cooke,
        [{"type": "thickness", "surface": 2}],
        [CT_2],
        monkeypatch,
        maxiter=400,
        max_seconds=120,
    )
    _dumps(result)
    floor = result["floors"]["min_center_air"]
    assert floor == pytest.approx(0.5, rel=5e-2)
    assert seen["gaps"][2] >= 0.995 * floor
    assert seen["gaps"][2] < 6.0  # it was pulled down from 6.00755


def test_the_edge_floor_holds_against_a_target_of_zero(session, cooke, monkeypatch):
    result, seen = _watched_run(
        session,
        cooke,
        ONE_RADIUS,
        [EDGE_1],
        monkeypatch,
        edge=1,
        maxiter=400,
        max_seconds=120,
    )
    _dumps(result)
    floor = result["floors"]["min_edge_glass"]
    assert floor == pytest.approx(0.9, rel=5e-2)
    assert seen["edge"] >= 0.995 * floor


def test_without_floors_the_glass_is_crushed(session, cooke, monkeypatch):
    result, seen = _watched_run(
        session,
        cooke,
        THICK_1,
        [CT_1],
        monkeypatch,
        floors=None,
        maxiter=400,
        max_seconds=120,
    )
    _dumps(result)
    assert result["floors"] is None
    # the run itself crushed the element; the tool may well have restored it,
    # and `merit_after` still reports what the run reached
    assert seen["gaps"][1] < 0.5 * 1.5  # the floor would have held it at 1.5
    assert result["merit_after"] < result["merit_before"]


def test_the_floor_weight_outranks_the_strongest_quality_row(session, cooke, monkeypatch):
    seen = {}
    real = OptimizationProblem.add_physical_constraints

    def spy(self, optic, **kwargs):
        seen.update(kwargs)
        return real(self, optic, **kwargs)

    monkeypatch.setattr(OptimizationProblem, "add_physical_constraints", spy)
    _stub_run(monkeypatch)
    strong = dict(RMS, weight=3.0)
    result = session.optimize(cooke, ONE_RADIUS, [strong])
    _dumps(result)
    assert seen["mode"] == "penalty"
    assert seen["weight"] == pytest.approx(300.0)


# --- the dummy gap, and batching ---------------------------------------------


def _with_dummy(session, cooke, material):
    """Insert a zero-thickness gap after surface 3, of ``material``."""
    session.insert_surface(cooke, 3, 50.0, 0.0, material)
    return cooke


def test_a_zero_air_dummy_costs_the_merit_nothing(session, cooke, monkeypatch):
    _with_dummy(session, cooke, "air")
    _stub_run(monkeypatch)
    result = session.optimize(
        cooke, ONE_RADIUS, [CT_1], floors={"min_center_air": 0.4}, maxiter=20
    )
    _dumps(result)
    assert result["merit_before"] == pytest.approx(
        _user_merit(session._get(cooke), [CT_1]), rel=1e-12
    )


def test_a_dummy_air_gap_that_is_a_variable_keeps_its_floor(session, cooke, monkeypatch):
    _with_dummy(session, cooke, "air")
    _stub_run(monkeypatch)
    result = session.optimize(
        cooke,
        [{"type": "thickness", "surface": 3}],
        [CT_1],
        floors={"min_center_air": 0.4},
        maxiter=20,
    )
    _dumps(result)
    alone = _user_merit(session._get(cooke), [CT_1])
    # its floor row is the penalty of a 0-thickness air gap held to 0.4
    assert result["merit_before"] == pytest.approx(alone + (100.0 * 0.4) ** 2, rel=1e-9)


def test_a_zero_glass_dummy_keeps_its_floor_row(session, cooke, monkeypatch):
    _with_dummy(session, cooke, "N-BK7")
    _stub_run(monkeypatch)
    result = session.optimize(
        cooke, ONE_RADIUS, [CT_1], floors={"min_center_glass": 0.4}, maxiter=20
    )
    _dumps(result)
    alone = _user_merit(session._get(cooke), [CT_1])
    assert result["merit_before"] > alone + 1.0


def test_batching_is_enabled_exactly_once_per_run(session, cooke, monkeypatch):
    # the count is of the run's problem; merit_now builds its own
    monkeypatch.setattr("optivibe_optiland.session._merit_now", lambda *args: None)
    calls = []
    real = OptimizationProblem.enable_batching

    def spy(self):
        calls.append(1)
        return real(self)

    monkeypatch.setattr(OptimizationProblem, "enable_batching", spy)
    _stub_run(monkeypatch)
    result = session.optimize(cooke, ONE_RADIUS, [CT_1], floors=None)
    _dumps(result)
    assert len(calls) == 1
    calls.clear()
    result = session.optimize(cooke, ONE_RADIUS, [CT_1], floors={"min_center_air": 0.4})
    _dumps(result)
    assert len(calls) == 1


# --- the floor values -------------------------------------------------------


@pytest.mark.parametrize(
    ("efl", "expected"),
    [
        (100.0, {"min_center_air": 1.0, "min_center_glass": 3.0, "min_edge_glass": 1.8}),
        (1.0, {"min_center_air": 0.02, "min_center_glass": 0.1, "min_edge_glass": 0.06}),
        (-100.0, {"min_center_air": 1.0, "min_center_glass": 3.0, "min_edge_glass": 1.8}),
    ],
)
def test_the_default_floors_follow_the_focal_length(
    session, cooke, monkeypatch, efl, expected
):
    monkeypatch.setattr(Paraxial, "f2", lambda self: be.array(efl))
    # the shares themselves: a single call would lower them to fit the Cooke
    monkeypatch.setattr(session, "_full_floors", True)
    _stub_run(monkeypatch)
    result = session.optimize(cooke, THICK_1, [CT_1])
    _dumps(result)
    assert set(result["floors"]) == set(expected)
    for key, value in expected.items():
        assert result["floors"][key] == pytest.approx(value, rel=1e-9)


def test_a_floors_dict_replaces_the_defaults(session, cooke, monkeypatch):
    monkeypatch.setattr(Paraxial, "f2", lambda self: be.array(100.0))
    _stub_run(monkeypatch)
    result = session.optimize(
        cooke, THICK_1, [CT_1], floors={"min_edge_air": 0.25}
    )
    _dumps(result)
    assert result["floors"] == {"min_edge_air": 0.25}


@pytest.mark.parametrize("efl", [0.0, float("inf")])
def test_an_afocal_lens_cannot_have_default_floors(session, cooke, monkeypatch, efl):
    monkeypatch.setattr(Paraxial, "f2", lambda self: be.array(efl))
    _stub_run(monkeypatch)
    before = _shape(session._get(cooke))
    with pytest.raises(ValueError) as info:
        session.optimize(cooke, THICK_1, [CT_1])
    assert str(info.value).startswith("[optic_refused]")
    assert "focal length" in str(info.value)
    assert _shape(session._get(cooke)) == before


def test_an_afocal_lens_with_given_floors_runs(session, cooke, monkeypatch):
    monkeypatch.setattr(Paraxial, "f2", lambda self: be.array(float("inf")))
    _stub_run(monkeypatch)
    result = session.optimize(cooke, THICK_1, [CT_1], floors={"min_center_air": 0.4})
    _dumps(result)
    assert result["floors"] == {"min_center_air": 0.4}


# --- the start check --------------------------------------------------------


def test_an_untraceable_start_names_the_operand(session, cooke):
    session.set_surface(cooke, 2, radius=0.5)  # the off-axis rays miss the lens
    before = _shape(session._get(cooke))
    with pytest.raises(ValueError) as info:
        session.optimize(cooke, ONE_RADIUS, [dict(RMS, Hy=1.0)])
    text = str(info.value)
    assert text.startswith("[optic_refused]")
    assert "#0 rms_spot_size" in text
    assert _shape(session._get(cooke)) == before


def test_a_bad_ray_operand_value_is_refused_as_the_start(session, cooke):
    before = _shape(session._get(cooke))
    with pytest.raises(ValueError) as info:
        session.optimize(cooke, ONE_RADIUS, [dict(RMS, distribution="bogus")])
    text = str(info.value)
    assert text.startswith("[optic_refused]")
    assert "#0 rms_spot_size" in text
    assert _shape(session._get(cooke)) == before


def test_a_thickness_operand_past_the_lens_is_a_refusal_not_a_crash(session, cooke):
    before = _shape(session._get(cooke))
    with pytest.raises(ValueError) as info:
        session.optimize(
            cooke,
            ONE_RADIUS,
            [{"name": "center_thickness", "surface_number": 99, "target": 0.0}],
        )
    text = str(info.value)
    assert text.startswith("[optic_refused]")
    assert "Could not evaluate the start" in text or "center_thickness" in text
    assert _shape(session._get(cooke)) == before


# --- the refusals, with their exact messages ---------------------------------


_ARGS = {"variables": ONE_RADIUS, "operands": [CT_1]}
_ARG_REFUSALS = [
    (
        {"variables": [], "operands": [CT_1]},
        "out_of_range",
        "variables must be a list of 1 to 60 dicts, each with type, surface, "
        "coeff, min, max.",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": []},
        "out_of_range",
        "operands must be a list of 1 to 200 dicts, each with a name, its inputs "
        "and optionally weight, target, min and max.",
        None,
    ),
    (
        {"variables": [5], "operands": [CT_1]},
        "bad_input",
        "variables[0] must be a dict, got 5.",
        None,
    ),
    (
        {"variables": [{"type": "radius", "surface": 1, "reli": 1}], "operands": [CT_1]},
        "bad_input",
        "variables[0] has unknown keys ['reli']; the keys are type, surface, "
        "coeff, min, max.",
        None,
    ),
    (
        {"variables": [{"type": "radius"}], "operands": [CT_1]},
        "bad_input",
        "variables[0] must give surface.",
        None,
    ),
    (
        {"variables": [{"type": "curve", "surface": 1}], "operands": [CT_1]},
        "unknown_name",
        "Unknown variables[0].type 'curve'. Available: radius, thickness, conic, "
        "asphere_coeff, reciprocal_radius.",
        None,
    ),
    (
        {"variables": [{"type": "radius", "surface": 1.0}], "operands": [CT_1]},
        "bad_input",
        "variables[0].surface must be an integer, got 1.0.",
        None,
    ),
    (
        {"variables": [{"type": "radius", "surface": 0}], "operands": [CT_1]},
        "out_of_range",
        "variables[0].surface must be between 1 and 6, the surfaces between the "
        "object at 0 and the image at 7, got 0.",
        None,
    ),
    (
        {"variables": [{"type": "radius", "surface": 7}], "operands": [CT_1]},
        "out_of_range",
        "variables[0].surface must be between 1 and 6, the surfaces between the "
        "object at 0 and the image at 7, got 7.",
        None,
    ),
    (
        {
            "variables": [{"type": "asphere_coeff", "surface": 1}],
            "operands": [CT_1],
        },
        "bad_input",
        "variables[0] must give coeff, the number of the aspheric term, for an "
        "asphere_coeff variable.",
        None,
    ),
    (
        {"variables": [{"type": "radius", "surface": 1, "coeff": 0}], "operands": [CT_1]},
        "bad_input",
        "variables[0] must not give coeff: only an asphere_coeff variable has a "
        "term number, got 0.",
        "drop coeff, or ask for an asphere_coeff variable",
    ),
    (
        {"variables": [{"type": "asphere_coeff", "surface": 1, "coeff": -1}], "operands": [CT_1]},
        "out_of_range",
        "variables[0].coeff must be 1 or more, got -1.",
        None,
    ),
    (
        {
            "variables": [{"type": "radius", "surface": 1, "min": 2.0, "max": 1.0}],
            "operands": [CT_1],
        },
        "bad_input",
        "variables[0].min must be less than variables[0].max, got 2.0 and 1.0.",
        None,
    ),
    (
        {"variables": [dict(ONE_RADIUS[0]), dict(ONE_RADIUS[0])], "operands": [CT_1]},
        "bad_input",
        "variables[1] repeats the variable of type 'radius' on surface 1; a "
        "variable is added once.",
        None,
    ),
    (
        {
            "variables": [{"type": "asphere_coeff", "surface": 1, "coeff": 0}],
            "operands": [CT_1],
        },
        "optic_refused",
        "~make it aspheric with set_asphere first; zeros are allowed",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [5]},
        "bad_input",
        "operands[0] must be a dict, got 5.",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [{"surface_number": 1}]},
        "bad_input",
        "operands[0] must give a name, one of Optiland's operands such as "
        "'rms_spot_size'.",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [{"name": ["f2"], "target": 50.0}]},
        "bad_input",
        "operands[0].name must be a string, got ['f2'].",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [{"name": {}, "target": 50.0}]},
        "bad_input",
        "operands[0].name must be a string, got {}.",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [{"name": 5, "target": 50.0}]},
        "bad_input",
        "operands[0].name must be a string, got 5.",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [dict(CT_1, colour=None)]},
        "bad_input",
        "operands[0]: 'center_thickness' does not take colour; it takes "
        "surface_number.",
        "check the operand's inputs against its name and call again",
    ),
    (
        {
            "variables": ONE_RADIUS,
            "operands": [
                {
                    "name": "center_thickness",
                    "surface_number": None,
                    "target": 0.0,
                }
            ],
        },
        "bad_input",
        "operands[0] must give surface_number for the operand "
        "'center_thickness'.",
        "check the operand's inputs against its name and call again",
    ),
    (
        {"variables": ONE_RADIUS, "operands": [dict(CT_1, optic=None)]},
        "bad_input",
        "operands[0] must not give optic: the tool binds the lens under the "
        "handle itself.",
        "drop optic from the operand's inputs",
    ),
    (
        {"variables": ONE_RADIUS, "operands": [{"name": "center_thicknes", "surface_number": 1, "target": 0.0}]},
        "unknown_name",
        None,
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [{"name": "zzz_not_an_operand"}]},
        "unknown_name",
        None,
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [{"name": "center_thickness", "surface_number": 1, "target": 1.0, "min": 0.0}]},
        "bad_input",
        "operands[0] must give target or min/max, not both: an operand is either "
        "an equality or an inequality.",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [{"name": "center_thickness", "surface_number": 1}]},
        "bad_input",
        "operands[0] must give target, or at least one of min and max.",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [{"name": "center_thickness", "surface_number": 1, "min": 2.0, "max": 1.0}]},
        "bad_input",
        "operands[0].min must be at most operands[0].max, got 2.0 and 1.0.",
        None,
    ),
    (
        {
            "variables": ONE_RADIUS,
            "operands": [
                {
                    "name": "center_thickness",
                    "optic": 3,
                    "surface_number": 1,
                    "target": 0.0,
                }
            ],
        },
        "bad_input",
        "operands[0] must not give optic: the tool binds the lens under the handle "
        "itself.",
        "drop optic from the operand's inputs",
    ),
    (
        {
            "variables": ONE_RADIUS,
            "operands": [
                {
                    "name": "center_thickness",
                    "surface_number": 1,
                    "target": 0.0,
                    "colour": "red",
                }
            ],
        },
        "bad_input",
        "operands[0]: 'center_thickness' does not take colour; it takes "
        "surface_number.",
        "check the operand's inputs against its name and call again",
    ),
    (
        {"variables": ONE_RADIUS, "operands": [dict(CT_1, weight=0)]},
        "out_of_range",
        "operands[0].weight must be greater than 0, got 0.",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [dict(CT_1, weight="x")]},
        "bad_input",
        "operands[0].weight must be a number, got 'x'.",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [CT_1], "floors": "sometimes"},
        "bad_input",
        "floors must be 'default', null, or a dict of min_center_glass, "
        "min_edge_glass, min_center_air, min_edge_air, got 'sometimes'.",
        "use 'default', pass null to run without floors, or give a dict of the "
        "floor names",
    ),
    (
        {"variables": ONE_RADIUS, "operands": [CT_1], "floors": {}},
        "bad_input",
        "floors must give at least one of min_center_glass, min_edge_glass, "
        "min_center_air, min_edge_air as a number greater than 0; pass null to "
        "run without floors.",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [CT_1], "floors": {"min_center_glass": None}},
        "bad_input",
        "floors must give at least one of min_center_glass, min_edge_glass, "
        "min_center_air, min_edge_air as a number greater than 0; pass null to "
        "run without floors.",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [CT_1], "floors": {"min_center_plastic": 1.0}},
        "bad_input",
        "floors has unknown keys ['min_center_plastic']; the keys are "
        "min_center_glass, min_edge_glass, min_center_air, min_edge_air.",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [CT_1], "floors": {"min_center_glass": 0}},
        "out_of_range",
        "floors.min_center_glass must be greater than 0, got 0.",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [CT_1], "maxiter": 0},
        "out_of_range",
        "maxiter must be from 1 to 100000, got 0.",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [CT_1], "maxiter": 1.5},
        "bad_input",
        "maxiter must be an integer, got 1.5.",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [CT_1], "max_seconds": 301},
        "out_of_range",
        "max_seconds must be from 1 to 300, got 301.",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [CT_1], "max_seconds": True},
        "bad_input",
        "max_seconds must be a number, got True.",
        None,
    ),
    (
        {"variables": [dict(ONE_RADIUS[0]) for _ in range(61)], "operands": [CT_1]},
        "out_of_range",
        "variables must be a list of 1 to 60 dicts, each with type, surface, "
        "coeff, min, max.",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [dict(CT_1) for _ in range(201)]},
        "out_of_range",
        "operands must be a list of 1 to 200 dicts, each with a name, its inputs "
        "and optionally weight, target, min and max.",
        None,
    ),
    (
        {"variables": {"type": "radius", "surface": 1}, "operands": [CT_1]},
        "out_of_range",
        "variables must be a list of 1 to 60 dicts, each with type, surface, "
        "coeff, min, max.",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [CT_1], "floors": ["min_center_air"]},
        "bad_input",
        "floors must be 'default', null, or a dict of min_center_glass, "
        "min_edge_glass, min_center_air, min_edge_air, got ['min_center_air'].",
        None,
    ),
    (
        {"variables": ONE_RADIUS, "operands": [CT_1], "max_seconds": float("inf")},
        "out_of_range",
        "max_seconds must be finite, got inf.",
        None,
    ),
]


def _refuse_kwargs(session, handle, kwargs, code, message, fix):
    remedy = FIX[Refusal(code)] if fix is None else fix
    with pytest.raises(ValueError) as info:
        session.optimize(handle, **kwargs)
    text = str(info.value)
    assert text.startswith(f"[{code}] "), text
    if message is None:
        return
    if message.startswith("~"):
        assert message[1:] in text, text
    else:
        assert text == f"[{code}] {message} Fix: {remedy}", text


@pytest.mark.parametrize(("kwargs", "code", "message", "fix"), _ARG_REFUSALS)
def test_each_argument_refusal_keeps_its_exact_message_and_its_lens(
    session, cooke, kwargs, code, message, fix
):
    original = session._get(cooke)
    before = _shape(original)
    _refuse_kwargs(session, cooke, kwargs, code, message, fix)
    _assert_untouched(session, cooke, before, original)


def test_an_unknown_handle_lists_the_known_ones(session, cooke):
    with pytest.raises(ValueError) as info:
        session.optimize("zzz", **_ARGS)
    assert str(info.value) == (
        "[unknown_handle] Unknown handle 'zzz'. Known handles: lens-1. "
        f"Fix: {FIX[Refusal.UNKNOWN_HANDLE]}"
    )


def test_a_lens_with_no_stop_is_refused(session):
    handle = session.new_lens()["handle"]
    session.set_system(handle, **SYSTEM)
    with pytest.raises(ValueError) as info:
        session.optimize(handle, **_ARGS)
    assert str(info.value) == (
        "[no_stop] the lens has no aperture stop, so nothing can be traced "
        "through it. Fix: set one with insert_surface or set_surface "
        "(is_stop=True)"
    )


def test_a_lens_with_no_fields_is_refused(session):
    handle = session.new_lens()["handle"]
    session.insert_surface(handle, 1, 25.0, 2.0, "N-BK7", is_stop=True)
    with numpy_backend():  # session lenses are only ever built on NumPy
        lens = session._get(handle)
        lens.set_aperture("EPD", 5.0)
        lens.wavelengths.add(value=0.55, is_primary=True)
    with pytest.raises(ValueError) as info:
        session.optimize(handle, **_ARGS)
    assert str(info.value) == (
        "[unsupported_system] this lens cannot be read as a system: the lens "
        f"has no fields. Fix: {FIX[Refusal.UNSUPPORTED_SYSTEM]}"
    )


def test_an_unknown_operand_lists_the_close_names(session, cooke):
    with pytest.raises(ValueError) as info:
        session.optimize(cooke, ONE_RADIUS, [{"name": "rms_wavefron", "target": 0.0}])
    text = str(info.value)
    assert text.startswith("[unknown_name] Unknown operand 'rms_wavefron'.")
    assert "Did you mean:" in text
    assert "rms_wavefront" in text
    assert "Available:" not in text  # the close names stand in for the whole list


def test_an_unsuggestable_operand_lists_every_name(session, cooke):
    with pytest.raises(ValueError) as info:
        session.optimize(cooke, ONE_RADIUS, [{"name": "zzz_not_an_operand"}])
    assert str(info.value) == (
        "[unknown_name] Unknown operand 'zzz_not_an_operand'. Available: "
        f"{', '.join(sorted(operand_registry))}. Fix: "
        f"{FIX[Refusal.UNKNOWN_NAME]}"
    )


def test_a_floors_dict_with_a_null_applies_only_its_value(session, cooke, monkeypatch):
    _stub_run(monkeypatch)
    result = session.optimize(
        cooke,
        THICK_1,
        [CT_1],
        floors={"min_center_air": 0.4, "min_center_glass": None},
    )
    _dumps(result)
    assert result["floors"] == {"min_center_air": 0.4}


# --- uncoded exceptions and JSON safety --------------------------------------


def test_a_failing_batch_plan_is_a_coded_refusal(session, cooke, monkeypatch):
    # enable_batching builds Optiland's batch plan from the
    # operand input values; a TypeError there refuses [optic_refused] and
    # leaves the lens under the handle untouched
    original = session._get(cooke)
    before = _shape(original)

    def boom(self):
        raise TypeError("unhashable input in the batch plan")

    monkeypatch.setattr(OptimizationProblem, "enable_batching", boom)
    with pytest.raises(ValueError) as info:
        session.optimize(cooke, ONE_RADIUS, [CT_1], floors=None)
    text = str(info.value)
    assert text.startswith("[optic_refused]")
    assert "TypeError" in text
    _assert_untouched(session, cooke, before, original)


def test_a_failing_operand_add_is_a_coded_refusal(session, cooke, monkeypatch):
    # add_operand runs Optiland code on the checked operand dicts; a
    # raise there refuses [optic_refused] with the lens under the handle
    # untouched
    original = session._get(cooke)
    before = _shape(original)

    def boom(self, **kwargs):
        raise TypeError("bad operand spec")

    monkeypatch.setattr(OptimizationProblem, "add_operand", boom)
    with pytest.raises(ValueError) as info:
        session.optimize(cooke, ONE_RADIUS, [CT_1], floors=None)
    text = str(info.value)
    assert text.startswith("[optic_refused]")
    assert "the operands were refused" in text
    _assert_untouched(session, cooke, before, original)


def test_a_failing_dummy_filter_is_a_coded_refusal(session, cooke, monkeypatch):
    # the dummy and untouched-row filter reads indices and evaluates operand values on
    # the dropped rows; a raise there refuses [optic_refused] with the
    # floors' message and the lens under the handle untouched
    _with_dummy(session, cooke, "air")
    _stub_run(monkeypatch)
    original = session._get(cooke)
    before = _shape(original)

    def boom(lens, gap):
        raise RuntimeError("index lookup blew up")

    monkeypatch.setattr("optivibe_optiland.session._is_air_gap", boom)
    with pytest.raises(ValueError) as info:
        session.optimize(
            cooke, ONE_RADIUS, [CT_1], floors={"min_center_air": 0.4}, maxiter=20
        )
    text = str(info.value)
    assert text.startswith("[optic_refused]")
    assert "the physical floors were refused" in text
    _assert_untouched(session, cooke, before, original)


def test_an_optional_operand_input_given_as_null_is_omitted(
    session, cooke, monkeypatch
):
    # distribution is an optional input of rms_spot_size, so null counts
    # as omitted; a key the operand does not take is refused even as null
    # (those cases ride in _ARG_REFUSALS)
    _stub_run(monkeypatch)
    result = session.optimize(
        cooke, ONE_RADIUS, [dict(RMS, distribution=None)], floors=None
    )
    _dumps(result)
    assert result["verdict"] == "pass", result["why"]


def test_the_gain_of_a_tiny_merit_stays_json_finite():
    # 100 * (1e-307 - 1.0) / 1e-307 overflows to -inf, which a strict
    # json.dumps refuses; the gain is reported as null instead
    assert _gain_pct(1e-307, 1.0) is None
    assert _gain_pct(100.0, 50.0) == pytest.approx(50.0)
    assert _gain_pct(0.0, 3.0) == 0.0
    assert _gain_pct(None, 1.0) is None


def test_the_session_scalar_reads_a_one_element_array():
    # Optiland hands back 1-d one-element arrays (f2(), thickness,
    # operand.value); float(array) is a NumPy deprecation, ravel()[0] is not
    assert _scalar(be.array([2.5])) == 2.5
    assert _scalar(be.array(3.25)) == 3.25


# --- no constant floor row ----------------------------------------------------


def test_the_measured_cooke_run_loses_its_constant_floor_penalty(session, cooke):
    # Six radius variables can bend every edge of the Cooke
    # triplet but move no centre thickness, so the ~1.0 mm F2 element under its
    # ~1.5 mm default centre floor no longer adds a constant (W x 0.5)^2 to
    # every evaluation; it surfaces as a floor_violation warning instead.
    # Mutations: keeping untouched rows (the merit is swamped again and the
    # gain vanishes) or dropping the warning.
    lens = session._get(cooke)
    alone = _user_merit(lens, COOKE_OPS)
    result = session.optimize(cooke, SIX_RADII, COOKE_OPS, max_seconds=20)
    _dumps(result)
    assert result["merit_before"] == pytest.approx(alone, rel=1e-12)
    assert result["gain_pct"] > 1
    assert any(
        w.startswith("floor_violation:")
        and "gap after surface 3" in w
        and "centre floor" in w
        for w in result["warnings"]
    ), result["warnings"]


def test_a_mirrored_floor_is_judged_by_magnitude_and_named_as_given():
    broken = SimpleNamespace(
        operand_type="center_thickness", min_val=None, max_val=-1.5,
        value=be.array(-0.99997),
    )
    assert _floor_violation_note(broken, 3, "centre") == (
        "floor_violation: the gap after surface 3 is -1 mm, under its centre "
        "floor 1.5 mm, and no variable can change it"
    )
    satisfied = SimpleNamespace(
        operand_type="edge_thickness", min_val=0.9, max_val=None,
        value=be.array(1.4),
    )
    assert _floor_violation_note(satisfied, 5, "edge") is None


# --- registration ------------------------------------------------------------


def test_optimize_is_registered_with_its_own_annotations_and_docstring(tmp_path):
    tools = asyncio.run(create_server(tmp_path).list_tools())
    (tool,) = [t for t in tools if t.name == "optimize"]
    note = tool.annotations
    assert (
        note.read_only_hint,
        note.destructive_hint,
        note.idempotent_hint,
        note.open_world_hint,
    ) == (False, True, False, False)
    said = inspect.getdoc(DesignSession.optimize)
    assert tool.description == f"{said}\n\n{_MINUTES_NOTES['optimize']}"
    assert "Next:" not in tool.description


def test_the_mcp_layer_turns_a_refusal_into_a_tool_error(tmp_path):
    args = {
        "handle": "nope",
        "variables": [{"type": "radius", "surface": 1}],
        "operands": [
            {"name": "center_thickness", "surface_number": 1, "target": 0.0}
        ],
    }

    async def call():
        server = create_server(tmp_path)
        with pytest.raises(ToolError) as refused:
            await server.call_tool("optimize", args)
        return refused.value

    refused = asyncio.run(call())
    assert not isinstance(refused, UnexpectedToolError)
    assert "[unknown_handle]" in str(refused)


def test_the_merit_after_is_the_robust_merit_of_the_lens_kept(tmp_path, monkeypatch):
    """A real run of a robust wide angle lens. The two aimings differ in the
    merit's last digits, so a merit read with iterative aiming is told apart.

    Mutations: never switched; the merit after the run is read before the
    aiming is put back.
    """
    session = DesignSession(tmp_path)
    lens = WideAngle100FOV()
    radius = float(np.ravel(lens.surfaces[1].geometry.radius)[0])
    lens.updater.set_radius(radius * 1.02, 1)
    lens.ray_tracer.set_aiming("robust")
    handle = session._store(lens)["handle"]
    seen = {}
    real = ses.optimize_and_verify
    real_minimize = opt.minimize

    def spy(problem, lens, optimizer, **kwargs):
        seen.update(problem=problem, lens=lens)
        return real(problem, lens, optimizer, **kwargs)

    def minimize(problem, method, **kwargs):
        seen["mode"] = seen["lens"].ray_tracer.ray_aiming_config["mode"]
        return real_minimize(problem, method, **kwargs)

    monkeypatch.setattr(ses, "optimize_and_verify", spy)
    monkeypatch.setattr(opt, "minimize", minimize)
    answer = session.optimize(
        handle,
        [{"type": "radius", "surface": 1}],
        default_merit={"kind": "spot"},
        floors=None,
        maxiter=15,
    )

    assert answer["verdict"] == "pass", answer["why"]
    assert seen["mode"] == "iterative"
    kept = session._get(handle)
    assert kept.ray_tracer.ray_aiming_config["mode"] == "robust"
    assert kept is seen["lens"]  # the run's copy, so the problem reads it
    robust = _scalar(seen["problem"].sum_squared())
    assert answer["merit_after"] == pytest.approx(robust, rel=1e-10, abs=0)
    kept.ray_tracer.set_aiming("iterative")
    iterative = _scalar(seen["problem"].sum_squared())
    assert iterative != pytest.approx(robust, rel=1e-8, abs=0)
