"""A flat surface's radius as a variable, and a run that made no step.

Each test names the mutation it catches.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mcp")

from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design import optimize as opt  # noqa: E402
from optivibe_optiland.session import _RAMP_KEY, DesignSession  # noqa: E402

from test_stop_inside_step import _plain_run, _stopping, _zoom_run  # noqa: E402
from test_zoom import _base, _positions, _put, _zoom  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SPOT = {"kind": "spot"}
INF = float("inf")
#: the surfaces of the Double Gauss that are not flat, without the two at the back
CURVED = [{"type": "radius", "surface": s} for s in (1, 2, 3, 5)]
EFL = 100.00374787083724
NO_STEP_WHY = "no step was accepted; "
UNCHANGED = "The lens is unchanged."
MOVED = (
    "Only variables that started outside their bounds were moved to the bound."
)


def _refusal_text(surfaces: str) -> str:
    return (
        f"[optic_refused] a radius variable on surface {surfaces}: flat, or too weak "
        "for a radius variable. Fix: leave it out if the surface is to stay flat, "
        "or use type reciprocal_radius there, whose min and max are in 1/mm, not in "
        "mm"
    )


def _no_step(stop_reason: str, lens: str = UNCHANGED) -> str:
    return (
        f"no_step: the optimizer accepted no step ({stop_reason}). {lens} The lens "
        "may be at its best for these variables and this merit, the budget may have "
        "ended before the first step, or no trial made it better: a dry run names "
        "variables without effect. Tell the user."
    )


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _value(value) -> float:
    return float(np.ravel(value)[0])


def _radius(lens, surface) -> float:
    return _value(lens.surfaces[surface].geometry.radius)


def _thickness(lens, surface) -> float:
    return _value(lens.surfaces[surface].thickness)


def _gauss(session) -> str:
    return session.load_lens(sample="DoubleGauss")["handle"]


def _run(session, handle, variables, operands=None, **kwargs):
    kwargs.setdefault("floors", None)
    result = session.optimize(handle, variables, operands, **kwargs)
    json.dumps(result, allow_nan=False)
    return result


def _noted(result) -> list[str]:
    return [w for w in result["warnings"] if w.startswith("no_step")]


def _f2(target=EFL):
    return [{"name": "f2", "target": target}]


def _nothing_is_built_or_run(monkeypatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("built or run before the refusal")

    monkeypatch.setattr(DesignSession, "_build_optimize", never)
    monkeypatch.setattr(DesignSession, "_optimize_zoom", never)
    monkeypatch.setattr(ses, "optimize_and_verify", never)


# -- the refusal ---------------------------------------------------------------


@pytest.mark.parametrize("radius", [INF, -INF, 1e6, -1e6])
def test_a_flat_or_weak_radius_is_refused(session, monkeypatch, radius):
    """Mutations: no check; > for >=; no abs."""
    handle = _gauss(session)
    session._get(handle).surfaces[1].geometry.radius = radius
    _nothing_is_built_or_run(monkeypatch)
    with pytest.raises(ValueError) as info:
        _run(session, handle, [{"type": "radius", "surface": 1}], _f2())
    assert str(info.value) == _refusal_text("1")


@pytest.mark.parametrize("radius", [999999.999, -999999.999])
def test_a_radius_just_under_the_limit_is_a_variable(session, radius):
    """Mutation: a lower limit."""
    lens = session._get(_gauss(session))
    lens.surfaces[1].geometry.radius = radius
    rows = ses._opt_variables(lens, [{"type": "radius", "surface": 1}])
    assert [row["surface"] for row in rows] == [1]


@pytest.mark.parametrize("dry_run", [False, True], ids=["run", "dry run"])
@pytest.mark.parametrize(
    ("surfaces", "named"),
    [((2, 4, 5), "4"), ((8, 1, 6, 2, 4), "4, 6, 8")],
    ids=["one among curved", "several, in surface order"],
)
def test_the_refusal_names_every_flat_surface(
    session, monkeypatch, surfaces, named, dry_run
):
    """Mutations: the first only; the order of the rows."""
    handle = _gauss(session)
    _nothing_is_built_or_run(monkeypatch)
    rows = [{"type": "radius", "surface": s} for s in surfaces]
    with pytest.raises(ValueError) as info:
        _run(session, handle, rows, _f2(), dry_run=dry_run)
    assert str(info.value) == _refusal_text(named)


@pytest.mark.parametrize("tool", ["zoom", "ramp"])
def test_a_zoom_and_a_ramp_refuse_it(session, monkeypatch, tool):
    """Mutation: the check in optimize's plain path only."""
    handle = _zoom(session) if tool == "zoom" else _gauss(session)
    surface = 5 if tool == "zoom" else 4
    rows = [{"type": "radius", "surface": surface}]
    _nothing_is_built_or_run(monkeypatch)
    with pytest.raises(ValueError) as info:
        if tool == "zoom":
            _run(session, handle, rows, default_merit=SPOT)
        else:
            session.ramp_aperture(handle, 3.0, rows, default_merit=SPOT)
    assert str(info.value) == _refusal_text(str(surface))


def test_a_row_that_is_wrong_by_itself_is_refused_first(session):
    """Mutation: the check inside the loop."""
    handle = _gauss(session)
    rows = [{"type": "radius", "surface": 4}, {"type": "radius", "surface": 99}]
    with pytest.raises(ValueError, match=r"^\[out_of_range\]"):
        _run(session, handle, rows, _f2())


@pytest.mark.parametrize(
    "geometry",
    [SimpleNamespace(), SimpleNamespace(radius=None), SimpleNamespace(radius=np.nan)],
    ids=["no radius", "None", "NaN"],
)
def test_a_radius_that_is_no_number_is_not_refused_here(geometry):
    """Mutations: the attribute is taken as there; NaN counts as flat."""
    lens = SimpleNamespace(
        surfaces=[SimpleNamespace(geometry=geometry) for _ in range(3)]
    )
    rows = ses._opt_variables(lens, [{"type": "radius", "surface": 1}])
    assert [row["surface"] for row in rows] == [1]


def test_a_nan_radius_is_answered_or_refused_by_code(session):
    """Mutation: a bare exception of the check."""
    handle = _gauss(session)
    session._get(handle).surfaces[1].geometry.radius = np.nan
    try:
        _run(session, handle, [{"type": "radius", "surface": 1}], _f2())
    except ValueError as exc:
        assert str(exc).startswith("["), exc


# -- a surface that becomes weak inside a ramp ----------------------------------


def test_a_ramp_keeps_what_it_reached_before_a_surface_went_weak(session, monkeypatch):
    """Mutation: bad_input, which ends the ramp and loses the apertures."""
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    start = _value(session._get(handle).aperture.value)
    real = DesignSession.optimize
    weakened = []

    def optimize(self, handle, *args, **kwargs):
        result = real(self, handle, *args, **kwargs)
        if handle == _RAMP_KEY and not weakened:
            self._lenses[handle].surfaces[1].geometry.radius = 1e6
            weakened.append(True)
        return result

    monkeypatch.setattr(DesignSession, "optimize", optimize)
    result = session.ramp_aperture(
        handle,
        start + 0.4,
        [{"type": "radius", "surface": 1}],
        _f2(50.0),
        floors=None,
        step=0.1,
        maxiter=5,
        max_seconds=300,
    )
    json.dumps(result, allow_nan=False)
    first, *rest = result["steps"]
    assert first["outcome"] == "accepted" and rest
    assert {row["outcome"] for row in rest} == {"refused"}
    assert {row["why"] for row in rest} == {_refusal_text("1")}
    lens = session._get(handle)
    assert _value(lens.aperture.value) == first["value"] == result["final_value"]
    assert _radius(lens, 1) == 1e6


# -- the way the refusal advises ------------------------------------------------


@pytest.mark.parametrize(
    "bounds",
    [{"min": -0.02, "max": 0.02}, {"min": 0.0, "max": 0.02}, {"min": 0.0}],
    ids=["both sides of 0", "one side", "min only"],
)
def test_reciprocal_radius_on_the_flat_surface_runs(session, bounds):
    """Mutation: the refusal on both types."""
    without = _run(session, _gauss(session), CURVED, _f2(), default_merit=SPOT)
    handle = _gauss(session)
    row = {"type": "reciprocal_radius", "surface": 4, **bounds}
    result = _run(session, handle, [*CURVED, row], _f2(), default_merit=SPOT)
    assert result["verdict"] == "pass" and result["iterations"] > 10
    assert result["merit_after"] < without["merit_after"]
    assert math.isfinite(_radius(session._get(handle), 4))


def test_reciprocal_radius_on_a_zoom_reaches_every_position(session):
    """Mutation: the refusal on both types."""

    def flat_zoom():
        lens = _base()
        lens.updater.set_radius(np.inf, 4)
        handle = _put(session, lens)
        session.set_zoom(handle, _positions())
        return handle

    rows = [{"type": "radius", "surface": s} for s in (1, 2, 3, 6, 7)]
    without = _run(session, flat_zoom(), rows, default_merit=SPOT, max_seconds=300)
    handle = flat_zoom()
    both = [*rows, {"type": "reciprocal_radius", "surface": 4}]
    result = _run(session, handle, both, default_merit=SPOT, max_seconds=300)
    assert result["verdict"] == "pass", result["why"]
    assert result["iterations"] > 10
    assert result["merit_after"] < without["merit_after"]
    radii = [_radius(session._position(handle, i)[0], 4) for i in range(3)]
    assert math.isfinite(radii[0]) and radii == [radii[0]] * 3


# -- a run that made no step ---------------------------------------------------


def _assert_no_step(result, stop_reason, lens=UNCHANGED):
    assert result["verdict"] == "pass" and result["iterations"] == 0, result
    assert result["stop_reason"] == stop_reason
    assert _noted(result) == [_no_step(stop_reason, lens)]
    assert result["why"].startswith(NO_STEP_WHY + "merit ")
    assert result["why"].endswith("; the lens verifies")


def _assert_no_note(result):
    assert not _noted(result)
    assert not result["why"].startswith("no step")


def test_a_lens_at_its_optimum_says_no_step(session):
    """Mutation: no warning."""
    result = _run(session, _gauss(session), [{"type": "radius", "surface": 1}], _f2())
    _assert_no_step(result, "converged")


def test_a_budget_before_the_first_step_says_no_step(session):
    """Mutation: a text without the stop reason."""
    handle = _gauss(session)
    before = _radius(session._get(handle), 1)
    rows = [{"type": "radius", "surface": 1}]
    result = _run(session, handle, rows, _f2(101.0), maxiter=1)
    _assert_no_step(result, "max_iter")
    assert _radius(session._get(handle), 1) == before


def test_a_run_that_stopped_says_no_step(session, monkeypatch):
    """Mutation: the warning for the budget's reasons only."""
    monkeypatch.setattr(
        opt,
        "minimize",
        lambda problem, method, **kw: SimpleNamespace(
            status=-2, nit=0, message="stub", success=False
        ),
    )
    result = _run(
        session, _gauss(session), [{"type": "radius", "surface": 1}], _f2(101.0)
    )
    _assert_no_step(result, "stopped")


def test_no_step_stands_after_the_floors_and_before_the_run(session):
    """Mutations: no_step before the floors; after the warnings of the run."""
    result = _run(
        session,
        _gauss(session),
        [{"type": "thickness", "surface": 1}],
        _f2(101.0),
        floors={"min_center_glass": 50.0},
        maxiter=1,
    )
    heads = [w.split(":")[0] for w in result["warnings"]]
    at = heads.index("no_step")
    assert at >= 2 and all(head.startswith("floor_") for head in heads[:at])
    assert heads[at + 1 :] == ["stop_frozen"]


@pytest.mark.parametrize(
    ("bound", "offset", "lens"),
    [("min", 0.5, MOVED), ("max", -0.5, MOVED), ("min", 0.0, UNCHANGED)]
    + [("max", 0.0, UNCHANGED)],
    ids=["under its min", "over its max", "on its min", "on its max"],
)
def test_a_start_outside_its_bounds_is_said_to_be_moved(session, bound, offset, lens):
    """Mutations: one side not read; <= for <; always unchanged."""
    handle = _gauss(session)
    start = _thickness(session._get(handle), 1)
    rows = [{"type": "thickness", "surface": 1, bound: start + offset}]
    target = {"name": "center_thickness", "surface_number": 1}
    # on the bound, the target lies inside: the budget ends the run, not the bound
    inside = 1.0 if bound == "min" else -1.0
    operands = [{**target, "target": start + (2 * offset or inside)}]
    result = _run(session, handle, rows, operands, maxiter=1)
    _assert_no_step(result, "max_iter", lens)
    assert _thickness(session._get(handle), 1) == pytest.approx(start + offset)


@pytest.mark.parametrize(
    ("limit", "lens"), [(25.0, UNCHANGED), (15.0, MOVED)], ids=["inside", "outside"]
)
def test_a_zoom_reads_the_bounds_of_every_position(session, limit, lens):
    """Mutations: position 0 only; left out of _optimize_zoom."""
    handle = _zoom(session, gaps=((8.0, 17.0), (20.0, 5.0), (12.0, 13.0)))
    rows = [{"type": "thickness", "surface": 2, "max": limit}]
    operands = [{"name": "center_thickness", "surface_number": 2, "target": 10.0}]
    result = _run(session, handle, rows, operands, maxiter=1)
    _assert_no_step(result, "max_iter", lens)
    gaps = [_thickness(session._position(handle, i)[0], 2) for i in range(3)]
    assert gaps == pytest.approx([8.0, min(20.0, limit), 12.0])


def test_a_run_with_a_step_says_nothing_of_it(session):
    """Mutations: always; >= for ==."""
    result = _run(
        session, _gauss(session), [{"type": "radius", "surface": 1}], _f2(101.0)
    )
    assert result["verdict"] == "pass" and result["iterations"] >= 1
    _assert_no_note(result)


def test_a_run_not_kept_says_nothing_of_it(session):
    """Mutations: always; the verdict left out of the guard."""
    rows = [{"type": "radius", "surface": 1, "min": 40.0, "max": 56.0}]
    result = _run(
        session,
        _gauss(session),
        rows,
        _f2(101.0),
        default_merit=SPOT,
        maxiter=1,
    )
    assert result["verdict"] == "fail" and result["iterations"] == 0
    _assert_no_note(result)


@pytest.mark.parametrize("run", [_plain_run, _zoom_run], ids=["plain", "zoom"])
def test_a_stop_before_a_step_says_run_stopped_alone(session, monkeypatch, run):
    """Mutations: always; cancelled left out of the guard."""
    _stopping(monkeypatch, cancelled=True)
    result = run(session)
    assert result["verdict"] == "pass" and result["iterations"] == 0
    assert result["stop_reason"] == "cancelled"
    assert any(w.startswith("run_stopped") for w in result["warnings"])
    _assert_no_note(result)


def test_a_ramp_row_says_no_step_and_the_ramp_does_not_warn(session):
    """Mutations: the why of a ramp's steps unchanged; no_step inside a ramp."""
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    start = _value(session._get(handle).aperture.value)
    result = session.ramp_aperture(
        handle,
        start + 0.1,
        [{"type": "radius", "surface": 1}],
        _f2(50.0),
        floors=None,
        step=0.1,
        maxiter=1,
        max_seconds=300,
    )
    json.dumps(result, allow_nan=False)
    (row,) = result["steps"]
    assert row["outcome"] == "accepted" and row["iterations"] == 0
    assert row["why"].startswith(NO_STEP_WHY + "merit ")
    assert not _noted(result)
