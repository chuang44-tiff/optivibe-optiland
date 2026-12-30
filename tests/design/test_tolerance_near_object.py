"""Tolerancing a near-object lens whose first element is tilted.

Optiland reads the axis of a near-object lens off the line from the object's
vertex to that of surface 1, so a tolerance that moves and tilts surface 1 has
the lens taken for folded. The tolerancing puts a flat surface without power half
way between the two while a trial is traced. The lens is a Cooke triplet with its
object at 600 mm, refocused. The mutations each test catches are named in it.
"""

from __future__ import annotations

import copy
import json
import math
import time

import numpy as np
import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.optimization import CancelToken
from optiland.paraxial_path import UnsupportedParaxialGeometryError
from optiland.samples.objectives import CookeTriplet
from optiland.tolerancing import Tolerancing
from optiland.tolerancing.multiconfig import MultiConfigTolerancing

from optivibe_optiland.design import tolerance
from optivibe_optiland.session import DesignSession

from test_telecentric import _relay

pytestmark = pytest.mark.usefixtures("numpy_entry")

WL = 0.55
STOP_R = 4.0
BEHIND = (
    "the object lies on or behind the first surface, where Optiland takes a lens "
    "for folded as soon as a tolerance moves a surface at the front; its words: "
)
SPOT = {"type": "rms_spot_size", "Hx": 0, "Hy": 1}
AXIS_SPOT = {"type": "rms_spot_size", "Hx": 0, "Hy": 0}
RADIUS = {"type": "radius", "surface_number": 1, "limit": 0.1}
RUNNERS = ("sensitivity", "monte_carlo", "inverse")


def _tilt(axis="x", limit=0.0333):
    row = {"type": "element_tilt", "first": 1, "last": 2, "limit": limit}
    return {**row, "axis": axis}


def _number(value):
    return float(np.ravel(be.to_numpy(value))[0])


def _made(distance=600.0, *, aiming="robust", stop=None):
    lens = CookeTriplet()
    lens.updater.set_thickness(distance, 0)
    lens.fields.set_type("object_height")
    for field, y in zip(lens.fields.fields, (0, 60, 100), strict=True):
        field.y = y
    lens.set_aperture("float_by_stop_size", 2 * STOP_R)
    if stop is not None:
        for index, surface in enumerate(lens.surfaces):
            surface.is_stop = index == stop
    lens.surfaces[lens.surfaces.stop_index].semi_aperture = STOP_R
    lens.ray_tracer.set_aiming(aiming)
    lens.updater.update_paraxial()
    return lens


def _refocused(lens):
    moved = tolerance.RefocusCompensator(lens).apply()
    distance = moved[tolerance.RefocusCompensator.label]
    lens.updater.set_thickness(distance, len(lens.surfaces) - 2)
    return lens


@pytest.fixture(scope="module")
def made():
    """Refocused lenses, made once; a test takes its own copy."""
    lenses = {}

    def get(distance=600.0, **kwargs):
        key = (distance, *sorted(kwargs.items()))
        if key not in lenses:
            lenses[key] = _refocused(_made(distance, **kwargs))
        return copy.deepcopy(lenses[key])

    return get


def _run(
    runner,
    lens,
    tolerances,
    operands=(SPOT,),
    compensator="none",
    *,
    token=None,
    **kwargs,
):
    kwargs.update(
        cancel_token=CancelToken() if token is None else token,
        deadline=math.inf,
        clock=time.monotonic,
    )
    operands = [dict(row) for row in operands]
    if runner == "sensitivity":
        return tolerance.run_sensitivity(
            lens, tolerances, operands, compensator, **kwargs
        )
    if runner == "monte_carlo":
        return tolerance.run_monte_carlo(
            lens,
            tolerances,
            operands,
            kwargs.pop("trials", 2),
            3,
            2,
            None,
            compensator,
            True,
            **kwargs,
        )
    changes = [0.002] * len(operands)
    return tolerance.run_inverse(
        lens, tolerances, operands, changes, compensator, 4.0, **kwargs
    )


def _results(lens, tolerances, **kwargs):
    """The labels and the values of a sensitivity run on a copy of the lens."""
    out = _run("sensitivity", copy.deepcopy(lens), tolerances, **kwargs)
    rows = out["rows"]
    labels = [row["perturbation"] for row in rows]
    return labels, np.array([row["results"] for row in rows], dtype=float)


def _plain_optiland(monkeypatch):
    monkeypatch.setattr(tolerance, "Tolerancing", Tolerancing)
    monkeypatch.setattr(tolerance, "MultiConfigTolerancing", MultiConfigTolerancing)


def _count_adds(monkeypatch, *lenses):
    calls = []
    for lens in lenses:
        add = lens.surfaces.add

        def counted(*args, _add=add, **kwargs):
            calls.append(kwargs.get("z"))
            return _add(*args, **kwargs)

        monkeypatch.setattr(lens.surfaces, "add", counted)
    return calls


def _state(lens):
    surfaces = lens.surfaces
    vertices = [
        [_number(getattr(s.geometry.cs, name)) for name in ("x", "y", "z")]
        for s in surfaces
    ]
    return (
        len(surfaces),
        surfaces.stop_index,
        surfaces.surface_factory.use_absolute_cs,
        np.array(vertices),
    )


def _assert_as_before(lens, before):
    after = _state(lens)
    assert after[:3] == before[:3]
    finite = np.isfinite(before[3])
    assert np.array_equal(after[3][~finite], before[3][~finite])
    assert after[3][finite] == pytest.approx(before[3][finite], abs=1e-12)


class _CountToken:
    """A cancel token that reads cancelled once it has been looked at ``after`` times."""

    def __init__(self, after=0):
        self.reads = 0
        self.after = after

    @property
    def cancelled(self):
        self.reads += 1
        return self.reads > self.after


# --- a ray trace of our own -------------------------------------------------------


def _own_system(lens):
    """Spheres behind the object, with z from the vertex of surface 1."""
    surfaces = lens.surfaces
    z1 = _number(surfaces[1].geometry.cs.z)
    system = []
    for index in range(1, len(surfaces)):
        radius = _number(surfaces[index].geometry.radius)
        system.append(
            {
                "p": np.array([0.0, 0.0, _number(surfaces[index].geometry.cs.z) - z1]),
                "R": np.eye(3),
                "c": 0.0 if not math.isfinite(radius) else 1 / radius,
                "n": _number(surfaces[index].material_post.n(WL)),
            }
        )
    return system


def _tilted(system, axis, degrees):
    """Turn element 1 (surfaces 1 and 2) about the middle between its vertices."""
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    turn = np.array(
        [[1, 0, 0], [0, c, -s], [0, s, c]]
        if axis == "x"
        else [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    )
    pivot = (system[0]["p"] + system[1]["p"]) / 2
    for surface in system[:2]:
        surface["p"] = pivot + turn @ (surface["p"] - pivot)
        surface["R"] = turn @ surface["R"]
    return system


def _trace(system, points, directions, upto=None):
    """Trace rays; with ``upto`` return their local points on that surface."""
    p_now, d_now, n = points.copy(), directions.copy(), 1.0
    for i, surface in enumerate(system):
        p = (p_now - surface["p"]) @ surface["R"]
        d = d_now @ surface["R"]
        c = surface["c"]
        q = p - p[:, 2:] / d[:, 2:] * d
        if c:
            b = d[:, 2] - c * np.sum(q * d, 1)
            a = c * np.sum(q[:, :2] ** 2, 1)
            q = q + (a / (b + np.sqrt(b * b - c * a)))[:, None] * d
        p_now = q @ surface["R"].T + surface["p"]
        if upto == i:
            return q
        if i == len(system) - 1:
            return p_now
        normal = np.column_stack([-c * q[:, 0], -c * q[:, 1], 1 - c * q[:, 2]])
        m = n / surface["n"]
        ci = np.sum(normal * d, 1)
        bend = np.sqrt(1 - m * m * (1 - ci * ci)) - m * ci
        d = m * d + bend[:, None] * normal
        n = surface["n"]
        d_now = d @ surface["R"].T


def _aimed(system, stop, obj, px, py):
    """The image points of the rays from ``obj`` through ``STOP_R * (px, py)``."""
    want = STOP_R * np.column_stack([px, py])
    start = np.repeat(obj[None], len(px), 0)

    def toward(x):
        d = np.column_stack([x, np.zeros(len(x))]) - obj
        return d / np.linalg.norm(d, axis=1)[:, None]

    def at(x):
        return _trace(system, start, toward(x), upto=stop - 1)[:, :2]

    x = np.column_stack([px, py]) * 5.0  # where each ray crosses z = 0
    for _ in range(25):
        error = at(x) - want
        if np.abs(error).max() < 1e-11:
            break
        jacobian = np.empty((len(x), 2, 2))
        for k in (0, 1):
            moved = x.copy()
            moved[:, k] += 1e-5
            jacobian[:, :, k] = (at(moved) - want - error) / 1e-5
        x = x - np.linalg.solve(jacobian, error[:, :, None])[:, :, 0]
    assert np.abs(error).max() < 1e-9
    return _trace(system, start, toward(x))


def _rms(points):
    x, y = points[:, 0], points[:, 1]
    return math.sqrt(np.mean((x - x.mean()) ** 2 + (y - y.mean()) ** 2))


def _check_against_own_trace(lens, tolerances):
    """Run the tolerances on ``lens`` and compare with our trace of it as it was."""
    nominal = copy.deepcopy(lens)
    stop = lens.surfaces.stop_index
    pattern = tolerance._spot_pattern()
    px, py = be.to_numpy(pattern.x), be.to_numpy(pattern.y)
    out = _run("sensitivity", lens, tolerances, (AXIS_SPOT, SPOT))
    assert out["rows"]
    for row in out["rows"]:
        axis = row["perturbation"].split()[2].lower()
        system = _tilted(_own_system(nominal), axis, row["value"])
        for value, height in zip(row["results"], (0.0, 100.0), strict=True):
            obj = np.array([0.0, height, -_number(nominal.surfaces[0].thickness)])
            own = _rms(_aimed(system, stop, obj, px, py))
            assert value == pytest.approx(own, rel=1e-5), (row, height)


# --- 1, 2: element_tilt on the first element --------------------------------------


@pytest.mark.parametrize("compensator", ["none", "quick_focus"])
@pytest.mark.parametrize("runner", RUNNERS)
def test_element_tilt_on_the_first_element_gives_values(made, runner, compensator):
    """Mutation: the flat surface not put in."""
    out = _run(runner, made(), [_tilt()], compensator=compensator)
    label = "Element Tilt X S1-2"
    assert [row["tolerance"] for row in out["tolerances"]] == [label]
    if runner == "sensitivity":
        assert [row["perturbation"] for row in out["rows"]] == [label] * 2
        assert all(row["results"][0] > 0 for row in out["rows"])
    elif runner == "monte_carlo":
        assert out["nan_trials"] == 0
        assert [label in trial for trial in out["trials"]] == [True, True]
        assert out["stats"][0]["mean"] > 0
    else:
        (row,) = out["rows"]
        assert row["tolerance"] == label and row["reason"] is None
        assert row["inverse_minus"] < 0 < row["inverse_plus"]


def test_the_tilted_values_are_those_of_our_own_ray_trace(made):
    """Mutations: the surface put in before the tolerances; taken out after."""
    _check_against_own_trace(made(), [_tilt("x"), _tilt("y")])


def test_the_stop_on_surface_1_stays_there(made):
    lens = made(stop=1)
    _check_against_own_trace(lens, [_tilt("x")])
    assert lens.surfaces.stop_index == 1 and lens.surfaces[1].is_stop


# --- 3, 4: what runs without the surface keeps its values -------------------------

TODAY = [
    {"type": "thickness", "surface_number": 0, "limit": 1.0},
    {"type": "index", "surface_number": 0, "limit": 0.001},
    {"type": "surface_decenter", "surface_number": 0, "axis": "y", "limit": 0.1},
    RADIUS,
    {"type": "surface_tilt", "surface_number": 1, "axis": "x", "limit": 0.05},
    {"type": "surface_decenter", "surface_number": 1, "axis": "y", "limit": 0.05},
]


def _with_pickup(lens):
    lens.pickups.add(1, "radius", 6, scale=-1.0, offset=-1.0)
    lens.updater.update()


def _with_solve(lens):
    lens.solves.add("marginal_ray_height", 7, 0.0)
    lens.updater.update()


def _in_water(lens):
    lens.updater.set_material(IdealMaterial(1.333), 0)
    lens.updater.update_paraxial()


@pytest.mark.parametrize(
    "change",
    [None, _with_pickup, _with_solve, _in_water],
    ids=["plain", "pickup", "solve", "water"],
)
def test_rows_that_run_today_keep_their_values(made, monkeypatch, change):
    """Mutations: "air" for the object's medium; the factory's mode not switched."""
    lens = made()
    if change is not None:
        change(lens)
    labels, values = _results(lens, TODAY)
    if change is not None:
        assert np.all(_results(lens, [_tilt()])[1] > 0)
    _plain_optiland(monkeypatch)
    theirs_labels, theirs = _results(lens, TODAY)
    assert labels == theirs_labels
    assert values == pytest.approx(theirs, rel=1e-7)


def test_a_monte_carlo_run_moves_and_tilts_surface_1(made):
    """Mutation: the flat surface not put in."""
    table = {"surface_tilt": {"limit": 0.02}, "element_decenter": {"limit": 0.02}}
    out = _run("monte_carlo", made(), [], table=table, table_surfaces=[1])
    labels = [row["tolerance"] for row in out["tolerances"]]
    assert "Tilt X S1" in labels and "Element Decenter X S1-2" in labels
    assert out["nan_trials"] == 0 and out["stats"][0]["mean"] > 0


def test_a_monte_carlo_table_that_runs_today_keeps_its_percentiles(made, monkeypatch):
    table = {"radius": {"limit": 0.1}, "thickness": {"limit": 0.05}}
    mine = _run("monte_carlo", made(), [], table=table, table_surfaces=[1, 2])
    _plain_optiland(monkeypatch)
    theirs = _run("monte_carlo", made(), [], table=table, table_surfaces=[1, 2])
    assert mine["tolerances"] == theirs["tolerances"]
    (a,), (b,) = mine["percentiles"], theirs["percentiles"]
    for q in ("p50", "p90", "p98"):
        assert a[q] == pytest.approx(b[q], rel=1e-7)


# --- 5: what is left behind -------------------------------------------------------


def _zoom(made, first=600.0, second=300.0):
    lenses = [made(first), made(second)]
    return lenses, {"positions": lenses, "names": ["a", "b"]}


def _zoom_rows(row=SPOT):
    return [{**row, "position": i, "source": 0} for i in range(2)]


@pytest.mark.parametrize("zoom", [False, True])
def test_two_trials_leave_nothing_behind(made, zoom):
    """Mutation: the surface left in."""
    lenses, kwargs = _zoom(made) if zoom else ([made()], {})
    rows = _zoom_rows() if zoom else [SPOT]
    before = [_state(lens) for lens in lenses]
    _run("sensitivity", lenses[0], [_tilt()], rows, **kwargs)
    for lens, state in zip(lenses, before, strict=True):
        _assert_as_before(lens, state)


@pytest.mark.parametrize("zoom", [False, True])
def test_a_stop_in_evaluate_leaves_nothing_behind(made, monkeypatch, zoom):
    """Mutation: the surface left in."""
    lenses, kwargs = _zoom(made) if zoom else ([made()], {})
    rows = _zoom_rows() if zoom else [SPOT]
    before = [_state(lens) for lens in lenses]
    calls = _count_adds(monkeypatch, *lenses)
    token = _CountToken(after=1)  # apply_compensators, then evaluate
    out = _run("inverse", lenses[0], [_tilt()], rows, token=token, **kwargs)
    assert out["stop_reason"] == "cancelled" and out["nominal"] is None
    assert len(calls) == len(lenses)
    for lens, state in zip(lenses, before, strict=True):
        _assert_as_before(lens, state)


def test_an_error_at_the_second_lens_leaves_no_surface_in_the_first(made, monkeypatch):
    """Mutation: the list of lenses filled after the loop."""
    lenses, kwargs = _zoom(made)
    before = [_state(lens) for lens in lenses]

    def refuse(*args, **kwargs):
        raise ValueError("stand-in")

    monkeypatch.setattr(lenses[1].surfaces, "add", refuse)
    with pytest.raises(ValueError, match="stand-in"):
        _run("sensitivity", lenses[0], [_tilt()], _zoom_rows(), **kwargs)
    for lens, state in zip(lenses, before, strict=True):
        _assert_as_before(lens, state)


def _moved_to(lens, z1):
    """The same lens in the absolute mode, with surface 1 at ``z1``."""
    lens.surfaces.surface_factory.use_absolute_cs = True
    for surface in lens.surfaces:
        surface.geometry.cs.z = be.array(_number(surface.geometry.cs.z) + z1)
    lens.updater.update_paraxial()
    return lens


def test_a_lens_in_the_absolute_mode_keeps_it(made):
    """Mutations: the mode set to False; the middle taken as z0 / 2."""
    lens = _moved_to(made(), 700.0)  # the object at z = 100
    before = _state(lens)
    out = _run("sensitivity", lens, [_tilt()], (AXIS_SPOT, SPOT))
    _assert_as_before(lens, before)
    plain = _results(made(), [_tilt()], operands=(AXIS_SPOT, SPOT))[1]
    values = np.array([row["results"] for row in out["rows"]])
    assert values == pytest.approx(plain, rel=1e-7)


@pytest.mark.parametrize(("z1", "middle"), [(None, -300.0), (700.0, 400.0)])
def test_the_surface_goes_in_half_way(made, monkeypatch, z1, middle):
    """Mutations: a distance from one end; another share than half."""
    lens = made() if z1 is None else _moved_to(made(), z1)
    calls = _count_adds(monkeypatch, lens)
    _run("sensitivity", lens, [_tilt()])
    assert calls
    # the tilt itself moves the vertex of surface 1 by some 1e-7 mm
    assert calls == pytest.approx([middle] * len(calls), abs=1e-6)


def test_apply_compensators_twice_puts_in_one_surface(made):
    lens = made()
    count = len(lens.surfaces)
    tolerancing = tolerance._build(lens, [_tilt()], [SPOT], "none", None, None, None)
    tolerancing.apply_compensators()
    tolerancing.apply_compensators()
    assert len(lens.surfaces) == count + 1
    tolerancing.reset()
    assert len(lens.surfaces) == count


def test_a_search_that_is_stopped_never_adds_a_surface(made, monkeypatch):
    """Mutation: the stop looked at after the surface went in."""
    lens = made()
    calls = _count_adds(monkeypatch, lens)
    token = CancelToken()
    token.cancel()
    out = _run("inverse", lens, [_tilt()], token=token)
    assert out["stop_reason"] == "cancelled" and calls == []


# --- 6: a zoom --------------------------------------------------------------------


def _far():
    lens = CookeTriplet()
    lens.set_aperture("float_by_stop_size", 2 * STOP_R)
    lens.surfaces[lens.surfaces.stop_index].semi_aperture = STOP_R
    lens.ray_tracer.set_aiming("robust")
    lens.updater.update_paraxial()
    return lens


@pytest.mark.parametrize("first", ["near", "far"])
def test_every_position_of_a_zoom_reads_as_its_own_lens(made, first):
    """Mutation: only the first lens looked at."""
    lenses = [made() if first == "near" else _far(), made(300.0)]
    plain = [_results(lens, [_tilt()])[1][:, 0] for lens in lenses]
    lenses = [copy.deepcopy(lens) for lens in lenses]
    out = _run(
        "sensitivity",
        lenses[0],
        [_tilt()],
        _zoom_rows(),
        positions=lenses,
        names=["a", "b"],
    )
    values = np.array([row["results"] for row in out["rows"]])
    for i in range(2):
        assert values[:, i] == pytest.approx(plain[i], abs=1e-9)


# --- 7: the object behind surface 1 -----------------------------------------------


def _behind():
    return _made(-100.0, aiming="paraxial")


def _assert_says_behind(text):
    assert text.startswith(BEHIND), text
    assert len(text) > len(BEHIND)


@pytest.mark.parametrize("compensator", ["none", "quick_focus"])
@pytest.mark.parametrize("runner", ["sensitivity", "monte_carlo"])
def test_an_object_behind_surface_1_is_named(runner, compensator):
    """Mutations: ``evaluate`` left out ("none" raises there)."""
    lens = _behind()
    count = len(lens.surfaces)
    with pytest.raises(ValueError) as caught:
        _run(runner, lens, [_tilt()], compensator=compensator)
    _assert_says_behind(str(caught.value))
    assert len(lens.surfaces) == count


@pytest.mark.parametrize("compensator", ["none", "quick_focus"])
def test_an_object_behind_surface_1_is_named_in_the_reason_of_a_row(compensator):
    out = _run("inverse", _behind(), [_tilt()], (AXIS_SPOT,), compensator)
    (row,) = out["rows"]
    _assert_says_behind(row["reason"])
    assert len(row["reason"]) == 200


def test_an_object_behind_surface_1_at_the_second_position_is_named(made):
    """Mutation: only the first lens looked at."""
    lenses = [made(), _behind()]
    with pytest.raises(ValueError) as caught:
        _run(
            "sensitivity",
            lenses[0],
            [_tilt()],
            _zoom_rows(),
            positions=lenses,
            names=["a", "b"],
        )
    _assert_says_behind(str(caught.value))


def test_an_object_on_surface_1_gets_no_surface_and_is_named(monkeypatch):
    """Mutations: a surface put in at gap 0; the words only for a gap under 0.

    The tilt and the decenter leave the z of the vertex where it is, and a whole
    run cannot be traced, so the trial is made by hand.
    """
    lens = _made(0.0, aiming="paraxial")
    rows = [
        {"type": kind, "surface_number": 1, "axis": axis, "limit": 0.1}
        for kind, axis in (("surface_decenter", "y"), ("surface_tilt", "x"))
    ]
    tolerancing = tolerance._build(
        lens, rows, [AXIS_SPOT], "quick_focus", None, None, None
    )
    calls = _count_adds(monkeypatch, lens)
    for perturbation in tolerancing.perturbations:
        perturbation.apply_value(0.1)
    assert lens.surfaces[1].geometry.cs.z == lens.surfaces[0].geometry.cs.z
    with pytest.raises(ValueError) as caught:
        tolerancing.apply_compensators()
    _assert_says_behind(str(caught.value))
    assert calls == []


@pytest.mark.parametrize(
    ("distance", "field"),
    [(200, "object_height"), (math.inf, "angle"), (-math.inf, "angle")],
    ids=["near", "infinity", "minus_infinity"],
)
def test_a_folded_lens_keeps_optilands_words(distance, field):
    """Mutations: the words given for every such error; a gap that is not finite.

    Only an object at z = +inf has a gap that is under 0 and not finite.
    """
    lens = Optic()
    lens.surfaces.add(index=0, thickness=distance)
    lens.surfaces.add(
        index=1, radius=be.inf, material="mirror", rx=math.pi / 8, is_stop=True, z=0
    )
    lens.surfaces.add(index=2, z=-20, y=-20)
    lens.set_aperture("float_by_stop_size", 4)
    lens.fields.set_type(field)
    lens.fields.add(y=0)
    lens.wavelengths.add(WL, is_primary=True)
    row = {"type": "surface_tilt", "surface_number": 1, "axis": "x", "limit": 0.1}
    with pytest.raises(UnsupportedParaxialGeometryError) as caught:
        _run("sensitivity", lens, [row], (AXIS_SPOT,), "quick_focus")
    assert str(caught.value).startswith("RefocusCompensator.apply mutates")


# --- 8, 10, 11 --------------------------------------------------------------------


def test_nothing_goes_into_a_lens_with_its_object_at_infinity(monkeypatch):
    lens = _far()
    calls = _count_adds(monkeypatch, lens)
    _run("sensitivity", lens, [_tilt()], compensator="quick_focus")
    assert calls == []


def test_a_form_error_too_large_is_said_with_the_users_surface_number(made):
    row = {"type": "fringes", "surface_number": 1, "semi_aperture": 100, "limit": 1}
    with pytest.raises(ValueError, match="sag domain of surface 1[.]"):
        _run("sensitivity", made(), [row])


def test_the_tool_tilts_the_first_element_of_a_near_object_lens(made, tmp_path):
    session = DesignSession(tmp_path)
    try:
        handle = session._store(made())["handle"]
        lens = session._get(handle)
        before = json.dumps(lens.to_dict(), sort_keys=True, default=str)
        result = session.tolerance_sensitivity(handle, [SPOT], [_tilt()])
        json.dumps(result, allow_nan=False)
        assert [row["results"][0] > 0 for row in result["rows"]] == [True, True]
        assert session._get(handle) is lens
        assert json.dumps(lens.to_dict(), sort_keys=True, default=str) == before
    finally:
        session.close()


# --- a lens set as telecentric in object space ------------------------------------


def _launched(lens, hy, pattern):
    """Optiland's rays as they leave the object; the setting fixes them."""
    lens = copy.deepcopy(lens)
    lens.trace(Hx=0.0, Hy=hy, wavelength=WL, distribution=pattern)
    group = lens.surfaces
    points, directions = (
        np.column_stack([np.asarray(be.to_numpy(v))[0] for v in values])
        for values in (
            (group.x, group.y, group.z),
            (group.L, group.M, group.N),
        )
    )
    points[:, 2] -= _number(group[1].geometry.cs.z)
    return points, directions


def test_element_tilt_on_a_lens_set_as_telecentric():
    """Mutation: the flat surface not put in.

    With paraxial aiming the rays leave the object as the setting says, whatever
    the lens does, so our own trace takes them from the untilted lens.
    """
    lens = _relay(aiming="paraxial")
    pattern = tolerance._spot_pattern()
    operand = {**SPOT, "wavelength": WL}
    row = {"type": "element_tilt", "first": 1, "last": 3, "axis": "x", "limit": 0.1}
    out = _run("sensitivity", copy.deepcopy(lens), [row], (operand,))
    points, directions = _launched(lens, 1.0, pattern)
    assert len(out["rows"]) == 2
    for found in out["rows"]:
        system = _own_system(lens)
        a = math.radians(found["value"])
        turn = np.array(
            [
                [1, 0, 0],
                [0, math.cos(a), -math.sin(a)],
                [0, math.sin(a), math.cos(a)],
            ]
        )
        pivot = (system[0]["p"] + system[2]["p"]) / 2
        for surface in system[:3]:
            surface["p"] = pivot + turn @ (surface["p"] - pivot)
            surface["R"] = turn @ surface["R"]
        own = _rms(_trace(system, points, directions))
        assert found["results"][0] == pytest.approx(own, rel=1e-5)
