"""The ``"default"`` floors are lighter and never above what the lens has.

A single ``optimize`` lowers each default floor to fit the lens it starts with,
and with a default merit weighs the floor rows like that merit. A ramp keeps the
full shares and the heavy weight, and so do floors the caller gives.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import optiland.backend as be
from optiland.optic import Optic
from optiland.optimization import CancelToken, OptimizationProblem
from optiland.optimization.operand.lens import LensOperand
from optiland.optimization.operand.operand import Operand

pytest.importorskip("mcp")

import optivibe_optiland.session as ses  # noqa: E402
from optivibe_optiland.design import numpy_backend  # noqa: E402
from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SHARES = {"min_center_air": 1.0, "min_center_glass": 2.0, "min_edge_glass": 2.0}
SPOT = {"kind": "spot", "rings": 2}
ALL_GAPS = {1, 2, 3, 4}
F2 = [{"name": "f2", "target": 100.0}]
COOKE_VARS = [{"type": "radius", "surface": s} for s in range(1, 7)] + [
    {"type": "thickness", "surface": s} for s in range(1, 7)
]


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _num(value):
    return float(np.ravel(be.to_numpy(value))[0])


def _lens(*rows, epd=10.0):
    """An on-axis lens of ``rows`` (``surfaces.add`` keywords), stop on the first."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    for index, row in enumerate(rows, 1):
        lens.surfaces.add(index=index, is_stop=index == 1, **row)
    lens.surfaces.add(index=len(rows) + 1)
    lens.set_aperture("EPD", epd)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    for index in range(1, len(rows) + 1):
        lens.surfaces[index].set_semi_aperture(5.0)
    return lens


def _plates(a=4.0, b=2.0, c=5.0, d=3.0):
    """Flat plates: glass gaps 1 and 3, air gaps 2 and 4; an edge is its centre."""
    return _lens(
        {"thickness": a, "material": "N-BK7"},
        {"thickness": b},
        {"thickness": c, "material": "N-BK7"},
        {"thickness": d},
        {"thickness": 50.0},
    )


def _added(lens, floors=SHARES):
    """The floor rows Optiland puts on ``lens`` for ``floors``."""
    problem = OptimizationProblem(batching=False)
    return problem.add_physical_constraints(lens, **floors, mode="penalty")


def _cap(lens, added, free=ALL_GAPS, curved=()):
    group = ses._FloorRows(lens, added, set(free), set(curved))
    return ses._capped_floors([group], dict(SHARES))


def _limits(added, operand_type):
    """``{gap: (min_val, max_val)}`` of the rows of one type."""
    return {
        row.input_data["surface_number"]: (row.min_val, row.max_val)
        for row in added
        if row.operand_type == operand_type
    }


def _by_hand(smallest, full):
    """The floor of one kind, from the smallest depth the lens starts with."""
    if smallest is None or smallest <= 0:
        return full
    return min(full, smallest, max(0.8 * smallest, full / 3))


def _rows_of(monkeypatch):
    """Record ``(type, min_val, max_val, weight)`` of the floor rows per call."""
    seen = []
    real = ses._drop_dummy_floor_rows

    def spy(problem, group):
        rows = group.added
        seen.append([(r.operand_type, r.min_val, r.max_val, r.weight) for r in rows])
        return real(problem, group)

    monkeypatch.setattr(ses, "_drop_dummy_floor_rows", spy)
    return seen


def _free_variables(lens):
    """Every curved radius and every thickness of ``lens``, thickness bounded."""
    f = _num(lens.paraxial.f2())
    count = len(lens.surfaces)
    radii = [
        {"type": "radius", "surface": s}
        for s in range(1, count - 1)
        if math.isfinite(_num(lens.surfaces[s].geometry.radius))
    ]
    gaps = [
        {
            "type": "thickness",
            "surface": s,
            "min": 0.01 * f / 50,
            "max": 3 * max(_num(lens.surfaces[s].thickness), 0.02 * f),
        }
        for s in range(1, count - 1)
    ]
    return radii + gaps


def _at_traced_sizes(lens):
    """Give the lens the beam heights of the sizes ``trace_beams`` gives."""
    sizes = design_verify.trace_beams(lens).radii
    for k in range(1, len(lens.surfaces) - 1):
        lens.surfaces[k].set_semi_aperture(sizes[k])


# --- a lens the heavy floors held back ---------------------------------------


def test_the_telephoto_improves_under_the_capped_floors(session):
    handle = session.load_lens(sample="Telephoto")["handle"]
    lens = session._get(handle)
    with numpy_backend():
        full = ses._default_floors(_num(lens.paraxial.f2()))
        trial = session._get(handle).from_dict(lens.to_dict())
        _at_traced_sizes(trial)
        least = {}
        for gap in range(1, len(trial.surfaces) - 2):
            air = ses._is_air_gap(trial, gap)
            centre = "min_center_air" if air else "min_center_glass"
            thickness = _num(trial.surfaces[gap].thickness)
            least[centre] = min(thickness, least.get(centre, math.inf))
            if not air:
                edge = _num(LensOperand.edge_thickness(trial, gap))
                least["min_edge_glass"] = min(
                    edge, least.get("min_edge_glass", math.inf)
                )
        variables = _free_variables(lens)
    expected = {key: _by_hand(least.get(key), value) for key, value in full.items()}
    assert expected != full
    result = session.optimize(
        handle,
        variables,
        [{"name": "f2", "target": _num(lens.paraxial.f2())}],
        default_merit={"kind": "spot"},
        maxiter=2500,
        max_seconds=300,
    )
    json.dumps(result, allow_nan=False)
    assert result["verdict"] == "pass", result["why"]
    assert result["floors"] == pytest.approx(expected, rel=1e-9)
    assert result["quality_after"] < 0.5 * result["quality_before"]
    assert not [w for w in result["warnings"] if w.startswith("quality_worse:")]


# --- the rule -----------------------------------------------------------------

# the start's smallest as a share of D, and the floor as a share of D
RULE = [
    (2.0, 1.0),
    (1.1, 0.88),
    (0.6, 0.48),
    (0.375, 1 / 3),
    (0.2, 0.2),
    (0.0, 1.0),
]


@pytest.mark.parametrize(("start", "floor"), RULE)
def test_the_floor_comes_from_the_smallest_gap_of_its_kind(start, floor):
    # each kind on its own scale: glass D = 2, air D = 1; the larger gap of a
    # kind must not count
    lens = _plates(a=2.0 * start, b=1.0 * start, c=9.0, d=9.0)
    added = _added(lens)
    floors = _cap(lens, added)
    assert floors == pytest.approx(
        {
            "min_center_air": 1.0 * floor,
            "min_center_glass": 2.0 * floor,
            "min_edge_glass": 2.0 * floor,
        }
    )
    for operand_type, gap, key in (
        ("center_thickness", 3, "min_center_glass"),
        ("center_thickness", 4, "min_center_air"),
        ("edge_thickness", 3, "min_edge_glass"),
    ):
        assert _limits(added, operand_type)[gap] == (floors[key], None)


def test_an_unmoved_glass_gap_of_0_is_not_counted():
    lens = _plates(a=1.2, c=0.0)
    added = _added(lens)
    floors = _cap(lens, added, free={1, 2, 4})
    assert floors["min_center_glass"] == pytest.approx(0.96)
    assert floors["min_edge_glass"] == pytest.approx(0.96)


@pytest.mark.parametrize("dry", [True, False], ids=["dry", "real"])
def test_an_unmoved_gap_is_not_counted_and_is_noted_at_the_capped_floor(
    session, monkeypatch, dry
):
    monkeypatch.setattr(ses, "_default_floors", lambda efl: dict(SHARES))
    lens = _lens(
        {"radius": 60.0, "thickness": 5.0, "material": "N-BK7"},
        {"radius": -300.0, "thickness": 0.6},
        {"radius": 80.0, "thickness": 5.0, "material": "N-BK7"},
        {"radius": -80.0, "thickness": 0.2},
        {"thickness": 90.0},
    )
    handle = session._store(lens)["handle"]
    result = session.optimize(
        handle,
        [{"type": "thickness", "surface": s} for s in (1, 2, 3)],
        F2,
        maxiter=1,
        dry_run=dry,
    )
    json.dumps(result, allow_nan=False)
    assert result["floors"]["min_center_air"] == pytest.approx(0.48)
    assert [w for w in result["warnings"] if "gap after surface 4" in w] == [
        "floor_violation: the gap after surface 4 is 0.2 mm, under its centre "
        "floor 0.48 mm, and no variable can change it"
    ]


def test_a_gap_at_depth_0_gets_the_full_share_and_floor_start_says_it(
    session, monkeypatch
):
    monkeypatch.setattr(ses, "_default_floors", lambda efl: dict(SHARES))
    # the free air gap 2 starts at 0 mm, glass gap 1 under its share
    lens = _lens(
        {"radius": 60.0, "thickness": 1.2, "material": "N-BK7"},
        {"radius": -300.0, "thickness": 0.0},
        {"radius": 80.0, "thickness": 5.0, "material": "N-BK7"},
        {"radius": -80.0, "thickness": 3.0},
        {"thickness": 90.0},
    )
    handle = session._store(lens)["handle"]
    result = session.optimize(
        handle,
        [{"type": "thickness", "surface": s} for s in (1, 2, 3, 4)],
        F2,
        dry_run=True,
    )
    json.dumps(result, allow_nan=False)
    assert result["floors"]["min_center_air"] == SHARES["min_center_air"]
    # the kind at 0 does not cancel the cap of another kind
    assert result["floors"]["min_center_glass"] == pytest.approx(0.96)
    (start,) = [w for w in result["warnings"] if w.startswith("floor_start:")]
    assert "gap after surface 2: 0 mm against its centre floor of 1 mm." in start
    assert start.endswith(
        "They come from the focal length, not from you: give your own floors, or null."
    )


def test_an_edge_only_a_curvature_moves_caps_the_edge_floor(session, monkeypatch):
    monkeypatch.setattr(ses, "_default_floors", lambda efl: dict(SHARES))
    # gap 1 has no thickness variable, only a radius on its front face
    lens = _lens(
        {"radius": 40.0, "thickness": 1.2, "material": "N-BK7"},
        {"radius": -40.0, "thickness": 3.0},
        {"radius": 80.0, "thickness": 5.0, "material": "N-BK7"},
        {"radius": -80.0, "thickness": 3.0},
        {"thickness": 90.0},
    )
    with numpy_backend():
        trial = lens.from_dict(lens.to_dict())
        _at_traced_sizes(trial)
        edge = _num(LensOperand.edge_thickness(trial, 1))
    assert 0 < edge < 1.0
    handle = session._store(lens)["handle"]
    result = session.optimize(
        handle,
        [{"type": "radius", "surface": 1}]
        + [{"type": "thickness", "surface": s} for s in (2, 3, 4)],
        F2,
        dry_run=True,
    )
    json.dumps(result, allow_nan=False)
    assert result["floors"]["min_edge_glass"] == pytest.approx(
        _by_hand(edge, SHARES["min_edge_glass"])
    )
    # the centre of gap 1 cannot move, so gap 3 alone counts
    assert result["floors"]["min_center_glass"] == SHARES["min_center_glass"]


@pytest.mark.parametrize(
    "broken", ["no_front_height", "no_back_height", "raises", "nan", "minus_inf"]
)
def test_an_edge_that_cannot_be_read_is_passed_over(monkeypatch, broken):
    # gap 1 is the thinner one and cannot be read, gap 3 counts
    lens = _plates(a=0.5, c=1.2)
    added = _added(lens)
    if broken == "no_front_height":
        lens.surfaces[1].semi_aperture = None
    elif broken == "no_back_height":
        lens.surfaces[2].semi_aperture = None
    else:
        real = Operand.value

        def value(self):
            if (
                self.operand_type == "edge_thickness"
                and self.input_data["surface_number"] == 1
            ):
                if broken == "raises":
                    raise RuntimeError("no value")
                return math.nan if broken == "nan" else -math.inf
            return real.fget(self)

        monkeypatch.setattr(Operand, "value", property(value))
    floors = _cap(lens, added)
    assert floors["min_edge_glass"] == pytest.approx(0.96)
    assert floors["min_center_glass"] == 0.5


def test_a_kind_with_no_readable_row_gets_the_full_share_and_rescales_nothing():
    lens = _plates(a=0.5, c=1.2)
    added = _added(lens)
    for index in (1, 3):
        lens.surfaces[index].semi_aperture = None
    before = json.dumps(lens.to_dict(), sort_keys=True, default=str)
    floors = _cap(lens, added)
    assert floors["min_edge_glass"] == SHARES["min_edge_glass"]
    # a kind with nothing to read does not cancel the cap of another kind
    assert floors["min_center_glass"] == 0.5
    assert [lens.surfaces[i].semi_aperture for i in (1, 3)] == [None, None]
    assert json.dumps(lens.to_dict(), sort_keys=True, default=str) == before


# --- the weight of a floor row ------------------------------------------------

# a row in small units: optimize takes any weight for it
HEAVY_ROW = [
    {
        "name": "rms_spot_size",
        "surface_number": -1,
        "Hx": 0.0,
        "Hy": 0.0,
        "num_rays": 12,
        "wavelength": 0.55,
        "distribution": "uniform",
        "target": 0.0,
        "weight": 100.0,
    }
]


@pytest.mark.parametrize(
    ("merit", "operands", "floors", "weight"),
    [
        ("spot", None, "default", 3.0),
        ("spot", HEAVY_ROW, "default", 3.0),
        ("wavefront", None, "default", 30.0),
        ("wavefront", HEAVY_ROW, "default", 30.0),
        (None, HEAVY_ROW, "default", 10000.0),
        # given floors with a default merit: 100 times that merit's floor weight
        ("spot", HEAVY_ROW, {"min_center_glass": 1.0}, 300.0),
        ("wavefront", HEAVY_ROW, {"min_center_glass": 1.0}, 3000.0),
    ],
)
def test_the_weight_of_the_floor_rows(
    session, monkeypatch, merit, operands, floors, weight
):
    seen = []
    real = ses._opt_gates

    def gates(problem, lens):
        seen.extend(
            row.weight
            for row in problem.operands.operands
            if row.operand_type in ("center_thickness", "edge_thickness")
        )
        return real(problem, lens)

    monkeypatch.setattr(ses, "_opt_gates", gates)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    result = session.optimize(
        handle,
        COOKE_VARS,
        operands,
        floors=floors,
        default_merit=None if merit is None else {"kind": merit, "weight": 3.0},
        dry_run=True,
    )
    json.dumps(result, allow_nan=False)
    assert seen
    assert set(seen) == {weight}


# --- behind a mirror ----------------------------------------------------------


def _mirrored(radius=1000.0):
    """A mirror, then a plate and an air gap walked backwards; the axis is straight."""
    return _lens(
        {"radius": -200.0, "thickness": -1.2, "material": "mirror"},
        {"radius": radius, "thickness": -1.2, "material": "N-BK7"},
        {"thickness": -0.6},
        {"thickness": -40.0},
        epd=10.0,
    )


def test_a_mirrored_floor_keeps_its_sign(session, monkeypatch):
    lens = _mirrored()
    added = _added(lens)
    floors = _cap(lens, added, free={2, 3})
    assert floors["min_center_glass"] == pytest.approx(0.96)
    assert floors["min_center_air"] == pytest.approx(0.48)
    assert _limits(added, "center_thickness")[2] == (
        None,
        -floors["min_center_glass"],
    )
    assert _limits(added, "center_thickness")[3] == (None, -floors["min_center_air"])
    monkeypatch.setattr(ses, "_default_floors", lambda efl: dict(SHARES))
    handle = session._store(_mirrored())["handle"]
    result = session.optimize(
        handle,
        [{"type": "thickness", "surface": s} for s in (2, 3)],
        [{"name": "f2", "target": _num(lens.paraxial.f2())}],
        dry_run=True,
    )
    json.dumps(result, allow_nan=False)
    assert result["floors"]["min_center_air"] == pytest.approx(0.48)


def test_a_crossed_edge_behind_a_mirror_gets_the_full_share():
    # the centre walks backwards by 1.2 mm, the edge comes out forwards
    lens = _mirrored(radius=-6.0)
    added = _added(lens)
    assert _num(LensOperand.edge_thickness(lens, 2)) > 0.1
    floors = _cap(lens, added, free={2, 3})
    assert floors["min_edge_glass"] == SHARES["min_edge_glass"]
    assert _limits(added, "edge_thickness")[2] == (None, -SHARES["min_edge_glass"])


# --- a ramp -------------------------------------------------------------------


def _ramp(session, handle, **extra):
    result = session.ramp_aperture(
        handle,
        10.5,
        COOKE_VARS,
        default_merit=SPOT,
        step=0.25,
        maxiter=20,
        max_seconds=300,
        **extra,
    )
    json.dumps(result, allow_nan=False)
    return result


def _cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


def _capped_glass(session):
    """The glass centre floor a single ``optimize`` of a fresh Cooke answers."""
    result = session.optimize(
        _cooke(session), COOKE_VARS, default_merit=SPOT, dry_run=True
    )
    return result["floors"]["min_center_glass"]


def _full(session, handle):
    with numpy_backend():
        return ses._default_floors(_num(session._get(handle).paraxial.f2()))


def test_a_ramp_keeps_the_full_shares_and_the_heavy_weight(session, monkeypatch):
    # each share is above the Cooke's smallest of its kind (4.75, 1.0 and 1.08 mm),
    # so a capped kind would show
    shares = {"min_center_air": 5.0, "min_center_glass": 1.5, "min_edge_glass": 1.2}
    monkeypatch.setattr(ses, "_default_floors", lambda efl: dict(shares))
    handle = _cooke(session)
    seen = _rows_of(monkeypatch)
    result = session.ramp_aperture(
        handle,
        10.5,
        COOKE_VARS,
        [{"name": "f2", "target": 50.0, "weight": 3.0}],
        default_merit={**SPOT, "weight": 1.8},
        step=0.25,
        maxiter=20,
        max_seconds=300,
    )
    json.dumps(result, allow_nan=False)
    assert [row["outcome"] for row in result["steps"]] == ["accepted"] * 2
    # the dry run and both steps
    assert len(seen) == 3
    for index, rows in enumerate(seen):
        assert {weight for *_, weight in rows} == {300.0}, index
        assert {(kind, low) for kind, low, _, _ in rows} == {
            ("center_thickness", shares["min_center_air"]),
            ("center_thickness", shares["min_center_glass"]),
            ("edge_thickness", shares["min_edge_glass"]),
        }, index


@pytest.mark.parametrize("floors", [{"min_center_glass": 0.7}, None])
def test_a_ramp_takes_given_floors_as_given(session, monkeypatch, floors):
    handle = _cooke(session)
    seen = _rows_of(monkeypatch)
    _ramp(session, handle, floors=floors)
    if floors is None:
        assert seen == []
        return
    assert seen
    for rows in seen:
        assert {(low, weight) for _, low, _, weight in rows if low is not None} == {
            (0.7, 100.0)
        }


def _ramp_finishes(session, monkeypatch):
    assert _ramp(session, _cooke(session))["reached_target"]


def _ramp_is_refused(session, monkeypatch):
    # the gap in front of the image does not move f2: the dry run's gate fails
    with pytest.raises(ValueError, match="cannot start: gate variables_move_merit"):
        session.ramp_aperture(
            _cooke(session), 10.5, [{"type": "thickness", "surface": 6}], F2
        )


def _ramp_is_cancelled(session, monkeypatch):
    def cancelled():
        token = CancelToken()
        token.cancel()
        return token

    with monkeypatch.context() as patch:
        patch.setattr(ses, "_new_cancel_token", cancelled)
        assert _ramp(session, _cooke(session))["stop_reason"] == "cancelled"


def _ramp_raises(session, monkeypatch):
    def boom(self, *args, **kwargs):
        raise RuntimeError("boom")

    handle = _cooke(session)
    with monkeypatch.context() as patch:
        patch.setattr(Optic, "set_aperture", boom)
        with pytest.raises(ValueError, match="trial lens could not be prepared"):
            _ramp(session, handle)


@pytest.mark.parametrize(
    "end",
    [_ramp_finishes, _ramp_is_refused, _ramp_is_cancelled, _ramp_raises],
    ids=["finished", "refused", "cancelled", "raised"],
)
def test_after_a_ramp_a_single_call_is_capped_again(session, monkeypatch, end):
    capped = _capped_glass(session)
    assert capped == pytest.approx(0.8, rel=1e-3)
    end(session, monkeypatch)
    assert _capped_glass(session) == capped


# --- the dry run, and the floors taken back -----------------------------------


def test_a_dry_run_and_a_run_answer_the_same_floors_and_take_them_back(
    session, set_test_backend
):
    handle = _cooke(session)
    full = _full(session, handle)
    dry = session.optimize(
        handle, COOKE_VARS, default_merit=SPOT, maxiter=5, dry_run=True
    )
    run = session.optimize(handle, COOKE_VARS, default_merit=SPOT, maxiter=5)
    json.dumps([dry, run], allow_nan=False)
    assert run["floors"] == dry["floors"]
    assert run["floors"] != full
    again = session.optimize(
        _cooke(session),
        COOKE_VARS,
        default_merit=SPOT,
        floors=run["floors"],
        dry_run=True,
    )
    json.dumps(again, allow_nan=False)
    assert again["floors"] == run["floors"]


# --- a wavefront merit holds its centres --------------------------------------


def test_a_wavefront_merit_holds_every_centre(session):
    handle = _cooke(session)
    lens = session._get(handle)
    with numpy_backend():
        variables = _free_variables(lens)
        focal = _num(lens.paraxial.f2())
    result = session.optimize(
        handle,
        variables,
        [{"name": "f2", "target": focal}],
        default_merit={"kind": "wavefront"},
        maxiter=2500,
        max_seconds=300,
    )
    json.dumps(result, allow_nan=False)
    assert result["verdict"] == "pass", result["why"]
    lens = session._get(handle)
    with numpy_backend():
        for gap in range(1, len(lens.surfaces) - 2):
            key = "min_center_air" if ses._is_air_gap(lens, gap) else "min_center_glass"
            thickness = _num(lens.surfaces[gap].thickness)
            assert thickness >= result["floors"][key] - 0.01, gap
