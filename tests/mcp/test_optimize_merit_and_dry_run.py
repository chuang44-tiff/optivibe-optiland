"""The default merit, the dry run, and failures after a verdict.

The mutations these catch: ``rings``/``arms``/``weight`` not forwarded to Optiland and
the operands silently dropped when a default merit is given; a non-finite default merit
optimized from anyway; a dry run that runs ``minimize`` or stores its copy; a
tolerance-based zero test on the Jacobian columns, such as ``norm < 1e-3`` or ``norm <
0.5``, that names a live variable beside the inert one; a refusal raised where a dry-run
gate belongs; a post-run ``_state`` or ``_stop_warnings`` that replaces the session lens
before it can fail, an unguarded ``copy.deepcopy``, and a bracketed ``ValueError`` that
is not a refusal escaping uncoded; and any lost argument check on ``default_merit`` and
``dry_run``.
"""

from __future__ import annotations

import copy
import inspect
import json

import numpy as np
import pytest

import optiland.backend as be
from optiland.geometries.even_asphere import EvenAsphere
from optiland.optimization import OptimizationProblem
from optiland.optic import Optic
from optiland.optimization.evaluators import FiniteDiffEvaluator

pytest.importorskip("mcp")

from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland.session import (  # noqa: E402
    DesignSession,
    _is_refusal_text,
    _state,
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
TWO_RADII = [{"type": "radius", "surface": s} for s in (1, 2)]
SIX_RADII = [{"type": "radius", "surface": s} for s in range(1, 7)]
BACK_FOCUS = {"type": "thickness", "surface": 6}
F2_3 = {"name": "f2", "target": 50.0, "weight": 3.0}
F2_TINY = {"name": "f2", "target": 50.0, "weight": 1e-4}


def _dumps(result):
    return json.dumps(result, allow_nan=False)


def _shape(lens):
    """A comparable snapshot of a lens: its own ``to_dict``, JSON-rendered."""
    return json.dumps(lens.to_dict(), sort_keys=True, default=str)


def _number(value):
    return float(np.ravel(be.to_numpy(value))[0])


class _FakeResult:
    """What ``minimize`` answers, as far as the glue reads it."""

    def __init__(self, status=1, nit=0, message="stubbed run", success=True):
        self.status = status
        self.nit = nit
        self.message = message
        self.success = success


def _stub_run(monkeypatch):
    """Replace the dls call with one that changes nothing."""
    monkeypatch.setattr(opt, "minimize", lambda problem, method, **kw: _FakeResult())


def _never_minimize(monkeypatch):
    """Make any call into the optimizer an immediate test failure."""

    def boom(*args, **kwargs):
        raise AssertionError("a dry run must not call the optimizer")

    monkeypatch.setattr(opt, "minimize", boom)


def _reference_merit(lens, operands=(), merit=None):
    """``sum_squared`` of a problem built the way the tool builds it."""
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
    if merit is not None:
        problem.add_default_merit(lens, **merit)
    problem.enable_batching()
    return _number(problem.sum_squared())


def _widen_last_field(session, handle, deg):
    """An untraceable lens: the 20 deg field pushed out to ``deg``."""
    session._get(handle).fields.fields[-1].y = float(deg)


def _assert_untouched(session, handle, before, original):
    assert _shape(session._get(handle)) == before
    assert session._get(handle) is original


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


# --- the default merit is Optiland's own -------------------------------------


def test_the_default_spot_merit_matches_optiland_defaults(
    session, cooke, monkeypatch
):
    # the omitted rings/arms/weight equal Optiland's own 3, 6 and 1.0
    expected = _reference_merit(
        session._get(cooke),
        merit={"kind": "spot", "rings": 3, "arms": 6, "weight": 1.0},
    )
    _stub_run(monkeypatch)
    result = session.optimize(
        cooke, SIX_RADII, None, default_merit={"kind": "spot"}, floors=None
    )
    _dumps(result)
    assert result["verdict"] == "pass", result["why"]
    assert result["merit_before"] == pytest.approx(expected, rel=1e-12)


def test_rings_arms_and_weight_are_forwarded(session, cooke, monkeypatch):
    merit = {"kind": "spot", "rings": 4, "arms": 8, "weight": 2.0}
    expected = _reference_merit(session._get(cooke), merit=merit)
    plain = _reference_merit(
        session._get(cooke),
        merit={"kind": "spot", "rings": 3, "arms": 6, "weight": 1.0},
    )
    _stub_run(monkeypatch)
    result = session.optimize(cooke, SIX_RADII, None, default_merit=merit, floors=None)
    _dumps(result)
    assert result["merit_before"] == pytest.approx(expected, rel=1e-12)
    # mutations: rings/arms not forwarded, or the weight ignored
    assert result["merit_before"] != pytest.approx(plain, rel=1e-6)


def test_the_wavefront_kind_is_a_different_merit(session, cooke, monkeypatch):
    # Optiland's block, and the lateral color rows the tool puts beside it: the
    # two outer colors at the two fields off the axis, weighed as a tilt
    lens = session._get(cooke)
    fno = abs(_number(lens.paraxial.FNO()))
    primary = _number(lens.primary_wavelength)
    colors = [float(w) for w in lens.wavelengths.get_wavelengths()]
    rows = [
        {
            "name": "lateral_color",
            "Hx": 0.0,
            "Hy": hy,
            "wavelength": color,
            "target": 0.0,
            "weight": 250 / (fno * color),
        }
        for _, hy in lens.fields.get_field_coords()
        if hy != 0
        for color in colors
        if color != primary
    ]
    assert len(rows) == 4
    expected = _reference_merit(
        lens,
        rows,
        merit={"kind": "wavefront", "rings": 3, "arms": 6, "weight": 1.0},
    )
    spot = _reference_merit(
        session._get(cooke),
        merit={"kind": "spot", "rings": 3, "arms": 6, "weight": 1.0},
    )
    _stub_run(monkeypatch)
    result = session.optimize(
        cooke, SIX_RADII, None, default_merit={"kind": "wavefront"}, floors=None
    )
    _dumps(result)
    assert result["merit_before"] == pytest.approx(expected, rel=1e-12)
    assert result["merit_before"] != pytest.approx(spot, rel=1e-6)


# --- a non-finite default merit is the start-check refusal -------------------


def test_dead_default_merit_rows_refuse_with_the_verify_lens_fix(session, cooke):
    _widen_last_field(session, cooke, 35)
    original = session._get(cooke)
    before = _shape(original)
    with pytest.raises(ValueError) as info:
        session.optimize(
            cooke, SIX_RADII, None, default_merit={"kind": "spot"}, floors=None
        )
    text = str(info.value)
    assert text.startswith("[optic_refused]"), text
    assert "DefaultMeritBlock" in text
    assert "run verify_lens, then narrow that field or fix the lens" in text, text
    _assert_untouched(session, cooke, before, original)


# --- the floor weight counts every weight ------------------------------------


def _floor_weight_spy(monkeypatch):
    seen = {}
    real = OptimizationProblem.add_physical_constraints

    def spy(self, optic, **kwargs):
        seen.update(kwargs)
        return real(self, optic, **kwargs)

    monkeypatch.setattr(OptimizationProblem, "add_physical_constraints", spy)
    return seen


def test_the_floor_weight_counts_the_default_merit_weight(
    session, cooke, monkeypatch
):
    seen = _floor_weight_spy(monkeypatch)
    _stub_run(monkeypatch)
    result = session.optimize(
        cooke,
        ONE_RADIUS,
        [RMS],
        floors={"min_center_glass": 0.5},
        default_merit={"kind": "spot", "weight": 3.0},
    )
    _dumps(result)
    assert seen["mode"] == "penalty"
    # mutation: the max taken over the operands alone would give 100
    assert seen["weight"] == pytest.approx(300.0)


def test_the_floor_weight_is_100_times_the_strongest_row(
    session, cooke, monkeypatch
):
    seen = _floor_weight_spy(monkeypatch)
    _stub_run(monkeypatch)
    result = session.optimize(
        cooke,
        ONE_RADIUS,
        [dict(RMS, weight=5.0)],
        # no default merit: with one, given floors are weighed by it alone
        floors={"min_center_glass": 0.5},
    )
    _dumps(result)
    assert seen["weight"] == pytest.approx(500.0)


def test_operands_and_the_default_merit_add_up(session, cooke, monkeypatch):
    operand = dict(RMS, weight=5.0)
    merit = {"kind": "spot", "weight": 3.0}
    expected = _reference_merit(session._get(cooke), operands=[operand], merit=merit)
    _stub_run(monkeypatch)
    result = session.optimize(
        cooke, ONE_RADIUS, [operand], default_merit=merit, floors=None
    )
    _dumps(result)
    assert result["verdict"] == "pass", result["why"]
    # mutation: the operands dropped when a default merit is present
    assert result["merit_before"] == pytest.approx(expected, rel=1e-12)


# --- a ready dry run changes nothing -----------------------------------------


def test_dry_run_ready_changes_nothing_and_never_minimizes(
    session, cooke, monkeypatch
):
    _never_minimize(monkeypatch)
    original = session._get(cooke)
    before = _shape(original)
    result = session.optimize(cooke, TWO_RADII, [F2_3], floors=None, dry_run=True)
    _dumps(result)
    assert set(result) == {
        "handle",
        "ready",
        "failing_gate",
        "gates",
        "floors",
        "warnings",
        "readback",
        "merit_now",
    }
    assert result["handle"] == cooke
    assert result["ready"] is True
    assert result["failing_gate"] is None
    assert result["floors"] is None
    assert result["warnings"] == []
    assert result["readback"] == _state(original)
    assert [g["gate"] for g in result["gates"]] == [
        "merit_finite",
        "variables_move_merit",
        "stop_free",
    ]
    assert result["gates"][0] == {
        "gate": "merit_finite",
        "status": "pass",
        "detail": None,
    }
    assert result["gates"][1] == {
        "gate": "variables_move_merit",
        "status": "pass",
        "detail": None,
    }
    # radii alone cannot free the stop: the gate carries the frozen-stop text
    assert result["gates"][2]["status"] == "warn"
    assert result["gates"][2]["detail"].startswith("stop_frozen:")
    assert all("stop_frozen" not in w for w in result["warnings"])
    # mutations: the dry run runs minimize (the spy raises) or stores the copy
    assert session._get(cooke) is original
    assert _shape(session._get(cooke)) == before


def test_dry_run_stop_free_passes_when_a_stop_gap_moves(
    session, cooke, monkeypatch
):
    _never_minimize(monkeypatch)
    surfaces = session._get(cooke).surfaces
    stop = next(i for i in range(len(surfaces)) if surfaces[i].is_stop)
    variables = TWO_RADII + [{"type": "thickness", "surface": stop}]
    result = session.optimize(cooke, variables, [F2_3], floors=None, dry_run=True)
    _dumps(result)
    assert result["ready"] is True
    assert result["failing_gate"] is None
    assert result["gates"][2] == {
        "gate": "stop_free",
        "status": "pass",
        "detail": None,
    }


# --- only the exactly inert column is named ----------------------------------


def test_dry_run_flags_only_the_inert_column(session, cooke, monkeypatch):
    # the setup: the back-focus gap under an f2-only merit
    _never_minimize(monkeypatch)
    variables = TWO_RADII + [BACK_FOCUS]
    result = session.optimize(cooke, variables, [F2_TINY], floors=None, dry_run=True)
    _dumps(result)
    assert result["ready"] is False
    assert result["failing_gate"] == "variables_move_merit"
    assert [g["gate"] for g in result["gates"]] == [
        "merit_finite",
        "variables_move_merit",
        "stop_free",
    ]
    gate = result["gates"][1]
    assert gate["status"] == "fail"
    assert gate["detail"] == (
        "no effect on the merit (inert, or its finite-difference step breaks "
        "the trace): thickness on surface 6"
    )
    # mutations: a zero test of norm < 1e-3 (radius 2's column is ~5.8e-5)
    # or of norm < 0.5 (radius 1's is ~2.4e-2) would name the live radii too
    assert "radius on surface 1" not in gate["detail"]
    assert "radius on surface 2" not in gate["detail"]


def test_dry_run_refuses_a_jacobian_that_raises(session, cooke, monkeypatch):
    # only the start check turns into a gate; a finite-difference pass
    # that raises is an [optic_refused] refusal with the lens untouched
    original = session._get(cooke)
    before = _shape(original)
    _never_minimize(monkeypatch)

    def boom(self, x, **kwargs):
        raise RuntimeError("finite differences blew up")

    monkeypatch.setattr(FiniteDiffEvaluator, "jacobian", boom)
    with pytest.raises(ValueError) as info:
        session.optimize(cooke, TWO_RADII, [F2_3], floors=None, dry_run=True)
    text = str(info.value)
    assert text.startswith("[optic_refused]"), text
    assert "the variable check was refused" in text
    _assert_untouched(session, cooke, before, original)


# --- a dead merit is a gate, not a refusal, in a dry run ---------------------


def test_dry_run_reports_the_dead_merit_as_a_gate_not_a_refusal(
    session, cooke, monkeypatch
):
    _never_minimize(monkeypatch)
    _widen_last_field(session, cooke, 35)
    result = session.optimize(
        cooke,
        SIX_RADII,
        None,
        default_merit={"kind": "spot"},
        floors=None,
        dry_run=True,
    )
    _dumps(result)
    assert result["ready"] is False
    assert result["failing_gate"] == "merit_finite"
    # variables_move_merit is taken only when merit_finite passed
    assert [g["gate"] for g in result["gates"]] == ["merit_finite", "stop_free"]
    gate = result["gates"][0]
    assert gate["status"] == "fail"
    assert "DefaultMeritBlock" in gate["detail"]
    assert result["gates"][1]["status"] == "warn"  # six radii cannot free the stop


# --- failures after a verdict, a failing copy, and which texts are refusals ---


def test_a_failing_readback_after_a_pass_keeps_the_session_lens(
    session, cooke, monkeypatch
):
    original = session._get(cooke)
    before = _shape(original)
    _stub_run(monkeypatch)

    def boom(lens):
        raise RuntimeError("readback blew up")

    monkeypatch.setattr("optivibe_optiland.session._state", boom)
    with pytest.raises(ValueError) as info:
        session.optimize(cooke, ONE_RADIUS, [RMS], floors=None)
    text = str(info.value)
    assert text.startswith("[optic_refused]"), text
    assert "could not be read back" in text
    _assert_untouched(session, cooke, before, original)


def test_a_failing_stop_warning_after_a_pass_keeps_the_session_lens(
    session, cooke, monkeypatch
):
    original = session._get(cooke)
    before = _shape(original)
    _stub_run(monkeypatch)

    def boom(lens):
        raise RuntimeError("warning blew up")

    monkeypatch.setattr("optivibe_optiland.session._stop_warnings", boom)
    with pytest.raises(ValueError) as info:
        session.optimize(cooke, ONE_RADIUS, [RMS], floors=None)
    text = str(info.value)
    assert text.startswith("[optic_refused]"), text
    _assert_untouched(session, cooke, before, original)


def test_a_failing_copy_is_a_coded_refusal(session, cooke, monkeypatch):
    original = session._get(cooke)
    before = _shape(original)

    def boom(obj, *args, **kwargs):
        raise RuntimeError("deepcopy blew up")

    monkeypatch.setattr(copy, "deepcopy", boom)
    with pytest.raises(ValueError) as info:
        session.optimize(cooke, ONE_RADIUS, [RMS], floors=None)
    monkeypatch.undo()
    text = str(info.value)
    assert text.startswith("[optic_refused]"), text
    _assert_untouched(session, cooke, before, original)


@pytest.mark.parametrize(
    ("raised", "expect_code", "passes_through"),
    [
        ("[not_a_code] x", "[optic_refused]", False),
        ("[bad_input] x", "[bad_input]", True),
    ],
)
def test_fail_as_passes_only_known_refusal_codes_through(
    session, cooke, monkeypatch, raised, expect_code, passes_through
):
    def boom(self):
        raise ValueError(raised)

    monkeypatch.setattr(OptimizationProblem, "enable_batching", boom)
    with pytest.raises(ValueError) as info:
        session.optimize(cooke, ONE_RADIUS, [RMS], floors=None)
    text = str(info.value)
    assert text.startswith(expect_code), text
    if passes_through:
        assert text == raised, text
    else:
        assert raised in text, text


def test_only_a_real_refusal_code_reads_as_a_refusal():
    # the codes come from the Refusal enum, and the bracket must close
    assert _is_refusal_text("[bad_input] x")
    assert _is_refusal_text("[optic_refused] x. Fix: do this")
    assert not _is_refusal_text("[not_a_code] x")
    assert not _is_refusal_text("[BAD_INPUT] x")
    assert not _is_refusal_text("not bracketed")
    assert not _is_refusal_text("[")
    assert not _is_refusal_text("[]x")


# --- default_merit and dry_run, refused arguments ----------------------------


_DM_REFUSALS = [
    ({"kind": "spotty"}, "[unknown_name]", ["spot, wavefront"]),
    ({"kind": "spot", "rings": 0}, "[out_of_range]", ["default_merit.rings"]),
    ({"kind": "spot", "rings": 11}, "[out_of_range]", ["default_merit.rings"]),
    ({"kind": "spot", "rings": "3"}, "[bad_input]", ["integer"]),
    ({"kind": "spot", "rings": 3.0}, "[bad_input]", ["integer"]),
    ({"kind": "spot", "rings": True}, "[bad_input]", ["integer"]),
    ({"kind": "spot", "arms": 2}, "[out_of_range]", ["default_merit.arms"]),
    ({"kind": "spot", "arms": 37}, "[out_of_range]", ["default_merit.arms"]),
    ({"kind": "spot", "weight": 0}, "[out_of_range]", ["greater than 0"]),
    ({"kind": "spot", "weight": "x"}, "[bad_input]", ["number"]),
    ({"kind": "spot", "zz": 1}, "[bad_input]", ["unknown keys"]),
    ({}, "[bad_input]", ["kind"]),
    ({"rings": 3}, "[bad_input]", ["kind"]),
    ({"kind": None}, "[bad_input]", ["kind"]),
    ({"kind": 5}, "[bad_input]", ["string"]),
    ("spot", "[bad_input]", ["dict"]),
    (5, "[bad_input]", ["dict"]),
]


@pytest.mark.parametrize(("merit", "code", "needles"), _DM_REFUSALS)
def test_default_merit_argument_refusals(session, cooke, merit, code, needles):
    original = session._get(cooke)
    before = _shape(original)
    with pytest.raises(ValueError) as info:
        session.optimize(cooke, ONE_RADIUS, [RMS], default_merit=merit, floors=None)
    text = str(info.value)
    assert text.startswith(code), text
    for needle in needles:
        assert needle in text, text
    _assert_untouched(session, cooke, before, original)


def test_neither_operands_nor_default_merit_is_refused(session, cooke):
    original = session._get(cooke)
    before = _shape(original)
    with pytest.raises(ValueError) as info:
        session.optimize(cooke, ONE_RADIUS)
    text = str(info.value)
    assert text.startswith("[bad_input]"), text
    _assert_untouched(session, cooke, before, original)


def test_an_empty_operands_list_is_refused_even_with_a_default_merit(
    session, cooke
):
    with pytest.raises(ValueError) as info:
        session.optimize(
            cooke, ONE_RADIUS, [], default_merit={"kind": "spot"}, floors=None
        )
    text = str(info.value)
    assert text.startswith("[out_of_range]"), text


@pytest.mark.parametrize("bad", [1, 0, "false", "true", None, 0.0])
def test_dry_run_must_be_a_bool(session, cooke, bad):
    original = session._get(cooke)
    before = _shape(original)
    with pytest.raises(ValueError) as info:
        session.optimize(cooke, ONE_RADIUS, [RMS], dry_run=bad)
    text = str(info.value)
    assert text.startswith("[bad_input]"), text
    assert "dry_run" in text
    _assert_untouched(session, cooke, before, original)


# --- unknown keys of mixed types --------------------------------------------


def test_mixed_type_default_merit_keys_are_a_coded_refusal(session, cooke):
    # mutation: sorted(set(default_merit) - set(_DEFAULT_MERIT_KEYS)) with no
    # key=str raises an uncoded TypeError on this mixed int/str key set
    original = session._get(cooke)
    before = _shape(original)
    with pytest.raises(ValueError) as info:
        session.optimize(
            cooke,
            ONE_RADIUS,
            [RMS],
            default_merit={"kind": "spot", 1: "a", "zz": "b"},
        )
    text = str(info.value)
    assert text.startswith("[bad_input]"), text
    assert "unknown keys" in text
    _assert_untouched(session, cooke, before, original)


def test_mixed_type_variable_keys_are_a_coded_refusal(session, cooke):
    # the same mixed-key check over _VARIABLE_KEYS: the row keeps its valid keys
    # and gains the int 1 and the string "zz"
    original = session._get(cooke)
    before = _shape(original)
    row = {"type": "radius", "surface": 1, 1: "a", "zz": "b"}
    with pytest.raises(ValueError) as info:
        session.optimize(cooke, [row], [RMS], floors=None)
    text = str(info.value)
    assert text.startswith("[bad_input]"), text
    assert "unknown keys" in text
    _assert_untouched(session, cooke, before, original)


def test_mixed_type_floor_keys_are_a_coded_refusal(session, cooke):
    # the same mixed-key check over _FLOOR_KEYS: one valid floor beside the
    # mixed keys
    original = session._get(cooke)
    before = _shape(original)
    with pytest.raises(ValueError) as info:
        session.optimize(
            cooke,
            ONE_RADIUS,
            [RMS],
            floors={1: "a", "zz": "b", "min_center_glass": 1.0},
        )
    text = str(info.value)
    assert text.startswith("[bad_input]"), text
    assert "unknown keys" in text
    _assert_untouched(session, cooke, before, original)


# --- a raising operand is a gate, not a refusal ------------------------------


def test_dry_run_reports_a_raising_operand_as_a_gate(session, cooke, monkeypatch):
    # a center_thickness on a surface past the image passes the argument
    # checks (an operand's inputs are only bound against its signature), and
    # the gate's own residual_vector is the first thing to evaluate it: a
    # non-ConfigurationError there is the merit_finite fail detail, not an
    # uncoded escape and not a refusal (in a real run the same raise refuses)
    _never_minimize(monkeypatch)
    dead = {"name": "center_thickness", "surface_number": 99, "target": 1.0}
    original = session._get(cooke)
    before = _shape(original)
    result = session.optimize(cooke, TWO_RADII, [dead], floors=None, dry_run=True)
    _dumps(result)
    assert result["ready"] is False
    assert result["failing_gate"] == "merit_finite"
    # variables_move_merit is taken only when merit_finite passed
    assert [g["gate"] for g in result["gates"]] == ["merit_finite", "stop_free"]
    gate = result["gates"][0]
    assert gate["status"] == "fail"
    # get_thickness(99) indexes the eight-surface sample out of bounds; the
    # exception's name is read from the same indexing so the prefix does not
    # hard-code whether numpy reports plain IndexError or its IndexError
    # subclass AxisError
    with pytest.raises(IndexError) as raised:
        original.surfaces.positions[100]
    exc_type = type(raised.value).__name__
    assert gate["detail"].startswith(f"Could not evaluate the start: {exc_type}")
    _assert_untouched(session, cooke, before, original)


# --- the asphere_coeff label carries the coeff -------------------------------


def _make_surface_aspheric(lens, surface_number):
    """Swap one standard surface's geometry for an even asphere with two zero
    coefficients. The paraxial f2 reads the vertex curvature and the r^2
    coefficient only (EvenAsphere.paraxial_radius), so coeff 1, the r^4 term,
    is invisible to the merit and the swap leaves the start unchanged."""
    geometry = lens.surfaces[surface_number].geometry
    lens.surfaces[surface_number].geometry = EvenAsphere(
        geometry.cs, geometry.radius, geometry.k, coefficients=[0.0, 0.0]
    )


def test_dry_run_names_the_inert_asphere_coeff_with_its_coeff_number(
    session, cooke, monkeypatch
):
    # mutation: _variable_label dropping the ", coeff <c>" suffix for an
    # asphere_coeff, or reading the wrong kwargs key; the inert column is
    # pinned to zero so the naming, not the finite difference, is the test,
    # while the thickness beside it stays inert on its own (as in
    # test_dry_run_flags_only_the_inert_column) and
    # the live radius must not be named
    _never_minimize(monkeypatch)
    _make_surface_aspheric(session._get(cooke), 2)
    original = session._get(cooke)
    before = _shape(original)
    variables = [
        {"type": "radius", "surface": 1},
        BACK_FOCUS,
        {"type": "asphere_coeff", "surface": 2, "coeff": 1},
    ]
    real = FiniteDiffEvaluator.jacobian

    def zero_asphere_column(self, x, r0=None):
        jac = np.asarray(real(self, x, r0), dtype=float)
        idx = next(
            i
            for i, var in enumerate(self.problem.variables)
            if var.type == "asphere_coeff"
        )
        jac[:, idx] = 0.0
        return jac

    monkeypatch.setattr(FiniteDiffEvaluator, "jacobian", zero_asphere_column)
    result = session.optimize(cooke, variables, [F2_TINY], floors=None, dry_run=True)
    _dumps(result)
    assert result["ready"] is False
    assert result["failing_gate"] == "variables_move_merit"
    assert [g["gate"] for g in result["gates"]] == [
        "merit_finite",
        "variables_move_merit",
        "stop_free",
    ]
    gate = result["gates"][1]
    assert gate["status"] == "fail"
    # the inert variables are named in variable order: the back focus first,
    # the asphere second, labelled "<type> on surface <s>, coeff <c>"
    assert gate["detail"] == (
        "no effect on the merit (inert, or its finite-difference step breaks "
        "the trace): thickness on surface 6, asphere_coeff on surface 2, "
        "coeff 1"
    )
    assert "asphere_coeff on surface 2, coeff 1" in gate["detail"]
    assert "radius on surface 1" not in gate["detail"]
    _assert_untouched(session, cooke, before, original)


# --- quality_before and quality_after leave the floor rows out ---------------

THICK_FLOORS = {"min_edge_glass": 3.0, "min_center_glass": 5.0}
OWN_CENTER = {"name": "center_thickness", "surface_number": 1, "min": 5.0}
RADIUS_AND_GAP = [{"type": "radius", "surface": 1}, {"type": "thickness", "surface": 1}]
SPOT_MERIT = {"kind": "spot"}


def _both(session, handle, operands, floors, merit=None, variables=RADIUS_AND_GAP):
    result = session.optimize(
        handle, variables, operands, floors=floors, default_merit=merit
    )
    _dumps(result)
    return result


def test_quality_before_leaves_out_only_the_floor_rows(session, cooke, monkeypatch):
    _stub_run(monkeypatch)
    rows = [F2_3, OWN_CENTER]
    plain = _both(session, cooke, rows, None, SPOT_MERIT)
    floored = _both(session, cooke, rows, THICK_FLOORS, SPOT_MERIT)
    # the premise: a floor is broken, so a number with its row would differ
    assert any(w.startswith("floor_violation:") for w in floored["warnings"])
    # given floors with a default merit: merit_before is the image part
    assert floored["merit_before"] == floored["quality_before"]
    assert floored["quality_before"] == pytest.approx(plain["merit_before"], rel=1e-12)


def test_quality_after_leaves_out_a_floor_still_broken(session, cooke, monkeypatch):
    _stub_run(monkeypatch)
    rows = [F2_3, OWN_CENTER]
    floored = _both(session, cooke, rows, THICK_FLOORS)
    plain = _both(session, cooke, rows, None)
    assert floored["verdict"] == "pass", floored["why"]
    assert floored["quality_after"] < floored["merit_after"]
    assert floored["quality_after"] == pytest.approx(plain["merit_after"], rel=1e-12)


def test_without_floors_quality_is_the_merit(session, cooke):
    result = _both(session, cooke, [F2_3, RMS], None, variables=SIX_RADII)
    assert result["merit_after"] < result["merit_before"]
    assert result["quality_before"] == pytest.approx(result["merit_before"], rel=1e-12)
    assert result["quality_after"] == pytest.approx(result["merit_after"], rel=1e-12)


def test_quality_after_describes_the_rejected_lens(session, cooke, monkeypatch):
    rows = [{"name": "f2", "target": _number(session._get(cooke).paraxial.f2())}]
    rejected = copy.deepcopy(session._get(cooke))
    rejected.updater.set_thickness(1.0, 1)
    expected = _reference_merit(rejected, rows)
    monkeypatch.setattr(
        opt,
        "minimize",
        lambda problem, method, **kw: (
            problem.operands.operands[0].input_data["optic"].updater.set_thickness(1.0, 1)
            or _FakeResult()
        ),
    )
    result = _both(session, cooke, rows, THICK_FLOORS)
    assert result["restored"] is True, result["why"]
    assert result["quality_after"] == pytest.approx(expected, rel=1e-12)
    assert result["quality_after"] != pytest.approx(result["quality_before"])


def test_quality_before_with_a_dropped_broken_dummy_row(session, monkeypatch):
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    for index, (radius, thickness, material) in enumerate(
        [(50.0, 4.0, "N-BK7"), (-50.0, 0.0, "air"), (-80.0, 48.0, "air")], 1
    ):
        lens.surfaces.add(
            index=index,
            radius=radius,
            thickness=thickness,
            material=material,
            is_stop=index == 1,
        )
    lens.surfaces.add(index=4)
    lens.set_aperture("EPD", 10.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    handle = session._store(lens)["handle"]
    _stub_run(monkeypatch)
    rows = [{"name": "f2", "target": 100.0}]
    floors = {"min_center_glass": 5.0, "min_edge_air": 0.5}
    plain = _both(session, handle, rows, None, SPOT_MERIT)
    floored = _both(session, handle, rows, floors, SPOT_MERIT)
    # the premise: the dummy's edge row is dropped and broken, and gap 1's
    # broken centre row stays in the merit
    dry = session.optimize(handle, RADIUS_AND_GAP, rows, floors=floors, dry_run=True)
    assert any("the gap after surface 2" in w for w in dry["warnings"])
    # floor_start reads only the rows kept in the merit
    assert any(
        w.startswith("floor_start:") and "the gap after surface 1:" in w
        for w in floored["warnings"]
    )
    assert floored["merit_before"] == floored["quality_before"]
    assert floored["quality_before"] == pytest.approx(plain["merit_before"], rel=1e-12)


def test_quality_after_is_null_when_the_optimizer_raises(session, cooke, monkeypatch):
    def boom(problem, method, **kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(opt, "minimize", boom)
    result = _both(session, cooke, [F2_3], THICK_FLOORS)
    assert result["merit_after"] is None
    assert result["quality_after"] is None
    assert result["quality_before"] < result["merit_before"]


def test_quality_after_is_null_when_merit_after_is(session, cooke, monkeypatch):
    # only the merit turns non-finite: the residuals the quality reads stay finite
    def spoil(problem, method, **kw):
        problem.sum_squared = lambda: be.array(float("inf"))
        return _FakeResult()

    monkeypatch.setattr(opt, "minimize", spoil)
    result = _both(session, cooke, [F2_3], THICK_FLOORS)
    assert result["merit_after"] is None, result["why"]
    assert result["quality_after"] is None
    assert result["quality_before"] < result["merit_before"]


def test_a_raising_quality_function_is_two_nulls(session, cooke, monkeypatch):
    real = session_module.optimize_and_verify

    def boom():
        raise RuntimeError("boom")

    monkeypatch.setattr(
        session_module,
        "optimize_and_verify",
        lambda *args, **kwargs: real(*args, **{**kwargs, "quality": boom}),
    )
    _stub_run(monkeypatch)
    result = _both(session, cooke, [F2_3], THICK_FLOORS)
    assert result["verdict"] == "pass", result["why"]
    assert result["quality_before"] is None
    assert result["quality_after"] is None


# --- the signature of the tool -----------------------------------------------


def test_optimize_takes_its_arguments_in_this_order_with_these_defaults(session):
    # Mutations: maxiter and max_seconds exchanged; default_merit and dry_run
    # exchanged.
    parameters = inspect.signature(session.optimize).parameters.values()
    required = inspect.Parameter.empty
    assert [(p.name, p.default) for p in parameters] == [
        ("handle", required),
        ("variables", required),
        ("operands", None),
        ("floors", "default"),
        ("maxiter", 1000),
        ("max_seconds", 60),
        ("default_merit", None),
        ("dry_run", False),
    ]
