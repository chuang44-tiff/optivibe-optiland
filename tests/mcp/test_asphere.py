"""``set_asphere``, the asphere readback keys, ``reciprocal_radius`` and scale.

Each test names the mutation it kills.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math

import numpy as np
import pytest

pytest.importorskip("mcp")

import optiland.backend as be  # noqa: E402
from optiland.geometries import (  # noqa: E402
    EvenAsphere,
    OddAsphere,
    Plane,
    StandardGeometry,
)
from optiland.optimization import OptimizationProblem  # noqa: E402
from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland.design.optimize import OptimizeOutcome  # noqa: E402
from optivibe_optiland.server import create_server  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SYSTEM = {
    "aperture_type": "EPD",
    "aperture_value": 10.0,
    "field_type": "angle",
    "fields": [0.0],
    "wavelengths": [0.55],
    "primary_index": 0,
}
# A plano-convex singlet, the curved side first, the stop on the flat back.
SINGLET = [
    {"radius": 26.0, "thickness": 4.0, "material": "N-BK7"},
    {"radius": "Infinity", "thickness": 47.0, "material": "air", "is_stop": True},
]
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
COOKE_OPS = [dict(RMS, Hy=h) for h in (0.0, 0.7, 1.0)]
ASPH_1_2 = [
    {"type": "asphere_coeff", "surface": 1, "coeff": c} for c in (1, 2)
]
C4, C6 = 2e-6, 3e-9


def _f(value):
    return float(np.ravel(be.to_numpy(value))[0])


def _sag(lens, index, y):
    return _f(lens.surfaces[index].geometry.sag(0.0, y))


def _conic_sag(radius, conic, y):
    if math.isinf(radius):
        return 0.0
    return y * y / (radius * (1 + math.sqrt(1 - (1 + conic) * y * y / radius**2)))


def _shape(lens):
    return json.dumps(lens.to_dict(), sort_keys=True, default=str)


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


@pytest.fixture
def singlet(session):
    handle = session.new_lens()["handle"]
    session.build_lens(handle, SINGLET, system=SYSTEM)
    session.image_solve(handle)
    return handle


def _refused(call, code, *contains):
    with pytest.raises(ValueError) as info:
        call()
    text = str(info.value)
    assert text.startswith(f"[{code}]"), text
    for part in contains:
        assert part in text, text
    return text


# --- set_asphere -------------------------------------------------------------


@pytest.mark.parametrize(
    "radius, conic",
    [(40.0, 0.0), ("Infinity", 0.0), (40.0, -1.3)],
    ids=["curved", "flat", "conic"],
)
def test_the_sag_carries_the_terms_from_r4(session, singlet, radius, conic):
    # mutation: coefficients stored without the leading 0 (every power shifts)
    if radius != 26.0 or conic:
        session.set_surface(singlet, 1, radius=radius, conic=conic or None)
    session.set_asphere(singlet, 1, [C4, C6])
    lens = session._get(singlet)
    assert type(lens.surfaces[1].geometry) is EvenAsphere
    for y in (2.0, 5.0):
        base = _conic_sag(math.inf if radius == "Infinity" else radius, conic, y)
        expected = base + C4 * y**4 + C6 * y**6
        assert _sag(lens, 1, y) == pytest.approx(expected, rel=1e-12, abs=1e-15)


def test_an_empty_list_restores_the_conic_surface(session, singlet):
    # mutation: the conic (or the radius) dropped on the way back
    session.set_surface(singlet, 1, conic=-0.7)
    before = _sag(session._get(singlet), 1, 5.0)
    session.set_asphere(singlet, 1, [C4])
    result = session.set_asphere(singlet, 1, [])
    geometry = session._get(singlet).surfaces[1].geometry
    assert type(geometry) is StandardGeometry
    assert result["changed"]["radius"] == 26.0
    assert result["changed"]["conic"] == -0.7
    assert _sag(session._get(singlet), 1, 5.0) == before


def test_an_empty_list_on_a_flat_asphere_gives_a_plane(session, singlet):
    # mutation: a StandardGeometry with an infinite radius instead of a Plane
    session.set_asphere(singlet, 2, [C4])
    assert type(session._get(singlet).surfaces[2].geometry) is EvenAsphere
    session.set_asphere(singlet, 2, [])
    assert type(session._get(singlet).surfaces[2].geometry) is Plane


@pytest.mark.parametrize("start", ["standard", "even-asphere"])
def test_a_flat_base_takes_conic_zero(session, singlet, start):
    # mutation: the conic of an infinite radius kept, on either branch
    cs = session._get(singlet).surfaces[2].geometry.cs
    session._get(singlet).surfaces[2].geometry = (
        StandardGeometry(cs, radius=math.inf, conic=-2.0)
        if start == "standard"
        else EvenAsphere(cs, math.inf, -2.0, coefficients=[0.0, C6])
    )
    result = session.set_asphere(singlet, 2, [C4])
    assert result["changed"]["conic"] == 0.0
    assert session._get(singlet).surfaces[2].geometry.k == 0


def test_a_nan_radius_is_not_taken_for_a_flat_one(session, singlet):
    # mutation: flat = not isfinite(radius), which turns it into a Plane
    session.set_asphere(singlet, 1, [C4])
    session._get(singlet).surfaces[1].geometry.radius = math.nan
    with contextlib.suppress(ValueError):
        session.set_asphere(singlet, 1, [])
    assert type(session._get(singlet).surfaces[1].geometry) is not Plane


def test_set_surface_radius_keeps_the_terms(session, singlet):
    session.set_asphere(singlet, 1, [C4, 0.0])
    result = session.set_surface(singlet, 1, radius=30.0)
    assert result["changed"]["asphere"] == [C4, 0.0]
    assert result["changed"]["radius"] == 30.0


def test_set_asphere_answers_like_set_surface(session, singlet):
    result = session.set_asphere(singlet, 1, [C4])
    assert set(result) == {"handle", "changed", "readback", "check", "warnings"}
    assert result["changed"] == result["readback"]["surfaces"][1]
    json.dumps(result, allow_nan=False)


# --- the readback ------------------------------------------------------------


def test_the_readback_lists_the_exact_terms_only_on_aspheres(session, singlet):
    # mutation: trailing zeros trimmed, or the keys put on every row
    result = session.set_asphere(singlet, 1, [C4, 0.0, 0.0])
    rows = result["readback"]["surfaces"]
    assert rows[1]["asphere"] == [C4, 0.0, 0.0]
    assert "asphere_r2" not in rows[1]
    for row in (rows[0], rows[2], rows[3]):
        assert "asphere" not in row
        assert "asphere_r2" not in row


def test_an_r2_term_from_a_file_is_reported_and_blocks_set_asphere(
    session, singlet, tmp_path
):
    # mutation: asphere_r2 omitted; or the r^2 refusal dropped, also for []
    session.set_asphere(singlet, 1, [C4])
    session._get(singlet).surfaces[1].geometry.coefficients = [1e-4, C4]
    session.save_lens(singlet, "r2.json")
    handle = session.load_lens(path="r2.json")["handle"]
    before = _shape(session._get(handle))
    row = session.set_surface(handle, 1, thickness=4.5)["changed"]
    assert row["asphere"] == [C4]
    assert row["asphere_r2"] == 1e-4
    session.set_surface(handle, 1, thickness=4.0)
    before = _shape(session._get(handle))
    for coefficients in ([], [C4], [C4, C6]):
        _refused(
            lambda c=coefficients: session.set_asphere(handle, 1, c),
            "optic_refused",
            "r^2",
        )
    assert _shape(session._get(handle)) == before


def test_save_and_load_keep_the_terms(session, singlet):
    session.set_asphere(singlet, 1, [C4, C6, 0.0])
    session.save_lens(singlet, "a.json")
    handle = session.load_lens(path="a.json")["handle"]
    assert list(session._get(handle).surfaces[1].geometry.coefficients) == [
        0.0,
        C4,
        C6,
        0.0,
    ]


# --- refusals of set_asphere -------------------------------------------------

_BAD = [
    ((9, [C4]), "out_of_range"),
    ((-1, [C4]), "out_of_range"),
    ((0, [C4]), "bad_input"),
    ((3, [C4]), "bad_input"),
    ((1.0, [C4]), "bad_input"),
    ((1, C4), "bad_input"),
    ((1, "12"), "bad_input"),
    ((1, [True]), "bad_input"),
    ((1, [float("nan")]), "bad_input"),
    ((1, [float("inf")]), "bad_input"),
    ((1, ["1e-6"]), "bad_input"),
    ((1, [10**400]), "bad_input"),
    ((1, [C4] * 8 + [float("nan")]), "bad_input"),
    ((1, [C4] * 9), "out_of_range"),
    ((1, []), "no_effect"),
    ((2, []), "no_effect"),
]


@pytest.mark.parametrize("args, code", _BAD)
def test_set_asphere_refusals_change_nothing(session, singlet, args, code):
    before = _shape(session._get(singlet))
    _refused(lambda: session.set_asphere(singlet, *args), code)
    assert _shape(session._get(singlet)) == before


def test_the_same_terms_are_no_effect(session, singlet):
    # mutation: no_effect dropped, or trailing zeros ignored in the comparison
    session.set_asphere(singlet, 1, [C4])
    before = _shape(session._get(singlet))
    _refused(lambda: session.set_asphere(singlet, 1, [C4]), "no_effect")
    assert _shape(session._get(singlet)) == before
    changed = session.set_asphere(singlet, 1, [C4, 0.0])["changed"]
    assert changed["asphere"] == [C4, 0.0]


def test_eight_terms_are_accepted(session, singlet):
    result = session.set_asphere(singlet, 1, [1e-20] * 8)
    assert len(result["changed"]["asphere"]) == 8


def test_another_geometry_is_refused(session, singlet, monkeypatch):
    # mutation: the geometry type check dropped (an OddAsphere subclasses it),
    # or [] answered no_effect before it
    lens = session._get(singlet)
    geometry = lens.surfaces[1].geometry
    lens.surfaces[1].geometry = OddAsphere(geometry.cs, geometry.radius)
    before = _shape(lens)
    for terms in ([C4], []):
        _refused(
            lambda t=terms: session.set_asphere(singlet, 1, t), "optic_refused"
        )
    assert _shape(session._get(singlet)) == before


# --- optimize: asphere_coeff -------------------------------------------------


def _axis_spot(session, handle):
    lens = session._get(handle)
    problem = OptimizationProblem(batching=False)
    problem.add_operand(
        operand_type="rms_spot_size",
        target=0.0,
        weight=1.0,
        input_data={"optic": lens, **{k: v for k, v in RMS.items() if k not in ("name", "target")}},
    )
    return abs(_f(problem.operands.operands[0].value))


def test_terms_one_and_two_correct_the_singlet_without_changing_the_efl(
    session, singlet
):
    # mutation: terms stored from index 0, so coeff 1 is not r^4
    session.set_asphere(singlet, 1, [0.0, 0.0])
    efl = _f(session._get(singlet).paraxial.f2())
    spot = _axis_spot(session, singlet)
    result = session.optimize(singlet, ASPH_1_2, [RMS], floors=None)
    assert result["verdict"] == "pass", result["why"]
    assert _axis_spot(session, singlet) <= spot / 5
    assert abs(_f(session._get(singlet).paraxial.f2()) / efl - 1) < 1e-9
    coefficients = session._get(singlet).surfaces[1].geometry.coefficients
    assert coefficients[0] == 0
    assert coefficients[1] != 0


@pytest.mark.parametrize(
    "stored",
    [[0, 0, 0], np.zeros(3, dtype=int)],
    ids=["python-ints", "numpy-ints"],
)
def test_integer_coefficients_still_optimize_and_end_as_floats(
    session, singlet, stored
):
    # mutation: the float list not made on the working copy
    session.set_asphere(singlet, 1, [C4, C6])
    session._get(singlet).surfaces[1].geometry.coefficients = stored
    result = session.optimize(singlet, ASPH_1_2, [RMS], floors=None)
    assert result["verdict"] == "pass", result["why"]
    coefficients = session._get(singlet).surfaces[1].geometry.coefficients
    assert type(coefficients) is list
    assert [type(c) for c in coefficients] == [float] * 3
    assert coefficients[1] != 0
    json.dumps(session._get(singlet).to_dict())


def test_optimize_leaves_another_asphere_type_as_it_is(session, singlet):
    # mutation: the float list made with isinstance, which takes OddAsphere too
    geometry = session._get(singlet).surfaces[2].geometry
    session._get(singlet).surfaces[2].geometry = OddAsphere(
        geometry.cs, math.inf, coefficients=[0.0, 0.0]
    )
    session._get(singlet).surfaces[2].geometry.coefficients = np.zeros(2)
    result = session.optimize(
        singlet, [{"type": "radius", "surface": 1}], [RMS], floors=None
    )
    assert result["verdict"] == "pass", result["why"]
    assert type(session._get(singlet).surfaces[2].geometry.coefficients) is np.ndarray


def test_asphere_coeff_refusals_in_order(session, singlet):
    # mutation: coeff checks before the geometry check, or the list not bounded
    def run(coeff):
        return lambda: session.optimize(
            singlet, [{"type": "asphere_coeff", "surface": 1, "coeff": coeff}], [RMS]
        )

    before = _shape(session._get(singlet))
    for coeff in (0, 5):
        _refused(run(coeff), "optic_refused", "set_asphere", "zeros are allowed")
    assert _shape(session._get(singlet)) == before
    session.set_asphere(singlet, 1, [C4])
    before = _shape(session._get(singlet))
    _refused(run(0), "out_of_range", "use a radius")
    _refused(run(2), "out_of_range", "set_asphere that many terms")
    assert _shape(session._get(singlet)) == before


def test_a_variable_optiland_refuses_is_bad_input(session, singlet, monkeypatch):
    # mutation: the add_variable wrap dropped
    def boom(self, *args, **kwargs):
        raise RuntimeError("no such variable")

    monkeypatch.setattr(OptimizationProblem, "add_variable", boom)
    _refused(
        lambda: session.optimize(singlet, [{"type": "radius", "surface": 1}], [RMS]),
        "bad_input",
        "could not make surface 1 a radius variable",
    )


# --- optimize: reciprocal_radius ---------------------------------------------


def _flat_cooke(session, radius):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.set_surface(handle, 2, radius=radius)
    return handle


def _run_r2(session, handle, kind, **bounds):
    result = session.optimize(
        handle, [{"type": kind, "surface": 2, **bounds}], COOKE_OPS, floors=None
    )
    assert result["verdict"] == "pass", result["why"]
    return result, result["readback"]["surfaces"][2]["radius"]


@pytest.mark.usefixtures("first_pass_alone")
def test_radius_cannot_cross_flat_but_reciprocal_radius_does(session):
    # A radius variable can only push a weak positive surface toward infinity:
    # it cannot pass through flat to the negative side, where the optimum is.
    by_radius, stuck = _run_r2(session, _flat_cooke(session, 5000.0), "radius")
    by_curvature, moved = _run_r2(
        session, _flat_cooke(session, 5000.0), "reciprocal_radius"
    )
    assert stuck > 3000
    assert -1000 < moved < 0
    assert by_curvature["merit_after"] < by_radius["merit_after"] / 100


def test_reciprocal_bounds_are_in_per_mm_and_may_span_zero(session):
    # mutation: min and max read as millimetres
    _, radius = _run_r2(
        session,
        _flat_cooke(session, 5000.0),
        "reciprocal_radius",
        min=-0.001,
        max=0.001,
    )
    assert radius < 0  # the sign changed
    assert abs(radius) >= 1000 * (1 - 1e-9)


def test_reciprocal_radius_starts_at_an_infinite_radius(session):
    _, radius = _run_r2(
        session, _flat_cooke(session, "Infinity"), "reciprocal_radius"
    )
    assert isinstance(radius, float) and -1000 < radius < 0


def test_a_curvature_that_ends_at_zero_loses_its_conic(
    session, cooke, monkeypatch
):
    # mutation: the conic not cleared after the run
    session.set_surface(cooke, 2, conic=-0.5)

    def fake(problem, lens, *args, **kwargs):
        problem.variables[0].update(problem.variables[0].variable.scale(0.0))
        return OptimizeOutcome("pass", "stub", 1.0, 0.5, True, "", ())

    monkeypatch.setattr(session_module, "optimize_and_verify", fake)
    result = session.optimize(
        cooke, [{"type": "reciprocal_radius", "surface": 2}], [RMS], floors=None
    )
    assert result["readback"]["surfaces"][2]["radius"] == "Infinity"
    assert result["readback"]["surfaces"][2]["conic"] == 0.0
    assert session._get(cooke).surfaces[2].geometry.k == 0


def test_a_curvature_that_ends_finite_keeps_its_conic(session, cooke, monkeypatch):
    # mutation: the isinf guard of the conic clearing dropped
    session.set_surface(cooke, 2, conic=-0.5)

    def fake(problem, lens, *args, **kwargs):
        problem.variables[0].update(problem.variables[0].variable.scale(-0.002))
        return OptimizeOutcome("pass", "stub", 1.0, 0.5, True, "", ())

    monkeypatch.setattr(session_module, "optimize_and_verify", fake)
    result = session.optimize(
        cooke, [{"type": "reciprocal_radius", "surface": 2}], [RMS], floors=None
    )
    assert result["readback"]["surfaces"][2]["radius"] == pytest.approx(-500.0)
    assert result["readback"]["surfaces"][2]["conic"] == -0.5
    assert session._get(cooke).surfaces[2].geometry.k == -0.5


def test_reciprocal_radius_starts_on_a_real_plane(session, cooke):
    # mutation: a Plane refused (or left as it is) by a reciprocal_radius run
    geometry = session._get(cooke).surfaces[2].geometry
    session._get(cooke).surfaces[2].geometry = Plane(geometry.cs)
    _, radius = _run_r2(session, cooke, "reciprocal_radius")
    assert type(session._get(cooke).surfaces[2].geometry) is StandardGeometry
    assert radius == pytest.approx(-436.0, rel=0.01)


def test_the_reciprocal_max_bound_holds(session):
    # mutation: max dropped for a reciprocal_radius (the optimum is near
    # -1/436 per mm, above this max)
    _, radius = _run_r2(
        session, _flat_cooke(session, -200.0), "reciprocal_radius", max=-0.004
    )
    assert radius == pytest.approx(-250.0, rel=1e-6)


@pytest.mark.parametrize(
    "variables",
    [
        ("radius", "reciprocal_radius"),
        ("reciprocal_radius", "radius"),
    ],
)
def test_radius_and_reciprocal_radius_on_one_surface_are_refused(
    session, cooke, variables
):
    before = _shape(session._get(cooke))
    _refused(
        lambda: session.optimize(
            cooke, [{"type": t, "surface": 2} for t in variables], [RMS]
        ),
        "bad_input",
        "surface 2",
    )
    assert _shape(session._get(cooke)) == before


def test_reciprocal_radius_of_a_zero_radius_is_refused(session, cooke):
    session._get(cooke).surfaces[2].geometry.radius = 0.0
    _refused(
        lambda: session.optimize(
            cooke, [{"type": "reciprocal_radius", "surface": 2}], [RMS]
        ),
        "bad_input",
        "radius 0",
    )


@pytest.mark.parametrize("kind", ["radius", "reciprocal_radius"])
def test_curvature_variables_refuse_an_r2_term(session, singlet, kind):
    # mutation: the r^2 check dropped for either type
    session.set_asphere(singlet, 1, [C4])
    variables = [{"type": kind, "surface": 1}]
    session.optimize(singlet, variables, [RMS], floors=None, dry_run=True)
    session._get(singlet).surfaces[1].geometry.coefficients = [1e-4, C4]
    before = _shape(session._get(singlet))
    _refused(
        lambda: session.optimize(singlet, variables, [RMS]), "bad_input", "r^2"
    )
    assert _shape(session._get(singlet)) == before


def test_a_reciprocal_radius_counts_as_a_curved_variable_for_the_floors(
    session, singlet
):
    # mutation: reciprocal_radius left out of the curved gaps, so the edge row
    # of its gap is dropped and reported as something no variable can change
    floors = {"min_center_glass": 1.0, "min_edge_glass": 100.0}

    def warnings(surface):
        return session.optimize(
            singlet,
            [{"type": "reciprocal_radius", "surface": surface}],
            [RMS],
            floors=floors,
            dry_run=True,
        )["warnings"]

    assert not any("floor_violation" in w for w in warnings(1))
    assert not any("floor_violation" in w for w in warnings(2))


# --- scale_lens --------------------------------------------------------------


def test_scale_lens_scales_the_terms(session, singlet):
    session.set_asphere(singlet, 1, [C4, C6])
    result = session.scale_lens(singlet, 100.0)
    s = result["changed"]["scale_factor"]
    assert result["readback"]["surfaces"][1]["asphere"] == pytest.approx(
        [C4 / s**3, C6 / s**5], rel=1e-12
    )


def test_scale_lens_refuses_a_term_that_overflows(session, singlet):
    # mutation: the finiteness check after scaling dropped
    session.set_asphere(singlet, 1, [C4])
    session._get(singlet).surfaces[1].geometry.coefficients = [0.0, 1e300]
    before = _shape(session._get(singlet))
    _refused(lambda: session.scale_lens(singlet, 1e-3), "optic_refused", "aspheric")
    assert _shape(session._get(singlet)) == before


# --- texts -------------------------------------------------------------------


def test_the_descriptions_name_the_term_powers(tmp_path):
    tools = asyncio.run(create_server(tmp_path).list_tools())
    text = {tool.name: " ".join(tool.description.split()) for tool in tools}
    line = "coeff 1 is r^4 (the first entry of `asphere`), coeff 2 is r^6."
    for name in ("set_asphere", "optimize"):
        assert line.replace("`", "``") in text[name], name
    assert "not the zones between them on an aspheric element" in text["verify_lens"]
