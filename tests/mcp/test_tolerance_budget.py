"""A tolerance table in one call and sensitivity past 6 tolerances.

The mutations these catch: table tolerances out of order or without ``sigma``; a type
not handed to Optiland; a row that does not replace the table's part, or replaces it
elsewhere; ``table_surfaces`` ignored; only the last block's RSS, a plain sum, or a
block that is not finite skipped; a new block started after STOP or the deadline; one
run event per block, or a run announced for a refused call; a wrong ranking for ``top``;
no read-back; a missing refusal or a ray traced before it; the session's lens changed;
``tolerances`` still required by the schema.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import math

import numpy as np
import pytest

import optiland.backend as be

pytest.importorskip("mcp")

from optiland import operand_registry  # noqa: E402
from optiland.distribution import SobolDistribution  # noqa: E402
from optiland.optic import Optic  # noqa: E402
from optiland.samples.objectives import DoubleGauss  # noqa: E402
from optiland.tolerancing import Tolerancing  # noqa: E402
from optiland.tolerancing.sensitivity_analysis import SensitivityAnalysis  # noqa: E402
from optivibe_optiland.design import tolerance  # noqa: E402
from optivibe_optiland.server import create_server  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

import optivibe_optiland.session as sess  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

WF = {"type": "rms_wavefront", "Hx": 0, "Hy": 0}
SPOT = {"type": "rms_spot_size", "Hx": 0, "Hy": 1}

ALL_TYPES = {
    "radius": 0.05,
    "fringes": 2,
    "irregularity": 0.2,
    "conic": 0.001,
    "thickness": 0.03,
    "surface_decenter": 0.01,
    "surface_tilt": 0.02,
    "element_decenter": 0.015,
    "element_tilt": 0.03,
    "element_roll": 0.05,
    "index": 0.0005,
    "abbe": 0.1,
}
# a Monte Carlo refuses radius and fringes on one surface
DRAWN_TYPES = {kind: size for kind, size in ALL_TYPES.items() if kind != "fringes"}

# 13 rows on the Cooke triplet: three blocks of the sensitivity run
THIRTEEN = [
    *({"type": "radius", "surface": s, "limit": 0.05} for s in range(1, 7)),
    *({"type": "thickness", "surface": s, "limit": 0.02} for s in range(1, 6)),
    {"type": "index", "surface": 1, "limit": 0.0005},
    {"type": "index", "surface": 3, "limit": 0.0005},
]


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


def _sens(session, handle, **kwargs):
    kwargs.setdefault("operands", [WF])
    result = session.tolerance_sensitivity(handle, **kwargs)
    json.dumps(result, allow_nan=False)
    return result


def _mc(session, handle, **kwargs):
    kwargs.setdefault("operands", [WF])
    kwargs.setdefault("trials", 5)
    kwargs.setdefault("seed", 3)
    result = session.tolerance_monte_carlo(handle, **kwargs)
    json.dumps(result, allow_nan=False)
    return result


def _labels(result):
    return [entry["tolerance"] for entry in result["tolerances"]]


def _listed(result):
    return [(e["tolerance"], e["minus"], e["plus"]) for e in result["tolerances"]]


def _code(info) -> str:
    return str(info.value).split("]")[0].lstrip("[")


def _optiland_labels(lens, table, surfaces=None):
    tol = Tolerancing(copy.deepcopy(lens))
    tol.add_default_tolerances(table, surfaces)
    return [p.label for p in tol.perturbations]


class _Token:
    cancelled = False


def _on_rows(monkeypatch, number, action):
    """Call ``action`` as row ``number`` of the sensitivity run arrives."""
    seen = {"rows": 0, "runs": 0}
    original = SensitivityAnalysis.run

    def run(self, *, callback=None):
        seen["runs"] += 1

        def wrapped(index, total, row):
            seen["rows"] += 1
            if seen["rows"] == number:
                action()
            callback(index, total, row)

        original(self, callback=wrapped)

    monkeypatch.setattr(SensitivityAnalysis, "run", run)
    return seen


def _patch_operand(monkeypatch, name, fn):
    original = operand_registry.get(name)
    monkeypatch.setitem(operand_registry._registry, name, fn(original))


def _watch_log(session, monkeypatch):
    log = []
    monkeypatch.setattr(
        session, "_watch_run", lambda tool, state, reason: log.append((tool, state))
    )
    return log


# --- the table is Optiland's placement -----------------------------------------


def _cooke_table_as_rows():
    return [
        *({"type": "radius", "surface": s, "limit": 0.05} for s in range(1, 7)),
        *(
            {"type": "thickness", "surface": s, "minus": -0.02, "plus": 0.03}
            for s in range(1, 6)
        ),
        *({"type": "index", "surface": s, "limit": 0.0005} for s in (1, 3, 5)),
    ]


TABLE = {
    "radius": 0.05,
    "thickness": {"minus": -0.02, "plus": 0.03},
    "index": {"limit": 0.0005},
}


def test_a_table_equals_the_same_rows_in_optilands_order(session, cooke):
    by_table = _sens(session, cooke, table=TABLE, operands=[WF, SPOT])
    by_rows = _sens(
        session, cooke, tolerances=_cooke_table_as_rows(), operands=[WF, SPOT]
    )
    for key in ("rows", "nominal", "rss", "tolerances", "tolerances_total"):
        assert by_table[key] == by_rows[key], key
    assert by_table["tolerances_total"] == 14
    # 3 sigma: without sigma Optiland draws with its limits at 2
    args = {"trials": 8, "sigma": 3, "include_trials": True}
    drawn_table = _mc(session, cooke, table=TABLE, **args)
    drawn_rows = _mc(session, cooke, tolerances=_cooke_table_as_rows(), **args)
    assert drawn_table["trials"] == drawn_rows["trials"]
    assert drawn_table["tolerances"] == drawn_rows["tolerances"]


def test_all_twelve_types_are_placed_as_optiland_places_them(session, monkeypatch):
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    expected = _optiland_labels(session._get(handle), ALL_TYPES)
    assert len(expected) == 118
    without_fringes = _optiland_labels(session._get(handle), DRAWN_TYPES)
    assert len(without_fringes) == 108
    drawn = _mc(session, handle, table=DRAWN_TYPES, trials=1)
    assert _labels(drawn) == without_fringes
    assert drawn["tolerances_total"] == 108
    fringes = {"fringes": ALL_TYPES["fringes"]}
    formed = _mc(session, handle, table=fringes, trials=1)
    assert _labels(formed) == _optiland_labels(session._get(handle), fringes)
    token = _Token()
    token.cancelled = True
    monkeypatch.setattr(sess, "_new_cancel_token", lambda: token)
    swept = _sens(session, handle, table=ALL_TYPES)
    assert _labels(swept) == expected  # the read-back also when nothing ran
    assert swept["tolerances_covered"] == 0 and swept["tolerances_total"] == 118


# --- replacing, restricting and reading back -------------------------------------


def test_a_row_replaces_the_tables_part_at_its_own_place(session, cooke):
    rows = [
        {"type": "surface_tilt", "surface": 1, "axis": "x", "limit": 0.1},
        {"type": "radius", "surface": 3, "limit": 0.2},
        {"type": "thickness", "surface": 2, "minus": -0.05, "plus": 0.01},
    ]
    table = {"radius": 0.05, "thickness": 0.02}
    expected = [
        ("Tilt X S1", -0.1, 0.1),
        ("Radius S3", -0.2, 0.2),
        ("Thickness S2", -0.05, 0.01),
        *((f"Radius S{s}", -0.05, 0.05) for s in (1, 2, 4, 5, 6)),
        *((f"Thickness S{s}", -0.02, 0.02) for s in (1, 3, 4, 5)),
    ]
    swept = _sens(session, cooke, tolerances=rows, table=table)
    assert _listed(swept) == expected
    assert swept["tolerances_total"] == 12
    values = [(r["perturbation"], r["value"]) for r in swept["rows"]]
    assert values == [
        (label, limit) for label, minus, plus in expected for limit in (minus, plus)
    ]
    drawn = _mc(session, cooke, tolerances=rows, table=table)
    assert _listed(drawn) == expected and drawn["tolerances_total"] == 12


def test_a_table_is_drawn_with_the_sigma_given(session, cooke):
    args = {"trials": 8, "include_trials": True}
    table = _mc(session, cooke, table=TABLE, sigma=2, **args)
    rows = _mc(
        session, cooke, tolerances=_cooke_table_as_rows(), sigma=2, **args
    )
    assert table["trials"] == rows["trials"]
    wider = _mc(session, cooke, table=TABLE, sigma=3, **args)
    assert table["trials"] != wider["trials"]


@pytest.mark.parametrize("call", [_sens, _mc])
def test_asymmetric_limits_are_read_back(session, cooke, call):
    result = call(
        session,
        cooke,
        tolerances=[{"type": "radius", "surface": 1, "minus": -0.01, "plus": 0.04}],
        table={"index": {"minus": -0.001, "plus": 0.002}},
        table_surfaces=[1],
    )
    assert _listed(result) == [("Radius S1", -0.01, 0.04), ("Index S1", -0.001, 0.002)]
    assert result["tolerances_total"] == 2


def test_table_surfaces_restrict_and_an_element_counts_by_its_first(session):
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    table = {"element_decenter": 0.01, "index": 0.001, "radius": 0.05}
    result = _mc(session, handle, table=table, table_surfaces=[3, 5], trials=1)
    assert _labels(result) == [
        "Element Decenter X S3-5",
        "Element Decenter Y S3-5",
        "Index S3",
        "Radius S3",
        "Radius S5",
    ]
    with pytest.raises(ValueError) as info:  # 5 ends the element 3-5
        _mc(session, handle, table={"element_decenter": 0.01}, table_surfaces=[5])
    assert _code(info) == "out_of_range"


def test_a_row_on_the_image_surface_tilts_the_detector(session, cooke):
    image = len(session._get(cooke).surfaces) - 1
    row = {"type": "surface_tilt", "surface": image, "axis": "x", "limit": 1.0}
    result = _sens(session, cooke, tolerances=[row], operands=[SPOT])
    low, high = (r["results"][0] for r in result["rows"])
    assert low != pytest.approx(result["nominal"][0], rel=0.01)
    assert high != pytest.approx(result["nominal"][0], rel=0.01)


# --- blocks ------------------------------------------------------------------------


def _single_runs(session, handle, rows, operands):
    """Each tolerance alone, straight through Optiland."""
    out = []
    for row in rows:
        optic = copy.deepcopy(session._get(handle))
        tol = Tolerancing(optic)
        for operand in operands:
            data = {
                "optic": optic,
                "Hx": operand["Hx"],
                "Hy": operand["Hy"],
                "wavelength": optic.primary_wavelength,
                "num_rays": 6,
            }
            if operand["type"] == "rms_spot_size":
                pattern = SobolDistribution(seed=0)
                pattern.generate_points(1024)
                data |= {
                    "num_rays": 1024,
                    "distribution": pattern,
                    "surface_number": -1,
                }
            else:
                data |= {"distribution": "gaussian_quad", "remove_tilt": True}
            tol.add_operand(operand["type"], data)
        tol.add_tolerance(row["type"], row["limit"], surface_number=row["surface"])
        tol.quick_focus = tolerance.RefocusCompensator(optic)
        analysis = SensitivityAnalysis(tol)
        analysis.run()
        out.append(analysis)
    return out


@pytest.mark.parametrize("count", [6, 13])
def test_blocks_equal_the_tolerances_run_one_by_one(session, cooke, count):
    operands = [WF, SPOT]
    rows = THIRTEEN[:count]
    result = _sens(session, cooke, tolerances=rows, operands=operands)
    singles = _single_runs(session, cooke, rows, operands)
    labels = singles[0].operand_names
    frames = [a.get_results() for a in singles]
    want = [
        (ref["perturbation_type"], ref["perturbation_value"], ref[labels].tolist())
        for frame in frames
        for _, ref in frame.iterrows()
    ]
    got = [(r["perturbation"], r["value"], r["results"]) for r in result["rows"]]
    assert [g[0] for g in got] == [w[0] for w in want]
    np.testing.assert_allclose([g[1] for g in got], [w[1] for w in want])
    np.testing.assert_allclose([g[2] for g in got], [w[2] for w in want])
    nominal = singles[0].rss_estimate()["nominal"].tolist()
    change = np.sqrt(
        sum(a.rss_estimate()["rss_change"].to_numpy() ** 2 for a in singles)
    )
    assert result["operands"] == labels
    np.testing.assert_allclose(result["nominal"], nominal)
    assert [e["operand"] for e in result["rss"]] == labels
    np.testing.assert_allclose([e["nominal"] for e in result["rss"]], nominal)
    np.testing.assert_allclose([e["rss_change"] for e in result["rss"]], change)
    np.testing.assert_allclose(
        [e["estimate"] for e in result["rss"]], np.add(nominal, change)
    )
    assert result["stop_reason"] == "done" and result["compensator"] == "quick_focus"
    assert result["tolerances_covered"] == result["tolerances_total"] == count


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_value_not_finite_in_the_second_block_nulls_that_operand(
    session, cooke, monkeypatch, bad
):
    seen = _on_rows(monkeypatch, 0, lambda: None)
    spent = []

    def wrap(original):
        def metric(**kwargs):
            if seen["runs"] == 2 and not spent:
                spent.append(1)
                return bad
            return original(**kwargs)

        return metric

    _patch_operand(monkeypatch, "rms_wavefront", wrap)
    result = _sens(session, cooke, tolerances=THIRTEEN, operands=[WF, SPOT])
    wavefront, spot = result["rss"]
    assert result["rows"][12]["results"][0] is None
    assert wavefront["rss_change"] is None and wavefront["estimate"] is None
    assert wavefront["nominal"] is not None
    assert spot["rss_change"] is not None and spot["estimate"] is not None


# --- a stopped run --------------------------------------------------------------


def _stopper(monkeypatch, how):
    """Return the action that stops the run by STOP or by the deadline."""
    if how == "cancelled":
        token = _Token()
        monkeypatch.setattr(sess, "_new_cancel_token", lambda: token)
        return lambda: setattr(token, "cancelled", True)
    now = [0.0]
    monkeypatch.setattr(sess, "_ramp_clock", lambda: now[0])
    return lambda: now.__setitem__(0, 1e6)


@pytest.mark.parametrize("how", ["cancelled", "max_seconds"])
def test_a_stop_inside_the_second_block_ends_the_run(session, cooke, monkeypatch, how):
    seen = _on_rows(monkeypatch, 15, _stopper(monkeypatch, how))
    result = _sens(session, cooke, tolerances=THIRTEEN, top=1)
    assert result["stop_reason"] == how
    assert len(result["rows"]) == 15 and seen["runs"] == 2
    assert result["tolerances_covered"] == 7 and result["tolerances_total"] == 13
    assert len(result["tolerances"]) == 13
    assert result["nominal"] is None and result["rss"] is None
    assert [r["perturbation"] for r in result["rows"][:3]] == [
        "Radius S1",
        "Radius S1",
        "Radius S2",
    ]


@pytest.mark.parametrize("how", ["cancelled", "max_seconds"])
def test_a_stop_during_a_blocks_nominal_starts_no_new_block(
    session, cooke, monkeypatch, how
):
    stop = _stopper(monkeypatch, how)
    seen = _on_rows(monkeypatch, 0, lambda: None)

    def wrap(original):
        def metric(**kwargs):
            if seen["rows"] == 12:  # the next call is block 1's nominal
                stop()
            return original(**kwargs)

        return metric

    _patch_operand(monkeypatch, "rms_wavefront", wrap)
    result = _sens(session, cooke, tolerances=THIRTEEN, compensator="none")
    assert seen["runs"] == 1
    assert result["stop_reason"] == how
    assert len(result["rows"]) == 12 and result["tolerances_covered"] == 6
    assert result["nominal"] is None and result["rss"] is None


def test_stop_wins_over_the_deadline_between_two_blocks(session, cooke, monkeypatch):
    press = _stopper(monkeypatch, "cancelled")
    expire = _stopper(monkeypatch, "max_seconds")
    seen = _on_rows(monkeypatch, 0, lambda: None)

    def wrap(original):
        def metric(**kwargs):
            if seen["rows"] == 12:
                press()
                expire()
            return original(**kwargs)

        return metric

    _patch_operand(monkeypatch, "rms_wavefront", wrap)
    result = _sens(session, cooke, tolerances=THIRTEEN, compensator="none")
    assert result["stop_reason"] == "cancelled" and seen["runs"] == 1


# --- the watch link ---------------------------------------------------------------


def test_one_run_is_announced_for_all_blocks(session, cooke, monkeypatch):
    log = _watch_log(session, monkeypatch)
    seen = _on_rows(monkeypatch, 0, lambda: None)
    _sens(session, cooke, tolerances=THIRTEEN)
    assert seen["runs"] == 3
    assert log == [
        ("tolerance_sensitivity", "start"),
        ("tolerance_sensitivity", "end"),
    ]


# --- top ----------------------------------------------------------------------------

# changes of the radius tolerance on each surface, on the two operands; by raw
# change the order is S1 S2 S3, by the sum of shares S2 S3 S1, by the largest
# share S3 S1 S2
_A = {1: 700.0, 2: 600.0, 3: 387.7}
_B = {1: 0.1, 2: 0.6, 3: 0.7937}


def _radius(optic, surface):
    return float(np.ravel(be.to_numpy(optic.surfaces[surface].geometry.radius))[0])


def _linear_operands(monkeypatch, session, handle, a, b):
    """Make both operands linear in the radii: value = base + coefficient * dR."""
    lens = session._get(handle)
    home = {s: _radius(lens, s) for s in range(1, 7)}

    def make(base, coefficients):
        def metric(**kwargs):
            optic = kwargs["optic"]
            total = base
            for surface, coefficient in coefficients.items():
                delta = _radius(optic, surface) - home[surface]
                if callable(coefficient):
                    total += coefficient(delta)
                elif abs(delta) > 1e-9:
                    total += coefficient * delta
            return total

        return lambda original: metric

    _patch_operand(monkeypatch, "rms_wavefront", make(5000.0, a))
    _patch_operand(monkeypatch, "rms_spot_size", make(10.0, b))


def _rows(*surfaces, limit=1.0):
    return [{"type": "radius", "surface": s, "limit": limit} for s in surfaces]


def _order(session, handle, rows, top):
    result = _sens(
        session,
        handle,
        tolerances=rows,
        operands=[WF, SPOT],
        compensator="none",
        top=top,
    )
    pairs = result["rows"]
    assert [r["perturbation"] for r in pairs[::2]] == [
        r["perturbation"] for r in pairs[1::2]
    ]
    return [r["perturbation"] for r in pairs[::2]]


def test_top_ranks_by_the_largest_share(session, cooke, monkeypatch):
    _linear_operands(monkeypatch, session, cooke, _A, _B)
    rows = _rows(1, 2, 3)
    assert _order(session, cooke, rows, 3) == ["Radius S3", "Radius S1", "Radius S2"]
    assert _order(session, cooke, rows, 2) == ["Radius S3", "Radius S1"]
    assert _order(session, cooke, rows, 200) == ["Radius S3", "Radius S1", "Radius S2"]
    cut = _sens(
        session,
        cooke,
        tolerances=rows,
        operands=[WF, SPOT],
        compensator="none",
        top=1,
    )
    whole = _sens(
        session, cooke, tolerances=rows, operands=[WF, SPOT], compensator="none"
    )
    assert cut["rows"] == whole["rows"][4:6]
    assert [r["value"] for r in cut["rows"]] == [-1.0, 1.0]
    for key in ("rss", "nominal", "tolerances", "tolerances_total"):
        assert cut[key] == whole[key], key
    assert cut["tolerances_covered"] == whole["tolerances_covered"] == 3


def test_top_divides_by_the_root_of_the_squares(session, cooke, monkeypatch):
    # by the plain sum S1 would come second, not last
    a = {2: 1.0, 3: 1.01, 5: 0.99}
    _linear_operands(monkeypatch, session, cooke, a, {1: 1.0, 4: 1.8})
    assert _order(session, cooke, _rows(1, 2, 3, 4, 5), 5) == [
        "Radius S4",
        "Radius S3",
        "Radius S2",
        "Radius S5",
        "Radius S1",
    ]


def _fails_downward(delta):
    """A change that is NaN at the lower limit and 0 elsewhere."""
    return math.nan if delta < -1e-9 else 0.0


def test_top_counts_a_failure_on_any_operand_and_at_either_limit(
    session, cooke, monkeypatch
):
    # S4 fails on the second operand only, S5 at its lower limit only
    a = {**_A, 5: _fails_downward}
    _linear_operands(monkeypatch, session, cooke, a, {**_B, 4: _fails_upward()})
    assert _order(session, cooke, _rows(1, 4, 2, 5, 3), 5) == [
        "Radius S4",
        "Radius S5",
        "Radius S3",
        "Radius S1",
        "Radius S2",
    ]


def test_top_takes_the_larger_of_the_two_limits(session, cooke, monkeypatch):
    _linear_operands(monkeypatch, session, cooke, {1: 1.0, 2: 1.0}, {})
    rows = [
        {"type": "radius", "surface": 1, "limit": 1.0},
        {"type": "radius", "surface": 2, "minus": -3.0, "plus": 0.1},
    ]
    assert _order(session, cooke, rows, 2) == ["Radius S2", "Radius S1"]


def test_top_keeps_the_list_order_of_ties(session, cooke, monkeypatch):
    _linear_operands(monkeypatch, session, cooke, dict.fromkeys((1, 2, 3), 1.0), {})
    assert _order(session, cooke, _rows(3, 1, 2), 3) == [
        "Radius S3",
        "Radius S1",
        "Radius S2",
    ]


def _fails_upward(value=0.0):
    """A change that is NaN at the upper limit and ``value * dR`` at the lower."""

    def change(delta):
        if delta > 1e-9:
            return math.nan
        return value * delta if delta < -1e-9 else 0.0

    return change


def test_top_puts_the_failing_tolerances_first_in_list_order(
    session, cooke, monkeypatch
):
    # on the finite operand S5 moves 40 times as far as S4, which is listed first
    a = {**_A, 4: _fails_upward(), 5: _fails_upward()}
    _linear_operands(monkeypatch, session, cooke, a, {**_B, 4: 0.01, 5: 0.4})
    assert _order(session, cooke, _rows(1, 4, 2, 5, 3), 5) == [
        "Radius S4",
        "Radius S5",
        "Radius S3",
        "Radius S1",
        "Radius S2",
    ]


def test_top_does_not_count_the_finite_limit_of_a_failing_change(
    session, cooke, monkeypatch
):
    # counted, the 1e6 of S4's lower limit would swamp operand A's root
    a = {**_A, 4: _fails_upward(1e6)}
    _linear_operands(monkeypatch, session, cooke, a, _B)
    assert _order(session, cooke, _rows(1, 2, 3, 4), 4) == [
        "Radius S4",
        "Radius S3",
        "Radius S1",
        "Radius S2",
    ]


def test_top_counts_a_failing_tolerances_other_operand_in_its_root(
    session, cooke, monkeypatch
):
    # S4's change of 100 on B swamps B's root, so A decides among the others
    a = {**_A, 4: _fails_upward()}
    _linear_operands(monkeypatch, session, cooke, a, {**_B, 4: 100.0})
    assert _order(session, cooke, _rows(1, 2, 3, 4), 4) == [
        "Radius S4",
        "Radius S1",
        "Radius S2",
        "Radius S3",
    ]


def test_top_ignores_an_operand_that_does_not_move(session, cooke, monkeypatch):
    _linear_operands(monkeypatch, session, cooke, _A, {})
    assert _order(session, cooke, _rows(3, 2, 1), 3) == [
        "Radius S1",
        "Radius S2",
        "Radius S3",
    ]


def test_top_ignores_an_operand_whose_nominal_is_null(session, cooke, monkeypatch):
    def null_at_home(coefficient):
        def change(delta):
            return coefficient * delta if abs(delta) > 1e-9 else 0.0

        return change

    a = {s: null_at_home(c) for s, c in _A.items()}
    _linear_operands(monkeypatch, session, cooke, a, _B)
    lens = session._get(cooke)
    home = [_radius(lens, s) for s in (1, 2, 3)]
    linear = operand_registry.get("rms_wavefront")

    def nominal_is_nan(**kwargs):
        here = [_radius(kwargs["optic"], s) for s in (1, 2, 3)]
        if np.allclose(here, home, rtol=0, atol=1e-9):
            return math.nan
        return linear(**kwargs)

    monkeypatch.setitem(operand_registry._registry, "rms_wavefront", nominal_is_nan)
    result = _sens(
        session,
        cooke,
        tolerances=_rows(1, 2, 3),
        operands=[WF, SPOT],
        compensator="none",
        top=3,
    )
    assert result["nominal"][0] is None
    assert [r["perturbation"] for r in result["rows"][::2]] == [
        "Radius S3",
        "Radius S2",
        "Radius S1",
    ]


def test_top_tells_two_rows_with_one_label_apart_by_position(session, cooke):
    base = {"type": "element_tilt", "first": 1, "last": 2, "axis": "x", "limit": 0.2}
    rows = [{**base, "pivot": 0.0}, {**base, "pivot": 100.0}]
    whole = _sens(session, cooke, tolerances=rows, compensator="none")
    cut = _sens(session, cooke, tolerances=rows, compensator="none", top=1)
    nominal = whole["nominal"][0]
    change = [
        max(abs(r["results"][0] - nominal) for r in whole["rows"][i : i + 2])
        for i in (0, 2)
    ]
    assert change[1] > 2 * change[0]
    assert len(set(_labels(whole))) == 1
    assert cut["rows"] == whole["rows"][2:4]


# --- refusals ------------------------------------------------------------------------

_GOOD = {"radius": 0.05}
BOTH = [
    ("bad_input", {"table": "radius"}),
    ("bad_input", {"table": []}),
    ("bad_input", {"table": {}}),
    ("bad_input", {"table": {"radius": "1"}}),
    ("bad_input", {"table": {"radius": True}}),
    ("bad_input", {"table": {"radius": None}}),
    ("bad_input", {"table": {"radius": [1]}}),
    ("bad_input", {"table": {"radius": {"limit": 1, "distribution": "normal"}}}),
    ("bad_input", {"table": {"radius": {"limit": 1, "surface": 1}}}),
    ("bad_input", {"table": {"radius": {"limit": 1, "plus": 1}}}),
    ("bad_input", {"table": {"radius": {"minus": -1}}}),
    ("bad_input", {"table": {"radius": {"plus": 1}}}),
    ("bad_input", {"table": {"radius": {}}}),
    ("bad_input", {"table": {"radius": {"limit": True}}}),
    ("bad_input", {"table": {"radius": {"minus": True, "plus": 1}}}),
    ("unknown_name", {"table": {"radios": 0.1}}),
    ("bad_input", {"table": {1: 0.1}}),
    ("out_of_range", {"table": {"radius": 0}}),
    ("out_of_range", {"table": {"radius": -1}}),
    ("out_of_range", {"table": {"radius": math.inf}}),
    ("out_of_range", {"table": {"radius": math.nan}}),
    ("out_of_range", {"table": {"radius": {"limit": 0}}}),
    ("out_of_range", {"table": {"radius": {"minus": 0.1, "plus": 0.1}}}),
    ("out_of_range", {"table": {"radius": {"minus": 0.2, "plus": 0.1}}}),
    ("out_of_range", {"table": {"radius": {"minus": -math.inf, "plus": 0.1}}}),
    ("bad_input", {"table": _GOOD, "table_surfaces": 1}),
    ("bad_input", {"table": _GOOD, "table_surfaces": "1"}),
    ("bad_input", {"table": _GOOD, "table_surfaces": []}),
    ("bad_input", {"table": _GOOD, "table_surfaces": [1.5]}),
    ("bad_input", {"table": _GOOD, "table_surfaces": [True]}),
    ("bad_input", {"tolerances": THIRTEEN, "table_surfaces": [1]}),
    ("bad_input", {}),
    ("out_of_range", {"table": _GOOD, "table_surfaces": [0]}),
    ("out_of_range", {"table": _GOOD, "table_surfaces": [1, 7]}),
    ("out_of_range", {"table": _GOOD, "table_surfaces": [99]}),
    ("out_of_range", {"table": _GOOD, "tolerances": []}),
    ("out_of_range", {"table": {"radius": 0.1, "index": 0.1}, "table_surfaces": [2]}),
    ("out_of_range", {"tolerances": THIRTEEN[:1] * 201}),
    ("out_of_range", {"table": _GOOD, "tolerances": THIRTEEN[6:7] * 195}),
]
SENS = [
    ("out_of_range", {"table": _GOOD, "top": 0}),
    ("out_of_range", {"table": _GOOD, "top": -1}),
    ("out_of_range", {"table": _GOOD, "top": 201}),
    ("bad_input", {"table": _GOOD, "top": True}),
    ("bad_input", {"table": _GOOD, "top": 1.5}),
    ("bad_input", {"table": _GOOD, "top": "5"}),
]


def _refuses(session, handle, monkeypatch, tool, change):
    traced = []
    log = _watch_log(session, monkeypatch)
    monkeypatch.setattr(Optic, "trace", lambda *a, **k: traced.append(1))
    for name in ("rms_wavefront", "rms_spot_size"):
        _patch_operand(
            monkeypatch, name, lambda original: lambda **k: traced.append(1) or 1.0
        )
    with pytest.raises(ValueError) as info:
        getattr(session, tool)(handle, operands=[WF], **change)
    assert traced == [] and log == []
    assert "Fix:" in str(info.value)
    return info


@pytest.mark.parametrize(("code", "change"), BOTH + SENS)
def test_sensitivity_refuses_before_a_ray(session, cooke, monkeypatch, code, change):
    info = _refuses(session, cooke, monkeypatch, "tolerance_sensitivity", change)
    assert _code(info) == code, str(info.value)


@pytest.mark.parametrize(("code", "change"), BOTH)
def test_monte_carlo_refuses_before_a_ray(session, cooke, monkeypatch, code, change):
    info = _refuses(session, cooke, monkeypatch, "tolerance_monte_carlo", change)
    assert _code(info) == code, str(info.value)


def test_an_unknown_table_type_gets_a_suggestion(session, cooke):
    with pytest.raises(ValueError) as info:
        _mc(session, cooke, table={"radios": 0.1})
    assert "Did you mean: radius?" in str(info.value)


@pytest.mark.parametrize(
    ("table", "surfaces", "empty"),
    [
        ({"radius": 0.1, "index": 0.1}, [2], ["index"]),
        ({"radius": 0.1, "thickness": 0.1}, [6], ["thickness"]),  # the last gap
        ({"index": 0.1, "abbe": 0.1, "radius": 0.1}, [2], ["index", "abbe"]),
    ],
)
def test_the_refusal_names_every_type_that_places_nothing(
    session, cooke, table, surfaces, empty
):
    with pytest.raises(ValueError) as info:
        _mc(session, cooke, table=table, table_surfaces=surfaces)
    text = str(info.value)
    assert ", ".join(empty) in text and "radius" not in text
    assert "last gap" in text and "table_surfaces" in text


def test_a_type_is_checked_alone_before_replacing(session, cooke):
    # every part the type places is replaced by a row: it placed something
    rows = [{"type": "radius", "surface": 1, "limit": 0.2}]
    result = _mc(
        session, cooke, tolerances=rows, table={"radius": 0.1}, table_surfaces=[1]
    )
    assert _listed(result) == [("Radius S1", -0.2, 0.2)]


def test_the_list_holds_200_counted_after_replacing(session, cooke, monkeypatch):
    token = _Token()
    token.cancelled = True
    monkeypatch.setattr(sess, "_new_cancel_token", lambda: token)
    # an irregularity may be given twice, and no table part here has its label
    filler = [{"type": "irregularity", "surface": 1, "limit": 0.2}]
    for call in (_sens, _mc):
        plain = call(session, cooke, tolerances=filler * 200)
        assert plain["tolerances_total"] == 200
        filled = call(session, cooke, tolerances=filler * 194, table=_GOOD)
        assert filled["tolerances_total"] == 200
        # 199 rows and 6 from the table are 205; 5 rows replace, 200 are left
        replacing = [*THIRTEEN[:5], *filler * 194]
        assert (
            call(session, cooke, tolerances=replacing, table=_GOOD)["tolerances_total"]
            == 200
        )
        with pytest.raises(ValueError) as info:
            call(session, cooke, tolerances=filler * 195, table=_GOOD)
        assert _code(info) == "out_of_range" and "201" in str(info.value)


@pytest.mark.parametrize("call", [_sens, _mc])
def test_an_empty_list_with_a_table_names_the_limit_of_200(session, cooke, call):
    with pytest.raises(ValueError) as info:
        call(session, cooke, tolerances=[], table=_GOOD)
    assert _code(info) == "out_of_range"
    assert "tolerances must hold from 1 to 200 entries, got 0." in str(info.value)
    # a longer list passes that check and is counted after replacing
    with pytest.raises(ValueError) as info:
        call(session, cooke, tolerances=THIRTEEN[6:7] * 201, table=_GOOD)
    assert "at most 200 tolerances, got 207." in str(info.value)


@pytest.mark.parametrize("call", [_sens, _mc])
def test_a_part_optiland_cannot_place_is_optic_refused_with_no_run(
    session, cooke, monkeypatch, call
):
    log = _watch_log(session, monkeypatch)
    row = {"type": "radius", "surface": 0, "limit": 0.1}  # the object surface
    with pytest.raises(ValueError) as info:
        call(session, cooke, tolerances=[row], table=_GOOD)
    assert _code(info) == "optic_refused" and log == []

    def fail(*args, **kwargs):
        raise RuntimeError("no place")

    monkeypatch.setattr(Tolerancing, "add_default_tolerances", fail)
    with pytest.raises(ValueError) as info:
        call(session, cooke, table=_GOOD)
    assert _code(info) == "optic_refused" and "no place" in str(info.value)
    assert log == []


# --- the lens and the schema ------------------------------------------------------


def test_a_table_is_placed_on_copies_and_the_lens_is_unchanged(
    session, cooke, monkeypatch
):
    lens = session._get(cooke)
    before = json.dumps(lens.to_dict(), sort_keys=True, default=str)
    built = []

    class Spy(Tolerancing):
        def __init__(self, optic, *args, **kwargs):
            built.append(optic)
            super().__init__(optic, *args, **kwargs)

    monkeypatch.setattr(tolerance, "Tolerancing", Spy)
    _sens(session, cooke, table=ALL_TYPES, table_surfaces=[1], top=3)
    _mc(session, cooke, table=DRAWN_TYPES)
    assert built and all(optic is not lens for optic in built)
    assert session._get(cooke) is lens
    assert json.dumps(lens.to_dict(), sort_keys=True, default=str) == before


def test_a_direct_run_with_a_table_leaves_the_optic_as_it_was():
    optic = DoubleGauss()
    before = optic.to_dict()
    result = tolerance.run_sensitivity(
        optic,
        [],
        [{"type": "rms_spot_size", "Hx": 0, "Hy": 0, "num_rays": 6}],
        "quick_focus",
        table={"thickness": {"limit": 0.02}},
        cancel_token=_Token(),
        deadline=1.0,
        clock=lambda: 0.0,
    )
    assert result["tolerances_covered"] == 10
    after = optic.to_dict()
    np.testing.assert_allclose(
        [s["geometry"]["cs"]["z"] for s in after["surface_group"]["surfaces"][1:]],
        [s["geometry"]["cs"]["z"] for s in before["surface_group"]["surfaces"][1:]],
        atol=1e-9,
    )


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        (
            "tolerance_sensitivity",
            ["compensator", "max_seconds", "top"],
        ),
        (
            "tolerance_monte_carlo",
            [
                "trials",
                "seed",
                "sigma",
                "thresholds",
                "compensator",
                "max_seconds",
                "include_trials",
            ],
        ),
    ],
)
def test_operands_is_required_and_tolerances_is_not(tmp_path, tool, arguments):
    parameters = list(inspect.signature(getattr(DesignSession, tool)).parameters)
    head = ["self", "handle", "operands", "tolerances", "table", "table_surfaces"]
    assert parameters == head + arguments
    (listed,) = [
        t
        for t in asyncio.run(create_server(tmp_path).list_tools())
        if t.name == tool
    ]
    assert sorted(listed.input_schema["required"]) == ["handle", "operands"]
    assert {"tolerances", "table", "table_surfaces"} <= set(
        listed.input_schema["properties"]
    )
