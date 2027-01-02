"""``tolerance_sensitivity`` and ``tolerance_monte_carlo``.

The mutations these catch: sensitivity rows mis-mapped or the RSS not Optiland's; a seed
ignored, so two seeds agree; ``sigma`` ignored or hard-coded to 3; the complete-run path
diverging from the NumPy-from-rows path the stopped run takes; a cancel or a deadline
not honoured, a pre-cancelled token still running, and a stopped run losing its rows; no
deep copy, so the session's lens changes or the Tolerancing is built on it; a refusal
missing or an Optiland ``IndexError`` leaking; a yield that ORs its thresholds, counts a
skipped threshold, or ignores them; the compensator column lost or reported under
``"none"``; a non-finite value reaching the JSON; an Optiland failure leaving uncoded;
the watch link not armed during the run or left armed after it; a row key not forwarded
to Optiland; and the server's registration, annotations and text.

The refocus: Optiland's quick-focus solve used again, raw moments without the centroid,
the z shift returned for the distance, the last position remembered or none put back,
the intensities or the finiteness checks dropped, no floor on the slope variance, or no
folded-system refusal. The wavefront operand: a hexapolar pattern, or tilt kept.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import optiland.backend as be

pytest.importorskip("mcp")

from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402
from optiland import operand_registry  # noqa: E402
from optiland.distribution import (  # noqa: E402
    GaussianQuadrature,
    SobolDistribution,
)
from optiland.optic import Optic  # noqa: E402
from optiland.paraxial_path import UnsupportedParaxialGeometryError  # noqa: E402
from optiland.samples.objectives import CookeTriplet, DoubleGauss  # noqa: E402
from optiland.tolerancing import Tolerancing, TruncatedNormal  # noqa: E402
from optiland.tolerancing.monte_carlo import MonteCarlo  # noqa: E402
from optiland.tolerancing.sensitivity_analysis import SensitivityAnalysis  # noqa: E402
from optivibe_optiland.design import numpy_backend, tolerance  # noqa: E402
from optivibe_optiland.server import create_server  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

import optivibe_optiland.session as sess  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

TOLS = [
    {"type": "radius", "surface": 1, "limit": 0.05},
    {"type": "thickness", "surface": 1, "limit": 0.02},
]
WF = {"type": "rms_wavefront", "Hx": 0, "Hy": 0}
SPOT = {"type": "rms_spot_size", "Hx": 0, "Hy": 1}


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


def _scalar(value):
    return float(np.ravel(be.to_numpy(value))[0])


def _shape(lens):
    return json.dumps(lens.to_dict(), sort_keys=True, default=str)


def _dumps(result):
    return json.dumps(result, allow_nan=False)


def _mc(session, handle, **kwargs):
    kwargs.setdefault("tolerances", TOLS)
    kwargs.setdefault("operands", [WF])
    kwargs.setdefault("trials", 20)
    kwargs.setdefault("seed", 3)
    return session.tolerance_monte_carlo(handle, **kwargs)


def _sens(session, handle, **kwargs):
    kwargs.setdefault("tolerances", TOLS)
    kwargs.setdefault("operands", [WF])
    return session.tolerance_sensitivity(handle, **kwargs)


def _without_time(result):
    return {k: v for k, v in result.items() if k != "run_time_s"}


def _even_pattern():
    """The fixed pattern of a spot operand: 1024 Sobol points, seed 0."""
    pattern = SobolDistribution(seed=0)
    pattern.generate_points(1024)
    return pattern


def _direct(lens, operand_rows, sigma=None):
    """Optiland's own Tolerancing, built by hand, for the tool to be compared with."""
    optic = copy.deepcopy(lens)
    tol = Tolerancing(optic)
    for row in operand_rows:
        data = {
            "optic": optic,
            "Hx": row["Hx"],
            "Hy": row["Hy"],
            "wavelength": optic.primary_wavelength,
            "num_rays": 6,
        }
        if row["type"] == "rms_spot_size":
            data["num_rays"] = 1024
            data["distribution"] = _even_pattern()
            data["surface_number"] = -1
        else:
            data["distribution"] = "gaussian_quad"
            data["remove_tilt"] = True
        tol.add_operand(row["type"], data)
    extra = {} if sigma is None else {"distribution": TruncatedNormal(sigma)}
    tol.add_tolerance("radius", 0.05, surface_number=1, **extra)
    tol.add_tolerance("thickness", 0.02, surface_number=1, **extra)
    tol.quick_focus = tolerance.RefocusCompensator(optic)
    return tol


def _code(info) -> str:
    return str(info.value).split("]")[0].lstrip("[")


class _CountToken:
    """A cancel token that reads cancelled once it has been looked at ``after`` times."""

    def __init__(self, after: int = 0):
        self.reads = 0
        self.after = after

    @property
    def cancelled(self) -> bool:
        self.reads += 1
        return self.reads > self.after


def _use_token(monkeypatch, token):
    monkeypatch.setattr(sess, "_new_cancel_token", lambda: token)


# --- sensitivity against Optiland ---------------------------------------------


def test_sensitivity_rows_and_rss_equal_optiland_run_directly(session, cooke):
    result = _sens(session, cooke)
    tol = _direct(session._get(cooke), [WF])
    analysis = SensitivityAnalysis(tol)
    analysis.run()
    frame = analysis.get_results()
    rss = analysis.rss_estimate()
    assert result["operands"] == analysis.operand_names
    assert result["stop_reason"] == "done"
    assert result["compensator"] == "quick_focus"
    assert len(result["rows"]) == 4
    for row, (_, ref) in zip(result["rows"], frame.iterrows(), strict=True):
        assert row["perturbation"] == ref["perturbation_type"]
        assert row["value"] == pytest.approx(ref["perturbation_value"])
        assert row["results"] == [pytest.approx(ref[analysis.operand_names[0]])]
    assert [r["perturbation"] for r in result["rows"]] == [
        "Radius S1",
        "Radius S1",
        "Thickness S1",
        "Thickness S1",
    ]
    (entry,) = result["rss"]
    assert entry["operand"] == analysis.operand_names[0]
    assert entry["rss_change"] == pytest.approx(rss["rss_change"].iloc[0])
    assert entry["estimate"] == pytest.approx(rss["estimate"].iloc[0])
    assert result["nominal"] == [pytest.approx(rss["nominal"].iloc[0])]
    _dumps(result)


# --- seed ------------------------------------------------------------------------


def test_monte_carlo_equals_optiland_on_the_same_seed(session, cooke):
    result = _mc(session, cooke, include_trials=True)
    tol = _direct(session._get(cooke), [WF], sigma=3)
    mc = MonteCarlo(tol)
    mc.run(20, seed=3)
    frame = mc.get_results()
    label = mc.operand_names[0]
    values = frame[label].to_numpy(dtype=float)
    (stat,) = result["stats"]
    assert stat["mean"] == pytest.approx(values.mean())
    assert stat["std"] == pytest.approx(values.std())
    assert stat["min"] == pytest.approx(values.min())
    assert stat["max"] == pytest.approx(values.max())
    table = mc.percentiles((50, 90, 98))
    (pct,) = result["percentiles"]
    assert pct["operand"] == label
    assert [pct["p50"], pct["p90"], pct["p98"]] == [
        pytest.approx(v) for v in table[label].tolist()
    ]
    assert [t[label] for t in result["trials"]] == pytest.approx(values.tolist())
    assert result["trials_run"] == result["trials_requested"] == 20
    assert result["seed"] == 3 and result["sigma"] == 3
    assert result["operands"] == [label]
    assert [p["operand"] for p in result["percentiles"]] == result["operands"]
    _dumps(result)


def test_the_same_seed_repeats_and_another_seed_differs(session, cooke):
    first = _mc(session, cooke, seed=5, include_trials=True)
    again = _mc(session, cooke, seed=5, include_trials=True)
    other = _mc(session, cooke, seed=6, include_trials=True)
    assert _without_time(first) == _without_time(again)
    assert first["trials"] != other["trials"]  # mutation: the seed ignored


# --- sigma -------------------------------------------------------------------------


@pytest.mark.parametrize("sigma", [2, 3])
def test_sigma_reaches_the_distribution(session, cooke, monkeypatch, sigma):
    seen = []
    original = Tolerancing.add_tolerance

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("distribution"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Tolerancing, "add_tolerance", spy)
    _mc(session, cooke, sigma=sigma, trials=2)
    assert len(seen) == 2
    assert all(isinstance(d, TruncatedNormal) for d in seen)
    assert [d.num_sigma for d in seen] == [sigma, sigma]  # mutation: sigma ignored


def test_sigma_changes_the_draws(session, cooke):
    two = _mc(session, cooke, sigma=2, include_trials=True)
    three = _mc(session, cooke, sigma=3, include_trials=True)
    assert two["trials"] != three["trials"]


# --- complete path equals the NumPy-from-rows path ----------------------------------


def test_the_complete_run_equals_the_numpy_path_on_its_own_rows(session, cooke):
    result = _mc(
        session,
        cooke,
        operands=[WF, SPOT],
        trials=40,
        thresholds=[0.1, 0.0137],
        include_trials=True,
    )
    rows = result["trials"]
    labels = result["operands"]
    expected = tolerance._percentiles_numpy(rows, labels)
    for got, ref in zip(result["percentiles"], expected, strict=True):
        for key in ("p50", "p90", "p98"):
            assert got[key] == pytest.approx(ref[key])
    fraction = tolerance._yield_numpy(rows, labels, [0.1, 0.0137])
    assert result["yield"]["fraction"] == pytest.approx(fraction)
    assert result["yield"]["count"] == round(fraction * 40)


# --- cancel and deadline ------------------------------------------------------------


def test_cancel_after_five_trials_keeps_five_rows(session, cooke, monkeypatch):
    _use_token(monkeypatch, _CountToken(after=5))  # 1 read before the run, 1 per trial
    result = _mc(session, cooke, trials=50, include_trials=True, thresholds=[0.1])
    assert result["stop_reason"] == "cancelled"
    assert result["trials_run"] == 5 and result["trials_requested"] == 50
    assert len(result["trials"]) == 5
    label = result["operands"][0]
    values = np.array([t[label] for t in result["trials"]])
    assert result["stats"][0]["mean"] == pytest.approx(values.mean())
    assert result["percentiles"][0]["p50"] == pytest.approx(np.percentile(values, 50))
    assert result["yield"]["n"] == 5
    assert result["yield"]["count"] == int((values <= 0.1).sum())
    _dumps(result)


def test_the_deadline_stops_a_monte_carlo_run(session, cooke, monkeypatch):
    ticks = iter(0.3 * k for k in range(1000))
    monkeypatch.setattr(sess, "_ramp_clock", lambda: next(ticks))
    result = _mc(session, cooke, trials=50, max_seconds=1)
    assert result["stop_reason"] == "max_seconds"
    assert result["trials_run"] == 3  # readings 0.6, 0.9, then 1.2 >= 1.0
    assert result["run_time_s"] is not None
    _dumps(result)


def test_the_deadline_stops_a_sensitivity_run(session, cooke, monkeypatch):
    ticks = iter(0.4 * k for k in range(1000))
    monkeypatch.setattr(sess, "_ramp_clock", lambda: next(ticks))
    result = _sens(session, cooke, max_seconds=1)
    assert result["stop_reason"] == "max_seconds"
    assert len(result["rows"]) == 2
    assert result["rss"] is None and result["nominal"] is None


def test_a_cancelled_sensitivity_run_keeps_its_rows(session, cooke, monkeypatch):
    _use_token(monkeypatch, _CountToken(after=3))
    result = _sens(session, cooke)
    assert result["stop_reason"] == "cancelled"
    assert len(result["rows"]) == 3
    assert result["rss"] is None and result["nominal"] is None
    assert result["compensator"] == "quick_focus"
    _dumps(result)


def test_a_pre_cancelled_monte_carlo_runs_nothing(session, cooke, monkeypatch):
    _use_token(monkeypatch, _CountToken(after=0))
    ran = []
    original = MonteCarlo.run
    monkeypatch.setattr(
        MonteCarlo,
        "run",
        lambda self, *a, **k: ran.append(1) or original(self, *a, **k),
    )
    result = _mc(session, cooke, thresholds=[0.1], include_trials=True)
    assert ran == []
    assert result["stop_reason"] == "cancelled"
    assert result["trials_run"] == 0
    assert result["stats"] == [] and result["percentiles"] == []
    assert result["yield"] is None and result["compensator"] is None
    assert result["nan_trials"] == 0 and result["trials"] == []
    _dumps(result)


def test_a_pre_cancelled_sensitivity_runs_nothing(session, cooke, monkeypatch):
    _use_token(monkeypatch, _CountToken(after=0))
    ran = []
    original = SensitivityAnalysis.run
    monkeypatch.setattr(
        SensitivityAnalysis,
        "run",
        lambda self, *a, **k: ran.append(1) or original(self, *a, **k),
    )
    result = _sens(session, cooke)
    assert ran == []
    assert result["rows"] == [] and result["nominal"] is None and result["rss"] is None
    assert result["compensator"] == "quick_focus"
    assert result["stop_reason"] == "cancelled"
    _dumps(result)


# --- the session's lens is never the one tolerance ---------------------------------


def test_the_lens_is_unchanged_and_never_the_one_toleranced(
    session, cooke, monkeypatch
):
    lens = session._get(cooke)
    before = _shape(lens)
    built = []

    class Spy(Tolerancing):
        def __init__(self, optic, *args, **kwargs):
            built.append(optic)
            super().__init__(optic, *args, **kwargs)

    monkeypatch.setattr(tolerance, "Tolerancing", Spy)
    _sens(session, cooke)
    _mc(session, cooke)
    assert len(built) == 2
    assert all(optic is not lens for optic in built)  # mutation: no deepcopy
    assert session._get(cooke) is lens
    assert _shape(lens) == before


# --- refusals ------------------------------------------------------------------------


REFUSALS = [
    ("unknown_handle", {"handle": "lens-9"}),
    ("out_of_range", {"tolerances": []}),
    ("bad_input", {"tolerances": "radius"}),
    ("bad_input", {"tolerances": [5]}),
    ("out_of_range", {"operands": []}),
    ("bad_input", {"tolerances": [{"surface": 1, "limit": 1}]}),
    ("bad_input", {"tolerances": [{"type": 123, "surface": 1, "limit": 1}]}),
    ("bad_input", {"operands": [{"Hx": 0, "Hy": 0}]}),
    ("bad_input", {"operands": [{"type": 123, "Hx": 0, "Hy": 0}]}),
    ("unknown_name", {"tolerances": [{"type": "bogus", "surface": 1, "limit": 1}]}),
    ("unknown_name", {"operands": [{"type": "mtf", "Hx": 0, "Hy": 0}]}),
    (
        "bad_input",
        {"tolerances": [{"type": "radius", "surface": 1, "limit": 1, "x": 1}]},
    ),
    ("bad_input", {"operands": [{**WF, "extra": 1}]}),
    ("bad_input", {"tolerances": [{"type": "radius", "surface": 1}]}),
    ("bad_input", {"tolerances": [{"type": "radius", "surface": 1, "minus": -1}]}),
    (
        "bad_input",
        {"tolerances": [{"type": "radius", "surface": 1, "limit": 1, "plus": 1}]},
    ),
    ("out_of_range", {"tolerances": [{"type": "radius", "surface": 1, "limit": 0}]}),
    ("out_of_range", {"tolerances": [{"type": "radius", "surface": 1, "limit": -1}]}),
    (
        "out_of_range",
        {"tolerances": [{"type": "radius", "surface": 1, "limit": math.inf}]},
    ),
    (
        "out_of_range",
        {"tolerances": [{"type": "radius", "surface": 1, "limit": math.nan}]},
    ),
    ("bad_input", {"tolerances": [{"type": "radius", "surface": 1, "limit": True}]}),
    (
        "out_of_range",
        {"tolerances": [{"type": "radius", "surface": 1, "minus": 0.1, "plus": 0.1}]},
    ),
    (
        "out_of_range",
        {"tolerances": [{"type": "radius", "surface": 1, "minus": 0.2, "plus": 0.1}]},
    ),
    ("out_of_range", {"tolerances": [{"type": "radius", "surface": 99, "limit": 1}]}),
    ("out_of_range", {"tolerances": [{"type": "radius", "surface": -1, "limit": 1}]}),
    ("bad_input", {"tolerances": [{"type": "radius", "surface": True, "limit": 1}]}),
    ("bad_input", {"tolerances": [{"type": "radius", "surface": 1.5, "limit": 1}]}),
    ("bad_input", {"tolerances": [{"type": "radius", "limit": 1}]}),
    (
        "bad_input",
        {"tolerances": [{"type": "radius", "surface": 1, "first": 1, "limit": 1}]},
    ),
    ("bad_input", {"tolerances": [{"type": "element_tilt", "first": 1, "limit": 1}]}),
    (
        "bad_input",
        {
            "tolerances": [
                {
                    "type": "element_roll",
                    "surface": 1,
                    "first": 1,
                    "last": 2,
                    "limit": 1,
                }
            ]
        },
    ),
    (
        "out_of_range",
        {"tolerances": [{"type": "element_roll", "first": 3, "last": 2, "limit": 1}]},
    ),
    (
        "out_of_range",
        {"tolerances": [{"type": "element_roll", "first": 1, "last": 99, "limit": 1}]},
    ),
    ("bad_input", {"tolerances": [{"type": "surface_tilt", "surface": 1, "limit": 1}]}),
    (
        "unknown_name",
        {
            "tolerances": [
                {"type": "surface_tilt", "surface": 1, "axis": "z", "limit": 1}
            ]
        },
    ),
    (
        "bad_input",
        {"tolerances": [{"type": "radius", "surface": 1, "axis": "x", "limit": 1}]},
    ),
    (
        "bad_input",
        {
            "tolerances": [
                {"type": "element_roll", "first": 1, "last": 2, "axis": "x", "limit": 1}
            ]
        },
    ),
    (
        "bad_input",
        {"tolerances": [{"type": "radius", "surface": 1, "pivot": 1, "limit": 1}]},
    ),
    (
        "bad_input",
        {
            "tolerances": [
                {
                    "type": "element_roll",
                    "first": 1,
                    "last": 2,
                    "pivot": True,
                    "limit": 1,
                }
            ]
        },
    ),
    ("out_of_range", {"operands": [{**WF, "Hx": 1.5}]}),
    ("out_of_range", {"operands": [{**WF, "Hy": -2}]}),
    ("bad_input", {"operands": [{"type": "rms_wavefront", "Hy": 0}]}),
    ("bad_input", {"operands": [{**WF, "Hx": True}]}),
    ("out_of_range", {"operands": [{**WF, "num_rays": 2}]}),
    ("out_of_range", {"operands": [{**WF, "num_rays": 33}]}),
    ("bad_input", {"operands": [{**WF, "num_rays": 6.0}]}),
    ("out_of_range", {"operands": [{**WF, "wavelength": 0}]}),
    ("unknown_name", {"compensator": "thickness"}),
    ("bad_input", {"compensator": 123}),
    ("bad_input", {"compensator": True}),
    (
        "bad_input",
        {"tolerances": [{"type": "surface_tilt", "surface": 1, "axis": 1, "limit": 1}]},
    ),
    (
        "bad_input",
        {
            "tolerances": [
                {
                    "type": "element_decenter",
                    "first": 1,
                    "last": 2,
                    "axis": "x",
                    "pivot": 0.5,
                    "limit": 0.1,
                }
            ]
        },
    ),
    ("out_of_range", {"max_seconds": 0}),
    ("out_of_range", {"max_seconds": math.nan}),
    ("bad_input", {"max_seconds": True}),
]
MC_ONLY = [
    ("out_of_range", {"trials": 0}),
    ("out_of_range", {"trials": 2001}),
    ("bad_input", {"trials": True}),
    ("bad_input", {"trials": 5.0}),
    ("out_of_range", {"seed": -1}),
    ("bad_input", {"seed": True}),
    ("bad_input", {"seed": 1.5}),
    ("out_of_range", {"sigma": 1}),
    ("out_of_range", {"sigma": 4}),
    ("bad_input", {"sigma": True}),
    ("bad_input", {"thresholds": [0.1, 0.2]}),
    ("bad_input", {"thresholds": 0.1}),
    ("out_of_range", {"thresholds": [math.nan]}),
    ("out_of_range", {"thresholds": [math.inf]}),
    ("bad_input", {"thresholds": [True]}),
    ("bad_input", {"include_trials": 1}),
    ("out_of_range", {"max_seconds": 601}),
    ("out_of_range", {"tolerances": [TOLS[0]] * 201}),
    ("out_of_range", {"operands": [WF] * 21}),
]
SENS_ONLY = [
    ("out_of_range", {"max_seconds": 301}),
    ("out_of_range", {"tolerances": [TOLS[0]] * 201}),
    ("out_of_range", {"operands": [WF] * 7}),
]


@pytest.mark.parametrize(("code", "change"), REFUSALS + SENS_ONLY)
def test_sensitivity_refusals(session, cooke, code, change):
    kwargs = {"handle": cooke, "tolerances": TOLS, "operands": [WF], **change}
    with pytest.raises(ValueError) as info:
        session.tolerance_sensitivity(**kwargs)
    assert _code(info) == code, str(info.value)
    assert "Fix:" in str(info.value)


@pytest.mark.parametrize(("code", "change"), REFUSALS + MC_ONLY)
def test_monte_carlo_refusals(session, cooke, code, change):
    kwargs = {"handle": cooke, "tolerances": TOLS, "operands": [WF], **change}
    with pytest.raises(ValueError) as info:
        session.tolerance_monte_carlo(**kwargs)
    assert _code(info) == code, str(info.value)


def test_the_limits_that_are_allowed_are_allowed(session, cooke):
    many = [{"type": "radius", "surface": s, "limit": 0.01} for s in range(1, 7)]
    assert len(_sens(session, cooke, tolerances=many, operands=[WF] * 6)["rows"]) == 12
    # two radius errors of one surface are refused by a Monte Carlo
    gaps = [{"type": "thickness", "surface": s, "limit": 0.01} for s in range(1, 7)]
    result = _mc(session, cooke, tolerances=many + gaps, trials=1, operands=[WF] * 2)
    assert result["trials_run"] == 1


def test_a_lens_with_no_stop_is_refused(session):
    handle = session.new_lens()["handle"]
    for call in (_sens, _mc):
        with pytest.raises(ValueError) as info:
            call(session, handle)
        assert _code(info) == "no_stop"


def test_a_refused_call_changes_nothing(session, cooke):
    before = _shape(session._get(cooke))
    with pytest.raises(ValueError):
        _mc(session, cooke, trials=0)
    assert _shape(session._get(cooke)) == before


def test_an_optiland_failure_is_optic_refused(session, cooke, monkeypatch):
    calls = []
    original = operand_registry.get("rms_wavefront")

    def boom(**kwargs):
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("no rays")
        return original(**kwargs)

    monkeypatch.setitem(operand_registry._registry, "rms_wavefront", boom)
    for call in (_sens, _mc):
        calls.clear()
        with pytest.raises(ValueError) as info:
            call(session, cooke)
        assert _code(info) == "optic_refused"
        assert "RuntimeError: no rays" in str(info.value)
        assert "verify_lens" in str(info.value)


def test_a_surface_optiland_cannot_toleranc_is_optic_refused_not_a_bare_error(
    session, cooke
):
    # the object surface is in range, so Optiland, not the tool, refuses it
    rows = [{"type": "radius", "surface": 0, "limit": 0.1}]
    with pytest.raises(ValueError) as info:
        _sens(session, cooke, tolerances=rows)
    assert _code(info) == "optic_refused"


# --- yield -------------------------------------------------------------------------


def test_yield_counts_match_optiland(session, cooke):
    probe = _mc(session, cooke, trials=30, include_trials=True)
    label = probe["operands"][0]
    values = np.array([t[label] for t in probe["trials"]])
    limit = float(np.median(values))
    result = _mc(session, cooke, trials=30, thresholds=[limit])
    tol = _direct(session._get(cooke), [WF], sigma=3)
    mc = MonteCarlo(tol)
    mc.run(30, seed=3)
    fraction = mc.yield_fraction({0: ("<=", limit)})
    assert result["yield"] == {
        "thresholds": [limit],
        "count": round(fraction * 30),
        "n": 30,
        "fraction": pytest.approx(fraction),
    }
    assert 0 < result["yield"]["count"] < 30


def test_yield_needs_every_given_threshold_and_skips_none(session, cooke):
    base = {"operands": [WF, SPOT], "trials": 60, "include_trials": True}
    probe = _mc(session, cooke, **base)
    first, second = probe["operands"]
    one = np.array([t[first] for t in probe["trials"]])
    two = np.array([t[second] for t in probe["trials"]])
    t1, t2 = float(np.median(one)), float(np.median(two))
    both = _mc(session, cooke, **base, thresholds=[t1, t2])["yield"]
    only1 = _mc(session, cooke, **base, thresholds=[t1, None])["yield"]
    only2 = _mc(session, cooke, **base, thresholds=[None, t2])["yield"]
    assert only1["count"] == int((one <= t1).sum())
    assert only2["count"] == int((two <= t2).sum())
    assert both["count"] == int(((one <= t1) & (two <= t2)).sum())
    # mutation: OR semantics, or a skipped threshold treated as a limit
    assert both["count"] < min(only1["count"], only2["count"])
    assert both["thresholds"] == [t1, t2] and only1["thresholds"] == [t1, None]
    none = _mc(session, cooke, **base, thresholds=[None, None])
    assert none["yield"] is None
    assert _mc(session, cooke, trials=2)["yield"] is None


def _nan_on_call(monkeypatch, bad, calls_at):
    """Make the operand return ``bad`` on the given call numbers (1 is the nominal)."""
    calls = []

    def wrap(original):
        def metric(**kwargs):
            calls.append(1)
            return bad if len(calls) in calls_at else original(**kwargs)

        return metric

    _patch_operand(monkeypatch, wrap)
    return calls


def test_a_stopped_run_yield_fails_nan_and_counts_what_ran(session, cooke, monkeypatch):
    _use_token(monkeypatch, _CountToken(after=4))
    _nan_on_call(monkeypatch, float("nan"), {3})
    result = _mc(
        session,
        cooke,
        compensator="none",
        thresholds=[1e9],
        trials=30,
        include_trials=True,
    )
    assert result["stop_reason"] == "cancelled"
    assert result["yield"] == {
        "thresholds": [1e9],
        "count": 3,
        "n": 4,
        "fraction": 0.75,
    }
    assert result["nan_trials"] == 1
    label = result["operands"][0]
    values = np.array(
        [np.nan if t[label] is None else t[label] for t in result["trials"]]
    )
    assert np.isnan(values).sum() == 1
    (pct,) = result["percentiles"]
    assert [pct["p50"], pct["p90"], pct["p98"]] == [
        pytest.approx(v) for v in np.nanpercentile(values, [50, 90, 98])
    ]
    _dumps(result)


def test_a_stopped_run_with_an_all_nan_operand_gives_null_numbers(
    session, cooke, monkeypatch
):
    _use_token(monkeypatch, _CountToken(after=3))
    calls = []

    def wrap(original):
        def metric(**kwargs):
            calls.append(1)
            return original(**kwargs) if len(calls) == 1 else float("nan")

        return metric

    _patch_operand(monkeypatch, wrap)
    result = _mc(session, cooke, compensator="none", trials=30, thresholds=[1.0])
    assert result["stop_reason"] == "cancelled" and result["trials_run"] == 3
    assert result["nan_trials"] == 3
    assert result["percentiles"] == [
        {"operand": "0: rms wavefront", "p50": None, "p90": None, "p98": None}
    ]
    assert result["yield"]["count"] == 0 and result["yield"]["n"] == 3
    _dumps(result)


def test_a_stopped_run_yield_skips_a_none_threshold(session, cooke, monkeypatch):
    base = {"operands": [WF, SPOT], "include_trials": True}
    probe = _mc(session, cooke, trials=20, **base)
    first = probe["operands"][0]
    values = np.array([t[first] for t in probe["trials"]])
    limit = float(np.median(values))
    _use_token(monkeypatch, _CountToken(after=20))
    result = _mc(session, cooke, trials=30, thresholds=[limit, None], **base)
    assert result["stop_reason"] == "cancelled"
    assert result["trials"] == probe["trials"]
    count = int((values <= limit).sum())
    assert 0 < count < 20
    assert result["yield"] == {
        "thresholds": [limit, None],
        "count": count,
        "n": 20,
        "fraction": pytest.approx(count / 20),
    }
    _dumps(result)


@pytest.mark.parametrize("bad", [float("inf"), float("-inf")])
def test_infinite_values_are_summarised_like_nan_on_both_paths(
    session, cooke, monkeypatch, bad
):
    # trial 3 of 5 is infinite; the same 5 rows come from a complete run and
    # from a run stopped after 5 trials
    def run(stopped):
        calls = []

        def wrap(original):
            def metric(**kwargs):
                calls.append(1)
                return bad if len(calls) == 3 else original(**kwargs)

            return metric

        with monkeypatch.context() as patch:  # each run has its own patch
            if stopped:
                _use_token(patch, _CountToken(after=5))
            _patch_operand(patch, wrap)
            return _mc(
                session,
                cooke,
                compensator="none",
                trials=50 if stopped else 5,
                include_trials=True,
                thresholds=[1e9],
            )

    complete, stopped = run(False), run(True)
    assert complete["stop_reason"] == "done" and stopped["stop_reason"] == "cancelled"
    assert complete["trials"] == stopped["trials"]
    label = complete["operands"][0]
    finite = np.array([t[label] for t in complete["trials"] if t[label] is not None])
    assert len(finite) == 4
    for result in (complete, stopped):
        assert result["nan_trials"] == 1
        assert result["yield"]["count"] == 4  # an infinite trial never passes
        assert result["yield"]["n"] == 5
        (pct,) = result["percentiles"]
        assert [pct["p50"], pct["p90"], pct["p98"]] == [
            pytest.approx(v) for v in np.percentile(finite, [50, 90, 98])
        ]
        assert result["stats"][0]["max"] == pytest.approx(finite.max())
        assert result["stats"][0]["min"] == pytest.approx(finite.min())
        _dumps(result)
    assert complete["percentiles"] == stopped["percentiles"]
    assert complete["yield"] == stopped["yield"]


# --- the compensator ------------------------------------------------------------------


def test_the_quick_focus_column_is_reported(session, cooke):
    result = _mc(session, cooke, include_trials=True)
    block = result["compensator"]
    assert block["column"] == "quick_focus: image distance"
    column = np.array([t[block["column"]] for t in result["trials"]])
    assert block["min"] == pytest.approx(column.min())
    assert block["max"] == pytest.approx(column.max())
    assert block["mean"] == pytest.approx(column.mean())
    assert block["min"] < block["max"]
    assert result["operands"] and block["column"] not in result["operands"]
    assert all(
        label in result["operands"] for label in [p["operand"] for p in result["stats"]]
    )


def test_compensator_none_reports_none(session, cooke):
    result = _mc(session, cooke, compensator="none", include_trials=True, trials=3)
    assert result["compensator"] is None
    assert all("quick_focus" not in key for t in result["trials"] for key in t)
    sens = _sens(session, cooke, compensator="none")
    assert sens["compensator"] == "none"
    focused = _sens(session, cooke)
    assert sens["rows"] != focused["rows"]


# --- nothing non-finite reaches the JSON ----------------------------------------------


def _patch_operand(monkeypatch, fn):
    original = operand_registry.get("rms_wavefront")
    monkeypatch.setitem(operand_registry._registry, "rms_wavefront", fn(original))


def test_a_nan_trial_is_null_and_counted(session, cooke, monkeypatch):
    calls = []

    def wrap(original):
        def metric(**kwargs):
            calls.append(1)
            return float("nan") if len(calls) == 3 else original(**kwargs)

        return metric

    _patch_operand(monkeypatch, wrap)
    result = _mc(
        session,
        cooke,
        compensator="none",
        trials=5,
        include_trials=True,
        thresholds=[1e9],
    )
    assert result["nan_trials"] == 1
    assert [t["0: rms wavefront"] for t in result["trials"]].count(None) == 1
    assert result["stats"][0]["mean"] is not None
    assert result["yield"]["count"] == 4 and result["yield"]["n"] == 5
    _dumps(result)


def test_an_all_nan_operand_gives_null_numbers(session, cooke, monkeypatch):
    calls = []

    def wrap(original):
        def metric(**kwargs):
            calls.append(1)
            return original(**kwargs) if len(calls) == 1 else float("nan")

        return metric

    _patch_operand(monkeypatch, wrap)
    result = _mc(session, cooke, compensator="none", trials=4, thresholds=[1.0])
    assert result["nan_trials"] == 4
    assert result["stats"] == [
        {
            "operand": "0: rms wavefront",
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
        }
    ]
    assert result["percentiles"] == [
        {"operand": "0: rms wavefront", "p50": None, "p90": None, "p98": None}
    ]
    assert result["yield"]["count"] == 0
    _dumps(result)


def test_plus_inf_is_null(session, cooke, monkeypatch):
    calls = []

    def wrap(original):
        def metric(**kwargs):
            calls.append(1)
            return float("inf") if len(calls) == 3 else original(**kwargs)

        return metric

    _patch_operand(monkeypatch, wrap)
    result = _mc(session, cooke, compensator="none", trials=5, include_trials=True)
    assert result["nan_trials"] == 1
    assert [t["0: rms wavefront"] for t in result["trials"]].count(None) == 1
    assert all(
        result["percentiles"][0][key] is not None for key in ("p50", "p90", "p98")
    )
    _dumps(result)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_quick_focus_value_is_left_out_of_the_compensator_stats(
    session, cooke, monkeypatch, bad
):
    original = tolerance.RefocusCompensator.apply
    calls = []

    def apply(self):
        calls.append(1)
        out = original(self)
        return {self.label: bad} if len(calls) == 3 else out

    monkeypatch.setattr(tolerance.RefocusCompensator, "apply", apply)
    result = _mc(session, cooke, trials=5, include_trials=True)
    block = result["compensator"]
    column = [t[block["column"]] for t in result["trials"]]
    assert column.count(None) == 1
    finite = np.array([v for v in column if v is not None])
    assert block["min"] == pytest.approx(finite.min())
    assert block["max"] == pytest.approx(finite.max())
    assert block["mean"] == pytest.approx(finite.mean())
    _dumps(result)


def test_an_all_non_finite_quick_focus_column_gives_null_stats(
    session, cooke, monkeypatch
):
    monkeypatch.setattr(
        tolerance.RefocusCompensator,
        "apply",
        lambda self: {self.label: float("-inf")},
    )
    result = _mc(session, cooke, trials=3)
    assert result["compensator"] == {
        "column": "quick_focus: image distance",
        "min": None,
        "max": None,
        "mean": None,
    }
    _dumps(result)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_non_finite_sensitivity_value_is_null(session, cooke, monkeypatch, bad):
    calls = []

    def wrap(original):
        def metric(**kwargs):
            calls.append(1)
            return bad if len(calls) in (3, 4) else original(**kwargs)

        return metric

    _patch_operand(monkeypatch, wrap)
    result = _sens(session, cooke, compensator="none")
    results = [row["results"][0] for row in result["rows"]]
    assert results.count(None) == 2
    assert result["rss"][0]["rss_change"] is None
    assert result["rss"][0]["estimate"] is None
    _dumps(result)


# --- the watch link -------------------------------------------------------------------


def _watched(session, monkeypatch, name, fails=False):
    log = []
    monkeypatch.setattr(
        session,
        "_watch_run",
        lambda tool, state, reason: log.append(
            (tool, state, reason, session._watch.is_active())
        ),
    )
    original = getattr(tolerance, name)

    def spy(*args, **kwargs):
        log.append(("inside", session._watch.is_active()))
        if fails:
            raise RuntimeError("boom")
        return original(*args, **kwargs)

    monkeypatch.setattr(tolerance, name, spy)
    return log


@pytest.mark.parametrize(
    ("tool", "runner", "call"),
    [
        ("tolerance_sensitivity", "run_sensitivity", _sens),
        ("tolerance_monte_carlo", "run_monte_carlo", _mc),
    ],
)
def test_the_link_is_armed_during_the_run_and_disarmed_after(
    session, cooke, monkeypatch, tool, runner, call
):
    log = _watched(session, monkeypatch, runner)
    call(session, cooke)
    assert log == [
        (tool, "start", None, True),
        ("inside", True),
        (tool, "end", "done", False),
    ]
    assert not session._watch.is_active()


def test_a_failed_run_still_closes_the_run_and_disarms(session, cooke, monkeypatch):
    log = _watched(session, monkeypatch, "run_monte_carlo", fails=True)
    with pytest.raises(ValueError) as info:
        _mc(session, cooke)
    assert _code(info) == "optic_refused"
    assert log[-1] == ("tolerance_monte_carlo", "end", None, False)
    assert not session._watch.is_active()


def test_a_failed_copy_sends_no_run_to_the_viewer(session, cooke, monkeypatch):
    log = _watched(session, monkeypatch, "run_monte_carlo")

    def refuse_copy(_):
        raise RuntimeError("no copy")

    monkeypatch.setattr(sess.copy, "deepcopy", refuse_copy)
    for call in (_sens, _mc):
        with pytest.raises(ValueError) as info:
            call(session, cooke)
        assert _code(info) == "optic_refused"
    assert log == []  # the copy is made before the link is armed
    assert not session._watch.is_active()


def test_a_stop_on_the_link_cancels_the_run(session, cooke, monkeypatch):
    calls = []

    def wrap(original):
        def metric(**kwargs):
            calls.append(1)
            if len(calls) == 6:
                session._watch.cancel_run()  # what the viewer's STOP does
            return original(**kwargs)

        return metric

    _patch_operand(monkeypatch, wrap)
    result = _mc(session, cooke, compensator="none", trials=50)
    assert result["stop_reason"] == "cancelled"
    assert 0 < result["trials_run"] < 50


# --- keys reach Optiland --------------------------------------------------------------


def _record_tolerances(monkeypatch):
    seen = []
    original = Tolerancing.add_tolerance

    def spy(self, tolerance_type, *args, **kwargs):
        seen.append((tolerance_type, args, kwargs))
        return original(self, tolerance_type, *args, **kwargs)

    monkeypatch.setattr(Tolerancing, "add_tolerance", spy)
    return seen


def test_asymmetric_limits_are_forwarded(session, cooke, monkeypatch):
    seen = _record_tolerances(monkeypatch)
    rows = [{"type": "radius", "surface": 2, "minus": -0.01, "plus": 0.03}]
    _sens(session, cooke, tolerances=rows)
    ((kind, args, kwargs),) = seen
    assert kind == "radius" and args == ()
    assert (kwargs["minus"], kwargs["plus"], kwargs["surface_number"]) == (
        -0.01,
        0.03,
        2,
    )
    assert "limit" not in kwargs


def test_element_axis_pivot_first_last_are_forwarded(session, cooke, monkeypatch):
    seen = _record_tolerances(monkeypatch)
    rows = [
        {
            "type": "element_tilt",
            "first": 1,
            "last": 2,
            "axis": "y",
            "pivot": 0.5,
            "limit": 0.1,
        },
        {"type": "surface_decenter", "surface": 3, "axis": "x", "limit": 0.01},
    ]
    result = _sens(session, cooke, tolerances=rows)
    assert len(result["rows"]) == 4
    assert seen[0][2]["first"] == 1 and seen[0][2]["last"] == 2
    assert seen[0][2]["axis"] == "y" and seen[0][2]["pivot"] == 0.5
    assert seen[0][2]["limit"] == 0.1
    assert seen[1][2]["axis"] == "x" and seen[1][2]["surface_number"] == 3
    labels = {r["perturbation"] for r in result["rows"]}
    assert labels == {"Element Tilt Y S1-2", "Decenter X S3"}


def test_the_operand_input_reaches_optiland(session, cooke, monkeypatch):
    seen = []
    original = Tolerancing.add_operand

    def spy(self, operand_type, input_data=None, *args, **kwargs):
        seen.append((operand_type, dict(input_data)))
        return original(self, operand_type, input_data, *args, **kwargs)

    monkeypatch.setattr(Tolerancing, "add_operand", spy)
    lens = session._get(cooke)
    _mc(
        session,
        cooke,
        trials=1,
        operands=[
            {**WF, "Hx": 0.5, "num_rays": 8, "wavelength": 0.6},
            SPOT,
        ],
    )
    (kind0, data0), (kind1, data1) = seen
    assert kind0 == "rms_wavefront" and kind1 == "rms_spot_size"
    assert data0["Hx"] == 0.5 and data0["Hy"] == 0
    assert data0["num_rays"] == 8 and data0["wavelength"] == 0.6
    assert data0["distribution"] == "gaussian_quad" and "surface_number" not in data0
    assert data0["remove_tilt"] is True
    pattern = data1["distribution"]
    assert isinstance(pattern, SobolDistribution) and pattern.seed == 0
    np.testing.assert_array_equal(pattern.x, _even_pattern().x)
    np.testing.assert_array_equal(pattern.y, _even_pattern().y)
    assert "remove_tilt" not in data1
    assert data1["surface_number"] == -1  # mutation: spot size on a mid surface
    assert data1["num_rays"] == 1024
    assert data1["wavelength"] == _scalar(lens.primary_wavelength)
    assert data0["optic"] is not lens


def test_include_trials_adds_the_key_only_when_asked(session, cooke):
    assert "trials" not in _mc(session, cooke, trials=3)
    result = _mc(session, cooke, trials=3, include_trials=True)
    assert len(result["trials"]) == 3
    assert {"Radius S1", "Thickness S1", "0: rms wavefront"} <= set(result["trials"][0])
    _dumps(result)


# --- the server -----------------------------------------------------------------------


def test_the_server_lists_both_tools_read_only(tmp_path):
    tools = asyncio.run(create_server(tmp_path).list_tools())
    for name in ("tolerance_sensitivity", "tolerance_monte_carlo"):
        (tool,) = [t for t in tools if t.name == name]
        note = tool.annotations
        assert note.read_only_hint is True and note.open_world_hint is False
        assert tool.description == inspect.getdoc(getattr(DesignSession, name))
        assert "Next:" not in tool.description
    text = create_server(tmp_path).instructions
    assert "tolerance_sensitivity" in text and "tolerance_monte_carlo" in text


def test_a_call_over_mcp_returns_the_result_and_a_refusal_is_a_tool_error(tmp_path):
    server = create_server(tmp_path)
    asyncio.run(server.call_tool("load_lens", {"sample": "CookeTriplet"}))
    out = asyncio.run(
        server.call_tool(
            "tolerance_monte_carlo",
            {"handle": "lens-1", "tolerances": TOLS, "operands": [WF], "trials": 3},
        )
    )
    assert "trials_run" in str(out)
    with pytest.raises(ToolError) as info:
        asyncio.run(
            server.call_tool(
                "tolerance_sensitivity",
                {"handle": "lens-1", "tolerances": [], "operands": [WF]},
            )
        )
    assert "[out_of_range]" in str(info.value)


def test_the_module_runs_on_numpy_only_inside_the_session(session, cooke):
    be.set_backend("numpy")
    with numpy_backend():
        assert _mc(session, cooke, trials=1)["trials_run"] == 1


# --- the refocus ---------------------------------------------------------------

# (lens, a middle element, the last element), as first and last surface indices
_ELEMENTS = [
    (DoubleGauss, (3, 5)),
    (DoubleGauss, (10, 11)),
    (CookeTriplet, (3, 4)),
    (CookeTriplet, (5, 6)),
]


def _perturbed(lens_type, element, kind, value):
    """A lens with one element moved by one tolerance, left moved."""
    optic = lens_type()
    first, last = element
    moved = Tolerancing(optic).add_tolerance(
        kind, limit=1, first=first, last=last, axis="y"
    )
    moved.apply_value(value)
    return optic


def _image_z(optic, surface=-1):
    return _scalar(optic.surfaces[surface].geometry.cs.z)


def _axial_rays(optic):
    """x, y, weights, u and v of the on-axis bundle the refocus is defined on."""
    quadrature = GaussianQuadrature()
    quadrature.generate_points(12)
    rays = optic.trace(
        Hx=0,
        Hy=0,
        wavelength=_scalar(optic.primary_wavelength),
        distribution=quadrature,
    )
    x, y, i, l_cos, m_cos, n_cos = (
        np.asarray(be.to_numpy(a), dtype=float)
        for a in (rays.x, rays.y, rays.i, rays.L, rays.M, rays.N)
    )
    w = i * np.asarray(be.to_numpy(quadrature.weights), dtype=float)
    return x, y, w / w.sum(), l_cos / n_cos, m_cos / n_cos


def _rms_radius(optic):
    """RMS spot radius about the weighted centroid at the image."""
    x, y, w, _, _ = _axial_rays(optic)
    return float(np.sqrt(w @ ((x - w @ x) ** 2 + (y - w @ y) ** 2)))


def _brute_force_spot(optic):
    """The smallest RMS radius of a z scan of the image, +/- 0.5 mm, refined."""
    cs = optic.surfaces[-1].geometry.cs
    start = cs.z
    center, half = _image_z(optic), 0.5
    for level in range(4):
        positions = np.linspace(center - half, center + half, 101)
        spots = []
        for z in positions:
            cs.z = be.array(z)
            spots.append(_rms_radius(optic))
        best = int(np.argmin(spots))
        if level == 0:
            assert 0 < best < 100  # the minimum is inside the scan
        center, half = positions[best], 2 * (positions[1] - positions[0])
    cs.z = start
    return min(spots)


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("element_decenter", 0.0),
        ("element_decenter", 1e-6),
        ("element_decenter", 1e-2),
        ("element_tilt", 0.03),
    ],
)
@pytest.mark.parametrize(("lens_type", "element"), _ELEMENTS)
def test_the_refocus_reaches_the_best_of_a_z_scan(lens_type, element, kind, value):
    optic = _perturbed(lens_type, element, kind, value)
    best = _brute_force_spot(optic)
    refocus = tolerance.RefocusCompensator(optic)
    out = refocus.apply()
    assert _rms_radius(optic) <= best * 1.001
    assert out == {refocus.label: pytest.approx(_image_z(optic) - _image_z(optic, -2))}


@pytest.mark.parametrize(("lens_type", "element"), _ELEMENTS)
def test_the_refocus_is_about_the_centroid(lens_type, element):
    # 0.5 mm: large enough that moments about the axis miss the best focus
    optic = _perturbed(lens_type, element, "element_decenter", 0.5)
    best = _brute_force_spot(optic)
    cs = optic.surfaces[-1].geometry.cs
    start = cs.z
    x, y, w, u, v = _axial_rays(optic)
    raw_shift = -(w @ (x * u + y * v)) / (w @ (u * u + v * v))
    cs.z = be.array(_image_z(optic) + raw_shift)
    assert _rms_radius(optic) > best * 1.01  # the case tells the two apart
    cs.z = start
    tolerance.RefocusCompensator(optic).apply()
    assert _rms_radius(optic) <= best * 1.001


def test_a_small_decenter_changes_the_refocused_spot_continuously(session):
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    spot = {"type": "rms_spot_size", "Hx": 0, "Hy": 0}

    def run(limit, compensator):
        row = {
            "type": "element_decenter",
            "first": 10,
            "last": 11,
            "axis": "y",
            "limit": limit,
        }
        return _sens(
            session,
            handle,
            tolerances=[row],
            operands=[spot],
            compensator=compensator,
        )

    (nominal,) = run(1e-6, "quick_focus")["nominal"]
    for limit in (1e-6, 1e-3):
        focused = run(limit, "quick_focus")["rows"]
        unfocused = run(limit, "none")["rows"]
        assert len(focused) == 2
        for row, plain in zip(focused, unfocused, strict=True):
            assert row["results"][0] == pytest.approx(nominal, rel=0.01)
            assert row["results"][0] <= plain["results"][0]


def test_reset_returns_to_the_first_position():
    optic = CookeTriplet()
    cs = optic.surfaces[-1].geometry.cs
    start = _image_z(optic)
    refocus = tolerance.RefocusCompensator(optic)
    refocus.reset()  # without an apply
    assert _image_z(optic) == start
    refocus.apply()
    cs.z = be.array(start + 3.0)
    refocus.apply()
    refocus.reset()
    assert _image_z(optic) == start
    cs.z = be.array(start + 3.0)
    refocus.reset()  # already reset: the image stays
    assert _image_z(optic) == start + 3.0


def _assert_same(got, want):
    """Equal nested data, numbers within 1e-12."""
    if isinstance(want, dict):
        assert got.keys() == want.keys()
        for key in want:
            _assert_same(got[key], want[key])
    elif isinstance(want, list | tuple):
        for a, b in zip(got, want, strict=True):
            _assert_same(a, b)
    elif isinstance(want, float | np.ndarray):
        assert got == pytest.approx(want, rel=0, abs=1e-12, nan_ok=True)
    else:
        assert got == want


@pytest.mark.parametrize("stop", [False, True])
@pytest.mark.parametrize(
    "row",
    [
        # the last gap; Optiland's thickness reset leaves it one rounding off
        {"type": "thickness", "surface_number": 11, "limit": 0.02},
        # nothing but the refocus puts the image back here
        {"type": "radius", "surface_number": 1, "limit": 0.05},
    ],
    ids=["last gap", "radius"],
)
def test_a_direct_run_leaves_the_optic_as_it_was(row, stop):
    ops = [{"type": "rms_spot_size", "Hx": 0, "Hy": 0, "num_rays": 6}]
    optic = DoubleGauss()
    before = optic.to_dict()

    def limits():
        return {
            "cancel_token": _CountToken(after=1 if stop else 10**9),
            "deadline": 1.0,
            "clock": lambda: 0.0,
        }

    result = tolerance.run_sensitivity(optic, [row], ops, "quick_focus", **limits())
    assert len(result["rows"]) == (1 if stop else 2)
    _assert_same(optic.to_dict(), before)
    result = tolerance.run_monte_carlo(
        optic, [row], ops, 3, 1, 3, None, "quick_focus", False, **limits()
    )
    assert result["trials_run"] == (1 if stop else 3)
    _assert_same(optic.to_dict(), before)


# Three rays whose weighted best focus is 2/3 beyond the image: (x at the image,
# slope u = L/N, intensity). Unweighted, the shift would be zero.
_RAYS = [(0.0, 0.0, 1.0), (2.0, 1.0, 1.0), (4.0, 0.0, 2.0)]


def _stub_rays(optic, rows, *, extra=()):
    """Rays given as (x at the image, u, intensity), traced 2 before the image.

    ``extra`` rows are (x, L, N, intensity) and are appended as they stand.
    """
    plane = _image_z(optic) - 2.0
    full = [(x - 2.0 * u, 0.5 * u, 0.5, i) for x, u, i in rows] + list(extra)
    x, l_cos, n_cos, i = (np.array(column, dtype=float) for column in zip(*full))
    zero = np.zeros_like(x)
    return SimpleNamespace(
        x=x, y=zero, z=zero + plane, L=l_cos, M=zero, N=n_cos, i=i
    )


def _unit_weights(monkeypatch, rays):
    """Give the refocus a quadrature of unit weights, one per stubbed ray."""
    quadrature = SimpleNamespace(weights=np.ones(len(rays.x)))
    monkeypatch.setattr(tolerance, "pupil_quadrature", lambda: quadrature)
    return quadrature


def _apply_to(optic, rays, monkeypatch):
    """Run one apply on stubbed rays with every warning an error."""
    monkeypatch.setattr(optic, "trace", lambda **kwargs: rays)
    _unit_weights(monkeypatch, rays)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return tolerance.RefocusCompensator(optic).apply()


@pytest.mark.parametrize(
    "extra",
    [
        [],
        [(100.0, 5.0, 0.5, 0.0)],
        [(math.nan, 5.0, 0.5, 1.0)],
        [(100.0, math.nan, 0.5, 1.0)],
        [(100.0, 0.3, 0.0, 1.0)],
    ],
    ids=["none", "zero intensity", "nan x", "nan L", "N zero"],
)
def test_the_rays_are_weighted_and_a_bad_ray_is_left_out(monkeypatch, extra):
    optic = CookeTriplet()
    start = _image_z(optic)
    out = _apply_to(optic, _stub_rays(optic, _RAYS, extra=extra), monkeypatch)
    assert _image_z(optic) == pytest.approx(start + 2.0 / 3.0)
    assert out["quick_focus: image distance"] == pytest.approx(
        start + 2.0 / 3.0 - _image_z(optic, -2)
    )


@pytest.mark.parametrize(
    "rows",
    [
        [(0.0, 0.0, 0.0), (1.0, 1.0, 0.0)],
        [(0.0, 0.0, 1.0), (1.0, 1.0, 0.0)],
        [(0.0, 0.1, 1.0), (1.0, 0.1, 1.0)],
        [(0.0, 0.0, 1.0), (1.0, 1e-13, 1.0)],
    ],
    ids=["no usable ray", "one usable ray", "parallel", "nearly parallel"],
)
def test_no_usable_slope_leaves_the_image(monkeypatch, rows):
    optic = CookeTriplet()
    start = _image_z(optic)
    out = _apply_to(optic, _stub_rays(optic, rows), monkeypatch)
    assert math.isnan(out["quick_focus: image distance"])
    assert _image_z(optic) == start


def test_an_unfocusable_bundle_is_null_in_the_compensator_block(
    session, cooke, monkeypatch
):
    rays = _stub_rays(CookeTriplet(), [(0.0, 0.1, 1.0), (1.0, 0.1, 1.0)])
    original = Optic.trace
    quadrature = _unit_weights(monkeypatch, rays)

    def trace(self, *args, **kwargs):
        if kwargs.get("distribution") is quadrature:
            return rays
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Optic, "trace", trace)
    result = _mc(session, cooke, trials=2)
    assert result["compensator"] == {
        "column": "quick_focus: image distance",
        "min": None,
        "max": None,
        "mean": None,
    }
    _dumps(result)


def test_a_folded_system_is_refused_before_a_ray_is_traced(monkeypatch):
    optic = Optic()
    optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    optic.surfaces.add(index=1, radius=be.inf, thickness=20, is_stop=True)
    optic.surfaces.add(index=2, radius=-200, material="mirror", rx=be.pi / 4, z=20)
    optic.surfaces.add(index=3, rx=be.pi / 2, y=-50, z=20)
    start = _image_z(optic)
    traced = []
    rays = _stub_rays(optic, _RAYS)
    monkeypatch.setattr(optic, "trace", lambda **kwargs: traced.append(1) or rays)
    with pytest.raises(UnsupportedParaxialGeometryError):
        tolerance.RefocusCompensator(optic).apply()
    assert traced == []
    assert _image_z(optic) == start


def test_an_empty_system_cannot_be_refocused():
    optic = Optic()
    optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    optic.surfaces.add(index=1)
    with pytest.raises(ValueError):
        tolerance.RefocusCompensator(optic)


# --- the wavefront operand -----------------------------------------------------


@pytest.mark.parametrize("hy", [0.0, 0.7, 1.0])
@pytest.mark.parametrize("sample", ["DoubleGauss", "CookeTriplet"])
def test_the_nominal_wavefront_agrees_with_evaluate(session, sample, hy):
    handle = session.load_lens(sample=sample)["handle"]
    (row,) = session.evaluate(handle, ["rms_wfe_waves"], fields=[hy])["rows"]
    result = _sens(session, handle, operands=[{**WF, "Hy": hy}], compensator="none")
    assert result["nominal"] == [pytest.approx(row["value"], rel=0.05)]


def test_the_wavefront_has_tilt_removed(session):
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    lens = session._get(handle)
    moved = Tolerancing(lens).add_tolerance(
        "element_tilt", limit=1, first=10, last=11, axis="x"
    )
    moved.apply_value(1.0)

    def wavefront(remove_tilt):
        return _scalar(
            operand_registry.get("rms_wavefront")(
                optic=lens,
                Hx=0,
                Hy=0,
                num_rays=6,
                wavelength=lens.primary_wavelength,
                distribution="gaussian_quad",
                remove_tilt=remove_tilt,
            )
        )

    assert wavefront(False) > 1.1 * wavefront(True)  # tilt matters on this lens
    # a radius row: its reset leaves the tilted element exactly where it was
    result = _sens(session, handle, tolerances=TOLS[:1], compensator="none")
    assert result["nominal"] == [pytest.approx(wavefront(True))]


# --- a nested call, and thresholds that give no limit ------------------------


@pytest.mark.parametrize(
    ("runner", "call"), [("run_sensitivity", _sens), ("run_monte_carlo", _mc)]
)
def test_a_nested_call_sends_no_run_and_leaves_the_link_idle(
    session, cooke, monkeypatch, runner, call
):
    # mutation: the watching flag always True
    log = _watched(session, monkeypatch, runner)
    with session._exclusive():
        call(session, cooke)
    assert log == [("inside", False)]


def test_a_stopped_run_with_no_limit_given_has_no_yield(session, cooke, monkeypatch):
    # mutation: ``if given:`` of the stopped path read as ``thresholds is not None``
    _use_token(monkeypatch, _CountToken(after=3))
    result = _mc(
        session, cooke, operands=[WF, SPOT], trials=30, thresholds=[None, None]
    )
    assert result["stop_reason"] == "cancelled" and result["trials_run"] == 3
    assert result["yield"] is None
