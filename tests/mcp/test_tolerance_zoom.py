"""The tolerance tools take a zoom as one built lens.

Every tolerance acts with the same deviation at all positions, an operand row
stands on every position or on one, and each position is refocused by itself.
The lens is the three-group zoom of ``test_zoom`` with two moving gaps (after
surfaces 2 and 4) at three positions.

The mutations these catch are named at each test.
"""

from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mcp")

from optiland import operand_registry  # noqa: E402
from optiland.optimization import CancelToken  # noqa: E402
from optiland.raytrace.real_ray_tracer import RealRayTracer  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402
from optiland.tolerancing.multiconfig import MultiConfigTolerancing  # noqa: E402

import optivibe_optiland.session as sess  # noqa: E402
from optivibe_optiland.design import tolerance  # noqa: E402
from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.design.result import Check  # noqa: E402
from optivibe_optiland.design.zoom import position_lens  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_tolerance import _CountToken, _use_token  # noqa: E402
from test_zoom import (  # noqa: E402
    GAPS,
    NAMES,
    _base,
    _bytes,
    _positions,
    _put,
    _refused,
)

pytestmark = pytest.mark.usefixtures("numpy_entry")

_SKILL = Path(__file__).parents[2] / "skills" / "optiland-design" / "SKILL.md"
TOLS = [
    {"type": "radius", "surface": 1, "limit": 0.2},
    {"type": "thickness", "surface": 2, "limit": 0.05},  # a gap that moves
]
SPOT = {"type": "rms_spot_size", "Hx": 0, "Hy": 1}
WAVE = {"type": "rms_wavefront", "Hx": 0, "Hy": 1}
REFOCUS = (
    "zoom_refocus: each position is refocused by itself in every trial. A camera "
    "whose image plane stays put while zooming cannot do that and is usually worse: "
    'call again with compensator "none". Tell the user.'
)


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _zoom(session, gaps=GAPS, names=NAMES) -> str:
    handle = _put(session)
    session.set_zoom(handle, _positions(gaps, names))
    return handle


def _quick(session, gaps=GAPS) -> str:
    """A zoom with iterative aiming, whose sizes are traced once, not twice."""
    handle = _zoom(session, gaps)
    session._get(handle).ray_tracer.set_aiming("iterative")
    return handle


def _view(session, handle, index):
    return position_lens(session._get(handle), session._zooms[handle], index)


def _plain(session, handle, index) -> str:
    """The lens of one position as a plain lens of its own."""
    return session._store(_view(session, handle, index))["handle"]


def _answer(result):
    json.dumps(result, allow_nan=False)
    return result


def _sens(session, handle, operands=(SPOT,), **kwargs):
    kwargs.setdefault("tolerances", TOLS)
    return _answer(session.tolerance_sensitivity(handle, list(operands), **kwargs))


def _mc(session, handle, operands=(SPOT,), **kwargs):
    kwargs.setdefault("tolerances", TOLS)
    kwargs.setdefault("trials", 4)
    return _answer(session.tolerance_monte_carlo(handle, list(operands), **kwargs))


def _inverse(session, handle, operands=(SPOT,), **kwargs):
    kwargs.setdefault("tolerances", TOLS[:1])
    kwargs.setdefault("max_change", [0.002] * len(operands))
    return _answer(session.tolerance_inverse(handle, list(operands), **kwargs))


TOOLS = [_sens, _mc, _inverse]


def _log_watch(session, monkeypatch):
    log = []
    monkeypatch.setattr(
        session, "_watch_run", lambda tool, state, reason: log.append(state)
    )
    return log


def _patch_operand(monkeypatch, wrap, name="rms_spot_size"):
    original = operand_registry.get(name)
    monkeypatch.setitem(operand_registry._registry, name, wrap(original))


# --- one deviation at every position ---------------------------------------------


@pytest.mark.parametrize("compensator", ["quick_focus", "none"])
def test_every_position_reads_as_a_plain_run_on_its_own_lens(session, compensator):
    """Mutations: the deviation at position 0 only; an operand on the wrong one."""
    handle = _zoom(session)
    zoom = _sens(session, handle, compensator=compensator)
    for i in range(3):
        plain = _sens(session, _plain(session, handle, i), compensator=compensator)
        assert zoom["nominal"][i] == pytest.approx(plain["nominal"][0], abs=1e-9)
        for mine, theirs in zip(zoom["rows"], plain["rows"], strict=True):
            assert mine["perturbation"] == theirs["perturbation"]
            assert mine["results"][i] == pytest.approx(theirs["results"][0], abs=1e-9)
        assert zoom["rss"][i]["rss_change"] == pytest.approx(
            plain["rss"][0]["rss_change"], abs=1e-9
        )
    assert len(set(np.round(zoom["nominal"], 6))) == 3


# --- the spread and the labels -----------------------------------------------------


@pytest.mark.parametrize("call", TOOLS)
def test_the_rows_are_spread_in_the_order_sent(session, call):
    """Mutations: the source index lost; the order by position."""
    handle = _zoom(session)
    result = call(session, handle, operands=({**SPOT, "position": 2}, SPOT))
    assert result["positions"] == [2, 0, 1, 2]
    assert result["operands"] == [
        "0: rms spot size at tele",
        "1: rms spot size at wide",
        "1: rms spot size at mid",
        "1: rms spot size at tele",
    ]
    if call is _mc:
        nominal = [entry["mean"] for entry in result["stats"]]
        assert [e["operand"] for e in result["stats"]] == result["operands"]
        assert [e["operand"] for e in result["percentiles"]] == result["operands"]
    else:
        nominal = result["nominal"]
    assert nominal[0] == nominal[3] and len(set(nominal)) == 3
    assert list(result)[:3] == ["handle", "operands", "positions"]


def test_one_position_each_and_all_wavelengths_tell_apart(session):
    handle = _zoom(session)
    result = _sens(
        session,
        handle,
        operands=(
            {**SPOT, "position": 0},
            {**SPOT, "position": 1},
            {**WAVE, "wavelength": "all", "position": 1},
        ),
    )
    assert result["positions"] == [0, 1, 1]
    assert result["operands"] == [
        "0: rms spot size at wide",
        "1: rms spot size at mid",
        "2: rms wavefront all at mid",
    ]
    assert [e["operand"] for e in result["rss"]] == result["operands"]


def test_null_as_a_position_is_every_position(session):
    handle = _zoom(session)
    result = _sens(session, handle, operands=({**SPOT, "position": None},))
    assert result["positions"] == [0, 1, 2]


def test_six_operands_are_taken_and_seven_from_spreading_are_not(session):
    """Mutations: the limit on the rows sent only; the text."""
    handle = _zoom(session)
    six = _sens(session, handle, operands=(SPOT, WAVE))
    assert len(six["operands"]) == 6
    text = _refused(
        lambda: _sens(session, handle, operands=(SPOT, WAVE, {**SPOT, "position": 1})),
        "out_of_range",
    )
    assert (
        "3 rows on 3 positions are 7 operands; tolerance_sensitivity takes at most 6: "
        "give rows a position" in text
    )
    text = _refused(
        lambda: _sens(session, handle, operands=[{**SPOT, "position": 0}] * 7),
        "out_of_range",
    )
    assert "operands must hold from 1 to 6 entries, got 7." in text


def test_one_row_on_eight_positions_says_one_row(session):
    gaps = [(5.0 + 2 * i, 20.0 - 2 * i) for i in range(8)]
    handle = _zoom(session, gaps, [f"z{i}" for i in range(8)])
    text = _refused(lambda: _sens(session, handle), "out_of_range")
    assert "1 row on 8 positions are 8 operands" in text


@pytest.mark.parametrize(
    ("call", "tool"),
    [(_mc, "tolerance_monte_carlo"), (_inverse, "tolerance_inverse")],
)
def test_twenty_operands_bound_the_other_tools(session, call, tool):
    handle = _zoom(session)
    text = _refused(lambda: call(session, handle, operands=[SPOT] * 7), "out_of_range")
    assert f"7 rows on 3 positions are 21 operands; {tool} takes at most 20" in text


def test_a_position_that_is_no_position(session):
    handle = _zoom(session)
    for value, code in ((3, "out_of_range"), (-1, "out_of_range"), (True, "bad_input")):
        text = _refused(
            lambda value=value: _sens(
                session, handle, operands=({**SPOT, "position": value},)
            ),
            code,
        )
        assert "operands[0].position" in text
    plain = _put(session)
    for call in TOOLS:
        text = _refused(
            lambda call=call: call(session, plain, operands=({**SPOT, "position": 0},)),
            "bad_input",
        )
        assert "unknown keys ['position']" in text
        assert text.endswith("Fix: position is for a zoom")


# --- thresholds and max_change per row sent --------------------------------------


def test_a_threshold_holds_at_every_position_of_its_row(session):
    """Mutations: thresholds per operand taken; null not spread; position 0 counted."""
    handle = _zoom(session)
    kwargs = {"trials": 12, "include_trials": True}
    operands = (SPOT, {**WAVE, "position": 1})
    seen = _mc(session, handle, operands=operands, **kwargs)
    # only the middle position, the largest spot, comes near this limit
    limit = float(np.median([t["0: rms spot size at mid"] for t in seen["trials"]]))
    result = _mc(session, handle, operands=operands, thresholds=[limit, None], **kwargs)
    block = result["yield"]
    assert block["thresholds"] == [limit, limit, limit, None]
    good = [
        all(t[f"0: rms spot size at {name}"] <= limit for name in NAMES)
        for t in result["trials"]
    ]
    assert block["count"] == sum(good) and 0 < sum(good) < 12
    assert all(t["0: rms spot size at wide"] <= limit for t in result["trials"])
    assert result["trials"] == seen["trials"]  # the same seed
    for wrong in ([limit] * 4, [limit]):
        text = _refused(
            lambda wrong=wrong: _mc(
                session, handle, operands=operands, thresholds=wrong
            ),
            "bad_input",
        )
        assert "one entry per operand (2)" in text


def test_a_max_change_holds_at_every_position_of_its_row(session):
    """Mutations: max_change per operand taken; null not spread."""
    handle = _zoom(session)
    operands = (SPOT, {**SPOT, "position": 1})
    result = _inverse(session, handle, operands=operands, max_change=[None, 0.002])
    assert result["max_change"] == [None, None, None, 0.002]
    row = result["rows"][0]
    assert row["limiting_minus"] == 3 and row["limiting_plus"] == 3
    for wrong in ([0.002] * 4, [0.002]):
        text = _refused(
            lambda wrong=wrong: _inverse(
                session, handle, operands=operands, max_change=wrong
            ),
            "bad_input",
        )
        assert "one entry per operand (2)" in text


# --- a table is placed once --------------------------------------------------------


@pytest.mark.parametrize("call", TOOLS)
def test_a_table_is_placed_once_for_the_whole_lens(session, call):
    """Mutation: the table placed once per position."""
    handle = _zoom(session)
    kwargs = {
        "table": {"radius": 0.1, "thickness": 0.05},
        "table_surfaces": [1, 2],
        "tolerances": [{"type": "radius", "surface": 1, "limit": 0.3}],
    }
    result = call(session, handle, **kwargs)
    assert [(t["tolerance"], t["plus"]) for t in result["tolerances"]] == [
        ("Radius S1", 0.3),
        ("Radius S2", 0.1),
        ("Thickness S1", 0.05),
        ("Thickness S2", 0.05),
    ]
    plain = call(session, _plain(session, handle, 0), **kwargs)
    assert result["tolerances"] == plain["tolerances"]


# --- the refocus ---------------------------------------------------------------


def test_each_position_is_refocused_by_itself(session):
    """Mutations: one compensator for all; the label of position 0 for all."""
    handle = _zoom(session)
    result = _mc(session, handle)
    blocks = result["compensator"]
    assert [b["column"] for b in blocks] == [
        f"quick_focus: image distance at {name}" for name in NAMES
    ]
    for i, block in enumerate(blocks):
        plain = _mc(session, _plain(session, handle, i))["compensator"]
        for key in ("min", "max", "mean"):
            assert block[key] == pytest.approx(plain[key], abs=1e-9)


def test_none_moves_no_image_and_says_nothing(session):
    handle = _zoom(session)
    result = _mc(session, handle, compensator="none", include_trials=True)
    assert result["compensator"] is None and result["warnings"] == []
    assert not any(key.startswith("quick_focus") for key in result["trials"][0])
    for i in range(3):
        plain = _mc(session, _plain(session, handle, i), compensator="none")
        assert result["stats"][i]["mean"] == pytest.approx(
            plain["stats"][0]["mean"], abs=1e-9
        )


@pytest.mark.parametrize("call", TOOLS)
def test_the_refocus_warning_comes_first(session, monkeypatch, call):
    """Mutations: the warning in one tool only; after ray_aiming."""
    handle = _zoom(session)
    monkeypatch.setattr(
        sess, "_tolerance_aiming_warning", lambda *args: "ray_aiming: x"
    )
    assert call(session, handle)["warnings"] == [REFOCUS, "ray_aiming: x"]
    assert call(session, handle, compensator="none")["warnings"] == ["ray_aiming: x"]
    assert call(session, _plain(session, handle, 0))["warnings"] == ["ray_aiming: x"]


# --- Monte Carlo ends early ----------------------------------------------------


def test_a_stopped_monte_carlo_summarises_by_our_labels(session, monkeypatch):
    handle = _zoom(session)
    _use_token(monkeypatch, _CountToken(after=2))
    result = _mc(session, handle, trials=20, include_trials=True, thresholds=[9.0])
    assert result["stop_reason"] == "cancelled" and result["trials_run"] == 2
    assert result["warnings"] == [REFOCUS]
    for label, stats, percentiles in zip(
        result["operands"], result["stats"], result["percentiles"], strict=True
    ):
        values = [t[label] for t in result["trials"]]
        assert stats["operand"] == percentiles["operand"] == label
        assert stats["mean"] == pytest.approx(np.mean(values))
        assert percentiles["p50"] == pytest.approx(np.median(values))
    assert result["yield"]["count"] == 2
    for name, block in zip(NAMES, result["compensator"], strict=True):
        column = f"quick_focus: image distance at {name}"
        assert block["column"] == column
        assert block["mean"] == pytest.approx(
            np.mean([t[column] for t in result["trials"]])
        )


def test_a_value_that_is_not_finite_fails_its_trial(session, monkeypatch):
    handle = _zoom(session)
    calls = []

    def wrap(original):
        def metric(**kwargs):
            calls.append(1)
            return float("nan") if len(calls) == 8 else original(**kwargs)

        return metric

    _patch_operand(monkeypatch, wrap)
    result = _mc(session, handle, include_trials=True, thresholds=[9.0])
    assert result["nan_trials"] == 1
    assert result["yield"]["count"] == 3
    assert sum(None in t.values() for t in result["trials"]) == 1
    assert [e["operand"] for e in result["percentiles"]] == result["operands"]
    assert all(e["p50"] is not None for e in result["percentiles"])


def test_a_monte_carlo_cancelled_before_it_starts(session, monkeypatch):
    """Mutation: an empty list instead of null for the compensator."""
    handle = _zoom(session)
    _use_token(monkeypatch, _CountToken(after=0))
    result = _mc(session, handle, include_trials=True, thresholds=[9.0])
    assert result["trials_run"] == 0 and result["trials"] == []
    assert result["stats"] == [] and result["percentiles"] == []
    assert result["yield"] is None and result["compensator"] is None
    assert result["positions"] == [0, 1, 2]
    assert result["warnings"] == [REFOCUS]


# --- the inverse search ------------------------------------------------------------


def test_the_worst_position_limits_the_inverse(session):
    """Mutation: the limit of position 0 alone."""
    handle = _zoom(session)
    result = _inverse(session, handle)
    row = result["rows"][0]
    plain = [
        _inverse(session, _plain(session, handle, i))["rows"][0] for i in range(3)
    ]
    for side in ("minus", "plus"):
        sizes = [abs(one[f"inverse_{side}"]) for one in plain]
        worst = int(np.argmin(sizes))
        assert worst != 0
        assert row[f"limiting_{side}"] == worst
        assert abs(row[f"inverse_{side}"]) == pytest.approx(sizes[worst], rel=1e-5)


@pytest.mark.parametrize("how", ["cancelled", "max_seconds"])
def test_the_inverse_search_stops(session, monkeypatch, how):
    """Mutation: the stop conditions left off the class of a zoom."""
    handle = _zoom(session)
    token = CancelToken()
    now = SimpleNamespace(value=0.0)
    monkeypatch.setattr(sess, "_new_cancel_token", lambda: token)
    monkeypatch.setattr(sess, "_ramp_clock", lambda: now.value)
    calls = []

    def wrap(original):
        def metric(**kwargs):
            calls.append(1)
            if len(calls) == 20:
                token.cancel() if how == "cancelled" else setattr(now, "value", 1e9)
            return original(**kwargs)

        return metric

    _patch_operand(monkeypatch, wrap)
    result = _inverse(session, handle, tolerances=TOLS)
    assert result["stop_reason"] == how
    assert result["rows"] == [] and result["nominal"] is not None
    assert len(calls) <= 22  # it stops at the next evaluation or refocus
    said = (
        "time_limit: max_seconds ended the run; tolerances done: 0 of 2. The rest "
        "was not searched. max_seconds can be at most 300. A call takes less time "
        "with fewer tolerances, fewer operands or one color. Tell the user."
    )
    assert result["warnings"] == ([said] if how == "max_seconds" else []) + [REFOCUS]


# --- nothing is left changed -----------------------------------------------------

EVERY_TYPE = [
    {"type": "index", "surface": 1, "limit": 0.001},
    {"type": "abbe", "surface": 3, "limit": 0.5},
    {"type": "fringes", "surface": 1, "limit": 5},
    {"type": "irregularity", "surface": 4, "limit": 1},
    {"type": "conic", "surface": 6, "limit": 0.05},
    {"type": "thickness", "surface": 4, "limit": 0.05},
    {"type": "element_tilt", "first": 6, "last": 7, "axis": "x", "limit": 0.05},
]


def _numbers(lens):
    """The lens as a flat list, semi-apertures included."""
    out = []

    def walk(value):
        if isinstance(value, dict):
            for key in sorted(value):
                walk(value[key])
        elif isinstance(value, list):
            for item in value:
                walk(item)
        else:
            out.append(value)

    walk(json.loads(_bytes(lens)))
    return out


def _same(before, after):
    assert len(before) == len(after)
    for a, b in zip(before, after, strict=True):
        if isinstance(a, float):
            assert b == pytest.approx(a, abs=1e-9)
        else:
            assert a == b


@pytest.mark.parametrize("how", ["done", "cancelled", "max_seconds", "refused"])
@pytest.mark.parametrize(
    ("call", "runner"),
    [
        (_sens, "run_sensitivity"),
        (_mc, "run_monte_carlo"),
        (_inverse, "run_inverse"),
    ],
)
def test_every_type_leaves_all_lenses_as_they_were(
    session, monkeypatch, call, runner, how
):
    """Mutations: the semi-apertures of position 0 not put back; the table written."""
    handle = _zoom(session)
    lens, table = _bytes(session._get(handle)), repr(session._zooms[handle])
    log = _log_watch(session, monkeypatch)
    held = {}
    calls = []
    real = getattr(tolerance, runner)

    def run(*args, **kwargs):
        held["lenses"] = kwargs["positions"]
        held["before"] = [_numbers(one) for one in kwargs["positions"]]
        try:
            return real(*args, **kwargs)
        finally:
            # the run's own calls: the ray-aiming comparison comes after it
            held["calls"] = len(calls)

    monkeypatch.setattr(tolerance, runner, run)
    token = CancelToken()
    now = SimpleNamespace(value=0.0)
    monkeypatch.setattr(sess, "_new_cancel_token", lambda: token)
    monkeypatch.setattr(sess, "_ramp_clock", lambda: now.value)

    def wrap(original):
        def metric(**kwargs):
            calls.append(1)
            if len(calls) == 12:
                if how == "cancelled":
                    token.cancel()
                elif how == "max_seconds":
                    now.value = 1e9
                elif how == "refused":
                    raise RuntimeError("boom")
            return original(**kwargs)

        return metric

    _patch_operand(monkeypatch, wrap)
    if how == "refused" and call is not _inverse:
        _refused(lambda: call(session, handle, tolerances=EVERY_TYPE), "optic_refused")
    else:
        result = call(session, handle, tolerances=EVERY_TYPE)
        if how == "refused":
            assert "boom" in [row["reason"] for row in result["rows"]]
        else:
            assert result["stop_reason"] == how
    assert held["calls"] >= 12
    assert _bytes(session._get(handle)) == lens
    assert repr(session._zooms[handle]) == table
    for one, before in zip(held["lenses"], held["before"], strict=True):
        _same(before, _numbers(one))
    assert log == ["start", "end"]


def test_a_refusal_of_the_input_opens_no_run(session, monkeypatch):
    handle = _zoom(session)
    log = _log_watch(session, monkeypatch)
    for call in TOOLS:
        _refused(
            lambda call=call: call(
                session, handle, operands=({**SPOT, "position": 9},)
            ),
            "out_of_range",
        )
    assert log == []


# --- a form error is sized over the largest beam ---------------------------------


def _semi(lens, surface=1):
    return float(np.ravel(lens.surfaces[surface].semi_aperture)[0])


def _traced(session, handle, index):
    radii, whole = design_verify.traced_semi_diameters(_view(session, handle, index))
    assert whole
    return radii


def _over_stored(lens, tolerances, table=None, table_surfaces=None):
    """A plain sensitivity run sized over the stored semi-apertures of the lens."""
    rows, entries, surfaces = sess._tolerance_inputs(
        lens, tolerances, table, table_surfaces
    )
    return tolerance.run_sensitivity(
        copy.deepcopy(lens),
        rows,
        sess._tolerance_operands([SPOT], 6),
        "quick_focus",
        table=entries,
        table_surfaces=surfaces,
        cancel_token=CancelToken(),
        deadline=float("inf"),
        clock=lambda: 0.0,
    )


@pytest.mark.parametrize("stored", ["as_it_is", "none", "large"])
@pytest.mark.parametrize(
    "kwargs",
    [
        {"tolerances": [{"type": "fringes", "surface": 1, "limit": 5}]},
        {"tolerances": [{"type": "irregularity", "surface": 1, "limit": 2}]},
        {"tolerances": None, "table": {"fringes": 5}, "table_surfaces": [1]},
        {"tolerances": None, "table": {"irregularity": 2}, "table_surfaces": [1]},
    ],
    ids=["fringes", "irregularity", "fringes_table", "irregularity_table"],
)
def test_a_form_error_is_sized_over_the_largest_beam(session, kwargs, stored):
    """Mutations: position 0's size; the stored sizes; none put where none is."""
    handle = _quick(session)
    sizes = [_traced(session, handle, i)[1] for i in range(3)]
    largest = max(sizes)
    assert largest == sizes[2] > sizes[1] > sizes[0]
    assert largest < 30.0  # the stored size of the "large" case is over it
    if stored != "as_it_is":
        value = None if stored == "none" else 30.0
        session._get(handle).surfaces[1].semi_aperture = value
    if stored == "large":
        assert max(_semi(_view(session, handle, i)) for i in range(3)) == 30.0
    result = _sens(session, handle, **kwargs)
    for i in range(3):
        lens = _view(session, handle, i)
        lens.surfaces[1].semi_aperture = largest
        plain = _over_stored(lens, **kwargs)
        for mine, theirs in zip(result["rows"], plain["rows"], strict=True):
            assert mine["results"][i] == pytest.approx(theirs["results"][0], abs=1e-9)
        if i:
            continue
        lens.surfaces[1].semi_aperture = sizes[0]
        small = _over_stored(lens, **kwargs)
        assert small["rows"][0]["results"][0] != pytest.approx(
            plain["rows"][0]["results"][0], abs=1e-7
        )


def test_a_surface_without_a_size_is_left(session):
    """Mutations: a size that is not finite, 0 or below 0 put on the lens."""
    lens = _view(session, _zoom(session), 0)
    for k in (1, 2, 3):
        lens.surfaces[k].semi_aperture = None
    lens.surfaces[4].semi_aperture = 2.5
    sizes = {2: float("nan"), 3: 0.0, 4: 7.0, 5: -1.0, 6: float("inf")}
    own = lens.surfaces[6].semi_aperture
    below = lens.surfaces[5].semi_aperture
    with tolerance._largest_sizes(lens, sizes):
        assert lens.surfaces[5].semi_aperture == below
        assert [lens.surfaces[k].semi_aperture for k in (1, 2, 3)] == [None] * 3
        assert lens.surfaces[4].semi_aperture == 7.0
        assert lens.surfaces[6].semi_aperture == own
    assert lens.surfaces[4].semi_aperture == 2.5


def test_the_sizes_go_on_the_lens_the_form_errors_are_made_on(monkeypatch):
    """Mutation: the sizes put on ``optic``, not on position 0 of the run."""
    optic = _base()
    positions = [copy.deepcopy(optic), copy.deepcopy(optic)]
    seen = []

    def spy(tolerancing, *args):
        assert tolerancing.optic is positions[0]
        seen.append(tolerancing.optic.surfaces[1].semi_aperture)

    monkeypatch.setattr(tolerance, "_add_tolerances", spy)
    tolerance._build(
        optic,
        [],
        [],
        "none",
        None,
        None,
        None,
        positions=positions,
        names=("a", "b"),
        sizes={1: 7.5},
    )
    assert seen == [7.5]


FORM_KINDS = ["fringes", "irregularity"]


def _form(kind, how, surface=3):
    """The arguments that place one form tolerance on a surface, two ways."""
    size = {"fringes": 5, "irregularity": 1}[kind]
    if how == "row":
        return {"tolerances": [{"type": kind, "surface": surface, "limit": size}]}
    return {"tolerances": None, "table": {kind: size}, "table_surfaces": [surface]}


@pytest.mark.parametrize("how", ["row", "table"])
@pytest.mark.parametrize("call", TOOLS)
def test_a_stored_size_beyond_the_radius_does_not_refuse(session, call, how):
    """Mutations: the stored sizes taken; a stored size read while placing."""
    handle = _zoom(session)
    lens = session._get(handle)
    lens.surfaces[3].semi_aperture = 45.0
    radius = abs(float(np.ravel(lens.surfaces[3].geometry.radius)[0]))
    traced = max(_traced(session, handle, i)[3] for i in range(3))
    assert traced < radius < _semi(_view(session, handle, 0), 3)
    result = call(session, handle, **_form("fringes", how))
    if call is _sens:
        assert all(v is not None for row in result["rows"] for v in row["results"])
    elif call is _mc:
        assert result["nan_trials"] == 0 and result["trials_run"] == 4
    else:
        (row,) = result["rows"]
        assert row["reason"] is None
        assert None not in (row["inverse_minus"], row["inverse_plus"])
    assert _semi(lens, 3) == 45.0


@pytest.mark.parametrize("value", [0.0, float("nan")], ids=["zero", "nan"])
def test_a_stored_size_is_not_read_while_placing(session, value):
    """Mutation: the throwaway copy keeps its stored sizes."""
    handle = _zoom(session)
    session._get(handle).surfaces[3].semi_aperture = value
    result = _sens(session, handle, **_form("fringes", "table"))
    assert result["stop_reason"] == "done" and result["tolerances_total"] == 1


# --- the traced sizes ------------------------------------------------------------


def _cooke(mode="paraxial"):
    lens = CookeTriplet()
    lens.ray_tracer.set_aiming(mode)
    lens.updater.update_paraxial()
    return lens


def _count_traces(monkeypatch):
    modes = []
    real = design_verify._trace_all

    def spy(lens, wavelengths, primary):
        modes.append(lens.ray_tracer.ray_aiming_config["mode"])
        return real(lens, wavelengths, primary)

    monkeypatch.setattr(design_verify, "_trace_all", spy)
    return modes


@pytest.mark.parametrize(
    ("mode", "traced"),
    [("paraxial", ["paraxial", "robust"]), ("iterative", ["iterative"])],
)
def test_the_sizes_are_those_of_trace_beams(monkeypatch, mode, traced):
    """Mutations: a robust trace always or never; the lens not copied."""
    lens = _cooke(mode)
    expected = dict(design_verify.trace_beams(lens).radii)
    before = _bytes(lens)
    modes = _count_traces(monkeypatch)
    radii, whole = design_verify.traced_semi_diameters(lens)
    assert modes == traced and whole
    assert radii == pytest.approx(expected, rel=1e-12)
    assert _bytes(lens) == before
    assert lens.ray_tracer.ray_aiming_config["mode"] == mode


def _stop_size(lens):
    lens.set_aperture("float_by_stop_size", 5.0)


def _finite_object(lens):
    # an aperture by the stop size is what puts this near lens outside the scope
    lens.updater.set_thickness(500.0, 0)
    lens.set_aperture("float_by_stop_size", 5.0)
    lens.fields.set_type("object_height")
    for field, height in zip(lens.fields.fields, (0.0, 20.0), strict=True):
        field.y = height


@pytest.mark.parametrize("change", [_stop_size, _finite_object])
def test_a_lens_outside_the_scope_has_sizes(change):
    """Mutation: the sizes of trace_beams taken, which has none here."""
    lens = _base()
    change(lens)
    lens.updater.update_paraxial()
    assert design_verify.trace_beams(lens) is None
    radii, whole = design_verify.traced_semi_diameters(lens)
    assert whole and all(radii[k] > 0 for k in range(1, 8))


@pytest.mark.parametrize("mode", ["paraxial", "iterative"])
def test_a_field_that_cannot_be_traced_costs_its_own_rays(mode):
    """Mutation: the sizes dropped at a failure (iterative aiming: one trace)."""
    lens = _cooke(mode)
    lens.fields.fields[-1].y = 50.0
    radii, whole = design_verify.traced_semi_diameters(lens)
    assert not whole and all(radii[k] > 0 for k in range(1, 7))


@pytest.mark.parametrize("how", ["failed", "not_complete"])
def test_a_robust_trace_that_fails_somewhere_gives_the_larger(monkeypatch, how):
    """Mutations: the robust sizes alone; the failure not said; a trace with lost
    rays taken alone.
    """
    lens = _cooke()
    real = design_verify._trace_all
    wavelengths = [float(w) for w in lens.wavelengths.get_wavelengths()]
    own = real(copy.deepcopy(lens), wavelengths, float(lens.primary_wavelength))

    def fake(traced, wavelengths, primary):
        out = real(traced, wavelengths, primary)
        if traced.ray_tracer.ray_aiming_config["mode"] == "robust":
            out.radii = {1: out.radii[1] * 2, 2: out.radii[2] / 2}
            if how == "failed":
                out.failures = [Check("trace_error", "fail", "no")]
            else:
                out.complete, out.failures = False, []
        return out

    plain, _ = design_verify.traced_semi_diameters(lens)
    monkeypatch.setattr(design_verify, "_trace_all", fake)
    radii, whole = design_verify.traced_semi_diameters(lens)
    assert whole == (how == "not_complete")
    assert radii[1] == pytest.approx(2 * plain[1], rel=1e-3)
    assert radii[2] == pytest.approx(own.radii[2], rel=1e-3)
    assert radii[3] == pytest.approx(own.radii[3], rel=1e-3)


def test_a_lens_that_cannot_be_aimed_has_its_own_sizes(monkeypatch):
    """Mutation: a failed aiming raises or says nothing."""
    lens = _cooke()

    def fail(*args, **kwargs):
        raise RuntimeError("no")

    monkeypatch.setattr(RealRayTracer, "set_aiming", fail)
    radii, whole = design_verify.traced_semi_diameters(lens)
    assert not whole and all(radii[k] > 0 for k in range(1, 7))


# --- lenses outside verify's scope -----------------------------------------------


@pytest.mark.parametrize("change", [_stop_size, _finite_object])
def test_a_form_tolerance_runs_on_a_zoom_outside_the_scope(session, change):
    lens = _base()
    change(lens)
    lens.updater.update_paraxial()
    handle = _put(session, lens)
    session.set_zoom(handle, _positions())
    result = _sens(session, handle, **_form("fringes", "row"))
    assert result["stop_reason"] == "done"
    assert all(v is not None for v in result["rows"][0]["results"])


# --- no size on a surface with a form tolerance ----------------------------------


def _without_size(monkeypatch, surface, value=None):
    """Make the trace give no size, or ``value``, for a surface at every position."""
    real = design_verify.traced_semi_diameters

    def traced(lens):
        radii, whole = real(lens)
        radii.pop(surface)
        if value is not None:
            radii[surface] = value
        return radii, whole

    monkeypatch.setattr(design_verify, "traced_semi_diameters", traced)


@pytest.mark.parametrize("value", [None, 0.0], ids=["missing", "zero"])
@pytest.mark.parametrize("how", ["row", "table"])
@pytest.mark.parametrize("kind", FORM_KINDS)
@pytest.mark.parametrize("call", TOOLS)
def test_a_surface_no_ray_reaches_is_refused(
    session, monkeypatch, call, kind, how, value
):
    """Mutations: only an empty result refused; a size of 0 taken."""
    handle = _quick(session)
    _without_size(monkeypatch, 3, value)
    log = _log_watch(session, monkeypatch)
    text = _refused(
        lambda: call(session, handle, **_form(kind, how)), "optic_refused"
    )
    assert text == (
        "[optic_refused] a form tolerance needs the size of the beam on surface 3, "
        "and no ray reaches it at any position. Fix: leave out fringes and "
        "irregularity on that surface, or check the lens with check_lens"
    )
    assert log == []


@pytest.mark.parametrize("how", ["row", "table"])
def test_a_surface_without_a_form_tolerance_is_not_asked(session, monkeypatch, how):
    """Mutation: every surface asked, or every surface of table_surfaces."""
    handle = _quick(session)
    _without_size(monkeypatch, 6)
    kwargs = _form("fringes", "row", 1)
    if how == "table":
        kwargs.update(table={"thickness": 0.05}, table_surfaces=[1, 6])
    else:
        kwargs["tolerances"].append({"type": "radius", "surface": 6, "limit": 0.1})
    assert _sens(session, handle, **kwargs)["stop_reason"] == "done"


# --- the warning, and when nothing is traced --------------------------------------

_TRACED = getattr(design_verify, "traced_semi_diameters", None)


def _partly(monkeypatch, *positions):
    """Say that these positions of the test's zoom could not be traced whole."""
    where = {two: i for i, (two, _) in enumerate(GAPS)}

    def traced(lens):
        radii, whole = _TRACED(lens)
        index = where[round(float(np.ravel(lens.surfaces[2].thickness)[0]))]
        return radii, whole and index not in positions

    monkeypatch.setattr(design_verify, "traced_semi_diameters", traced)


def _form_warning(names):
    return (
        f"form_sizes: not every ray could be traced at {names}; a form error is sized "
        "over the rays that came through, which can be a smaller beam. Tell the user."
    )


@pytest.mark.parametrize("call", TOOLS)
def test_a_position_not_traced_whole_is_named(session, monkeypatch, call):
    """Mutations: never said; always said; the order of the warnings."""
    handle = _quick(session)
    kwargs = _form("fringes", "row")
    monkeypatch.setattr(
        sess, "_tolerance_aiming_warning", lambda *args: "ray_aiming: x"
    )
    assert call(session, handle, **kwargs)["warnings"] == [REFOCUS, "ray_aiming: x"]
    _partly(monkeypatch, 1)
    assert call(session, handle, **kwargs)["warnings"] == [
        REFOCUS,
        _form_warning("mid"),
        "ray_aiming: x",
    ]
    _partly(monkeypatch, 0, 2)
    result = call(session, handle, compensator="none", **kwargs)
    assert result["warnings"][0] == _form_warning("wide, tele")


def test_the_warning_stands_after_stop(session, monkeypatch):
    """Mutation: said only for a finished run."""
    handle = _quick(session)
    _partly(monkeypatch, 1)
    _use_token(monkeypatch, _CountToken(after=1))
    result = _mc(session, handle, trials=20, **_form("fringes", "row"))
    assert result["stop_reason"] == "cancelled"
    assert result["warnings"] == [REFOCUS, _form_warning("mid")]


@pytest.mark.parametrize("how", ["row", "table"])
def test_without_a_form_tolerance_nothing_is_traced(session, monkeypatch, how):
    """Mutations: always traced; traced on a plain lens without a form tolerance."""
    handle = _zoom(session)
    traced = []
    real = design_verify.traced_semi_diameters
    monkeypatch.setattr(
        design_verify,
        "traced_semi_diameters",
        lambda lens: traced.append(1) or real(lens),
    )
    kwargs = {"tolerances": TOLS}
    if how == "table":
        kwargs = {"tolerances": None, "table": {"radius": 0.1}}
    _sens(session, handle, **kwargs)
    _sens(session, _plain(session, handle, 0), **kwargs)
    assert traced == []


@pytest.mark.parametrize("call", TOOLS)
def test_a_raise_while_a_form_tolerance_is_made_puts_the_sizes_back(
    session, monkeypatch, call
):
    """Mutation: the sizes put back without a finally."""
    handle = _zoom(session)
    session._get(handle).surfaces[3].semi_aperture = 45.0
    held = []

    def fail(self, *args, **kwargs):
        held.append((self.optic, _semi(self.optic, 3)))
        raise RuntimeError("boom")

    monkeypatch.setattr(MultiConfigTolerancing, "add_tolerance", fail)
    _refused(
        lambda: call(session, handle, **_form("fringes", "row")), "optic_refused"
    )
    ((optic, during),) = held
    assert during < 40 and _semi(optic, 3) == 45.0


def test_a_position_that_cannot_be_built_opens_no_run(session, monkeypatch):
    """Mutation: the lenses built after the link is armed."""
    handle = _zoom(session)

    def fail(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr(sess, "position_lens", fail)
    log = _log_watch(session, monkeypatch)
    for call in TOOLS:
        _refused(lambda call=call: call(session, handle), "optic_refused")
    assert log == []


# --- the ray aiming warning, position by position --------------------------------


def _nominals(monkeypatch, table, broken=()):
    """Give ``nominal_values`` answers of its own, by position and aiming.

    ``table`` maps (position, mode) to the value of every row of that position;
    a missing entry is 1. A (position, mode) in ``broken`` raises.
    """
    where = {two: i for i, (two, _) in enumerate(GAPS)}

    def values(lens, rows, compensator):
        index = where[round(float(np.ravel(lens.surfaces[2].thickness)[0]))]
        mode = lens.ray_tracer.ray_aiming_config["mode"]
        if (index, mode) in broken:
            raise RuntimeError("boom")
        return [table.get((index, mode), 1.0)] * len(rows)

    monkeypatch.setattr(tolerance, "nominal_values", values)


def _aiming(result):
    assert result["warnings"][0] == REFOCUS
    return result["warnings"][1:]


@pytest.mark.parametrize("call", TOOLS)
def test_a_position_that_alone_moves_is_named(session, monkeypatch, call):
    """Mutation: position 0 alone looked at."""
    handle = _zoom(session)
    _nominals(monkeypatch, {(1, "iterative"): 1.1})
    (warning,) = _aiming(call(session, handle))
    assert "the nominal operands[1] (rms_spot_size at 0, 1, mid) is 1e+03 um" in warning
    assert "(+10 %)" in warning


def test_the_largest_change_over_all_positions_is_told_once(session, monkeypatch):
    """Mutations: one warning per position; the first over 5 % and not the largest."""
    handle = _zoom(session)
    _nominals(monkeypatch, {(1, "iterative"): 1.1, (2, "iterative"): 0.7})
    (warning,) = _aiming(
        _sens(session, handle, operands=(SPOT, {**WAVE, "position": 2}))
    )
    assert "operands[2] (rms_spot_size at 0, 1, tele)" in warning
    assert "operands[3]" not in warning and "mid" not in warning


def test_ties_and_the_names_follow_the_spread_order(session, monkeypatch):
    """Mutations: the order by position; k the index of the row sent."""
    handle = _zoom(session)
    operands = ({**SPOT, "position": 2}, {**SPOT, "position": 1})
    _nominals(monkeypatch, {(1, "iterative"): 1.1, (2, "iterative"): 1.1})
    (warning,) = _aiming(_sens(session, handle, operands=operands))
    assert "operands[0] (rms_spot_size at 0, 1, tele)" in warning
    _nominals(monkeypatch, {}, broken={(1, "iterative"), (2, "iterative")})
    (warning,) = _aiming(_sens(session, handle, operands=operands))
    assert (
        "operands[0] (rms_spot_size at 0, 1, tele); "
        "operands[1] (rms_spot_size at 0, 1, mid)." in warning
    )


def test_a_position_that_cannot_be_compared(session, monkeypatch):
    """Mutations: one failure ends the comparison; the first copy's said as missing."""
    handle = _zoom(session)
    _nominals(monkeypatch, {(2, "iterative"): 1.2}, broken={(1, "iterative")})
    (warning,) = _aiming(_sens(session, handle))
    assert "operands[2] (rms_spot_size at 0, 1, tele) is" in warning
    assert (
        "Not compared, iterative aiming gave no value: "
        "operands[1] (rms_spot_size at 0, 1, mid)." in warning
    )
    _nominals(monkeypatch, {(2, "iterative"): 1.2}, broken={(1, "paraxial")})
    (warning,) = _aiming(_sens(session, handle))
    assert "tele" in warning and "mid" not in warning


@pytest.mark.parametrize("compensator", ["quick_focus", "none"])
def test_the_comparison_measures_each_position_on_its_own_lens(
    session, monkeypatch, compensator
):
    """Unstubbed values. Mutations: position 0's lens for all; one copy for both."""
    handle = _zoom(session)
    zoom = session._zooms[handle]
    result = _sens(session, handle, compensator=compensator)
    seen, copies = [], []
    real = tolerance.nominal_values

    def spy(lens, rows, how):
        values = real(lens, rows, how)
        seen.append((lens.ray_tracer.ray_aiming_config["mode"], values))
        copies.append(lens)  # kept, so that no id is used twice
        return values

    monkeypatch.setattr(tolerance, "nominal_values", spy)
    ops = sess._tolerance_operands([SPOT], 20, zoom, "x")
    lens = session._get(handle)
    assert sess._tolerance_aiming_warning(lens, ops, compensator, zoom) is None
    assert [mode for mode, _ in seen] == ["paraxial", "iterative"] * 3
    assert len({id(one) for one in copies}) == 6
    first = [values[0] for mode, values in seen if mode == "paraxial"]
    assert first == pytest.approx(result["nominal"], abs=1e-9)


@pytest.mark.parametrize("call", TOOLS)
def test_after_stop_only_the_refocus_is_said(session, monkeypatch, call):
    handle = _zoom(session)
    _nominals(monkeypatch, {(1, "iterative"): 2.0})
    _use_token(monkeypatch, _CountToken(after=1))
    result = call(session, handle)
    assert result["stop_reason"] == "cancelled"
    assert result["warnings"] == [REFOCUS]


# --- a plain lens has no positions -----------------------------------------------


def test_a_plain_lens_keeps_its_labels_and_keys(session):
    handle = _plain(session, _zoom(session), 0)
    sens = _sens(session, handle)
    assert sens["operands"] == ["0: rms spot size"]
    assert [e["operand"] for e in sens["rss"]] == ["0: rms spot size"]
    mc = _mc(session, handle, thresholds=[9.0], include_trials=True)
    assert mc["compensator"]["column"] == "quick_focus: image distance"
    assert mc["yield"]["thresholds"] == [9.0]
    assert "0: rms spot size" in mc["trials"][0]
    inverse = _inverse(session, handle)
    for result in (sens, mc, inverse):
        assert "positions" not in result and result["warnings"] == []
        assert list(result)[:2] == ["handle", "operands"]


# --- refusals and texts ----------------------------------------------------------


def _pickup(lens):
    lens.pickups.add(1, "radius", 3, scale=1.0, offset=1.0)


def _solve(lens):
    lens.solves.add("marginal_ray_height", surface_idx=8, height=0.0)


def _fold(lens):
    lens.surfaces[6].geometry.cs.rx = 0.3


@pytest.mark.parametrize("table", [None, {"radius": 0.1}], ids=["rows", "table"])
@pytest.mark.parametrize("break_it", [_pickup, _solve, _fold])
@pytest.mark.parametrize("call", TOOLS)
def test_a_zoom_tolerancing_cannot_take_is_refused(
    session, monkeypatch, call, break_it, table
):
    """Mutations: the check after the table is placed; pickups or solves missed."""
    handle = _zoom(session)
    break_it(session._get(handle))
    placed = []
    monkeypatch.setattr(
        tolerance, "place_tolerances", lambda *a: placed.append(1) or (1, [], [])
    )
    log = _log_watch(session, monkeypatch)
    text = _refused(lambda: call(session, handle, table=table), "unsupported_system")
    if break_it is not _fold:
        assert text == (
            "[unsupported_system] tolerancing a zoom does not work with a pickup or "
            "a solve. Fix: use a lens without pickups and solves"
        )
    assert placed == [] and log == []


def test_a_plain_lens_with_a_pickup_is_still_toleranced(session):
    handle = _put(session)
    _pickup(session._get(handle))
    assert _sens(session, handle)["stop_reason"] == "done"


def _doc(name):
    return " ".join(inspect.getdoc(getattr(DesignSession, name)).split())


COMMON = (
    "On a zoom the lens is toleranced as one built lens: every tolerance acts with "
    "the same deviation at all positions, a gap that moves included. An operand row "
    'stands on every position, or on one with "position" (index, from 0). '
    '"quick_focus" refocuses each position by itself; "none" leaves the image plane '
    "where the design has it. A form error is sized over the largest beam of all "
    "positions. The time grows with the number of positions."
)
OWN = {
    "tolerance_sensitivity": (
        "At most 6 operands in all, so on 4 positions one row without a position."
    ),
    "tolerance_monte_carlo": (
        "A threshold holds at every position of its row, and the yield counts the "
        "lenses that are good at every position."
    ),
    "tolerance_inverse": "A max_change holds at every position of its row.",
}


@pytest.mark.parametrize("name", list(OWN))
def test_each_tool_says_what_it_does_on_a_zoom(name):
    text = _doc(name)
    assert f"{COMMON} {OWN[name]}" in text
    for other, sentence in OWN.items():
        assert (sentence in text) == (other == name)
    assert "zoom_refocus" in text
    assert "a ``form_sizes`` warning when not every ray could be traced" in text
    per_row = {
        "tolerance_monte_carlo": "One finite upper limit or null per operand row",
        "tolerance_inverse": "max_change: One entry per operand row:",
    }
    assert per_row.get(name, "") in text
    assert "on a zoom positions (the position of each operand)" in text
    assert ("on a zoom a list of those blocks" in text) == (
        name == "tolerance_monte_carlo"
    )
    assert ("max_change (one per operand)" in text) == (name == "tolerance_inverse")


def test_set_zoom_and_the_skill_name_the_tolerance_tools():
    assert (
        "optimize, tolerance_sensitivity, tolerance_monte_carlo and "
        "tolerance_inverse work on all of them at once" in _doc("set_zoom")
    )
    text = " ".join(_SKILL.read_text(encoding="utf-8").split())
    assert (
        "The tolerancing tools work on a zoom too, as one built lens: a tolerance "
        "acts at every position." in text
    )
    assert (
        "On a zoom a threshold or max_change holds at every position of its row, and "
        'compensator "none" keeps the image plane where the design has it.' in text
    )
