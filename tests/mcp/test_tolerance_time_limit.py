"""A tolerance run that max_seconds ended says it in words.

The mutations these catch are named at each test.
"""

from __future__ import annotations

import inspect
import re

import pytest

pytest.importorskip("mcp")

from optiland import operand_registry  # noqa: E402
from optiland.optimization import CancelToken  # noqa: E402
from optiland.tolerancing.monte_carlo import MonteCarlo  # noqa: E402
from test_tolerance_aiming import _clock  # noqa: E402
from test_tolerance_budget import THIRTEEN, _on_rows  # noqa: E402
from test_tolerance_form import _spy  # noqa: E402
from test_tolerance_zoom import (  # noqa: E402
    REFOCUS,
    TOLS,
    TOOLS,
    _mc,
    _zoom,
)

import optivibe_optiland.session as sess  # noqa: E402
from optivibe_optiland.design import tolerance  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SENS = "tolerance_sensitivity"
MC = "tolerance_monte_carlo"
INV = "tolerance_inverse"

STATS = "The stats, the percentiles and any yield are those of the trials done."
MISSING = "rss and nominal are null, and what is missing can hold the largest change."
ALL_ROWS = "Every row is there, but rss and nominal are null."
NOT_SEARCHED = "The rest was not searched."


def _said(noun, done, total, means, fix):
    return (
        f"time_limit: max_seconds ended the run; {noun} done: {done} of {total}. "
        f"{means} {fix} Tell the user."
    )


def _pace(estimate, advised):
    return (
        f"At this pace the whole run takes about {estimate} s: call again with "
        f"max_seconds {advised}."
    )


def _shorten(noun):
    return f"A call takes less time with fewer {noun}, fewer operands or one color."


def _too_long(estimate, largest, noun):
    return (
        f"At this pace the whole run takes about {estimate} s and does not fit into "
        f"the largest max_seconds, {largest}. {_shorten(noun)}"
    )


def _no_pace(largest, noun):
    return f"max_seconds can be at most {largest}. {_shorten(noun)}"


def _mc_result(done, total, seconds, reason="max_seconds"):
    return {
        "stop_reason": reason,
        "trials_run": done,
        "trials_requested": total,
        "run_time_s": seconds,
    }


def _table_result(rows, covered, total, seconds, reason="max_seconds"):
    return {
        "stop_reason": reason,
        "rows": [{}] * rows,
        "tolerances_covered": covered,
        "tolerances_total": total,
        "run_time_s": seconds,
    }


def _whole_run(tool, seconds):
    """A result whose whole run takes ``seconds``, and what is said about it.

    A Monte Carlo run with all its trials says nothing, so it has 1 of 2.
    """
    if tool == MC:
        return _mc_result(1, 2, seconds / 2), "trials", 1, 2, STATS
    result = _table_result(2 if tool == SENS else 1, 1, 1, seconds)
    means = ALL_ROWS if tool == SENS else NOT_SEARCHED
    return result, "tolerances", 1, 1, means


def _warn(tool, result, seconds=1.0):
    """The warning of a call whose max_seconds is under every advised value."""
    return sess._tolerance_limit_warning(tool, result, seconds)


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


# --- the function alone ---------------------------------------------------------


@pytest.mark.parametrize(
    ("tool", "result", "text"),
    [
        (
            MC,
            _mc_result(2, 5, 100.0),
            _said("trials", 2, 5, STATS, _pace(250, 320)),
        ),
        (
            SENS,
            _table_result(4, 2, 9, 19.0),
            _said("tolerances", 2, 9, MISSING, _pace(90, 110)),
        ),
        (
            INV,
            _table_result(2, 2, 9, 19.0),
            _said("tolerances", 2, 9, NOT_SEARCHED, _pace(90, 110)),
        ),
    ],
    ids=["mc", "sens", "inverse"],
)
def test_each_tool_says_what_is_done(tool, result, text):
    assert _warn(tool, result) == text


def test_a_monte_carlo_run_with_all_its_trials_says_nothing():
    assert _warn(MC, _mc_result(5, 5, 100.0)) is None


@pytest.mark.parametrize("reason", ["done", "cancelled"])
@pytest.mark.parametrize(
    ("tool", "result"),
    [
        (MC, _mc_result(2, 5, 100.0)),
        (SENS, _table_result(4, 2, 9, 19.0)),
        (INV, _table_result(2, 2, 9, 19.0)),
    ],
    ids=["mc", "sens", "inverse"],
)
def test_only_max_seconds_is_said(tool, result, reason):
    """Mutation: any stop warns."""
    assert _warn(tool, result | {"stop_reason": reason}) is None


@pytest.mark.parametrize(
    ("result", "done", "total", "means", "fix"),
    [
        (_table_result(0, 0, 3, 100.0), 0, 3, MISSING, _no_pace(300, "tolerances")),
        # one limit of one tolerance counts half
        (_table_result(1, 0, 1, 101.0), 0, 1, MISSING, _pace(210, 260)),
        (_table_result(5, 2, 3, 101.0), 2, 3, MISSING, _pace(130, 160)),
        (_table_result(6, 3, 3, 101.0), 3, 3, ALL_ROWS, _pace(110, 130)),
    ],
    ids=["no-rows", "one-row", "one-short", "all-rows"],
)
def test_a_sensitivity_row_is_half_a_tolerance(result, done, total, means, fix):
    """Mutations: rows counted whole; all covered not told apart."""
    said = _said("tolerances", done, total, means, fix)
    assert _warn(SENS, result) == said


@pytest.mark.parametrize(
    ("result", "done", "fix"),
    [
        (_table_result(0, 0, 4, 101.0), 0, _no_pace(300, "tolerances")),
        (_table_result(2, 2, 4, 101.0), 2, _pace(210, 260)),
    ],
    ids=["none", "two"],
)
def test_an_inverse_row_is_one_tolerance(result, done, fix):
    """Mutation: the rows of an inverse run halved too."""
    said = _said("tolerances", done, 4, NOT_SEARCHED, fix)
    assert _warn(INV, result) == said


@pytest.mark.parametrize(
    ("result", "done", "total", "fix"),
    [
        (_mc_result(1, 2, 0.0), 1, 2, _no_pace(600, "trials")),
        (_mc_result(1, 2, None), 1, 2, _no_pace(600, "trials")),
        (_mc_result(1, 2, -1.0), 1, 2, _no_pace(600, "trials")),
        (_mc_result(1, 2, 1e308), 1, 2, _no_pace(600, "trials")),
        (_mc_result(0, 2, 100.0), 0, 2, _no_pace(600, "trials")),
        (_mc_result(100, 1, 1e-320), 100, 1, _pace(10, 10)),
        # the product underflows to 0: only the floor of 10 keeps it above 0
        (_mc_result(100, 1, 5e-324), 100, 1, _pace(10, 10)),
    ],
    ids=["zero", "none", "negative", "huge", "no-trial", "tiny", "underflow"],
)
def test_extreme_numbers(result, done, total, fix):
    """Mutations: 0 divided; max_seconds 0 advised; a raise; the clamp left out."""
    said = _said("trials", done, total, STATS, fix)
    assert _warn(MC, result) == said


@pytest.mark.parametrize(
    ("tool", "seconds", "estimate", "largest"),
    [
        (SENS, 295.0, 300, 300),
        (SENS, 305.0, 310, 300),
        (SENS, 595.0, 600, 300),
        (INV, 295.0, 300, 300),
        (INV, 305.0, 310, 300),
        (INV, 595.0, 600, 300),
        (MC, 595.0, 600, 600),
        (MC, 605.0, 610, 600),
    ],
)
def test_the_estimate_at_and_over_the_largest(tool, seconds, estimate, largest):
    """Mutations: < made <=; one largest for all; 600 for inverse."""
    result, noun, done, total, means = _whole_run(tool, seconds)
    if estimate <= largest:
        fix = _pace(estimate, largest)
    else:
        fix = _too_long(estimate, largest, noun)
    said = _said(noun, done, total, means, fix)
    assert _warn(tool, result) == said


@pytest.mark.parametrize(
    ("tool", "seconds", "estimate", "advised"),
    [
        # 1.25 times 231 and 471 is under the largest, 241 and 481 over it
        (SENS, 231.0, 240, 290),
        (SENS, 241.0, 250, 300),
        (INV, 231.0, 240, 290),
        (INV, 241.0, 250, 300),
        (MC, 471.0, 480, 590),
        (MC, 481.0, 490, 600),
    ],
)
def test_the_advised_value_is_never_over_the_largest(tool, seconds, estimate, advised):
    """Mutations: the cap left out; the largest always advised."""
    result, noun, done, total, means = _whole_run(tool, seconds)
    said = _said(noun, done, total, means, _pace(estimate, advised))
    assert _warn(tool, result) == said


@pytest.mark.parametrize("spent", [299.9, 300.0])
def test_a_call_that_had_the_largest_is_not_told_to_repeat_it(spent):
    """Mutation: the call's max_seconds not asked."""
    result = _table_result(2, 1, 1, spent)
    fix = _too_long(300, 300, "tolerances")
    said = _said("tolerances", 1, 1, ALL_ROWS, fix)
    assert _warn(SENS, result, 300.0) == said


@pytest.mark.parametrize(
    ("seconds", "estimate", "advised"),
    [
        # without the quarter 110; with it in the estimate too 130 and 130;
        # round gives 100 and floor 100 and 120
        (101.0, 110, 130),
        # 11 and 13.75: round and floor give 10
        (11.0, 20, 20),
    ],
)
def test_the_quarter_and_the_rounding(seconds, estimate, advised):
    """Mutations: quarter left out; in the estimate too; round; floor."""
    result, noun, done, total, means = _whole_run(MC, seconds)
    said = _said(noun, done, total, means, _pace(estimate, advised))
    assert _warn(MC, result) == said


# --- through the tools -------------------------------------------------------------


def _token(monkeypatch):
    token = CancelToken()
    monkeypatch.setattr(sess, "_new_cancel_token", lambda: token)
    return token


def _ender(monkeypatch, seconds, how="max_seconds"):
    """Return the action that ends the run ``seconds`` after its start."""
    now = _clock(monkeypatch)
    token = _token(monkeypatch)

    def end():
        if how != "max_seconds":
            token.cancel()
        if how != "cancelled":
            now.value = seconds

    return end


def _on_trials(monkeypatch, number, action):
    """Call ``action`` as trial ``number`` of the Monte Carlo run arrives."""
    original = MonteCarlo.run
    seen = []

    def run(self, num_iterations, *, seed=None, callback=None):
        def wrapped(index, total, row):
            seen.append(1)
            if len(seen) == number:
                action()
            callback(index, total, row)

        original(self, num_iterations, seed=seed, callback=wrapped)

    monkeypatch.setattr(MonteCarlo, "run", run)


def _after_inverse_rows(monkeypatch, number, action):
    """Call ``action`` when inverse row ``number`` has been searched."""
    original = tolerance._inverse_row
    seen = []

    def row(*args, **kwargs):
        result = original(*args, **kwargs)
        seen.append(1)
        if len(seen) == number:
            action()
        return result

    monkeypatch.setattr(tolerance, "_inverse_row", row)


@pytest.fixture
def on_wavefront():
    """Call ``action`` in an evaluation of the wavefront when ``when`` is true."""
    original = operand_registry.get("rms_wavefront")

    def patch(when, action):
        def metric(**kwargs):
            if when():
                action()
            return original(**kwargs)

        operand_registry.register("rms_wavefront", metric, overwrite=True)

    try:
        yield patch
    finally:
        operand_registry.register("rms_wavefront", original, overwrite=True)


WF = {"type": "rms_wavefront", "Hx": 0, "Hy": 0}
TWO = THIRTEEN[:2]


def _call(session, handle, tool, **kwargs):
    if tool == SENS:
        kwargs.setdefault("tolerances", THIRTEEN)
    else:
        kwargs.setdefault("tolerances", TWO)
    if tool == MC:
        kwargs.setdefault("trials", 5)
    if tool == INV:
        kwargs.setdefault("max_change", [0.05])
    return getattr(session, tool)(handle, [WF], **kwargs)


def test_sensitivity_ended_between_two_blocks(
    session, cooke, monkeypatch, on_wavefront
):
    seen = _on_rows(monkeypatch, 0, lambda: None)
    on_wavefront(lambda: seen["rows"] == 12, _ender(monkeypatch, 101.0))
    result = _call(session, cooke, SENS)
    assert seen["runs"] == 1 and len(result["rows"]) == 12
    assert result["warnings"] == [_said("tolerances", 6, 13, MISSING, _pace(220, 280))]


def test_sensitivity_ended_at_an_odd_row(session, cooke, monkeypatch):
    _on_rows(monkeypatch, 15, _ender(monkeypatch, 101.0))
    result = _call(session, cooke, SENS)
    assert len(result["rows"]) == 15
    assert result["warnings"] == [_said("tolerances", 7, 13, MISSING, _pace(180, 220))]


def test_sensitivity_ended_at_the_last_row_with_top(session, cooke, monkeypatch):
    _on_rows(monkeypatch, 26, _ender(monkeypatch, 101.0))
    result = _call(session, cooke, SENS, top=1)
    assert result["stop_reason"] == "max_seconds" and len(result["rows"]) == 26
    assert result["warnings"] == [
        _said("tolerances", 13, 13, ALL_ROWS, _pace(110, 130))
    ]


def test_the_call_s_max_seconds_reaches_the_warning(session, cooke, monkeypatch):
    """Mutation: another number than the call's max_seconds handed over."""
    _on_rows(monkeypatch, 4, _ender(monkeypatch, 300.0))
    result = _call(session, cooke, SENS, tolerances=TWO, max_seconds=300)
    fix = _too_long(300, 300, "tolerances")
    assert result["warnings"] == [_said("tolerances", 2, 2, ALL_ROWS, fix)]


@pytest.mark.parametrize(("trial", "done"), [(2, 2), (5, 5)], ids=["second", "last"])
def test_monte_carlo_ended_by_the_clock(session, cooke, monkeypatch, trial, done):
    _on_trials(monkeypatch, trial, _ender(monkeypatch, 201.0))
    result = _call(session, cooke, MC, trials=5)
    assert result["stop_reason"] == "max_seconds" and result["trials_run"] == done
    said = _said("trials", 2, 5, STATS, _pace(510, 600))
    assert result["warnings"] == ([said] if done == 2 else [])


def test_inverse_ended_with_none_done(session, cooke, monkeypatch, on_wavefront):
    on_wavefront(lambda: True, _ender(monkeypatch, 101.0))
    result = _call(session, cooke, INV)
    assert result["rows"] == []
    fix = _no_pace(300, "tolerances")
    assert result["warnings"] == [_said("tolerances", 0, 2, NOT_SEARCHED, fix)]


def test_inverse_ended_with_one_done(session, cooke, monkeypatch):
    _after_inverse_rows(monkeypatch, 1, _ender(monkeypatch, 101.0))
    result = _call(session, cooke, INV)
    assert len(result["rows"]) == 1
    assert result["warnings"] == [
        _said("tolerances", 1, 2, NOT_SEARCHED, _pace(210, 260))
    ]


def _stop_early(monkeypatch, tool, action):
    """Do ``action`` early in the run of ``tool``, with some of it left."""
    if tool == SENS:
        _on_rows(monkeypatch, 3, action)
    elif tool == MC:
        _on_trials(monkeypatch, 2, action)
    else:
        _after_inverse_rows(monkeypatch, 1, action)


@pytest.mark.parametrize("how", ["cancelled", "both"])
@pytest.mark.parametrize("tool", [SENS, MC, INV])
def test_after_stop_nothing_is_said(session, cooke, monkeypatch, tool, how):
    _stop_early(monkeypatch, tool, _ender(monkeypatch, 1000.0, how))
    result = _call(session, cooke, tool)
    assert result["stop_reason"] == "cancelled"
    assert result["warnings"] == []


@pytest.mark.parametrize("tool", [SENS, MC, INV])
def test_a_run_that_ends_in_time_says_nothing(session, cooke, tool):
    result = _call(session, cooke, tool)
    assert result["stop_reason"] == "done"
    assert not [w for w in result["warnings"] if w.startswith("time_limit")]


def test_the_time_limit_stands_before_the_other_warnings(session, monkeypatch):
    """Mutation: appended after zoom_refocus or form_sizes."""
    handle = _zoom(session)
    _spy(monkeypatch, whole=False)
    _on_trials(monkeypatch, 1, _ender(monkeypatch, 201.0))
    rows = [*TOLS, {"type": "fringes", "surface": 2, "limit": 5}]
    first, second, third = _mc(session, handle, tolerances=rows)["warnings"]
    assert first == _said("trials", 1, 4, STATS, _too_long(810, 600, "trials"))
    assert second == REFOCUS and third.startswith("form_sizes:")


# --- the advised value is accepted --------------------------------------------


@pytest.mark.parametrize(
    ("tool", "seconds", "largest"),
    [(SENS, 124.0, 300), (MC, 270.0, 600), (INV, 135.0, 300)],
)
def test_the_largest_advised_max_seconds_is_accepted(
    session, cooke, monkeypatch, tool, seconds, largest
):
    """Mutation: a value over the bound advised."""
    more = {"trials": 2} if tool == MC else {}
    end = _ender(monkeypatch, seconds)
    if tool == SENS:
        _on_rows(monkeypatch, 12, end)
    elif tool == MC:
        _on_trials(monkeypatch, 1, end)
    else:
        _after_inverse_rows(monkeypatch, 1, end)
    (said,) = _call(session, cooke, tool, **more)["warnings"]
    advised = int(re.search(r"call again with max_seconds (\d+)\.", said).group(1))
    assert advised == largest
    monkeypatch.undo()
    again = _call(session, cooke, tool, max_seconds=advised, **more)
    assert again["stop_reason"] == "done"
    with pytest.raises(ValueError, match=r"\[out_of_range\] max_seconds"):
        _call(session, cooke, tool, max_seconds=advised + 1, **more)


# --- the texts ----------------------------------------------------------------


@pytest.mark.parametrize("tool", [SENS, MC, INV])
def test_each_tool_says_what_max_seconds_does(tool):
    text = " ".join(inspect.getdoc(getattr(DesignSession, tool)).split())
    assert "STOP, a client cancel or ``max_seconds`` ends the run and keeps" in text
    lead = "After max_seconds, when trials are left," if tool == MC else None
    lead = lead or "After max_seconds"
    assert (
        f"{lead} a ``time_limit`` warning says how much that is, what is missing, "
        "and which max_seconds would do or what shortens the call." in text
    )
    assert text.count("press STOP") == (0 if tool == INV else 1)
    if tool != INV:
        assert (
            "press STOP, and the run then ends with stop_reason ``cancelled``." in text
        )
    assert (
        'Many tolerances on a zoom, above all with wavelength "all", need more '
        "than the default." in text
    )
    returns = text.split("Returns:")[1].split("Raises:")[0]
    assert "``time_limit`` warning when max_seconds ended the run" in returns
    assert ("ended the run with trials left" in returns) == (tool == MC)


@pytest.mark.parametrize("call", TOOLS, ids=["sens", "mc", "inverse"])
def test_a_zoom_that_ends_in_time_has_its_warnings_as_before(session, call):
    assert call(session, _zoom(session))["warnings"] == [REFOCUS]
