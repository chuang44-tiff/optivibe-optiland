"""The warning ``one_side``: a limit that does not count every side of the picture.

Most cases replace the run of ``design.tolerance`` by a made result, so that only the
text and its place are looked at and no trial is traced.

The mutations these catch are named at each test.
"""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from optiland.tolerancing import tolerance_registry  # noqa: E402
from test_tolerance_zoom import REFOCUS  # noqa: E402
from test_zoom import GAPS, NAMES, _positions, _put  # noqa: E402

import optivibe_optiland.session as sess  # noqa: E402
from optivibe_optiland.design import numpy_backend, tolerance  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

_SKILL = Path(__file__).parents[2] / "skills" / "optiland-design" / "SKILL.md"
TILTS = {"surface_tilt": 0.05}
END = (
    "A call takes 20 rows, on a zoom rows times positions; with too many, leave out "
    "fields near the axis, not sides. Tell the user."
)
MC_TEXT = (
    "one_side: the yield can be far too good: the limit is not asked for on every "
    "side of the picture. A tilt or a decenter makes one side worse, and that can be "
    "a side left out here; for one triplet, 80 % at the lens's own fields were about "
    "a third on all four sides. Give every field off the axis on all four sides with "
    "the same limit: for [0, 1] also [-1, 0], [0, -1], [1, 0]. " + END
)
INVERSE_TEXT = (
    "one_side: the limits of a tilt or a decenter hold only for the sides of the "
    "picture asked for; another side can need limits several times smaller. Give "
    "every field off the axis on all four sides with the same max_change: for [0, 1] "
    "also [-1, 0], [0, -1], [1, 0]. " + END
)
INVERSE_KEYS = {
    "handle",
    "operands",
    "nominal",
    "max_change",
    "max_factor",
    "tolerances",
    "tolerances_total",
    "tolerances_covered",
    "rows",
    "compensator",
    "stop_reason",
    "run_time_s",
    "warnings",
}
FOUR = [(0, 1), (-1, 0), (0, -1), (1, 0)]


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


@pytest.fixture
def made(monkeypatch):
    """Replace the three runs by made results; the returned dict changes them."""
    state = {"stop": "done", "run": 4, "fraction": 0.8, "aiming": None}

    def monte_carlo(*args, **kwargs):
        given = state["fraction"]
        return {
            "stop_reason": state["stop"],
            "trials_run": state["run"],
            "trials_requested": 4,
            "run_time_s": 1.0,
            "yield": None if given is None else {"fraction": given},
        }

    def other(*args, **kwargs):
        return {
            "stop_reason": state["stop"],
            "rows": [],
            "tolerances_covered": 0,
            "tolerances_total": 1,
            "run_time_s": 1.0,
            "sided_limits": True,
        }

    monkeypatch.setattr(tolerance, "run_monte_carlo", monte_carlo)
    monkeypatch.setattr(tolerance, "run_inverse", other)
    monkeypatch.setattr(tolerance, "run_sensitivity", other)
    monkeypatch.setattr(
        sess, "_tolerance_aiming_warning", lambda *a, **k: state["aiming"]
    )
    return state


def _row(hx, hy, **extra):
    return {"type": "rms_spot_size", "Hx": hx, "Hy": hy, **extra}


def _rows(points):
    return [p if isinstance(p, dict) else _row(*p) for p in points]


def _note(result):
    json.dumps(result, allow_nan=False)
    found = [w for w in result["warnings"] if w.startswith("one_side:")]
    assert len(found) <= 1
    return found[0] if found else None


def _mc(session, handle, points, thresholds="all", **kwargs):
    rows = _rows(points)
    if thresholds == "all":
        thresholds = [0.01] * len(rows)
    if "tolerances" not in kwargs:
        kwargs.setdefault("table", TILTS)
    return _note(
        session.tolerance_monte_carlo(handle, rows, thresholds=thresholds, **kwargs)
    )


def _also(note):
    """The point of the example and its missing sides, as printed."""
    point, sides = re.search(r"for (\[[^]]*\]) also (.*?)\. A call", note).groups()
    return point, sides


# --- which sides -----------------------------------------------------------------


def test_one_field_the_whole_text(session, cooke, made):
    """Mutation: not said."""
    assert _mc(session, cooke, [(0, 1)]) == MC_TEXT


@pytest.mark.parametrize(
    ("point", "sides"),
    [
        ((1, 0), "[0, 1], [-1, 0], [0, -1]"),
        ((0, -1), "[1, 0], [0, 1], [-1, 0]"),
        ((-1, 0), "[0, -1], [1, 0], [0, 1]"),
    ],
)
def test_each_side_alone(session, cooke, made, point, sides):
    """Mutations: only Hy looked at; the sign of 0 not taken off."""
    note = _mc(session, cooke, [point])
    assert _also(note)[1] == sides
    assert not re.search(r"-0(?![.\d])", note)


@pytest.mark.parametrize(
    ("points", "sides"),
    [
        (FOUR, None),
        ([(0, 1), (0, -1)], "[-1, 0], [1, 0]"),
        ([(0, 1), (-1, 0), (0, -1)], "[1, 0]"),
    ],
)
def test_some_of_the_sides(session, cooke, made, points, sides):
    """Mutation: the opposite one alone looked for."""
    note = _mc(session, cooke, points)
    assert (None if note is None else _also(note)[1]) == sides


def test_a_side_without_a_limit_is_missing(session, cooke, made):
    """Mutation: a row without a limit counted."""
    note = _mc(session, cooke, FOUR, thresholds=[0.01, 0.01, 0.01, None])
    assert _also(note) == ("[0, 1]", "[1, 0]")


CORNERS = [(-0.8, 0.6), (-0.8, -0.6), (0.8, -0.6)]
TURNED = [(-0.6, 0.8), (-0.8, -0.6), (0.6, -0.8)]


@pytest.mark.parametrize(
    ("others", "sides"),
    [
        ([], "[-0.8, 0.6], [-0.8, -0.6], [0.8, -0.6]"),
        (CORNERS, None),
        (TURNED, None),
        ([(-0.6, 0.8), (0.6, -0.8), (-0.8, 0.6)], "[-0.8, -0.6], [0.8, -0.6]"),
    ],
)
def test_off_both_axes(session, cooke, made, others, sides):
    """Mutations: the turned points named; one of the two sets taken; the sets mixed.

    The points of both sets have partners of their own, so only the example, the
    first of the equally far, is looked at.
    """
    note = _mc(session, cooke, [(0.8, 0.6), *others])
    assert (None if note is None else _also(note)) == (
        None if sides is None else ("[0.8, 0.6]", sides)
    )


def test_nearly_on_an_axis(session, cooke, made):
    """Mutations: on an axis asked with ``== 0``; off the axis without a bound."""
    note = _mc(session, cooke, [(5e-10, 1), (0, -1)])
    assert _also(note) == ("[5e-10, 1]", "[-1, 5e-10], [1, -5e-10]")
    assert _mc(session, cooke, [(0, 5e-10)]) is None


def test_the_axis_is_two_coordinates(session, cooke, made):
    """Mutations: the distance in place of the two coordinates; 1e-6 for 1e-9."""
    assert _mc(session, cooke, [(8e-10, 8e-10)]) is None
    assert _also(_mc(session, cooke, [(0, 2e-9)]))[0] == "[0, 2e-09]"


def test_a_partner_within_both_coordinates(session, cooke, made):
    """Mutation: the distance in place of the two coordinates."""
    near = (1 - 8e-10, 8e-10)
    assert _mc(session, cooke, [*FOUR[:3], near]) is None


# --- which tolerances ------------------------------------------------------------

_ONE = {"surface": 1, "limit": 0.05}
_ELEMENT = {"first": 1, "last": 2, "limit": 0.05}
SIDED_ROWS = {
    "surface_tilt": {**_ONE, "axis": "x"},
    "surface_decenter": {**_ONE, "axis": "y"},
    "element_tilt": {**_ELEMENT, "axis": "x"},
    "element_decenter": {**_ELEMENT, "axis": "y"},
}
OTHER_ROWS = {
    "radius": _ONE,
    "thickness": {"surface": 2, "limit": 0.05},
    "index": {"surface": 1, "limit": 0.001},
    "irregularity": _ONE,
    "element_roll": _ELEMENT,
}
PAIRS = [{"limit": 0.05}, {"minus": 0.0, "plus": 0.05}, {"minus": -0.05, "plus": 0.0}]


def _limits_as(row, pair):
    return {**{k: v for k, v in row.items() if k != "limit"}, **pair}


@pytest.mark.parametrize("pair", PAIRS, ids=["both", "plus", "minus"])
@pytest.mark.parametrize("kind", SIDED_ROWS)
def test_the_four_types(session, cooke, made, kind, pair):
    """Mutations: one of the four left out; the table not looked at."""
    row = {"type": kind, **_limits_as(SIDED_ROWS[kind], pair)}
    assert _mc(session, cooke, [(0, 1)], tolerances=[row]) is not None
    assert _mc(session, cooke, [(0, 1)], table={kind: pair}) is not None


@pytest.mark.parametrize("kind", OTHER_ROWS)
def test_the_other_types(session, cooke, made, kind):
    """Mutation: element_roll counted."""
    row = {"type": kind, **OTHER_ROWS[kind]}
    assert _mc(session, cooke, [(0, 1)], tolerances=[row]) is None
    pair = {"limit": OTHER_ROWS[kind]["limit"]}
    assert _mc(session, cooke, [(0, 1)], table={kind: pair}) is None


def test_the_types_of_the_check_are_optilands(session):
    """Mutation: a type spelled wrong, which would never be met."""
    assert set(tolerance.SIDE_TYPES) <= set(tolerance_registry.names())
    assert len(tolerance.SIDE_TYPES) == 4


# --- which rows ------------------------------------------------------------------


def test_no_limit_off_the_axis(session, cooke, made):
    """Mutation: asked of every row."""
    assert _mc(session, cooke, [(0, 1)], thresholds=None) is None
    assert _mc(session, cooke, [(0, 1), (1, 0)], thresholds=[None, None]) is None
    assert _mc(session, cooke, [(0, 0), (0, 1)], thresholds=[0.01, None]) is None
    assert _mc(session, cooke, [(0, 0)]) is None


def _others(**extra):
    return [_row(0, 1)] + [_row(x, y, **extra) for x, y in FOUR[1:]]


def test_the_other_side_of_another_kind_does_not_count(session, cooke, made):
    """Mutations: only the coordinates compared."""
    waves = [_row(x, y, type="rms_wavefront") for x, y in FOUR[1:]]
    assert _mc(session, cooke, [_row(0, 1), *waves]) is not None
    assert _mc(session, cooke, _others(wavelength=0.4861)) is not None
    assert _mc(session, cooke, _others(wavelength="all")) is not None
    wave = {"type": "rms_wavefront"}
    rings = [_row(0, 1, **wave), *(_row(x, y, num_rays=5, **wave) for x, y in FOUR[1:])]
    assert _mc(session, cooke, rings) is not None


def test_the_other_side_with_the_same_kind_counts(session, cooke, made):
    """Mutation: none given and the primary written out taken as two."""
    primary = float(session._get(cooke).primary_wavelength)
    assert _mc(session, cooke, _others(wavelength=primary)) is None
    rows = _rows(FOUR)
    assert _mc(session, cooke, rows, thresholds=[0.01, 0.02, 0.03, 0.04]) is None


# --- the example -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("points", "point"),
    [
        ([(0, 0.9), (0.8, 0.8)], "[0.8, 0.8]"),
        ([(0, 0.8), (0.8, 0)], "[0, 0.8]"),
        ([(0.8, 0), (0, 0.8)], "[0.8, 0]"),
        ([*FOUR, (0, 0.5)], "[0, 0.5]"),
        ([(0, 0.9), (0.5, 0.5)], "[0, 0.9]"),
    ],
    ids=["farthest", "first", "first_reversed", "lacking", "by_distance"],
)
def test_the_example(session, cooke, made, points, point):
    """Mutations: the first sent; the larger coordinate; the outermost of all; the sum
    of the two sizes.
    """
    assert _also(_mc(session, cooke, points))[0] == point


def test_the_sides_as_printed_end_the_warning(session, cooke, made):
    """Mutation: four digits in place of ten."""
    first = [(1 / 3, 0)]
    sides = _also(_mc(session, cooke, first))[1]
    back = [json.loads(s) for s in re.findall(r"\[[^]]*\]", sides)]
    assert len(back) == 3
    assert _mc(session, cooke, first + [tuple(p) for p in back]) is None


def test_a_zoom_counts_each_position(session, made):
    """Mutation: the position not looked at."""
    handle = _put(session)
    session.set_zoom(handle, _positions(GAPS, NAMES))
    assert _mc(session, handle, FOUR) is None
    assert _mc(session, handle, [(0, 1), (0, -1)]) is not None
    one = [_row(0, 1), _row(0, -1), _row(-1, 0), _row(1, 0, position=0)]
    assert _also(_mc(session, handle, one)) == ("[0, 1]", "[1, 0]")


# --- when and where --------------------------------------------------------------


def _warnings(session, handle):
    return session.tolerance_monte_carlo(
        handle, [_row(0, 1)], table=TILTS, thresholds=[0.01]
    )["warnings"]


def test_first_when_nothing_else(session, cooke, made):
    """Mutation: last."""
    made["aiming"] = "ray_aiming: x"
    assert _warnings(session, cooke) == [MC_TEXT, "ray_aiming: x"]


def test_after_time_limit_and_before_the_rest(session, made):
    """Mutations: last; always first."""
    handle = _put(session)
    session.set_zoom(handle, _positions(GAPS, NAMES))
    made["stop"], made["run"] = "max_seconds", 2
    said = _warnings(session, handle)
    assert said[0].startswith("time_limit:")
    assert said[1:] == [MC_TEXT, REFOCUS]


@pytest.mark.parametrize(
    ("stop", "run", "fraction", "said"),
    [
        ("cancelled", 0, None, False),
        ("done", 4, 0.0, False),
        ("cancelled", 2, 0.5, True),
    ],
    ids=["no_trial", "yield_0", "stopped_with_a_yield"],
)
def test_only_with_a_yield(session, cooke, made, stop, run, fraction, said):
    """Mutation: said always."""
    made.update(stop=stop, run=run, fraction=fraction)
    assert (_mc(session, cooke, [(0, 1)]) is not None) == said


def test_sensitivity_never(session, cooke, made):
    """Mutation: said there."""
    result = session.tolerance_sensitivity(cooke, [_row(0, 1)], table=TILTS)
    assert _note(result) is None
    assert result["warnings"] == []


# --- inverse, with its real run --------------------------------------------------

WAVE = {"type": "rms_wavefront", "Hx": 0, "Hy": 1, "num_rays": 3}
RADIUS = {"type": "radius", "surface": 1, "limit": 0.05}
TILT = {"type": "surface_tilt", "surface": 1, "axis": "x", "limit": 0.05}
ROLL = {"type": "element_roll", "first": 1, "last": 2, "limit": 0.05}


def _load(session, nudge):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    with numpy_backend():  # as a tool does: a lens stays on NumPy
        lens = session._get(handle)
        radius = float(lens.surfaces[1].geometry.radius)
        lens.updater.set_radius(radius * (1 + nudge), 1)
    return handle


@pytest.fixture(params=[0.0, 1e-12], ids=["as_is", "nudged"])
def moved(request, session, set_test_backend):
    return _load(session, request.param)


def _inverse(session, handle, **kwargs):
    return session.tolerance_inverse(
        handle, [WAVE], [0.1], compensator="none", **kwargs
    )


def _rows_by(monkeypatch, failed=(), stop_at=None):
    """Replace the search: the rows of ``failed`` types fail, ``stop_at`` stops."""
    seen = []

    def row(tolerancing, max_change, max_factor):
        inner = tolerancing.perturbations[0].type  # on a zoom a wrapper of them
        kind = type(getattr(inner, "members", (inner,))[0])
        seen.append(kind)
        if stop_at == len(seen):
            raise tolerance._StopRun
        bad = kind in [tolerance_registry.get(name) for name in failed]
        return {"reason": "no" if bad else None}

    monkeypatch.setattr(tolerance, "_inverse_row", row)


def test_inverse_a_tilt_with_limits(session, moved):
    """Mutation: the key of the runner left in the answer; a text of its own."""
    result = _inverse(session, moved, tolerances=[TILT])
    assert result["rows"][0]["reason"] is None
    assert _note(result) == INVERSE_TEXT
    assert set(result) == INVERSE_KEYS


@pytest.mark.parametrize("kind", SIDED_ROWS)
def test_inverse_each_of_the_four(session, cooke, monkeypatch, kind):
    """Mutation: one of the four left out of the run."""
    _rows_by(monkeypatch)
    row = {"type": kind, **SIDED_ROWS[kind]}
    assert _note(_inverse(session, cooke, tolerances=[row])) == INVERSE_TEXT


def test_inverse_a_decenter_from_the_table(session, cooke, monkeypatch):
    """Mutation: the rows looked at in place of the placed tolerances."""
    _rows_by(monkeypatch)
    result = _inverse(session, cooke, table={"surface_decenter": 0.05})
    assert _note(result) == INVERSE_TEXT


def test_inverse_stopped_before_the_tilt(session, cooke, monkeypatch):
    """Mutation: any tolerance of the four looked at, with limits or not."""
    _rows_by(monkeypatch, stop_at=2)
    result = _inverse(session, cooke, tolerances=[RADIUS, TILT])
    assert result["tolerances_covered"] == 1
    assert _note(result) is None


def test_inverse_a_failed_tilt_and_a_radius(session, cooke, monkeypatch):
    """Mutation: any row with limits taken."""
    _rows_by(monkeypatch, failed=("surface_tilt",))
    result = _inverse(session, cooke, tolerances=[RADIUS, TILT])
    assert _note(result) is None
    assert set(result) == INVERSE_KEYS


def test_inverse_a_failed_tilt_and_a_roll(session, cooke, monkeypatch):
    """Mutation: element_roll counted in the run."""
    _rows_by(monkeypatch, failed=("surface_tilt",))
    assert _note(_inverse(session, cooke, tolerances=[TILT, ROLL])) is None


@pytest.mark.parametrize(
    ("rows", "table", "said"),
    [
        ([{"type": "surface_decenter", **SIDED_ROWS["surface_decenter"]}], None, True),
        ([{"type": "element_tilt", **SIDED_ROWS["element_tilt"]}], None, True),
        (None, {"surface_tilt": 0.05}, True),
        ([RADIUS, TILT], None, False),
    ],
    ids=["decenter", "element_tilt", "table", "radius"],
)
def test_inverse_on_a_zoom(session, monkeypatch, rows, table, said):
    """Mutations: the type of a zoom's tolerance looked at as it stands; every wrapped
    tolerance taken for a tilt. The tilt beside the radius fails, so it has no limits.
    """
    _rows_by(monkeypatch, failed=("surface_tilt",) if rows and not said else ())
    handle = _put(session)
    session.set_zoom(handle, _positions(GAPS, NAMES))
    result = _inverse(session, handle, tolerances=rows, table=table)
    assert _note(result) == (INVERSE_TEXT if said else None)


def _limited(session, handle, points, changes):
    return _note(
        session.tolerance_inverse(
            handle, _rows(points), changes, tolerances=[TILT], compensator="none"
        )
    )


def test_inverse_takes_its_limits(session, cooke, monkeypatch):
    """Mutation: a limit for every row at the call."""
    _rows_by(monkeypatch)
    assert _limited(session, cooke, [(0, 0), (0, 1)], [0.1, None]) is None
    assert _limited(session, cooke, FOUR, [0.1] * 4) is None
    note = _limited(session, cooke, FOUR, [0.1, 0.1, 0.1, None])
    assert _also(note) == ("[0, 1]", "[1, 0]")


def test_inverse_takes_the_primary_wavelength(session, cooke, monkeypatch):
    """Mutation: another value than the primary at the call."""
    _rows_by(monkeypatch)
    primary = float(session._get(cooke).primary_wavelength)
    written = [_row(0, 1, wavelength=primary), *FOUR[1:]]
    assert _limited(session, cooke, written, [0.1] * 4) is None
    other = [_row(0, 1, wavelength=0.4861), *FOUR[1:]]
    assert _limited(session, cooke, other, [0.1] * 4) is not None


# --- real builds -----------------------------------------------------------------

BOTH = {"surface_tilt": 0.1, "surface_decenter": 0.05}
THRESHOLD = 0.016


def _built(session, handle, points):
    rows = _rows(points)
    return session.tolerance_monte_carlo(
        handle,
        rows,
        table=BOTH,
        trials=20,
        seed=3,
        thresholds=[THRESHOLD] * len(rows),
    )


def test_the_sides_of_the_text_lower_the_yield(session, moved):
    one = _built(session, moved, [(0, 1)])
    sides = _also(_note(one))[1]
    added = [tuple(json.loads(s)) for s in re.findall(r"\[[^]]*\]", sides)]
    four = _built(session, moved, [(0, 1), *added])
    assert _note(four) is None
    assert four["yield"]["fraction"] < one["yield"]["fraction"]


def _silent(*args, **kwargs):
    return None


@pytest.mark.parametrize("tool", ["monte_carlo", "inverse"])
def test_no_number_changes(session, moved, monkeypatch, tool):
    """Mutation: a number touched where the warning is put in."""

    def call():
        if tool == "inverse":
            return _inverse(session, moved, tolerances=[TILT])
        return _built(session, moved, [(0, 1)])

    said = call()
    monkeypatch.setattr(sess, "_one_side_warning", _silent)
    silent = call()
    assert _note(said) is not None
    assert _note(silent) is None
    for result in (said, silent):
        del result["run_time_s"]
        result["warnings"] = [w for w in result["warnings"] if w[:9] != "one_side:"]
    assert said == silent


# --- the texts -------------------------------------------------------------------


def _flat(text):
    return " ".join(text.split())


def test_the_texts_say_it():
    """Mutation: the sentence left out."""
    for tool in ("tolerance_monte_carlo", "tolerance_inverse"):
        doc = _flat(inspect.getdoc(getattr(DesignSession, tool)))
        assert "``one_side``" in doc, tool
        assert "all four sides ([0, 1] also as [-1, 0], [0, -1] and [1, 0]" in doc
    assert "one_side" not in inspect.getdoc(DesignSession.tolerance_sensitivity)
    assert (
        "For a yield, and for the limits of tilts and decenters, give every field off "
        "the axis on all four sides ([0, 1] also as [-1, 0], [0, -1] and [1, 0]; a "
        "corner in all four corners): one side alone can read far too good."
    ) in _flat(_SKILL.read_text(encoding="utf-8"))
