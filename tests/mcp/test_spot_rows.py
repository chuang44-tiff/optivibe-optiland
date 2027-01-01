"""optimize recommends the default merit over rms_spot_size rows.

The ``spot_rows`` warning changes no run. The mutations these tests catch are
named in each test.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mcp")

import optiland.backend as be  # noqa: E402
from optiland.optimization import CancelToken  # noqa: E402

from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design import optimize as opt  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_watch_events import _FakeResult  # noqa: E402
from test_zoom import _base, _positions, _put  # noqa: E402

TEXT = (
    "spot_rows: each rms_spot_size row gives the optimizer a single number. For "
    'the image use default_merit {"kind": "spot"}: it gives every ray, and on four '
    "sample lenses it ended better than such rows for each color. Keep "
    "rms_spot_size with max as a limit. Tell the user."
)
# the CookeTriplet has 8 surfaces: the image is 7
ROW = {
    "name": "rms_spot_size",
    "surface_number": -1,
    "Hx": 0.0,
    "Hy": 0.0,
    "num_rays": 3,
    "wavelength": 0.55,
}
TARGET = {**ROW, "target": 0.0}
F2 = {"name": "f2", "target": 50.0}
RADII = [{"type": "radius", "surface": s} for s in (1, 6)]
# a curvature, and the gap of the CookeTriplet that starts under its full default
# floor
CHEAP_VARS = [{"type": "radius", "surface": 1}, {"type": "thickness", "surface": 3}]


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


def _strict(result):
    json.dumps(result, allow_nan=False)
    return result


def _said(warnings):
    return [w for w in warnings if w.startswith("spot_rows:")]


def _dry(session, operands, default_merit=None, floors=None):
    return _strict(
        session.optimize(
            _cooke(session),
            RADII,
            operands,
            floors=floors,
            default_merit=default_merit,
            dry_run=True,
        )
    )


def _replace_outcome(monkeypatch, **changes):
    """Run the real optimizer, then overwrite fields of what it reports."""
    real = ses.optimize_and_verify

    def run(*args, **kwargs):
        return dataclasses.replace(real(*args, **kwargs), **changes)

    monkeypatch.setattr(ses, "optimize_and_verify", run)


# --- the text, and which rows ask for it -----------------------------------------


@pytest.mark.parametrize(
    "operands",
    [
        [TARGET],
        [{**ROW, "target": 0.01}],
        [F2, TARGET, {**ROW, "max": 0.5}],
        [{**TARGET, "wavelength": "all"}],
        [{**TARGET, "surface_number": 7}],
        [TARGET, {**TARGET, "Hy": 1.0}],
    ],
    ids=[
        "alone",
        "target above 0",
        "beside others",
        "all colors",
        "image index",
        "two rows",
    ],
)
def test_a_target_row_on_the_image_is_answered(session, set_test_backend, operands):
    """Mutations: the truth of the target asked in place of None; the text; one
    warning per row."""
    assert _said(_dry(session, operands)["warnings"]) == [TEXT]


@pytest.mark.parametrize(
    ("operands", "default_merit"),
    [
        ([TARGET], {"kind": "spot"}),
        ([TARGET], {"kind": "wavefront"}),
        ([{**ROW, "max": 0.5}], None),
        ([{**ROW, "min": 0.001}], None),
        ([{**ROW, "min": 0.001, "max": 0.5}], None),
        ([{**TARGET, "surface_number": 3}], None),
        ([{**TARGET, "surface_number": 6}], None),
        ([{**TARGET, "surface_number": -2}], None),
        (
            [
                F2,
                {
                    "name": "real_y_intercept",
                    "surface_number": -1,
                    "Hx": 0.0,
                    "Hy": 0.0,
                    "Px": 0.0,
                    "Py": 1.0,
                    "wavelength": 0.55,
                    "target": 0.0,
                },
            ],
            None,
        ),
    ],
    ids=[
        "default spot",
        "default wavefront",
        "max",
        "min",
        "min and max",
        "surface 3",
        "surface before the image",
        "surface -2",
        "no such row",
    ],
)
def test_other_merits_say_nothing(
    session, set_test_backend, operands, default_merit
):
    """Mutations: default merit not looked at; limits taken as merit; any
    surface taken; any negative number taken; any operand name taken."""
    assert _said(_dry(session, operands, default_merit)["warnings"]) == []


# --- a real run says it once, in front -------------------------------------------


# the Cooke starts with 1.0 mm there
GLASS = {"min_center_glass": 1.5}


@pytest.mark.parametrize("kept", [True, False], ids=["kept", "not kept"])
@pytest.mark.parametrize("floors", [None, GLASS], ids=["no floors", "floors"])
def test_a_run_says_it_once_and_first(session, monkeypatch, floors, kept):
    """Mutations: set only where the floors are; on a kept run only; after
    floor_start."""
    if not kept:
        _replace_outcome(monkeypatch, verdict="fail")
    handle = _cooke(session)
    # off the optimum, so that the run is kept for a real step and not for the
    # last digit of the merit
    session.set_surface(handle, 1, radius=_COOKE_RADIUS * 1.01)
    result = _strict(
        session.optimize(
            handle,
            CHEAP_VARS,
            [TARGET],
            floors=floors,
            maxiter=5,
        )
    )
    assert result["verdict"] == ("pass" if kept else "fail"), result["why"]
    assert _said(result["warnings"]) == [TEXT]
    assert result["warnings"][0] == TEXT
    assert result["warnings"][1].startswith("spot_pattern:")
    if floors is not None:
        assert result["warnings"][2].startswith("floor_start:")


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry run", "real run"])
def test_a_stale_height_note_stays_in_front(session, monkeypatch, dry_run):
    """Mutation: spot_rows put in front of floor_heights_stale, in either run."""
    monkeypatch.setattr(
        ses, "_set_edge_heights", lambda lens: "floor_heights_stale: boom"
    )
    result = _strict(
        session.optimize(
            _cooke(session), RADII, [TARGET], maxiter=5, dry_run=dry_run
        )
    )
    assert result["warnings"][0].startswith("floor_heights_stale: boom")
    assert result["warnings"][1] == TEXT


# --- a dry run -------------------------------------------------------------------


def test_a_dry_run_without_floors_says_it_once(session, set_test_backend):
    """Mutation: left out of the dry run."""
    assert _said(_dry(session, [TARGET])["warnings"]) == [TEXT]


# --- a ramp says it once, in front -----------------------------------------------


def _ramp(session, target, **kwargs):
    kwargs.setdefault("floors", None)
    return _strict(
        session.ramp_aperture(
            _cooke(session),
            target,
            kwargs.pop("variables", RADII),
            [TARGET],
            step=1,
            min_step=1,
            maxiter=100,
            **kwargs,
        )
    )


@pytest.mark.parametrize(
    ("case", "target", "outcomes"),
    [
        ("one", 11.0, ["accepted"]),
        ("two", 12.0, ["accepted", "accepted"]),
        ("none", 11.0, ["rejected"]),
        ("stopped", 11.0, []),
    ],
)
def test_a_ramp_says_it_once_and_first(session, monkeypatch, case, target, outcomes):
    """Mutations: filtered for floor_start only; said by each step; only when a
    step was accepted."""
    if case == "none":
        _replace_outcome(monkeypatch, verdict="fail")
    if case == "stopped":
        token = CancelToken()
        token.cancel()
        monkeypatch.setattr(ses, "_new_cancel_token", lambda: token)
    result = _ramp(session, target)
    assert [step["outcome"] for step in result["steps"]] == outcomes
    assert _said(result["warnings"]) == [TEXT]
    assert result["warnings"][0] == TEXT


def test_a_ramp_says_it_before_floor_start(session):
    """Mutation: the two handed on in the other order."""
    result = _ramp(session, 11.0, variables=CHEAP_VARS, floors="default")
    assert result["warnings"][0] == TEXT
    assert result["warnings"][1].startswith("spot_pattern:")
    assert result["warnings"][2].startswith("floor_start:")
    assert _said(result["warnings"]) == [TEXT]


# --- a zoom ----------------------------------------------------------------------


def _zoomed(session):
    """The three-group zoom whose track moves, so a later warning follows."""
    lens = _base()
    lens.updater.set_thickness(30.0, 7)
    lens.updater.update()
    handle = _put(session, lens)
    session.set_zoom(handle, _positions([(8.0, 17.0), (12.0, 14.0), (20.0, 5.0)]))
    return handle


def _zoom_run(session, monkeypatch, kept, operands, default_merit=None):
    """One stubbed zoom run that ends with a warning of its own."""

    def fake(problem, method, **kwargs):
        if not kept:
            (var,) = problem.variables
            var.update(float(np.ravel(be.to_numpy(var.value))[0]) * 0.6)
        problem.update_optics()
        return _FakeResult()

    monkeypatch.setattr(opt, "minimize", fake)
    _replace_outcome(monkeypatch, warnings=("later",))
    result = _strict(
        session.optimize(
            _zoomed(session),
            [{"type": "radius", "surface": 1}],
            operands,
            floors=None,
            default_merit=default_merit,
        )
    )
    assert result["verdict"] == ("pass" if kept else "fail"), result["why"]
    return result["warnings"]


@pytest.mark.parametrize("position", [None, 1], ids=["every position", "one"])
@pytest.mark.parametrize("kept", [True, False], ids=["kept", "not kept"])
def test_a_zoom_says_it_after_zoom_run(
    session, monkeypatch, numpy_entry, kept, position
):
    """Mutations: left out; on a kept run only; put last."""
    row = {**TARGET, "position": position}
    warnings = _zoom_run(session, monkeypatch, kept, [row])
    assert warnings[0].startswith("zoom_run:")
    assert warnings[1] == TEXT
    assert "later" in warnings[2:]
    assert _said(warnings) == [TEXT]


def test_a_zoom_row_names_the_image_by_its_index(session, monkeypatch, numpy_entry):
    """Mutations: one less or 0 passed as the number of surfaces; 7 written in
    place of the last index."""
    # the three-group lens has 9 surfaces: the image is 8
    row = {**TARGET, "surface_number": 8}
    assert _said(_zoom_run(session, monkeypatch, True, [row])) == [TEXT]


def test_a_zoom_with_a_default_merit_says_nothing(session, monkeypatch, numpy_entry):
    warnings = _zoom_run(session, monkeypatch, True, [TARGET], {"kind": "spot"})
    assert _said(warnings) == []


# --- the texts -------------------------------------------------------------------

_SKILL = Path(__file__).parents[2] / "skills" / "optiland-design"


@pytest.mark.parametrize(
    ("thing", "phrase"),
    [
        (
            DesignSession.optimize,
            "For the image use default_merit. Without it an rms_spot_size row with "
            "a target on the image is answered with a spot_rows warning; one with "
            "max only is a limit.",
        ),
        (DesignSession.optimize, "(among them ``spot_rows``, see ``operands``"),
        (
            DesignSession.optimize,
            "in order: an optional ``rim``; ``zoom_run``; ``floor_heights_stale`` when "
            "the beam was not traced at every position; ``spot_rows`` as for ``operands``",
        ),
        (
            DesignSession.ramp_aperture,
            "an optional ``rim`` first, then ``spot_rows`` and ``floor_start`` of "
            "the starting lens, also when no step was accepted",
        ),
        (
            _SKILL / "references" / "merit-and-optimization.md",
            'For the image use `default_merit` `{"kind": "spot"}` or '
            '`{"kind": "wavefront"}` in `optimize`; `rms_spot_size` with `max` is a '
            "limit beside it.",
        ),
        (
            _SKILL / "SKILL.md",
            'with `default_merit` `{"kind": "spot"}` or `{"kind": "wavefront"}` '
            "for the image and `rms_spot_size` with `max` as a limit beside it",
        ),
        (
            _SKILL / "SKILL.md",
            "Run one of Optiland's own analyses on the lens. For the spot size a "
            "criterion judges, use `rms_spot_um` of `evaluate`: it counts every part "
            "of the pupil by its area.",
        ),
        (
            _SKILL / "references" / "grading-and-acceptance.md",
            "The two also sample the pupil differently; criteria are graded by "
            "`rms_spot_um`.",
        ),
    ],
    ids=[
        "operands",
        "returns",
        "returns zoom",
        "ramp",
        "reference",
        "skill step 5",
        "skill analyze",
        "grading",
    ],
)
def test_the_texts_recommend_the_default_merit(thing, phrase):
    """Mutation: each phrase left out."""
    text = (
        thing.read_text(encoding="utf-8")
        if isinstance(thing, Path)
        else inspect.getdoc(thing)
    )
    assert phrase in " ".join(text.split())


# --- a ray pattern for the rows that name none -----------------------------------

#: CookeTriplet's first radius
_COOKE_RADIUS = 22.01359


def _pattern(warnings):
    return [w for w in warnings if w.startswith("spot_pattern:")]


def _filled(rows: str, number: str) -> str:
    return (
        f'spot_pattern: operands {rows} name no ray pattern: "uniform" with num_rays '
        f"{number} is used, an even pattern over the pupil. To keep a num_rays under "
        "12, name the distribution."
    )


def _few(rows: str) -> str:
    return (
        f"spot_pattern: operands {rows}: so few rays can lower the merit and enlarge "
        'the spot. Use "uniform" with num_rays 12, and compare rms_spot_um before '
        "and after."
    )


def _rays(count, **more) -> dict:
    return {**TARGET, "num_rays": count, **more}


def _built(monkeypatch) -> list[dict]:
    """Note the inputs of every rms_spot_size row added to a problem."""
    seen: list[dict] = []
    real = ses.OptimizationProblem.add_operand

    def add(self, *args, **kwargs):
        if kwargs.get("operand_type") == "rms_spot_size":
            data = kwargs["input_data"]
            seen.append({k: v for k, v in data.items() if k != "optic"})
        return real(self, *args, **kwargs)

    monkeypatch.setattr(ses.OptimizationProblem, "add_operand", add)
    return seen


@pytest.mark.parametrize(
    "pattern", [{}, {"distribution": None}], ids=["absent", "null"]
)
@pytest.mark.parametrize(
    ("given", "used"), [(1, 12), (6, 12), (11, 12), (12, 12), (13, 13), (20, 20)]
)
def test_a_row_without_a_pattern_is_filled(session, monkeypatch, given, used, pattern):
    """Mutations: not filled; filled without the floor of 12; 12 for every row."""
    # the count is of the run's problem; merit_now builds its own
    monkeypatch.setattr(ses, "_merit_now", lambda *args: None)
    built = _built(monkeypatch)
    rows = [_rays(given, **pattern)]
    before = [dict(row) for row in rows]
    warnings = _dry(session, rows)["warnings"]
    (inputs,) = built
    assert (inputs["distribution"], inputs["num_rays"]) == ("uniform", used)
    assert rows == before
    assert _pattern(warnings) == [_filled("[0]", str(used))]


def _outcome(session, row) -> str:
    try:
        result = _dry(session, [row])
    except ValueError as exc:
        return str(exc)
    return json.dumps([result["failing_gate"], result["gates"], result["warnings"]])


@pytest.mark.parametrize("pattern", [{}, {"distribution": "hexapolar"}])
@pytest.mark.parametrize("count", [True, 0, -1, 6.0, "bad"])
def test_a_num_rays_that_is_no_count_is_left_as_before(
    session, monkeypatch, count, pattern
):
    """Mutations: a bool or a float counted; 0 or less filled or warned of."""
    row = _rays(count, **pattern)
    now = _outcome(session, row)
    monkeypatch.setattr(ses, "_spot_patterns", lambda ops: (ops, []))
    assert now == _outcome(session, row)
    assert "spot_pattern" not in now


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        ([_rays(12)], [_filled("[0]", "12")]),
        ([_rays(20)], [_filled("[0]", "20")]),
        ([_rays(20), _rays(20, Hy=1.0)], [_filled("[0, 1]", "20")]),
        ([_rays(20), _rays(12, Hy=1.0)], [_filled("[0, 1]", "12 to 20")]),
        ([F2, _rays(3)], [_filled("[1]", "12")]),
        ([_rays(7, distribution="hexapolar")], [_few("[0]")]),
        ([_rays(8, distribution="hexapolar")], []),
        ([_rays(5, distribution="uniform")], [_few("[0]")]),
        ([_rays(6, distribution="uniform")], []),
        ([{**ROW, "max": 0.5, "distribution": "uniform"}], [_few("[0]")]),
        (
            [F2, _rays(3, distribution="hexapolar"), _rays(3, Hy=1.0)],
            [_filled("[2]", "12"), _few("[1]")],
        ),
    ],
    ids=[
        "12",
        "20",
        "both 20",
        "12 and 20",
        "behind f2",
        "hexapolar 7",
        "hexapolar 8",
        "uniform 5",
        "uniform 6",
        "a limit",
        "both kinds",
    ],
)
def test_the_pattern_warnings(session, rows, expected):
    """Mutations: a limit of 8 or 6 off by one; numbers not the caller's; the two
    in the other order; the smallest and largest num_rays not named."""
    assert _pattern(_dry(session, rows)["warnings"]) == expected


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry run", "real run"])
def test_it_is_said_once_behind_spot_rows(session, dry_run):
    result = _strict(
        session.optimize(
            _cooke(session), RADII, [TARGET], floors=None, maxiter=5, dry_run=dry_run
        )
    )
    assert result["warnings"][:2] == [TEXT, _filled("[0]", "12")]
    assert _pattern(result["warnings"]) == [_filled("[0]", "12")]


def test_a_zoom_says_it_once(session, monkeypatch, numpy_entry):
    built = _built(monkeypatch)
    warnings = _zoom_run(session, monkeypatch, True, [{**TARGET, "position": 1}])
    assert warnings[1:3] == [TEXT, _filled("[0]", "12")]
    assert _pattern(warnings) == [_filled("[0]", "12")]
    assert built and {row["distribution"] for row in built} == {"uniform"}


def test_a_ramp_says_it_once_and_fills_every_step(session, monkeypatch):
    """Mutations: not handed on from the dry run; said by each step too."""
    # the count is of the run's problem; merit_now builds its own
    monkeypatch.setattr(ses, "_merit_now", lambda *args: None)
    built = _built(monkeypatch)
    result = _ramp(session, 12.0)
    assert [step["outcome"] for step in result["steps"]] == ["accepted"] * 2
    assert result["warnings"][:2] == [TEXT, _filled("[0]", "12")]
    assert _pattern(result["warnings"]) == [_filled("[0]", "12")]
    # the dry run of the start and the two steps
    assert [(r["distribution"], r["num_rays"]) for r in built] == [("uniform", 12)] * 3


def test_a_filled_row_is_the_row_written_out(session):
    """Mutation: another pattern or another number built than said."""

    def merit(row):
        handle = _cooke(session)
        result = session.optimize(handle, RADII, [row], floors=None, maxiter=1)
        return result["merit_before"]

    written = merit(_rays(3, distribution="uniform", num_rays=12))
    assert merit(_rays(3)) == written
    assert merit(_rays(3, distribution="hexapolar")) != written


def test_wavefront_rows_are_left_as_they_are():
    """Mutation: the operand's name not asked."""
    ops = [
        {"name": name, "inputs": {"num_rays": 3}}
        for name in ("rms_wavefront_all", "OPD_difference")
    ]
    rows, warns = ses._spot_patterns(ops)
    assert rows == ops and warns == []


def test_the_double_gauss_ends_with_a_small_spot(session):
    """Hexapolar with 6 rays ends at 10.35 um on these rows, the start is 24.5."""
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    lens = session._get(handle)
    radii = [
        {"type": "radius", "surface": number}
        for number in range(1, len(lens.surfaces) - 1)
        if number != lens.surfaces.stop_index
        and np.isfinite(float(be.to_numpy(lens.surfaces[number].geometry.radius)))
    ]
    colors = [float(wave.value) for wave in lens.wavelengths.wavelengths]
    rows = [{"name": "f2", "target": float(be.to_numpy(lens.paraxial.f2()))}]
    rows += [
        _rays(6, Hy=height, wavelength=color, weight=10 / len(colors) ** 0.5)
        for height in (0.0, 0.7, 1.0)
        for color in colors
    ]
    result = session.optimize(handle, radii, rows, floors=None, max_seconds=200)
    assert result["verdict"] == "pass", result["why"]
    spots = session.evaluate(handle, ["rms_spot_um"], [0.0, 0.7, 1.0])["rows"]
    assert np.sqrt(np.mean([row["value"] ** 2 for row in spots])) < 9.5
