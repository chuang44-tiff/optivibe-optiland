"""A run thrown away for a crossing air gap says why.

A floor of the lens given back also no longer says to run again. Each test names
the mutation it catches.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

pytest.importorskip("mcp")

from test_edge_floors import (  # noqa: E402
    _dummy,
    _floor_notes,
    _not_kept,
    _steeper,
    _traced_edge,
)
from test_two_stage_floors import (  # noqa: E402
    BEST,
    WORSE,
    _play,
    _run,
    _set,
    _stage,
)
from test_zoom import _zoom  # noqa: E402
from test_zoom_optimize import RADIUS_1, TRACK, _stub  # noqa: E402
from test_zoom_optimize import _run as _run_zoom  # noqa: E402

from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design import optimize as opt  # noqa: E402
from optivibe_optiland.design.result import Check  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

NO_FLOOR = (
    "air_crossed: floors had no min_edge_air, so no floor held the edges of the "
    "air gaps."
)
PENALTY = (
    "air_crossed: min_edge_air is a penalty, read at another beam size than this "
    "check, usually that of the start."
)
AIR = "edge_thickness_air_s2"
GLASS = "edge_thickness_s1"


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _crossing(session, floors):
    """A real run that closes the air gap behind surface 2 of a CookeTriplet."""
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    lens = session._get(handle)
    gap = float(lens.surfaces[2].thickness)
    result = session.optimize(
        handle,
        [{"type": "thickness", "surface": 2, "min": 0.05, "max": 2 * gap}],
        [
            {
                "name": "total_track",
                "target": float(lens.total_track) - gap + 0.1,
                "weight": 1,
            }
        ],
        floors=floors,
        maxiter=60,
        max_seconds=20,
    )
    json.dumps(result, allow_nan=False)
    return result


def _outcomes(monkeypatch):
    seen = []
    real = ses.optimize_and_verify

    def spy(*args, **kwargs):
        seen.append(real(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(ses, "optimize_and_verify", spy)
    return seen


def _fail_report(monkeypatch, names, at_call=1):
    """``verify_system`` of the run fails the checks ``names``, at one call, or
    at every call when ``at_call`` is None.

    A passing check stands in front of them.
    """
    real = opt.verify_system
    calls = []

    def fails(*args, **kwargs):
        report = real(*args, **kwargs)
        calls.append(1)
        if at_call is not None and len(calls) != at_call:
            return report
        passed = Check("scope", "pass", "stub")
        checks = (passed, *(Check(name, "fail", "stub") for name in names))
        return dataclasses.replace(report, verdict="fail", why="stub", checks=checks)

    monkeypatch.setattr(opt, "verify_system", fails)


def _crossed(result):
    return [w for w in result["warnings"] if w.startswith("air_crossed")]


@pytest.mark.usefixtures("first_pass_alone")
def test_a_crossed_air_gap_of_a_real_run_is_explained(session, monkeypatch):
    """Mutations: the helper not called; the field not filled; the text last; every
    check of the report named, not only the failing ones.
    """
    outcomes = _outcomes(monkeypatch)
    result = _crossing(session, "default")
    assert result["verdict"] == "fail"
    assert result["why"].startswith(
        "the optimized lens does not verify (fail): air space s2-s3 edge "
    )
    assert result["why"].endswith("; restored")
    warns = result["warnings"]
    assert _crossed(result) == [NO_FLOOR]
    at = warns.index(NO_FLOOR)
    assert warns[at - 1].startswith("floor_violation:")
    assert warns[at - 1].endswith(", and no variable can change it")
    assert warns[at + 1].startswith("stop_frozen:")
    (outcome,) = outcomes
    assert outcome.failed_checks == (AIR,)


@pytest.mark.parametrize(
    ("floors", "text"),
    [
        (None, NO_FLOOR),
        ("default", NO_FLOOR),
        ({"min_center_air": 0.01}, NO_FLOOR),
        ({"min_center_air": 0.01, "min_edge_air": 0.2}, PENALTY),
    ],
    ids=["null", "default", "dict_without", "dict_with"],
)
def test_the_text_follows_the_floors(session, monkeypatch, floors, text):
    """Mutations: only a dict asked for min_edge_air; the two texts swapped."""
    # every call: a second pass must not verify where the first did not
    _fail_report(monkeypatch, (AIR,), at_call=None)
    assert _crossed(_crossing(session, floors)) == [text]


@pytest.mark.parametrize(
    ("names", "texts"),
    [
        ((GLASS,), []),
        ((GLASS, AIR, "edge_thickness_air_s4"), [NO_FLOOR]),
    ],
    ids=["glass", "glass_and_two_air"],
)
def test_one_text_and_only_for_an_air_gap(session, monkeypatch, names, texts):
    """Mutations: any failed check gives it; only the first check looked at; one
    text per check.
    """
    _fail_report(monkeypatch, names)
    result = _crossing(session, None)
    assert result["verdict"] == "fail"
    assert _crossed(result) == texts


def _two_stages(session, monkeypatch, light, firm, checks):
    """Play both stages; ``checks`` are each one's failed checks."""
    _play(monkeypatch, light, firm)
    fake = ses.optimize_and_verify
    pending = iter(checks)

    def with_checks(*args, **kwargs):
        outcome = fake(*args, **kwargs)
        return dataclasses.replace(outcome, failed_checks=next(pending))

    monkeypatch.setattr(ses, "optimize_and_verify", with_checks)
    chosen = []
    real = ses._choose

    def spy(*args, **kwargs):
        chosen.append(real(*args, **kwargs))
        return chosen[-1]

    monkeypatch.setattr(ses, "_choose", spy)
    result = _run(session)
    (staged,) = chosen
    return result, staged.outcome.failed_checks


def test_both_stages_fail_the_last_for_an_air_gap(session, monkeypatch):
    stage = _stage(_set(t6=BEST), kept=False)
    result, failed = _two_stages(
        session, monkeypatch, stage, stage, [(GLASS,), (AIR,)]
    )
    assert result["verdict"] == "fail"
    assert failed == (AIR,)
    assert _crossed(result) == [NO_FLOOR]


def test_only_the_light_stage_fails_for_an_air_gap(session, monkeypatch):
    result, failed = _two_stages(
        session,
        monkeypatch,
        _stage(kept=False),
        _stage(_set(t6=BEST)),
        [(AIR,), ()],
    )
    assert result["verdict"] == "pass"
    assert failed == ()
    assert _crossed(result) == []


def test_the_light_lens_does_not_stand_and_the_firm_fails(session, monkeypatch):
    """Mutation: the last stage's checks left on the chosen outcome."""
    result, failed = _two_stages(
        session,
        monkeypatch,
        _stage(_set(t6=WORSE)),
        _stage(kept=False),
        [(), (AIR,)],
    )
    assert result["verdict"] == "fail"
    assert result["why"].startswith("neither the image")
    assert failed == ()
    assert _crossed(result) == []


def test_the_light_lens_stands_and_the_firm_fails(session, monkeypatch):
    """Mutations: the last stage's checks left on the chosen outcome; cleared only
    where no lens is chosen.
    """
    result, failed = _two_stages(
        session,
        monkeypatch,
        _stage(_set(t6=BEST)),
        _stage(kept=False),
        [(), (AIR,)],
    )
    assert result["verdict"] == "pass"
    assert failed == ()
    assert _crossed(result) == []


def test_a_zoom_has_the_checks_of_its_position_and_no_text(session, monkeypatch):
    """Mutations: not passed in the branch of positions; the helper called on a
    zoom.
    """
    handle = _zoom(session)
    outcomes = _outcomes(monkeypatch)
    _stub(monkeypatch, lambda problem: None)
    _fail_report(monkeypatch, (AIR,), at_call=2)
    answer = _run_zoom(session, handle, [RADIUS_1], operands=[TRACK])
    assert answer["verdict"] == "fail"
    assert answer["why"].startswith("position mid does not verify")
    (outcome,) = outcomes
    assert outcome.failed_checks == (AIR,)
    assert _crossed(answer) == []


def test_a_dummy_gap_of_a_lens_given_back_keeps_its_ending(session, monkeypatch):
    """Mutation: ``restored`` asked before the dummy."""
    lens = _dummy()
    value = _traced_edge(lens, 2)
    result = _not_kept(
        session,
        monkeypatch,
        lens,
        [{"type": "radius", "surface": 3}, {"type": "radius", "surface": 1}],
        {"min_edge_air": 0.5},
        _steeper,
    )
    assert [n for n in _floor_notes(result) if n.startswith("floor_violation")] == [
        f"floor_violation: the gap after surface 2 is {value:.4g} mm, under its "
        "edge floor 0.5 mm; the gap has no thickness variable, so nothing held "
        "this floor"
    ]


def test_the_docstring_names_the_warning():
    text = " ".join(DesignSession.optimize.__doc__.split())
    assert "``air_crossed``" in text
    assert "a run thrown away because an air gap closed" in text
