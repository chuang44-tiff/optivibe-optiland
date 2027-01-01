"""A kept run of ``optimize`` and ``ramp_aperture`` is checked once more, at the rim.

The small lenses here are sound at their beam (a semi-diameter of 3 mm) and, where
a test says so, not at a rim of 3.5 mm. A run moves only the image gap, so the
edges are those the test wrote, unless the run is played by a stand-in that moves
a lens as the test says. Each test names the mutation it catches.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace

import pytest

pytest.importorskip("mcp")

import test_second_pass as passes  # noqa: E402
from test_rim_on_lens import RIM, _lens  # noqa: E402
from test_two_stage_floors import _play as _play_stages  # noqa: E402
from test_two_stage_floors import _set, _stage  # noqa: E402

from optivibe_optiland import assess  # noqa: E402
from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

play, _r = passes.play, passes._r

INF = math.inf
SPOT = {"kind": "spot", "rings": 2}
UNSOUND = "the lens verifies at the beam, not at the rim"
#: two biconvex faces of R 15 mm: an edge of t - 0.61 mm at 3 mm, t - 0.83 at 3.5
THIN, THICK = 0.7, 1.5
SENTENCE = (
    "Floors hold edges at the beam, where this edge is larger than at the rim: "
    "take X larger than it is there, and larger again if this warning comes back."
)


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _element(t=THIN):
    return _lens((15.0, t, 1.5), (-15.0, 20.0, None))


def _two_elements():
    """Both glass edges fail at the rim, by different amounts."""
    rows = ((15.0, 0.7, 1.5), (-15.0, 2.0, None))
    return _lens(*rows, (15.0, 0.5, 1.5), (-15.0, 20.0, None))


def _air():
    """Two faces that bulge into an air gap of 0.7 mm: 0.09 mm at 3, -0.13 at 3.5."""
    rows = ((INF, 3.0, 1.5), (15.0, 0.7, None))
    return _lens(*rows, (-15.0, 3.0, 1.5), (INF, 20.0, None))


def _unmade():
    """A face of R 3.2 mm has a sag at the beam of 3 mm and none at the rim."""
    return _lens((3.2, 4.0, 1.5), (INF, 10.0, None))


def _free_stop():
    """A hollow face of R -3.2 mm, 0.1 mm behind a free stop: two shape warnings."""
    rows = ((INF, 0.1, None), (-3.2, 3.0, 1.5), (INF, 20.0, None))
    return _lens(*rows)


def _put(session, lens, rim=RIM):
    handle = session._store(lens)["handle"]
    if rim is not None:
        session.set_system(handle, rim=dict(rim))
    return handle


def _image_gap(session, handle):
    return len(session._get(handle).surfaces) - 2


def _run(session, handle, **extra):
    extra.setdefault("floors", None)
    extra.setdefault("maxiter", 20)
    extra.setdefault("default_merit", SPOT)
    gap = _image_gap(session, handle)
    result = session.optimize(handle, [{"type": "thickness", "surface": gap}], **extra)
    json.dumps(result, allow_nan=False)
    return result


def _run_still(session, handle, **extra):
    """A run that is kept and moves nothing: f2 does not hang on the image gap.

    For the diverging lenses here, whose image gap a spot merit would turn
    negative.
    """
    f2 = float(session._get(handle).paraxial.f2())
    at = {"position": 0} if handle in session._zooms else {}
    return _run(
        session,
        handle,
        default_merit=None,
        operands=[{"name": "f2", "target": f2, **at}],
        **extra,
    )


def _rim_warnings(result):
    return [w for w in result["warnings"] if w.startswith("rim:")]


def _failing(session, handle):
    """The whys of the checks ``verify_lens`` fails now, in order."""
    report = session.verify_lens(handle)
    return [c["why"] for c in report["checks"] if c["status"] != "pass"]


def _to_send(said):
    """The floors a ``rim`` warning names, X replaced by 0.5."""
    (found,) = re.findall(r"floors=(\{[^}]*\})", said)
    return json.loads(found.replace(": X", ": 0.5"))


def _count_checks(monkeypatch):
    """Count the checks of ``verify_lens``, by the rim each is given."""
    seen = []
    real = assess.design_verify.verify_system

    def spy(*args, **kwargs):
        seen.append(kwargs.get("rim"))
        return real(*args, **kwargs)

    monkeypatch.setattr(assess.design_verify, "verify_system", spy)
    return seen


def _after_run(monkeypatch, change):
    """Change the outcome of every run as ``change`` says."""
    real = ses.optimize_and_verify

    def run(*args, **kwargs):
        return change(real(*args, **kwargs))

    monkeypatch.setattr(ses, "optimize_and_verify", run)


def _thrown_away(outcome):
    return replace(outcome, verdict="fail", why="the stand-in says no; restored")


# --- the verdict, ``why`` and the warning ---------------------------------------


def test_a_kept_lens_that_fails_at_the_rim_is_kept_and_told(session):
    """Caught: the run thrown away; ``why`` as today; the warning last."""
    handle = _put(session, _element())
    gap = _image_gap(session, handle)
    before = float(session._get(handle).surfaces[gap].thickness)
    result = _run(session, handle)
    assert (result["verdict"], result["restored"]) == ("pass", False)
    assert result["why"].endswith(f"; {UNSOUND}")
    assert result["why"].count("at the beam, not at the rim") == 1
    assert result["warnings"][0].startswith(
        "rim: the lens is sound at the beam, not at its mounting rim: "
    )
    assert result["warnings"][0].endswith("Tell the user.")
    assert len(_rim_warnings(result)) == 1
    assert float(session._get(handle).surfaces[gap].thickness) != before


def test_a_lens_sound_at_both_is_answered_as_today(session):
    """Caught: said always."""
    handle = _put(session, _element(THICK))
    result = _run(session, handle)
    assert result["why"].endswith("; the lens verifies")
    assert _rim_warnings(result) == []


def test_the_words_are_those_of_the_first_failing_check_of_verify_lens(session):
    """Caught: the last failing one; the beam's."""
    handle = _put(session, _two_elements())
    result = _run(session, handle)
    first, last = _failing(session, handle)
    assert ", rim " in first and first != last
    (said,) = _rim_warnings(result)
    assert f": {first}. " in said
    assert last not in said


@pytest.mark.parametrize(
    ("make", "named", "words"),
    [
        (_element, "min_edge_glass", "edge thickness -"),
        (_air, "min_edge_air", "air space s2-s3 edge -"),
        (_unmade, None, "surface 1 ends before the rim of 3.50 mm"),
    ],
    ids=["glass", "air", "unmade"],
)
def test_the_next_step_is_by_the_kind_of_the_check(session, make, named, words):
    """Caught: one text for all."""
    handle = _put(session, make())
    (said,) = _rim_warnings(_run_still(session, handle))
    assert words in said
    assert "verify_lens" in said and said.endswith("Tell the user.")
    for floor in ("min_edge_glass", "min_edge_air"):
        assert (floor in said) is (floor == named)
    if named is None:
        assert "floor" not in said
    else:
        assert f'floors={{"{named}": X}}, then verify_lens.' in said
        assert SENTENCE in said


def test_the_shape_warnings_are_those_at_the_rim(session, monkeypatch):
    """Caught: both told; all dropped; another warning moved."""
    others = ("a: one", "edge_rim: beam words", "b: two")
    _after_run(
        monkeypatch,
        lambda o: replace(o, warnings=(*others, *o.warnings, "c: three")),
    )
    handle = _put(session, _free_stop())
    result = _run_still(session, handle)
    assert result["verdict"] == "pass"
    said = result["warnings"]
    shape = [
        w
        for w in session.verify_lens(handle)["warnings"]
        if w.startswith(("edge_rim:", "stop_in_glass:"))
    ]
    assert [w.split(":")[0] for w in shape] == ["edge_rim", "stop_in_glass"]
    assert [w for w in said if w.startswith(("edge_rim:", "stop_in_glass:"))] == shape
    at = said.index("a: one")
    assert said[at + 1 : at + 4] == [*shape, "b: two"]
    assert said.index("b: two") < said.index("c: three")


def test_a_shape_warning_only_the_rim_gives_is_added(session):
    """Caught: all dropped when the check at the beam said none."""
    rows = ((INF, 0.4, None), (-15.0, 3.0, 1.5), (INF, 20.0, None))
    handle = _put(session, _lens(*rows))
    result = _run_still(session, handle)
    assert result["verdict"] == "pass"
    (said,) = [w for w in result["warnings"] if w.startswith("stop_in_glass:")]
    assert "at the rim" in said


def test_a_run_that_is_not_kept_is_not_checked(session, monkeypatch):
    """Caught: asked for the start lens."""
    _after_run(monkeypatch, _thrown_away)
    handle = _put(session, _element())
    seen = _count_checks(monkeypatch)
    result = _run(session, handle)
    assert result["verdict"] == "fail"
    assert seen == []
    assert _rim_warnings(result) == []
    assert "at the rim" not in result["why"]


def test_without_a_rim_nothing_is_checked_again(session, monkeypatch):
    """Caught: one check more."""
    seen = _count_checks(monkeypatch)
    plain = _run(session, _put(session, _element(), rim=None))
    assert seen == []
    assert plain["why"].endswith("; the lens verifies")
    _run(session, _put(session, _element()))
    assert len(seen) == 1


def test_a_kept_lens_is_checked_after_stop_too(session, monkeypatch):
    """Caught: skipped."""
    _play_stages(monkeypatch, _stage(reason="cancelled"))
    handle = _put(session, _element())
    result = _run(session, handle)
    assert (result["verdict"], result["stop_reason"]) == ("pass", "cancelled")
    assert len(_rim_warnings(result)) == 1


def test_the_trail_holds_the_warnings_of_the_answer(session, tmp_path):
    """Caught: the record made before."""
    handle = _put(session, _element())
    result = _run(session, handle)
    record = json.loads((tmp_path / result["trail"]).read_text(encoding="utf-8"))
    assert record["optivibe_run"]["warnings"] == result["warnings"]
    assert _rim_warnings(record["optivibe_run"])


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_a_check_that_raises_keeps_the_run(session, monkeypatch, error):
    """Caught: an exception out; nothing said; a ``BaseException`` held."""
    handle = _put(session, _element())
    gap = _image_gap(session, handle)
    before = float(session._get(handle).surfaces[gap].thickness)

    def broken(*args, **kwargs):
        raise error("no sag here")

    monkeypatch.setattr(assess.design_verify, "verify_system", broken)
    if error is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            _run(session, handle)
        return
    result = _run(session, handle)
    assert result["verdict"] == "pass"
    assert result["why"].endswith("; the lens verifies")
    said = result["warnings"][0]
    assert said.startswith("rim: the lens could not be checked at its mounting rim")
    assert "RuntimeError: no sag here" in said and "verify_lens" in said
    assert float(session._get(handle).surfaces[gap].thickness) != before


def _checks(*rows):
    """Checks as ``verify_lens`` answers them, from (name, status, why)."""
    return [{"name": n, "status": s, "why": w} for n, s, w in rows]


_UNJUDGED = ("trace", "not_evaluated", "the trace was not judged")
_GLASS = ("edge_thickness_s1", "fail", "edge thickness -0.1 mm <= 0 at 3 mm")


@pytest.mark.parametrize("zoom", [False, True], ids=["plain", "zoom"])
def test_a_failing_check_is_told_before_one_not_evaluated(zoom):
    """Caught: the first check, or position, that is not a pass."""
    part = {"verdict": "fail", "checks": _checks(_UNJUDGED, _GLASS)}
    report = part
    if zoom:
        refused = {"name": "a", "verdict": "refused", "checks": _checks(_UNJUDGED)}
        report = {"verdict": "fail", "positions": [refused, {**part, "name": "b"}]}
    said, fails = ses._rim_note(report)
    assert fails
    where = "b: " if zoom else ""
    assert f"rim: {where}{_GLASS[2]}. " in said
    assert _UNJUDGED[2] not in said


@pytest.mark.parametrize(
    ("name", "floor"),
    [
        ("edge_thickness_air_s2", "min_edge_air"),
        ("edge_thickness_s2", "min_edge_glass"),
        ("center_thickness_s2", None),
    ],
)
def test_the_kind_of_a_check_is_read_from_its_name(name, floor):
    """Caught: the kind read from the first words of the text."""
    checks = _checks((name, "fail", "some words <= 0 mm"))
    said, _ = ses._rim_note({"verdict": "fail", "checks": checks})
    for other in ("min_edge_glass", "min_edge_air"):
        assert (other in said) is (other == floor)


def test_a_glass_edge_of_a_zoom_names_its_floor():
    """Caught: the words of a zoom's air edge for its glass edge too."""
    part = {"name": "b", "verdict": "fail", "checks": _checks(_GLASS)}
    said, fails = ses._rim_note({"verdict": "fail", "positions": [part]})
    assert fails
    assert '"min_edge_glass": X' in said and SENTENCE in said
    assert "min_edge_air" not in said


def test_a_lens_refused_at_the_rim_is_not_called_unsound(session, monkeypatch):
    """Caught: "not at its mounting rim" and the changed ``why``; the shape
    warnings of the check at the beam taken off.
    """
    check = assess.design_verify.Check("scope", "refused", "not judged here")

    def refused(*args, **kwargs):
        return assess.design_verify.SystemReport(
            "refused", check.why, (check,), (), {}, {}
        )

    _after_run(monkeypatch, lambda o: replace(o, warnings=("edge_rim: beam words",)))
    handle = _put(session, _element())
    monkeypatch.setattr(assess.design_verify, "verify_system", refused)
    result = _run(session, handle)
    assert result["why"].endswith("; the lens verifies")
    assert result["warnings"][0] == (
        "rim: the lens could not be checked at its mounting rim: not judged here. "
        "Run verify_lens. Tell the user."
    )
    assert "edge_rim: beam words" in result["warnings"]


# --- stages and passes ------------------------------------------------------------


def _staged(session, handle):
    return session.optimize(
        handle,
        [{"type": "thickness", "surface": 1}],
        default_merit=SPOT,
        floors={"min_center_glass": 0.5},
        maxiter=1000,
    )


def test_the_light_lens_that_stands_is_the_one_checked(session, monkeypatch):
    """Caught: the lens of another stage, or of the start."""
    _play_stages(
        monkeypatch,
        _stage(_set(t1=THIN), quality_before=8.0, quality_after=3.0),
        _stage(_set(t1=THICK + 0.1), kept=False),
    )
    handle = _put(session, _element(THICK))
    result = _staged(session, handle)
    assert [s["kept"] for s in result["stages"]] == [True, False]
    assert result["why"].count("at the beam, not at the rim") == 1
    assert len(_rim_warnings(result)) == 1


@pytest.mark.parametrize(
    ("first", "second", "stands"),
    [(THIN, THICK, False), (THICK, THIN, True)],
    ids=["the_first_stands", "the_second_stands"],
)
def test_the_lens_of_the_pass_that_stands_is_checked(
    session, play, monkeypatch, first, second, stands
):
    """Caught: the lens of another pass; ``second_pass`` still says it verifies."""
    play(
        _r(_set(t1=first), before=8.0, after=3.0),
        _r(_set(t1=second), before=3.0, after=2.0 if stands else 5.0),
    )
    why = "merit 1 -> 0.5; the lens verifies"
    _after_run(monkeypatch, lambda o: replace(o, why=why))
    handle = _put(session, _element(1.0))
    result = session.optimize(
        handle,
        [{"type": "thickness", "surface": 1}],
        default_merit=SPOT,
        floors=None,
        maxiter=1000,
    )
    assert result["second_pass"]["kept"] is stands
    assert result["why"].count("at the beam, not at the rim") == 1
    assert len(_rim_warnings(result)) == 1
    if stands:
        assert result["second_pass"]["why"].endswith(f"; {UNSOUND}")


# --- a zoom -----------------------------------------------------------------------


def _zoomed(session):
    """An air gap that fails only at the size the wider position gives it.

    The stop stands free before both elements; the wider position has it far
    from them, so that they are wide there, and their gap too.
    """
    rows = ((INF, 1.0, None), (INF, 2.0, 1.5), (15.0, 1.6, None))
    rows += ((-15.0, 3.0, 1.5), (INF, 20.0, None))
    handle = _put(session, _lens(*rows, epd=6.0, field=10.0))
    positions = [
        {"name": "narrow", "gaps": {"1": 1.0, "3": 1.6}},
        {"name": "wide", "gaps": {"1": 8.0, "3": 6.0}},
    ]
    session.set_zoom(handle, positions)
    return handle


def test_a_zoom_is_checked_with_the_size_of_the_widest_position(session, monkeypatch):
    """Caught: own sizes; no name; the positions' shape warnings not taken off."""
    _after_run(
        monkeypatch,
        lambda o: replace(o, warnings=("narrow: edge_rim: beam words", *o.warnings)),
    )
    handle = _zoomed(session)
    report = session.verify_lens(handle)
    assert [p["verdict"] for p in report["positions"]] == ["fail", "pass"]
    result = _run_still(session, handle)
    assert result["verdict"] == "pass"
    assert result["why"].endswith(f"; {UNSOUND}")
    (said,) = _rim_warnings(result)
    assert result["warnings"][0] == said
    assert ": narrow: air space s3-s4 edge -" in said
    # optimize of a zoom takes no min_edge_air: the other ways are named
    assert "A zoom takes no min_edge_air yet: make that gap larger" in said
    assert "set_zoom" in said and 'floors={"min_center_air": X}' in said
    assert "than the min_center_air that stood" in said
    assert "larger min_edge_air" not in said
    assert not [w for w in result["warnings"] if "beam words" in w]


def _rounded(floors):
    return {key: float(f"{value:.4g}") for key, value in floors.items()}


#: floors that stand, with more digits than the warning gives
STOOD = {
    "min_center_glass": 0.123456,
    "min_center_air": 0.0987654,
    "min_edge_glass": 0.0123456,
}


@pytest.mark.parametrize(
    ("make", "grows"),
    [(_element, "min_edge_glass"), (_air, "min_edge_air")],
    ids=["glass", "air"],
)
def test_the_floors_to_send_keep_every_floor_that_stood(session, make, grows):
    """Caught: a floor left out; the number of the failing floor kept."""
    handle = _put(session, make())
    result = _run_still(session, handle, floors=dict(STOOD))
    (said,) = _rim_warnings(result)
    sent = _to_send(said)
    assert sent == {**_rounded(result["floors"]), grows: 0.5}
    assert f'"{grows}": X' in said
    again = _run_still(session, handle, floors=sent)
    assert again["floors"] == sent


def test_the_floors_to_send_of_a_zoom_are_taken_by_a_zoom(session):
    """Caught: ``min_edge_air`` on a zoom; a floor left out."""
    handle = _zoomed(session)
    stood = {"min_center_glass": 0.123456, "min_edge_glass": 0.0123456}
    result = _run_still(session, handle, floors=dict(stood))
    (said,) = _rim_warnings(result)
    sent = _to_send(said)
    assert sent == {**_rounded(result["floors"]), "min_center_air": 0.5}
    again = _run_still(session, handle, floors=sent)
    assert again["floors"] == sent


# --- a zoom: what the check is asked of, and when ----------------------------------


def test_a_zoom_run_that_is_not_kept_is_not_checked(session, monkeypatch):
    """Caught: the restored zoom checked."""
    _after_run(monkeypatch, _thrown_away)
    handle = _zoomed(session)
    seen = _count_checks(monkeypatch)
    result = _run_still(session, handle)
    assert result["verdict"] == "fail"
    assert seen == []
    assert _rim_warnings(result) == []


def _free_stop_zoom(session, name="a"):
    """A free stop 0.4 mm before a hollow face: in the glass at the rim only."""
    rows = ((INF, 0.4, None), (-15.0, 3.0, 1.5), (INF, 20.0, None))
    handle = _put(session, _lens(*rows))
    positions = [
        {"name": name, "gaps": {"1": 0.4}},
        {"name": "b", "gaps": {"1": 0.45}},
    ]
    session.set_zoom(handle, positions)
    return handle


def test_a_zoom_tells_the_shape_warnings_of_the_rim(session):
    """Caught: the positions' names not asked."""
    handle = _free_stop_zoom(session)
    result = _run_still(session, handle)
    assert result["verdict"] == "pass"
    (said,) = [w for w in result["warnings"] if "stop_in_glass:" in w]
    assert said.startswith("a: stop_in_glass: ") and "at the rim" in said


def test_the_shape_warnings_of_a_zoom_stand_before_the_notes_on_the_lens(
    session, monkeypatch
):
    """Caught: the check made after those notes."""
    notes = ("lateral_color: grew", "focal_length: moved")
    monkeypatch.setattr(ses, "_zoom_change_warnings", lambda *args: notes)
    handle = _free_stop_zoom(session)
    said = _run_still(session, handle)["warnings"]
    (at,) = [i for i, w in enumerate(said) if "stop_in_glass:" in w]
    assert at < said.index(notes[0]) < said.index(notes[1])


def test_a_position_named_like_a_head_keeps_its_other_warnings(session, monkeypatch):
    """Caught: the bare heads asked on a zoom."""
    other = "edge_rim: wide: real_aiming: kept"
    _after_run(monkeypatch, lambda o: replace(o, warnings=(other, *o.warnings)))
    handle = _free_stop_zoom(session, "edge_rim: wide")
    result = _run_still(session, handle)
    assert result["verdict"] == "pass"
    assert other in result["warnings"]


def test_a_zoom_is_checked_as_it_is_stored(session, monkeypatch):
    """Caught: the check made before the new lens and table are stored."""
    handle = _zoomed(session)
    session.set_zoom(
        handle,
        [
            {"name": "narrow", "gaps": {"1": 1.0, "3": 3.0}},
            {"name": "wide", "gaps": {"1": 8.0, "3": 6.0}},
        ],
    )
    assert session.verify_lens(handle)["verdict"] == "pass"
    real = ses.optimize_and_verify

    def run(*args, **kwargs):
        build = kwargs.pop("after_run")
        outcome = real(*args, **kwargs)
        kwargs["positions"]["narrow"].updater.set_thickness(1.6, 3)
        assert build() is None
        return outcome

    monkeypatch.setattr(ses, "optimize_and_verify", run)
    result = _run_still(session, handle)
    assert result["verdict"] == "pass"
    (said,) = _rim_warnings(result)
    assert ": narrow: air space s3-s4 edge -" in said


def test_the_trail_of_a_zoom_holds_the_warning(session, monkeypatch, tmp_path):
    """Caught: the check made after the file."""
    _after_run(monkeypatch, lambda o: replace(o, iterations=1))
    result = _run_still(session, _zoomed(session))
    record = json.loads((tmp_path / result["trail"]).read_text(encoding="utf-8"))
    assert _rim_warnings(record["optivibe_run"]) == _rim_warnings(result) != []


@pytest.mark.parametrize(
    "why",
    [
        "surface 3 ends before the rim of 3.50 mm: weaken it",
        "air space s2-s3 is -0.1000 mm on axis: the elements touch",
    ],
    ids=["unmade", "on_axis"],
)
def test_an_air_check_that_is_not_an_edge_names_no_floor(why):
    """Caught: the name of the check alone read."""
    checks = _checks(("edge_thickness_air_s2", "fail", why))
    said, fails = ses._rim_note({"verdict": "fail", "checks": checks}, dict(STOOD))
    assert fails
    assert "floors" not in said


def test_a_refused_zoom_is_told_with_its_position():
    """Caught: the name left out."""
    part = {"name": "b", "verdict": "refused", "checks": _checks(_UNJUDGED)}
    said, fails = ses._rim_note({"verdict": "refused", "positions": [part]})
    assert not fails
    assert f"at its mounting rim: b: {_UNJUDGED[2]}. " in said


def test_a_refusal_of_the_check_is_told_in_its_words_once(session, monkeypatch):
    """Caught: the class name before a refusal of ours; two full stops."""
    handle = _put(session, _element())

    def refused(*args, **kwargs):
        raise ValueError("[no_stop] the lens has no stop.")

    monkeypatch.setattr(assess.design_verify, "verify_system", refused)
    assert _run(session, handle)["warnings"][0] == (
        "rim: the lens could not be checked at its mounting rim: [no_stop] the "
        "lens has no stop. Run verify_lens. Tell the user."
    )


# --- ramp_aperture ----------------------------------------------------------------


def _ramp(session, handle, floors=None):
    result = session.ramp_aperture(
        handle,
        6.0,
        [{"type": "thickness", "surface": _image_gap(session, handle)}],
        default_merit=SPOT,
        floors=floors,
        step=0.5,
        maxiter=20,
    )
    json.dumps(result, allow_nan=False)
    return result


def _narrow_start(session):
    handle = _put(session, _element(), rim=None)
    session.set_system(
        handle,
        aperture_type="EPD",
        aperture_value=5.0,
        field_type="angle",
        fields=[0.0],
        wavelengths=[0.55],
        primary_index=0,
        rim=RIM,
    )
    return handle


def test_a_ramp_is_checked_once_for_its_last_kept_step(session, monkeypatch):
    """Caught: once per step; never."""
    handle = _narrow_start(session)
    seen = _count_checks(monkeypatch)
    result = _ramp(session, handle)
    assert [s["outcome"] for s in result["steps"]] == ["accepted", "accepted"]
    assert len(seen) == 1
    assert result["warnings"][0].startswith("rim: ")
    assert len(_rim_warnings(result)) == 1
    assert not [s for s in result["steps"] if "at the rim" in s["why"]]


def test_a_ramp_names_the_floors_of_its_last_kept_step(session, monkeypatch):
    """Caught: the floors of the start, or of the first step; none handed on."""
    calls = []

    def growing(efl):
        calls.append(efl)
        return {"min_center_glass": 0.1 * len(calls)}

    monkeypatch.setattr(ses, "_default_floors", growing)
    result = _ramp(session, _narrow_start(session), floors="default")
    assert [s["outcome"] for s in result["steps"]] == ["accepted", "accepted"]
    # the dry run, then one for each step
    assert len(calls) == 3
    (said,) = _rim_warnings(result)
    assert _to_send(said) == {"min_center_glass": 0.3, "min_edge_glass": 0.5}


def test_the_trail_of_a_ramp_holds_the_warning(session, tmp_path):
    """Caught: the check made after the file."""
    result = _ramp(session, _narrow_start(session))
    record = json.loads((tmp_path / result["trail"]).read_text(encoding="utf-8"))
    assert _rim_warnings(record["optivibe_run"]) == _rim_warnings(result) != []


def test_a_ramp_without_a_kept_step_is_not_checked(session, monkeypatch):
    """Caught: asked for the start lens."""
    _after_run(monkeypatch, _thrown_away)
    handle = _narrow_start(session)
    seen = _count_checks(monkeypatch)
    result = _ramp(session, handle)
    assert result["stop_reason"] == "ceiling"
    assert seen == []
    assert _rim_warnings(result) == []


# --- a public sample --------------------------------------------------------------


def test_a_run_with_default_floors_can_cross_the_air_at_the_rim(session):
    """The default floors hold edges at the beam: this run keeps a lens that was
    sound at its rim and is not any more. Caught: the check left out.
    """
    handle = session.load_lens(sample="ObjectiveUS008879901")["handle"]
    session.set_system(handle, rim={"margin_mm": 0.5, "ratio": 0.9})
    assert session.verify_lens(handle)["verdict"] == "pass"
    lens = session._get(handle)
    f2 = float(lens.paraxial.f2())
    result = session.optimize(
        handle,
        [{"type": "thickness", "surface": k} for k in range(1, len(lens.surfaces) - 1)],
        [{"name": "f2", "target": f2}],
        default_merit={"kind": "spot"},
        maxiter=60,
        max_seconds=300,
    )
    assert (result["verdict"], result["stop_reason"]) == ("pass", "max_iter")
    assert result["why"].endswith(f"; {UNSOUND}")
    (said,) = _rim_warnings(result)
    first = next(
        c for c in session.verify_lens(handle)["checks"] if c["status"] == "fail"
    )
    assert first["name"].startswith("edge_thickness_air_s")
    assert f": {first['why']}. " in said
    assert '"min_edge_air": X' in said
    for key, value in result["floors"].items():
        assert f'"{key}": {value:.4g}' in said
