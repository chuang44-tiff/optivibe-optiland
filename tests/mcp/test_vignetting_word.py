"""A lens that carries vignetting factors is told of, wherever one is judged or loaded.

Each test names the mutation it kills.
"""

from __future__ import annotations

import copy
import json
import math
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")

from optiland.optic import Optic  # noqa: E402
from optiland.physical_apertures import RadialAperture  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402

from optivibe_optiland import assess  # noqa: E402
from optivibe_optiland.design.vignetting import vignetting_warnings  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_assess import _criteria_document, _criteria_row  # noqa: E402
from test_glass_range import BEYOND, _lens  # noqa: E402
from test_starting_points import _ask as _starts  # noqa: E402
from test_starting_points import _bad, _no_stop, _point  # noqa: E402
from test_starting_points import fake  # noqa: E402, F401
from test_window_files import _lens as _window_lens  # noqa: E402
from test_window_files import _ours, _section, _window_file, _write  # noqa: E402
from test_zoom import _base, _criteria, _positions  # noqa: E402
from watchfake import FakeViewer  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

START = "vignetting_factors:"
TAIL = (
    ". Sizes, edges, working F/#, image quality and verdicts are those of the pupil "
    "they leave, not of the full aperture. Tell the user. If the brief does not "
    "allow vignetting, clear them and judge again: set_system with all six system "
    "arguments and the weights, without vignetting (it takes y fields only)."
)


@pytest.fixture
def session(tmp_path):
    made = DesignSession(tmp_path)
    yield made
    made.close()


def _text(listed: str) -> str:
    return f"{START} this lens has vignetting factors at {listed}{TAIL}"


def _factored(lens, vx=0.2, vy=0.2):
    """Give the last field of the lens those factors."""
    field = lens.fields.fields[-1]
    field.vx, field.vy = vx, vy
    return lens


def _made(*rows) -> Optic:
    """A lens of fields only; a row is ``(x, y, vx, vy)``."""
    lens = Optic()
    lens.fields.set_type("angle")
    for x, y, vx, vy in rows:
        lens.fields.add(x=x, y=y, vx=vx, vy=vy)
    return lens


# -- the function -------------------------------------------------------------


@pytest.mark.parametrize(
    "make",
    [
        CookeTriplet,
        lambda: _made((0.0, 0.0, 0.0, 0.0), (0.0, 5.0, -0.0, 0.0)),
        Optic,
    ],
    ids=["no factors", "zeros", "no fields"],
)
def test_nothing_to_say(make):
    """Mutation: say a text whatever the factors are."""
    assert vignetting_warnings(make()) == []


def test_the_whole_text():
    """Mutations: other words; a factor left out of an entry; the fields' order."""
    lens = _made((0.0, 0.0, 0.0, 0.0), (0.0, 2.75, 0.7, 0.7), (0.0, 5.5, 0.5, 0.25))
    assert vignetting_warnings(lens) == [
        _text("y = 2.75 (vx 0.7, vy 0.7), y = 5.5 (vx 0.5, vy 0.25)")
    ]


@pytest.mark.parametrize(
    ("vx", "vy", "said"),
    [
        (0.3, 0.0, "vx 0.3, vy 0"),
        (0.0, 0.3, "vx 0, vy 0.3"),
        (-0.2, -0.2, "vx -0.2, vy -0.2"),
        (math.nan, 0.0, "vx nan, vy 0"),
        (0.3, -0.0, "vx 0.3, vy 0"),
        (0.0, -0.2, "vx 0, vy -0.2"),
        (0.0, math.nan, "vx 0, vy nan"),
    ],
    ids=["vx only", "vy only", "negative", "nan", "minus zero", "vy below 0", "vy nan"],
)
def test_each_kind_of_factor(vx, vy, said):
    """Mutations: only one of vx and vy looked at; ``> 0`` in place of ``!= 0``."""
    lens = _made((0.0, 7.0, vx, vy))
    assert vignetting_warnings(lens) == [_text(f"y = 7 ({said})")]


def test_x_is_named_for_the_field_that_has_one():
    """Mutations: x looked at for the whole lens; ``> 0`` or ``< 0`` for ``!= 0``."""
    lens = _made(
        (-1.0, 2.0, 0.1, 0.0),
        (0.0, 3.0, 0.1, 0.0),
        (1.0, 4.0, 0.0, 0.0),
        (2.0, 5.0, 0.1, 0.0),
    )
    listed = (
        "x = -1, y = 2 (vx 0.1, vy 0), y = 3 (vx 0.1, vy 0), "
        "x = 2, y = 5 (vx 0.1, vy 0)"
    )
    assert vignetting_warnings(lens) == [_text(listed)]


@pytest.mark.parametrize(
    ("count", "tail"), [(9, ""), (10, ", and 1 more"), (13, ", and 4 more")]
)
def test_at_most_8_fields(count, tail):
    """Mutations: the cut before the filter; no cut; the tail from 10 on."""
    rows = [(0.0, 0.0, 0.0, 0.0)]
    rows += [(0.0, float(y), 0.1, 0.1) for y in range(1, count)]
    listed = ", ".join(f"y = {y} (vx 0.1, vy 0.1)" for y in range(1, 9))
    assert vignetting_warnings(_made(*rows)) == [_text(listed + tail)]


def test_a_field_that_cannot_be_read_is_passed_over():
    """Mutation: ``break`` in place of ``continue``."""

    class Unread:
        x = y = vy = 0.0

        @property
        def vx(self):
            raise RuntimeError("unread")

    good = SimpleNamespace(x=0.0, y=1.0, vx=0.1, vy=0.0)
    lens = SimpleNamespace(fields=SimpleNamespace(fields=[Unread(), good]))
    assert vignetting_warnings(lens) == [_text("y = 1 (vx 0.1, vy 0)")]


# -- where it is said ---------------------------------------------------------


def _ours_of(warns) -> list[str]:
    return [w for w in warns if w.startswith(START)]


def _without(result: dict, count: int) -> dict:
    """The answer without the word, which is there ``count`` times."""
    assert len(_ours_of(result["warnings"])) == count, result["warnings"]
    json.dumps(result, allow_nan=False)
    rest = [w for w in result["warnings"] if not w.startswith(START)]
    return {**result, "warnings": rest}


def _out_of_scope():
    """A lens the system check refuses."""
    lens = CookeTriplet()
    lens.set_aperture("objectNA", 0.1)
    return lens


@pytest.mark.parametrize("count", [0, 1], ids=["without", "with"])
@pytest.mark.parametrize(
    ("make", "verdict"), [(CookeTriplet, "pass"), (_out_of_scope, "refused")]
)
def test_verify_lens(session, make, verdict, count):
    """Mutation: the call left out of verify_lens."""
    lens = _factored(make()) if count else make()
    want = assess.verify_result(copy.deepcopy(lens))
    result = session.verify_lens(session._store(lens)["handle"])
    assert result["verdict"] == verdict, result["why"]
    assert _without(result, count) == want


@pytest.mark.parametrize("count", [0, 1], ids=["without", "with"])
@pytest.mark.parametrize("metrics", [["efl_mm"], ["rms_spot_um", "min_edge_glass_mm"]])
def test_evaluate(session, metrics, count):
    """Mutation: the call left out of evaluate."""
    lens = _factored(CookeTriplet()) if count else CookeTriplet()
    want = assess.evaluate_result(copy.deepcopy(lens), metrics)
    result = session.evaluate(session._store(lens)["handle"], metrics)
    assert _without(result, count) == want


def _document(threshold) -> bytes:
    row = _criteria_row("efl", "efl_mm", comparator="within", threshold=threshold)
    document = _criteria_document(
        [row],
        aperture_type="EPD",
        aperture_value=10.0,
        aperture_rel_tol=0.02,
        require_real_glass=False,
    )
    return json.dumps(document).encode()


GRADES = [
    (CookeTriplet, [40.0, 60.0], "pass"),
    (CookeTriplet, [1.0, 2.0], "fail"),
    (_out_of_scope, [40.0, 60.0], "refused"),
]


@pytest.mark.parametrize("count", [0, 1], ids=["without", "with"])
@pytest.mark.parametrize(("make", "threshold", "verdict"), GRADES)
def test_grade(session, tmp_path, make, threshold, verdict, count):
    """Mutation: the call left out of grade."""
    (tmp_path / "c.json").write_bytes(_document(threshold))
    lens = _factored(make()) if count else make()
    target = str((tmp_path / "c.json").resolve())
    want = assess.grade_result(copy.deepcopy(lens), _document(threshold), target)
    result = session.grade(session._store(lens)["handle"], "c.json")
    assert result["verdict"] == verdict, result["why"]
    assert _without(result, count) == want


@pytest.mark.parametrize("count", [0, 1], ids=["without", "with"])
def test_save_candidate_hands_on_the_word_of_grade(session, tmp_path, count):
    """Mutation: the call left out of grade."""
    (tmp_path / "c.json").write_bytes(_document([40.0, 60.0]))
    lens = _factored(CookeTriplet()) if count else CookeTriplet()
    verified = assess.verify_result(copy.deepcopy(lens))
    graded = assess.grade_result(copy.deepcopy(lens), _document([40.0, 60.0]), "c")
    handle = session._store(lens)["handle"]
    result = session.save_candidate(handle, "design", criteria_path="c.json")
    assert result["verify"] == {k: verified[k] for k in ("verdict", "why")}
    assert _without(result["grade"], count) == {
        k: graded[k] for k in ("verdict", "why", "warnings")
    }


def _saved(session, name, lens) -> dict:
    session.save_lens(session._store(lens)["handle"], name)
    return session.load_lens(path=name)


def _zoom(session, *factors) -> str:
    """The three-position zoom; factors are given to its last field."""
    handle = session._store(_base())["handle"]
    session.set_zoom(handle, _positions())
    if factors:
        _factored(session._get(handle), *factors)
    return handle


@pytest.mark.parametrize("name", ["a.json", "a.zmx"])
def test_load_lens(session, name):
    """Mutation: the call left out of load_lens."""
    plain = _saved(session, f"plain_{name}", CookeTriplet())
    result = _saved(session, name, _factored(CookeTriplet(), -0.2, 0.2))
    assert float(session._get(result["handle"]).fields.fields[-1].vx) == -0.2
    assert _without(result, 1)["warnings"] == plain["warnings"]
    assert _ours_of(plain["warnings"]) == []


@pytest.mark.parametrize("count", [0, 1], ids=["without", "with"])
def test_load_lens_of_a_zoom_file(session, count):
    """Mutation: the call left out of _keep_zoom."""
    handle = _zoom(session, *(0.2, 0.2) if count else ())
    session.save_lens(handle, "zoom.json")
    result = session.load_lens(path="zoom.json")
    assert result["zoom_positions"] == 3
    _without(result, count)


@pytest.mark.parametrize("count", [0, 1], ids=["without", "with"])
def test_load_lens_of_a_window_file(session, tmp_path, count):
    """Mutation: the call left out of _keep_zoom."""
    _window_file(tmp_path, prepare=_factored if count else None)
    result = session.load_lens(path="w.json")
    assert result["zoom_positions"] == 3
    _without(result, count)


@pytest.fixture
def pulled(tmp_path):
    """A session with a fake viewer that hands over the lens last put in the list."""
    lenses = []

    def answer(viewer, event):
        if event.get("event") == "request":
            viewer.send(
                {
                    "cmd": "reply",
                    "id": event["id"],
                    "ok": True,
                    "optic": json.loads(json.dumps(lenses[-1].to_dict(), default=float)),
                    "source": "edited",
                    "kept_left": 0,
                }
            )

    viewer = FakeViewer(tmp_path, on_event=answer)
    session = DesignSession(tmp_path)
    yield session, lenses
    session.close()
    viewer.close()


def _finite(lens):
    """CookeTriplet as the wire takes it: no infinite value is left in it."""
    lens.updater.set_thickness(500.0, 0)
    return lens


@pytest.mark.parametrize("count", [0, 1], ids=["without", "with"])
def test_get_viewer_lens(pulled, count):
    """Mutation: the call left out of get_viewer_lens."""
    session, lenses = pulled
    lens = _finite(CookeTriplet())
    lenses.append(_factored(lens) if count else lens)
    result = session.get_viewer_lens()
    assert len(_ours_of(result["warnings"])) == count, result["warnings"]


# -- the order ----------------------------------------------------------------


def _follows(warns, first: str) -> None:
    """The word is there once, right behind the warning that starts so."""
    (word,) = _ours_of(warns)
    at = warns.index(word)
    assert at and warns[at - 1].startswith(first), warns


@pytest.mark.parametrize(
    "kind", ["lens", "zoom with a position", "zoom without a position"]
)
def test_verify_lens_says_it_behind_the_glass(session, kind):
    """Mutation: the call before the glass_range one."""
    position = 1 if kind == "zoom with a position" else None
    if kind == "lens":
        handle = _lens(session, BEYOND, first="N-BK7")
    else:
        handle = _zoom(session)
        session.set_system(
            handle, "imageFNO", 5.0, "angle", [0.0, 3.0], [0.5876, 2.6], 0
        )
    _factored(session._get(handle))
    _follows(session.verify_lens(handle, position)["warnings"], "glass_range:")


def test_load_lens_says_it_behind_the_glass(session):
    """Mutation: the call before the glass_range one."""
    handle = _lens(session, BEYOND, first="N-BK7")
    result = _saved(session, "bk7.json", _factored(session._get(handle)))
    _follows(result["warnings"], "glass_range:")


def _beyond(lens) -> None:
    lens.wavelengths.add(2.6)
    _factored(lens)


def test_load_lens_of_a_zoom_says_it_behind_the_glass(session, tmp_path):
    """Mutation: the call before the glass_range one in _keep_zoom."""
    _window_file(tmp_path, prepare=_beyond)
    result = session.load_lens(path="w.json")
    assert result["zoom_positions"] == 3
    _follows(result["warnings"], "glass_range:")


def test_load_lens_says_it_before_zoom_not_taken(session, tmp_path):
    """Mutation: the call behind the zoom_not_taken warning."""
    section = _section(fits=False)
    _write(tmp_path, _window_lens(prepare=_beyond), _ours(section))
    warns = session.load_lens(path="w.json")["warnings"]
    _follows(warns, "glass_range:")
    (word,) = _ours_of(warns)
    assert warns[warns.index(word) + 1].startswith("zoom_not_taken:"), warns


def test_get_viewer_lens_says_it_behind_the_glass(pulled):
    """Mutation: the call before the glass_range one."""
    session, lenses = pulled
    lens = _finite(CookeTriplet())
    lens.wavelengths.add(2.6)
    lenses.append(_factored(lens))
    _follows(session.get_viewer_lens()["warnings"], "glass_range:")


def test_evaluate_and_grade_say_it_behind_their_own_warnings(session, tmp_path):
    """Mutations: the call in front of the warnings of evaluate or of grade."""
    lens = _factored(_finite(CookeTriplet()))
    handle = session._store(lens)["handle"]
    _follows(session.evaluate(handle, ["fno"])["warnings"], "paraxial_fno:")
    document = _criteria_document(
        [_criteria_row("fast", "fno", comparator="le", threshold=100.0)],
        aperture_type="EPD",
        aperture_value=10.0,
        require_real_glass=False,
        object_distance_mm=500.0,
        object_distance_rel_tol=0.01,
    )
    (tmp_path / "c.json").write_text(json.dumps(document), encoding="utf-8")
    result = session.grade(handle, "c.json")
    _follows(result["warnings"], "paraxial_fno:")


# -- zoom ---------------------------------------------------------------------


def _ask(session, tmp_path, tool, position):
    handle = _zoom(session, 0.2, 0.2)
    if tool == "verify_lens":
        return session.verify_lens(handle, position)
    if tool == "grade":
        return session.grade(handle, _criteria(tmp_path), position)
    metrics = ["min_edge_glass_mm" if tool == "edge" else "efl_mm"]
    return session.evaluate(handle, metrics, position=position)


@pytest.mark.parametrize("position", [None, 1])
@pytest.mark.parametrize("tool", ["verify_lens", "edge", "efl", "grade"])
def test_on_a_zoom_it_is_said_once_without_a_position_s_name(
    session, tmp_path, tool, position
):
    """Mutations: the call left out of a branch, or put into the loop."""
    result = _ask(session, tmp_path, tool, position)
    assert len(_ours_of(result["warnings"])) == 1, result["warnings"]
    assert sum(START in w for w in result["warnings"]) == 1
    for report in result.get("positions", []):
        assert not any(START in w for w in report["warnings"])


@pytest.mark.parametrize(
    ("tool", "position"),
    [("verify_lens", 1), ("verify_lens", None), ("edge", 1), ("grade", None)],
)
def test_zoom_sizes_stays_last(session, tmp_path, monkeypatch, tool, position):
    """Mutation: the call behind ``_add_zoom_sizes``."""
    traced = session._zoom_sizes

    def one_missing(handle):
        sizes, missing, narrow, beams = traced(handle)
        return sizes, [*missing, "ghost"], narrow, beams

    monkeypatch.setattr(session, "_zoom_sizes", one_missing)
    warns = _ask(session, tmp_path, tool, position)["warnings"]
    assert warns[-1].startswith("zoom_sizes: "), warns
    assert warns[-2].startswith(START), warns


def test_lost_rays_and_factors_are_both_said(session):
    """Mutations: one of the two dropped for the other, which starts alike; the
    one of the lost rays said twice.
    """
    lens = _factored(CookeTriplet())
    lens.surfaces[1].aperture = RadialAperture(r_max=7.6)  # the edge field only
    warns = session.verify_lens(session._store(lens)["handle"])["warnings"]
    assert len(_ours_of(warns)) == 1, warns
    assert len([w for w in warns if w.startswith("vignetting:")]) == 1, warns


def test_the_advice_of_the_text_gives_the_lens_without_factors(session):
    """Mutation: the advice followed without the weights the lens has."""

    def make():
        lens = CookeTriplet()
        for field, weight in zip(lens.fields.fields, (3.0, 2.0, 1.0), strict=True):
            field.weight = weight
        for color, weight in zip(
            lens.wavelengths.wavelengths, (1.0, 2.0, 2.0), strict=True
        ):
            color.weight = weight
        return lens

    def judged(handle):
        verified = session.verify_lens(handle)
        return verified, session.evaluate(handle, ["rms_spot_um", "working_fno"])

    want = judged(session._store(make())["handle"])
    handle = session._store(_factored(make()))["handle"]
    assert _ours_of(session.verify_lens(handle)["warnings"])
    six = ("EPD", 10.0, "angle", [0.0, 14.0, 20.0], [0.48, 0.55, 0.65], 1)
    session.set_system(
        handle, *six, field_weights=[3.0, 2.0, 1.0], wavelength_weights=[1, 2, 2]
    )
    assert judged(handle) == want
    assert list(session._get(handle).fields.weights) == [3.0, 2.0, 1.0]
    session.set_system(handle, *six)
    assert judged(handle) != want


@pytest.mark.parametrize("position", [None, 1])
def test_a_near_zoom_says_it_behind_paraxial_fno(session, tmp_path, position):
    """Mutations: the call in front of the warnings in a zoom branch."""
    lens = _base()
    lens.updater.set_thickness(500.0, 0)
    lens.set_aperture("EPD", 10.0)
    handle = session._store(lens)["handle"]
    session.set_zoom(handle, _positions())
    _factored(session._get(handle))
    result = session.evaluate(handle, ["fno"], position=position)
    _follows(result["warnings"], "paraxial_fno:")
    document = _criteria_document(
        [_criteria_row("fast", "fno", comparator="le", threshold=100.0)],
        aperture_type="EPD",
        aperture_value=10.0,
        field_max_deg=3.0,
        wavelengths_um=[0.4861, 0.5876, 0.6563],
        primary_wavelength_um=0.5876,
        require_real_glass=False,
        object_distance_mm=500.0,
        object_distance_rel_tol=0.01,
    )
    (tmp_path / "c.json").write_text(json.dumps(document), encoding="utf-8")
    result = session.grade(handle, "c.json", position)
    _follows(result["warnings"], "paraxial_fno:")


# -- starting_points ----------------------------------------------------------


def _cut(lens):
    lens.fields.fields[2].vy = 0.25
    return lens


@pytest.mark.parametrize("make", [_no_stop, _bad], ids=["raises", "fails"])
def test_a_candidate_that_does_not_pass_has_the_line_once(session, fake, make):
    """Mutations: no line where verify_lens raises; a second one where it does not."""
    fake([_point(_cut(make()))])
    candidate = _starts(session)["candidates"][0]
    assert candidate["verdict"] != "pass"
    assert len(_ours_of(candidate["warnings"])) == 1


def test_a_report_with_the_verdict_refused_has_the_line_once(session, fake):
    """Mutation: a second line beside the one of verify_lens."""
    lens = _cut(CookeTriplet())
    lens.set_aperture("objectNA", 0.1)
    fake([_point(lens)])
    candidate = _starts(session)["candidates"][0]
    assert candidate["verdict"] == "refused"
    assert not candidate["why"].startswith("[")
    assert len(_ours_of(candidate["warnings"])) == 1


def test_the_tools_name_the_warning():
    """Mutations: a docstring without the sentence; the zoom bracket of
    verify_lens naming one of the two only.
    """
    for tool in (
        "verify_lens",
        "evaluate",
        "grade",
        "load_lens",
        "get_viewer_lens",
        "starting_points",
    ):
        assert "vignetting_factors" in getattr(DesignSession, tool).__doc__, tool
    bracket = (
        "``glass_range`` and ``vignetting_factors`` stand there once, without a "
        "position's name, before ``zoom_sizes``"
    )
    assert bracket in " ".join(DesignSession.verify_lens.__doc__.split())
