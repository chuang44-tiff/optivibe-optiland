"""``starting_points``, a thin wrapper of ``optiland.design.starting_points``.

A fake stands in for Optiland's function and returns real ``StartingPoints`` with
small lenses built from samples; one test runs the real generator. Each test
names the mutation it kills.
"""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import json
import math
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

pytest.importorskip("mcp")

import optiland  # noqa: E402
import optiland.backend as be  # noqa: E402
import optiland.design  # noqa: E402
from mcp import Client  # noqa: E402
from optiland.design import (  # noqa: E402
    StartingPoint,
    StartingPointError,
    StartingPoints,
)
from optiland.geometries import Plane  # noqa: E402
from optiland.materials import IdealMaterial  # noqa: E402
from optiland.optimization import CancelToken  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402

from optivibe_optiland import server as srv  # noqa: E402
from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland.session import CALL_TOKEN, DesignSession  # noqa: E402

from watchfake import FakeViewer  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

TIMEOUT = 30.0


def _good():
    return CookeTriplet()


def _bad():
    """A lens that fails verify_lens: an air space of negative thickness."""
    lens = CookeTriplet()
    lens.updater.set_thickness(-0.5, 2)
    return lens


def _no_stop():
    lens = CookeTriplet()
    for surface in lens.surfaces:
        surface.is_stop = False
    return lens


def _point(lens=None, spot=5.0, **over):
    values = {
        "optic": _good() if lens is None else lens,
        "metrics": {"rms_spot_um": spot, "efl_mm": 50.0},
        "flags": {
            "valid": True,
            "out_of_domain": False,
            "near_known_design": False,
            "constraint_violated": False,
        },
        "n_elements": 3,
        "glasses": ["SK16", "F2"],
    }
    values.update(over)
    return StartingPoint(**values)


class _Fake:
    """Stands for ``optiland.design.starting_points``."""

    def __init__(self, points=None, said=(), raising=None, during=None):
        self.points = points
        self.said = list(said)
        self.raising = raising
        self.during = during
        self.calls = []
        self.backends = []

    def __call__(self, fno, hfov, efl, **kwargs):
        self.calls.append(((fno, hfov, efl), kwargs))
        self.backends.append(be.get_backend())
        if self.during is not None:
            self.during()
        if self.raising is not None:
            raise self.raising
        specs = {"fno": fno, "hfov": hfov, "efl": efl, **kwargs, "device": None}
        points = [_point()] if self.points is None else self.points
        return StartingPoints(points, specs, self.said)


@pytest.fixture
def fake(monkeypatch):
    def _install(*args, **kwargs):
        made = _Fake(*args, **kwargs)
        monkeypatch.setattr(optiland.design, "starting_points", made)
        return made

    return _install


@pytest.fixture
def session(tmp_path):
    made = DesignSession(tmp_path)
    yield made
    made.close()


@pytest.fixture
def viewer(tmp_path):
    made = FakeViewer(tmp_path)
    yield made
    made.close()


def _ask(session, **kwargs):
    return session.starting_points(4.0, 10.0, 50.0, **kwargs)


def _refused(code, session, **kwargs):
    with pytest.raises(ValueError) as info:
        _ask(session, **kwargs)
    text = str(info.value)
    assert text.startswith(f"[{code}] "), text
    assert " Fix: " in text
    return text


# -- what reaches Optiland ----------------------------------------------------


def test_the_arguments_and_the_defaults_reach_optiland(session, fake):
    """Mutation: drop one argument on the way."""
    made = fake()
    _ask(session)
    assert made.calls[-1] == (
        (4.0, 10.0, 50.0),
        {
            "n": 4,
            "n_elements": None,
            "max_ttl": None,
            "min_bfd": None,
            "catalogs": None,
            "effort": "standard",
            "seed": 1,
        },
    )
    session.starting_points(
        2,
        20,
        35,
        n=2,
        n_elements=5,
        max_ttl=70,
        min_bfd=12,
        catalogs=["schott"],
        effort="fast",
        seed=7,
    )
    assert made.calls[-1] == (
        (2.0, 20.0, 35.0),
        {
            "n": 2,
            "n_elements": 5,
            "max_ttl": 70.0,
            "min_bfd": 12.0,
            "catalogs": ["schott"],
            "effort": "fast",
            "seed": 7,
        },
    )
    _ask(session, n_elements=[4, 6])
    assert made.calls[-1][1]["n_elements"] == (4, 6)
    assert "device" not in made.calls[-1][1]


def test_the_order_the_handles_the_flags_and_the_request(session, fake):
    """Mutations: sort by spot, pass the flags through, or copy hfov as the field."""
    first, second = CookeTriplet(), CookeTriplet()
    second.updater.set_thickness(4.0, 1)
    flags = {
        "valid": True,
        "out_of_domain": False,
        "near_known_design": False,
        "constraint_violated": True,
    }
    fake([_point(first, spot=40.0, flags=flags), _point(second, spot=2.0)])
    result = _ask(session, seed=11)
    one, two = result["candidates"]
    assert [one["rank"], two["rank"]] == [1, 2]
    assert [one["metrics"]["rms_spot_um"], two["metrics"]["rms_spot_um"]] == [40, 2]
    assert one["handle"] != two["handle"]
    assert session._get(one["handle"]) is first
    assert session._get(two["handle"]) is second
    assert one["flags"] == ["constraint_violated"]
    assert two["flags"] == []
    assert one["n_elements"] == 3 and one["glasses"] == ["SK16", "F2"]
    assert result["request"]["hfov"] == 10.0 and result["request"]["seed"] == 11
    assert result["request"]["full_field_deg"] == 20.0
    keys = list(result["request"])
    assert keys.index("full_field_deg") == keys.index("hfov") + 1
    assert "device" not in result["request"]
    json.dumps(result, allow_nan=False)


# -- the verdict --------------------------------------------------------------


def test_the_handle_is_the_first_that_passes_verify_lens(session, fake):
    """Mutation: take the flag ``valid`` as the verdict, or take rank 1."""
    fake([_point(_bad()), _point()])
    result = _ask(session)
    one, two = result["candidates"]
    assert (one["verdict"], two["verdict"]) == ("fail", "pass")
    assert one["why"]
    assert result["handle"] == two["handle"]
    assert not result["warnings"]


def test_when_none_passes_all_are_there_and_the_first_warning_says_so(session, fake):
    """Mutation: take rank 1 as the handle."""
    fake([_point(_bad()), _point(_bad())], said=["a generator warning"])
    result = _ask(session)
    assert result["handle"] is None
    assert len(result["candidates"]) == 2
    for candidate in result["candidates"]:
        assert candidate["verdict"] == "fail" and candidate["why"]
        session._get(candidate["handle"])
    assert result["warnings"][0].startswith("no_passing_start:")
    assert result["warnings"][1:] == ["a generator warning"]


def test_a_lens_verify_lens_refuses_does_not_lose_the_others(session, fake):
    """Mutation: let the ValueError of verify_lens through."""
    fake([_point(_no_stop()), _point()])
    result = _ask(session)
    one, two = result["candidates"]
    assert one["verdict"] == "refused" and one["why"].startswith("[no_stop]")
    assert two["verdict"] == "pass"
    assert result["handle"] == two["handle"]


# -- the iris -----------------------------------------------------------------


def _iris(at=3, radius=8.0, **over):
    """The triplet with a stop of its own, in the space before surface ``at``."""
    lens = CookeTriplet()
    gap = 1.0 if at == 1 else float(be.ravel(lens.surfaces[at - 1].thickness)[0]) / 2
    if at > 1:
        lens.updater.set_thickness(gap, at - 1)
    lens.surfaces.add(index=at, radius=radius, thickness=gap, is_stop=True, **over)
    return lens


def _radius(lens, index):
    return float(be.to_numpy(lens.surfaces[index].geometry.radius))


def _radii(lens):
    return [_radius(lens, k) for k in range(len(lens.surfaces))]


def _gaps_and_glasses(lens):
    return [
        (float(be.ravel(s.thickness)[0]), s.material_post.to_dict())
        for s in lens.surfaces
    ]


def _stored(session, fake, lens):
    """The lens the handle of the one candidate holds."""
    fake([_point(lens)])
    return session._get(_ask(session)["candidates"][0]["handle"])


def test_a_stop_free_in_air_is_stored_flat(session, fake, monkeypatch):
    """Mutations: no flat iris, one after verify_lens, or every surface in air."""
    lens = _iris()
    # a curved surface with air on both sides that is not the stop
    gap = float(be.ravel(lens.surfaces[7].thickness)[0]) / 2
    lens.updater.set_thickness(gap, 7)
    lens.surfaces.add(index=8, radius=-30.0, thickness=gap)
    radii, rest = _radii(lens), _gaps_and_glasses(lens)
    seen = []
    verify = session.verify_lens

    def looked(handle, position=None):
        seen.append(_radius(session._get(handle), 3))
        return verify(handle, position)

    monkeypatch.setattr(session, "verify_lens", looked)
    stored = _stored(session, fake, lens)
    assert radii[3] == 8.0
    assert seen == [math.inf]
    assert _radii(stored) == [*radii[:3], math.inf, *radii[4:]]
    assert _gaps_and_glasses(stored) == rest
    assert stored.surfaces.stop_index == 3
    assert stored.ray_tracer.ray_aiming_config["mode"] == "robust"


def test_every_candidate_gets_its_flat_iris(session, fake):
    """Mutations: the first or the returned lens only, or one lens losing all."""
    failing = _iris()
    failing.updater.set_thickness(-0.5, 2)
    bare = _iris()
    bare.wavelengths.wavelengths.clear()
    fake([_point(failing), _point(_iris()), _point(bare)])
    result = _ask(session)
    one, two, three = result["candidates"]
    for candidate in result["candidates"]:
        assert _radius(session._get(candidate["handle"]), 3) == math.inf
    assert (one["verdict"], two["verdict"]) == ("fail", "pass")
    assert three["verdict"] != "pass"
    assert result["handle"] == two["handle"]


def _on_glass(stop):
    lens = CookeTriplet()
    lens.surfaces.stop_index = stop
    return lens


def _flag_on(index):
    """The flag on the curved object or image surface."""
    lens = CookeTriplet()
    lens.updater.set_radius(-200.0, index % len(lens.surfaces))
    for k, surface in enumerate(lens.surfaces):
        surface.is_stop = k == index % len(lens.surfaces)
    return lens


def _minus_flat():
    lens = _iris()
    lens.surfaces[3].geometry.radius = -be.inf
    return lens


@pytest.mark.parametrize(
    "made",
    [
        lambda: _on_glass(3),
        lambda: _on_glass(4),
        lambda: _iris(material=IdealMaterial(n=1.005)),
        lambda: _iris(material=IdealMaterial(n=1.0005)),
        lambda: _iris(material=IdealMaterial(n=1.0, k=1e-3)),
        _no_stop,
        lambda: _flag_on(0),
        lambda: _flag_on(-1),
        _minus_flat,
    ],
    ids=[
        "front of a glass",
        "back of a glass",
        "next to n=1.005",
        "next to n=1.0005",
        "next to an absorbing medium",
        "no stop",
        "object surface",
        "image surface",
        "radius -inf",
    ],
)
def test_any_other_lens_is_left_alone(session, fake, made):
    """Mutations: one side, a loose n check, k not looked at, or a bound gone."""
    lens = made()
    radii = _radii(lens)
    assert _radii(_stored(session, fake, lens)) == radii


def test_a_plane_stop_stays_the_plane_it_is(session, fake):
    """Mutation: set the radius of a stop that is flat already."""
    lens = _iris(radius=be.inf)
    geometry = lens.surfaces[3].geometry
    assert type(geometry) is Plane
    assert _stored(session, fake, lens).surfaces[3].geometry is geometry


@pytest.mark.parametrize("at", [1, 7], ids=["surface 1", "last before the image"])
@pytest.mark.parametrize("radius", [8.0, -8.0])
def test_a_free_stop_at_either_end_is_stored_flat(session, fake, at, radius):
    """Mutations: a bound one too narrow, or a positive radius only."""
    lens = _iris(at=at, radius=radius)
    assert lens.surfaces.stop_index == at and _radius(lens, at) == radius
    assert _radius(_stored(session, fake, lens), at) == math.inf


def test_the_flat_iris_is_in_the_saved_file(session, fake):
    """Guards that save_lens and load_lens keep the flat stop."""
    fake([_point(_iris())])
    handle = _ask(session)["candidates"][0]["handle"]
    session.save_lens(handle, "iris.json")
    again = session.load_lens(path="iris.json")["handle"]
    assert _radius(session._get(again), 3) == math.inf
    assert session._get(again).surfaces.stop_index == 3


# -- vignetting and numbers ---------------------------------------------------


def _factor_lines(candidate):
    return [w for w in candidate["warnings"] if w.startswith("vignetting_factors:")]


def test_the_vignetting_line_names_field_and_factor(session, fake):
    """Mutation: read one of vx and vy only, or say a line for zeros."""
    by_x, by_y = CookeTriplet(), CookeTriplet()
    by_x.fields.fields[2].vx = 0.5
    by_y.fields.fields[1].vy = 0.25
    fake([_point(by_x), _point(by_y), _point()])
    lines = [_factor_lines(c) for c in _ask(session)["candidates"]]
    assert [len(found) for found in lines] == [1, 1, 0]
    assert "at y = 20 (vx 0.5, vy 0)." in lines[0][0]
    assert "at y = 14 (vx 0, vy 0.25)." in lines[1][0]


def test_the_warnings_of_a_candidate_are_those_of_verify_lens(
    session, fake, monkeypatch
):
    """Mutations: drop ``report["warnings"]``, or add a word of its own."""
    lens = CookeTriplet()
    lens.fields.fields[2].vy = 0.25
    fake([_point(lens)])
    verify = session.verify_lens

    def warned(handle, position=None):
        report = verify(handle, position)
        return {**report, "warnings": ["a first warning", *report["warnings"]]}

    monkeypatch.setattr(session, "verify_lens", warned)
    candidate = _ask(session)["candidates"][0]
    said = verify(candidate["handle"])["warnings"]
    assert candidate["warnings"] == ["a first warning", *said]
    assert len(_factor_lines(candidate)) == 1


def test_every_factor_of_a_lens_is_in_one_vignetting_line(session, fake):
    """Mutation: a line per factor, or the first factor only."""
    lens = CookeTriplet()
    for field in lens.fields.fields[1:]:
        field.vx, field.vy = 0.5, 0.25
    fake([_point(lens)])
    (line,) = _factor_lines(_ask(session)["candidates"][0])
    assert "at y = 14 (vx 0.5, vy 0.25), y = 20 (vx 0.5, vy 0.25)." in line


def test_metrics_that_are_not_finite_are_null(session, fake):
    """Mutation: test with isnan in place of isfinite."""
    metrics = {"a": math.nan, "b": math.inf, "c": -math.inf, "d": 1.5}
    fake([_point(metrics=metrics)])
    result = _ask(session)
    assert result["candidates"][0]["metrics"] == {
        "a": None,
        "b": None,
        "c": None,
        "d": 1.5,
    }
    json.dumps(result, allow_nan=False)


# -- warnings -----------------------------------------------------------------


def test_the_warnings_of_the_generator(session, fake):
    """Mutations: keep a text twice, every category, or no ``always`` filter."""

    def speak():
        warnings.warn("both", UserWarning, stacklevel=1)
        warnings.warn("only recorded", UserWarning, stacklevel=1)
        warnings.warn("numbers", RuntimeWarning, stacklevel=1)
        warnings.warn("old", DeprecationWarning, stacklevel=1)

    fake(said=["both"], during=speak)
    for _ in range(2):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = _ask(session)
        assert result["warnings"] == ["both", "only recorded"]


@pytest.mark.parametrize("raised", [None, RuntimeError("boom")])
def test_the_callers_warning_filters_are_as_before(session, fake, raised):
    """Mutation: ``_generate_starts`` sets its filter outside ``catch_warnings``."""
    fake(raising=raised)
    before = list(warnings.filters)
    if raised is None:
        _ask(session)
    else:
        _refused("optic_refused", session)
    assert warnings.filters == before


# -- refusals of the packages -------------------------------------------------

MODEL_FIX = "protolens download"
RETRY_FIX = "another seed"


@pytest.mark.parametrize(
    ("raised", "code", "said", "fix"),
    [
        (ImportError("no protolens here"), "not_installed", "no protolens here",
         "install the optional package or extra"),
        (StartingPointError("no valid design"), "no_design", "no valid design",
         "relax the constraint"),
        (RuntimeError("weights gone: run protolens download"), "missing_data",
         "weights gone", MODEL_FIX),
        (ValueError("file x is wrong; re-download"), "missing_data", "file x",
         MODEL_FIX),
        (FileNotFoundError("no such file: stats.json"), "missing_data",
         "stats.json", MODEL_FIX),
        (json.JSONDecodeError("Expecting value", "", 0), "missing_data",
         "Expecting value", MODEL_FIX),
        (UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
         "missing_data", "invalid start byte", MODEL_FIX),
        (ValueError("SHA256 sum differs"), "missing_data", "sum differs", MODEL_FIX),
        (ValueError("SHA-256 sum differs"), "missing_data", "sum differs",
         MODEL_FIX),
        (ValueError("this bundle has no prior"), "missing_data", "no prior",
         MODEL_FIX),
        (ValueError("n_elements must satisfy lo <= hi"), "bad_input",
         "must satisfy", "correct the named argument"),
        (RuntimeError("out of memory"), "optic_refused",
         "RuntimeError: out of memory", RETRY_FIX),
        (KeyError("slot"), "optic_refused", "KeyError: 'slot'", RETRY_FIX),
        (RuntimeError(), "optic_refused", "RuntimeError.", RETRY_FIX),
        (ValueError("  "), "bad_input", "ValueError.", "correct the named argument"),
    ],
)  # fmt: skip
def test_each_failure_has_its_code_text_and_fix(
    session, fake, raised, code, said, fix
):
    """Mutation: swap two except branches."""
    fake(raising=raised)
    text = _refused(code, session)
    assert said in text
    assert fix in text.split(" Fix: ")[1]
    assert not session._lenses


def test_the_fix_of_missing_data_names_force_and_the_folders(session, fake):
    """Mutation: a fix that tells the user to delete files."""
    fake(raising=FileNotFoundError("gone"))
    fix = _refused("missing_data", session).split(" Fix: ")[1]
    for said in ("`protolens download --force`", "PROTOLENS_HOME", "PROTOLENS_BUNDLE"):
        assert said in fix
    assert "delete" not in fix


def test_the_fix_of_missing_data_is_a_command_for_this_server(session, fake):
    """Mutation: ``protolens download`` alone, which is on nobody's PATH."""
    fake(raising=FileNotFoundError("gone"))
    fix = _refused("missing_data", session).split(" Fix: ")[1]
    folder = Path(__file__).resolve().parents[2]
    assert f'`uv run --project "{folder.as_posix()}" --no-sync protolens download`' in fix
    assert "the same command, but ending in `protolens download --force`" in fix


class _Raising:
    """A finder that fails the import of ``optiland.design``."""

    def __init__(self, raised):
        self.raised = raised

    def find_spec(self, name, path=None, target=None):
        if name == "optiland.design":
            raise self.raised
        return None


@pytest.mark.parametrize(
    ("raised", "code", "fix"),
    [
        (ImportError("no module here"), "not_installed",
         "install the optional package or extra"),
        (RuntimeError("broke on import"), "optic_refused",
         "reinstall the package the message names"),
    ],
)  # fmt: skip
def test_a_failing_import_is_refused(session, monkeypatch, raised, code, fix):
    """Mutations: the import outside its own try, or another fix."""
    monkeypatch.delitem(sys.modules, "optiland.design")
    monkeypatch.delattr(optiland, "design")
    monkeypatch.setattr(sys, "meta_path", [_Raising(raised), *sys.meta_path])
    text = _refused(code, session)
    assert str(raised) in text
    assert fix in text.split(" Fix: ")[1]


# -- our own bounds -----------------------------------------------------------


@pytest.mark.parametrize(
    ("changed", "code"),
    [
        ({"fno": 0.9}, "out_of_range"),
        ({"fno": 16.1}, "out_of_range"),
        ({"fno": math.nan}, "out_of_range"),
        ({"hfov": 1.9}, "out_of_range"),
        ({"hfov": 80.1}, "out_of_range"),
        ({"n_elements": 0}, "out_of_range"),
        ({"n_elements": 19}, "out_of_range"),
        ({"n_elements": [0, 4]}, "out_of_range"),
        ({"n_elements": [4, 19]}, "out_of_range"),
        ({"n_elements": [4]}, "bad_input"),
        ({"n_elements": []}, "bad_input"),
        ({"n_elements": [4, 5, 6]}, "bad_input"),
        ({"n_elements": True}, "bad_input"),
        ({"n_elements": [True, 4]}, "bad_input"),
        ({"n_elements": [4.5, 8]}, "bad_input"),
        ({"n": 0}, "out_of_range"),
        ({"n": 9}, "out_of_range"),
        ({"n": True}, "bad_input"),
        ({"seed": -1}, "out_of_range"),
        ({"seed": 2**31}, "out_of_range"),
        ({"seed": True}, "bad_input"),
        ({"effort": "auto"}, "unknown_name"),
        ({"efl": 0}, "out_of_range"),
        ({"efl": math.inf}, "out_of_range"),
        ({"max_ttl": 0}, "out_of_range"),
        ({"max_ttl": math.inf}, "out_of_range"),
        ({"min_bfd": 0}, "out_of_range"),
        ({"min_bfd": math.inf}, "out_of_range"),
        ({"catalogs": []}, "bad_input"),
        ({"catalogs": "schott"}, "bad_input"),
        ({"catalogs": [1]}, "bad_input"),
    ],
)
def test_what_is_outside_the_bounds_never_reaches_optiland(
    session, fake, changed, code
):
    """Mutation: drop one of the checks."""
    made = fake()
    arguments = {"fno": 4.0, "hfov": 10.0, "efl": 50.0, **changed}
    with pytest.raises(ValueError) as info:
        session.starting_points(**arguments)
    assert str(info.value).startswith(f"[{code}] "), str(info.value)
    assert made.calls == []


@pytest.mark.parametrize(
    "changed", [{"fno": 0.9}, {"hfov": 81}, {"n_elements": [4, 19]}]
)
def test_the_range_message_names_the_whole_range(session, fake, changed):
    """Mutation: name the broken bound only."""
    fake()
    with pytest.raises(ValueError) as info:
        session.starting_points(**{"fno": 4.0, "hfov": 10.0, "efl": 50.0, **changed})
    for said in ("f/0.95 to 16", "2 to 80 deg", "1 to 18 elements"):
        assert said in str(info.value)


def test_the_range_message_of_hfov_says_it_is_half_the_field(session, fake):
    """Mutation: the message without the words."""
    fake()
    with pytest.raises(ValueError) as info:
        session.starting_points(4.0, 1.9, 50.0)
    said = "hfov (half the field) 1.9 is outside the range: "
    assert said in str(info.value)


@pytest.mark.parametrize(
    "changed",
    [
        {"fno": 0.95},
        {"fno": 16},
        {"hfov": 2},
        {"hfov": 80},
        {"n_elements": 1},
        {"n_elements": 18},
        {"n_elements": [1, 18]},
        {"n": 1},
        {"n": 8},
        {"seed": 0},
        {"seed": 2**31 - 1},
    ],
)
def test_the_ends_of_each_range_pass(session, fake, changed):
    """Mutation: an end of a range made exclusive."""
    made = fake()
    session.starting_points(**{"fno": 4.0, "hfov": 10.0, "efl": 50.0, **changed})
    assert len(made.calls) == 1


# -- Esc and failures while the lenses are stored -----------------------------


@pytest.fixture
def token():
    made = CancelToken()
    reset = CALL_TOKEN.set(made)
    yield made
    CALL_TOKEN.reset(reset)


def _on_verify(monkeypatch, session, then, at):
    """Run ``then`` in the ``at``-th call of verify_lens; return the calls."""
    calls = []
    verify = session.verify_lens

    def wrapped(handle, position=None):
        calls.append(handle)
        report = verify(handle, position)
        if len(calls) == at:
            then()
        return report

    monkeypatch.setattr(session, "verify_lens", wrapped)
    return calls


def _lens_events(viewer):
    return [e for e in viewer.events if e.get("event") == "lens"]


def _call_done(viewer, tool):
    viewer.wait_for(
        lambda events: any(
            e.get("event") == "call" and e.get("tool") == tool for e in events
        ),
        timeout=TIMEOUT,
    )


def test_cancelled_during_the_generation_nothing_is_stored(
    session, fake, token, viewer
):
    """Mutation: drop both looks at the token."""
    fake([_point(), _point()], during=token.cancel)
    _refused("cancelled", session)
    assert not session._lenses
    _call_done(viewer, "starting_points")
    assert _lens_events(viewer) == []


@pytest.mark.parametrize(("at", "verified"), [(1, 1), (2, 2)])
def test_cancelled_during_verify_lens_the_new_handles_go(
    session, fake, token, viewer, monkeypatch, at, verified
):
    """Mutations: no look before a candidate, none at the end, or no delete."""
    before = session.load_lens(sample="CookeTriplet")["handle"]
    fake([_point(), _point()])
    calls = _on_verify(monkeypatch, session, token.cancel, at)
    _call_done(viewer, "load_lens")
    viewer.reset()
    _refused("cancelled", session)
    assert len(calls) == verified
    assert list(session._lenses) == [before]
    _call_done(viewer, "starting_points")
    assert _lens_events(viewer) == []


@pytest.mark.parametrize(
    ("raised", "code"),
    [(RuntimeError("check broke"), "optic_refused"), (KeyboardInterrupt(), None)],
)
def test_a_failure_while_storing_takes_the_new_handles_back(
    session, fake, monkeypatch, raised, code
):
    """Mutation: no try around the storing."""
    before = session.load_lens(sample="CookeTriplet")["handle"]
    fake([_point(), _point()])

    def fail():
        raise raised

    _on_verify(monkeypatch, session, fail, 2)
    if code is None:
        with pytest.raises(KeyboardInterrupt):
            _ask(session)
    else:
        assert "check broke" in _refused(code, session)
    assert list(session._lenses) == [before]


def test_a_plain_value_error_in_an_entry_is_refused_and_keeps_nothing(
    session, fake, monkeypatch
):
    """Mutation: pass every ValueError through as it is."""
    before = session.load_lens(sample="CookeTriplet")["handle"]
    fake([_point(), _point()])

    def fail(*args):
        raise ValueError("plain words")

    monkeypatch.setattr(session_module, "_start_candidate", fail)
    text = _refused("optic_refused", session)
    assert "ValueError: plain words" in text
    assert RETRY_FIX in text.split(" Fix: ")[1]
    assert list(session._lenses) == [before]


# -- the caller's backend -----------------------------------------------------


@pytest.mark.parametrize("raised", [None, RuntimeError("boom")])
def test_the_callers_backend_is_put_back(set_test_backend, session, fake, raised):
    """Mutation: the NumPy block does not put the backend back."""
    entry = be.get_backend()
    made = fake(raising=raised)
    if raised is None:
        _ask(session)
    else:
        _refused("optic_refused", session)
    assert made.backends == ["numpy"]
    assert be.get_backend() == entry


# -- the watch window ---------------------------------------------------------


def test_the_window_is_shown_the_passing_lens_only(session, fake, viewer):
    """Mutation: drop the name from ``_WATCH_LENS_TOOLS``, or show rank 1."""
    fake([_point(_bad()), _point()])
    result = _ask(session)
    _call_done(viewer, "starting_points")
    (shown,) = _lens_events(viewer)
    assert shown["handle"] == result["candidates"][1]["handle"]
    assert shown["tool"] == "starting_points"
    viewer.reset()
    fake([_point(_bad())])
    _ask(session)
    _call_done(viewer, "starting_points")
    assert _lens_events(viewer) == []


# -- through the server -------------------------------------------------------


def test_the_server_takes_an_integer_and_a_list(tmp_path, fake):
    """Mutation: n_elements typed as one of the two only, or another annotation."""
    made = fake()
    server = srv.create_server(tmp_path)
    request = {"fno": 4.0, "hfov": 10.0, "efl": 50.0}

    async def run():
        async with Client(server) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            good = [
                await client.call_tool("starting_points", {**request, "n_elements": v})
                for v in (5, [4, 6])
            ]
            bad = [
                await client.call_tool("starting_points", {**request, **extra})
                for extra in (
                    {"n_elements": True},
                    {"n_elements": [True, 4]},
                    {"device": "cpu"},
                )
            ]
            return tools["starting_points"], good, bad

    tool, good, bad = asyncio.run(run())
    assert [r.is_error for r in good] == [False, False]
    assert [c[1]["n_elements"] for c in made.calls] == [5, (4, 6)]
    assert [r.is_error for r in bad] == [True, True, True]
    assert all("[bad_input]" in r.content[0].text for r in bad)
    note = tool.annotations
    assert (
        note.read_only_hint,
        note.destructive_hint,
        note.idempotent_hint,
        note.open_world_hint,
    ) == (False, False, False, True)
    assert tool.description == inspect.getdoc(DesignSession.starting_points)


def test_starting_the_server_imports_no_generator(tmp_path):
    """Mutation: ``import optiland.design`` at the top of the session module."""
    code = (
        "import sys\n"
        "from optivibe_optiland.server import create_server\n"
        "create_server(sys.argv[1])\n"
        "print([m for m in ('protolens', 'optiland.design') if m in sys.modules])\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


# -- the real generator -------------------------------------------------------


def _shape(lens):
    return [
        (float(s.geometry.radius), float(s.thickness), s.material_post.name)
        if hasattr(s.material_post, "name")
        else (float(s.geometry.radius), float(s.thickness), None)
        for s in list(lens.surfaces)[1:-1]
    ]


def test_the_real_generator(tmp_path, monkeypatch):
    """Focal length, f/# and field come out as asked; the seed gives the same lens.

    Mutations: swap two of the three positional arguments, drop the seed, or
    hand the full field over as ``hfov``.
    """
    required = os.environ.get("PROTOLENS_HOME") or os.environ.get("PROTOLENS_BUNDLE")
    if not required and importlib.util.find_spec("protolens") is None:
        pytest.skip("protolens is not installed")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    shapes = []
    for _ in range(2):
        session = DesignSession(tmp_path)
        try:
            try:
                result = session.starting_points(
                    4.0, 10.0, 50.0, n=1, effort="fast", seed=3
                )
            except ValueError as exc:
                text = str(exc)
                missing = text.startswith("[missing_data]")
                if not required and missing and "not in the cache" in text:
                    pytest.skip("the model files are not in the cache")
                raise
            handle = result["handle"]
            assert handle is not None, result
            first = session.first_order(handle)
            assert first["EFL"] == pytest.approx(50.0, rel=0.01)
            assert first["FNO"] == pytest.approx(4.0, rel=0.01)
            lens = session._get(handle)
            largest = max(float(field.y) for field in lens.fields.fields)
            assert largest == pytest.approx(10.0)
            shapes.append(_shape(lens))
        finally:
            session.close()
    assert shapes[0] == shapes[1]


def test_the_name_is_among_the_tools_that_change_a_lens():
    assert "starting_points" in session_module._WATCH_LENS_TOOLS
