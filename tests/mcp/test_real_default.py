"""Real ray aiming is on for a new, a loaded and a generated lens.

The mode is read on the lens of the handle. A lens that comes with paraxial
aiming gets "robust" and the answer says so; a choice made afterwards stays. A
run thrown away for rays that do not get through a real-aimed lens says why.

The mutations these catch are named at each test.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

pytest.importorskip("mcp")

from optiland.fileio import save_optiland_file  # noqa: E402
from optiland.samples.objectives import (  # noqa: E402
    CookeTriplet,
    PetzvalLens,
    WideAngle100FOV,
)

from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design import optimize as opt  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_air_crossed import _fail_report, _outcomes  # noqa: E402
from test_get_viewer_lens import _ok, _wire, make  # noqa: E402, F401
from test_links import _linked, _zmx_with_a_pickup  # noqa: E402
from test_starting_points import _point, fake  # noqa: E402, F401
from test_tolerance_time_limit import (  # noqa: E402
    MC,
    STATS,
    _call,
    _ender,
    _on_trials,
    _pace,
    _said,
)
from test_two_stage_floors import _play, _stage, _start  # noqa: E402
from test_two_stage_floors import _run as _run_stages  # noqa: E402
from test_zoom import _positions, _zoom  # noqa: E402
from test_zoom_optimize import RADIUS_1, TRACK, _stub  # noqa: E402
from test_zoom_optimize import _run as _run_zoom  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

ON = (
    'ray_aiming: this lens came with paraxial aiming; real aiming ("robust") is now '
    'on, so its numbers can differ. set_system with ray_aiming "paraxial" goes back.'
)
NO_WAY = "with the real stop filled, some rays do not get through this lens"
# a config with every kind of key
OWN = {"max_iter": 7, "tol": 1e-5, "cache": True}
LOST = ["trace_error", "trace_nonfinite"]


@pytest.fixture
def session(tmp_path):
    made = DesignSession(tmp_path)
    yield made
    made.close()


def _config(session, handle) -> dict:
    return dict(session._get(handle).ray_tracer.ray_aiming_config)


def _mode(session, handle) -> str:
    return _config(session, handle)["mode"]


def _aim(session, handle, mode, **keys):
    session._get(handle).ray_tracer.set_aiming(mode, **keys)


def _about_aiming(result) -> list[str]:
    return [w for w in result["warnings"] if w.startswith("ray_aiming:")]


# --- new lenses -------------------------------------------------------------------


def test_a_new_lens_and_a_built_one_have_real_aiming(session):
    """Mutation: the mode not set in new_lens."""
    handle = session.new_lens()["handle"]
    assert _mode(session, handle) == "robust"
    built = session.build_lens(
        handle,
        [
            {"radius": 30.0, "thickness": 4.0, "material": "N-BK7", "is_stop": True},
            {"radius": -50.0, "thickness": 46.0, "material": "air"},
        ],
    )
    assert built["handle"] == handle
    assert _mode(session, handle) == "robust"


def test_every_candidate_is_verified_with_real_aiming(session, fake, monkeypatch):  # noqa: F811
    """Mutations: the mode not set; set only after the candidate is verified."""
    fake(points=[_point(), _point(spot=7.0)])
    seen = []
    real = session.verify_lens

    def spy(handle, *args, **kwargs):
        seen.append(_mode(session, handle))
        return real(handle, *args, **kwargs)

    monkeypatch.setattr(session, "verify_lens", spy)
    result = session.starting_points(4.0, 10.0, 50.0)
    assert seen == ["robust", "robust"]
    assert [_mode(session, c["handle"]) for c in result["candidates"]] == seen


# --- loaded lenses ----------------------------------------------------------------


@pytest.mark.parametrize("suffix", [".json", ".zmx", ".seq", ".len"])
def test_a_file_gets_real_aiming_and_says_so_once_and_first(session, suffix):
    """Mutations: the mode not set in load_lens; the warning left out, put last or
    said twice.
    """
    source = session.load_lens(sample="CookeTriplet")["handle"]
    _aim(session, source, "paraxial")
    session.save_lens(source, f"lens{suffix}")
    result = session.load_lens(path=f"lens{suffix}")
    assert _mode(session, result["handle"]) == "robust"
    assert result["warnings"][0] == ON
    assert _about_aiming(result) == [ON]


def test_the_warning_stands_before_another_one(session, tmp_path):
    """Mutation: the warning put after the others."""
    lens = CookeTriplet()
    lens.pickups.add(1, "radius", 2, scale=-1.0)
    save_optiland_file(lens, str(tmp_path / "linked.json"))
    result = session.load_lens(path="linked.json")
    first, second = result["warnings"]
    assert first == ON
    assert second.startswith("links_fixed:")
    assert _mode(session, result["handle"]) == "robust"


def test_a_sample_gets_real_aiming(session):
    """Mutation: the mode not set for a sample."""
    result = session.load_lens(sample="CookeTriplet")
    assert _mode(session, result["handle"]) == "robust"
    assert result["warnings"] == [ON]


@pytest.mark.parametrize("source", ["zmx", "sample"])
def test_a_lens_rebuilt_without_its_links_gets_real_aiming(
    session, tmp_path, monkeypatch, source
):
    """Mutation: in load_lens the lens read before its links are taken off."""
    if source == "zmx":
        given = {"path": _zmx_with_a_pickup(session, tmp_path)}
    else:
        monkeypatch.setattr(
            ses.samples, "CookeTriplet", lambda: _linked("radius pickup")
        )
        given = {"sample": "CookeTriplet"}
    result = session.load_lens(**given)
    assert _mode(session, result["handle"]) == "robust"
    assert result["warnings"][0] == ON
    assert any(w.startswith("links_fixed:") for w in result["warnings"])


def test_a_zoom_file_gets_real_aiming(session):
    """Mutations: the mode not set in the zoom branch; the warning after the zoom's
    own; set on the handle only after the positions were made.
    """
    source = _zoom(session)
    assert _mode(session, source) == "paraxial"
    session.save_lens(source, "zoom.json")
    result = session.load_lens(path="zoom.json")
    assert _mode(session, result["handle"]) == "robust"
    assert result["warnings"][0] == ON
    assert len(result["warnings"]) > 1
    assert _about_aiming(result) == [ON]


@pytest.mark.parametrize("zoom", [False, True], ids=["lens", "zoom"])
@pytest.mark.parametrize("mode", ["robust", "iterative"])
def test_a_lens_that_aims_keeps_its_config(session, mode, zoom):
    """Mutations: every loaded lens set to robust; a warning for every lens."""
    source = _zoom(session) if zoom else session.load_lens(sample="CookeTriplet")
    source = source if zoom else source["handle"]
    _aim(session, source, mode, **OWN)
    session.save_lens(source, "aimed.json")
    result = session.load_lens(path="aimed.json")
    assert _config(session, result["handle"]) == {"mode": mode, **OWN}
    assert _about_aiming(result) == []


def test_a_telecentric_lens_gets_real_aiming_too(session):
    """Mutation: the lens with the telecentric flag left on its own aiming."""
    result = session.load_lens(sample="UVProjectionLens")
    assert session._get(result["handle"]).obj_space_telecentric
    assert _mode(session, result["handle"]) == "robust"
    assert _about_aiming(result) == [ON]


def test_a_wide_lens_reads_its_spot_straight_after_load(session, tmp_path):
    """Mutation: the mode not set in load_lens (paraxial reads about 1000 times
    the spot).
    """
    save_optiland_file(WideAngle100FOV(), str(tmp_path / "wide.json"))
    handle = session.load_lens(path="wide.json")["handle"]
    result = session.evaluate(handle, ["rms_spot_um"], fields=[1.0])
    (row,) = result["rows"]
    assert row["value"] < 2.0
    assert _about_aiming(result) == []


def test_a_zemax_file_says_that_it_does_not_carry_the_aiming(session):
    """Mutation: the old text, which says what the file loads back as."""
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    result = session.save_lens(handle, "aimed.zmx")
    assert result["warnings"][0] == (
        "ray_aiming: the zemax file does not carry this lens's ray aiming "
        '("robust").'
    )


# --- a choice that stays (guards for a later change) --------------------------------


def test_paraxial_set_by_hand_stays(session):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.set_system(handle, ray_aiming="paraxial")
    session.set_surface(handle, 6, thickness=42.0)
    assert _mode(session, handle) == "paraxial"
    copied = session.copy_lens(handle)["handle"]
    assert _mode(session, copied) == "paraxial"
    warm = session.lens_at_temperature(handle, 40.0, mount_cte=23.6e-6)["handle"]
    assert _mode(session, warm) == "paraxial"
    session.optimize(
        handle, [{"type": "thickness", "surface": 6}], default_merit={"kind": "spot"}
    )
    assert _mode(session, handle) == "paraxial"
    saved = session.save_candidate(handle, "kept")
    text = json.loads((session.root / saved["path"]).read_text(encoding="utf-8"))
    assert text["ray_tracer"]["ray_aiming_config"]["mode"] == "paraxial"


def test_a_copy_keeps_the_keys_of_a_robust_lens(session):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    _aim(session, handle, "robust", **OWN)
    want = {"mode": "robust", **OWN}
    assert _config(session, session.copy_lens(handle)["handle"]) == want
    warm = session.lens_at_temperature(handle, 40.0, mount_cte=23.6e-6)["handle"]
    assert _config(session, warm) == want


def test_a_lens_from_the_window_keeps_paraxial(make):  # noqa: F811
    optic = _wire(CookeTriplet())
    session, _fake = make(lambda n, _v: _ok(n, optic, "edited", 1))
    result = session.get_viewer_lens()
    assert _mode(session, result["handle"]) == "paraxial"


# --- the reason of a no -------------------------------------------------------------


def _off(session, lens) -> tuple[str, list[dict], list[dict]]:
    """``lens`` with its curved radii 2 % off, its handle and what a run is given."""
    f2 = float(np.ravel(lens.paraxial.f2())[0])
    curved = [
        k
        for k in range(1, len(lens.surfaces) - 1)
        if abs(float(np.ravel(lens.surfaces[k].geometry.radius)[0])) < 1e6
    ]
    for i, k in enumerate(curved):
        radius = float(np.ravel(lens.surfaces[k].geometry.radius)[0])
        lens.updater.set_radius(radius * (1.02 if i % 2 else 0.98), k)
    handle = session._store(lens)["handle"]
    variables = [{"type": "radius", "surface": k} for k in curved]
    return handle, variables, [{"name": "f2", "target": f2}]


@pytest.mark.usefixtures("first_pass_alone")
def test_a_real_run_that_loses_rays_says_why(session, monkeypatch):
    """Mutations: the sentence left out; put after "restored"; the mode not passed."""
    lens = PetzvalLens()
    lens.ray_tracer.set_aiming("robust")
    handle, variables, operands = _off(session, lens)
    outcomes = _outcomes(monkeypatch)
    result = session.optimize(
        handle, variables, operands, default_merit={"kind": "spot"}, floors=None
    )
    (outcome,) = outcomes
    assert set(outcome.failed_checks) & set(LOST)
    assert result["verdict"] != "pass"
    assert result["why"].endswith(f"; {NO_WAY}; restored")


@pytest.mark.parametrize("check", LOST)
@pytest.mark.parametrize("mode", ["robust", "iterative"])
def test_either_lost_ray_check_brings_the_sentence(session, monkeypatch, mode, check):
    """Mutations: one of the two names left out; only "robust" counted as real."""
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    _aim(session, handle, mode)
    _stub(monkeypatch, lambda problem: None)
    _fail_report(monkeypatch, (check,))
    result = session.optimize(handle, [RADIUS_1], [TRACK], floors=None)
    assert result["why"].endswith(f"; {NO_WAY}; restored")


@pytest.mark.parametrize(
    ("mode", "checks"),
    [
        ("paraxial", ("trace_error",)),
        ("paraxial", ("trace_nonfinite",)),
        ("robust", ("field_blocked",)),
        ("robust", ("edge_thickness_air_s2", "edge_thickness_s1")),
    ],
    ids=["paraxial-error", "paraxial-nonfinite", "blocked", "crossing edge"],
)
def test_no_sentence_for_another_end(session, monkeypatch, mode, checks):
    """Mutations: the mode not asked; any failed check taken."""
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    _aim(session, handle, mode)
    _stub(monkeypatch, lambda problem: None)
    _fail_report(monkeypatch, checks)
    outcomes = _outcomes(monkeypatch)
    result = session.optimize(handle, [RADIUS_1], [TRACK], floors=None)
    assert outcomes[0].failed_checks == checks
    assert result["why"].endswith("; restored")
    assert NO_WAY not in result["why"]


def test_an_incomplete_restore_stays_last(session, monkeypatch):
    """Mutation: the sentence put at the end of ``why``."""
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    note = "restore incomplete: surfaces.1 differ from the start"
    _stub(monkeypatch, lambda problem: None)
    _fail_report(monkeypatch, ("trace_error",))
    monkeypatch.setattr(opt, "_restore", lambda *args: note)
    result = session.optimize(handle, [RADIUS_1], [TRACK], floors=None)
    assert result["why"].endswith(f"; {NO_WAY}; {note}")


@pytest.mark.parametrize(
    "note",
    [
        "",
        "restore incomplete: wide; restore: surfaces.1 differ from the start",
        "a note of another kind",
    ],
    ids=["restored", "incomplete", "neither"],
)
def test_a_position_named_like_a_restore_note_is_not_cut(session, monkeypatch, note):
    """Mutations: cut at the last "; restore"; no end found taken as a place."""
    handle = _zoom(session)
    session.set_zoom(handle, _positions(names=("wide", "wide; restore", "tele")))
    _aim(session, handle, "robust")
    _stub(monkeypatch, lambda problem: None)
    _fail_report(monkeypatch, ("trace_error",), at_call=2)
    if note:
        monkeypatch.setattr(opt, "_restore", lambda *args: note)
    why = _run_zoom(session, handle, [RADIUS_1], operands=[TRACK])["why"]
    failed = "position wide; restore does not verify (fail): stub"
    if note == "a note of another kind":
        assert why == f"{failed}; {note}; {NO_WAY}"
    else:
        assert why == f"{failed}; {NO_WAY}; {note or 'restored'}"


def test_a_zoom_says_why_for_its_position(session, monkeypatch):
    """Mutations: the zoom answer built without the mode; only the first failed
    check read.
    """
    handle = _zoom(session)
    _aim(session, handle, "robust")
    _stub(monkeypatch, lambda problem: None)
    checks = ("field_blocked", "edge_thickness_s1", "edge_thickness_s3")
    _fail_report(monkeypatch, (*checks, "trace_nonfinite"), at_call=2)
    result = _run_zoom(session, handle, [RADIUS_1], operands=[TRACK])
    assert result["why"].startswith("position mid does not verify")
    assert result["why"].endswith(f"; {NO_WAY}; restored")


def test_two_stages_say_why(session, monkeypatch):
    """Mutation: the sentence left out of the staged answer."""
    stage = _stage(kept=False)
    _play(monkeypatch, stage, stage)
    unused = _stages_with_checks(monkeypatch, [(), ("trace_error",)])
    handle = _start(session)
    _aim(session, handle, "robust")
    result = _run_stages(session, handle)
    assert unused == []
    assert result["why"].endswith(f"; {NO_WAY}; restored")


def _stages_with_checks(monkeypatch, checks) -> list:
    """Give each played stage its failed checks; return those not yet used."""
    played = ses.optimize_and_verify
    pending = list(checks)

    def with_checks(*args, **kwargs):
        outcome = played(*args, **kwargs)
        return dataclasses.replace(outcome, failed_checks=pending.pop(0))

    monkeypatch.setattr(ses, "optimize_and_verify", with_checks)
    return pending


# --- a tolerance run on a robust lens (a guard) -------------------------------------


def test_a_monte_carlo_ended_by_the_clock_says_the_trials_done(session, monkeypatch):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    assert _mode(session, handle) == "robust"
    _on_trials(monkeypatch, 2, _ender(monkeypatch, 201.0))
    result = _call(session, handle, MC, trials=5)
    assert result["stop_reason"] == "max_seconds" and result["trials_run"] == 2
    assert _said("trials", 2, 5, STATS, _pace(510, 600)) in result["warnings"]
