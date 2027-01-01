"""The tools do not keep, pass or grade a lens whose pupil folds back.

The lens is one glass with the free stop behind it; ``verify_system`` fails it with
``axial_beam`` (tests/design/test_axial_beam.py). Where the runs of optimize are
stand-ins, the verdict and the reason of each run are what ``verify_system`` says of
the lens it leaves, as in ``optimize_and_verify``. Every test here but the last is
caught by taking the check out; the mutations of the last are named in it.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("mcp")

import test_second_pass as second_pass  # noqa: E402
from optiland.materials import IdealMaterial  # noqa: E402
from optiland.optic import Optic  # noqa: E402

from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design.verify import verify_system  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SPOT, play = second_pass.SPOT, second_pass.play
_call, _r = second_pass._call, second_pass._r

VARS = [
    {"type": "radius", "surface": 1},
    {"type": "radius", "surface": 2},
    {"type": "thickness", "surface": 3},
]
FLOORS = {"min_center_glass": 1.0, "min_edge_glass": 0.5, "min_center_air": 0.5}
NARROW = "on the axis the beam that fills the stop is only"


def _strong(epd, back=-500.0, mode="robust"):
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=np.inf)
    add(index=1, radius=10.0, thickness=8.0, material=IdealMaterial(1.5168))
    add(index=2, radius=back, thickness=4.0)
    add(index=3, thickness=6.0, is_stop=True)
    add(index=4)
    lens.set_aperture("EPD", epd)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.fields.add(y=1.0)
    lens.wavelengths.add(0.5876, is_primary=True)
    lens.ray_tracer.set_aiming(mode)
    return lens


def _number(value):
    return float(np.ravel(value)[0])


def _radius(lens):
    return _number(lens.surfaces[1].geometry.radius)


def _dict(lens):
    return json.dumps(lens.to_dict(), sort_keys=True, default=float)


def _f2(lens):
    return [{"name": "f2", "target": _number(lens.paraxial.f2())}]


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _put(session, lens):
    return session._store(lens)["handle"]


def _run(radius=None, *, before=8.0, after=4.0, **kwargs):
    """A stand-in run that sets the front radius; the check gives verdict and why."""
    spec = _r(before=before, after=after, **kwargs)

    def apply(lens):
        if radius is not None:
            lens.updater.set_radius(radius, 1)
        report = verify_system(lens)
        spec.verdict = "pass" if report.verdict == "pass" else "fail"
        spec.why = None
        if report.verdict != "pass":
            spec.why = (
                f"the optimized lens does not verify ({report.verdict}): "
                f"{report.why}; restored"
            )

    spec.apply = apply
    return spec


def _play(play, monkeypatch, *runs):
    """``play`` the runs, and give each outcome the reason its run found."""
    player = play(*runs)

    def run(*args, **kwargs):
        spec = player.runs[min(len(player.log), len(player.runs) - 1)]
        outcome = player.run(*args, **kwargs)
        why = getattr(spec, "why", None)
        return outcome if why is None else replace(outcome, why=why)

    monkeypatch.setattr(ses, "optimize_and_verify", run)


# at 14 mm the lens is sound with this front radius, and short with that one
SOUND, FOLDED = 10.2, 8.0


def test_the_two_radii_of_the_stand_ins():
    for radius, short in ((SOUND, []), (FOLDED, ["axial_beam"])):
        lens = _strong(14.0)
        lens.updater.set_radius(radius, 1)
        report = verify_system(lens)
        assert [c.name for c in report.checks if c.verdict != "pass"] == short


def test_a_folded_second_pass_leaves_the_first_lens(session, play, monkeypatch):
    _play(play, monkeypatch, _run(SOUND), _run(FOLDED, before=4.0, after=3.0))
    handle = _put(session, _strong(14.0))
    result = _call(session, handle, variables=VARS)
    assert result["verdict"] == "pass"
    assert result["second_pass"]["kept"] is False
    assert NARROW in result["second_pass"]["why"]
    assert _radius(session._get(handle)) == pytest.approx(SOUND)


def test_two_folded_passes_leave_the_start(session, play, monkeypatch):
    _play(play, monkeypatch, _run(FOLDED), _run(FOLDED))
    handle = _put(session, _strong(14.0))
    result = _call(session, handle, variables=VARS)
    assert result["verdict"] == "fail"
    assert result["second_pass"]["kept"] is False
    assert NARROW in result["why"]
    assert _radius(session._get(handle)) == pytest.approx(10.0)


def test_a_folded_firm_stage_leaves_the_light_lens(session, play, monkeypatch):
    folded = [_run(FOLDED, before=4.0, after=3.0) for _ in range(3)]
    # light and firm of the first pass, then both of the second
    _play(play, monkeypatch, _run(SOUND), *folded)
    handle = _put(session, _strong(14.0))
    result = _call(session, handle, variables=VARS, floors=FLOORS, merit=SPOT)
    assert result["verdict"] == "pass"
    assert result["second_pass"]["kept"] is False
    assert _radius(session._get(handle)) == pytest.approx(SOUND)


def test_a_folded_start_without_a_step_fails(session):
    handle = _put(session, _strong(19.0))
    # a real run: one evaluation is too few for a step
    result = session.optimize(
        handle, VARS, floors=None, maxiter=1, default_merit={"kind": "spot"}
    )
    assert result["iterations"] == 0
    assert result["verdict"] == "fail"
    assert NARROW in result["why"]


def test_optimize_does_not_keep_the_lens_that_folds(session):
    lens = _strong(18.0)
    handle = _put(session, lens)
    before = _dict(session._get(handle))
    result = session.optimize(
        handle, VARS, _f2(lens), default_merit={"kind": "spot", "rings": 4}
    )
    assert result["verdict"] == "fail"
    assert result["restored"] is True
    assert NARROW in result["why"]
    second = result["second_pass"]  # None when the first pass did not converge
    assert second is None or second["kept"] is False
    assert _dict(session._get(handle)) == before


def test_grade_fails_the_folded_lens(session, tmp_path):
    system = {
        "aperture_type": "FNO",
        "aperture_value": 1.004,
        "aperture_rel_tol": 0.01,
        "field_type": "angle",
        "field_max_deg": 1.0,
        "field_rel_tol": 0.005,
        "wavelengths_um": [0.5876],
        "primary_wavelength_um": 0.5876,
        "require_real_glass": False,
    }
    row = {
        "id": "fno",
        "metric": "fno",
        "comparator": "le",
        "threshold": 1.1,
        "class": "required",
        "sources": [{"section": "acceptance", "quote": "q"}],
        "note": "",
    }
    brief = {"task_id": "t", "system": system, "criteria": [row]}
    (tmp_path / "c.json").write_text(json.dumps(brief), encoding="utf-8")
    result = session.grade(_put(session, _strong(19.0)), "c.json")
    assert result["system"]["verdict"] == "fail"
    failed = [c["name"] for c in result["system"]["checks"] if c["status"] == "fail"]
    assert failed == ["axial_beam"]
    assert NARROW in result["system"]["why"]
    assert [r["verdict"] for r in result["rows"]] == ["refused"]
    assert result["verdict"] != "pass"


def test_a_ramp_does_not_step_onto_the_folded_lens(session):
    lens = _strong(12.0)
    handle = _put(session, lens)
    result = session.ramp_aperture(
        handle,
        19.0,
        VARS,
        _f2(lens),
        default_merit={"kind": "spot", "rings": 4},
        step=7.0,
    )
    first = result["steps"][0]
    assert (first["value"], first["outcome"]) == (19.0, "rejected")
    assert result["reached_target"] is False
    assert 12.0 < result["final_value"] < 19.0


def _zoom(session):
    """A zoom of the strong lens at 19 mm, sound where the stop is close to it."""
    lens = _strong(19.0, np.inf)
    lens.updater.set_thickness(0.2, 2)
    handle = _put(session, lens)
    positions = [
        {"name": "near", "gaps": {"2": 0.2}},
        {"name": "far", "gaps": {"2": 4.0}},
    ]
    session.set_zoom(handle, positions)
    return handle


def test_a_zoom_with_one_folded_position_fails_and_names_it(session):
    handle = _zoom(session)
    result = session.verify_lens(handle)
    assert result["verdict"] == "fail"
    assert [p["verdict"] for p in result["positions"]] == ["pass", "fail"]
    assert "far" in result["why"]
    assert NARROW in result["why"]
    optimized = session.optimize(
        handle,
        [{"type": "thickness", "surface": 3}],
        default_merit={"kind": "spot", "rings": 4},
    )
    assert optimized["verdict"] == "fail"
    assert "position far does not verify" in optimized["why"]
    assert NARROW in optimized["why"]


# caught: the lens itself set to robust aiming by the check
def test_a_copy_and_a_saved_file_keep_the_aiming(session):
    lens = _strong(14.0, mode="paraxial")
    before = _dict(lens)
    handle = _put(session, lens)
    assert session.verify_lens(handle)["verdict"] == "pass"
    copied = session._get(session.copy_lens(handle)["handle"])
    assert copied.ray_tracer.ray_aiming_config["mode"] == "paraxial"
    assert _dict(copied) == before
    session.save_lens(handle, "lens.json")
    # the file itself: load_lens of the tools sets robust aiming on its own
    text = (session.root / "lens.json").read_text(encoding="utf-8")
    loaded = Optic.from_dict(json.loads(text))
    assert loaded.ray_tracer.ray_aiming_config["mode"] == "paraxial"
    assert _dict(loaded) == before
