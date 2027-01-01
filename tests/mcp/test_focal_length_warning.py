"""optimize and ramp_aperture say when the focal length ran away.

The mutations these catch: the warning never given, start and kept swapped or another
lens read; the rows not looked at, only a row with the start's value looked at,
``f2_range`` counted as a row; the threshold moved, ``abs`` dropped, one direction only;
one afocal lens enough, no afocal exception, ``paraxial.FNO()`` for f2 / EPD; a reading
on a run that is not kept, on a dry run or a refusal, and no ``try``; a warning in each
step of a ramp or from its last step only, or only when the ramp reached its target; a
folded lens left out; Python quotes in the row, 3 digits.
"""

from __future__ import annotations

import copy
import json
import math
import re
from types import SimpleNamespace

import numpy as np
import pytest

import optiland.backend as be

pytest.importorskip("mcp")

from optiland.optic import Optic  # noqa: E402
from optiland.optimization import OptimizationProblem  # noqa: E402
from optiland.paraxial import Paraxial  # noqa: E402
from optiland.physical_apertures import RadialAperture  # noqa: E402

import optivibe_optiland.design.optimize as opt  # noqa: E402
import optivibe_optiland.session as ses  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SPOT = {"kind": "spot"}
ONE_RADIUS = [{"type": "radius", "surface": 1}]


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _num(value):
    return float(np.ravel(be.to_numpy(value))[0])


def _f2(lens):
    return _num(lens.paraxial.f2())


def _cooke(session):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    return handle, session._get(handle)


def _put(session, lens):
    handle = session.new_lens()["handle"]
    session._lenses[handle] = lens
    return handle


def _variables(lens):
    """Every curved surface's curvature and the last gap."""
    last = len(lens.surfaces) - 2
    curved = [
        {"type": "reciprocal_radius", "surface": k}
        for k in range(1, last + 1)
        if math.isfinite(_num(lens.surfaces[k].geometry.radius))
    ]
    return [*curved, {"type": "thickness", "surface": last}]


def _run(session, handle, operands=None, **extra):
    """A real run that moves the focal length unless a row holds it."""
    result = session.optimize(
        handle,
        _variables(session._get(handle)),
        operands,
        default_merit=SPOT,
        floors=None,
        max_seconds=300,
        **extra,
    )
    json.dumps(result, allow_nan=False)
    return result


def _cheap(session, handle, **extra):
    extra.setdefault("floors", None)
    result = session.optimize(
        handle, ONE_RADIUS, default_merit=SPOT, maxiter=5, **extra
    )
    json.dumps(result, allow_nan=False)
    return result


def _ours(result):
    return [w for w in result["warnings"] if w.startswith("focal_length:")]


def _text(before, after):
    return (
        f"focal_length: the focal length went from {before:.4g} to {after:.4g} mm, "
        "and no row of the merit sets it. To hold it, add "
        f'{{"name": "f2", "target": {before:.4g}}} to operands; if the change is '
        "wanted, ignore this. Tell the user."
    )


def _counted(monkeypatch):
    """Count the calls of the helper; it still answers."""
    calls = []
    real = ses._focal_length_warning

    def helper(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(ses, "_focal_length_warning", helper)
    return calls


def _lens(f2, epd=10.0):
    """A lens as far as the helper reads it."""
    return SimpleNamespace(
        paraxial=SimpleNamespace(f2=lambda: be.array(f2), EPD=lambda: be.array(epd))
    )


def _warn(before, after, operands=None):
    return ses._focal_length_warning(_lens(before), _lens(after), operands)


# --- real runs ---------------------------------------------------------------


def test_a_run_that_moves_the_focal_length_says_so_last(session):
    handle, start = _cooke(session)
    result = _run(session, handle)
    assert result["verdict"] == "pass", result["why"]
    before, after = _f2(start), _f2(session._get(handle))
    assert abs(after - before) > 0.01 * before
    assert _ours(result) == [_text(before, after)]
    assert result["warnings"][-1] == _text(before, after)


@pytest.mark.parametrize("name", ["f2", "f1"])
def test_a_focal_length_row_with_the_start_s_value_gives_no_warning(session, name):
    handle, start = _cooke(session)
    target = _num(getattr(start.paraxial, name)())
    result = _run(session, handle, [{"name": name, "target": target}])
    assert result["verdict"] == "pass", result["why"]
    assert _ours(result) == []


def test_a_focal_length_row_with_a_new_target_gives_no_warning(session):
    handle, start = _cooke(session)
    result = _run(session, handle, [{"name": "f2", "target": 60.0}])
    assert result["verdict"] == "pass", result["why"]
    assert abs(_f2(session._get(handle)) - _f2(start)) > 0.01 * _f2(start)
    assert _ours(result) == []


def test_the_focal_length_of_a_group_is_not_a_focal_length_row(session):
    handle, start = _cooke(session)
    row = {"name": "f2_range", "start": 1, "end": 2, "target": 30.0}
    result = _run(session, handle, [row])
    assert result["verdict"] == "pass", result["why"]
    before, after = _f2(start), _f2(session._get(handle))
    assert abs(after - before) > 0.01 * before
    assert _ours(result) == [_text(before, after)]


def test_the_focal_warning_comes_after_the_quality_and_color_warnings(
    session, monkeypatch
):
    monkeypatch.setattr(ses, "_color_growth_warning", lambda *a: "lateral_color: x")
    monkeypatch.setattr(ses, "_quality_worse_warning", lambda *a: "quality_worse: x")
    monkeypatch.setattr(ses, "_focal_length_warning", lambda *a: "focal_length: x")
    handle, _ = _cooke(session)
    result = _cheap(session, handle, floors="default")
    assert result["verdict"] == "pass", result["why"]
    assert result["warnings"][-3:] == [
        "lateral_color: x",
        "quality_worse: x",
        "focal_length: x",
    ]


# --- the threshold -----------------------------------------------------------


@pytest.mark.parametrize(
    ("before", "after", "warned"),
    [
        (100.0, 101.0, False),
        (100.0, 99.0, False),
        (100.0, 101.01, True),
        (100.0, 98.99, True),
        (-100.0, -101.0, False),
        (-100.0, -101.01, True),
        (-100.0, -98.99, True),
        (50.0, -50.0, True),
    ],
)
def test_the_change_must_pass_one_percent_of_the_start(before, after, warned):
    assert (_warn(before, after) is not None) is warned


def test_a_negative_focal_length_keeps_its_sign():
    assert _warn(-100.0, -200.0) == _text(-100.0, -200.0)


@pytest.mark.parametrize("name", ["f1", "f2"])
def test_the_helper_takes_either_row(name):
    assert _warn(100.0, 200.0, [{"name": "rms_spot_size"}, {"name": name}]) is None
    assert _warn(100.0, 200.0, [{"name": "rms_spot_size"}]) is not None


# --- afocal lenses -----------------------------------------------------------


def _telescope(gap):
    """Two positive singlets, afocal in practice near a gap of 85.3 mm."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=np.inf)
    add(index=1, radius=60.0, thickness=4.0, material="N-BK7", is_stop=True)
    add(index=2, radius=-60.0, thickness=gap)
    add(index=3, radius=30.0, thickness=3.0, material="N-BK7")
    add(index=4, radius=-30.0, thickness=20.0)
    add(index=5)
    lens.set_aperture("EPD", 8.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _afocal_text(before, after):
    return (
        f"focal_length: the focal length went from {before:.4g} to {after:.4g} mm, "
        "and no row of the merit sets it. Tell the user."
    )


def test_an_afocal_lens_that_stays_afocal_gives_no_warning():
    start, kept = _telescope(85.3), _telescope(85.35)
    assert abs(_f2(kept) - _f2(start)) > 0.01 * _f2(start)
    assert ses._focal_length_warning(start, kept, None) is None


def test_an_afocal_lens_that_gets_focused_is_told_without_a_target():
    start, kept = _telescope(85.3), _telescope(60.0)
    warning = ses._focal_length_warning(start, kept, None)
    assert warning == _afocal_text(_f2(start), _f2(kept))


def test_a_focused_lens_that_gets_afocal_is_told_with_a_target():
    start, kept = _telescope(60.0), _telescope(85.3)
    warning = ses._focal_length_warning(start, kept, None)
    assert warning == _text(_f2(start), _f2(kept))


def _plate(radius):
    """One surface of glass with an imageFNO aperture; flat gives no power."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=np.inf)
    add(index=1, radius=radius, thickness=4.0, material="N-BK7", is_stop=True)
    add(index=2, thickness=20.0)
    add(index=3)
    lens.set_aperture("imageFNO", 5.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def test_no_power_before_and_after_gives_no_warning():
    start, kept = _plate(np.inf), _plate(np.inf)
    assert math.isinf(_f2(start))
    assert ses._focal_length_warning(start, kept, None) is None


def test_a_focused_lens_that_loses_all_power_is_told_with_a_target():
    """Mutations: an infinite kept lens dropped; its pupil read."""
    asked = []

    def no_pupil():
        asked.append(1)
        raise RuntimeError("no pupil")

    start, kept = _plate(51.85), _plate(np.inf)
    assert math.isinf(_f2(kept))
    kept.paraxial.EPD = no_pupil
    warning = ses._focal_length_warning(start, kept, None)
    assert warning == _text(_f2(start), _f2(kept))
    assert '"target"' in warning
    assert asked == []


def test_a_lens_without_power_that_gets_some_is_told_without_a_target():
    start, kept = _plate(np.inf), _plate(51.85)
    assert math.isinf(_f2(start))
    assert _f2(kept) == pytest.approx(100.0, rel=1e-3)
    warning = ses._focal_length_warning(start, kept, None)
    assert warning == _afocal_text(_f2(start), _f2(kept))


def test_the_pupil_of_an_infinite_focal_length_is_not_read():
    def no_pupil():
        raise RuntimeError("no pupil")

    start = _lens(math.inf)
    start.paraxial.EPD = no_pupil
    assert ses._focal_length_warning(start, _lens(100.0), None) is not None


@pytest.mark.parametrize("epd", [math.nan, 0.0, -1.0])
@pytest.mark.parametrize("side", [0, 1])
def test_a_pupil_that_is_none_gives_no_warning(epd, side):
    lenses = [_lens(100.0), _lens(200.0)]
    lenses[side] = _lens((100.0, 200.0)[side], epd)
    assert ses._focal_length_warning(*lenses, None) is None


@pytest.mark.parametrize(("before", "after"), [(math.nan, 100.0), (100.0, math.nan)])
def test_a_focal_length_that_is_nan_gives_no_warning(before, after):
    assert _warn(before, after) is None


@pytest.mark.parametrize(
    ("before", "after", "afocal"),
    [
        (1999.0, 2030.0, False),
        (2000.0, 2030.0, False),  # exactly 200 is not afocal
        (2001.0, 2030.0, True),
        (-2001.0, -2030.0, True),
    ],
)
def test_afocal_begins_above_200_pupil_diameters(before, after, afocal):
    assert (_warn(before, after) is None) is afocal


# --- when the lenses are read ------------------------------------------------


def test_a_run_that_is_not_kept_reads_nothing(session, monkeypatch):
    handle, _ = _cooke(session)
    calls = _counted(monkeypatch)
    real = OptimizationProblem.sum_squared
    worse = {"now": False}

    def sum_squared(self):
        return be.array(1e6) if worse["now"] else real(self)

    def worsen(problem, method, **kwargs):
        worse["now"] = True
        return SimpleNamespace(nit=1, message="stub", success=True)

    monkeypatch.setattr(OptimizationProblem, "sum_squared", sum_squared)
    monkeypatch.setattr(opt, "minimize", worsen)
    assert _cheap(session, handle)["restored"] is True
    assert calls == []


def test_a_dry_run_reads_nothing(session, monkeypatch):
    handle, _ = _cooke(session)
    calls = _counted(monkeypatch)
    assert _cheap(session, handle, dry_run=True)["ready"] is True
    assert calls == []


def test_a_refusal_after_the_optimizer_reads_nothing(session, monkeypatch):
    handle, original = _cooke(session)
    calls = _counted(monkeypatch)

    def broken(lens):
        raise RuntimeError("no read-back")

    monkeypatch.setattr(ses, "_state", broken)
    with pytest.raises(ValueError, match=r"^\[optic_refused\] .*read back"):
        _cheap(session, handle)
    assert calls == []
    assert session._get(handle) is original


def test_a_reading_that_raises_changes_nothing_else(session, monkeypatch):
    def outcome(handle, result):
        rest = {k: v for k, v in result.items() if k not in ("run_time_s", "handle")}
        # each kept run has a file of its own number; whether one was written stays
        rest["trail"] = rest["trail"] is None
        lens = session._get(handle).to_dict()
        return rest, json.dumps(lens, sort_keys=True, default=str)

    handle, _ = _cooke(session)
    result = _run(session, handle)
    assert _ours(result)
    result["warnings"] = [w for w in result["warnings"] if w not in _ours(result)]
    plain = outcome(handle, result)

    real = ses._focal_length_warning

    def raising(self):
        raise RuntimeError("no focal length")

    def helper(*args):
        with monkeypatch.context() as patch:
            patch.setattr(Paraxial, "f2", raising)
            return real(*args)

    monkeypatch.setattr(ses, "_focal_length_warning", helper)
    handle, _ = _cooke(session)
    assert outcome(handle, _run(session, handle)) == plain


# --- ramps -------------------------------------------------------------------


def _ramp(session, handle, target, operands=None, **extra):
    extra.setdefault("max_seconds", 300)
    result = session.ramp_aperture(
        handle,
        target,
        _variables(session._get(handle)),
        operands,
        default_merit=SPOT,
        floors=None,
        **extra,
    )
    json.dumps(result, allow_nan=False)
    return result


def test_a_ramp_says_it_once_from_its_start_to_what_it_keeps(session, monkeypatch):
    handle, start = _cooke(session)
    calls = _counted(monkeypatch)
    result = _ramp(session, handle, 12.0, step=1.0)
    assert [s["outcome"] for s in result["steps"]] == ["accepted", "accepted"]
    assert len(calls) == 1
    kept = session._get(handle)
    assert calls[0][:2] == (start, kept)
    assert _ours(result) == [_text(_f2(start), _f2(kept))]
    assert result["warnings"][-1] == _text(_f2(start), _f2(kept))


def _stand_in(session, monkeypatch, verdict, after_step=lambda: None):
    """An optimize that moves the focal length and passes as ``verdict`` says."""

    def optimize(self, **kwargs):
        if kwargs.get("dry_run"):
            return {"ready": True, "warnings": [], "gates": [], "failing_gate": None}
        lens = self._lenses[kwargs["handle"]]
        passed, refused = verdict(_num(lens.aperture.value))
        if refused:
            raise ValueError("[optic_refused] stub")
        if passed:
            stored = copy.deepcopy(lens)
            radius = _num(stored.surfaces[1].geometry.radius)
            stored.surfaces[1].geometry.radius = radius + 1.0
            self._lenses[kwargs["handle"]] = stored
            after_step()
        return {
            "verdict": "pass" if passed else "fail",
            "why": "stub",
            "merit_before": 1.0,
            "merit_after": 1.0,
            "iterations": 1,
            "stop_reason": "converged",
            "warnings": ["a"],
            "floors": None,
        }

    monkeypatch.setattr(DesignSession, "optimize", optimize)
    # the stand-in's changed radius moves the color too; not what is tested here
    monkeypatch.setattr(ses, "_color_growth_warning", lambda *a: None)


def _stand_in_ramp(session, handle, **extra):
    result = session.ramp_aperture(handle, 15.0, ONE_RADIUS, step=2.5, **extra)
    json.dumps(result, allow_nan=False)
    return result


@pytest.mark.parametrize(
    ("end", "stop_reason", "outcomes"),
    [
        ("cancelled", "cancelled", ["accepted"]),
        ("ceiling", "ceiling", ["accepted", "rejected"]),
        ("refused", "ceiling", ["accepted", "refused"]),
    ],
)
def test_a_ramp_that_stops_short_still_says_it(
    session, monkeypatch, end, stop_reason, outcomes
):
    handle, start = _cooke(session)
    tokens = []
    real = ses._new_cancel_token

    def token():
        tokens.append(real())
        return tokens[-1]

    monkeypatch.setattr(ses, "_new_cancel_token", token)
    _stand_in(
        session,
        monkeypatch,
        lambda value: (value == 12.5, end == "refused" and value != 12.5),
        after_step=lambda: end == "cancelled" and tokens[-1].cancel(),
    )
    result = _stand_in_ramp(session, handle, min_step=1.3)
    assert result["stop_reason"] == stop_reason
    assert [s["outcome"] for s in result["steps"]] == outcomes
    expected = _text(_f2(start), _f2(session._get(handle)))
    assert result["warnings"] == ["a", expected]


def test_a_ramp_with_a_focal_length_row_says_nothing(session, monkeypatch):
    handle, start = _cooke(session)
    _stand_in(session, monkeypatch, lambda value: (True, False))
    row = {"name": "f2", "target": 50.0}
    result = _stand_in_ramp(session, handle, operands=[row])
    assert result["reached_target"] is True, result["steps"]
    assert abs(_f2(session._get(handle)) - _f2(start)) > 0.01 * _f2(start)
    assert result["warnings"] == ["a"]


def test_a_ramp_that_keeps_no_step_says_nothing(session, monkeypatch):
    handle, _ = _cooke(session)
    calls = _counted(monkeypatch)
    _stand_in(session, monkeypatch, lambda value: (False, False))
    result = _stand_in_ramp(session, handle, min_step=1.3)
    assert [s["outcome"] for s in result["steps"]] == ["rejected"]
    assert result["warnings"] == []
    assert calls == []


# --- folded lenses -----------------------------------------------------------


def _fold90():
    """A singlet and one plane mirror that turns the beam by 90 degrees."""
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, z=-np.inf)
    add(index=1, z=0.0, radius=60.0, material="N-BK7")
    add(index=2, z=5.0, radius=-60.0)
    add(index=3, z=8.0, is_stop=True)
    add(index=4, z=30.0, rx=math.radians(45), material="mirror")
    add(index=5, y=-27.0, z=30.0, rx=math.radians(90))
    lens.set_aperture("EPD", 8.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.5876, is_primary=True)
    for number, value in enumerate((5.0, 3.0, 22.0, -27.0), 1):
        lens.surfaces[number].thickness = value
    lens.surfaces[1].aperture = RadialAperture(r_max=8.0)
    return lens


def test_a_folded_lens_is_told_too(session):
    lens = _fold90()
    handle = _put(session, lens)
    row = {"name": "F2", "target": _num(lens.paraxial.F2()) + 5.0}
    result = session.optimize(handle, ONE_RADIUS, [row], floors=None)
    json.dumps(result, allow_nan=False)
    assert result["verdict"] == "pass", result["why"]
    assert _ours(result) == [_text(_f2(lens), _f2(session._get(handle)))]


# --- the text ----------------------------------------------------------------


def test_the_row_in_the_text_is_taken_by_optimize_as_it_stands(session):
    handle, _ = _cooke(session)
    row = json.loads(re.search(r"\{.*\}", _warn(50.0, 60.0)).group())
    assert row == {"name": "f2", "target": 50}
    assert _cheap(session, handle, operands=[row], dry_run=True)["ready"] is True


def test_two_close_values_differ_in_the_text():
    assert "went from 50.04 to 50.55 mm" in _warn(50.04, 50.55)


def test_a_minus_zero_is_written_as_zero():
    assert "went from 50 to 0 mm" in _warn(50.0, -0.0)
    assert "went from 0 to 50 mm" in _warn(-0.0, 50.0)
    assert '"target": 0}' in _warn(-0.0, 50.0)
