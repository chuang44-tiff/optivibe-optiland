"""The edge floors are measured at the beam heights of the lens they judge.

``edge_thickness`` measures a surface's edge at its stored ``semi_aperture``.
``optimize`` sets those numbers on its working copy, as explicit ones, to the
sizes of the traced beam (the paraxial beam heights when the trace fails); a
lens Optiland normalizes by height gets the paraxial ones once the floor rows
are made. A result it keeps is judged at the sizes of its check and stored with
derived paraxial heights; a run that is not kept is judged at the sizes of the
start, on the restored copy, and the lens under the handle stays as it was.
"""

from __future__ import annotations

import copy
import json
import math
from types import SimpleNamespace

import pytest

import optiland.backend as be
from optiland.optic import Optic
from optiland.optic.optic_updater import OpticUpdater
from optiland.optimization.operand.lens import LensOperand
from optiland.optimization.operand.operand import Operand

pytest.importorskip("mcp")

from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.session import (  # noqa: E402
    DesignSession,
    _floor_violation_note,
)

import optivibe_optiland.design.optimize as opt  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

F2 = {"name": "f2", "target": 50.0}
ONE_RADIUS = [{"type": "radius", "surface": 1}]
IMAGE_GAP = [{"type": "thickness", "surface": 2}]
STALE = "floor_heights_stale: RuntimeError: boom; edge floors may use old beam heights"
NOT_JUDGED = (
    "floor_check_failed: the gap after surface {}, edge floor: it has no finite "
    "value, so it was not judged"
)


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _number(value):
    return float(be.to_numpy(be.array(value)).ravel()[0])


def _spot(hy):
    return {
        "name": "rms_spot_size",
        "surface_number": -1,
        "Hx": 0.0,
        "Hy": hy,
        "num_rays": 5,
        "wavelength": 0.55,
        "distribution": "hexapolar",
        "target": 0.0,
    }


def _lens(*rows, epd=10.0):
    """An on-axis lens of ``rows`` (``surfaces.add`` keywords), stop on the first."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    for index, row in enumerate(rows, 1):
        lens.surfaces.add(index=index, is_stop=index == 1, **row)
    lens.surfaces.add(index=len(rows) + 1)
    lens.set_aperture("EPD", epd)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _singlet(**first):
    front = {"radius": 50.0, "thickness": 4.0, "material": "N-BK7", **first}
    return _lens(front, {"radius": -50.0, "thickness": 48.0})


def _zernike():
    return _singlet(surface_type="zernike", coefficients=[0.0, 0.0, 0.0, 0.001])


def _filled(lens):
    lens.updater.update_paraxial()
    return lens


def _heights(lens):
    return [_number(s.semi_aperture) for s in list(lens.surfaces)[1:-1]]


def _stale_after(lens, epd):
    """Set the aperture and keep the old heights on the inner surfaces.

    ``set_aperture`` clears derived heights, so they are set as explicit ones.
    """
    old = _heights(lens)
    lens.set_aperture("EPD", epd)
    for k, height in enumerate(old, 1):
        lens.surfaces[k].set_semi_aperture(height)
    return old


def _traced_edge(lens, gap=1):
    """The edge of ``gap`` at the sizes ``trace_beams`` gives, on a copy."""
    trial = copy.deepcopy(lens)
    for k, size in design_verify.trace_beams(trial).radii.items():
        if 0 < k < len(trial.surfaces) - 1:
            trial.surfaces[k].set_semi_aperture(size)
    return _number(LensOperand.edge_thickness(trial, gap))


def _fresh_edge(lens, gap=1, epd=None):
    """The edge of ``gap`` at the beam heights of a copy (at ``epd``, if given)."""
    trial = copy.deepcopy(lens)
    if epd is not None:
        trial.set_aperture("EPD", epd)
    trial.updater.update_paraxial()
    return _number(LensOperand.edge_thickness(trial, gap))


class _Stubbed:
    success = True
    status = 1
    nit = 0
    message = "stubbed run"


def _stub_run(monkeypatch, change=None):
    """Replace the dls call with ``change`` applied to the working copy."""

    def fake(problem, method, **kwargs):
        if change is not None:
            change(problem.operands.operands[0].input_data["optic"])
        return _Stubbed()

    monkeypatch.setattr(opt, "minimize", fake)


def _floor_notes(result):
    json.dumps(result, allow_nan=False)
    return [w for w in result["warnings"] if w.startswith("floor_")]


# --- a ramp keeps the real edges ---------------------------------------------


def test_a_ramped_cooke_keeps_its_real_glass_edges(session):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.set_system(
        handle, "EPD", 7.0, "angle", [0.0, 14.0, 20.0], [0.48, 0.55, 0.65], 1
    )
    variables = [{"type": "radius", "surface": i} for i in range(1, 7)]
    variables += [
        {"type": "thickness", "surface": i, "min": 0.5, "max": 12} for i in range(1, 6)
    ]
    variables.append({"type": "thickness", "surface": 6})
    result = session.ramp_aperture(
        handle,
        14.0,
        variables,
        operands=[F2, _spot(0.0), _spot(0.7), _spot(1.0)],
        floors={"min_edge_glass": 0.8, "min_center_glass": 1.0, "min_center_air": 0.3},
        max_seconds=60,
        maxiter=40,
    )
    assert result["stop_reason"] == "target", result
    # stale heights leave 0.125 and 0.096 mm and no word of it; the traced sizes
    # leave about 0.86 mm
    checks = session.verify_lens(handle)["checks"]
    for gap in (1, 3, 5):
        (why,) = [c["why"] for c in checks if c["name"] == f"edge_thickness_s{gap}"]
        edge = float(why.split()[2])
        assert edge >= 0.6, gap
        if edge < 0.99 * 0.8:
            assert any(
                w.startswith(f"floor_violation: the gap after surface {gap} is")
                for w in result["warnings"]
            ), (gap, result["warnings"])


# --- the refresh --------------------------------------------------------------


def test_a_dry_run_builds_with_fresh_heights_on_its_copy(session, monkeypatch):
    lens = _filled(_singlet())
    old = _stale_after(lens, 14.0)
    sizes = design_verify.verify_system(lens).semi_diameters
    fresh = [sizes[1], sizes[2]]
    handle = session._store(lens)["handle"]
    seen = []
    real = session_module._drop_dummy_floor_rows

    def spy(problem, group):
        seen.append(_heights(group.lens))
        return real(problem, group)

    monkeypatch.setattr(session_module, "_drop_dummy_floor_rows", spy)
    session.optimize(
        handle, ONE_RADIUS, [F2], floors={"min_edge_glass": 0.5}, dry_run=True
    )
    assert fresh != pytest.approx(old)
    assert seen == [pytest.approx(fresh)]
    assert _heights(session._get(handle)) == pytest.approx(old)


def test_the_refresh_changes_the_heights_and_no_shape():
    lens = _filled(_zernike())
    old = _stale_after(lens, 16.0)
    geometry = lens.surfaces[1].geometry
    norm = _number(geometry.norm_radius)
    sag = _number(geometry.sag(0.0, 3.0))
    assert session_module._refresh_semi_diameters(lens) is None
    assert _heights(lens)[0] == pytest.approx(8.0, rel=1e-2)
    assert _heights(lens) != pytest.approx(old)
    assert _number(lens.surfaces[1].geometry.norm_radius) == norm
    assert _number(lens.surfaces[1].geometry.sag(0.0, 3.0)) == sag


def test_missing_heights_are_filled_without_rescaling_a_zernike(session, monkeypatch):
    # The edge floor is on the air gap of a second element behind the Zernike surface
    lens = _lens(
        {
            "surface_type": "zernike",
            "coefficients": [0.0, 0.0, 0.0, 0.001],
            "radius": 50.0,
            "thickness": 4.0,
            "material": "N-BK7",
        },
        {"radius": -200.0, "thickness": 2.0},
        {"radius": 80.0, "thickness": 4.0, "material": "N-BK7"},
        {"radius": -80.0, "thickness": 40.0},
    )
    # still automatic, and wide enough to trace before the first paraxial update
    lens.surfaces[1].geometry.norm_radius = 20.0
    norm = 20.0
    assert lens.surfaces[2].semi_aperture is None
    handle = session._store(lens)["handle"]
    _stub_run(monkeypatch)
    result = session.optimize(
        handle,
        [{"type": "radius", "surface": 3}],
        [F2],
        floors={"min_edge_air": 0.5},
    )
    assert result["verdict"] == "pass", result["why"]
    stored = session._get(handle)
    assert stored.surfaces[2].semi_aperture is not None
    assert _number(stored.surfaces[1].geometry.norm_radius) == norm


# --- the floors are judged on the result --------------------------------------


def _widened_run(session, monkeypatch, shortfall):
    """A run that widens the beam, its edge ending ``shortfall`` under the floor."""
    lens = _filled(_singlet())
    value = _fresh_edge(lens, epd=13.0)
    floor = value / (1.0 - shortfall)
    assert _fresh_edge(lens) >= floor

    def change(working):
        working.set_aperture("EPD", 13.0)
        # at the heights of the start the floor still holds
        assert _number(LensOperand.edge_thickness(working, 1)) >= floor

    _stub_run(monkeypatch, change)
    target = _number(lens.paraxial.f2())
    handle = session._store(lens)["handle"]
    result = session.optimize(
        handle,
        ONE_RADIUS,
        [dict(F2, target=target)],
        floors={"min_edge_glass": floor},
    )
    return result, value, floor


def test_an_edge_the_result_breaks_is_reported(session, monkeypatch):
    result, value, floor = _widened_run(session, monkeypatch, 0.02)
    assert result["verdict"] == "pass", result["why"]
    assert _floor_notes(result) == [
        f"floor_violation: the gap after surface 1 is {value:.4g} mm, under its "
        f"edge floor {floor:.4g} mm; run optimize again from here, or change the "
        "floor"
    ]


def test_a_free_row_within_one_percent_is_not_reported(session, monkeypatch):
    result, _, _ = _widened_run(session, monkeypatch, 0.005)
    assert result["verdict"] == "pass", result["why"]
    assert _floor_notes(result) == []


def _fixed_run(session, monkeypatch, epd, floor_of):
    """A run that only moves the aperture of an element no variable touches."""
    lens = _filled(_singlet())
    floor = floor_of(_fresh_edge(lens), _fresh_edge(lens, epd=epd))
    _stub_run(monkeypatch, lambda working: working.set_aperture("EPD", epd))
    handle = session._store(lens)["handle"]
    result = session.optimize(handle, IMAGE_GAP, [F2], floors={"min_edge_glass": floor})
    assert result["verdict"] == "pass", result["why"]
    return result


def test_a_fixed_element_the_beam_outgrew_is_reported(session, monkeypatch):
    result = _fixed_run(session, monkeypatch, 13.0, lambda old, new: (old + new) / 2)
    (note,) = _floor_notes(result)
    assert "the gap after surface 1" in note
    assert note.endswith(" mm, and no variable can change it")


def test_a_floor_broken_only_at_the_start_is_not_reported(session, monkeypatch):
    result = _fixed_run(session, monkeypatch, 7.0, lambda old, new: (old + new) / 2)
    assert _floor_notes(result) == []


def test_a_thin_centre_is_still_reported(session, monkeypatch):
    lens = _filled(_singlet())
    _stub_run(monkeypatch)
    handle = session._store(lens)["handle"]
    result = session.optimize(
        handle, ONE_RADIUS, [F2], floors={"min_center_glass": 5.0}
    )
    assert result["verdict"] == "pass", result["why"]
    assert _floor_notes(result) == [
        "floor_violation: the gap after surface 1 is 4 mm, under its centre floor "
        "5 mm, and no variable can change it"
    ]


def test_a_fixed_row_has_no_tolerance(session, monkeypatch):
    result = _fixed_run(session, monkeypatch, 13.0, lambda old, new: new / 0.995)
    (note,) = _floor_notes(result)
    assert note.endswith(" mm, and no variable can change it")


def test_a_centre_the_run_thinned_is_reported_without_edge_floors(session, monkeypatch):
    lens = _filled(_singlet())

    def change(working):
        working.updater.set_thickness(3.0, 1)
        working.updater.set_radius(150.0, 1)
        working.updater.set_radius(-150.0, 2)

    # the target is met only after the change, so the run is kept
    changed = copy.deepcopy(lens)
    change(changed)
    target = _number(changed.paraxial.f2())
    _stub_run(monkeypatch, change)
    handle = session._store(lens)["handle"]
    result = session.optimize(
        handle,
        [{"type": "thickness", "surface": 1}],
        [dict(F2, target=target)],
        floors={"min_center_glass": 3.5},
    )
    assert result["verdict"] == "pass", result["why"]
    assert _floor_notes(result) == [
        "floor_violation: the gap after surface 1 is 3 mm, under its centre floor "
        "3.5 mm; run optimize again from here, or change the floor"
    ]


def _dummy():
    """A singlet, then a zero air space between surfaces 2 and 3."""
    return _filled(
        _lens(
            {"radius": 50.0, "thickness": 4.0, "material": "N-BK7"},
            {"radius": -50.0, "thickness": 0.0},
            {"radius": -80.0, "thickness": 48.0},
        )
    )


def test_a_dummy_air_gap_no_variable_touches_is_not_judged(session, monkeypatch):
    lens = _dummy()
    assert _fresh_edge(lens, 2) < 0.5
    _stub_run(monkeypatch)
    handle = session._store(lens)["handle"]
    result = session.optimize(handle, ONE_RADIUS, [F2], floors={"min_edge_air": 0.5})
    assert result["verdict"] == "pass", result["why"]
    assert _floor_notes(result) == []


def test_a_dummy_air_gap_is_judged_at_its_edge_only(session, monkeypatch):
    lens = _dummy()
    value = _traced_edge(lens, 2)
    assert 0.0 < value < 0.5
    _stub_run(monkeypatch)
    handle = session._store(lens)["handle"]
    result = session.optimize(
        handle,
        [{"type": "radius", "surface": 3}],
        [F2],
        floors={"min_center_air": 0.5, "min_edge_air": 0.5},
    )
    assert result["verdict"] == "pass", result["why"]
    assert _floor_notes(result) == [
        f"floor_violation: the gap after surface 2 is {value:.4g} mm, under its "
        "edge floor 0.5 mm; the gap has no thickness variable, so nothing held "
        "this floor"
    ]


# --- the tolerance of the note ------------------------------------------------


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["plain", "mirrored"])
def test_the_note_tolerance_is_a_share_under_the_floor(sign):
    def row(value):
        return SimpleNamespace(
            min_val=2.0 if sign > 0 else None,
            max_val=None if sign > 0 else -2.0,
            value=be.array(sign * value),
        )

    assert _floor_violation_note(row(1.99), 1, "edge", rel_tol=0.01) is None
    note = _floor_violation_note(row(1.96), 1, "edge", rel_tol=0.01, ending="; x")
    assert note.endswith("under its edge floor 2 mm; x")
    assert _floor_violation_note(row(1.99), 1, "edge").endswith(
        "under its edge floor 2 mm, and no variable can change it"
    )
    # under the floor on either side: -inf as it is, +inf mirrored
    assert _floor_violation_note(row(-math.inf), 1, "edge") is None


# --- failures warn, and keep the result ---------------------------------------


@pytest.mark.parametrize("bad", [math.nan, math.inf], ids=["nan", "inf"])
def test_one_non_finite_height_leaves_every_old_one(monkeypatch, bad):
    lens = _filled(_singlet())
    old = _stale_after(lens, 14.0)
    real = OpticUpdater.update_paraxial

    def spoiled(self):
        real(self)
        self.optic.surfaces[2].set_semi_aperture(bad)

    monkeypatch.setattr(OpticUpdater, "update_paraxial", spoiled)
    reason = session_module._refresh_semi_diameters(lens)
    assert reason == "a paraxial beam height is not finite"
    assert _heights(lens) == old


def _no_trace(monkeypatch):
    """Make the trace of the start raise, so that the paraxial way is taken."""

    def boom(lens):
        raise RuntimeError("boom")

    monkeypatch.setattr(design_verify, "trace_beams", boom)


def test_a_dry_run_reports_a_refresh_failure(session, monkeypatch):
    handle = session._store(_filled(_singlet()))["handle"]

    def boom(self):
        raise RuntimeError("boom")

    monkeypatch.setattr(OpticUpdater, "update_paraxial", boom)
    _no_trace(monkeypatch)
    result = session.optimize(
        handle, ONE_RADIUS, [F2], floors={"min_edge_glass": 0.5}, dry_run=True
    )
    assert _floor_notes(result) == [STALE]


def _failing_refresh(session, monkeypatch, failing):
    """A passing run whose ``update_paraxial`` calls number ``failing`` raise."""
    lens = _filled(_singlet())
    _stub_run(monkeypatch, lambda working: working.updater.set_thickness(47.0, 2))
    handle = session._store(lens)["handle"]
    calls = []
    real = OpticUpdater.update_paraxial

    def flaky(self):
        calls.append(1)
        if len(calls) in failing:
            raise RuntimeError("boom")
        return real(self)

    monkeypatch.setattr(OpticUpdater, "update_paraxial", flaky)
    _no_trace(monkeypatch)
    result = session.optimize(handle, IMAGE_GAP, [F2], floors={"min_edge_glass": 0.5})
    assert result["verdict"] == "pass", result["why"]
    assert _number(session._get(handle).surfaces[2].thickness) == 47.0
    assert len(calls) == 2
    return result


def test_a_refresh_failure_before_the_run_warns(session, monkeypatch):
    result = _failing_refresh(session, monkeypatch, {1})
    assert _floor_notes(result) == [STALE]


def test_two_refresh_failures_warn_once(session, monkeypatch):
    result = _failing_refresh(session, monkeypatch, {1, 2})
    assert _floor_notes(result) == [STALE]


def _paraxial_fails_after_the_start(monkeypatch, change=lambda working: None):
    """Stub the run with ``change``; ``update_paraxial`` raises from the run on."""
    calls = []

    def boom(self):
        calls.append(1)
        raise RuntimeError("boom")

    def ran(working):
        change(working)
        monkeypatch.setattr(OpticUpdater, "update_paraxial", boom)

    _stub_run(monkeypatch, ran)
    return calls


def test_a_kept_floor_is_judged_when_the_paraxial_update_fails(session, monkeypatch):
    lens = _filled(_singlet())
    value = _traced_edge(lens)
    floor = value / 0.95
    handle = session._store(lens)["handle"]
    calls = _paraxial_fails_after_the_start(
        monkeypatch, lambda working: working.updater.set_thickness(47.0, 2)
    )
    result = session.optimize(handle, IMAGE_GAP, [F2], floors={"min_edge_glass": floor})
    assert result["verdict"] == "pass", result["why"]
    assert _number(session._get(handle).surfaces[2].thickness) == 47.0
    assert calls == [1]  # the put back after the judgement
    assert _floor_notes(result) == [
        f"floor_violation: the gap after surface 1 is {value:.4g} mm, under its "
        f"edge floor {floor:.4g} mm, and no variable can change it"
    ]


def _unreadable_row(session, monkeypatch, after):
    """A passing run whose dropped edge row reads as ``after()`` once it ran."""
    lens = _filled(_singlet())
    ran = []
    real = Operand.value.fget

    def value(self):
        if ran and self.operand_type == "edge_thickness":
            return after()
        return real(self)

    def change(working):
        ran.append(1)
        working.updater.set_thickness(47.0, 2)

    monkeypatch.setattr(Operand, "value", property(value))
    _stub_run(monkeypatch, change)
    handle = session._store(lens)["handle"]
    result = session.optimize(handle, IMAGE_GAP, [F2], floors={"min_edge_glass": 0.5})
    assert result["verdict"] == "pass", result["why"]
    assert _number(session._get(handle).surfaces[2].thickness) == 47.0
    return result


def test_a_row_that_raises_warns(session, monkeypatch):
    def boom():
        raise RuntimeError("boom")

    result = _unreadable_row(session, monkeypatch, boom)
    assert _floor_notes(result) == [
        "floor_check_failed: the gap after surface 1, edge floor: RuntimeError: boom"
    ]


def test_a_row_that_is_not_finite_warns(session, monkeypatch):
    """Mutation: ``whole`` ignored (the edge of this lens has a value)."""
    monkeypatch.setattr(
        session_module.design_verify,
        "traced_semi_diameters",
        lambda lens: ({1: 5.0, 2: 5.0}, False),
    )
    result = _unreadable_row(session, monkeypatch, lambda: be.array(math.nan))
    assert _floor_notes(result) == [NOT_JUDGED.format(1)]


def test_an_edge_row_without_heights_is_skipped():
    lens = _singlet()
    row = SimpleNamespace(
        operand_type="edge_thickness", input_data={"surface_number": 1}
    )
    group = session_module._FloorRows(lens, [row], set(), set())
    assert session_module._floor_result_warnings([group]) == []


# --- centre floors never read the heights -------------------------------------


@pytest.mark.parametrize(
    "floors", [None, {"min_center_glass": 1.0, "min_center_air": 0.3}]
)
def test_without_edge_floors_nothing_is_refreshed(session, monkeypatch, floors):
    lens = _filled(_singlet())
    _stub_run(monkeypatch)
    handle = session._store(lens)["handle"]
    calls = []
    for name in ("_set_edge_heights", "_refresh_semi_diameters"):
        monkeypatch.setattr(session_module, name, lambda lens: calls.append(1))
    result = session.optimize(handle, ONE_RADIUS, [F2], floors=floors)
    assert result["verdict"] == "pass", result["why"]
    assert calls == []


# --- the floors of a run that is not kept -------------------------------------

UNCHECKED = (
    "floor_check_failed: the floors of the lens under the handle were not checked "
    "(restore incomplete)"
)


def _not_kept(session, monkeypatch, lens, variables, floors, change):
    """A run whose ``change`` costs the f2 target, so it is not kept."""
    target = _number(lens.paraxial.f2())
    _stub_run(monkeypatch, change)
    handle = session._store(lens)["handle"]
    original = session._get(handle)
    before = original.to_dict()
    result = session.optimize(
        handle, variables, [dict(F2, target=target)], floors=floors
    )
    assert result["restored"] is True, result["why"]
    assert session._get(handle) is original
    assert original.to_dict() == before
    return result


def _steeper(working):
    # costs the f2 target and, the edge thinning, the edge floor
    working.updater.set_radius(40.0, 1)


def test_a_restored_lens_under_its_edge_floor_is_reported(session, monkeypatch):
    lens = _filled(_singlet())
    value = _fresh_edge(lens)
    floor = value / 0.95
    result = _not_kept(
        session,
        monkeypatch,
        lens,
        ONE_RADIUS,
        {"min_edge_glass": floor},
        _steeper,
    )
    assert _floor_notes(result) == [
        "floor_start: 1 of 1 floors were broken at the start, worst the gap after "
        f"surface 1: {value:.4g} mm against its edge floor of {floor:.4g} mm."
        " The optimizer may give up image quality for them. They are the floors you "
        "gave.",
        f"floor_violation: the gap after surface 1 is {value:.4g} mm, under its "
        f"edge floor {floor:.4g} mm; run optimize again from here, or change the "
        "floor"
    ]


def test_a_restored_lens_under_its_centre_floor_is_reported(session, monkeypatch):
    floor = 4.0 / 0.95
    result = _not_kept(
        session,
        monkeypatch,
        _filled(_singlet()),
        [{"type": "thickness", "surface": 1}],
        {"min_center_glass": floor},
        lambda working: working.updater.set_thickness(2.0, 1),
    )
    assert _floor_notes(result) == [
        "floor_start: 1 of 1 floors were broken at the start, worst the gap after "
        f"surface 1: 4 mm against its centre floor of {floor:.4g} mm."
        " The optimizer may give up image quality for them. They are the floors you "
        "gave.",
        f"floor_violation: the gap after surface 1 is 4 mm, under its centre floor "
        f"{floor:.4g} mm; run optimize again from here, or change the floor"
    ]


def test_a_restored_lens_that_meets_its_floors_is_not_warned(session, monkeypatch):
    result = _not_kept(
        session,
        monkeypatch,
        _filled(_singlet()),
        ONE_RADIUS,
        {"min_edge_glass": 0.5, "min_center_glass": 1.0},
        _steeper,
    )
    assert _floor_notes(result) == []


def test_a_floor_only_the_rejected_lens_broke_is_not_reported(session, monkeypatch):
    result = _not_kept(
        session,
        monkeypatch,
        _filled(_singlet()),
        [{"type": "thickness", "surface": 1}],
        {"min_center_glass": 3.5},
        lambda working: working.updater.set_thickness(3.0, 1),
    )
    assert _floor_notes(result) == []


def test_a_fixed_broken_row_is_reported_once_after_a_restore(session, monkeypatch):
    result = _not_kept(
        session,
        monkeypatch,
        _filled(_singlet()),
        ONE_RADIUS,
        {"min_center_glass": 5.0},
        _steeper,
    )
    assert _floor_notes(result) == [
        "floor_violation: the gap after surface 1 is 4 mm, under its centre floor "
        "5 mm, and no variable can change it"
    ]


def _half_restored(working):
    # the aperture is no variable, so the restore cannot put it back
    working.set_aperture("EPD", 13.0)
    working.updater.set_radius(80.0, 1)


def test_an_incomplete_restore_says_the_floors_were_not_checked(session, monkeypatch):
    lens = _filled(_singlet())
    # the lens under the handle keeps this edge floor, the half-restored copy not
    floor = _fresh_edge(lens, epd=13.0) / 0.98
    assert _fresh_edge(lens) >= floor
    calls = []

    def counted(name):
        real = getattr(session_module, name)

        def wrapped(working):
            calls.append(name)
            return real(working)

        monkeypatch.setattr(session_module, name, wrapped)

    counted("_set_edge_heights")
    counted("_refresh_semi_diameters")
    result = _not_kept(
        session,
        monkeypatch,
        lens,
        ONE_RADIUS,
        {"min_center_glass": 5.0, "min_edge_glass": floor},
        _half_restored,
    )
    assert "restore incomplete" in result["why"]
    assert _floor_notes(result) == [
        "floor_violation: the gap after surface 1 is 4 mm, under its centre floor "
        "5 mm, and no variable can change it",
        UNCHECKED,
    ]
    assert calls == ["_set_edge_heights"]  # before the run only


def test_an_incomplete_restore_after_a_raise_is_not_checked(session, monkeypatch):
    def change(working):
        _half_restored(working)
        raise RuntimeError("boom")

    result = _not_kept(
        session,
        monkeypatch,
        _filled(_singlet()),
        ONE_RADIUS,
        {"min_edge_glass": 0.5},
        change,
    )
    assert "the optimizer raised" in result["why"]
    assert _floor_notes(result) == [UNCHECKED]


def test_an_error_text_alone_does_not_mean_unchecked(session, monkeypatch):
    def change(working):
        raise RuntimeError("restore incomplete")

    result = _not_kept(
        session,
        monkeypatch,
        _filled(_singlet()),
        ONE_RADIUS,
        {"min_edge_glass": 0.5},
        change,
    )
    assert result["why"].endswith("; restored")
    assert _floor_notes(result) == []


def test_a_restored_floor_is_judged_when_the_paraxial_update_fails(
    session, monkeypatch
):
    lens = _filled(_singlet())
    value = _traced_edge(lens)
    floor = value / 0.95
    target = _number(lens.paraxial.f2())
    handle = session._store(lens)["handle"]
    calls = _paraxial_fails_after_the_start(monkeypatch, _steeper)
    result = session.optimize(
        handle,
        ONE_RADIUS,
        [dict(F2, target=target)],
        floors={"min_edge_glass": floor},
    )
    assert result["restored"] is True, result["why"]
    assert calls == []
    assert _floor_notes(result) == [
        "floor_start: 1 of 1 floors were broken at the start, worst the gap after "
        f"surface 1: {value:.4g} mm against its edge floor of {floor:.4g} mm."
        " The optimizer may give up image quality for them. They are the floors you "
        "gave.",
        f"floor_violation: the gap after surface 1 is {value:.4g} mm, under its "
        f"edge floor {floor:.4g} mm; run optimize again from here, or change the "
        "floor",
    ]


# --- an edge row without a value is judged at the traced sizes ----------------

#: sizes at which surface 2 of ``_rim_element`` ends before the beam of surface 1
RIM = {1: 20.57, 2: 17.06}


def _element(front, back, thickness):
    """One element with these radii, its beam heights set."""
    lens = _lens(
        {"radius": front, "thickness": thickness, "material": "N-BK7"},
        {"radius": back, "thickness": 30.0},
    )
    for k in (1, 2):
        lens.surfaces[k].set_semi_aperture(5.0)
    return lens


def _rim_element(thickness=2.0):
    return _element(50.0, 18.0, thickness)


def _row(surface=1, value=math.nan, floor=100.0, kind="edge", mirrored=False):
    """A floor row, by default far above every edge used here."""
    return SimpleNamespace(
        operand_type=f"{kind}_thickness",
        input_data={"surface_number": surface},
        value=be.array(value),
        min_val=None if mirrored else floor,
        max_val=-floor if mirrored else None,
    )


def _rows(lens, *rows, at=""):
    return session_module._FloorRows(lens, list(rows), set(), set(), at)


def _fake_traced(monkeypatch, *answers):
    """Give each lens its ``(lens, sizes, whole)``; return the lenses traced."""
    calls = []

    def fake(lens):
        calls.append(lens)
        ((sizes, whole),) = [(s, w) for own, s, w in answers if own is lens]
        return dict(sizes), whole

    monkeypatch.setattr(design_verify, "traced_semi_diameters", fake)
    return calls


def _verified(lens, sizes, surface=1):
    """The edge verify_system names for these sizes."""
    report = design_verify.verify_system(lens, at_least=sizes)
    (check,) = [c for c in report.checks if c.name == f"edge_thickness_s{surface}"]
    return float(check.why.split()[2])


def _under(edge, where, floor, at=""):
    where = f" {where}" if where else ""
    return (
        f"floor_violation: the gap after surface 1{at} is {edge:.4g} mm{where}, "
        f"under its edge floor {floor:.4g} mm, and no variable can change it"
    )


def test_the_judged_edge_names_the_rim_and_the_position(monkeypatch):
    """Mutations: the bracket or the position's name left out."""
    lens = _rim_element()
    _fake_traced(monkeypatch, (lens, RIM, True))
    before = _heights(lens)
    notes = session_module._floor_result_warnings([_rows(lens, _row(), at=" at tele")])
    assert _heights(lens) == before
    edge = _verified(lens, RIM)
    assert notes == [_under(edge, "(flat rim on surface 2)", 100.0, at=" at tele")]


@pytest.mark.parametrize(
    ("lens", "sizes", "found"),
    [
        # one face without a sag, and no rim on it
        (lambda: _element(math.inf, -20.0, 12.0), {1: 20.57, 2: 12.0}, "no rim"),
        # both faces without a sag
        (lambda: _element(20.0, -20.0, 2.0), {1: 25.0, 2: 25.0}, "nan"),
    ],
    ids=["no rim", "both short"],
)
def test_an_edge_with_no_value_at_the_traced_sizes_is_not_judged(
    monkeypatch, lens, sizes, found
):
    """Mutations: either half of the check of the edge left out."""
    lens = lens()
    edge, face = design_verify.element_edge(lens, 1, sizes)
    assert (edge is None and face == 2) if found == "no rim" else math.isnan(edge)
    _fake_traced(monkeypatch, (lens, sizes, True))
    notes = session_module._floor_result_warnings([_rows(lens, _row())])
    assert notes == [NOT_JUDGED.format(1)]


@pytest.mark.parametrize("sizes", [{1: 10.0}, {2: 10.0}], ids=["front", "back"])
def test_a_face_without_a_traced_size_is_not_judged(monkeypatch, sizes):
    """Mutations: the guard on the sizes, or on one face, left out."""
    lens = _rim_element()
    _fake_traced(monkeypatch, (lens, sizes, True))
    notes = session_module._floor_result_warnings([_rows(lens, _row())])
    assert notes == [NOT_JUDGED.format(1)]


@pytest.mark.parametrize("guard", ["air", "mirrored", "thickness", "negative"])
def test_only_a_glass_edge_of_a_thickness_is_judged_so(monkeypatch, guard):
    """Mutations: the air, the mirrored or the thickness guard left out."""
    gap, row = 1, _row(mirrored=guard == "mirrored")
    if guard == "air":
        # the space between the elements would take a rim
        lens = _lens(
            {"radius": 80.0, "thickness": 4.0, "material": "N-BK7"},
            {"radius": 50.0, "thickness": 2.0},
            {"radius": 18.0, "thickness": 4.0, "material": "N-BK7"},
            {"radius": 80.0, "thickness": 30.0},
        )
        for k in range(1, 5):
            lens.surfaces[k].set_semi_aperture(5.0)
        gap, sizes = 2, {2: 20.57, 3: 17.06}
        row = _row(surface=2)
    else:
        lens = _rim_element({"thickness": 0.0, "negative": -1.0}.get(guard, 2.0))
        sizes = RIM
    edge, _ = design_verify.element_edge(lens, gap, sizes)
    assert math.isfinite(edge)
    calls = _fake_traced(monkeypatch, (lens, sizes, True))
    notes = session_module._floor_result_warnings([_rows(lens, row)])
    assert notes == [NOT_JUDGED.format(gap)]
    assert calls == []


def test_one_position_not_whole_judges_no_edge(monkeypatch):
    """Mutations: only the first lens, or any lens, asked whether it is whole;
    the position's name left out.
    """
    first, second = _rim_element(), _rim_element()
    _fake_traced(monkeypatch, (first, RIM, True), (second, RIM, False))
    notes = session_module._floor_result_warnings(
        [_rows(first, _row(), at=" at wide"), _rows(second)]
    )
    assert notes == [NOT_JUDGED.format("1 at wide")]


def test_the_sizes_are_the_largest_of_all_lenses_and_traced_once(monkeypatch):
    """Mutations: a lens's own sizes; a lens traced for each group or row."""
    first, second = _rim_element(), _rim_element()
    small = {1: 10.0, 2: 9.0}
    calls = _fake_traced(monkeypatch, (first, small, True), (second, RIM, True))
    notes = session_module._floor_result_warnings(
        [_rows(first, _row(), _row()), _rows(first), _rows(second)]
    )
    edge = _verified(first, RIM)
    assert notes == [_under(edge, "(flat rim on surface 2)", 100.0)] * 2
    assert [id(lens) for lens in calls] == [id(first), id(second)]


def test_no_size_is_traced_without_such_a_row(monkeypatch):
    """Mutations: the sizes always traced; a centre row judged as an edge."""
    lens = _rim_element()
    calls = _fake_traced(monkeypatch, (lens, RIM, True))
    rows = _rows(lens, _row(value=1.0), _row(kind="center"))
    assert session_module._floor_result_warnings([rows]) == [
        "floor_violation: the gap after surface 1 is 1 mm, under its edge floor "
        "100 mm, and no variable can change it",
        "floor_check_failed: the gap after surface 1, centre floor: ValueError: "
        "the value is nan",
    ]
    assert calls == []


def _wide(back=16.0, field=55.0):
    """A wide-angle lens whose front element has a second face of radius ``back``.

    At 16 mm it ends before the traced beam of the first face (18.9 mm), so the
    edge takes a flat rim; at 25 mm only the paraxial height (29.6 mm) is past it.
    """
    lens = Optic()
    lens.surfaces.add(index=0, thickness=be.inf)
    lens.surfaces.add(index=1, radius=80.0, thickness=5.0, material="N-BK7")
    lens.surfaces.add(index=2, radius=back, thickness=20.0)
    lens.surfaces.add(index=3, thickness=2.0, is_stop=True)
    lens.surfaces.add(index=4, radius=40.0, thickness=6.0, material="N-BK7")
    lens.surfaces.add(index=5, radius=-40.0, thickness=60.0)
    lens.surfaces.add(index=6)
    lens.set_aperture("EPD", 3.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.fields.add(y=field)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


FREE = [{"type": "thickness", "surface": 1}]
FIXED = [{"type": "thickness", "surface": 5}]


def _verified_front(session, handle):
    """The edge of the front element as verify_lens names it, with the bracket a
    floor line has for it: none when its row has a value at the traced sizes.
    """
    checks = session.verify_lens(handle)["checks"]
    (why,) = [c["why"] for c in checks if c["name"] == "edge_thickness_s1"]
    where = ""
    if "flat rim" in why:
        where = "(flat rim on surface 2)"
    return float(why.split()[2]), where


def _surface_1(result):
    return [
        w
        for w in _floor_notes(result)
        if w.startswith(("floor_check_failed", "floor_violation"))
        and "after surface 1" in w
    ]


@pytest.mark.parametrize("back", [16.0, 25.0], ids=["rim", "no_rim"])
@pytest.mark.parametrize("variables", [FREE, FIXED], ids=["free", "fixed"])
@pytest.mark.parametrize("share", [2.0, 0.995, 0.9], ids=["above", "close", "under"])
def test_an_edge_without_a_value_is_judged_after_a_run(
    session, monkeypatch, back, variables, share
):
    """Mutations: not judged; no tolerance, or a tolerance for a fixed row; the
    ending of the other row.
    """
    handle = session._store(_wide(back))["handle"]
    edge, where = _verified_front(session, handle)
    assert ("flat rim" in where) == (back == 16.0)
    floor = edge / share
    _stub_run(monkeypatch)
    target = _number(session._get(handle).paraxial.f2())
    result = session.optimize(
        handle,
        variables,
        [dict(F2, target=target)],
        floors={"min_edge_glass": floor},
    )
    assert result["verdict"] == "pass", result["why"]
    free = variables is FREE
    named = share == 0.9 or (share == 0.995 and not free)
    expected = _under(edge, where, floor)
    if free:
        expected = expected.replace(
            ", and no variable can change it",
            "; run optimize again from here, or change the floor",
        )
    assert _surface_1(result) == ([expected] if named else [])
    # the paraxial beam heights, which the kept lens carries, would not say this
    stored = _filled(copy.deepcopy(session._get(result["handle"])))
    paraxial = dict(zip((1, 2), _heights(stored)[:2], strict=True))
    there, _ = design_verify.element_edge(stored, 1, paraxial)
    assert there != pytest.approx(edge, rel=0.05)  # no value, or another one


@pytest.mark.parametrize("name", ["traced_semi_diameters", "element_edge"])
def test_a_raise_while_judging_is_a_warning(session, monkeypatch, name):
    """Mutation: the trace or the edge read outside the try."""

    def boom(*args):
        raise RuntimeError("boom")

    handle = session._store(_wide())["handle"]
    target = _number(session._get(handle).paraxial.f2())
    _stub_run(monkeypatch)
    monkeypatch.setattr(design_verify, name, boom)
    result = session.optimize(
        handle, FREE, [dict(F2, target=target)], floors={"min_edge_glass": 0.5}
    )
    assert result["verdict"] == "pass", result["why"]
    assert _surface_1(result) == [
        "floor_check_failed: the gap after surface 1, edge floor: RuntimeError: boom"
    ]
