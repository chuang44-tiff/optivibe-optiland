"""``optimize`` asks before the run whether the lens can be checked at all.

The mutations each test catches are named in it.
"""

from __future__ import annotations

import pytest

from optiland.materials import IdealMaterial
from optiland.optic import Optic

pytest.importorskip("mcp")

from optivibe_optiland import assess  # noqa: E402
from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design import optimize as opt  # noqa: E402
from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.refusals import FIX, Refusal  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_zoom import _base, _positions  # noqa: E402

_OUTSIDE = (
    "outside the supported scope (angle, paraxial image height, object height or "
    "real image height fields, and an EPD, imageFNO or objectNA aperture): "
)
_KEPT = ". verify_lens cannot check this lens, so its result could not be kept."
_VARIABLES = [{"type": "radius", "surface": 1}, {"type": "radius", "surface": 2}]
_SPOT = {"kind": "spot"}


@pytest.fixture
def session(tmp_path, numpy_entry):
    return DesignSession(tmp_path)


def _triplet(session, **system):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    asked = {
        "aperture_type": "EPD",
        "aperture_value": 9.5,
        "field_type": "angle",
        "fields": [0.0, 14.0, 20.0],
        "wavelengths": [0.48, 0.55, 0.65],
        "primary_index": 1,
    }
    session.set_system(handle, **{**asked, **system})
    return handle


def _float_by_stop_size(session):
    return _triplet(session, aperture_type="float_by_stop_size", aperture_value=8.0)


def _na_in_water(session):
    handle = _triplet(session)
    session.set_surface(handle, 0, thickness=200.0)
    session.set_system(
        handle,
        aperture_type="objectNA",
        aperture_value=0.02,
        field_type="object_height",
        fields=[0.0, 20.0],
        wavelengths=[0.55],
        primary_index=0,
    )
    session._get(handle).surfaces[0].material_post = IdealMaterial(1.33)
    return handle


def _telecentric(session):
    handle = _triplet(session)
    session.set_surface(handle, 0, thickness=200.0)
    session.set_system(
        handle,
        aperture_type="EPD",
        aperture_value=9.5,
        field_type="object_height",
        fields=[0.0, 20.0],
        wavelengths=[0.55],
        primary_index=0,
    )
    session._get(handle).fields.set_telecentric(True)
    return handle


# the lens and the one problem it has
_LENSES = {
    "float_by_stop_size": (
        _float_by_stop_size,
        "aperture type float_by_stop_size is not EPD, imageFNO or objectNA",
    ),
    "objectNA in water": (_na_in_water, "objectNA needs air in object space"),
    "telecentric": (
        _telecentric,
        "a lens set as telecentric in object space needs an objectNA aperture",
    ),
}


def _expected(why):
    fix = FIX[Refusal.UNSUPPORTED_SYSTEM]
    return f"[unsupported_system] {why}{_KEPT} Fix: {fix}"


def _spies(monkeypatch):
    """Record every build and every run, and let neither happen."""
    calls = []

    def build(*args, **kwargs):
        calls.append("build")
        raise AssertionError("the problem was built")

    def run(*args, **kwargs):
        calls.append("minimize")
        raise AssertionError("the optimizer ran")

    monkeypatch.setattr(ses.DesignSession, "_build_optimize", build)
    monkeypatch.setattr(ses, "OptimizationProblem", build)
    monkeypatch.setattr(opt, "minimize", run)
    return calls


def _refusal(session, handle, variables, **arguments):
    with pytest.raises(ValueError) as info:
        session.optimize(handle, variables, default_merit=_SPOT, **arguments)
    return str(info.value)


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry", "real"])
@pytest.mark.parametrize("name", _LENSES)
def test_a_lens_outside_the_scope_is_refused_before_the_build(
    session, monkeypatch, tmp_path, name, dry_run
):
    """Mutations: the check only in the dry run; only in the real one; a reason of
    its own; the check after the build."""
    make, _ = _LENSES[name]
    handle = make(session)
    why = session.verify_lens(handle)["why"]
    before = session._get(handle)
    shape = str(before.to_dict())
    trail = sorted(tmp_path.rglob("*"))
    calls = _spies(monkeypatch)

    text = _refusal(session, handle, _VARIABLES, dry_run=dry_run)

    assert text == _expected(why)
    assert calls == []
    assert session._get(handle) is before
    assert str(before.to_dict()) == shape
    assert sorted(tmp_path.rglob("*")) == trail


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry", "real"])
def test_a_zoom_outside_the_scope_is_refused(session, monkeypatch, dry_run):
    """Mutation: the check in the plain branch only."""
    lens = _base()
    lens.set_aperture("float_by_stop_size", 8.0)
    handle = session._store(lens)["handle"]
    session.set_zoom(handle, _positions())
    why = session.verify_lens(handle, position=0)["why"]
    assert why.startswith(_OUTSIDE)
    before = session._get(handle)
    calls = _spies(monkeypatch)

    text = _refusal(session, handle, [{"type": "radius", "surface": 1}], dry_run=dry_run)

    assert text == _expected(why)
    assert calls == []
    assert session._get(handle) is before


def test_max_seconds_is_judged_before_the_scope(session):
    """Mutation: the scope asked before max_seconds."""
    handle = _float_by_stop_size(session)
    text = _refusal(session, handle, _VARIABLES, max_seconds=0)
    assert text.startswith("[out_of_range] max_seconds")


def test_a_start_that_only_fails_still_runs(session, monkeypatch):
    """Mutation: verify_system asked instead of the scope."""
    handle = _triplet(session)
    session.set_surface(handle, 1, thickness=0.2)  # its edge is below 0
    assert session.verify_lens(handle)["verdict"] == "fail"
    events = []
    real = design_verify.verify_system

    def verify(*args, **kwargs):
        events.append("verify_system")
        return real(*args, **kwargs)

    class _Still:
        status, nit, message, success = 1, 0, "stubbed run", True

    def run(problem, method, **kwargs):
        events.append("minimize")
        return _Still()

    for module in (design_verify, opt, assess):
        monkeypatch.setattr(module, "verify_system", verify, raising=False)
    monkeypatch.setattr(opt, "minimize", run)

    result = session.optimize(handle, _VARIABLES, default_merit=_SPOT)

    assert events[0] == "minimize"
    assert "verify_system" in events
    assert result["verdict"] == "fail", result["why"]


@pytest.mark.parametrize("name", _LENSES)
def test_verify_lens_words_the_scope_as_before(session, name):
    """Mutation: another word in the shared text."""
    make, problem = _LENSES[name]
    result = session.verify_lens(make(session))
    why = _OUTSIDE + problem
    assert result["verdict"] == "refused"
    assert result["why"] == why
    (check,) = result["checks"]
    assert (check["name"], check["status"], check["why"]) == (
        "scope",
        "not_evaluated",
        why,
    )


def test_a_lens_of_one_surface_has_the_scope_text(set_test_backend):
    """Mutation: the guard on the number of surfaces out."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=100.0)
    lens.set_aperture("EPD", 5.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    assert design_verify.scope_refusal(lens) == (
        _OUTSIDE + "the lens has fewer than two surfaces"
    )
