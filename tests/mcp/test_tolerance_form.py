"""The form tolerances of a plain lens are sized over the traced beam.

``fringes`` and ``irregularity`` are made over the size of the beam that is
traced on the surface, as on a zoom, not over the stored semi-aperture.

The mutations these catch are named at each test.
"""

from __future__ import annotations

import copy
import inspect
import itertools

import numpy as np
import pytest

pytest.importorskip("mcp")

from optiland.samples.objectives import CookeTriplet, WideAngle100FOV  # noqa: E402
from optiland.tolerancing import Tolerancing  # noqa: E402
from optiland.tolerancing.sensitivity_analysis import (  # noqa: E402
    SensitivityAnalysis,
)

import optivibe_optiland.session as sess  # noqa: E402
from optivibe_optiland.design import tolerance  # noqa: E402
from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_tolerance import (  # noqa: E402
    TOLS,
    WF,
    _CountToken,
    _direct,
    _even_pattern,
    _use_token,
)
from test_tolerance_zoom import (  # noqa: E402
    FORM_KINDS,
    TOOLS,
    _finite_object,
    _form,
    _inverse,
    _log_watch,
    _mc,
    _semi,
    _sens,
    _stop_size,
)
from test_zoom import _base, _bytes, _put, _refused  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

WARNING = (
    "form_sizes: not every ray could be traced; a form error is sized over the rays "
    "that came through, which can be a smaller beam. Tell the user."
)
SIZE = {"fringes": 5, "irregularity": 1}


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _sample(session, cls=CookeTriplet) -> str:
    """A sample with its stored semi-apertures, as the paraxial sums give them."""
    lens = cls()
    lens.updater.update_paraxial()
    return _put(session, lens)


def _traced(session, handle):
    radii, whole = design_verify.traced_semi_diameters(session._get(handle))
    assert whole
    return radii


def _spy(monkeypatch, before=lambda: None, whole=True):
    """Count the traces for sizes; ``whole`` False says a ray was lost."""
    real = design_verify.traced_semi_diameters
    traced = []

    def spy(lens):
        traced.append(1)
        before()
        radii, complete = real(lens)
        return radii, complete and whole

    monkeypatch.setattr(design_verify, "traced_semi_diameters", spy)
    return traced


# --- a wide-angle lens whose stored sizes are beyond the beam --------------------


@pytest.mark.parametrize("how", ["row", "table"])
@pytest.mark.parametrize("call", TOOLS)
def test_a_wide_angle_lens_takes_form_tolerances(session, call, how):
    """Mutations: the stored sizes taken; positions and names handed on."""
    handle = _sample(session, WideAngle100FOV)
    lens = session._get(handle)
    radius = abs(float(np.ravel(lens.surfaces[2].geometry.radius)[0]))
    assert _traced(session, handle)[2] < radius < _semi(lens, 2)
    before = _bytes(lens)
    result = call(session, handle, **_form("fringes", how, 2))
    plain = call(
        session,
        handle,
        tolerances=[{"type": "thickness", "surface": 2, "limit": 0.01}],
    )
    assert list(result) == list(plain) and "positions" not in result
    assert result["operands"] == plain["operands"]
    assert result["stop_reason"] == "done"
    if call is _sens:
        values = [v for row in result["rows"] for v in row["results"]]
        assert values and None not in [*values, *result["nominal"]]
        assert None not in result["rss"][0].values()
    elif call is _mc:
        assert result["nan_trials"] == 0 and result["trials_run"] == 4
        assert None not in result["stats"][0].values()
    else:
        (row,) = result["rows"]
        assert row["reason"] is None
        assert None not in (row["inverse_minus"], row["inverse_plus"])
    assert _bytes(lens) == before


# --- the size is the traced one --------------------------------------------------


def _direct_form(lens, kind, semi):
    """Optiland's sensitivity of one form tolerance on surface 2, of this size."""
    optic = copy.deepcopy(lens)
    tol = Tolerancing(optic)
    tol.add_operand(
        "rms_spot_size",
        {
            "optic": optic,
            "Hx": 0,
            "Hy": 1,
            "wavelength": optic.primary_wavelength,
            "num_rays": 1024,
            "distribution": _even_pattern(),
            "surface_number": -1,
        },
    )
    tol.add_tolerance(kind, SIZE[kind], surface_number=2, semi_aperture=semi)
    tol.quick_focus = tolerance.RefocusCompensator(optic)
    analysis = SensitivityAnalysis(tol)
    analysis.run()
    frame = analysis.get_results()
    return [float(v) for v in frame[analysis.operand_names[0]]]


@pytest.mark.parametrize("stored", ["as_it_is", "none"])
@pytest.mark.parametrize("how", ["row", "table"])
@pytest.mark.parametrize("kind", FORM_KINDS)
def test_the_form_error_is_sized_over_the_traced_beam(session, kind, how, stored):
    """Mutations: the stored size taken; no size put where none is stored."""
    handle = _sample(session)
    lens = session._get(handle)
    own = _semi(lens, 2)
    traced = _traced(session, handle)[2]
    assert traced > 1.05 * own
    if stored == "none":
        lens.surfaces[2].semi_aperture = None
    result = _sens(session, handle, **_form(kind, how, 2))
    mine = [row["results"][0] for row in result["rows"]]
    assert mine == pytest.approx(_direct_form(lens, kind, traced), abs=1e-9)
    assert mine != pytest.approx(_direct_form(lens, kind, own), abs=1e-7)


# --- stored sizes that cannot place a table --------------------------------------


@pytest.mark.parametrize("value", [0.0, float("nan")], ids=["zero", "nan"])
def test_a_stored_size_is_not_read_while_placing(session, value):
    """Mutation: the placeholder on the surfaces of a zoom only."""
    handle = _sample(session)
    session._get(handle).surfaces[3].semi_aperture = value
    result = _sens(session, handle, **_form("fringes", "table"))
    assert result["stop_reason"] == "done" and result["tolerances_total"] == 1


# --- lenses outside verify's scope -----------------------------------------------


@pytest.mark.parametrize("change", [_stop_size, _finite_object])
def test_a_form_tolerance_runs_on_a_lens_outside_the_scope(session, change):
    """Mutation: the sizes of trace_beams taken, which has none here."""
    lens = _base()
    change(lens)
    lens.updater.update_paraxial()
    assert design_verify.trace_beams(lens) is None
    handle = _put(session, lens)
    result = _sens(session, handle, **_form("fringes", "row"))
    assert result["stop_reason"] == "done"
    assert all(v is not None for v in result["rows"][0]["results"])


# --- no size on a surface with a form tolerance ----------------------------------


def _without_size(monkeypatch, surface, value=None):
    real = design_verify.traced_semi_diameters

    def traced(lens):
        radii, whole = real(lens)
        radii.pop(surface)
        if value is not None:
            radii[surface] = value
        return radii, whole

    monkeypatch.setattr(design_verify, "traced_semi_diameters", traced)


@pytest.mark.parametrize("value", [None, 0.0], ids=["missing", "zero"])
@pytest.mark.parametrize("how", ["row", "table"])
@pytest.mark.parametrize("kind", FORM_KINDS)
@pytest.mark.parametrize("call", TOOLS)
def test_a_surface_no_ray_reaches_is_refused(
    session, monkeypatch, call, kind, how, value
):
    """Mutations: only an empty result refused; a size of 0 taken; the zoom text."""
    handle = _sample(session)
    _without_size(monkeypatch, 3, value)
    log = _log_watch(session, monkeypatch)
    text = _refused(lambda: call(session, handle, **_form(kind, how)), "optic_refused")
    assert text == (
        "[optic_refused] a form tolerance needs the size of the beam on surface 3, "
        "and no ray reaches it. Fix: leave out fringes and irregularity on that "
        "surface, or check the lens with check_lens"
    )
    assert log == []


@pytest.mark.parametrize("how", ["row", "table"])
def test_a_surface_without_a_form_tolerance_is_not_asked(session, monkeypatch, how):
    """Mutation: every surface asked, or every surface of table_surfaces."""
    handle = _sample(session)
    _without_size(monkeypatch, 6)
    kwargs = _form("fringes", "row", 1)
    if how == "table":
        kwargs.update(table={"thickness": 0.05}, table_surfaces=[1, 6])
    else:
        kwargs["tolerances"].append({"type": "radius", "surface": 6, "limit": 0.1})
    assert _sens(session, handle, **kwargs)["stop_reason"] == "done"


# --- not every ray traced --------------------------------------------------------


@pytest.mark.parametrize("call", TOOLS)
def test_a_lens_not_traced_whole_is_said_first(session, monkeypatch, call):
    """Mutations: never said; always said; after ray_aiming."""
    handle = _sample(session)
    kwargs = _form("fringes", "row")
    monkeypatch.setattr(
        sess, "_tolerance_aiming_warning", lambda *args: "ray_aiming: x"
    )
    assert call(session, handle, **kwargs)["warnings"] == ["ray_aiming: x"]
    _spy(monkeypatch, whole=False)
    assert call(session, handle, **kwargs)["warnings"] == [WARNING, "ray_aiming: x"]


@pytest.mark.parametrize("call", TOOLS)
def test_the_warning_stands_after_stop(session, monkeypatch, call):
    """Mutation: said only for a finished run."""
    handle = _sample(session)
    _spy(monkeypatch, whole=False)
    _use_token(monkeypatch, _CountToken(after=0))
    result = call(session, handle, **_form("fringes", "row"))
    assert result["stop_reason"] == "cancelled"
    assert result["warnings"] == [WARNING]


@pytest.mark.parametrize("call", TOOLS)
def test_the_warning_stands_after_max_seconds(session, monkeypatch, call):
    """Mutation: said only for a finished run."""
    handle = _sample(session)
    _spy(monkeypatch, whole=False)
    ticks = itertools.count(0, 1000)
    monkeypatch.setattr(sess, "_ramp_clock", lambda: float(next(ticks)))
    result = call(session, handle, **_form("fringes", "row"))
    assert result["stop_reason"] == "max_seconds"
    said = {
        _sens: (
            "time_limit: max_seconds ended the run; tolerances done: 0 of 1. rss and "
            "nominal are null, and what is missing can hold the largest change. At this "
            "pace the whole run takes about 4000 s and does not fit into the largest "
            "max_seconds, 300. A call takes less time with fewer tolerances, fewer "
            "operands or one color. Tell the user."
        ),
        _mc: (
            "time_limit: max_seconds ended the run; trials done: 1 of 4. The stats, the "
            "percentiles and any yield are those of the trials done. At this pace the "
            "whole run takes about 8000 s and does not fit into the largest "
            "max_seconds, 600. A call takes less time with fewer trials, fewer operands "
            "or one color. Tell the user."
        ),
        _inverse: (
            "time_limit: max_seconds ended the run; tolerances done: 0 of 1. The rest "
            "was not searched. max_seconds can be at most 300. A call takes less time "
            "with fewer tolerances, fewer operands or one color. Tell the user."
        ),
    }
    assert result["warnings"] == [said[call], WARNING]


@pytest.mark.parametrize("call", TOOLS)
def test_the_trace_is_before_the_run_and_outside_its_time(session, monkeypatch, call):
    """Mutation: traced after the run is announced and its deadline is set."""
    handle = _sample(session)
    now = [0.0]
    monkeypatch.setattr(sess, "_ramp_clock", lambda: now[0])
    log = _log_watch(session, monkeypatch)

    def slow():
        log.append("trace")
        now[0] += 10000.0

    _spy(monkeypatch, before=slow)
    result = call(session, handle, **_form("fringes", "row"))
    assert result["stop_reason"] == "done"
    assert log == ["trace", "start", "end"]


# --- the sizes go back -----------------------------------------------------------


@pytest.mark.parametrize("call", TOOLS)
def test_a_raise_while_a_form_tolerance_is_made_puts_the_sizes_back(
    session, monkeypatch, call
):
    """Mutation: the sizes put back without a finally."""
    handle = _sample(session)
    lens = session._get(handle)
    own = _semi(lens, 3)
    traced = _traced(session, handle)[3]
    assert traced != pytest.approx(own, rel=1e-3)
    before = _bytes(lens)
    held = []

    def fail(self, *args, **kwargs):
        held.append((self.optic, _semi(self.optic, 3)))
        raise RuntimeError("boom")

    monkeypatch.setattr(Tolerancing, "add_tolerance", fail)
    _refused(lambda: call(session, handle, **_form("fringes", "row")), "optic_refused")
    ((optic, during),) = held
    assert optic is not lens
    assert during == pytest.approx(traced) and _semi(optic, 3) == own
    assert _bytes(lens) == before


def test_the_heights_are_still_derived_after_the_sizes_are_put_back():
    """Mutation: the sizes put back as new numbers, which are no derived ones."""
    lens = CookeTriplet()
    lens.updater.update_paraxial()
    with tolerance._largest_sizes(lens, {2: 9.0}):
        assert _semi(lens, 2) == 9.0
    assert all(s.semi_aperture_is_derived for s in list(lens.surfaces)[1:-1])


# --- without a form tolerance ----------------------------------------------------


@pytest.mark.parametrize("how", ["row", "table"])
def test_without_a_form_tolerance_nothing_is_traced(session, monkeypatch, how):
    """Mutation: always traced."""
    handle = _sample(session)
    traced = _spy(monkeypatch)
    kwargs = {"tolerances": TOLS}
    if how == "table":
        kwargs = {
            "tolerances": None,
            "table": {"radius": 0.05},
            "table_surfaces": [1],
        }
    result = _sens(session, handle, operands=(WF,), **kwargs)
    analysis = SensitivityAnalysis(_direct(session._get(handle), [WF]))
    analysis.run()
    values = [float(v) for v in analysis.get_results()[analysis.operand_names[0]]]
    if how == "table":
        values = values[:2]
    mine = [row["results"][0] for row in result["rows"]]
    assert mine == pytest.approx(values, abs=1e-9)
    assert traced == [] and result["warnings"] == []


# --- the tool texts --------------------------------------------------------------


@pytest.mark.parametrize("call", [_sens, _mc, _inverse])
def test_each_tool_says_how_a_form_error_is_sized(call):
    """Mutations: a sentence left out; the old zoom-only sentence left."""
    name = {
        _sens: "tolerance_sensitivity",
        _mc: "tolerance_monte_carlo",
        _inverse: "tolerance_inverse",
    }[call]
    text = " ".join(inspect.getdoc(getattr(DesignSession, name)).split())
    sentence = (
        "A form error (fringes, irregularity) is sized over the beam traced on the "
        "surface."
    )
    assert sentence in text
    assert (
        "with fringes or irregularity a ``form_sizes`` warning when not every ray "
        "could be traced (on a zoom it names the positions)" in text
    )
    assert "on a zoom with fringes or irregularity" not in text
