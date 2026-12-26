"""verify traces every position once, and every field and wavelength with
fewer traces.

The mutations these catch are named in each test.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import optiland.backend as be
import pytest
from optiland.coatings import PolarizerCoating
from optiland.physical_apertures import RadialAperture
from optiland.rays import PolarizationState
from optiland.samples.objectives import CookeTriplet, PetzvalLens, ReverseTelephoto

import optivibe_optiland.design.optimize as opt
import optivibe_optiland.design.verify as design_verify
from optivibe_optiland.design.criteria import SystemSpec
from optivibe_optiland.design.result import SystemReport, numpy_backend

_WAVELENGTHS = (0.48, 0.55)  # two are enough, the primary is the second
_FIELDS = (0.0, 0.7, 1.0)
_RING = 36  # rays of the marginal ring; a grouped trace has more

# the gap after surface 2 of the Cooke triplet, one value per position
_GAPS = (5.0, 5.75, 6.5)
_NAMES = ("a", "b", "c")


def _system(**changes):
    values = dict(
        aperture_type="EPD",
        aperture_value=10.0,
        aperture_rel_tol=0.02,
        field_type="angle",
        field_max_deg=20.0,
        field_rel_tol=0.01,
        wavelengths_um=_WAVELENGTHS,
        primary_wavelength_um=0.55,
        wavelength_weights=(1.0, 1.0),
        require_real_glass=False,
    )
    values.update(changes)
    return SystemSpec(**values)


def _two_wavelengths(lens):
    """Drop the last wavelength of a sample that has three, primary second."""
    lens.wavelengths.remove(2)
    have = [float(w) for w in lens.wavelengths.get_wavelengths()]
    assert len(have) == 2 and float(lens.primary_wavelength) == have[1]
    return lens


def _cooke(aiming="paraxial"):
    lens = _two_wavelengths(CookeTriplet())
    assert [float(w) for w in lens.wavelengths.get_wavelengths()] == list(_WAVELENGTHS)
    lens.ray_tracer.set_aiming(aiming)
    return lens


def _broken():
    lens = _cooke()
    lens.updater.set_radius(3.0, 2)
    return lens


def _out_of_scope():
    lens = _cooke()
    lens.set_aperture("objectNA", 0.1)
    return lens


def _runs(monkeypatch):
    """Count the runs of ``_trace_all``; give the backend inside each."""
    real = design_verify._trace_all
    runs = []

    def trace_all(lens, wavelengths, primary):
        runs.append(be.get_backend())
        return real(lens, wavelengths, primary)

    monkeypatch.setattr(design_verify, "_trace_all", trace_all)
    return runs


def _fields(report):
    """A report field by field, the mappings in their order."""
    out = {}
    for field in dataclasses.fields(SystemReport):
        value = getattr(report, field.name)
        if field.name in ("vignetted_fraction", "semi_diameters"):
            value = list(value.items())
        out[field.name] = value
    return out


# --- given beams, the same report ---------------------------------------------

_CASES = {
    "paraxial": (_cooke, {}),
    "iterative": (lambda: _cooke("iterative"), {}),
    "at_least": (_cooke, {"at_least": {1: 14.0}}),
    "system": (_cooke, {"system": _system()}),
    "system_of_another_field_type": (
        _cooke,
        {
            "system": _system(
                field_type="paraxial_image_height",
                field_max_deg=None,
                field_max_mm=18.0,
            )
        },
    ),
    "out_of_scope": (_out_of_scope, {}),
    "does_not_trace": (_broken, {}),
    "aiming_note": (PetzvalLens, {}),
}


@pytest.mark.usefixtures("numpy_entry")
@pytest.mark.parametrize("case", _CASES)
def test_a_report_with_given_beams_is_the_report_without(monkeypatch, case):
    """Mutations: the beams not used; the aiming note dropped."""
    make, kwargs = _CASES[case]
    lens = make()
    want = design_verify.verify_system(lens, **kwargs)
    beams = design_verify.trace_beams(lens)
    assert (beams is None) == (case == "out_of_scope")
    runs = _runs(monkeypatch)
    got = design_verify.verify_system(lens, **kwargs, beams=beams)
    assert runs == []
    assert _fields(got) == _fields(want)
    if case == "aiming_note":
        assert got.warnings[-1].startswith("real_aiming:")
        assert beams.aiming_note == got.warnings[-1]
    if case == "does_not_trace":
        assert beams.radii is None and beams.failures
    if case == "system_of_another_field_type":
        assert got.verdict == "refused" and beams.radii


@pytest.mark.usefixtures("numpy_entry")
def test_at_least_is_not_written_into_the_beams():
    """Mutation: the sizes of at_least kept in the beams."""
    lens = _cooke()
    plain = design_verify.verify_system(lens)
    beams = design_verify.trace_beams(lens)
    sizes = dict(beams.radii)
    raised = design_verify.verify_system(lens, at_least={1: 14.0}, beams=beams)
    assert raised.checks != plain.checks
    assert dict(beams.radii) == sizes
    again = design_verify.verify_system(lens, beams=beams)
    assert _fields(again) == _fields(plain)


def _negative_glass():
    lens = _cooke()
    lens.updater.set_thickness(-1.0, 1)
    return lens


def _no_aperture():
    lens = _cooke()
    lens.aperture = None
    return lens


@pytest.mark.usefixtures("numpy_entry")
@pytest.mark.parametrize("make", [_negative_glass, _no_aperture])
def test_a_lens_that_check_system_fails_has_no_beams(monkeypatch, make):
    """Mutations: ``check_system`` not asked; the scope asked before it."""
    lens = make()
    runs = _runs(monkeypatch)
    assert design_verify.trace_beams(lens) is None
    assert design_verify.verify_system(lens).verdict == "fail"
    assert runs == []


@pytest.mark.usefixtures("numpy_entry")
def test_the_beams_cannot_be_written():
    """Mutations: Beams not frozen; a mapping stored as a plain dict."""
    beams = design_verify.trace_beams(_cooke())
    with pytest.raises(dataclasses.FrozenInstanceError):
        beams.radii = None
    for mapping in (beams.radii, beams.vignetted):
        assert mapping
        with pytest.raises(TypeError):
            mapping[1] = 0.0


def test_the_beams_are_traced_on_numpy(monkeypatch, set_test_backend):
    """Mutation: trace_beams without the NumPy decorator."""
    entry = be.get_backend()
    with numpy_backend():
        lens = _cooke("iterative")  # one run: no second trace for the aiming
    runs = _runs(monkeypatch)
    design_verify.trace_beams(lens)
    assert runs == ["numpy"]
    assert be.get_backend() == entry


# --- a zoom ---------------------------------------------------------------------


def _zoom(tmp_path, aiming, gaps=_GAPS):
    pytest.importorskip("mcp")
    from optivibe_optiland.session import DesignSession

    session = DesignSession(tmp_path)
    handle = session._store(_cooke(aiming))["handle"]
    session.set_zoom(
        handle,
        [{"name": n, "gaps": {"2": g}} for n, g in zip(_NAMES, gaps, strict=False)],
    )
    for index, gap in enumerate(gaps):
        view = session._position(handle, index)[0]
        assert float(view.surfaces[2].thickness) == gap
        assert view.ray_tracer.ray_aiming_config["mode"] == aiming
    return session, handle


@pytest.fixture(scope="module")
def criteria_bytes():
    row = {
        "id": "efl",
        "metric": "efl_mm",
        "class": "required",
        "field_fraction": None,
        "comparator": "within",
        "threshold": [1.0, 5000.0],
        "sources": [{"section": "s", "quote": "q"}],
        "note": "",
    }
    spec = {
        "task_id": "once",
        "approved_by": None,
        "system": {
            "aperture_type": "EPD",
            "aperture_value": 10.0,
            "aperture_rel_tol": 0.02,
            "field_type": "angle",
            "field_max_deg": 20.0,
            "field_rel_tol": 0.01,
            "wavelengths_um": list(_WAVELENGTHS),
            "primary_wavelength_um": 0.55,
            "wavelength_weights": [1.0, 1.0],
            "field_grid": [0.0, 1.0],
            "require_real_glass": False,
        },
        "criteria": [row],
    }
    return json.dumps(spec).encode("utf-8")


def _criteria(root, raw):
    path = root / "once.criteria.json"
    path.write_bytes(raw)
    return path


class _Result:
    success = True
    message = "stub"
    nit = 1


@pytest.mark.usefixtures("numpy_entry")
@pytest.mark.parametrize("aiming, each", [("iterative", 1), ("paraxial", 2)])
def test_a_zoom_is_traced_once_per_position(
    monkeypatch, tmp_path, criteria_bytes, aiming, each
):
    """Mutations: one of the callers traces again what it has beams of."""
    session, handle = _zoom(tmp_path, aiming)
    path = _criteria(tmp_path, criteria_bytes)
    runs = _runs(monkeypatch)
    want = each * len(_GAPS)

    session.verify_lens(handle)
    assert len(runs) == want
    runs.clear()
    session.verify_lens(handle, position=1)
    assert len(runs) == want
    runs.clear()
    assert session.grade(handle, path.name)["system"]["verdict"] == "pass"
    assert len(runs) == want

    def fake(problem, method, **kwargs):
        runs.clear()
        return _Result()

    monkeypatch.setattr(opt, "minimize", fake)
    answer = session.optimize(
        handle,
        [{"type": "radius", "surface": 1}],
        operands=[{"name": "total_track", "target": 0.0}],
        floors=None,
        max_seconds=300,
    )
    assert answer["verdict"] == "pass", answer["why"]
    assert len(runs) == want


def _largest(reports):
    sizes = {}
    for report in reports:
        for surface, size in report.semi_diameters.items():
            sizes[surface] = max(sizes.get(surface, 0.0), size)
    return sizes


@pytest.mark.usefixtures("numpy_entry")
@pytest.mark.parametrize("aiming", ["iterative", "paraxial"])
def test_a_zoom_is_answered_as_if_every_position_were_judged_twice(
    tmp_path, criteria_bytes, aiming
):
    """Mutations: a position judged with the beams of another; the sizes of all
    not handed on beside the beams.
    """
    from optivibe_optiland import assess

    gaps = _GAPS[::2]
    session, handle = _zoom(tmp_path, aiming, gaps)
    path = _criteria(tmp_path, criteria_bytes)
    views = [session._position(handle, i)[0] for i in range(len(gaps))]
    own = [design_verify.verify_system(view) for view in views]
    sizes = _largest(own)
    assert own[0].semi_diameters != own[1].semi_diameters
    wide = {str(k): v for k, v in sorted(sizes.items())}
    reports = [assess.verify_result(view, sizes) for view in views]

    answer = session.verify_lens(handle)
    assert answer["positions"] == [
        {"index": i, "name": name, **report}
        for i, (name, report) in enumerate(zip(_NAMES, reports, strict=False))
    ]
    assert answer["largest_semi_diameters"] == wide

    # not position 0: its beams differ from those of the position asked
    where = {"index": 1, "name": _NAMES[1]}
    alone = session.verify_lens(handle, position=1)
    assert alone == {
        **reports[1],
        "position": where,
        "largest_semi_diameters": wide,
    }
    graded = session.grade(handle, path.name, position=1)
    want = assess.grade_result(views[1], path.read_bytes(), str(path.resolve()), sizes)
    assert graded == {**want, "position": where, "largest_semi_diameters": wide}


def _keeping_run(session, handle, monkeypatch):
    """An optimize run whose minimizer changes nothing, so the run is kept."""
    monkeypatch.setattr(opt, "minimize", lambda problem, method, **kwargs: _Result())
    answer = session.optimize(
        handle,
        [{"type": "radius", "surface": 1}],
        operands=[{"name": "total_track", "target": 0.0}],
        floors=None,
        max_seconds=300,
    )
    assert answer["verdict"] == "pass", answer["why"]
    return answer


@pytest.mark.usefixtures("numpy_entry")
def test_optimize_judges_each_position_with_its_own_beams(monkeypatch, tmp_path):
    """Mutation: every position judged with the beams of position 0."""
    session, handle = _zoom(tmp_path, "paraxial")
    # wide enough for the beam of position a, not for that of position c
    session._get(handle).surfaces.surfaces[1].aperture = RadialAperture(r_max=8.6)
    lost = [
        design_verify.verify_system(session._position(handle, i)[0]).vignetted_fraction[
            1.0
        ]
        for i in range(len(_GAPS))
    ]
    assert lost[0] == 0.0 < lost[2]
    warnings = _keeping_run(session, handle, monkeypatch)["warnings"]
    named = {w.split(":")[0] for w in warnings if ": vignetting:" in w}
    assert named == {n for n, share in zip(_NAMES, lost, strict=True) if share}


@pytest.mark.usefixtures("numpy_entry")
def test_a_zoom_with_a_position_without_beams(monkeypatch, tmp_path, criteria_bytes):
    """Mutations: ``_zoom_sizes`` reads the note, the sizes or the merge of a
    position that has no beams.
    """
    gaps = _GAPS[::2]
    session, handle = _zoom(tmp_path, "paraxial", gaps)
    path = _criteria(tmp_path, criteria_bytes)
    views = [session._position(handle, i)[0] for i in range(len(gaps))]
    want = [design_verify.verify_system(view).verdict for view in views]
    real = design_verify.trace_beams

    def none_for_b(lens):
        if float(lens.surfaces[2].thickness) == gaps[1]:
            return None
        return real(lens)

    monkeypatch.setattr(design_verify, "trace_beams", none_for_b)
    answer = session.verify_lens(handle)
    assert [p["verdict"] for p in answer["positions"]] == want
    alone = session.verify_lens(handle, position=1)
    graded = session.grade(handle, path.name, position=1)
    assert alone["verdict"] == graded["system"]["verdict"] == want[1]
    for result in (answer, alone, graded):
        (entry,) = [w for w in result["warnings"] if w.startswith("zoom_sizes:")]
        assert "without a beam in the sizes used here: b." in entry


# --- fewer traces per field and wavelength ---------------------------------------


def _vignetted(lens, vx=0.0, vy=0.0):
    """Give the full field of the lens vignetting factors."""
    field = lens.fields.fields[-1]
    field.vx, field.vy = vx, vy
    return lens


def _traced(monkeypatch, lens):
    """Record the traces of the lens per (field, wavelength): the rays of each
    ``trace_generic`` call, and the number of bundle traces.
    """
    counts = {}
    generic, bundle = lens.trace_generic, lens.trace

    def trace_generic(*args, **kwargs):
        frac = float(np.ravel(kwargs["Hy"])[0])
        rays = int(np.size(kwargs["Px"]))
        counts.setdefault((frac, kwargs["wavelength"]), [[], 0])[0].append(rays)
        return generic(*args, **kwargs)

    def trace(*args, **kwargs):
        frac = float(np.ravel(kwargs["Hy"])[0])
        counts.setdefault((frac, kwargs["wavelength"]), [[], 0])[1] += 1
        return bundle(*args, **kwargs)

    monkeypatch.setattr(lens, "trace_generic", trace_generic)
    monkeypatch.setattr(lens, "trace", trace)
    return counts


# 254 rays: chief ray (1), marginal ring (36) and hexapolar bundle (217)
_GROUPED = {"paraxial": [[254], 0], "iterative": [[1, 253], 0]}
_THREE = [[1, _RING], 1]


def _polarized(aiming):
    """A Cooke whose polarizer on surface 1 passes less of some rays than others."""
    lens = _cooke(aiming)
    lens.updater.set_polarization(
        PolarizationState(is_polarized=True, Ex=0.0, Ey=1.0, phase_x=0.0, phase_y=0.0)
    )
    coating = PolarizerCoating((1.0, 0.0, 0.0))
    lens.surfaces.surfaces[1].interaction_model.coating = coating
    return lens


def _unpolarized(aiming):
    lens = _cooke(aiming)
    lens.updater.set_polarization(PolarizationState(is_polarized=False))
    return lens


@pytest.mark.usefixtures("numpy_entry")
@pytest.mark.parametrize(
    "aiming, make, grouped",
    [
        ("paraxial", _cooke, True),
        ("iterative", _cooke, True),
        ("robust", _cooke, False),
        ("paraxial", lambda aiming: _vignetted(_cooke(aiming), vx=0.2), True),
        ("iterative", lambda aiming: _vignetted(_cooke(aiming), vy=0.3), True),
        ("paraxial", _polarized, False),
        ("iterative", _polarized, False),
        ("paraxial", _unpolarized, False),
        ("iterative", _unpolarized, False),
    ],
    ids=[
        "paraxial",
        "iterative",
        "robust",
        "paraxial_vignetted",
        "iterative_vignetted",
        "paraxial_polarized",
        "iterative_polarized",
        "paraxial_unpolarized",
        "iterative_unpolarized",
    ],
)
def test_traces_per_field_and_wavelength(monkeypatch, aiming, make, grouped):
    """Mutations: paraxial aiming traced as iterative and the other way round;
    robust aiming grouped; a field with vignetting factors not grouped; a
    polarized lens grouped; is_polarized asked in place of "ignore"; chief ray
    and ring in one trace under iterative aiming.
    """
    lens = make(aiming)
    counts = _traced(monkeypatch, lens)
    traces = design_verify._trace_all(lens, _WAVELENGTHS, _WAVELENGTHS[1])
    assert not traces.failures
    each = _GROUPED[aiming] if grouped else _THREE
    assert counts == {(frac, wl): each for frac in _FIELDS for wl in _WAVELENGTHS}


# a copy of _trace_all and _bundles that makes three traces each


def _old_bundles(lens, frac, wl):
    t = np.linspace(0.0, 2.0 * np.pi, _RING, endpoint=False)

    def chief():
        return lens.trace_generic(Hx=0.0, Hy=frac, Px=0.0, Py=0.0, wavelength=wl)

    def ring():
        return lens.trace_generic(
            Hx=np.zeros_like(t),
            Hy=np.full_like(t, frac),
            Px=np.cos(t),
            Py=np.sin(t),
            wavelength=wl,
        )

    def hexapolar():
        return lens.trace(
            Hx=0.0, Hy=frac, wavelength=wl, num_rays=8, distribution="hexapolar"
        )

    return chief, ring, hexapolar


def _old_trace_all(lens, wavelengths, primary):
    out = design_verify._Traces()
    for frac in _FIELDS:
        for wl in wavelengths:
            where = f"field {frac:.1f} at wavelength {wl:g} um"
            states = []
            try:
                for run in _old_bundles(lens, frac, wl):
                    state = design_verify._bundle_state(run())
                    out.add_radii(lens, state[0])
                    states.append(state)
            except Exception as exc:  # noqa: BLE001
                text = (
                    f"tracing raised {type(exc).__name__} at {where}: {str(exc)[:120]}"
                )
                out.failures.append(design_verify.Check("trace_error", "fail", text))
                continue
            if any(s[2] for s in states):
                text = (
                    "non-finite image-plane position or direction on an unclipped ray "
                    f"at {where}"
                    " (TIR or a missed surface)"
                )
                out.failures.append(
                    design_verify.Check("trace_nonfinite", "fail", text)
                )
            elif not any(s[0].any() for s in states):
                out.failures.append(
                    design_verify.Check(
                        "field_blocked", "fail", f"every ray is blocked at {where}"
                    )
                )
            elif abs(wl - primary) < 1e-12:
                out.vignetted[frac] = float(states[2][1].mean())
    return out


def _sample(name, aiming, scale=1.0, aperture=None, factors=None):
    """A sample with its field scaled and an aperture on the stop, a share of the
    beam that the sample needs there.
    """
    make = {"cooke": CookeTriplet, "reverse": ReverseTelephoto}[name]
    lens = _two_wavelengths(make())
    lens.ray_tracer.set_aiming(aiming)
    for field in lens.fields.fields:
        field.y *= scale
    if aperture is not None:
        stop = lens.surfaces.stop_index
        wavelengths = [float(w) for w in lens.wavelengths.get_wavelengths()]
        beam = _old_trace_all(lens, wavelengths, wavelengths[1]).radii[stop]
        lens.surfaces.surfaces[stop].aperture = RadialAperture(r_max=aperture * beam)
    if factors is not None:
        for field in lens.fields.fields[1:]:
            field.vx, field.vy = factors
    return lens


_SAMPLES = {
    "as_is": {},
    "field_1.6": {"scale": 1.6},
    "field_4": {"scale": 4.0},
    "aperture_0.8": {"aperture": 0.8},
    "aperture_0.05": {"aperture": 0.05},
    "vignetted": {"aperture": 0.8, "factors": (0.2, 0.3)},
}


@pytest.mark.usefixtures("numpy_entry")
@pytest.mark.parametrize("case", _SAMPLES)
@pytest.mark.parametrize("aiming", ["paraxial", "iterative"])
@pytest.mark.parametrize("name", ["cooke", "reverse"])
def test_grouped_traces_find_what_three_traces_find(name, aiming, case):
    """Mutations: the chief ray traced with the bundle under iterative aiming; the
    vignetted share taken over all rays, not those of the bundle; the points
    scaled by the vignetting factors before the trace.
    """
    lens = _sample(name, aiming, **_SAMPLES[case])
    wavelengths = [float(w) for w in lens.wavelengths.get_wavelengths()]
    want = _old_trace_all(lens, wavelengths, wavelengths[1])
    got = design_verify._trace_all(lens, wavelengths, wavelengths[1])
    assert got.failures == want.failures
    assert got.vignetted == want.vignetted
    assert got.radii == want.radii


@pytest.mark.usefixtures("numpy_entry")
@pytest.mark.parametrize("aiming", ["paraxial", "iterative"])
def test_a_polarized_lens_is_judged_as_by_three_traces(aiming):
    """Mutation: a polarized lens grouped."""
    want = _old_trace_all(_polarized(aiming), _WAVELENGTHS, _WAVELENGTHS[1])
    assert not want.failures and max(want.vignetted.values()) > 0.0
    got = design_verify._trace_all(_polarized(aiming), _WAVELENGTHS, _WAVELENGTHS[1])
    assert got.failures == want.failures
    assert got.vignetted == want.vignetted
    assert got.radii == want.radii


def _spoil(monkeypatch, lens, how):
    """Make every grouped trace of the lens wrong; give the calls made."""
    real = lens.trace_generic
    calls = []

    def trace_generic(*args, **kwargs):
        if np.size(kwargs["Px"]) <= _RING:
            return real(*args, **kwargs)
        calls.append(1)
        if how == "raises":
            raise ValueError("spoiled")
        if how == "raises_runtime":
            raise RuntimeError("spoiled")
        rays = real(*args, **kwargs)
        # a ray 100 mm high on the first surface, which no sound trace has
        lens.surfaces.surfaces[1].x[1] = 100.0
        assert np.max(np.abs(lens.surfaces.x[1])) == 100.0
        if how == "bad_ray":
            rays.x[0] = np.nan
            assert rays.i[0] > 0 and rays.i[1] > 0
        else:
            rays.i[:] = 0.0
        return rays

    monkeypatch.setattr(lens, "trace_generic", trace_generic)
    return calls


@pytest.mark.usefixtures("numpy_entry")
@pytest.mark.parametrize(
    "how", ["raises", "raises_runtime", "bad_ray", "all_clipped"]
)
@pytest.mark.parametrize("aiming", ["paraxial", "iterative"])
def test_a_grouped_trace_that_is_wrong_is_traced_again_in_three(
    monkeypatch, aiming, how
):
    """Mutations: each of the three triggers left out; ValueError alone caught."""
    want = _old_trace_all(_cooke(aiming), _WAVELENGTHS, _WAVELENGTHS[1])
    assert not want.failures and max(want.radii.values()) < 100.0
    lens = _cooke(aiming)
    calls = _spoil(monkeypatch, lens, how)
    got = design_verify._trace_all(lens, _WAVELENGTHS, _WAVELENGTHS[1])
    assert len(calls) == len(_FIELDS) * len(_WAVELENGTHS)
    assert got.failures == want.failures
    assert got.vignetted == want.vignetted
    assert got.radii == want.radii


def _spoil_first_chief(monkeypatch, lens, how):
    """Spoil the first one-ray trace of each field and wavelength, the chief ray's
    own trace; with ``"height"`` the grouped trace of ring and bundle fails too.
    """
    real = lens.trace_generic
    seen = set()

    def trace_generic(*args, **kwargs):
        size = np.size(kwargs["Px"])
        if how == "height" and size > _RING:
            raise ValueError("spoiled")
        rays = real(*args, **kwargs)
        key = (float(np.ravel(kwargs["Hy"])[0]), kwargs["wavelength"])
        if size == 1 and key not in seen:
            seen.add(key)
            if how == "height":
                assert rays.i[0] > 0
                lens.surfaces.surfaces[1].x[0] = 100.0
                assert np.max(np.abs(lens.surfaces.x[1])) == 100.0
            else:
                rays.x[0] = np.nan
                assert rays.i[0] > 0
        return rays

    monkeypatch.setattr(lens, "trace_generic", trace_generic)
    return seen


@pytest.mark.usefixtures("numpy_entry")
def test_the_chief_trace_of_a_failed_group_leaves_no_size(monkeypatch):
    """Mutations: ``out`` handed to _trace_grouped; the sizes merged without
    asking whether the states are there.
    """
    want = _old_trace_all(_cooke("iterative"), _WAVELENGTHS, _WAVELENGTHS[1])
    assert not want.failures and max(want.radii.values()) < 100.0
    lens = _cooke("iterative")
    seen = _spoil_first_chief(monkeypatch, lens, "height")
    got = design_verify._trace_all(lens, _WAVELENGTHS, _WAVELENGTHS[1])
    assert len(seen) == len(_FIELDS) * len(_WAVELENGTHS)
    assert got.failures == want.failures
    assert got.vignetted == want.vignetted
    assert got.radii == want.radii


@pytest.mark.usefixtures("numpy_entry")
def test_a_bad_chief_ray_alone_is_traced_again_in_three(monkeypatch):
    """Mutation: a bad ray asked for only in a group of several parts."""
    want = _old_trace_all(_cooke("iterative"), _WAVELENGTHS, _WAVELENGTHS[1])
    lens = _cooke("iterative")
    _spoil_first_chief(monkeypatch, lens, "bad_ray")
    counts = _traced(monkeypatch, lens)
    got = design_verify._trace_all(lens, _WAVELENGTHS, _WAVELENGTHS[1])
    each = [[1, *_THREE[0]], _THREE[1]]
    assert counts == {(frac, wl): each for frac in _FIELDS for wl in _WAVELENGTHS}
    assert got.failures == want.failures
    assert got.vignetted == want.vignetted
    assert got.radii == want.radii


def _obscured(aiming):
    """A Cooke whose stop blocks its own centre, where the chief ray goes."""
    lens = _cooke(aiming)
    stop = lens.surfaces.stop_index
    lens.surfaces.surfaces[stop].aperture = RadialAperture(r_max=1000.0, r_min=0.05)
    return lens


@pytest.mark.usefixtures("numpy_entry")
def test_a_blocked_chief_ray_alone_keeps_two_traces(monkeypatch):
    """Mutation: a group without a ray through sends a one-part group to three."""
    lens = _obscured("iterative")
    for frac in _FIELDS:
        chief = lens.trace_generic(
            Hx=0.0, Hy=frac, Px=0.0, Py=0.0, wavelength=_WAVELENGTHS[1]
        )
        assert float(np.ravel(chief.i)[0]) == 0.0
    want = _old_trace_all(_obscured("iterative"), _WAVELENGTHS, _WAVELENGTHS[1])
    assert not want.failures
    counts = _traced(monkeypatch, lens)
    got = design_verify._trace_all(lens, _WAVELENGTHS, _WAVELENGTHS[1])
    each = _GROUPED["iterative"]
    assert counts == {(frac, wl): each for frac in _FIELDS for wl in _WAVELENGTHS}
    assert got.failures == want.failures
    assert got.vignetted == want.vignetted
    assert got.radii == want.radii
