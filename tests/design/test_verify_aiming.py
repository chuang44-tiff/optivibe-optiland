"""Glass edges and air gaps are judged with the beam that fills the real stop.

The mutations these catch: the lens's own sizes used; the larger of both where the
second trace lost no ray; the real sizes alone where it lost one, through a
clipping aperture or an intensity that is not a number, at any part, color or
field; a surface without a real size dropped; a partial second trace merged, no
warning, a raise that reaches the caller, the long text kept; a lens that aims
already, has a failed trace or is out of scope traced again; only the glass edges
judged with the new sizes; ``at_least`` replacing the sizes, raising the own size
or put in the report; the lens itself aimed; the vignetted share taken from the
second trace; optimize or grade judging with the old sizes; an old sentence in the
texts.
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import math
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest
from optiland.optimization import OptimizationProblem
from optiland.physical_apertures import RadialAperture
from optiland.raytrace.real_ray_tracer import RealRayTracer
from optiland.samples.objectives import CookeTriplet, DoubleGauss, PetzvalLens

import optivibe_optiland.design.optimize as opt
import optivibe_optiland.design.verify as design_verify
from optivibe_optiland.design.criteria import Criteria, Criterion, SystemSpec
from optivibe_optiland.design.grade import grade
from optivibe_optiland.design.result import SystemReport
from optivibe_optiland.design.verify import verify_system
from optivibe_optiland.session import DesignSession

pytestmark = pytest.mark.usefixtures("numpy_entry")

CAUSES = (
    "Either the beam is blocked, misses a surface or is totally reflected in the "
    "real lens, or the aiming did not converge. "
)


def _warning(why, causes=CAUSES):
    return (
        "real_aiming: the beam that fills the stop could not be traced "
        f"({why}). {causes}The sizes here are those of the paraxial aiming, whose "
        "beam can be narrower. Tell the user."
    )


def _num(value):
    return float(np.ravel(np.asarray(value, float))[0])


def _sizes(lens, mode=None):
    """Semi-diameters traced by the test itself, on a lens it aims when asked."""
    lens = copy.deepcopy(lens)
    if mode is not None:
        lens.ray_tracer.set_aiming(mode)
    t = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    sizes: dict[int, float] = {}

    def take(rays):
        alive = np.ravel(rays.i) > 0
        x, y = np.asarray(lens.surfaces.x), np.asarray(lens.surfaces.y)
        for k in range(x.shape[0]):
            r = np.hypot(x[k], y[k])[alive]
            r = r[np.isfinite(r)]
            if r.size:
                sizes[k] = max(sizes.get(k, 0.0), float(r.max()))

    for wavelength in lens.wavelengths.get_wavelengths():
        for hy in (0.0, 0.7, 1.0):
            take(
                lens.trace_generic(
                    Hx=np.zeros_like(t),
                    Hy=np.full_like(t, hy),
                    Px=np.cos(t),
                    Py=np.sin(t),
                    wavelength=float(wavelength),
                )
            )
            take(lens.trace(0.0, hy, float(wavelength), 8, "hexapolar"))
    return sizes


def _cooke(thickness=None, gap=None):
    lens = CookeTriplet()
    if thickness is not None:
        lens.updater.set_thickness(thickness, 1)
    if gap is not None:
        lens.updater.set_thickness(gap, 2)
    return lens


def _check(report, name):
    (check,) = [c for c in report.checks if c.name == name]
    return check


def _failed(report):
    return [c.name for c in report.checks if c.verdict != "pass"]


def _edge(lens, height, k=1):
    """Thickness at ``height`` between surfaces ``k`` and ``k + 1``."""
    front, back = lens.surfaces[k], lens.surfaces[k + 1]
    return (
        _num(front.thickness)
        + _num(back.geometry.sag(0.0, height))
        - _num(front.geometry.sag(0.0, height))
    )


def _wide_glass(thickness=2.76):
    """A glass edge at which the paraxial beam is wider than the real one."""
    lens = DoubleGauss()
    lens.updater.set_thickness(thickness, 10)
    return lens


def _wide_gap():
    """An air space at which the paraxial beam is wider than the real one."""
    lens = DoubleGauss()
    lens.updater.set_radius(-25.0, 10)
    lens.updater.set_thickness(3.02, 9)
    return lens


def _loses_a_ray(lens):
    """Whether the robust aiming's trace of the marginal ring stops one of its rays."""
    aimed = copy.deepcopy(lens)
    aimed.ray_tracer.set_aiming("robust")
    t = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    for wavelength in aimed.wavelengths.get_wavelengths():
        for hy in (0.0, 0.7, 1.0):
            rays = aimed.trace_generic(
                Hx=np.zeros_like(t),
                Hy=np.full_like(t, hy),
                Px=np.cos(t),
                Py=np.sin(t),
                wavelength=float(wavelength),
            )
            if np.any(np.ravel(rays.i) == 0):
                return True
    return False


# --- a second trace that loses no ray: its sizes alone ------------------------


@pytest.mark.parametrize(
    "make, k, pick",
    [(_wide_glass, 10, max), (_wide_gap, 9, min)],
    ids=["glass", "gap"],
)
def test_a_wider_paraxial_beam_does_not_fail_what_the_real_one_passes(make, k, pick):
    lens = make()
    own, real = _sizes(lens), _sizes(lens, "robust")
    assert own[k] > real[k] and own[k + 1] > real[k + 1]
    assert _edge(lens, pick(own[k], own[k + 1]), k=k) < 0
    assert _edge(lens, pick(real[k], real[k + 1]), k=k) > 0
    assert not _loses_a_ray(lens)
    report = verify_system(lens)
    assert report.verdict == "pass", report.why
    assert report.semi_diameters[k] == pytest.approx(real[k])
    iterative = make()
    iterative.ray_tracer.set_aiming("iterative")
    assert verify_system(iterative).verdict == "pass"


def test_a_lens_with_vignetting_factors_loses_no_ray():
    lens = _wide_glass()
    lens.fields.fields[2].vy = 0.1
    own, real = _sizes(lens), _sizes(lens, "robust")
    assert own[6] > 1.005 * real[6]
    assert not _loses_a_ray(lens)
    report = verify_system(lens)
    assert dict(report.semi_diameters) == pytest.approx(real)


def test_the_sizes_are_those_of_the_second_trace_on_every_surface():
    lens = DoubleGauss()
    own, real = _sizes(lens), _sizes(lens, "robust")
    assert real[1] > 1.005 * own[1]
    assert own[6] > 1.02 * real[6]
    report = verify_system(lens)
    assert dict(report.semi_diameters) == pytest.approx(real)


def test_a_surface_the_second_trace_has_no_size_for_keeps_the_own(monkeypatch):
    lens = DoubleGauss()
    own, real = _sizes(lens), _sizes(lens, "robust")

    def second():
        traces = design_verify._Traces()
        traces.radii = {k: v for k, v in real.items() if k != 6}
        return traces

    _second(monkeypatch, second)
    report = verify_system(lens)
    assert dict(report.semi_diameters) == pytest.approx({**real, 6: own[6]})


# --- a second trace that loses a ray: the larger size per surface -------------


def _larger(own, real):
    return {k: max(own[k], real[k]) for k in own}


@pytest.mark.parametrize(
    "surface, radius, thickness, wider",
    [(1, 23.2, 2.76, 4), (6, 6.2, 2.505, None)],
    ids=["surface_1", "stop"],
)
def test_a_clipped_beam_does_not_loosen_the_verdict(surface, radius, thickness, wider):
    lens = _wide_glass(thickness)
    lens.surfaces[surface].aperture = RadialAperture(r_max=radius)
    own, real = _sizes(lens), _sizes(lens, "robust")
    assert _loses_a_ray(lens)
    larger = _larger(own, real)
    assert _edge(lens, max(larger[10], larger[11]), k=10) < 0
    assert _edge(lens, max(real[10], real[11]), k=10) > 0
    assert own[6] > 1.02 * real[6]
    assert wider is None or real[wider] > 1.005 * own[wider]
    report = verify_system(lens)
    assert _failed(report) == ["edge_thickness_s10"]
    assert dict(report.semi_diameters) == pytest.approx(larger)
    assert not any(w.startswith("real_aiming") for w in report.warnings)


@pytest.mark.parametrize("part", [0, 1, 2], ids=["chief", "ring", "bundle"])
def test_a_ray_without_a_finite_intensity_is_a_lost_ray(monkeypatch, part):
    """One ray at field 0.0 and a color that is not the primary."""
    lens = _wide_glass()
    color = float(lens.wavelengths.get_wavelengths()[0])
    assert color != float(lens.primary_wavelength)
    own, real = _sizes(lens), _sizes(lens, "robust")
    assert real[2] > 1.005 * own[2] and own[6] > 1.02 * real[6]
    bundles = design_verify._bundles
    poisoned = []

    def stand_in(traced, frac, wl):
        runs = list(bundles(traced, frac, wl))
        aimed = traced.ray_tracer.ray_aiming_config["mode"] == "robust"
        if aimed and frac == 0.0 and wl == color:
            run = runs[part]

            def bad():
                rays = run()
                rays.i[-1] = math.nan
                poisoned.append(part)
                return rays

            runs[part] = bad
        return tuple(runs)

    monkeypatch.setattr(design_verify, "_bundles", stand_in)
    report = verify_system(lens)
    assert poisoned == [part]
    assert _failed(report) == ["edge_thickness_s10"]
    assert dict(report.semi_diameters) == pytest.approx(_larger(own, real))
    assert not any(w.startswith("real_aiming") for w in report.warnings)


def test_a_trace_that_raises_has_lost_its_rays(monkeypatch):
    """Mutation: a raised trace leaves the beam complete."""
    lens = DoubleGauss()
    lens.ray_tracer.set_aiming("robust")
    colors = [float(w) for w in lens.wavelengths.get_wavelengths()]
    primary = float(lens.primary_wavelength)
    assert design_verify._trace_all(lens, colors, primary).complete
    bundles = design_verify._bundles
    raised = []

    def stand_in(traced, frac, wl):
        if frac == 0.0 and wl == colors[0]:

            def boom():
                raised.append(wl)
                raise RuntimeError("lost")

            return (boom,)
        return bundles(traced, frac, wl)

    monkeypatch.setattr(design_verify, "_bundles", stand_in)
    traces = design_verify._trace_all(lens, colors, primary)
    assert raised == [colors[0]]
    assert [c.name for c in traces.failures] == ["trace_error"]
    assert not traces.complete


# --- a real beam that is wider -------------------------------------------------


def test_an_edge_that_is_negative_in_the_real_beam_fails():
    lens = _cooke(1.76)
    own, real = _sizes(lens), _sizes(lens, "robust")
    height = max(own[1], own[2], real[1], real[2])
    assert _edge(lens, max(own[1], own[2])) > 0 > _edge(lens, height)
    report = verify_system(lens)
    assert report.verdict == "fail"
    assert _failed(report) == ["edge_thickness_s1"]
    assert f"at semi-diameter {height:.3f} mm" in report.why
    assert report.semi_diameters[1] == pytest.approx(max(own[1], real[1]))


def test_an_edge_that_is_positive_in_the_real_beam_passes():
    lens = _cooke(2.21)
    own, real = _sizes(lens), _sizes(lens, "robust")
    height = max(own[1], own[2], real[1], real[2])
    assert height > max(own[1], own[2])
    report = verify_system(lens)
    assert report.verdict == "pass", report.why
    why = _check(report, "edge_thickness_s1").why
    assert f"at semi-diameter {height:.3f} mm" in why


# --- a second trace that fails ------------------------------------------


def _second(monkeypatch, second):
    """The lens's own trace runs; ``second`` stands in for the one after it."""
    real = design_verify._trace_all
    calls = []

    def trace_all(lens, wavelengths, primary):
        calls.append(lens)
        if len(calls) == 1:
            return real(lens, wavelengths, primary)
        return second()

    monkeypatch.setattr(design_verify, "_trace_all", trace_all)
    return calls


def _today(monkeypatch, lens):
    """The report with a second trace that adds nothing."""
    with monkeypatch.context() as patch:
        _second(patch, design_verify._Traces)
        return verify_system(lens)


def _with_warning(report, text):
    return dataclasses.replace(report, warnings=(*report.warnings, text))


def test_a_failed_second_trace_gives_today_s_report_and_a_warning(monkeypatch):
    lens = _cooke(1.76)
    today = _today(monkeypatch, lens)
    assert today.verdict == "pass"
    assert today.semi_diameters[1] == pytest.approx(_sizes(lens)[1])

    def failed():
        traces = design_verify._Traces()
        traces.failures.append(design_verify.Check("trace_error", "fail", "lost it"))
        traces.failures.append(design_verify.Check("trace_error", "fail", "and this"))
        traces.radii = {k: 2 * v for k, v in today.semi_diameters.items()}
        return traces

    _second(monkeypatch, failed)
    assert verify_system(lens) == _with_warning(today, _warning("lost it"))


@pytest.mark.parametrize("where", ["set_aiming", "deepcopy"])
def test_a_lens_that_cannot_be_copied_or_aimed_is_judged_as_today(monkeypatch, where):
    lens = _cooke(1.76)
    today = _today(monkeypatch, lens)

    def broken(*args, **kwargs):
        raise RuntimeError("x" * 200)

    if where == "set_aiming":
        monkeypatch.setattr(RealRayTracer, "set_aiming", broken)
    else:
        monkeypatch.setattr(design_verify, "copy", SimpleNamespace(deepcopy=broken))
    text = _warning("RuntimeError: " + "x" * 120, causes="")
    assert verify_system(lens) == _with_warning(today, text)


def test_petzval_is_judged_as_today_and_says_why(monkeypatch):
    lens = PetzvalLens()
    today = _today(monkeypatch, lens)
    report = verify_system(lens)
    assert report.verdict == "pass", report.why
    assert report.semi_diameters[10] == pytest.approx(_sizes(lens)[10])
    why = (
        "non-finite image-plane position or direction on an unclipped ray at field "
        "1.0 at wavelength 0.486133 um (TIR or a missed surface)"
    )
    assert report == _with_warning(today, _warning(why))


def test_the_warning_is_the_last_of_the_report(monkeypatch):
    lens = _cooke()
    lens.surfaces[1].aperture = RadialAperture(r_max=7.0)

    def failed():
        traces = design_verify._Traces()
        traces.failures.append(design_verify.Check("trace_error", "fail", "lost it"))
        return traces

    _second(monkeypatch, failed)
    warnings = verify_system(lens).warnings
    assert any(w.startswith("vignetting:") for w in warnings)
    assert warnings[-1] == _warning("lost it")


def test_the_warning_is_after_the_one_on_the_stop_s_place(monkeypatch):
    lens = _cooke()
    lens.set_aperture("EPD", 4.0)  # the edges stay positive with the stop in front
    lens.surfaces.stop_index = 1

    def failed():
        traces = design_verify._Traces()
        traces.failures.append(design_verify.Check("trace_error", "fail", "lost it"))
        return traces

    _second(monkeypatch, failed)
    warnings = verify_system(lens).warnings
    assert any(w.startswith("stop_on_first_surface") for w in warnings)
    assert warnings[-1] == _warning("lost it")


# --- when there is no second trace -----------------------------------------


def _counted(monkeypatch):
    traced, copied = [], []
    real = design_verify._trace_all

    def trace_all(lens, wavelengths, primary):
        traced.append(lens)
        return real(lens, wavelengths, primary)

    def deepcopy(value):
        copied.append(value)
        return copy.deepcopy(value)

    monkeypatch.setattr(design_verify, "_trace_all", trace_all)
    monkeypatch.setattr(design_verify, "copy", SimpleNamespace(deepcopy=deepcopy))
    return traced, copied


@pytest.mark.parametrize("mode", ["iterative", "robust"])
def test_a_lens_that_aims_already_is_traced_once(monkeypatch, mode):
    lens = _cooke()
    lens.ray_tracer.set_aiming(mode)
    traced, copied = _counted(monkeypatch)
    report = verify_system(lens)
    assert len(traced) == 1 and copied == []
    assert not any(w.startswith("real_aiming") for w in report.warnings)


def test_a_lens_whose_own_trace_fails_is_traced_once(monkeypatch):
    lens = _cooke()
    lens.updater.set_radius(3.0, 2)
    traced, copied = _counted(monkeypatch)
    report = verify_system(lens)
    assert report.verdict == "fail"
    assert any(c.name.startswith("trace_") for c in report.checks)
    assert len(traced) == 1 and copied == []
    assert not any(w.startswith("real_aiming") for w in report.warnings)


def test_a_refused_lens_is_not_traced(monkeypatch):
    lens = _cooke()
    lens.set_aperture("objectNA", 0.1)
    traced, copied = _counted(monkeypatch)
    assert verify_system(lens).verdict == "refused"
    assert traced == [] and copied == []


# --- what is judged with the sizes --------------------------------------


def test_an_air_gap_that_closes_only_in_the_real_beam_fails():
    lens = _cooke(gap=0.585)
    own, real = _sizes(lens), _sizes(lens, "robust")
    heights = [max(own[k], real[k]) for k in (2, 3)]
    assert _edge(lens, min(own[2], own[3]), k=2) > 0
    assert _edge(lens, min(heights), k=2) < 0
    report = verify_system(lens)
    assert _failed(report) == ["edge_thickness_air_s2"]


@pytest.mark.parametrize("given", [5.0, 9.0, 10.0])
def test_the_larger_of_the_real_size_and_at_least_is_judged(given):
    """The real beam is the wider one here, so the own size is never judged."""
    lens = _cooke()
    own, real = _sizes(lens), _sizes(lens, "robust")
    assert own[1] < 9.0 < real[1] < 10.0
    plain = verify_system(lens)
    report = verify_system(lens, at_least={1: given})
    height = max(real[1], given)
    why = _check(report, "edge_thickness_s1").why
    assert f"at semi-diameter {height:.3f} mm" in why
    assert report.semi_diameters == plain.semi_diameters


@pytest.mark.parametrize("given", [17.0, 17.3], ids=["under_both", "between"])
def test_at_least_raises_the_real_size_and_not_the_own(given):
    lens = _wide_glass()
    own, real = _sizes(lens), _sizes(lens, "robust")
    top = max(real[10], real[11])
    assert 17.0 < real[10] < 17.3 < own[10] and top < 17.3
    report = verify_system(lens, at_least={10: given})
    why = _check(report, "edge_thickness_s10").why
    assert f"at semi-diameter {max(given, top):.3f} mm" in why


# --- the lens and the share are left alone ------------------------------


def test_the_lens_is_left_as_it_was():
    lens = _cooke()
    before, mode = lens.to_dict(), dict(lens.ray_tracer.ray_aiming_config)
    verify_system(lens)
    assert lens.to_dict() == before
    assert lens.ray_tracer.ray_aiming_config == mode


def test_the_vignetted_share_is_that_of_the_lens_s_own_beam():
    lens = _cooke()
    own, real = _sizes(lens), _sizes(lens, "robust")
    lens.surfaces[1].aperture = RadialAperture(r_max=(own[1] + real[1]) / 2)
    aimed = copy.deepcopy(lens)
    aimed.ray_tracer.set_aiming("robust")
    assert verify_system(aimed).vignetted_fraction[1.0] > 0
    report = verify_system(lens)
    assert set(report.vignetted_fraction.values()) == {0.0}
    assert not any(w.startswith(("vignetting", "real_aiming")) for w in report.warnings)


# --- optimize, grade and the texts ---------------------------------------------------


def test_optimize_does_not_keep_an_edge_that_is_negative(monkeypatch):
    lens = _cooke(2.21)
    assert verify_system(lens).verdict == "pass"
    target = _num(_cooke(1.76).paraxial.f2())
    problem = OptimizationProblem()
    problem.add_variable(lens, "thickness", surface_number=1)
    problem.add_operand(
        operand_type="f2", target=target, weight=1.0, input_data={"optic": lens}
    )

    def stand_in(problem, method, **kwargs):
        lens.updater.set_thickness(1.76, 1)
        return SimpleNamespace(nit=1, message="stub", success=True)

    monkeypatch.setattr(opt, "minimize", stand_in)
    outcome = opt.optimize_and_verify(problem, lens, "dls")
    assert outcome.merit_after < outcome.merit_before
    assert outcome.verdict == "fail"
    # ``why`` quotes the check's sentence, which names the surfaces of s1
    assert "edge thickness -" in outcome.why and "surfaces 1-2" in outcome.why
    assert _num(lens.surfaces[1].thickness) == pytest.approx(2.21)


def test_optimize_keeps_an_edge_that_is_positive_in_the_real_beam(monkeypatch):
    lens = DoubleGauss()
    assert verify_system(lens).verdict == "pass"
    target = _num(_wide_glass().paraxial.f2())
    problem = OptimizationProblem()
    problem.add_variable(lens, "thickness", surface_number=10)
    problem.add_operand(
        operand_type="f2", target=target, weight=1.0, input_data={"optic": lens}
    )

    def stand_in(problem, method, **kwargs):
        lens.updater.set_thickness(2.76, 10)
        return SimpleNamespace(nit=1, message="stub", success=True)

    monkeypatch.setattr(opt, "minimize", stand_in)
    outcome = opt.optimize_and_verify(problem, lens, "dls")
    assert outcome.merit_after < outcome.merit_before
    assert outcome.verdict == "pass", outcome.why
    assert _num(lens.surfaces[10].thickness) == pytest.approx(2.76)


@pytest.mark.parametrize(
    "described, sentence",
    [
        (
            verify_system,
            "a lens with paraxial ray aiming is traced a second time on a copy with "
            "robust aiming, and when no ray of it is lost, the sizes are those of "
            "that trace, also where the paraxial beam is wider; when an aperture or "
            "a surface stops some of its rays, each surface has the larger of its "
            "two sizes. When that trace fails,",
        ),
        (
            SystemReport,
            "those of the robust ray aiming when it loses no ray, else per surface "
            "the larger of it and the paraxial",
        ),
        (
            DesignSession.verify_lens,
            "a lens with paraxial ray aiming is traced a second time with robust "
            "aiming, and the sizes are of that trace alone when none of its rays is "
            "lost, else the larger of both.",
        ),
    ],
    ids=["verify_system", "SystemReport", "verify_lens"],
)
def test_the_texts_say_which_beam_gives_the_sizes(described, sentence):
    said = " ".join(inspect.getdoc(described).split())
    assert sentence in said
    assert "each surface has the larger size" not in said
    assert "the larger of the paraxial" not in said


def test_grade_stops_at_the_edge_that_is_negative():
    lens = _cooke(1.76)
    system = SystemSpec(
        aperture_type="EPD",
        aperture_value=10.0,
        aperture_rel_tol=0.02,
        field_type="angle",
        field_max_deg=20.0,
        field_rel_tol=0.005,
        wavelengths_um=(0.48, 0.55, 0.65),
        primary_wavelength_um=0.55,
        wavelength_weights=(1.0, 1.0, 1.0),
    )
    row = Criterion(
        id="efl",
        metric="efl_mm",
        klass="required",
        field_fraction=None,
        sample=MappingProxyType({}),
        comparator="ge",
        threshold=1.0,
        sources=(),
        note="",
    )
    result = grade(lens, Criteria("t", system, (row,), None))
    assert _failed(result.system) == ["edge_thickness_s1"]
    assert [r.verdict for r in result.rows] == ["refused"]
    assert math.isfinite(result.system.semi_diameters[1])
