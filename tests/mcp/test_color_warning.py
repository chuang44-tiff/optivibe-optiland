"""optimize says when a kept run made the lateral color grow.

The mutations these catch: ``before`` and ``after`` swapped, or ``after`` given in Airy
radii; a warning on a run that kept the color; either limit moved, ``or`` for ``and``, a
division by ``before``, the finite check or the ``abs`` of the F-number dropped, and the
start lens's F-number read; a reading on a run that is not kept, on a dry run, on a
refusal, in a step of a ramp, or not once at a ramp's end; a reading on another lens or
before the kept lens is finished; an exception that reaches the caller; a result that
depends on the readings; and, in the helper, the larger of the two axes or their sum for
the distance, the box of all colors or neighbors for the pairs, a lost ray skipped, a
field left out for its weight, a color of weight 0 traced and x fields ignored. Every
result passes ``json.dumps(..., allow_nan=False)``.

The ramp's own warning: read from another lens or with the start's F-number, put before
the steps' warnings or after ``focal_length``, only for a ramp that reached its target,
read when no step was kept or on a folded lens, and None put among the warnings.
"""

from __future__ import annotations

import itertools
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

import optiland.backend as be

pytest.importorskip("mcp")

from optiland import operand_registry  # noqa: E402
from optiland.optic import Optic  # noqa: E402
from optiland.optimization import OptimizationProblem  # noqa: E402
from optiland.paraxial import Paraxial  # noqa: E402
from optiland.physical_apertures import RadialAperture  # noqa: E402
from optiland.samples.objectives import CookeTriplet, ReverseTelephoto  # noqa: E402

import optivibe_optiland.design.optimize as opt  # noqa: E402
import optivibe_optiland.session as ses  # noqa: E402
from optivibe_optiland.design.metrics import chief_ray_color_spread  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

ONE_RADIUS = [{"type": "radius", "surface": 1}]
SPOT = {"kind": "spot", "rings": 2}


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _num(value):
    return float(np.ravel(be.to_numpy(value))[0])


def _shape(lens):
    return json.dumps(lens.to_dict(), sort_keys=True, default=str)


def _load(session, sample):
    handle = session.load_lens(sample=sample)["handle"]
    return handle, session._get(handle)


def _variables(lens):
    """Every curved surface's curvature and the last gap."""
    last = len(lens.surfaces) - 2
    curved = [
        {"type": "reciprocal_radius", "surface": k}
        for k in range(1, last + 1)
        if math.isfinite(_num(lens.surfaces[k].geometry.radius))
    ]
    return [*curved, {"type": "thickness", "surface": last}]


def _wavefront_rows(lens):
    """One wavefront per color and field, without its tilt: blind to lateral color.

    The same sum of squares, up to a constant factor, as Optiland's "wavefront"
    default merit, without the lateral color rows the tool adds beside that one.
    """
    return [
        {
            "name": "rms_wavefront",
            "Hx": 0.0,
            "Hy": hy,
            "wavelength": float(w),
            "num_rays": 3,
            "distribution": "gaussian_quad",
            "remove_tilt": True,
            "target": 0.0,
            # beside an f2 row of 3: the ratio is 10 to 1
            "weight": 0.3,
        }
        for hy in (0.0, 0.7, 1.0)
        for w in lens.wavelengths.get_wavelengths()
    ]


def _per_color(session, sample, *, lateral=False):
    """A real run on one wavefront per color, which does not see lateral color."""
    handle, lens = _load(session, sample)
    rows = [{"name": "f2", "target": _num(lens.paraxial.f2()), "weight": 3}]
    rows += _wavefront_rows(lens)
    if lateral:
        rows += [
            {
                "name": "lateral_color",
                "Hx": 0.0,
                "Hy": hy,
                "wavelength": float(w),
                "target": 0.0,
                "weight": 30,
            }
            for hy in (0.7, 1.0)
            for w in lens.wavelengths.get_wavelengths()
            if float(w) != float(lens.primary_wavelength)
        ]
    result = session.optimize(
        handle,
        _variables(lens),
        rows,
        maxiter=200,
        max_seconds=300,
    )
    json.dumps(result, allow_nan=False)
    assert result["verdict"] == "pass", result["why"]
    return handle, lens, result


def _spread(lens):
    """The same number from Optiland's intercept operands, in um."""

    def height(axis, hx, hy, wavelength):
        operand = operand_registry.get(f"real_{axis}_intercept")
        return _num(
            operand(
                optic=lens,
                surface_number=-1,
                Hx=hx,
                Hy=hy,
                Px=0.0,
                Py=0.0,
                wavelength=wavelength,
            )
        )

    worst = 0.0
    for hx, hy in lens.fields.get_field_coords():
        points = [
            (height("x", hx, hy, w), height("y", hx, hy, w))
            for w in lens.wavelengths.get_wavelengths()
        ]
        for a, b in itertools.combinations(points, 2):
            worst = max(worst, math.hypot(a[0] - b[0], a[1] - b[1]))
    return 1000.0 * worst


def _airy(lens, fno=None):
    fno = _num(lens.paraxial.FNO()) if fno is None else fno
    return 1.22 * float(lens.primary_wavelength) * abs(fno)


def _color_warnings(result):
    return [w for w in result["warnings"] if w.startswith("lateral_color:")]


def _fake_readings(monkeypatch, *values):
    """Hand out the readings in the order asked; list the lenses asked about."""
    seen = []

    def read(lens):
        value = values[len(seen)] if len(seen) < len(values) else 0.0
        seen.append(lens)
        return value

    monkeypatch.setattr(ses, "chief_ray_color_spread", read)
    return seen


def _cheap(session, handle, **extra):
    result = session.optimize(
        handle, ONE_RADIUS, default_merit=SPOT, maxiter=5, floors=None, **extra
    )
    json.dumps(result, allow_nan=False)
    return result


# --- a real run --------------------------------------------------------------


def test_a_grown_lateral_color_is_the_last_warning(session):
    start = ReverseTelephoto()
    start.ray_tracer.set_aiming("robust")  # as load_lens gives it
    handle, _, result = _per_color(session, "ReverseTelephoto")
    kept = session._get(handle)
    before, after = _spread(start), _spread(kept)
    growth = after - before
    assert growth > 0.5 * _airy(kept)
    assert result["warnings"][-1] == (
        "lateral_color: the largest color spread of the chief ray grew from "
        f"{before:.3g} to {after:.3g} um, by {growth / _airy(kept):.2g} Airy "
        "radii. To hold it, add lateral_color or rms_wavefront_all rows to the "
        "merit. Tell the user."
    )
    assert len(_color_warnings(result)) == 1


def test_rows_that_hold_the_color_give_no_warning(session):
    handle, _, result = _per_color(session, "ReverseTelephoto", lateral=True)
    assert _spread(session._get(handle)) < _spread(ReverseTelephoto())
    assert _color_warnings(result) == []


# --- the limits, on faked readings -------------------------------------------


def _faked(session, monkeypatch, before, growth_in_airy=None, *, after=None, fno=2.0):
    handle, lens = _load(session, "CookeTriplet")
    if after is None:
        after = before + growth_in_airy * _airy(lens, 2.0)
    monkeypatch.setattr(Paraxial, "FNO", lambda self: be.array(fno))
    seen = _fake_readings(monkeypatch, before, after)
    result = _cheap(session, handle)
    assert result["verdict"] == "pass", result["why"]
    assert len(seen) == 2
    return _color_warnings(result)


@pytest.mark.parametrize(("growth", "warned"), [(0.24, False), (0.26, True)])
def test_the_growth_must_pass_a_quarter_of_an_airy_radius(
    session, monkeypatch, growth, warned
):
    assert bool(_faked(session, monkeypatch, 0.1, growth)) is warned


@pytest.mark.parametrize(("after", "warned"), [(109.0, False), (111.0, True)])
def test_the_growth_must_pass_a_tenth_of_the_start(
    session, monkeypatch, after, warned
):
    assert bool(_faked(session, monkeypatch, 100.0, after=after)) is warned


def test_a_start_without_color_warns(session, monkeypatch):
    (warning,) = _faked(session, monkeypatch, 0.0, 1.0)
    assert "grew from 0 to 1.34 um, by 1 Airy radii." in warning


def test_a_negative_f_number_counts_by_its_size(session, monkeypatch):
    assert _faked(session, monkeypatch, 0.1, 0.26, fno=-2.0)


@pytest.mark.parametrize("fno", [math.inf, 0.0, math.nan])
def test_no_airy_radius_no_warning(session, monkeypatch, fno):
    assert _faked(session, monkeypatch, 0.1, 100.0, fno=fno) == []


@pytest.mark.parametrize(
    ("before", "after"), [(0.1, math.inf), (math.nan, 100.0), (0.1, math.nan)]
)
def test_a_reading_that_is_not_finite_gives_no_warning(
    session, monkeypatch, before, after
):
    assert _faked(session, monkeypatch, before, after=after) == []


@pytest.mark.parametrize(("before", "after"), [(None, 100.0), (0.1, None)])
def test_a_reading_of_none_gives_no_warning(session, monkeypatch, before, after):
    handle, _ = _load(session, "CookeTriplet")
    seen = _fake_readings(monkeypatch, before, after)
    assert _color_warnings(_cheap(session, handle)) == []
    assert len(seen) == 2


@pytest.mark.parametrize(
    ("start_fno", "growth", "warned"), [(100.0, 0.26, True), (0.02, 0.24, False)]
)
def test_the_airy_radius_is_the_kept_lens_s(
    session, monkeypatch, start_fno, growth, warned
):
    handle, original = _load(session, "CookeTriplet")
    after = 0.001 + growth * _airy(original, 2.0)
    monkeypatch.setattr(
        Paraxial,
        "FNO",
        lambda self: be.array(start_fno if self.optic is original else 2.0),
    )
    _fake_readings(monkeypatch, 0.001, after)
    assert bool(_color_warnings(_cheap(session, handle))) is warned


# --- real runs that keep their color -----------------------------------------


@pytest.mark.parametrize("sample", ["CookeTriplet", "Telephoto", "TessarLens"])
def test_a_run_that_keeps_its_color_says_nothing(session, monkeypatch, sample):
    seen = []
    real = ses.chief_ray_color_spread

    def read(lens):
        seen.append(real(lens))
        return seen[-1]

    monkeypatch.setattr(ses, "chief_ray_color_spread", read)
    # The rows the threshold was measured with: one wavefront per color and field,
    # without its tilt, and no floors.
    handle, lens = _load(session, sample)
    rows = _wavefront_rows(lens)
    rows.append({"name": "f2", "target": _num(lens.paraxial.f2()), "weight": 3})
    result = session.optimize(
        handle, _variables(lens), rows, floors=None, maxiter=200, max_seconds=300
    )
    json.dumps(result, allow_nan=False)
    assert result["verdict"] == "pass", result["why"]
    assert len(seen) == 2
    assert all(value > 0.0 for value in seen)
    assert _color_warnings(result) == []


# --- when the lens is read ---------------------------------------------------


def test_a_run_that_is_not_kept_reads_nothing(session, monkeypatch):
    handle, _ = _load(session, "CookeTriplet")
    seen = _fake_readings(monkeypatch, 0.0, 100.0)
    real = OptimizationProblem.sum_squared
    worse = {"now": False}

    def sum_squared(self):
        return be.array(1e6) if worse["now"] else real(self)

    def worsen(problem, method, **kwargs):
        worse["now"] = True
        return SimpleNamespace(nit=1, message="stub", success=True)

    monkeypatch.setattr(OptimizationProblem, "sum_squared", sum_squared)
    monkeypatch.setattr(opt, "minimize", worsen)
    result = _cheap(session, handle)
    assert result["restored"] is True
    assert seen == []
    assert _color_warnings(result) == []


def test_a_dry_run_reads_nothing(session, monkeypatch):
    handle, _ = _load(session, "CookeTriplet")
    seen = _fake_readings(monkeypatch, 0.0, 100.0)
    assert _cheap(session, handle, dry_run=True)["ready"] is True
    assert seen == []


def test_a_refusal_after_the_optimizer_reads_nothing(session, monkeypatch):
    handle, original = _load(session, "CookeTriplet")
    seen = _fake_readings(monkeypatch, 0.0, 100.0)

    def broken(lens):
        raise RuntimeError("no read-back")

    monkeypatch.setattr(ses, "_state", broken)
    with pytest.raises(ValueError, match=r"^\[optic_refused\] .*read back"):
        _cheap(session, handle)
    assert seen == []
    assert session._get(handle) is original


def test_a_ramp_reads_once_at_its_end(session, monkeypatch):
    handle, lens = _load(session, "CookeTriplet")
    seen = _fake_readings(monkeypatch, *[0.0, 100.0] * 8)
    result = session.ramp_aperture(
        handle,
        _num(lens.aperture.value) * 1.1,
        ONE_RADIUS,
        default_merit=SPOT,
        maxiter=5,
        floors=None,
        max_seconds=300,
    )
    json.dumps(result, allow_nan=False)
    assert result["reached_target"] is True, result["steps"]
    assert [s["outcome"] for s in result["steps"]].count("accepted") >= 2
    kept = session._get(handle)
    assert seen == [lens, kept]
    assert _color_warnings(result) == [_color_text(kept, 0.0, 100.0)]
    # and the next call of its own reads again
    assert _color_warnings(_cheap(session, handle))
    assert len(seen) == 4


def test_a_kept_run_reads_the_start_and_the_lens_it_stores(session, monkeypatch):
    handle, original = _load(session, "CookeTriplet")
    session.set_surface(handle, 1, radius=22.01359 * 1.15)
    original = session._get(handle)
    seen = []

    def heights(lens):
        # not in to_dict, so they are recorded on their own
        return [_num(s.semi_aperture) for s in list(lens.surfaces)[1:-1]]

    def read(lens):
        seen.append((lens, _shape(lens), heights(lens)))
        return 1.0

    monkeypatch.setattr(ses, "chief_ray_color_spread", read)
    # edge floors: the beam heights are refreshed after the run
    result = session.optimize(handle, ONE_RADIUS, default_merit=SPOT, maxiter=50)
    json.dumps(result, allow_nan=False)
    assert result["verdict"] == "pass", result["why"]
    stored = session._get(handle)
    assert [lens for lens, _, _ in seen] == [original, stored]
    assert stored is not original
    assert seen[1][1:] == (_shape(stored), heights(stored))


# --- the readings change nothing ---------------------------------------------


def _outcome(session, handle, result):
    """Everything a call gave and left, without what may differ."""
    rest = {k: v for k, v in result.items() if k not in ("run_time_s", "handle")}
    # each kept run has a file of its own number; whether one was written stays
    if rest.get("trail"):
        rest["trail"] = "saved"
    return rest, _shape(session._get(handle))


def test_a_reading_that_raises_changes_nothing(session, monkeypatch):
    def broken(lens):
        raise RuntimeError("no reading")

    monkeypatch.setattr(ses, "chief_ray_color_spread", lambda lens: None)
    handle, _ = _load(session, "CookeTriplet")
    plain = _outcome(session, handle, _cheap(session, handle))
    monkeypatch.setattr(ses, "chief_ray_color_spread", broken)
    handle, _ = _load(session, "CookeTriplet")
    assert _outcome(session, handle, _cheap(session, handle)) == plain


def test_only_the_warning_depends_on_the_readings(session, monkeypatch):
    handle, _, warned = _per_color(session, "ReverseTelephoto")
    with_it = _outcome(session, handle, warned)
    monkeypatch.setattr(ses, "chief_ray_color_spread", lambda lens: None)
    handle, _, silent = _per_color(session, "ReverseTelephoto")
    without = _outcome(session, handle, silent)
    assert with_it[0]["warnings"][:-1] == without[0].pop("warnings")
    assert with_it[0].pop("warnings")[-1].startswith("lateral_color:")
    assert with_it == without


def test_an_f_number_that_raises_after_the_store_changes_nothing(
    session, monkeypatch
):
    def raising(self):
        raise RuntimeError("no F-number")

    def read(lens):
        seen.append(lens)
        if len(seen) == 2:  # the kept lens is stored; the F-number comes next
            monkeypatch.setattr(Paraxial, "FNO", raising)
        return 1.0

    monkeypatch.setattr(ses, "chief_ray_color_spread", lambda lens: None)
    handle, _ = _load(session, "CookeTriplet")
    plain = _outcome(session, handle, _cheap(session, handle))
    seen = []
    monkeypatch.setattr(ses, "chief_ray_color_spread", read)
    handle, _ = _load(session, "CookeTriplet")
    assert _outcome(session, handle, _cheap(session, handle)) == plain
    assert len(seen) == 2


def test_a_spread_that_shrinks_says_nothing(session, monkeypatch):
    assert _faked(session, monkeypatch, 100.0, after=1.0, fno=0.01) == []


def test_a_start_of_minus_infinity_says_nothing(session, monkeypatch):
    assert _faked(session, monkeypatch, -math.inf, after=100.0) == []


def test_a_growth_of_a_quarter_airy_radius_exactly_says_nothing(
    session, monkeypatch
):
    # 0 before and a factor of 0.25: both sides are exact in floating point
    assert _faked(session, monkeypatch, 0.0, 0.25) == []


def test_a_growth_of_a_tenth_of_the_start_exactly_says_nothing(
    session, monkeypatch
):
    assert 110.0 - 100.0 == 0.10 * 100.0
    assert _faked(session, monkeypatch, 100.0, after=110.0, fno=0.01) == []


def test_a_flat_conic_is_cleared_before_the_reading(session, monkeypatch):
    handle, lens = _load(session, "CookeTriplet")
    lens.updater.set_conic(0.5, 6)
    seen = []

    def read(optic):
        seen.append(optic.surfaces[6].geometry.k)
        return 0.0

    def flatten(problem, method, **kwargs):
        problem.variables[0].optic.updater.set_radius(math.inf, 6)
        return SimpleNamespace(nit=1, message="stub", success=True)

    monkeypatch.setattr(ses, "chief_ray_color_spread", read)
    monkeypatch.setattr(OptimizationProblem, "sum_squared", lambda self: be.array(1.0))
    monkeypatch.setattr(opt, "minimize", flatten)
    result = session.optimize(
        handle,
        [{"type": "reciprocal_radius", "surface": 6}],
        default_merit=SPOT,
        floors=None,
    )
    json.dumps(result, allow_nan=False)
    assert result["verdict"] == "pass", result["why"]
    assert seen == [0.5, 0.0]


# --- the helper --------------------------------------------------------------


def _one_field(y, x=0.0, weight=1.0, *, keep=False):
    lens = CookeTriplet()
    if not keep:
        lens.fields.fields.clear()
    lens.fields.add(y=y, x=x, weight=weight)
    return lens


def _fake_trace(monkeypatch, lens, points):
    """Land the chief ray of wavelength number i at ``points[i]``; list them."""
    wavelengths = [float(w) for w in lens.wavelengths.get_wavelengths()]
    traced = []

    def trace(hx, hy, px, py, wavelength):
        i = wavelengths.index(wavelength)
        traced.append(i)
        x, y = points[i]
        return SimpleNamespace(
            x=np.array([x]), y=np.array([y]), i=np.array([1.0])
        )

    monkeypatch.setattr(lens, "trace_generic", trace)
    return traced


def test_the_helper_is_the_largest_distance_between_two_colors():
    lens = _one_field(14.0, x=14.0)
    ((hx, hy),) = lens.fields.get_field_coords()
    assert hx == pytest.approx(hy)
    assert chief_ray_color_spread(lens) == pytest.approx(_spread(lens), rel=1e-9)


@pytest.mark.parametrize("sample", [CookeTriplet, ReverseTelephoto])
def test_the_helper_covers_every_field(sample):
    lens = sample()
    assert chief_ray_color_spread(lens) == pytest.approx(_spread(lens), rel=1e-9)


def test_the_helper_sees_fields_on_x():
    lens = _one_field(0.0, x=14.0)
    assert _spread(lens) > 0.1
    assert chief_ray_color_spread(lens) == pytest.approx(_spread(lens), rel=1e-9)


def test_the_helper_takes_the_pairs_of_three_colors(monkeypatch):
    lens = _one_field(14.0)
    # the largest distance is between the first and the third color
    _fake_trace(monkeypatch, lens, [(4.0, 1.0), (0.0, 0.0), (1.0, 4.0)])
    assert chief_ray_color_spread(lens) == pytest.approx(1000.0 * math.sqrt(18.0))


def test_the_largest_pair_need_not_hold_the_first_color(monkeypatch):
    lens = _one_field(14.0)
    _fake_trace(monkeypatch, lens, [(0.0, 0.0), (3.0, 0.0), (-3.0, 0.0)])
    assert chief_ray_color_spread(lens) == pytest.approx(6000.0)


@pytest.mark.parametrize(
    ("name", "value"), [("x", math.nan), ("y", math.nan), ("i", math.inf)]
)
def test_one_value_that_is_not_finite_gives_none(monkeypatch, name, value):
    lens = _one_field(14.0)

    def trace(hx, hy, px, py, wavelength):
        ray = {"x": 0.0, "y": 0.0, "i": 1.0}
        if wavelength == lens.wavelengths.wavelengths[1].value:
            ray[name] = value
        return SimpleNamespace(**{key: np.array([v]) for key, v in ray.items()})

    monkeypatch.setattr(lens, "trace_generic", trace)
    assert chief_ray_color_spread(lens) is None


@pytest.mark.parametrize("weight", [1.0, 0.0])
def test_a_missed_chief_ray_gives_none(weight):
    lens = _one_field(80.0, weight=weight, keep=True)
    ray = lens.trace_generic(0.0, 1.0, 0.0, 0.0, 0.55)
    assert not math.isfinite(_num(ray.y))
    assert chief_ray_color_spread(lens) is None


@pytest.mark.parametrize("weight", [1.0, 0.0])
def test_a_clipped_chief_ray_gives_none(weight):
    lens = _one_field(20.0, weight=weight, keep=True)
    # only the chief ray of the widest field passes this far out on surface 1
    heights = []
    for hy in (0.7, 1.0):
        lens.trace_generic(0.0, hy, 0.0, 0.0, 0.55)
        heights.append(abs(_num(lens.surfaces[1].y)))
    lens.surfaces[1].aperture = RadialAperture(r_max=sum(heights) / 2)
    ray = lens.trace_generic(0.0, 1.0, 0.0, 0.0, 0.55)
    assert math.isfinite(_num(ray.y))
    assert _num(ray.i) == 0.0
    assert chief_ray_color_spread(lens) is None


def test_a_color_of_weight_0_is_not_traced(monkeypatch):
    lens = CookeTriplet()
    lens.wavelengths.wavelengths[1].weight = 0.0
    traced = _fake_trace(
        monkeypatch, lens, [(0.0, 0.0), (math.nan, math.nan), (0.0, 0.002)]
    )
    assert chief_ray_color_spread(lens) == pytest.approx(2.0)
    assert set(traced) == {0, 2}


def test_one_active_color_gives_none():
    lens = CookeTriplet()
    for wavelength in lens.wavelengths.wavelengths[1:]:
        wavelength.weight = 0.0
    assert chief_ray_color_spread(lens) is None


def test_a_lens_without_fields_gives_none():
    lens = CookeTriplet()
    lens.fields.fields.clear()
    assert chief_ray_color_spread(lens) is None


# --- a ramp says it once, at its end ------------------------------------


def _color_text(lens, before, after):
    """The warning for a growth on the kept ``lens``."""
    return (
        "lateral_color: the largest color spread of the chief ray grew from "
        f"{before:.3g} to {after:.3g} um, by "
        f"{(after - before) / _airy(lens):.2g} Airy radii. To hold it, add "
        "lateral_color or rms_wavefront_all rows to the merit. Tell the user."
    )


def test_a_ramp_says_the_color_grew_from_its_start_to_what_it_keeps(session):
    handle, start = _load(session, "CookeTriplet")
    epd = _num(start.aperture.value)
    row = {"name": "f2", "target": _num(start.paraxial.f2()), "weight": 3}
    result = session.ramp_aperture(
        handle,
        1.5 * epd,
        _variables(start),
        [row, *_wavefront_rows(start)],
        step=0.25 * epd,
        maxiter=200,
        max_seconds=300,
    )
    json.dumps(result, allow_nan=False)
    assert [s["outcome"] for s in result["steps"]] == ["accepted", "accepted"]
    kept = session._get(handle)
    before, after = _spread(start), _spread(kept)
    assert after - before > 0.5 * _airy(kept)
    assert abs(_num(kept.paraxial.FNO()) / _num(start.paraxial.FNO()) - 1) > 0.2
    assert _color_warnings(result) == [_color_text(kept, before, after)]
    assert result["warnings"][-1] == _color_text(kept, before, after)


def test_a_ramp_s_color_warning_stands_between_the_steps_and_the_focal_length(
    session, monkeypatch
):
    handle, lens = _load(session, "CookeTriplet")
    _fake_readings(monkeypatch, 0.0, 100.0)
    monkeypatch.setattr(ses, "_focal_length_warning", lambda *a: "focal_length: x")
    result = session.ramp_aperture(
        handle,
        _num(lens.aperture.value) * 1.1,
        ONE_RADIUS,
        default_merit=SPOT,
        maxiter=5,
        floors=None,
        max_seconds=300,
    )
    json.dumps(result, allow_nan=False)
    steps, color, focal = (
        result["warnings"][:-2],
        result["warnings"][-2],
        result["warnings"][-1],
    )
    assert steps
    assert not any(w.startswith(("lateral_color:", "focal_length:")) for w in steps)
    assert color.startswith("lateral_color:")
    assert focal == "focal_length: x"


def _stand_in(monkeypatch, verdict, after_step=lambda: None):
    """An optimize that passes, fails or refuses as ``verdict`` says."""

    def optimize(self, **kwargs):
        if kwargs.get("dry_run"):
            return {"ready": True, "warnings": [], "gates": [], "failing_gate": None}
        lens = self._lenses[kwargs["handle"]]
        passed, refused = verdict(_num(lens.aperture.value))
        if refused:
            raise ValueError("[optic_refused] stub")
        if passed:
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


def _stand_in_ramp(session, handle):
    result = session.ramp_aperture(handle, 15.0, ONE_RADIUS, step=2.5, min_step=1.3)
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
def test_a_ramp_that_stops_short_still_says_the_color_grew(
    session, monkeypatch, end, stop_reason, outcomes
):
    handle, _ = _load(session, "CookeTriplet")
    tokens = []
    real = ses._new_cancel_token

    def token():
        tokens.append(real())
        return tokens[-1]

    monkeypatch.setattr(ses, "_new_cancel_token", token)
    _stand_in(
        monkeypatch,
        lambda value: (value == 12.5, end == "refused" and value != 12.5),
        after_step=lambda: end == "cancelled" and tokens[-1].cancel(),
    )
    seen = _fake_readings(monkeypatch, 0.0, 100.0)
    result = _stand_in_ramp(session, handle)
    assert result["stop_reason"] == stop_reason
    assert [s["outcome"] for s in result["steps"]] == outcomes
    kept = session._get(handle)
    assert len(seen) == 2
    assert result["warnings"] == ["a", _color_text(kept, 0.0, 100.0)]


def test_a_ramp_that_keeps_no_step_reads_no_color(session, monkeypatch):
    handle, _ = _load(session, "CookeTriplet")
    _stand_in(monkeypatch, lambda value: (False, False))
    seen = _fake_readings(monkeypatch, 0.0, 100.0)
    result = _stand_in_ramp(session, handle)
    assert [s["outcome"] for s in result["steps"]] == ["rejected"]
    assert seen == []
    assert result["warnings"] == []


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


def test_a_ramp_of_a_folded_lens_reads_no_color(session, monkeypatch):
    lens = _fold90()
    handle = session.new_lens()["handle"]
    session._lenses[handle] = lens
    seen = _fake_readings(monkeypatch, 0.0, 100.0)
    row = {"name": "f2", "target": _num(lens.paraxial.f2())}
    result = session.ramp_aperture(handle, 10.0, ONE_RADIUS, [row], floors=None)
    json.dumps(result, allow_nan=False)
    assert "accepted" in [s["outcome"] for s in result["steps"]], result["steps"]
    assert seen == []
    assert _color_warnings(result) == []


@pytest.mark.parametrize(
    ("default_merit", "floors", "asks"),
    [(SPOT, None, 1), (None, "default", 1), (None, None, 2)],
    ids=["default_merit_alone", "floors_alone", "rows_alone"],
)
def test_a_ramp_asks_for_a_fold_again_only_with_rows_alone(
    session, monkeypatch, default_merit, floors, asks
):
    # With floors or a default merit the preflight has refused a folded lens.
    handle, lens = _load(session, "CookeTriplet")
    asked = []
    real = ses.fold_note

    def fold_note(optic):
        asked.append(optic)
        return real(optic)

    monkeypatch.setattr(ses, "fold_note", fold_note)
    _fake_readings(monkeypatch, 0.0, 100.0)
    result = session.ramp_aperture(
        handle,
        _num(lens.aperture.value) * 1.1,
        ONE_RADIUS,
        [{"name": "f2", "target": _num(lens.paraxial.f2())}],
        default_merit=default_merit,
        floors=floors,
        maxiter=5,
        max_seconds=300,
    )
    json.dumps(result, allow_nan=False)
    assert result["reached_target"] is True, result["steps"]
    assert asked == [lens] * asks
    assert len(_color_warnings(result)) == 1


@pytest.mark.parametrize("reading", ["raises", "none"])
def test_a_ramp_without_a_color_reading_is_otherwise_the_same(
    session, monkeypatch, reading
):
    def run():
        handle, lens = _load(session, "CookeTriplet")
        result = session.ramp_aperture(
            handle,
            _num(lens.aperture.value) * 1.1,
            ONE_RADIUS,
            default_merit=SPOT,
            maxiter=5,
            floors=None,
            max_seconds=300,
        )
        json.dumps(result, allow_nan=False)
        assert all(isinstance(w, str) for w in result["warnings"])
        return _outcome(session, handle, result)

    def read(lens):
        if reading == "raises":
            raise RuntimeError("no reading")

    # the baseline to compare with: the same ramp without the color warning
    with monkeypatch.context() as patch:
        patch.setattr(ses, "_color_growth_warning", lambda *a: None)
        plain = run()
    monkeypatch.setattr(ses, "chief_ray_color_spread", read)
    assert run() == plain
