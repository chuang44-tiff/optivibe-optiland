"""A wavefront at one color has no value when rays fail, in the three tolerance tools.

Optiland's operand leaves such rays out, as "all" does not. The lens and its limit
are those of ``test_lost_rays``.

The mutations these catch are named at each test.
"""

from __future__ import annotations

import inspect
import json
import math
import time

import numpy as np
import optiland.backend as be
import pytest

pytest.importorskip("mcp")

from optiland import operand_registry  # noqa: E402
from optiland.materials import IdealMaterial  # noqa: E402
from optiland.optic import Optic  # noqa: E402
from optiland.optimization import CancelToken  # noqa: E402
from optiland.physical_apertures import RadialAperture  # noqa: E402
from optiland.samples.objectives import CookeTriplet, DoubleGauss  # noqa: E402
from optiland.tolerancing import Tolerancing  # noqa: E402

from optivibe_optiland.design import tolerance, verify  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

LIMIT = 10.0 / 1.7  # a ray higher than this on the back is reflected
OVER = 1.03 * LIMIT
UNDER = 0.99 * LIMIT
WAVE = 0.5876
ONE = {"type": "rms_wavefront", "Hx": 0.0, "Hy": 0.0}
ALL = {**ONE, "wavelength": "all"}
TILT = {"type": "element_tilt", "first": 2, "last": 3, "axis": "x", "limit": 1.0}
RADIUS = {"type": "radius", "surface": 3, "limit": 0.02}
ASIDE = {"type": "element_decenter", "first": 2, "last": 3, "axis": "y", "limit": 6.5}


def plano(height, apertures=None, aiming=None, fields=(0.0,)):
    """A plano-convex lens in air at a half beam; surface to radius of apertures."""
    lens = Optic()
    rows = [
        {"thickness": np.inf, "radius": np.inf},
        {"thickness": 3.0, "radius": np.inf},
        {
            "thickness": 4.0,
            "radius": np.inf,
            "material": IdealMaterial(1.7),
            "is_stop": True,
        },
        {"thickness": 2.0, "radius": -10.0},
        {"thickness": 3.0, "radius": np.inf},
        {},
    ]
    for k, row in enumerate(rows):
        if apertures and k in apertures:
            row["aperture"] = 2.0 * apertures[k]
        lens.surfaces.add(index=k, **row)
    lens.set_aperture("EPD", 2.0 * height)
    lens.fields.set_type("angle")
    for angle in fields:
        lens.fields.add(y=angle)
    lens.wavelengths.add(WAVE, is_primary=True)
    lens.updater.update_paraxial()
    lens.updater.image_solve()
    if aiming:
        lens.ray_tracer.set_aiming(aiming)
    return lens


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _store(session, lens):
    return session._store(lens)["handle"]


def _row(operand, wavelength=None):
    wavelength = wavelength or operand.get("wavelength")
    return {**operand, "wavelength": wavelength, "num_rays": 6}


def _plain(monkeypatch):
    """Optiland's operand alone, as before."""
    monkeypatch.setattr(tolerance, "_checked", lambda metric, data: metric(**data))


def _none(value):
    return value is None


# mutations: the question left out in verify.py, at each of its two places
@pytest.mark.parametrize("aiming", ["paraxial", "iterative", "robust"])
def test_verify_and_the_image_numbers_see_rays_behind_an_aperture(session, aiming):
    # the image numbers want a field off the axis
    bare = _store(session, plano(OVER, aiming=aiming, fields=(0.0, 1.0)))
    wide = _store(session, plano(OVER, {4: 50.0}, aiming, (0.0, 1.0)))
    for handle in (bare, wide):
        report = session.verify_lens(handle)
        assert report["verdict"] == "fail"
        assert "TIR or a missed surface" in report["why"]
    metrics = ("rms_spot_um", "rms_wfe_waves", "rms_wfe_poly_waves")
    for metric in (*metrics, "min_edge_glass_mm"):
        rows = [session.evaluate(h, [metric])["rows"][0] for h in (bare, wide)]
        assert rows[1]["value"] is None
        assert (rows[0]["value"], rows[0]["why"]) == (rows[1]["value"], rows[1]["why"])


def _inverse(session, handle, operand, tolerances, **kwargs):
    nominal = tolerance.nominal_values(plano(UNDER), [_row(operand)], "quick_focus")[0]
    return session.tolerance_inverse(
        handle, [operand], [0.05 * nominal], tolerances=tolerances, **kwargs
    )["rows"][0]


# mutation: Optiland's operand as before
@pytest.mark.parametrize("apertures", [None, {4: 50.0}], ids=["bare", "wide"])
@pytest.mark.parametrize("height", [UNDER, UNDER * (1 + 1e-12)], ids=["0", "1e-12"])
def test_the_inverse_gives_no_limit_at_which_rays_are_lost(session, apertures, height):
    handle = _store(session, plano(height, apertures))
    one, both = (_inverse(session, handle, op, [TILT]) for op in (ONE, ALL))
    keys = ("inverse_minus", "inverse_plus", "reason")
    assert [one[k] for k in keys] == [both[k] for k in keys]
    assert one["inverse_minus"] is None and one["inverse_plus"] is None
    assert "operand 0 is not finite" in one["reason"]


def test_a_limit_that_loses_no_ray_is_the_old_one(session, monkeypatch):
    handle = _store(session, plano(UNDER))
    new = _inverse(session, handle, ONE, [RADIUS])
    _plain(monkeypatch)
    assert new == _inverse(session, handle, ONE, [RADIUS])
    assert new["reason"] is None and new["inverse_plus"] > 0


# mutation: only the nominal lens asked
def test_the_sensitivity_has_no_value_where_rays_are_lost(session):
    handle = _store(session, plano(UNDER))
    result = session.tolerance_sensitivity(
        handle, [ONE, ALL], tolerances=[{**TILT, "limit": 3.0}]
    )
    assert all(value is not None for value in result["nominal"])
    found = [row["results"] for row in result["rows"]]
    assert all(_none(one) == _none(both) for one, both in found)
    assert any(_none(one) for one, _ in found)


# mutation: nominal_values as before
@pytest.mark.parametrize("apertures", [None, {4: 50.0}], ids=["bare", "wide"])
def test_the_nominal_values_of_a_lens_that_loses_rays(session, apertures):
    for compensator in ("none", "quick_focus"):
        rows = [_row(ONE), _row(ALL)]
        assert tolerance.nominal_values(plano(OVER, apertures), rows, compensator) == [
            None,
            None,
        ]
        assert all(
            value > 0
            for value in tolerance.nominal_values(
                plano(UNDER, apertures), rows, compensator
            )
        )
    result = session.tolerance_sensitivity(
        _store(session, plano(OVER, apertures)), [ONE, ALL], tolerances=[RADIUS]
    )
    assert result["nominal"] == [None, None]
    assert not [w for w in result["warnings"] if w.startswith("ray_aiming")]


def _trials(session, handle, operands, tolerances, trials=30):
    return session.tolerance_monte_carlo(
        handle, operands, tolerances=tolerances, trials=trials, seed=1,
        include_trials=True,
    )  # fmt: skip


# mutation: the nominal lens asked in each build
def test_monte_carlo_counts_the_builds_that_lose_rays(session):
    handle = _store(session, plano(UNDER))
    result = _trials(session, handle, [ONE, ALL], [{**TILT, "limit": 4.0}])
    labels = result["operands"]
    one, both = ([_none(t[label]) for t in result["trials"]] for label in labels)
    assert one == both
    assert result["nan_trials"] == sum(one) and 0 < sum(one) < 30


def _cut_plano():
    return plano(UNDER, {2: 5.0}), [{**TILT, "limit": 1.0}]


def _cut_cooke():
    lens = CookeTriplet()
    lens.surfaces[1].aperture = RadialAperture(r_max=4.0)
    lens.surfaces[5].aperture = RadialAperture(r_max=4.0)
    return lens, [{**ASIDE, "first": 1, "last": 2, "limit": 0.2}]


# mutation: a cut ray taken as lost
@pytest.mark.parametrize("make", [_cut_plano, _cut_cooke], ids=["plano", "cooke"])
def test_an_aperture_that_cuts_rays_keeps_every_value(session, monkeypatch, make):
    lens, tolerances = make()
    rays = lens.trace(0.0, 0.0, lens.primary_wavelength, 12, "hexapolar")
    assert (be.to_numpy(rays.i) == 0).any()  # it does cut
    handle = _store(session, lens)
    new = _trials(session, handle, [ONE], tolerances, trials=10)
    assert new["nan_trials"] == 0
    _plain(monkeypatch)
    old = _trials(session, handle, [ONE], tolerances, trials=10)
    assert new["trials"] == old["trials"] and new["stats"] == old["stats"]


# mutations: none (the chief ray's error goes on); every ValueError as no value
def test_a_build_that_loses_its_chief_ray_has_no_value(session):
    handle = _store(session, plano(UNDER))
    result = session.tolerance_sensitivity(handle, [ONE], tolerances=[ASIDE])
    assert result["stop_reason"] == "done"
    assert [row["results"] for row in result["rows"]] == [[None], [None]]


def _lossy_trace(lens):
    lens.trace(0.0, 0.0, WAVE, 12, "hexapolar")


def _refuse(optic):
    raise ValueError("own words")


# mutations: every ValueError taken as no value; none; the record not emptied
def test_a_value_error_goes_on_unless_its_own_trace_lost_a_ray():
    def traced(lens):
        def metric(optic):
            _lossy_trace(lens)
            raise ValueError("own words")

        return metric

    good, bad = plano(UNDER), plano(OVER)
    assert math.isnan(tolerance._checked(traced(bad), {"optic": bad}))
    with pytest.raises(ValueError, match="own words"):
        tolerance._checked(traced(good), {"optic": good})
    _lossy_trace(bad)  # an earlier trace, as the refocus
    with pytest.raises(ValueError, match="own words"):
        tolerance._checked(_refuse, {"optic": bad})


def test_a_value_error_after_a_paraxial_trace_goes_on():
    lens = plano(OVER)

    def paraxial(optic):
        optic.paraxial.trace(0.0, 1.0, WAVE)
        assert be.to_numpy(optic.surfaces[-1].y).size  # it did write
        raise ValueError("own words")

    with pytest.raises(ValueError, match="own words"):
        tolerance._checked(paraxial, {"optic": lens})


def test_an_operand_that_refuses_a_build_keeps_its_reason(session, monkeypatch):
    def own(optic, **kwargs):
        if float(be.to_numpy(optic.surfaces[3].geometry.radius)) != -10.0:
            raise ValueError("own words")
        return 1.0

    monkeypatch.setitem(operand_registry._registry, "rms_wavefront", own)
    # the refocus before it loses rays on this lens
    row = session.tolerance_inverse(
        _store(session, plano(OVER)), [ONE], [0.1], tolerances=[RADIUS]
    )["rows"][0]
    assert "own words" in row["reason"]


def _run(optic, tolerances, operands, **kwargs):
    return tolerance.run_sensitivity(
        optic,
        tolerances,
        operands,
        "none",
        cancel_token=CancelToken(),
        deadline=math.inf,
        clock=time.monotonic,
        **kwargs,
    )


# mutation: the first position's lens asked
def test_a_zoom_position_that_loses_rays_alone_has_no_value():
    positions = [plano(UNDER), plano(OVER)]
    rows = [{**_row(ONE), "position": at, "source": 0} for at in (0, 1)]
    result = _run(
        positions[0],
        [{"type": "radius", "surface_number": 3, "limit": 0.001}],
        rows,
        positions=positions,
        names=["a", "b"],
    )
    assert result["operands"] == ["0: rms wavefront at a", "0: rms wavefront at b"]
    assert result["positions"] == [0, 1]
    assert result["nominal"][0] > 0 and result["nominal"][1] is None
    for row in result["rows"]:
        assert row["results"][0] > 0 and row["results"][1] is None


def _near():
    """A near object and a curved image that only the outer rays miss."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=1000.0, radius=np.inf)
    lens.surfaces.add(index=1, thickness=1.0, radius=np.inf, is_stop=True)
    lens.surfaces.add(index=2, thickness=4.0, radius=50.0, material=IdealMaterial(1.5))
    lens.surfaces.add(index=3, thickness=20.0, radius=np.inf)
    lens.surfaces.add(index=4, radius=4.6)
    lens.set_aperture("EPD", 10.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(WAVE, is_primary=True)
    lens.updater.update_paraxial()
    return lens


# mutation: a surface number kept from before the flat surface goes in
def test_a_near_object_that_loses_rays_at_the_image_alone():
    result = _run(
        _near(),
        [{"type": "radius", "surface_number": 4, "limit": 1.0}],
        [_row(ONE), _row(ALL)],
    )
    assert all(value > 0 for value in result["nominal"])
    found = [row["results"] for row in result["rows"]]
    assert all(_none(one) == _none(both) for one, both in found)
    assert any(_none(one) for one, _ in found)


# mutation: our own sum
@pytest.mark.parametrize("sample", [CookeTriplet, DoubleGauss])
def test_a_lens_that_loses_no_ray_has_optilands_bits(sample):
    lens = sample()
    colors = [float(w) for w in lens.wavelengths.get_wavelengths()]
    primary = float(lens.primary_wavelength)
    other = next(w for w in colors if w != primary)
    rows = [
        {**ONE, "Hy": hy, "wavelength": wavelength, "num_rays": rings}
        for hy in (0.0, 1.0)
        for wavelength in (primary, other)
        for rings in (3, 6, 12)
    ]
    want = []
    for row in rows:
        kind, data = tolerance._operand_input(lens, row, None)
        want.append(float(operand_registry.get(kind)(**data)))
    assert tolerance.nominal_values(lens, rows, "none") == want
    built = tolerance._build(lens, [], rows, "none", None, None, None)
    assert [float(operand.value) for operand in built.operands] == want


# mutation: ``be.to_numpy`` left out
def test_the_same_under_torch_with_gradients():
    pytest.importorskip("torch")
    rows = [_row(ONE)]
    want = tolerance.nominal_values(plano(UNDER), rows, "none")[0]
    gradients, before = False, None
    try:
        be.set_backend("torch")
        gradients = be.grad_mode.requires_grad
        before = be.get_device(), be.get_precision()
        be.set_device("cpu")
        be.grad_mode.enable()
        be.set_precision("float64")
        bad = plano(OVER)
        bad.trace(0.0, 0.0, WAVE, 12, "hexapolar")
        assert verify.lost_rays(bad).sum() == 72
        got = tolerance.nominal_values(plano(UNDER), rows, "none")[0]
        assert got == pytest.approx(want, rel=1e-10)
        assert tolerance.nominal_values(bad, rows, "none") == [None]
        assert be.get_backend() == "torch"
    finally:
        if before is not None:
            be.set_device(before[0])
            be.set_precision(f"float{before[1]}")
            if not gradients:
                be.grad_mode.disable()
        be.set_backend("numpy")


def _words(tool):
    return " ".join(inspect.getdoc(getattr(DesignSession, tool)).split())


# mutation: the two texts left as they were
def test_the_two_texts():
    assert (
        "a ray that fails (it misses a surface or is totally reflected) gives no "
        'value, at one color and with "all"; a ray cut by an aperture is left out'
    ) in _words("tolerance_sensitivity")
    assert (
        "trials in which an operand has no value, as a rule because a ray failed; "
        "the yield counts them as failed where that operand has a threshold, "
        "stats and percentiles leave them out, so "
        "with many of them p90 reads too good"
    ) in _words("tolerance_monte_carlo")


def test_labels_and_operand_types_stay():
    built = tolerance._build(
        plano(UNDER), [], [_row(ONE), _row(ALL)], "none", None, None, None
    )
    assert isinstance(built, Tolerancing)
    assert [o.operand_type for o in built.operands] == [
        "rms_wavefront",
        "rms_wavefront_all",
    ]
    assert [str(o) for o in built.operands] == ["rms wavefront", "rms wavefront all"]
    json.dumps([float(o.target) for o in built.operands], allow_nan=False)
