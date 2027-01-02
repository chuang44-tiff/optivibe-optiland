"""The refocus of the tolerance tools when the image lies in glass.

The image moves in the medium in front of it, so the refocus has to follow the rays
there, not behind the image surface. "Scan" is a search of our own for the smallest
RMS spot over flat image planes in that medium: it moves the image, traces, and reads
only where the rays land. Every case also starts from places moved by a hair. The
mutations each test catches are named in it.
"""

from __future__ import annotations

import copy

import numpy as np
import optiland.backend as be
import pytest
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.samples.microscopes import Microscope20x
from optiland.samples.objectives import CookeTriplet, DoubleGauss

from optivibe_optiland.design import tolerance
from optivibe_optiland.design.metrics import pupil_quadrature
from optivibe_optiland.design.tolerance import RefocusCompensator

pytestmark = pytest.mark.usefixtures("numpy_entry")

GLASS = 1.5
# The gap in front of the plate that puts the paraxial focus on its back.
GAP = 95.36
PLATE = 3.0


@pytest.fixture(params=(0.0, 1e-12, 1e-10), ids=lambda v: f"nudge={v}")
def nudge(request):
    """How far each start is moved, in mm."""
    return request.param


def _medium(index):
    return "air" if index == 1.0 else IdealMaterial(index)


def _plate_lens(
    front=GLASS, behind=1.0, *, gap=GAP, radius=np.inf, distance=np.inf, epd=10.0
):
    """A plano-convex lens (f 100) and a medium of index ``front`` up to the image."""
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=distance)
    lens.surfaces.add(
        index=1,
        radius=51.68,
        thickness=4.0,
        material=IdealMaterial(1.5168),
        is_stop=True,
    )
    lens.surfaces.add(index=2, radius=be.inf, thickness=gap)
    lens.surfaces.add(index=3, radius=be.inf, thickness=PLATE, material=_medium(front))
    lens.surfaces.add(index=4, radius=radius, material=_medium(behind))
    lens.set_aperture("EPD", epd)
    lens.fields.set_type("angle" if np.isinf(distance) else "object_height")
    lens.fields.add(y=0)
    lens.wavelengths.add(value=0.55, is_primary=True)
    return lens


def _tir_lens():
    """One steep sphere on a block of glass, the image on its back, air behind."""
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        radius=10.0,
        thickness=20.0,
        material=IdealMaterial(1.9),
        is_stop=True,
    )
    lens.surfaces.add(index=2)
    lens.set_aperture("EPD", 18.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(value=0.55, is_primary=True)
    return lens


def _number(value):
    return float(np.ravel(be.to_numpy(value))[0])


def _z(lens):
    return _number(lens.surfaces[-1].geometry.cs.z)


def _move(lens, z):
    lens.surfaces[-1].geometry.cs.z = be.array(z)


def _in_plate(lens):
    """How far the image of a plate lens stands behind the plate's front."""
    return _z(lens) - _number(lens.surfaces[3].geometry.cs.z)


def _store_image(lens, z):
    """Put the image of a plate lens at ``z`` as a thickness, which an update keeps."""
    lens.updater.set_thickness(z - _number(lens.surfaces[3].geometry.cs.z), 3)


def _indices(lens):
    """The index in front of the image and behind it."""
    values = lens.surfaces.n(float(lens.primary_wavelength))
    return tuple(np.ravel(be.to_numpy(values))[-2:].tolist())


def _trace(lens):
    """Trace the field on the axis as the refocus does."""
    quadrature = pupil_quadrature()
    rays = lens.trace(
        Hx=0.0,
        Hy=0.0,
        wavelength=float(lens.primary_wavelength),
        distribution=quadrature,
    )
    return rays, quadrature


def _spot(lens, z, inner):
    """The mean square spot radius with the image at ``z``, from the landing points.

    They are read from the record of the image surface: the returned rays of a
    totally reflected ray have none. With ``inner`` only the rays that have a direction
    behind the image count.
    """
    _move(lens, z)
    rays, quadrature = _trace(lens)
    image = lens.surfaces[-1]
    x, y, n_cos, intensity, area = (
        np.asarray(be.to_numpy(v), dtype=float)
        for v in (image.x, image.y, rays.N, rays.i, quadrature.weights)
    )
    weight = intensity * area
    use = (weight > 0) & np.isfinite(x) & np.isfinite(y)
    if inner:
        use &= np.isfinite(n_cos)
    x, y, weight = x[use], y[use], weight[use] / weight[use].sum()
    return float(weight @ ((x - weight @ x) ** 2 + (y - weight @ y) ** 2))


def _scan(lens, *, half=3.0, inner=False):
    """The z within ``half`` of the image with the smallest spot (golden section)."""
    lens = copy.deepcopy(lens)
    low, high = _z(lens) - half, _z(lens) + half
    start = (low, high)
    ratio = (5**0.5 - 1) / 2
    while high - low > 1e-7:
        left, right = high - ratio * (high - low), low + ratio * (high - low)
        if _spot(lens, left, inner) < _spot(lens, right, inner):
            high = right
        else:
            low = left
    best = (low + high) / 2
    assert start[0] + 1e-3 < best < start[1] - 1e-3  # the smallest is inside
    return best


def _assert_one_step(lens, nudge, *, best=None):
    """Start 0.05 mm out of focus: one step is the scan's best, the next none."""
    best = _scan(lens) if best is None else best
    _move(lens, best + 0.05 + nudge)
    refocus = RefocusCompensator(lens)
    refocus.apply()
    first = _z(lens)
    assert first == pytest.approx(best, abs=5e-4)
    refocus.apply()
    assert _z(lens) == pytest.approx(first, abs=1e-6)


def _spoil_records(monkeypatch, lens):
    """Write NaN over what the refocus reads from the record, after a trace.

    That is the directions in front of the image and the landing points on it.
    """
    trace = lens.trace
    spoiled = []

    def spy(*args, **kwargs):
        rays = trace(*args, **kwargs)
        before = lens.surfaces[-2]
        before.L, before.M, before.N = (
            v * np.nan for v in (before.L, before.M, before.N)
        )
        image = lens.surfaces[-1]
        image.x, image.y, image.z = (v * np.nan for v in (image.x, image.y, image.z))
        spoiled.append(True)
        return rays

    monkeypatch.setattr(lens, "trace", spy)
    return spoiled


@pytest.mark.parametrize("make", [_plate_lens, Microscope20x])
def test_one_step_finds_the_focus_on_the_back_of_a_glass(make, nudge):
    """Mutation: the directions behind the image."""
    lens = make()
    front, behind = _indices(lens)
    assert front > 1.4 and behind == 1.0
    _assert_one_step(lens, nudge)


@pytest.mark.parametrize("front", [1.333, 1.0], ids=["water", "air"])
def test_other_media_on_the_two_sides(front, nudge):
    """Glass behind the image. Mutations: the directions behind; the branch for
    equal media taken when one of the two indices is 1.
    """
    _assert_one_step(_plate_lens(front, GLASS), nudge)


def test_indices_a_hair_apart_count_as_two_media(monkeypatch, nudge):
    """Mutation: equal within a tolerance (``math.isclose``)."""
    lens = _plate_lens(GLASS, GLASS + 1e-12)
    front, behind = _indices(lens)
    assert front != behind
    _assert_one_step(lens, nudge)
    spoiled = _spoil_records(monkeypatch, lens)
    assert RefocusCompensator(lens)._focus(_z(lens) + nudge) is None
    assert spoiled


@pytest.mark.parametrize(
    "make",
    [
        lambda: _plate_lens(GLASS, GLASS),
        lambda: _plate_lens(1.0),
        CookeTriplet,
        DoubleGauss,
    ],
    ids=["glass", "air", "CookeTriplet", "DoubleGauss"],
)
def test_one_medium_on_both_sides_reads_the_returned_rays(monkeypatch, make, nudge):
    """Mutations: the recorded directions always; the recorded landing points always."""
    lens = make()
    front, behind = _indices(lens)
    assert front == behind
    start = _z(lens) + 0.05 + nudge
    _move(lens, start)
    plain = RefocusCompensator(lens)._focus(start)
    spoiled = _spoil_records(monkeypatch, lens)
    again = RefocusCompensator(lens)._focus(start)
    assert spoiled
    assert again is not None and again.hex() == plain.hex()


def test_a_longer_gap_before_a_plate_takes_n_times_as_much_glass(nudge):
    """Mutation: the directions behind."""
    lens = _plate_lens()
    gap = 0.1

    def scanned():
        return _scan(lens) - _z(lens) + _in_plate(lens)

    _store_image(lens, _scan(lens) + nudge)
    RefocusCompensator(lens).apply()
    before, scanned_before = _in_plate(lens), scanned()
    lens.updater.set_thickness(before + nudge, 3)
    lens.updater.set_thickness(GAP + gap, 2)
    scanned_after = scanned()
    RefocusCompensator(lens).apply()
    shrink = before - _in_plate(lens)
    assert shrink > gap
    assert shrink == pytest.approx(scanned_before - scanned_after, abs=5e-4)
    assert shrink == pytest.approx(GLASS * gap, rel=0.02)


def test_a_curved_image_gets_its_vertex_at_the_best_flat_plane(nudge):
    """Mutation: the directions behind."""
    flat, curved = _plate_lens(), _plate_lens(radius=-30.0)
    best = _scan(flat)
    assert _z(curved) == _z(flat)
    _assert_one_step(curved, nudge, best=best)


def test_rays_totally_reflected_at_the_image_count(nudge):
    """Mutations: rays without a direction behind the image left out; the landing
    points of the returned rays, which such a ray does not have.
    """
    lens = _tir_lens()
    rays, _ = _trace(lens)
    lost = ~np.isfinite(np.asarray(be.to_numpy(rays.N), dtype=float))
    assert 0 < lost.sum() < lost.size
    best, inner = _scan(lens), _scan(lens, inner=True)
    assert abs(best - inner) > 1e-3
    _assert_one_step(lens, nudge, best=best)


def _session_lens(tmp_path, nudge):
    """A session and the handle of the slow plate lens, its image at the focus."""
    pytest.importorskip("mcp")
    from optivibe_optiland.session import DesignSession

    session = DesignSession(tmp_path)
    lens = _plate_lens()
    _store_image(lens, _scan(lens) + nudge)
    return session, session._store(lens)["handle"]


SPOT = {"type": "rms_spot_size", "Hx": 0, "Hy": 0}
SHIFT = {"type": "thickness", "surface": 2, "limit": 0.5}


def test_sensitivity_and_monte_carlo_keep_the_spot(tmp_path, nudge):
    """A longer gap before the plate is taken up by the refocus. Mutation: the
    directions behind.
    """
    session, handle = _session_lens(tmp_path, nudge)
    sensitivity = session.tolerance_sensitivity(handle, [SPOT], tolerances=[SHIFT])
    (nominal,) = sensitivity["nominal"]
    values = [row["results"][0] for row in sensitivity["rows"]]
    assert len(values) == 2
    assert values == pytest.approx([nominal] * 2, rel=0.01)
    run = session.tolerance_monte_carlo(
        handle, [SPOT], tolerances=[SHIFT], trials=10, include_trials=True
    )
    (label,) = run["operands"]
    assert len(run["trials"]) == 10
    assert [t[label] for t in run["trials"]] == pytest.approx([nominal] * 10, rel=0.01)


def test_inverse_finds_no_limit_to_the_gap_before_the_plate(tmp_path, nudge):
    """Mutation: the directions behind."""
    session, handle = _session_lens(tmp_path, nudge)
    (nominal,) = session.tolerance_sensitivity(handle, [SPOT], tolerances=[SHIFT])[
        "nominal"
    ]
    # searched to 10 times the limit, 1 mm: the plate of 3 mm can take that up
    short = [{**SHIFT, "limit": 0.1}]
    run = session.tolerance_inverse(handle, [SPOT], [0.01 * nominal], tolerances=short)
    (row,) = run["rows"]
    assert row["reason"] is None
    assert row["capped_minus"] is True and row["capped_plus"] is True


def test_each_position_of_a_zoom_gets_its_own_focus(nudge):
    """Mutation: the directions behind."""
    lenses = [_plate_lens(), _plate_lens(gap=GAP - 2.0)]
    best = [_scan(lens) for lens in lenses]
    for lens, z in zip(lenses, best, strict=True):
        _move(lens, z + 0.05 + nudge)
    tolerancing = tolerance._build(
        lenses[0],
        [{"type": "radius", "surface_number": 1, "limit": 0.1}],
        [{**SPOT, "position": at, "source": 0} for at in range(len(lenses))],
        "quick_focus",
        None,
        None,
        None,
        positions=lenses,
        names=["near", "far"],
    )
    tolerancing.apply_compensators()
    assert [_z(lens) for lens in lenses] == pytest.approx(best, abs=5e-4)
    tolerancing.reset()


def test_a_near_object_is_refocused_in_the_glass_of_a_build(nudge):
    """A flat surface stands in front of surface 1 while a trial is traced.
    Mutation: the number of the surface before the image kept from before it is put
    in.
    """
    lens = _plate_lens(gap=120.4, distance=500.0)
    tolerancing = tolerance.Tolerancing(lens)
    tolerancing.quick_focus = RefocusCompensator(lens)
    tolerancing.add_tolerance("thickness", limit=0.1, surface_number=2)
    _store_image(lens, _scan(lens, half=5.0) + 0.05 + nudge)
    count = len(lens.surfaces)
    for perturbation in tolerancing.perturbations:
        perturbation.apply_value(0.1)  # not drawn: a small draw hides the fault
    tolerancing.apply_compensators()
    assert len(lens.surfaces) == count + 1
    assert _z(lens) == pytest.approx(_scan(lens), abs=5e-4)
    tolerancing.reset()


def test_the_backend_of_the_caller_stands_on_torch(nudge):
    """Mutation: ``be.to_numpy`` left out."""
    pytest.importorskip("torch")

    def refocused():
        lens = _plate_lens()
        _move(lens, GAP + PLATE + 4.05 + nudge)
        return RefocusCompensator(lens).apply()[RefocusCompensator.label]

    expected = refocused()
    gradients, before = False, None
    try:
        be.set_backend("torch")
        gradients = be.grad_mode.requires_grad
        before = be.get_device(), be.get_precision()
        be.set_device("cpu")
        be.set_precision("float64")
        be.grad_mode.enable()
        value = refocused()
        assert be.get_backend() == "torch"
    finally:
        if before is not None:
            be.set_device(before[0])
            be.set_precision(f"float{before[1]}")
            if not gradients:
                be.grad_mode.disable()
        be.set_backend("numpy")
    assert value == pytest.approx(expected, abs=1e-10)
