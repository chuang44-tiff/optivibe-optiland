"""Scale, temperature, tolerances and zoom of a lens whose object is near.

Two lenses: a triplet with real distortion for an object at 150 mm, and a relay of
two achromats at magnification -1, its aperture by numerical aperture. The mutations
each test catches are named in it.
"""

from __future__ import annotations

import inspect
import json
import math

import numpy as np
import pytest

pytest.importorskip("mcp")

import optiland.backend as be  # noqa: E402
from optiland.analysis import Distortion  # noqa: E402
from optiland.environment import optic_at_temperature  # noqa: E402
from optiland.materials import Material  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402
from optiland.utils import get_working_FNO  # noqa: E402

from optivibe_optiland.design import metrics as design_metrics  # noqa: E402
from optivibe_optiland.design import thermal  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

D = 92.5938605908786  # object and image distance of the relay
WL = 0.5876
FACTOR = 1.7
HEIGHTS = {
    "object_height": (0.0, 35.0, 50.0),
    "paraxial_image_height": (0.0, 8.0, 12.0),
    "real_image_height": (0.0, 8.0, 12.0),
}
MOUNT = 23.6e-6


def _number(value):
    return float(np.ravel(be.to_numpy(value))[0])


def _typed(lens, field_type, ys):
    lens.fields.set_type(field_type)
    for field, y in zip(lens.fields, ys, strict=True):
        field.y = y
    return lens


def _near_cooke(field_type="object_height", distance=150.0):
    lens = CookeTriplet()
    lens.updater.set_thickness(distance, 0)
    _typed(lens, field_type, HEIGHTS.get(field_type, (0.0, 7.0, 10.0)))
    lens.ray_tracer.set_aiming("iterative")
    return lens


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _cooke(session, *args, **kwargs):
    return session._store(_near_cooke(*args, **kwargs))["handle"]


def _relay(session):
    handle = session.new_lens()["handle"]
    rows = [
        (129.94, 2.5, ["SF2", "schott"]),
        (44.64, 6.0, "N-BK7"),
        (-61.47, 10.0, "air"),
        ("Infinity", 10.0, "air"),
        (61.47, 6.0, "N-BK7"),
        (-44.64, 2.5, ["SF2", "schott"]),
        (-129.94, D, "air"),
    ]
    surfaces = [
        {"radius": r, "thickness": t, "material": m, "is_stop": i == 3}
        for i, (r, t, m) in enumerate(rows)
    ]
    system = {
        "aperture_type": "objectNA",
        "aperture_value": 0.05,
        "field_type": "object_height",
        "fields": [0.0, 7.0, 10.0],
        "wavelengths": [0.4861, WL, 0.6563],
        "primary_index": 1,
    }
    session.build_lens(handle, surfaces, system=system, object_distance=D)
    return handle


LENSES = {"cooke": _cooke, "relay": _relay}


def _thickness(lens, index):
    return _number(lens.surfaces[index].thickness)


def _radius(lens, index):
    return _number(lens.surfaces[index].geometry.radius)


def _spot(session, handle, **where):
    result = session.evaluate(handle, ["rms_spot_um"], fields=[1.0], **where)
    return result["rows"][0]["value"]


def _scale(session, handle, factor=FACTOR):
    f2 = _number(session._get(handle).paraxial.f2())
    result = session.scale_lens(handle, factor * f2)
    json.dumps(result, allow_nan=False)
    return result


# --- scale ------------------------------------------------------------------------


def _seen(lens):
    """What the similar lens has in common with the first, and its spots."""
    full = _number(lens.fields.max_field)
    points = [(_number(f.x) / full, _number(f.y) / full) for f in lens.fields]
    m = _number(lens.paraxial.magnification())
    # a lens at infinity has no magnification
    angles = [m] if math.isfinite(m) or not lens.object_surface.is_infinite else []
    for hx, hy in points[1:]:
        lens.trace_generic(hx, hy, 0.0, 0.0, WL)
        group = lens.surfaces
        for cosines in (group.L, group.M, group.N):
            values = np.ravel(be.to_numpy(cosines))
            angles += [float(values[0]), float(values[-1])]
    data = Distortion(lens, wavelengths="primary", num_points=3).data[0]
    shape = [
        *np.ravel(be.to_numpy(data)).tolist(),
        _number(get_working_FNO(lens, (0, 1), WL)),
    ]
    spots = [design_metrics.rms_spot_polychromatic(lens, *p) for p in points]
    return angles, shape, spots


@pytest.mark.parametrize("field_type", list(HEIGHTS))
def test_a_scaled_near_lens_is_the_similar_lens(session, field_type):
    """Mutations: the heights left; only y; one image type left; distance put back."""
    lens = _near_cooke(field_type)
    fields = list(lens.fields)
    fields[1].x = 0.3 * HEIGHTS[field_type][2]
    for field, vx, weight in zip(fields, (0.0, 0.1, 0.2), (1.0, 2.0, 3.0), strict=True):
        field.vx, field.vy, field.weight = vx, vx, weight
    handle = session._store(lens)["handle"]

    def rest():
        return [(f.vx, f.vy, f.weight) for f in session._get(handle).fields]

    def heights():
        return [(_number(f.x), _number(f.y)) for f in session._get(handle).fields]

    kept, before = rest(), heights()
    angles, shape, spots = _seen(session._get(handle))
    _scale(session, handle)
    scaled = session._get(handle)
    assert _thickness(scaled, 0) == pytest.approx(FACTOR * 150.0, rel=1e-12)
    for (x0, y0), (x1, y1) in zip(before, heights(), strict=True):
        assert (x1, y1) == pytest.approx((FACTOR * x0, FACTOR * y0), rel=1e-12)
    assert rest() == kept
    angles_after, shape_after, spots_after = _seen(scaled)
    assert angles_after == pytest.approx(angles, abs=1e-9)
    assert shape_after == pytest.approx(shape, abs=1e-9)
    assert spots_after == pytest.approx([FACTOR * s for s in spots], rel=1e-3)


_DISTANCE_KEYS = {"object_distance_mm_before", "object_distance_mm"}
_FIELD_KEYS = {"field_max_mm_before", "field_max_mm"}


def _scaled_warnings(result):
    starts = ("object_scaled:", "field_scaled:")
    return [w for w in result["warnings"] if w.startswith(starts)]


@pytest.mark.parametrize(
    ("make", "keys", "text"),
    [
        (
            lambda: _near_cooke(),
            _DISTANCE_KEYS | _FIELD_KEYS,
            "object_scaled: the object distance and the field heights were scaled "
            "too: 150 -> 255 mm, largest field 50 -> 85 mm. Set the brief's own "
            "distance and fields.",
        ),
        (
            lambda: _near_cooke("angle"),
            _DISTANCE_KEYS,
            "object_scaled: the object distance was scaled too: 150 -> 255 mm. "
            "Set the brief's own distance.",
        ),
        (CookeTriplet, set(), None),
        (
            lambda: _typed(CookeTriplet(), "paraxial_image_height", (0.0, 8.4, 12.0)),
            _FIELD_KEYS,
            "field_scaled: the field heights were scaled too: largest field 12 -> "
            "20.4 mm. If 12 mm is the brief's, set the fields and the aperture "
            "again with set_system before you optimize.",
        ),
    ],
    ids=["heights", "angles", "infinity", "infinity with heights"],
)
def test_the_scale_says_what_else_it_scaled(session, make, keys, text):
    """Mutations: always; the old value as the new one; ``object_scaled`` for both."""
    handle = session._store(make())["handle"]
    result = _scale(session, handle)
    changed = result["changed"]
    assert set(changed) & (_DISTANCE_KEYS | _FIELD_KEYS) == keys
    assert _scaled_warnings(result) == ([] if text is None else [text])
    if _DISTANCE_KEYS <= keys:
        assert changed["object_distance_mm_before"] == pytest.approx(150.0)
        assert changed["object_distance_mm"] == pytest.approx(255.0)
    if _FIELD_KEYS <= keys:
        high = 50.0 if _DISTANCE_KEYS <= keys else 12.0
        assert changed["field_max_mm_before"] == pytest.approx(high)
        assert changed["field_max_mm"] == pytest.approx(FACTOR * high)


@pytest.mark.parametrize(
    "field_type", ["paraxial_image_height", "real_image_height"]
)
def test_a_scaled_lens_at_infinity_is_the_similar_lens(session, field_type):
    """Mutations: the heights left; only y; one type left; a factor scaled."""
    lens = _typed(CookeTriplet(), field_type, HEIGHTS[field_type])
    # iterative aiming stops at a miss in mm, which does not scale with the lens
    lens.ray_tracer.set_aiming("robust")
    fields = list(lens.fields)
    fields[1].x = 0.3 * HEIGHTS[field_type][2]
    for field, vx, weight in zip(fields, (0.0, 0.1, 0.2), (1.0, 2.0, 3.0), strict=True):
        field.vx, field.vy, field.weight = vx, vx, weight
    handle = session._store(lens)["handle"]

    def rest():
        return [(f.vx, f.vy, f.weight) for f in session._get(handle).fields]

    def heights():
        return [(_number(f.x), _number(f.y)) for f in session._get(handle).fields]

    kept, before = rest(), heights()
    angles, shape, spots = _seen(session._get(handle))
    _scale(session, handle)
    for (x0, y0), (x1, y1) in zip(before, heights(), strict=True):
        assert (x1, y1) == pytest.approx((FACTOR * x0, FACTOR * y0), rel=1e-12)
    assert rest() == kept
    angles_after, shape_after, spots_after = _seen(session._get(handle))
    assert angles_after == pytest.approx(angles, abs=1e-9)
    assert shape_after == pytest.approx(shape, abs=1e-9)
    assert spots_after == pytest.approx([FACTOR * s for s in spots], rel=1e-3)


def test_object_heights_are_scaled_at_infinity(session):
    """Mutation: only the image types."""
    ys = (0.0, 8.4, 12.0)
    handle = session._store(_typed(CookeTriplet(), "object_height", ys))["handle"]
    result = _scale(session, handle)
    after = [_number(f.y) for f in session._get(handle).fields]
    assert after == pytest.approx([FACTOR * y for y in ys], rel=1e-12)
    assert _scaled_warnings(result) == [
        "field_scaled: the field heights were scaled too: largest field 12 -> "
        "20.4 mm. If 12 mm is the brief's, set the fields and the aperture again "
        "with set_system before you optimize."
    ]


def test_a_zoom_at_infinity_keeps_the_angle_of_every_position(session):
    """Mutations: the heights scaled once per position; left."""
    field_type = "paraxial_image_height"
    lens = _typed(CookeTriplet(), field_type, HEIGHTS[field_type])
    handle = session._store(lens)["handle"]
    near, far = _thickness(lens, 2), _thickness(lens, 6)
    session.set_zoom(
        handle,
        [
            {"name": "A", "gaps": {"2": near, "6": far}},
            {"name": "B", "gaps": {"2": near + 1.0, "6": far - 1.0}},
        ],
    )

    def angle(position):
        view = session._position(handle, position)[0]
        view.trace_generic(0.0, 1.0, 0.0, 0.0, WL)
        return _number(view.surfaces.M)

    before = [angle(p) for p in (0, 1)]
    assert before[0] != pytest.approx(before[1], abs=1e-6)
    _scale(session, handle)
    assert [angle(p) for p in (0, 1)] == pytest.approx(before, abs=1e-9)


@pytest.mark.parametrize("point", [(0.0, 1e150), (1e150, 0.0)], ids=["y", "x"])
def test_a_height_that_is_not_finite_is_refused_at_infinity(session, point):
    """Mutation: the check for near objects only."""
    field_type = "paraxial_image_height"
    lens = _typed(CookeTriplet(), field_type, HEIGHTS[field_type])
    handle = session._store(lens)["handle"]
    lens = session._get(handle)
    field = list(lens.fields)[-1]
    field.x, field.y = point
    held = list(session._lenses)
    before = json.dumps(lens.to_dict(), default=str)
    with pytest.raises(ValueError) as info:
        _scale(session, handle, 1e10)
    text = str(info.value)
    assert text.startswith("[optic_refused] the field heights scaled by "), text
    assert "would not be finite; the handle is unchanged." in text
    assert list(session._lenses) == held
    assert session._get(handle) is lens
    assert json.dumps(lens.to_dict(), default=str) == before


def test_a_zoom_at_a_near_object_is_scaled_at_every_position(session):
    """Mutation: the heights left."""
    handle = _cooke(session)
    lens = session._get(handle)
    near, far = _thickness(lens, 2), _thickness(lens, 6)
    session.set_zoom(
        handle,
        [
            {"name": "A", "gaps": {"2": near, "6": far}},
            {"name": "B", "gaps": {"2": near + 1.0, "6": far - 1.0}},
        ],
    )

    def measured(position):
        view = session._position(handle, position)[0]
        gaps = [_thickness(view, k) for k in (0, 2, 6)]
        return gaps, _spot(session, handle, position=position)

    before = [measured(p) for p in (0, 1)]
    _scale(session, handle)
    for position, (gaps, spot) in enumerate(before):
        gaps_after, spot_after = measured(position)
        assert gaps_after == pytest.approx([FACTOR * g for g in gaps], rel=1e-12)
        assert spot_after == pytest.approx(FACTOR * spot, rel=1e-3)


def test_the_largest_field_is_its_radial_size(session):
    """Mutation: the largest y."""
    lens = _near_cooke()
    list(lens.fields)[1].x = 60.0
    handle = session._store(lens)["handle"]
    changed = _scale(session, handle)["changed"]
    radial = math.hypot(60.0, 35.0)
    assert changed["field_max_mm_before"] == pytest.approx(radial)
    assert changed["field_max_mm"] == pytest.approx(FACTOR * radial)


@pytest.mark.parametrize(
    ("field_type", "distance", "point", "named"),
    [
        ("angle", 1e300, None, "object distance"),
        ("object_height", 150.0, (0.0, 1e150), "field heights"),
        ("object_height", 150.0, (1e150, 0.0), "field heights"),
    ],
    ids=["distance", "fields", "x field"],
)
def test_a_scale_that_is_not_finite_is_refused(
    session, field_type, distance, point, named
):
    """Mutations: each check out; ``y * y`` alone."""
    handle = _cooke(session, field_type)
    lens = session._get(handle)
    lens.updater.set_thickness(distance, 0)
    if point is not None:
        field = list(lens.fields)[-1]
        field.x, field.y = point
    held = list(session._lenses)
    before = json.dumps(lens.to_dict(), default=str)
    with pytest.raises(ValueError) as info:
        _scale(session, handle, 1e10)
    text = str(info.value)
    assert text.startswith("[optic_refused] "), text
    assert f"the {named} scaled by" in text
    assert "not be finite; the handle is unchanged." in text
    assert list(session._lenses) == held
    assert json.dumps(session._get(handle).to_dict(), default=str) == before


# --- temperature ------------------------------------------------------------------


@pytest.mark.parametrize("make", list(LENSES))
def test_the_temperature_holds_the_distance_to_a_near_object(session, make):
    """Mutations: ``{0: 0.0}`` out; every gap held."""
    handle = LENSES[make](session)
    source = session._get(handle)
    result = session.lens_at_temperature(handle, 60.0)
    json.dumps(result, allow_nan=False)
    hot = session._get(result["handle"])
    assert _thickness(hot, 0) == pytest.approx(_thickness(source, 0), abs=0.01)
    plain = optic_at_temperature(source, 60.0, mount_cte=MOUNT)
    last = len(source.surfaces) - 1
    for index in range(1, last):
        assert _thickness(hot, index) == pytest.approx(
            _thickness(plain, index), rel=1e-9
        )
        assert _radius(hot, index) == pytest.approx(_radius(plain, index), rel=1e-9)


def test_the_temperature_leaves_the_caller_s_expansions_alone():
    overrides = {1: 1e-5}
    thermal.lens_at_temperature(_near_cooke(), 60.0, 20.0, MOUNT, overrides, 1.0, None)
    assert overrides == {1: 1e-5}


def _crossing(lens):
    """From the image surface to where a real ray near the axis crosses it, mm."""
    ray = lens.trace_generic(0.0, 0.0, 0.0, 1e-4, lens.primary_wavelength)
    return -_number(ray.y) * _number(ray.N) / _number(ray.M)


@pytest.mark.parametrize("make", list(LENSES))
def test_the_focus_shift_is_that_of_the_held_distance(session, make):
    """Mutation: the table without the held distance."""
    handle = LENSES[make](session)
    source = session._get(handle)
    temperatures = [0.0, 20.0, 60.0]
    result = session.lens_at_temperature(
        handle, 60.0, focus_shift_temperatures=temperatures
    )

    def focus(temperature):
        held = optic_at_temperature(
            source, temperature, mount_cte=MOUNT, medium_cte={0: 0.0}
        )
        return _crossing(held)

    own = [focus(t) - focus(20.0) for t in temperatures]
    assert abs(own[-1]) > 0.01
    assert result["focus_shift"]["defocus_mm"] == pytest.approx(own, abs=1e-4)


@pytest.mark.parametrize("given", [None, {0: 1e-4}], ids=["own", "caller"])
def test_a_solid_in_object_space_expands(given):
    """Mutation: the distance held for a solid too."""
    lens = _near_cooke()
    glass = Material("N-BK7")
    lens.updater.set_material(glass, 0)
    new, _ = thermal.lens_at_temperature(lens, 60.0, 20.0, MOUNT, given, 1.0, None)
    cte = float(glass.thermal_expansion) if given is None else given[0]
    assert cte > 0
    assert _thickness(new, 0) == pytest.approx(150.0 * (1.0 + cte * 40.0), rel=1e-9)


# --- tolerances and zoom: right today, and the texts promise it -------------------

_OPERANDS = [{"type": "rms_spot_size", "Hx": 0, "Hy": 1, "wavelength": "all"}]


def _changed(session, handle, kind, index, change):
    """The spot in um of the lens built with one radius or thickness changed."""
    copied = session.copy_lens(handle)["handle"]
    lens = session._get(copied)
    if kind == "thickness":
        lens.updater.set_thickness(_thickness(lens, index) + change, index)
    else:
        lens.updater.set_radius(_radius(lens, index) + change, index)
    return _spot(session, copied)


def test_tolerance_rows_are_the_lens_built_that_way(session):
    """Mutation: a neighbouring surface in the own lens."""
    handle = _relay(session)
    rows = [
        {"type": "radius", "surface": 2, "limit": 0.1},
        {"type": "thickness", "surface": 3, "limit": 0.5},
        {"type": "thickness", "surface": 0, "limit": 1.0},
    ]
    result = session.tolerance_sensitivity(
        handle, _OPERANDS, tolerances=rows, compensator="none"
    )
    assert len(result["rows"]) == 6
    for row in result["rows"]:
        kind, surface = row["perturbation"].split(" S")
        own = _changed(session, handle, kind.lower(), int(surface), row["value"])
        assert 1000 * row["results"][0] == pytest.approx(own, rel=1e-4)


def test_the_tolerance_table_leaves_the_object_distance_out(session):
    handle = _relay(session)
    result = session.tolerance_sensitivity(
        handle,
        _OPERANDS,
        table={"thickness": 0.05, "radius": 0.1},
        compensator="none",
    )
    names = [row["perturbation"] for row in result["rows"]]
    assert "Thickness S1" in names
    assert not [name for name in names if name.endswith(" S0")]


def test_every_tolerance_table_text_says_how_to_add_the_object_distance():
    """Mutation: the sentence out of one of them."""
    texts = [
        " ".join(inspect.getdoc(getattr(DesignSession, name)).split())
        for name in dir(DesignSession)
        if name.startswith("tolerance_")
    ]
    tables = [t for t in texts if "last gap are not in the table" in t]
    assert len(tables) == 2
    for text in tables:
        assert (
            "The object distance is not either: a thickness row on surface 0, for a "
            "near object."
        ) in text


def test_the_limit_of_the_object_distance_is_what_was_asked(session):
    """Mutation: a neighbouring surface in the own lens."""
    handle = _relay(session)
    base = _spot(session, handle)
    result = session.tolerance_inverse(
        handle,
        _OPERANDS,
        max_change=[0.002],
        tolerances=[{"type": "thickness", "surface": 0, "limit": 0.1}],
        compensator="none",
    )
    (row,) = result["rows"]
    for side in ("inverse_minus", "inverse_plus"):
        own = _changed(session, handle, "thickness", 0, row[side])
        assert abs(own - base) == pytest.approx(2.0, rel=1e-2)


def test_a_zoom_has_one_object_distance(session):
    """Mutation: position 0's lens where position 1's is meant."""
    handle = _relay(session)
    lens = session._get(handle)
    near, far = _thickness(lens, 3), _thickness(lens, 7)
    plain = session.copy_lens(handle)["handle"]
    session._get(plain).updater.set_thickness(near + 2.0, 3)
    session._get(plain).updater.set_thickness(far - 1.0, 7)
    session.set_zoom(
        handle,
        [
            {"name": "A", "gaps": {"3": near, "7": far}},
            {"name": "B", "gaps": {"3": near + 2.0, "7": far - 1.0}},
        ],
    )
    assert _spot(session, handle, position=1) == pytest.approx(
        _spot(session, plain), rel=1e-9
    )

    def distances(name):
        return [_thickness(session._position(name, p)[0], 0) for p in (0, 1)]

    result = session.optimize(
        handle,
        [{"type": "radius", "surface": 1}],
        default_merit={"kind": "spot"},
        maxiter=30,
    )
    assert result["verdict"] == "pass", result["why"]
    assert distances(handle) == [D, D]
    session.save_lens(handle, "zoom.json")
    loaded = session.load_lens(path="zoom.json")["handle"]
    assert distances(loaded) == [D, D]
    with pytest.raises(ValueError, match=r"^\[out_of_range\] "):
        session.set_zoom(
            handle,
            [{"name": "A", "gaps": {"0": D}}, {"name": "B", "gaps": {"0": D / 2}}],
        )