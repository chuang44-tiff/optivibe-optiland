"""The metric ``working_fno`` and the F/# behind the color and aiming limits.

The mutations each test catches are named in it.
"""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.paraxial import Paraxial
from optiland.physical_apertures import RadialAperture, RectangularAperture
from optiland.samples.objectives import CookeTriplet, DoubleGauss

pytestmark = pytest.mark.usefixtures("numpy_entry")

from optivibe_optiland import assess  # noqa: E402
from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland.design import metrics as design_metrics  # noqa: E402
from optivibe_optiland.design.criteria import (  # noqa: E402
    METRICS,
    SCALAR_METRICS,
    parse_criteria,
)
from optivibe_optiland.design.optimize import LateralColorBlock  # noqa: E402
from optivibe_optiland.design.result import numpy_backend  # noqa: E402
from optivibe_optiland.design.verify import in_air  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_near_object import (  # noqa: E402
    D,
    WL,
    _document,
    _number,
    _relay,
    _row,
    _spec,
)

_BLUE = 0.4861


def _working(lens):
    return design_metrics.working_fno(lens)


def _cone(lens):
    """1 / (2 sin u) of the rim ray at Py = 1 to the chief ray, traced here."""
    wl = lens.primary_wavelength
    directions = []
    for py in (0.0, 1.0):
        lens.trace_generic(Hx=0.0, Hy=0.0, Px=0.0, Py=py, wavelength=wl)
        surfaces = lens.surfaces
        directions.append(
            np.array([_number(v[-1]) for v in (surfaces.L, surfaces.M, surfaces.N)])
        )
    return 1.0 / (2.0 * np.linalg.norm(np.cross(*directions)))


def _near_gauss():
    """A double Gauss with its object at 500 mm, fields by object height."""
    lens = DoubleGauss()
    lens.updater.set_thickness(500.0, 0)
    lens.fields.set_type("object_height")
    for field, y in zip(lens.fields, (0.0, 35.0, 50.0), strict=True):
        field.y = y
    lens.updater.update_paraxial()
    return lens


# --- the number ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("make", "value"),
    [(_near_gauss, 5.9179), (_relay, 54.854), (CookeTriplet, 4.9782)],
    ids=["near double Gauss", "relay at -1", "triplet at infinity"],
)
def test_working_fno_is_that_of_the_traced_cone(make, value):
    """Mutations: the paraxial F/# given; the cap or another field read."""
    lens = make()
    got = _working(lens)
    assert got == pytest.approx(value, rel=1e-3)
    assert got == pytest.approx(_cone(lens), rel=1e-3)


def test_the_metric_row_and_its_basis():
    result = assess.evaluate_result(_relay(), ["working_fno", "fno"])
    working, paraxial = result["rows"]
    assert working["value"] == pytest.approx(54.854, rel=1e-3)
    assert working["basis"] == (
        "working F/# of the traced cone on axis at 0.5876 um"
    )
    assert (working["unit"], working["field"], working["why"]) == ("1", None, "")
    assert paraxial["value"] == pytest.approx(27.427, rel=1e-3)  # fno as before


def test_it_is_computed_on_numpy_and_restores_the_backend(set_test_backend):
    before = be.get_backend()
    with numpy_backend():
        lens = _relay()
    assert _working(lens) == pytest.approx(54.854, rel=1e-3)
    assert be.get_backend() == before


# --- the refusals -----------------------------------------------------------------


def _stop_height(lens):
    lens.trace_generic(Hx=0.0, Hy=0.0, Px=0.0, Py=1.0, wavelength=WL)
    return abs(_number(lens.surfaces.y[4]))


def _stopped(aperture_of):
    lens = _relay()
    lens.surfaces.surfaces[4].aperture = aperture_of(_stop_height(lens))
    return lens


def _one_ray_clipped():
    return _stopped(lambda h: RectangularAperture(-10.0, 10.0, -10.0, 0.9 * h))


def _x_ray_clipped():
    return _stopped(lambda h: RectangularAperture(-10.0, 0.9 * h, -10.0, 10.0))


def _all_clipped():
    return _stopped(lambda h: RadialAperture(r_max=0.5 * h))


def _glass_before_the_image():
    lens = _relay()
    lens.surfaces.surfaces[-2].material_post = IdealMaterial(n=1.5)
    return lens


def _glass_behind_the_image():
    lens = _relay()
    lens.surfaces.surfaces[-1].material_post = IdealMaterial(n=1.5)
    return lens


def _toroid(radius_y, radius_x=np.inf):
    """A lens with power along y, and along x with a radius_x."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=np.inf)
    lens.surfaces.add(
        index=1,
        surface_type="toroidal",
        radius_x=radius_x,
        radius_y=radius_y,
        thickness=5.0,
        material="N-BK7",
        is_stop=True,
    )
    lens.surfaces.add(index=2, thickness=90.0)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 10.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(WL, is_primary=True)
    return lens


def _plate():
    lens = Optic()
    lens.surfaces.add(index=0, thickness=np.inf)
    lens.surfaces.add(index=1, thickness=5.0, material="N-BK7", is_stop=True)
    lens.surfaces.add(index=2, thickness=50.0)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 10.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(WL, is_primary=True)
    return lens


_NOT_AIR = "the image space is not air"
_CLIPPED = "a marginal ray of the rim is clipped"
_COLLIMATED = "the beam is collimated"
_NO_SINGLE = "no single F/#: the rays of the rim leave at different angles"


@pytest.mark.parametrize(
    ("make", "why"),
    [
        (_one_ray_clipped, _CLIPPED),
        (_x_ray_clipped, _CLIPPED),
        (lambda: _toroid(50.0, 51.0), _NO_SINGLE),
        (_all_clipped, _CLIPPED),
        (_glass_before_the_image, _NOT_AIR),
        (_glass_behind_the_image, _NOT_AIR),
        (lambda: _toroid(50.0), _NO_SINGLE),
        (_plate, _COLLIMATED),
        # the roundoff of a collimated beam is no cone of unequal angles
        (lambda: _toroid(1e9), _COLLIMATED),
    ],
    ids=[
        "one ray clipped",
        "one x ray clipped",
        "rim sines 2 % apart",
        "all clipped",
        "glass before the image",
        "glass behind the image",
        "a cylinder",
        "collimated",
        "almost collimated, along y alone",
    ],
)
def test_a_lens_without_a_working_fno_is_refused_in_words(make, why):
    """Mutations: each check left out; the 1 % rule before "collimated"."""
    lens = make()
    with pytest.raises(design_metrics.MetricRefused) as info:
        _working(lens)
    assert str(info.value) == why
    row = design_metrics.measure(lens, _row("working_fno"), _spec())
    assert (row.value, row.why) == (None, why)


class _NoIndex(IdealMaterial):
    def n(self, wavelength, **kwargs):
        raise KeyError("no index")


@pytest.mark.parametrize(
    ("material", "air"),
    [
        (IdealMaterial(n=1.0009), True),
        (IdealMaterial(n=0.9991), True),
        (IdealMaterial(n=1.0011), False),
        (IdealMaterial(n=1.333), False),
        (IdealMaterial(n=math.nan), False),
        (IdealMaterial(n=math.inf), False),
        (_NoIndex(n=1.0), False),
    ],
    ids=["1.0009", "0.9991", "1.0011", "water", "NaN", "inf", "raises"],
)
def test_the_air_test(material, air):
    """Mutations: NaN or an index that raises read as air."""
    assert in_air(_relay(), material) is air


def test_rim_sines_half_a_percent_apart_are_one_cone():
    """Mutation: a spread of 0 asked for."""
    lens = _toroid(50.0, 50.25)
    lens.trace_generic(0.0, 0.0, np.array([0.0, 1.0]), np.array([1.0, 0.0]), WL)
    sy, sx = abs(lens.surfaces.M[-1][0]), abs(lens.surfaces.L[-1][1])
    assert 0.003 < abs(sy - sx) / max(sy, sx) < 0.007
    assert _working(lens) > 0


@pytest.mark.parametrize("name", ["x", "y", "z", "L", "M", "N"])
@pytest.mark.parametrize("ray", range(5))
def test_a_ray_that_is_not_finite_refuses(monkeypatch, ray, name):
    """Mutation: only some of the rays or numbers, or none, asked to be finite."""
    lens = _relay()
    trace = lens.trace_generic

    def broken(*args, **kwargs):
        rays = trace(*args, **kwargs)
        getattr(rays, name)[ray] = math.nan
        return rays

    monkeypatch.setattr(lens, "trace_generic", broken)
    with pytest.raises(design_metrics.MetricRefused, match="not finite"):
        _working(lens)


@pytest.mark.parametrize("what", ["trace_generic", "surfaces", "wavelength"])
def test_whatever_raises_is_a_refusal(monkeypatch, what):
    """Mutation: an error of Optiland's passed on to the caller."""
    lens = _relay()

    def fail(*args, **kwargs):
        raise IndexError("boom")

    if what == "trace_generic":
        monkeypatch.setattr(lens, "trace_generic", fail)
    elif what == "surfaces":
        monkeypatch.setattr(type(lens), "image_surface", property(fail))
    else:
        monkeypatch.setattr(type(lens), "primary_wavelength", property(fail))
    with pytest.raises(design_metrics.MetricRefused, match="IndexError: boom"):
        _working(lens)


def test_a_folded_lens_is_refused_by_the_metric(monkeypatch):
    """Mutation: working_fno measured on a fold as efl_mm and fno are."""
    monkeypatch.setattr(design_metrics, "fold_note", lambda lens: "folded")
    row = design_metrics.measure(_relay(), _row("working_fno"), _spec())
    assert (row.value, row.why) == (None, "folded")


def test_a_criteria_file_takes_no_field_fraction():
    row = {
        "id": "w",
        "metric": "working_fno",
        "class": "required",
        "field_fraction": 0.0,
        "comparator": "le",
        "threshold": 60.0,
        "sources": [{"section": "s", "quote": "q"}],
    }
    with pytest.raises(ValueError, match="scalar metric working_fno"):
        parse_criteria(json.dumps(_document([row])), source="c.json")


# --- what is taken ------------------------------------------------------------------


def _blocked_chief():
    return _stopped(lambda h: RadialAperture(r_max=10.0, r_min=0.5 * h))


def _with_tail(*rows):
    """The relay with ``rows`` in place of its last air space."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=D)
    front = [
        (129.94, 2.5, "SF2"),
        (44.64, 6.0, "N-BK7"),
        (-61.47, 10.0, "air"),
        (np.inf, 10.0, "air"),
        (61.47, 6.0, "N-BK7"),
        (-44.64, 2.5, "SF2"),
    ]
    for k, (radius, thickness, material) in enumerate([*front, *rows], start=1):
        lens.surfaces.add(
            index=k,
            radius=radius,
            thickness=thickness,
            material=material,
            is_stop=k == 4,
        )
    lens.surfaces.add(index=len(front) + len(rows) + 1)
    lens.set_aperture("EPD", 2.0)
    lens.fields.set_type("object_height")
    lens.fields.add(y=0.0)
    lens.fields.add(y=10.0)
    lens.wavelengths.add(WL, is_primary=True)
    lens.ray_tracer.set_aiming("robust")
    return lens


def _dummy_at_the_image():
    return _with_tail((-129.94, D, "air"), (np.inf, 0.0, "air"))


def _cover_glass():
    return _with_tail(
        (-129.94, D - 3.0, "air"), (np.inf, 1.0, "N-BK7"), (np.inf, 2.0, "air")
    )


def _real_air():
    lens = _relay()
    for surface in lens.surfaces.surfaces[-2:]:
        surface.material_post = IdealMaterial(n=1.00027)
    return lens


def _negative():
    lens = Optic()
    lens.surfaces.add(index=0, thickness=200.0)
    lens.surfaces.add(
        index=1, radius=-50.0, thickness=3.0, material="N-BK7", is_stop=True
    )
    lens.surfaces.add(index=2, radius=50.0, thickness=40.0)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 10.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(WL, is_primary=True)
    return lens


@pytest.mark.parametrize(
    "make",
    [_blocked_chief, _dummy_at_the_image, _cover_glass, _real_air, _negative],
    ids=["blocked chief ray", "dummy at the image", "cover glass", "real air", "neg."],
)
def test_usual_lenses_are_taken(make):
    """Mutations: a blocked chief ray clipped; a side test; vacuum only."""
    lens = make()
    value = _working(lens)
    assert value > 0
    assert value == pytest.approx(_cone(lens), rel=1e-3)


# --- thirteen metrics, and the warnings ----------------------------------------------


def test_there_are_13_metrics_6_of_them_scalar():
    assert len(METRICS) == 13 and len(SCALAR_METRICS) == 6
    assert "working_fno" in SCALAR_METRICS
    lens = CookeTriplet()
    assert len(assess.evaluate_result(lens, ["efl_mm"] * 13)["rows"]) == 13
    with pytest.raises(ValueError, match=r"^\[bad_input\] .*1 to 13"):
        assess.evaluate_result(lens, ["efl_mm"] * 14)
    assert "1 to 13 metric names" in " ".join(DesignSession.evaluate.__doc__.split())


def test_the_paraxial_fno_warning_names_working_fno():
    result = assess.evaluate_result(_relay(), ["fno"])
    assert result["warnings"] == [
        "paraxial_fno: this F/# is focal length over entrance pupil, not the working "
        "F/#, which differs at a finite object distance; working_fno gives the "
        "working one. Tell the user."
    ]


def _vignetted():
    """A fast singlet whose cone on axis depends much on the ray aiming."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=np.inf)
    lens.surfaces.add(index=1, radius=40.0, thickness=14.0, material="N-BK7")
    lens.surfaces.add(index=2, radius=-60.0, thickness=30.0)
    lens.surfaces.add(index=3, thickness=30.0, is_stop=True)
    lens.surfaces.add(index=4)
    lens.set_aperture("EPD", 26.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0, vx=0.3, vy=0.3)
    lens.fields.add(y=5.0, vx=0.3, vy=0.3)
    lens.wavelengths.add(WL, is_primary=True)
    lens.updater.update_paraxial()
    return lens


def _aiming_text(before, after):
    return (
        f"ray_aiming: {{name}} is {before:.3g}, but {after:.3g} "
        f"({100.0 * (after - before) / before:+.0f} %) with rays aimed at the real "
        "stop instead of the paraxial pupil (the default). Every other ray-traced "
        "{kind} of this lens uses the same rays. To measure with the real stop, call "
        'set_system with only handle and ray_aiming "iterative". Tell the user.'
    )


def _both_cones():
    aimed = _vignetted()
    aimed.ray_tracer.set_aiming("iterative")
    before, after = _working(_vignetted()), _working(aimed)
    assert abs(after - before) > 0.05 * before
    return before, after


def test_evaluate_warns_when_aiming_changes_working_fno():
    """Mutations: the scalar row skipped; no name without a field."""
    before, after = _both_cones()
    result = assess.evaluate_result(_vignetted(), ["working_fno"])
    assert result["rows"][0]["value"] == before
    assert result["warnings"] == [
        _aiming_text(before, after).format(name="working_fno", kind="value")
    ]


def test_grade_warns_when_aiming_changes_working_fno():
    before, after = _both_cones()
    lens = _vignetted()
    rows = [
        {
            "id": "speed",
            "metric": "working_fno",
            "class": "required",
            "comparator": "le",
            "threshold": 100.0,
            "sources": [{"section": "s", "quote": "q"}],
        }
    ]
    fno = _number(lens.paraxial.FNO())
    document = {
        "task_id": "aim",
        "system": {
            "aperture_type": "FNO",
            "aperture_value": fno,
            "aperture_rel_tol": 0.02,
            "field_type": "angle",
            "field_max_deg": 5.0,
            "field_rel_tol": 0.01,
            "wavelengths_um": [WL],
            "primary_wavelength_um": WL,
            "require_real_glass": False,
        },
        "criteria": rows,
    }
    result = assess.grade_result(lens, json.dumps(document).encode(), "c.json")
    assert result["rows"][0]["value"] == before, result["why"]
    assert result["warnings"] == [
        _aiming_text(before, after).format(
            name="criterion speed (working_fno)", kind="metric"
        )
    ]


def test_evaluate_names_working_fno_as_not_compared():
    """Mutation: a value that iterative aiming does not give passed over."""

    def make():
        lens = Optic()
        lens.surfaces.add(index=0, thickness=np.inf)
        lens.surfaces.add(index=1, radius=200.0, thickness=14.0, material="N-BK7")
        lens.surfaces.add(index=2, radius=-35.0, thickness=45.0)
        lens.surfaces.add(index=3, thickness=10.0, is_stop=True)
        lens.surfaces.add(index=4)
        lens.set_aperture("EPD", 40.0)
        lens.fields.set_type("angle")
        lens.fields.add(y=0.0, vx=0.3, vy=0.3)
        lens.fields.add(y=5.0, vx=0.3, vy=0.3)
        lens.wavelengths.add(WL, is_primary=True)
        lens.updater.update_paraxial()
        return lens

    aimed = make()
    aimed.ray_tracer.set_aiming("iterative")
    with pytest.raises(design_metrics.MetricRefused):
        _working(aimed)
    result = assess.evaluate_result(make(), ["working_fno"])
    assert result["rows"][0]["value"] == _working(make())
    (said,) = result["warnings"]
    assert "Not compared, iterative aiming gave no value: working_fno." in said


def test_a_change_under_the_diffraction_limit_is_still_said(monkeypatch):
    """Mutation: the Airy or wavefront limit silences working_fno too."""
    values = {"paraxial": 0.01, "iterative": 0.02}

    def measure(lens, criterion, system, **kwargs):
        value = values[lens.ray_tracer.ray_aiming_config["mode"]]
        return design_metrics.Measurement(value, "set")

    monkeypatch.setattr(design_metrics, "measure", measure)
    result = assess.evaluate_result(_vignetted(), ["working_fno"])
    assert [w for w in result["warnings"] if "working_fno is 0.01, but 0.02" in w]


# --- the F/# behind the color and aiming limits -----------------------------------------


@pytest.mark.parametrize(
    ("make", "factor"),
    [(_relay, "working"), (CookeTriplet, "paraxial"), (_glass_before_the_image, None)],
    ids=["near", "at infinity", "refused"],
)
def test_the_airy_radius(make, factor):
    """Mutations: paraxial at near; working at infinity; a refusal not 0.0."""
    lens = make()
    paraxial = _number(lens.paraxial.FNO())
    wl = float(lens.primary_wavelength)
    got = assess._airy_radius_um(lens)
    if factor is None:
        assert got == 0.0
    elif factor == "paraxial":
        assert got == 1.22 * wl * abs(paraxial)
    else:
        assert got == pytest.approx(2 * 1.22 * wl * paraxial, rel=1e-3)


@pytest.mark.parametrize(
    ("make", "factor"),
    [(_relay, "working"), (CookeTriplet, "paraxial"), (_glass_before_the_image, None)],
    ids=["near", "at infinity", "refused"],
)
def test_the_color_growth_in_airy_radii(monkeypatch, make, factor):
    """Mutations: paraxial at near; working at infinity; a refusal not None."""
    start, kept = make(), make()
    spreads = {id(start): 1.0, id(kept): 1000.0}
    monkeypatch.setattr(
        session_module, "chief_ray_color_spread", lambda lens: spreads[id(lens)]
    )
    got = session_module._color_growth(start, kept)
    if factor is None:
        assert got is None
        return
    wl = float(kept.primary_wavelength)
    paraxial = _number(kept.paraxial.FNO())
    radius = 1.22 * wl * (paraxial if factor == "paraxial" else 2 * paraxial)
    assert got[2] == pytest.approx(999.0 / radius, rel=1e-3)


class _Problem:
    def __init__(self):
        self.blocks = []

    def add_residual_block(self, block):
        assert isinstance(block, LateralColorBlock)
        self.blocks.append(block)


def _two_colors(lens):
    lens.wavelengths.add(_BLUE)
    return lens


def _color_weights(lens):
    problem = _Problem()
    merit = {"kind": "wavefront", "weight": 1.0}
    session_module._color_rows(problem, lens, merit)
    return [block.weight for block in problem.blocks]


@pytest.mark.parametrize(
    ("make", "factor"),
    [(_relay, "working"), (CookeTriplet, "paraxial"), (_glass_before_the_image, None)],
    ids=["near", "at infinity", "refused"],
)
def test_the_weights_of_the_color_rows(monkeypatch, make, factor):
    """Mutations: paraxial at near; working at infinity; fewer rows on refusal."""
    lens = make()
    if len(lens.wavelengths) == 1:
        _two_colors(lens)
    got = _color_weights(copy.deepcopy(lens))
    assert got
    # what the paraxial F/# alone gives
    monkeypatch.setattr(design_metrics, "working_fno", None)
    monkeypatch.setattr(session_module, "working_fno", None)
    monkeypatch.setattr(
        session_module.design_verify, "object_distance", lambda lens: math.inf
    )
    plain = _color_weights(lens)
    halved = 0.5 if factor == "working" else 1.0
    assert got == pytest.approx([halved * w for w in plain], rel=1e-3)


def test_a_paraxial_reading_that_raises_adds_no_color_rows(monkeypatch):
    def fail(self):
        raise ValueError("no F-number")

    monkeypatch.setattr(Paraxial, "FNO", fail)
    assert _color_weights(_two_colors(CookeTriplet())) == []
