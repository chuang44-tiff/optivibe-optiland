"""The chief-ray angle at the image: its value, its refusals, aiming and the skill."""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from optiland.materials import Material
from optiland.physical_apertures import RadialAperture
from optiland.samples.eyepieces import EyepieceErfle
from optiland.samples.lithography import UVProjectionLens
from optiland.samples.objectives import CookeTriplet

pytestmark = pytest.mark.usefixtures("numpy_entry")

from optivibe_optiland import assess  # noqa: E402
from optivibe_optiland.design import metrics as design_metrics  # noqa: E402
from optivibe_optiland.design.criteria import (  # noqa: E402
    METRICS,
    Criterion,
    SystemSpec,
)
from optivibe_optiland.design.fold import FOLD_FIX  # noqa: E402
from optivibe_optiland.design.metrics import measure  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

METRIC = "chief_ray_angle_deg"
SKILL_DIR = Path(__file__).parents[2] / "skills" / "optiland-design"
HEADING = "### Chief-ray angle at the sensor"
LOST = "the chief ray is lost"


def _crit(fraction=1.0, comparator="le", threshold=18.0):
    return Criterion(
        "cra", METRIC, fraction, {}, comparator, threshold, "required", (), ""
    )


def _measure(lens, fraction=1.0, comparator="le"):
    system = assess._system_from_lens(lens)
    return measure(lens, _crit(fraction, comparator), system)


def _value(lens, fraction=1.0, comparator="le"):
    result = _measure(lens, fraction, comparator)
    assert result.value is not None, result.why
    return result.value


def _ray(lens, hy, wavelength=None):
    """The chief ray traced here, at the lens's primary wavelength."""
    if wavelength is None:
        wavelength = float(lens.primary_wavelength)
    return lens.trace_generic(Hx=0.0, Hy=hy, Px=0.0, Py=0.0, wavelength=wavelength)


def _number(value):
    return float(np.ravel(value)[0])


def _angle_to_axis(lens, hy):
    return math.degrees(math.acos(min(1.0, abs(_number(_ray(lens, hy).N)))))


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _load(session, sample="CookeTriplet"):
    return session.load_lens(sample=sample)["handle"]


# --- the value ---------------------------------------------------------------


@pytest.mark.parametrize("hy", [0.0, 0.7, 1.0])
def test_the_value_is_the_angle_of_the_chief_ray_of_the_primary(hy):
    lens = CookeTriplet()
    expected = _angle_to_axis(lens, hy) if hy else 0.0
    assert _value(lens, hy) == pytest.approx(expected, abs=1e-6)


def test_on_a_curved_image_the_angle_is_to_the_surface_normal():
    lens = CookeTriplet()
    radius = -60.0
    lens.updater.set_radius(radius, len(lens.surfaces) - 1)
    ray = _ray(lens, 1.0)
    point = np.array([_number(v) for v in (ray.x, ray.y, ray.z)])
    centre = np.array([0.0, 0.0, _number(lens.image_surface.geometry.cs.z) + radius])
    normal = (point - centre) / np.linalg.norm(point - centre)
    direction = np.array([_number(v) for v in (ray.L, ray.M, ray.N)])
    expected = math.degrees(math.acos(abs(direction @ normal)))
    assert expected < 3.0 < _angle_to_axis(lens, 1.0)

    assert _value(lens) == pytest.approx(expected, abs=1e-6)


def test_inside_a_medium_the_angle_and_the_basis_are_of_that_medium():
    lens = CookeTriplet()
    air = _measure(lens)
    assert "inside" not in air.basis
    assert air.basis.endswith(
        "angle between the chief ray and the normal of the image surface at 0.55 um"
    )
    # F2: 1.633 at 0.48 um, 1.624 at the primary 0.55 um, 1.615 at 0.65 um
    glass = Material("F2", "schott")
    lens.surfaces[len(lens.surfaces) - 2].material_post = glass
    index = _number(glass.n(0.55))
    # the ray leaves the image surface into air again, so Snell gives the inside
    outside = math.radians(_angle_to_axis(lens, 1.0))
    inside = math.degrees(math.asin(math.sin(outside) / index))

    result = _measure(lens)

    assert result.value == pytest.approx(inside, abs=1e-6)
    assert result.basis.endswith(", inside the last medium of index 1.624")


def _clipped():
    lens = CookeTriplet()
    lens.surfaces[len(lens.surfaces) - 3].aperture = RadialAperture(r_max=0.5)
    return lens


def _missed():
    lens = CookeTriplet()
    lens.updater.set_radius(-5.0, len(lens.surfaces) - 1)
    return lens


@pytest.mark.parametrize("make", [_clipped, _missed], ids=["clipped", "missed"])
def test_a_lost_chief_ray_is_refused(make):
    result = _measure(make())
    assert result.value is None
    assert LOST in result.why


def test_the_worst_of_the_grid_can_be_an_inner_field():
    lens = EyepieceErfle()
    lens.ray_tracer.set_aiming("robust")
    system = assess._system_from_lens(lens)
    values = {f: _value(lens, f) for f in system.field_grid}
    assert max(values, key=values.get) == 0.8
    assert values[0.8] > values[1.0] + 0.2

    worst = _measure(lens, None)

    assert worst.value == values[0.8]
    assert worst.basis.startswith("worst over the field grid at fraction 0.8:")


def test_the_axis_counts_in_the_worst_of_the_grid():
    result = _measure(CookeTriplet(), None, "ge")
    assert result.value == pytest.approx(0.0, abs=1e-6)
    assert result.basis.startswith("worst over the field grid at fraction 0:")


def _turned(degrees):
    lens = CookeTriplet()
    lens.image_surface.geometry.cs.rx = np.array(math.radians(degrees))
    return lens


def test_an_image_turned_too_far_is_refused_as_folded():
    result = _measure(_turned(10.0))
    assert result.value is None
    assert "turned 10.0 degrees from the z axis" in result.why
    assert result.fix == FOLD_FIX


@pytest.mark.parametrize("degrees", [5.0, -5.0])
def test_on_a_slightly_turned_image_the_axis_reads_the_turn(degrees):
    assert _value(_turned(degrees), 0.0) == pytest.approx(5.0, abs=1e-6)


@pytest.mark.parametrize("degrees", [5.0, -5.0])
def test_on_a_slightly_turned_image_a_field_moves_by_the_turn(degrees):
    straight = _value(CookeTriplet())
    assert _value(_turned(degrees)) == pytest.approx(straight + degrees, abs=1e-6)


# --- the tools ---------------------------------------------------------------


def _file(session, *rows, epd=10.0):
    system = {
        "aperture_type": "EPD",
        "aperture_value": epd,
        "aperture_rel_tol": 0.02,
        "field_type": "angle",
        "field_max_deg": 20.0,
        "field_rel_tol": 0.005,
        "wavelengths_um": [0.48, 0.55, 0.65],
        "primary_wavelength_um": 0.55,
    }
    criteria = [
        {
            "id": f"row{index}",
            "metric": METRIC,
            "class": "required",
            "comparator": "le",
            "threshold": threshold,
            "field_fraction": fraction,
            "sources": [{"section": "acceptance", "quote": "synthetic"}],
        }
        for index, (fraction, threshold) in enumerate(rows)
    ]
    document = {"task_id": "synthetic-angle", "system": system, "criteria": criteria}
    (session.root / "angle.json").write_text(json.dumps(document), encoding="utf-8")
    return "angle.json"


def test_grade_holds_a_limit_on_the_angle(session):
    handle = _load(session)
    result = session.grade(handle, _file(session, (None, 18.0), (None, 20.0)))

    low, high = result["rows"]
    assert low["value"] == pytest.approx(19.32, abs=0.01)
    assert (low["verdict"], high["verdict"]) == ("fail", "pass")
    assert result["verdict"] == "fail"


def test_on_a_zoom_the_position_asked_for_is_measured(session):
    handle = _load(session)
    lens = copy.deepcopy(session._get(handle))
    positions = []
    expected = []
    for name, gap in (("wide", 4.75041), ("tele", 7.0)):
        lens.updater.set_thickness(gap, 4)
        lens.updater.image_solve()
        focus = _number(lens.surfaces[6].thickness)
        positions.append({"name": name, "gaps": {"4": gap, "6": focus}})
        expected.append(_angle_to_axis(lens, 1.0))
    assert abs(expected[1] - expected[0]) > 0.3
    session.set_zoom(handle, positions)

    (row,) = session.evaluate(handle, [METRIC], fields=[1.0], position=1)["rows"]
    graded = session.grade(handle, _file(session, (1.0, 45.0)), position=1)

    assert row["value"] == pytest.approx(expected[1], abs=1e-6)
    assert row["unit"] == "deg"
    assert graded["rows"][0]["value"] == row["value"]


# --- ray aiming --------------------------------------------------------------

# The UV projection sample is telecentric in object space, which evaluate and
# grade refuse, so it is measured and compared through the helpers they use.
UV = SystemSpec(
    aperture_type="objectNA",
    aperture_value=0.133,
    aperture_rel_tol=0.02,
    field_type="object_height",
    field_max_deg=None,
    field_max_mm=48.0,
    object_distance_mm=110.85883544,
    object_distance_rel_tol=0.01,
    field_rel_tol=0.005,
    wavelengths_um=(0.248,),
    primary_wavelength_um=0.248,
    wavelength_weights=(1.0,),
)


def _uv_warning(mode):
    lens = UVProjectionLens()
    lens.ray_tracer.set_aiming(mode)
    result = measure(lens, _crit(), UV)
    warning = assess._aiming_warning(lens, UV, [(_crit(), result.value, "edge")])
    return result.value, warning


def test_the_aiming_warning_says_both_angles_of_a_limit_judged_wrong():
    paraxial, warning = _uv_warning("paraxial")
    real, silent = _uv_warning("robust")

    assert paraxial == pytest.approx(3.63, abs=0.01) and paraxial <= 18.0
    assert real == pytest.approx(18.55, abs=0.01) and real > 18.0
    assert silent is None
    assert warning.startswith(
        f"ray_aiming: criterion edge ({METRIC}) is {paraxial:.3g} deg, but "
        f"{real:.3g} deg ("
    )


@pytest.mark.parametrize(
    ("before", "after", "said"),
    [
        (0.5, 0.25, True),
        (0.25, 0.5, True),
        (0.499, 0.25, False),
        (0.25, 0.499, False),
    ],
)
def test_two_angles_under_half_a_degree_are_silent(
    session, monkeypatch, before, after, said
):
    handle = _load(session)
    session._get(handle).ray_tracer.set_aiming("paraxial")

    def fake(lens, criterion, system, **kwargs):
        aimed = lens.ray_tracer.ray_aiming_config["mode"] != "paraxial"
        return design_metrics.Measurement(after if aimed else before, "set")

    monkeypatch.setattr(design_metrics, "measure", fake)
    warnings = session.evaluate(handle, [METRIC], fields=[1.0])["warnings"]

    assert [w.startswith("ray_aiming:") for w in warnings] == ([True] if said else [])


# --- the set and its texts ---------------------------------------------------


def test_the_tool_takes_17_metrics_with_this_one_and_refuses_18(session):
    handle = _load(session)
    names = ["efl_mm"] * 16 + [METRIC]
    rows = session.evaluate(handle, names, fields=[1.0])["rows"]
    assert len(METRICS) == len(rows) == 17
    assert rows[-1]["unit"] == "deg" and rows[-1]["value"] is not None
    with pytest.raises(ValueError, match=r"^\[bad_input\] .*1 to 17"):
        session.evaluate(handle, [*names, "efl_mm"])


def test_the_text_of_evaluate_names_the_metric():
    text = " ".join(DesignSession.evaluate.__doc__.split())
    listed = text.split("metrics: 1 to 17 metric names")[1].split("fields:")[0]
    assert f"``{METRIC}``" in listed
    assert f"``{METRIC}``" in text.split("Args:")[0]
    assert (
        f"``{METRIC}`` is the angle between the chief ray and the normal of the "
        "image surface, at the primary wavelength." in text
    )


@pytest.mark.parametrize("tool", [DesignSession.evaluate, DesignSession.grade])
def test_the_ray_aiming_text_names_the_chief_ray_angle(tool):
    assert "a chief-ray angle" in " ".join(tool.__doc__.split())


def test_the_text_of_evaluate_result_says_the_count():
    text = " ".join(assess.evaluate_result.__doc__.split())
    assert "1 to 17 names" in text and "1 to 17 strings" in text


# --- the skill ---------------------------------------------------------------


def _skill_section():
    path = SKILL_DIR / "references" / "merit-and-optimization.md"
    text = path.read_text(encoding="utf-8")
    return text.split(HEADING + "\n")[1].split("\n### ")[0]


def _edge_angle_after(session, operands):
    handle = _load(session)
    radii = [{"type": "reciprocal_radius", "surface": i} for i in range(1, 7)]
    session.optimize(
        handle,
        radii,
        [{"name": "f2", "target": 50, "weight": 1}, *operands],
        default_merit={"kind": "spot"},
        maxiter=60,
    )
    return _value(session._get(handle))


def test_the_skill_row_holds_the_angle_at_the_edge(tmp_path):
    (block,) = re.findall(r"^```json\n(.*?)^```", _skill_section(), re.M | re.S)
    example = json.loads(block)
    wavelength = example.get("wavelength")
    assert isinstance(wavelength, int | float) and wavelength > 0
    row = example | {"wavelength": float(CookeTriplet().primary_wavelength)}

    assert _edge_angle_after(DesignSession(tmp_path), [row]) <= 18.0
    assert _edge_angle_after(DesignSession(tmp_path), []) > 19.0


def test_the_skill_section_says_how_to_fill_in_the_row():
    text = " ".join(_skill_section().split())
    for words in ("the primary one, in um", "`position`", "`field_fraction` null"):
        assert words in text
