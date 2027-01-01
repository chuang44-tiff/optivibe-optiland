from __future__ import annotations

import copy
import dataclasses
import json
import math
from types import MappingProxyType

import pytest

from optivibe_optiland.design.criteria import (
    FIELD_GRID,
    METRICS,
    SCALAR_METRICS,
    Criteria,
    Criterion,
    Source,
    SystemSpec,
    load_criteria,
)

GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def _row(**kw):
    row = {
        "id": "r",
        "metric": "mtf_poly",
        "field_fraction": 0.0,
        "sample": {"frequency_lpmm": 20},
        "comparator": "ge",
        "threshold": 0.4,
        "class": "required",
        "sources": [
            {"section": "acceptance", "quote": "synthetic contrast requirement"}
        ],
        "note": "n",
    }
    row.update(kw)
    return row


@pytest.fixture
def raw():
    return {
        "task_id": "t1",
        "system": {
            "aperture_type": "FNO",
            "aperture_value": 6.0,
            "aperture_rel_tol": 0.02,
            "field_type": "angle",
            "field_max_deg": 12.0,
            "field_rel_tol": 0.005,
            "wavelengths_um": [0.4861, 0.5876, 0.6563],
            "primary_wavelength_um": 0.5876,
            "field_grid": GRID,
            "require_real_glass": True,
        },
        "criteria": [
            _row(id="mtf0"),
            _row(
                id="efl",
                metric="efl_mm",
                field_fraction=None,
                sample={},
                comparator="within",
                threshold=[79.2, 80.8],
                sources=[
                    {"section": "specification", "quote": "synthetic length statement"},
                    {"section": "acceptance", "quote": "synthetic length tolerance"},
                ],
            ),
            _row(
                id="wfe",
                metric="rms_wfe_waves",
                sample={},
                comparator="le",
                threshold=0.09,
                sources=[
                    {
                        "section": "acceptance",
                        "quote": "synthetic wavefront requirement",
                    }
                ],
            ),
            _row(
                id="n",
                metric="element_count",
                field_fraction=None,
                sample={},
                comparator=None,
                threshold=None,
                **{"class": "not_graded"},
            ),
        ],
        "approved_by": None,
    }


def _write(tmp_path, data, name="c.json"):
    p = tmp_path / name
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def _load(tmp_path, data):
    return load_criteria(_write(tmp_path, data))


def test_load_roundtrip(tmp_path, raw):
    c = _load(tmp_path, raw)
    assert isinstance(c, Criteria)
    assert c.task_id == "t1"
    assert c.approved_by is None
    assert c.system == SystemSpec(
        aperture_type="FNO",
        aperture_value=6.0,
        aperture_rel_tol=0.02,
        field_type="angle",
        field_max_deg=12.0,
        field_rel_tol=0.005,
        wavelengths_um=(0.4861, 0.5876, 0.6563),
        primary_wavelength_um=0.5876,
        wavelength_weights=(1.0, 1.0, 1.0),
        wavelength_tol_um=5e-4,
        field_grid=FIELD_GRID,
        require_real_glass=True,
    )
    mtf, efl, wfe, ng = c.criteria
    assert mtf == Criterion(
        id="mtf0",
        metric="mtf_poly",
        field_fraction=0.0,
        sample=MappingProxyType({"frequency_lpmm": 20.0}),
        comparator="ge",
        threshold=0.4,
        klass="required",
        sources=(Source("acceptance", "synthetic contrast requirement"),),
        note="n",
    )
    assert efl.field_fraction is None
    assert efl.threshold == (79.2, 80.8)
    assert efl.comparator == "within"
    assert len(efl.sources) == 2
    assert wfe.sample["wavelength"] == "primary"
    assert ng.klass == "not_graded"
    assert ng.comparator is None and ng.threshold is None
    assert ng.field_fraction is None


def test_constants():
    assert FIELD_GRID == (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    assert {
        "efl_mm",
        "fno",
        "working_fno",
        "bfd_mm",
        "total_track_mm",
        "min_edge_glass_mm",
        "min_center_glass_mm",
        "min_center_air_mm",
        "min_edge_air_mm",
    } == SCALAR_METRICS
    assert {
        "efl_mm",
        "fno",
        "working_fno",
        "mtf_poly",
        "rms_wfe_waves",
        "rms_wfe_poly_waves",
        "rms_spot_um",
        "distortion_pct",
        "lateral_color_um",
        "relative_illumination",
        "chief_ray_angle_deg",
        "bfd_mm",
        "total_track_mm",
        "min_edge_glass_mm",
        "min_center_glass_mm",
        "min_center_air_mm",
        "min_edge_air_mm",
    } == METRICS


def test_explicit_weights_and_tolerance_load(tmp_path, raw):
    raw["system"]["wavelength_weights"] = [1, 2, 1]
    raw["system"]["wavelength_tol_um"] = 1e-3
    c = _load(tmp_path, raw)
    assert c.system.wavelength_weights == (1.0, 2.0, 1.0)
    assert c.system.wavelength_tol_um == 1e-3


def test_omitted_field_grid_defaults(tmp_path, raw):
    del raw["system"]["field_grid"]
    assert _load(tmp_path, raw).system.field_grid == FIELD_GRID


def test_dataclasses_are_frozen(tmp_path, raw):
    c = _load(tmp_path, raw)
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.task_id = "x"
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.system.aperture_value = 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.criteria[0].metric = "x"
    with pytest.raises(TypeError):
        c.criteria[0].sample["x"] = 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.criteria[0].sources[0].quote = "x"
    with pytest.raises(TypeError):
        c.criteria[3].sample["x"] = 1


@pytest.mark.parametrize("frac", [1.2, -0.1])
def test_rejects_field_fraction_out_of_range(tmp_path, raw, frac):
    raw["criteria"][0]["field_fraction"] = frac
    with pytest.raises(ValueError):
        _load(tmp_path, raw)


@pytest.mark.parametrize("metric", sorted(SCALAR_METRICS))
def test_scalar_metric_rejects_field_fraction(tmp_path, raw, metric):
    raw["criteria"][1]["metric"] = metric
    raw["criteria"][1]["field_fraction"] = 0.7
    with pytest.raises(ValueError, match=metric):
        _load(tmp_path, raw)


@pytest.mark.parametrize("metric", sorted(SCALAR_METRICS))
def test_scalar_rule_not_applied_to_not_graded_rows(tmp_path, raw, metric):
    raw["criteria"][3]["metric"] = metric
    raw["criteria"][3]["field_fraction"] = 0.7
    assert _load(tmp_path, raw).criteria[3].field_fraction == 0.7


def test_not_graded_row_skips_metric_specific_sample_rules(tmp_path, raw):
    raw["criteria"][3]["metric"] = "mtf_poly"
    raw["criteria"][3]["sample"] = {}
    c = _load(tmp_path, raw).criteria[3]
    assert dict(c.sample) == {}


def test_target_row_loads(tmp_path, raw):
    raw["criteria"][0]["class"] = "target"
    assert _load(tmp_path, raw).criteria[0].klass == "target"


@pytest.mark.parametrize(
    "change",
    [
        {"comparator": None},
        {"threshold": None},
        {"threshold": [1, 2]},
        {"metric": "efl_mm", "field_fraction": 0.7},
        {"sample": {}},
    ],
    ids=[
        "no_comparator",
        "no_threshold",
        "pair_for_ge",
        "scalar_with_fraction",
        "no_frequency",
    ],
)
def test_target_rows_get_graded_validation(tmp_path, raw, change):
    raw["criteria"][0]["class"] = "target"
    raw["criteria"][0].update(change)
    with pytest.raises(ValueError):
        _load(tmp_path, raw)


@pytest.mark.parametrize("apt,value", [("EPD", 12.5), ("FNO", 2.8)])
def test_aperture_types_roundtrip(tmp_path, raw, apt, value):
    raw["system"]["aperture_type"] = apt
    raw["system"]["aperture_value"] = value
    s = _load(tmp_path, raw).system
    assert (s.aperture_type, s.aperture_value) == (apt, value)


def test_require_real_glass_false_and_default(tmp_path, raw):
    raw["system"]["require_real_glass"] = False
    assert _load(tmp_path, raw).system.require_real_glass is False
    del raw["system"]["require_real_glass"]
    assert _load(tmp_path, raw).system.require_real_glass is True


def test_bool_is_not_a_number(tmp_path, raw):
    raw["system"]["aperture_value"] = True
    with pytest.raises(ValueError):
        _load(tmp_path, raw)
    raw["system"]["aperture_value"] = 6.0
    raw["criteria"][0]["threshold"] = True
    with pytest.raises(ValueError):
        _load(tmp_path, raw)


def test_rejects_overflow_inside_not_graded_sample(tmp_path, raw):
    not_graded = next(r for r in raw["criteria"] if r["class"] == "not_graded")
    not_graded["sample"] = {"x": "OVERFLOW_MARKER"}
    p = _write(tmp_path, raw)
    text = p.read_text()
    assert text.count('"OVERFLOW_MARKER"') == 1
    p.write_text(text.replace('"OVERFLOW_MARKER"', "1e999"))
    with pytest.raises(ValueError, match="finite"):
        load_criteria(p)


def test_rejects_unknown_comparator(tmp_path, raw):
    raw["criteria"][0]["comparator"] = "gt"
    with pytest.raises(ValueError):
        _load(tmp_path, raw)


def test_unknown_metric_loads_but_flags(tmp_path, raw):
    raw["criteria"][0]["metric"] = "strehl"
    c = _load(tmp_path, raw)
    assert c.criteria[0].metric == "strehl"
    assert c.criteria[0].metric not in METRICS


@pytest.mark.parametrize("bad", [1.0, [2, 1], [1, 1], [1, 2, 3]])
def test_within_needs_ordered_pair(tmp_path, raw, bad):
    raw["criteria"][1]["threshold"] = bad
    with pytest.raises(ValueError):
        _load(tmp_path, raw)


@pytest.mark.parametrize("comparator", ["ge", "le"])
def test_ge_le_reject_pair_threshold(tmp_path, raw, comparator):
    raw["criteria"][0]["comparator"] = comparator
    raw["criteria"][0]["threshold"] = [1, 2]
    with pytest.raises(ValueError):
        _load(tmp_path, raw)


@pytest.mark.parametrize("missing", ["comparator", "threshold"])
def test_graded_needs_comparator_and_threshold(tmp_path, raw, missing):
    raw["criteria"][0][missing] = None
    with pytest.raises(ValueError):
        _load(tmp_path, raw)


@pytest.mark.parametrize("field,value", [("comparator", "ge"), ("threshold", 0.5)])
def test_not_graded_rejects_threshold(tmp_path, raw, field, value):
    raw["criteria"][3][field] = value
    with pytest.raises(ValueError):
        _load(tmp_path, raw)


def test_rejects_empty_criteria(tmp_path, raw):
    raw["criteria"] = []
    with pytest.raises(ValueError):
        _load(tmp_path, raw)


@pytest.mark.parametrize(
    "sources",
    [[], [{"section": "", "quote": "q"}], [{"section": "acceptance", "quote": ""}]],
)
def test_rejects_empty_sources(tmp_path, raw, sources):
    raw["criteria"][0]["sources"] = sources
    with pytest.raises(ValueError):
        _load(tmp_path, raw)


@pytest.mark.parametrize(
    "grid",
    [
        [0.0, 0.5, 0.3, 1.0],
        [0.0, 0.5, 0.5, 1.0],
        [0.0, 0.5, 1.5],
        [-0.1, 0.5, 1.0],
        [0.0, 0.5, 0.9],
        [],
    ],
    ids=[
        "unsorted",
        "duplicate",
        "out_of_range_high",
        "out_of_range_low",
        "missing_one",
        "empty",
    ],
)
def test_field_grid_invariants(tmp_path, raw, grid):
    raw["system"]["field_grid"] = grid
    with pytest.raises(ValueError):
        _load(tmp_path, raw)


def test_require_real_glass_is_bool(tmp_path, raw):
    raw["system"]["require_real_glass"] = "yes"
    with pytest.raises(ValueError):
        _load(tmp_path, raw)


@pytest.mark.parametrize(
    "value,ok", [(None, True), ("owner", True), ("", False), (5, False)]
)
def test_approved_by_values(tmp_path, raw, value, ok):
    raw["approved_by"] = value
    if ok:
        assert _load(tmp_path, raw).approved_by == value
    else:
        with pytest.raises(ValueError):
            _load(tmp_path, raw)


@pytest.mark.parametrize(
    "path,value,match",
    [
        (("criteria", 0, "class"), "optional", None),
        (("system", "aperture_type"), "NA", None),
        (("system", "field_type"), "x_angle", "supported scope"),
    ],
)
def test_rejects_bad_enums(tmp_path, raw, path, value, match):
    target = raw
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError, match=match):
        _load(tmp_path, raw)


@pytest.mark.parametrize(
    "value,ok", [("primary", True), ("worst", True), ("blue", False)]
)
def test_wavelength_sample_values(tmp_path, raw, value, ok):
    raw["criteria"][2]["sample"] = {"wavelength": value}
    if ok:
        assert _load(tmp_path, raw).criteria[2].sample["wavelength"] == value
    else:
        with pytest.raises(ValueError):
            _load(tmp_path, raw)


@pytest.mark.parametrize("sample", [{}, {"frequency_lpmm": 0}, {"frequency_lpmm": -5}])
def test_mtf_needs_positive_frequency(tmp_path, raw, sample):
    raw["criteria"][0]["sample"] = sample
    with pytest.raises(ValueError):
        _load(tmp_path, raw)


def _set(raw, where, value):
    kind, *rest = where
    if kind == "system":
        raw["system"][rest[0]] = value
    elif kind == "wavelength":
        raw["system"]["wavelengths_um"][0] = value
        raw["system"]["primary_wavelength_um"] = raw["system"]["wavelengths_um"][1]
    elif kind == "weight":
        raw["system"]["wavelength_weights"] = [1.0, value, 1.0]
    else:
        raw["criteria"][0][rest[0]] = value


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize(
    "where",
    [
        ("system", "aperture_value"),
        ("criterion", "threshold"),
        ("criterion", "field_fraction"),
        ("wavelength",),
        ("weight",),
    ],
)
def test_rejects_non_finite(tmp_path, raw, where, bad):
    _set(raw, where, bad)
    with pytest.raises(ValueError):
        _load(tmp_path, raw)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_rejects_non_finite_frequency(tmp_path, raw, bad):
    raw["criteria"][0]["sample"] = {"frequency_lpmm": bad}
    with pytest.raises(ValueError):
        _load(tmp_path, raw)


def test_rejects_overflowing_literal(tmp_path, raw):
    p = _write(tmp_path, raw)
    p.write_text(
        p.read_text().replace('"aperture_value": 6.0', '"aperture_value": 1e999')
    )
    with pytest.raises(ValueError):
        load_criteria(p)


@pytest.mark.parametrize(
    "where,value",
    [
        (("system", "aperture_value"), 0),
        (("system", "field_max_deg"), -1),
        (("wavelength",), 0),
        (("system", "aperture_rel_tol"), -0.01),
        (("system", "field_rel_tol"), -0.01),
        (("system", "wavelength_tol_um"), -1e-4),
    ],
)
def test_rejects_non_positive_physical(tmp_path, raw, where, value):
    _set(raw, where, value)
    with pytest.raises(ValueError):
        _load(tmp_path, raw)


def test_rejects_empty_wavelengths(tmp_path, raw):
    raw["system"]["wavelengths_um"] = []
    with pytest.raises(ValueError):
        _load(tmp_path, raw)


def test_primary_must_be_listed(tmp_path, raw):
    raw["system"]["primary_wavelength_um"] = 0.55
    with pytest.raises(ValueError, match="primary"):
        _load(tmp_path, raw)


def test_primary_within_tolerance_loads(tmp_path, raw):
    raw["system"]["primary_wavelength_um"] = 0.5877
    assert _load(tmp_path, raw).system.primary_wavelength_um == 0.5877


@pytest.mark.parametrize("weights", [[1, 1], [1, -1, 1], [0, 0, 0]])
def test_weights_length_and_sign(tmp_path, raw, weights):
    raw["system"]["wavelength_weights"] = weights
    with pytest.raises(ValueError):
        _load(tmp_path, raw)


def test_rejects_duplicate_ids(tmp_path, raw):
    raw["criteria"][1]["id"] = raw["criteria"][0]["id"]
    with pytest.raises(ValueError, match="duplicate"):
        _load(tmp_path, raw)


def test_rejects_unknown_keys(tmp_path, raw):
    raw["system"]["wavelength_weight"] = [1, 1, 1]
    with pytest.raises(ValueError, match="unknown"):
        _load(tmp_path, raw)


def test_rejects_non_object_and_bad_json(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("[1, 2]")
    with pytest.raises(ValueError):
        load_criteria(p)
    p.write_text("{not json")
    with pytest.raises(ValueError):
        load_criteria(p)


def test_loading_does_not_mutate_input_and_is_pure(tmp_path, raw):
    before = copy.deepcopy(raw)
    _load(tmp_path, raw)
    assert raw == before
    assert math.isfinite(_load(tmp_path, raw).system.aperture_value)


_TOP_KEYS = "approved_by, criteria, system, task_id"
_CRITERION_KEYS = (
    "class, comparator, field_fraction, id, metric, note, sample, sources, threshold"
)
_SYSTEM_KEYS = (
    "aperture_rel_tol, aperture_type, aperture_value, field_grid, field_max_deg, "
    "field_max_mm, field_rel_tol, field_type, object_distance_mm, "
    "object_distance_rel_tol, primary_wavelength_um, "
    "require_real_glass, rim, wavelength_tol_um, wavelength_weights, wavelengths_um"
)


@pytest.mark.parametrize(
    ("spot", "text"),
    [
        (
            lambda raw: raw["criteria"][0],
            "criteria[0]: unknown key(s) ['klass', 'zz']; the keys are "
            + _CRITERION_KEYS,
        ),
        (
            lambda raw: raw,
            "criteria file: unknown key(s) ['klass', 'zz']; the keys are " + _TOP_KEYS,
        ),
        (
            lambda raw: raw["system"],
            "system: unknown key(s) ['klass', 'zz']; the keys are " + _SYSTEM_KEYS,
        ),
        (
            lambda raw: raw["criteria"][0]["sources"][0],
            "criteria[mtf0].sources[0]: unknown key(s) ['klass', 'zz']; the keys are "
            "quote, section",
        ),
    ],
    ids=["criterion", "top", "system", "source"],
)
def test_an_unknown_key_is_refused_with_the_keys(tmp_path, raw, spot, text):
    spot(raw).update({"zz": 1, "klass": 1})
    with pytest.raises(ValueError) as info:
        _load(tmp_path, raw)
    assert str(info.value) == text


def test_an_unknown_key_where_none_is_taken(tmp_path, raw):
    raw["criteria"][0]["metric"] = "rms_wfe_poly_waves"
    with pytest.raises(ValueError) as info:
        _load(tmp_path, raw)
    assert str(info.value) == (
        "criteria[mtf0].sample: unknown key(s) ['frequency_lpmm']; it takes no keys"
    )


# --- the full field by paraxial image height -------------------------------------


def _by_height(raw, **changes):
    system = raw["system"]
    del system["field_max_deg"]
    system["field_type"] = "paraxial_image_height"
    system["field_max_mm"] = 8.0
    system.update(changes)
    return raw


def test_a_height_file_loads(tmp_path, raw):
    """Mutations: field_type left "angle"; field_max_deg set to the mm value."""
    system = _load(tmp_path, _by_height(raw)).system
    assert system.field_type == "paraxial_image_height"
    assert system.field_max_mm == 8.0
    assert system.field_max_deg is None
    assert (system.field_max, system.field_unit) == (8.0, "mm")


def test_an_angle_file_has_no_mm(tmp_path, raw):
    system = _load(tmp_path, raw).system
    assert (system.field_type, system.field_max_deg) == ("angle", 12.0)
    assert system.field_max_mm is None


_HEIGHT_TAKES = (
    "system: a paraxial_image_height field takes field_max_mm, not field_max_deg"
)
_ANGLE_TAKES = "system: an angle field takes field_max_deg, not field_max_mm"
_GONE = object()


@pytest.mark.parametrize(
    ("height", "changes", "text"),
    [
        (True, {"field_max_mm": _GONE}, "system: missing key 'field_max_mm'"),
        (True, {"field_max_mm": 0}, "system: aperture_value and field_max_mm"),
        (True, {"field_max_mm": -1}, "system: aperture_value and field_max_mm"),
        (True, {"field_max_mm": "8"}, "field_max_mm: expected a number, got '8'"),
        (True, {"field_max_mm": True}, "field_max_mm: expected a number, got True"),
        (True, {"field_max_mm": None}, "field_max_mm: expected a number, got None"),
        (False, {"field_max_deg": _GONE}, "system: missing key 'field_max_deg'"),
        (False, {"field_max_deg": 0}, "system: aperture_value and field_max_deg"),
        (True, {"field_max_deg": 12.0}, _HEIGHT_TAKES),
        (True, {"field_max_deg": None}, _HEIGHT_TAKES),
        (True, {"field_max_deg": 12.0, "field_max_mm": _GONE}, _HEIGHT_TAKES),
        (False, {"field_max_mm": 8.0}, _ANGLE_TAKES),
        (False, {"field_max_mm": None}, _ANGLE_TAKES),
        (False, {"field_max_mm": 8.0, "field_max_deg": _GONE}, _ANGLE_TAKES),
    ],
)
def test_a_full_field_in_the_wrong_form_is_refused(
    tmp_path, raw, height, changes, text
):
    """Mutations: the other key looked at by its value; the right key asked first;
    one fixed name in the message; 0 allowed.
    """
    if height:
        _by_height(raw)
    for key, value in changes.items():
        if value is _GONE:
            del raw["system"][key]
        else:
            raw["system"][key] = value
    with pytest.raises(ValueError) as info:
        _load(tmp_path, raw)
    message = str(info.value)
    if text.startswith("system: aperture_value and"):
        assert message == f"{text} must be > 0"
    else:
        assert message == text


def test_an_infinite_height_is_refused_while_the_file_is_read(tmp_path, raw):
    with pytest.raises(ValueError, match="non-finite number"):
        _load(tmp_path, _by_height(raw, field_max_mm=float("inf")))


@pytest.mark.parametrize("kind", ["x_angle", "ObjectHeightField", ["angle"]])
def test_another_field_type_is_refused_with_the_four_names(tmp_path, raw, kind):
    raw["system"]["field_type"] = kind
    with pytest.raises(ValueError) as info:
        _load(tmp_path, raw)
    assert str(info.value) == (
        f"system.field_type {kind!r} is outside the supported scope (field_type 'angle', "
        "'paraxial_image_height', 'object_height' or 'real_image_height')"
    )


# --- system.rim ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "margin", "ratio"),
    [
        ({"margin_mm": 0.5}, 0.5, 1.0),
        ({"ratio": 0.9}, 0.0, 0.9),
        ({"margin_mm": 0.5, "ratio": 0.9}, 0.5, 0.9),
        ({"margin_mm": 0, "ratio": 0.9}, 0.0, 0.9),
        ({"margin_mm": 0.5, "ratio": None}, 0.5, 1.0),
    ],
)
def test_a_rim_is_given_by_one_number_or_both(tmp_path, raw, given, margin, ratio):
    raw["system"]["rim"] = given
    rim = _load(tmp_path, raw).system.rim
    assert (rim.margin_mm, rim.ratio) == (margin, ratio)


@pytest.mark.parametrize("absent", [True, False], ids=["absent", "null"])
def test_no_rim_and_a_null_are_none(tmp_path, raw, absent):
    if not absent:
        raw["system"]["rim"] = None
    assert _load(tmp_path, raw).system.rim is None


@pytest.mark.parametrize(
    ("given", "text"),
    [
        ("none", "system.rim: expected an object"),
        (0.5, "system.rim: expected an object"),
        ({"margin": 0.5}, "system.rim: unknown key"),
        ({}, "system.rim: give margin_mm, ratio or both"),
        ({"margin_mm": None, "ratio": None}, "give margin_mm, ratio or both"),
        ({"margin_mm": "0.5"}, "system.rim.margin_mm: expected a number"),
        ({"ratio": True}, "system.rim.ratio: expected a number"),
        ({"margin_mm": -0.1}, "margin_mm must be at least 0"),
        ({"ratio": 0}, "ratio must be above 0 and at most 1"),
        ({"ratio": -0.5}, "ratio must be above 0 and at most 1"),
        ({"ratio": 1.1}, "the clear part of the diameter, 0.9 for a rim of a tenth"),
        ({"margin_mm": 0}, "is no rim"),
        ({"margin_mm": 0, "ratio": 1}, "is no rim"),
        ({"ratio": 1}, "is no rim"),
    ],
)
def test_a_broken_rim_is_refused(tmp_path, raw, given, text):
    raw["system"]["rim"] = given
    with pytest.raises(ValueError, match=text):
        _load(tmp_path, raw)
