"""Distortion, verify_lens, optimize, ramp and grade on lenses by image height.

The zoom is the Cooke triplet with another gap after surface 4 in its second
position, and the image at the paraxial focus of each.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

pytest.importorskip("mcp")

from optiland.samples.objectives import CookeTriplet  # noqa: E402

from optivibe_optiland.design import grade, numpy_backend, report  # noqa: E402
from optivibe_optiland.design import metrics as design_metrics  # noqa: E402
from optivibe_optiland.design.criteria import parse_criteria  # noqa: E402
from optivibe_optiland.design.zoom import position_lens  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

FULL_MM = 12.0


def _by_height(full=FULL_MM):
    lens = CookeTriplet()
    lens.fields.set_type("paraxial_image_height")
    for field, fraction in zip(lens.fields, (0.0, 0.7, 1.0), strict=True):
        field.y = fraction * full
    return lens


def _strict(value):
    json.dumps(value, allow_nan=False)
    return value


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _positions():
    positions = []
    for name, gap in (("wide", 4.75), ("tele", 7.0)):
        lens = _by_height()
        lens.updater.set_thickness(gap, 4)
        lens.updater.image_solve()
        focus = float(np.ravel(lens.surfaces[6].thickness)[0])
        positions.append({"name": name, "gaps": {"4": gap, "6": focus}})
    return positions


def _zoom(session) -> str:
    handle = session._store(_by_height())["handle"]
    _strict(session.set_zoom(handle, _positions()))
    return handle


def _lens_at(session, handle, index):
    return position_lens(session._get(handle), session._zooms[handle], index)


def _fields(lens):
    return (
        type(lens.fields.field_definition).__name__,
        [float(field.y) for field in lens.fields],
    )


def test_distortion_is_measured_against_the_image_height(session):
    """Mutations: near-axis ray by degrees; the full field's angle for every
    field; acos in place of M0 / N0.
    """
    handle = _zoom(session)
    for index in range(2):
        result = _strict(
            session.evaluate(handle, ["distortion_pct"], [0.7, 1.0], position=index)
        )
        assert result["system"]["field_max_deg"] > 10.0
        lens = _lens_at(session, handle, index)
        wavelength = float(lens.primary_wavelength)
        for row, fraction in zip(result["rows"], (0.7, 1.0), strict=True):
            ray = lens.trace_generic(0.0, fraction, 0.0, 0.0, wavelength)
            height = float(np.ravel(ray.y)[0])
            expected = 100.0 * abs(height / (FULL_MM * fraction) - 1.0)
            assert row["value"] == pytest.approx(expected, abs=0.02)
        assert result["rows"][-1]["value"] > 0.01


def test_verify_lens_judges_each_position_of_a_zoom_by_height(session):
    handle = _zoom(session)
    result = _strict(session.verify_lens(handle))
    assert result["verdict"] == "pass", result["why"]
    assert [p["verdict"] for p in result["positions"]] == ["pass", "pass"]
    for one in result["positions"]:
        (scope,) = [c for c in one["checks"] if c["name"] == "scope"]
        assert scope["why"].startswith("paraxial image height field, ")


def test_optimize_keeps_a_run_on_a_zoom_by_height(session):
    handle = _zoom(session)
    before = _fields(session._get(handle))
    rows = []
    for index in range(2):
        lens = _lens_at(session, handle, index)
        target = float(np.ravel(lens.paraxial.f2())[0])
        rows.append(
            {"name": "f2", "target": target, "weight": 0.1, "position": index}
        )
    result = _strict(
        session.optimize(
            handle,
            [{"type": "radius", "surface": 1}],
            rows,
            floors=None,
            maxiter=8,
            default_merit={"kind": "spot"},
        )
    )
    assert result["verdict"] == "pass", result["why"]
    assert result["restored"] is False
    assert result["merit_after"] < result["merit_before"]
    assert _fields(session._get(handle)) == before


def test_optimize_and_ramp_on_a_plain_lens_by_height(session):
    handle = session._store(_by_height())["handle"]
    before = _fields(session._get(handle))
    assert _strict(session.verify_lens(handle))["verdict"] == "pass"
    variables = [{"type": "radius", "surface": 1}, {"type": "radius", "surface": 6}]
    result = _strict(
        session.optimize(
            handle,
            variables,
            default_merit={"kind": "spot"},
            maxiter=20,
        )
    )
    assert result["verdict"] == "pass", result["why"]
    assert result["restored"] is False
    ramp = _strict(
        session.ramp_aperture(
            handle,
            10.5,
            variables,
            default_merit={"kind": "spot"},
            maxiter=8,
        )
    )
    assert ramp["reached_target"] is True, ramp["steps"]
    kept = _strict(session.save_candidate(handle, "by-height"))
    assert kept["seq"] == 1
    assert _fields(session._get(handle)) == before


def _row(cid, metric, fraction=None, comparator="le", threshold=1e9):
    row = {
        "id": cid,
        "metric": metric,
        "class": "required",
        "comparator": comparator,
        "threshold": threshold,
        "sources": [{"section": "acceptance", "quote": cid}],
    }
    if fraction is not None:
        row["field_fraction"] = fraction
    if metric == "mtf_poly":
        row["sample"] = {"frequency_lpmm": 30.0}
    return row


def _document(rows, **system):
    """A criteria file of the Cooke triplet with its field by image height."""
    block = {
        "aperture_type": "EPD",
        "aperture_value": 10.0,
        "aperture_rel_tol": 0.02,
        "field_type": "paraxial_image_height",
        "field_max_mm": FULL_MM,
        "field_rel_tol": 0.005,
        "wavelengths_um": [0.48, 0.55, 0.65],
        "primary_wavelength_um": 0.55,
        "wavelength_weights": [1.0, 1.0, 1.0],
        "field_grid": [0.0, 0.7, 1.0],
        "require_real_glass": False,
    }
    block.update(system)
    block = {key: value for key, value in block.items() if value is not None}
    return {"task_id": "synthetic-height", "system": block, "criteria": rows}


def _file(tmp_path, document, name="criteria.json"):
    (tmp_path / name).write_text(json.dumps(document), encoding="utf-8")
    return name


_METRICS = ["rms_spot_um", "distortion_pct", "mtf_poly", "lateral_color_um"]


def _rows(fraction):
    return [
        _row(metric, metric, fraction, "ge" if metric == "mtf_poly" else "le",
             0.0 if metric == "mtf_poly" else 1e9)
        for metric in _METRICS
    ]


def _evaluated(session, handle, fields, position=None):
    answer = session.evaluate(handle, _METRICS, fields, [30.0], position=position)
    values = {(row["metric"], row["field"]): row["value"] for row in answer["rows"]}
    assert len(values) == len(_METRICS) * len(fields)
    return values


def test_grade_by_height_gives_the_values_of_evaluate(session, tmp_path):
    handle = session._store(_by_height())["handle"]
    fields = [0.0, 0.7, 1.0]
    values = _evaluated(session, handle, fields)
    at = _strict(session.grade(handle, _file(tmp_path, _document(_rows(0.7)))))
    assert at["verdict"] == "pass", at["why"]
    (scope,) = [c for c in at["system"]["checks"] if c["name"] == "scope"]
    assert scope["why"].startswith("paraxial image height field, ")
    (match,) = [c for c in at["system"]["checks"] if c["name"] == "match_field"]
    assert "full field (mm) is 12, the task needs 12 " in match["why"]
    for row in at["rows"]:
        assert row["value"] == pytest.approx(values[row["metric"], 0.7]), row
    worst = _strict(session.grade(handle, _file(tmp_path, _document(_rows(None)))))
    assert worst["verdict"] == "pass", worst["why"]
    for row in worst["rows"]:
        pick = min if row["metric"] == "mtf_poly" else max
        expected = pick(values[row["metric"], f] for f in fields
                        if f or row["metric"] in ("rms_spot_um", "mtf_poly"))
        assert row["value"] == pytest.approx(expected), row


def test_the_fractions_are_of_the_file_s_height(session, tmp_path):
    """Mutation: the fractions read of the lens's own full field."""
    handle = session._store(_by_height())["handle"]
    mine = 0.95 * FULL_MM
    document = _document(_rows(1.0), field_max_mm=mine, field_rel_tol=0.1)
    result = _strict(session.grade(handle, _file(tmp_path, document)))
    assert result["verdict"] == "pass", result["why"]
    values = _evaluated(session, handle, [0.95, 1.0])
    for row in result["rows"]:
        assert row["value"] == pytest.approx(values[row["metric"], 0.95]), row
        assert values[row["metric"], 0.95] != pytest.approx(
            values[row["metric"], 1.0], rel=1e-3
        )
        assert "of 11.4 mm" in row["basis"]


def test_the_report_of_a_height_grade_names_mm():
    lens = _by_height()
    with numpy_backend():
        criteria = parse_criteria(json.dumps(_document(_rows(0.7))))
        text = report(lens, grade(lens, criteria))
    assert "full field (mm) is 12" in text
    assert "of 12 mm" in text
    assert " deg" not in text


def test_a_field_out_of_tolerance_fails_in_mm(session, tmp_path):
    handle = session._store(_by_height())["handle"]
    document = _document(_rows(1.0), field_max_mm=9.0)
    result = _strict(session.grade(handle, _file(tmp_path, document)))
    assert result["verdict"] == "fail"
    (match,) = [c for c in result["system"]["checks"] if c["name"] == "match_field"]
    assert match["status"] == "fail"
    assert "full field (mm) is 12, the task needs 9 " in match["why"]


_CHANGE = (
    "; use a criteria file with the lens's field type, or change the lens's field "
    "type"
)


@pytest.mark.parametrize(
    ("lens", "system", "why"),
    [
        (
            lambda: _by_height(8.0),
            {"field_type": "angle", "field_max_deg": 8.0, "field_max_mm": None},
            "the lens has its fields by paraxial image height, the task by angle",
        ),
        (
            CookeTriplet,
            {},
            "the lens has its fields by angle, the task by paraxial image height",
        ),
    ],
    ids=["height lens", "angle lens"],
)
def test_grade_refuses_a_file_of_the_other_field_type(
    session, tmp_path, monkeypatch, lens, system, why
):
    """Mutations: the field type not compared; the advice in one direction only."""

    def boom(*args, **kwargs):
        raise AssertionError("measured")

    monkeypatch.setattr(design_metrics, "measure", boom)
    handle = session._store(lens())["handle"]
    path = _file(tmp_path, _document(_rows(1.0), **system))
    result = _strict(session.grade(handle, path))
    assert result["verdict"] == "refused"
    assert result["system"]["why"] == why + _CHANGE
    assert {row["verdict"] for row in result["rows"]} == {"refused"}


def test_a_zoom_is_graded_with_one_height_file(session, tmp_path):
    """Mutation: position 0's lens graded for every position."""
    handle = _zoom(session)
    # no MTF row: lateral color leaves it ungraded at one position
    rows = [row for row in _rows(1.0) if row["metric"] != "mtf_poly"]
    path = _file(tmp_path, _document(rows))
    angles, graded = [], []
    for position in (0, 1):
        values = _evaluated(session, handle, [1.0], position=position)
        answer = session.evaluate(handle, ["efl_mm"], position=position)
        angles.append(answer["system"]["field_max_deg"])
        result = _strict(session.grade(handle, path, position=position))
        assert result["verdict"] == "pass", result["why"]
        for row in result["rows"]:
            assert row["value"] == pytest.approx(values[row["metric"], 1.0]), row
        graded.append({row["metric"]: row["value"] for row in result["rows"]})
    for metric in ("rms_spot_um", "distortion_pct"):
        assert graded[0][metric] != pytest.approx(graded[1][metric], rel=1e-3)
    assert angles[0] != pytest.approx(angles[1], rel=1e-3)

    fno = session.first_order(handle, 0)["FNO"]
    other = session.first_order(handle, 1)["FNO"]
    assert other != pytest.approx(fno, rel=0.03)
    document = _document(rows, aperture_type="FNO", aperture_value=fno)
    path = _file(tmp_path, document, "fno.json")
    for position, status in ((0, "pass"), (1, "fail")):
        result = _strict(session.grade(handle, path, position=position))
        (check,) = [
            c for c in result["system"]["checks"] if c["name"] == "match_aperture"
        ]
        assert check["status"] == status
        assert result["verdict"] == status, result["why"]


def test_a_candidate_by_height_is_saved_and_promoted(session, tmp_path):
    handle = session._store(_by_height())["handle"]
    path = _file(tmp_path, _document(_rows(1.0)))
    saved = _strict(session.save_candidate(handle, "by-height", criteria_path=path))
    assert saved["grade"]["verdict"] == "pass", saved["grade"]["why"]
    manifest = json.loads((tmp_path / saved["manifest"]).read_text(encoding="utf-8"))
    (row,) = manifest["rows"]
    assert row["grade"]["verdict"] == "pass"
    digest = hashlib.sha256((tmp_path / path).read_bytes()).hexdigest()
    assert row["grade"]["criteria_sha256"] == digest
    promoted = _strict(session.promote_best("by-height", saved["seq"]))
    assert promoted["forced"] is False


def test_the_texts_name_the_field_types():
    for name in ("evaluate", "verify_lens", "optimize"):
        text = " ".join(getattr(DesignSession, name).__doc__.split())
        assert (
            "by angle, paraxial image height, object height or real image height"
        ) in text, name
    said = " ".join(DesignSession.grade.__doc__.split())
    assert (
        'A criteria file takes its full field by angle ("field_type": "angle" with '
        '"field_max_deg") or by paraxial image height, object height or real image '
        'height ("paraxial_image_height", "object_height" or "real_image_height" '
        'with "field_max_mm"); a lens with another field type gets the verdict '
        "refused. The object is at infinity or at a finite distance. For a near "
        'object the file\'s system has "object_distance_mm", the distance to the '
        'first surface, and "object_distance_rel_tol", both or neither; without them '
        "the object is at infinity, and a lens with its object elsewhere fails. "
        "A zoom with one image size at every position is graded with a height file, "
        "position by position; where the task asks for an F-number and it differs "
        "between the positions, each needs a file with its own."
    ) in said
    zoom = " ".join(DesignSession.set_zoom.__doc__.split())
    assert (
        "For one image size at every position use field_type "
        '"paraxial_image_height"; each position then has its own angles.' in zoom
    )
