"""The air-space rule through the MCP tools.

The vertex-touch lens of ``tests/design/test_design_verify.py`` is built with the
session tools only — ``new_lens`` and ``build_lens``, no monkeypatch. ``verify_lens``
must report the failing ``edge_thickness_air_s2`` check with a strict-JSON result, and
``grade`` must report the verify failure through its existing system-check gate (the
rows refused, the verdict the system's).
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("mcp")

from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


ROWS = [
    {"radius": 200.0, "thickness": 4.0, "material": "N-BK7"},
    {"radius": -200.0, "thickness": 0.0, "material": "air"},
    {"radius": 200.0, "thickness": 4.0, "material": "N-BK7", "is_stop": True},
    {"radius": -200.0, "thickness": 40.0, "material": "air"},
]
SYSTEM = {
    "aperture_type": "EPD",
    "aperture_value": 8.0,
    "field_type": "angle",
    "fields": [0.0, 5.0, 10.0],
    "wavelengths": [0.48, 0.55, 0.65],
    "primary_index": 1,
}


def _touch_handle(session):
    """Two convex faces facing each other across air of thickness 0.0."""
    handle = session.new_lens()["handle"]
    session.build_lens(handle, ROWS, system=SYSTEM)
    return handle


def _criteria_document():
    return {
        "task_id": "synthetic-air",
        "system": {
            "aperture_type": "EPD",
            "aperture_value": 8.0,
            "aperture_rel_tol": 0.02,
            "field_type": "angle",
            "field_max_deg": 10.0,
            "field_rel_tol": 0.005,
            "wavelengths_um": [0.48, 0.55, 0.65],
            "primary_wavelength_um": 0.55,
            "wavelength_weights": [1.0, 1.0, 1.0],
            "require_real_glass": True,
        },
        "criteria": [
            {
                "id": "efl",
                "metric": "efl_mm",
                "class": "required",
                "comparator": "within",
                "threshold": [80.0, 120.0],
                "sources": [{"section": "acceptance", "quote": "efl 100 mm"}],
            }
        ],
    }


def test_verify_lens_fails_touching_air_space(session):
    # Mutation: the rule not wired into verify_system,
    # which would let the touching lens pass verify_lens.
    handle = _touch_handle(session)
    result = session.verify_lens(handle)
    assert result["verdict"] == "fail", result["why"]
    rows = [row for row in result["checks"] if row["name"] == "edge_thickness_air_s2"]
    assert rows, [row["name"] for row in result["checks"]]
    assert rows[0]["status"] == "fail"
    assert "at the vertex" in rows[0]["why"]
    assert rows[0]["code"] is None
    json.dumps(result, allow_nan=False)


def test_grade_reports_the_air_failure_through_the_gate(session, tmp_path):
    # Mutation: grade measuring metrics
    # although the system check fails. The existing gate refuses the rows
    # with the system's reason and takes the system's verdict.
    handle = _touch_handle(session)
    path = tmp_path / "air.criteria.json"
    path.write_text(json.dumps(_criteria_document()), encoding="utf-8")
    result = session.grade(handle, path.name)
    assert result["verdict"] == "fail"
    assert result["system"]["verdict"] == "fail"
    assert [row["verdict"] for row in result["rows"]] == ["refused"]
    assert result["rows"][0]["code"] == "metric_refused"
    assert result["rows"][0]["value"] is None
    assert "system check fail" in result["rows"][0]["why"]
    assert "touch or cross" in result["rows"][0]["why"]
    json.dumps(result, allow_nan=False)
