"""The ``image_height`` warning through the tools, on a wide lens from a file.

ProjectionLens120FOV by real image height lands 22 % short of the height asked for.
The mutations each test catches are named in it.
"""

from __future__ import annotations

import json
import re

import pytest

pytest.importorskip("mcp")

from optiland.fileio import save_optiland_file  # noqa: E402
from optiland.samples.objectives import ProjectionLens120FOV  # noqa: E402

from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

FULL_MM = 1.0479
# the gap between the last glass and the image
LAST_GAP = 24
VARIABLES = [{"type": "thickness", "surface": LAST_GAP}]
RUN = {"default_merit": {"kind": "spot"}, "floors": None}


def _strict(value):
    json.dumps(value, allow_nan=False)
    return value


def _said(warnings, prefix=""):
    return [w for w in warnings if w.startswith(f"{prefix}image_height:")]


def _count(warnings):
    return sum("image_height:" in w for w in warnings)


@pytest.fixture
def session(tmp_path):
    lens = ProjectionLens120FOV()
    lens.fields.set_type("real_image_height")
    lens.fields.fields.clear()
    for y in (0.0, 0.73353, FULL_MM):
        lens.fields.add(y=y)
    lens.ray_tracer.set_aiming("robust")
    save_optiland_file(lens, str(tmp_path / "wide.json"))
    return DesignSession(tmp_path)


def _load(session) -> str:
    return session.load_lens(path="wide.json")["handle"]


def _zoom(session) -> str:
    handle = _load(session)
    positions = [
        {"name": name, "gaps": {str(LAST_GAP): gap}}
        for name, gap in (("near", 2.0), ("far", 2.002))
    ]
    _strict(session.set_zoom(handle, positions))
    return handle


def test_verify_lens_says_it_once(session):
    """Mutations: not in verify_system; said twice."""
    result = _strict(session.verify_lens(_load(session)))
    assert result["verdict"] == "pass", result["why"]
    assert _count(result["warnings"]) == 1
    (text,) = _said(result["warnings"])
    reached = float(re.search(r"reached (\S+) mm", text)[1])
    assert reached == pytest.approx(0.8169, abs=1e-3)
    assert "(22 % off)" in text


def test_grade_says_it_once(session, tmp_path):
    """Mutations: not in verify_system; said twice."""
    criteria = {
        "task_id": "synthetic-image-height",
        "system": {
            "aperture_type": "FNO",
            "aperture_value": 2.8,
            "aperture_rel_tol": 0.5,
            "field_type": "real_image_height",
            "field_max_mm": FULL_MM,
            "field_rel_tol": 0.005,
            "wavelengths_um": [0.4861, 0.5876, 0.6563],
            "primary_wavelength_um": 0.5876,
            "wavelength_weights": [1.0, 1.0, 1.0],
            "field_grid": [0.0, 0.7, 1.0],
            "require_real_glass": False,
        },
        "criteria": [
            {
                "id": "efl",
                "metric": "efl_mm",
                "class": "required",
                "comparator": "le",
                "threshold": 1e9,
                "sources": [{"section": "acceptance", "quote": "efl"}],
            }
        ],
    }
    (tmp_path / "criteria.json").write_text(json.dumps(criteria), encoding="utf-8")
    result = _strict(session.grade(_load(session), "criteria.json"))
    assert result["system"]["verdict"] == "pass", result["system"]["why"]
    assert _count(result["system"]["warnings"]) == 1
    assert _count(result.get("warnings", [])) == 0


def test_a_kept_optimize_run_says_it_once(session):
    """Mutations: not in verify_system; said twice."""
    result = _strict(session.optimize(_load(session), VARIABLES, maxiter=3, **RUN))
    assert result["verdict"] == "pass", result["why"]
    assert result["restored"] is False
    assert _count(result["warnings"]) == 1


def test_an_accepted_ramp_step_says_it_once(session):
    """Mutations: not in verify_system; said twice."""
    result = _strict(
        session.ramp_aperture(
            _load(session), 2.79, VARIABLES, step=0.01, maxiter=2, **RUN
        )
    )
    assert result["reached_target"] is True, result["steps"]
    assert _count(result["warnings"]) == 1


def test_a_zoom_names_the_position(session):
    """Mutations: not in verify_system; said twice."""
    handle = _zoom(session)
    checked = _strict(session.verify_lens(handle))
    assert checked["verdict"] == "pass", checked["why"]
    run = _strict(session.optimize(handle, VARIABLES, maxiter=2, **RUN))
    assert run["verdict"] == "pass", run["why"]
    assert run["restored"] is False
    for result in (checked, run):
        assert _count(result["warnings"]) == 2
        for name in ("near", "far"):
            assert len(_said(result["warnings"], f"{name}: ")) == 1
