"""The worked example runs end to end and keeps the design rules."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

import optiland.backend as be

EXAMPLE = (
    Path(__file__).resolve().parents[2]
    / "skills"
    / "optiland-design"
    / "examples"
    / "design_run.py"
)

pytestmark = pytest.mark.usefixtures("numpy_entry")


def _f(x: object) -> float:
    """Backend scalar or array to Python float (the helpers' idiom; the pinned
    Optiland build returns 1-element arrays, not scalars)."""
    return float(np.ravel(be.to_numpy(x))[0])


def _load():
    spec = importlib.util.spec_from_file_location("design_run_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["design_run_example"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def finished():
    entry = be.get_backend()
    be.set_backend("numpy")
    try:
        module = _load()
        yield module.run(fast=True)
    finally:
        sys.modules.pop("design_run_example", None)
        be.set_backend(entry)


def test_worked_example_runs(finished):
    assert finished.final_check.verdict == "pass", finished.final_check.why
    assert finished.grade.verdict in {"pass", "fail"}, finished.grade.why
    required = [r for r in finished.grade.rows if r.klass == "required"]
    assert required
    for row in required:
        assert row.value is not None and math.isfinite(row.value), row.criterion_id
    for stage in finished.stages:
        assert stage.outcome.verdict == "pass", (stage.name, stage.outcome.why)
        assert stage.outcome.merit_after <= stage.outcome.merit_before, stage.name


def test_worked_example_keeps_the_optimized_lens(finished):
    assert finished.kept is True


def test_worked_example_keeps_stop_free(finished):
    assert finished.stages
    for stage in finished.stages:
        assert stage.stop_index > 1
        thickness = [v for v in stage.problem.variables if v.type == "thickness"]
        assert all(v.optic is finished.lens for v in thickness), stage.name
        gaps = {v.kwargs["surface_number"] for v in thickness}
        assert {stage.stop_index - 1, stage.stop_index} <= gaps, stage.name
        for v in thickness:
            if v.kwargs["surface_number"] in (stage.stop_index - 1, stage.stop_index):
                assert v.max_val > v.min_val > 0, (stage.name, v.kwargs)
        bad = [
            w
            for w in stage.outcome.warnings
            if w.startswith(("stop_frozen", "stop_on_first_surface"))
        ]
        assert bad == [], stage.name


def test_worked_example_lowers_the_merit(finished):
    gains = [s.outcome.merit_before - s.outcome.merit_after for s in finished.stages]
    assert max(gains) > 0, gains


def test_worked_example_fast_ramp_is_two_steps(finished):
    assert [s.fno for s in finished.stages] == [5.0, 4.0]


def test_worked_example_saves_a_reloadable_file(tmp_path):
    from optiland.fileio import load_optiland_file

    entry = be.get_backend()
    be.set_backend("numpy")
    try:
        module = _load()
        out = tmp_path / "design.json"
        run = module.run(fast=True, save_to=out)
        assert out.is_file()
        loaded = load_optiland_file(str(out))
        radius = _f(loaded.surfaces[1].geometry.radius)
        assert radius == pytest.approx(_f(run.lens.surfaces[1].geometry.radius), rel=1e-9)
        sample = module.DoubleGauss()
        sample.updater.scale_system(module.EFL_MM / float(sample.paraxial.f2()))
        assert radius != pytest.approx(
            _f(sample.surfaces[1].geometry.radius), rel=1e-4
        )  # the saved lens is the optimized one, not the start
        from optivibe_optiland.design import verify_system

        loaded_check = verify_system(loaded, module.make_criteria().system)
        assert loaded_check.verdict == "pass", loaded_check.why
        assert _f(loaded.paraxial.f2()) == pytest.approx(
            _f(run.lens.paraxial.f2()), rel=1e-6
        )
        assert _f(loaded.paraxial.FNO()) == pytest.approx(
            _f(run.lens.paraxial.FNO()), rel=1e-6
        )
    finally:
        sys.modules.pop("design_run_example", None)
        be.set_backend(entry)


def test_worked_example_ramps_aperture(finished):
    fnos = [s.fno for s in finished.stages]
    assert fnos == sorted(fnos, reverse=True)
    assert len(set(fnos)) >= 2
    assert fnos[0] > 4.0
    assert fnos[-1] == pytest.approx(4.0, abs=1e-6)
    assert _f(finished.lens.paraxial.FNO()) == pytest.approx(4.0, rel=0.02)
