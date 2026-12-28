"""optimize with real ray aiming: the slopes follow how a variable moves the aim.

The lenses are Optiland's samples and the runs are real ones. No run is ended by
the clock. The mutation each test catches is named in it.
"""

from __future__ import annotations

import json
import math
import re

import pytest

pytest.importorskip("mcp")

from optiland import operand_registry  # noqa: E402

from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_two_stage_floors import _gap, _num, _said  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _run(session, handle, variables, operands, **extra):
    result = session.optimize(handle, variables, operands, max_seconds=300, **extra)
    json.dumps(result, allow_nan=False)
    assert not result["budget_reached"]
    assert result["verdict"] == "pass", result["why"]
    return result


def _lateral_color(session, handle, wavelength) -> float:
    """The lateral color of the lens under ``handle``, read with robust aiming."""
    lens = session._get(handle)
    lens.ray_tracer.set_aiming("robust")
    operand = operand_registry.get("lateral_color")
    return abs(_num(operand(lens, Hx=0.0, Hy=1.0, wavelength=wavelength)))


@pytest.mark.parametrize("mode", ["robust", "iterative"])
def test_a_run_removes_lateral_color_on_a_wide_angle_lens(session, mode):
    """One radius and one row on a chief ray.

    Mutations: the aim of the start of a step is reused for its slopes, on every
    lens or on iterative handles only.
    """
    handle = session.load_lens(sample="ReverseTelephoto")["handle"]
    first = float(session._get(handle).wavelengths.get_wavelengths()[0])
    start = _lateral_color(session, handle, first)
    session._get(handle).ray_tracer.set_aiming(mode)

    result = _run(
        session,
        handle,
        [{"type": "radius", "surface": 1}],
        [
            {
                "name": "lateral_color",
                "Hx": 0.0,
                "Hy": 1.0,
                "wavelength": first,
                "target": 0.0,
            }
        ],
        floors=None,
    )

    assert result["stop_reason"] == "converged"
    assert result["iterations"] >= 1
    assert _lateral_color(session, handle, first) < 0.1 * start


def test_a_run_on_a_robust_tessar_keeps_its_floors(session):
    """The floors, the merit and the variables of the real run of the two stages.

    Mutation: the aim of the start of a step is reused for its slopes.
    """
    handle = session.load_lens(sample="TessarLens")["handle"]
    lens = session._get(handle)
    lens.ray_tracer.set_aiming("robust")
    f2 = _num(lens.paraxial.f2())
    floors = ses._default_floors(f2)
    stop = lens.surfaces.stop_index
    last = len(lens.surfaces) - 2
    variables = [
        {"type": "reciprocal_radius", "surface": k}
        for k in range(1, last + 1)
        if k != stop or math.isfinite(_num(lens.surfaces[k].geometry.radius))
    ]
    variables += [
        {
            "type": "thickness",
            "surface": k,
            "min": 0.001 * abs(f2),
            "max": 0.6 * abs(f2),
        }
        for k in range(1, last)
        if _gap(lens, k) > 0
    ]

    result = _run(
        session,
        handle,
        variables,
        [{"name": "f2", "target": f2, "weight": 3.0}],
        floors=floors,
        default_merit={"kind": "spot", "weight": 0.3},
        maxiter=800,  # the evaluations end the run, so it repeats exactly
    )

    assert _said(result, "floor_start:")
    assert result["quality_after"] < result["quality_before"]
    kept = session._get(handle)
    for surface in range(1, last + 1):
        air = kept.surfaces[surface].material_post.n(0.55) < 1.01
        floor = floors["min_center_air" if air else "min_center_glass"]
        assert _gap(kept, surface) >= 0.94 * floor, surface
    for text in _said(result, "floor_violation:"):  # the edge floors too
        value, floor = re.findall(r"(-?[\d.]+) mm", text)[:2]
        assert float(value) >= 0.94 * float(floor), text
