"""``LateralColorBlock``, one color row of the merit as a residual block.

The mutations these catch: primary and color exchanged, the x axis read as y, the
weight left out, attrs of the row's own axis alone (seen unbatched); a trace of
its own in place of the context; a value taken off the backend; a refusal left
out, or ``describe`` without a key.
"""

from __future__ import annotations

import math

import numpy as np
import optiland.backend as be
import pytest
from optiland import operand_registry
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem
from optiland.samples.objectives import CookeTriplet, DoubleGauss

from optivibe_optiland.design.optimize import LateralColorBlock

pytestmark = pytest.mark.usefixtures("numpy_entry")

# (x, y, vx, vy, weight): both coordinates off the axis, and not the same
FIELDS = [(0, 0, 0, 0, 1), (6, 10, 0.1, 0.2, 2.0), (-4, 7, 0.05, 0.15, 0.5)]
SAMPLES = [CookeTriplet, DoubleGauss]


def _num(value):
    return float(np.ravel(be.to_numpy(value))[0])


def _array(value):
    return np.ravel(np.asarray(be.to_numpy(value), dtype=float))


def _lens(sample, aiming="paraxial"):
    lens = sample()
    lens.fields.fields.clear()
    for x, y, vx, vy, weight in FIELDS:
        lens.fields.add(x=x, y=y, vx=vx, vy=vy, weight=weight)
    lens.ray_tracer.set_aiming(aiming)
    return lens


def _rows(lens):
    """``(Hx, Hy, wavelength, axis, weight)``, every weight another."""
    primary = _num(lens.primary_wavelength)
    colors = [_num(wave.value) for wave in lens.wavelengths.wavelengths]
    rows = []
    for hx, hy in lens.fields.get_field_coords()[1:]:
        for color in colors:
            if color == primary:
                continue
            for axis in ("x", "y"):
                weight = 3.0 + 0.5 * len(rows)
                rows.append((_num(hx), _num(hy), color, axis, weight))
    return rows


def _problem(lens, rows, *, blocks, batched, merit=True):
    """The rows as blocks or as operands, beside the wavefront default merit."""
    problem = OptimizationProblem(batching=False)
    if not blocks:
        for hx, hy, wavelength, axis, weight in rows:
            inputs = {"Hx": hx, "Hy": hy, "wavelength": wavelength, "axis": axis}
            problem.add_operand(
                operand_type="lateral_color",
                target=0.0,
                weight=weight,
                input_data={"optic": lens, **inputs},
            )
    if merit:
        problem.add_default_merit(lens, kind="wavefront")
    if blocks:
        for row in rows:
            problem.add_residual_block(LateralColorBlock(lens, *row))
    if batched:
        problem.enable_batching()
    return problem


# --- the same merit as the operands ------------------------------------------


@pytest.mark.parametrize("batched", [True, False], ids=["batched", "unbatched"])
@pytest.mark.parametrize("aiming", ["paraxial", "iterative"])
@pytest.mark.parametrize("sample", SAMPLES)
def test_the_blocks_are_the_merit_of_the_operands(sample, aiming, batched):
    lens = _lens(sample, aiming)
    rows = _rows(lens)
    count = len(rows)
    assert count == 8
    assert all(hx and hy and abs(hx) != abs(hy) for hx, hy, *_ in rows)
    blocks = _problem(lens, rows, blocks=True, batched=batched)
    operands = _problem(lens, rows, blocks=False, batched=batched)
    got = _array(blocks.residual_vector())
    wanted = _array(operands.residual_vector())
    assert got.size == wanted.size
    # the blocks follow the default merit, the operands come before it
    assert np.all(np.abs(wanted[:count]) > 1e-6)
    assert got[-count:] == pytest.approx(wanted[:count], rel=1e-9, abs=1e-12)
    operand = operand_registry.get("lateral_color")
    hx, hy, wavelength, axis, weight = rows[1]
    alone = _num(operand(lens, hx, hy, wavelength, axis))
    assert got[-count + 1] == pytest.approx(weight * alone, rel=1e-9)
    assert _num(blocks.sum_squared()) == pytest.approx(
        _num(operands.sum_squared()), rel=1e-9
    )


# --- the chief rays join the traces of the default merit ---------------------


@pytest.mark.parametrize("aiming", ["paraxial", "iterative"])
@pytest.mark.parametrize("sample", SAMPLES)
def test_the_chief_rays_join_the_traces_of_the_default_merit(
    monkeypatch, sample, aiming
):
    """Mutation: the block traces its chief rays itself."""
    calls = []
    real = Optic.trace_generic

    def spy(self, *args, **kwargs):
        calls.append(1)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Optic, "trace_generic", spy)
    counts = []
    lens = _lens(sample, aiming)
    for rows in ([], _rows(lens)):
        problem = _problem(lens, rows, blocks=True, batched=True)
        problem.residual_vector()
        calls.clear()
        assert np.all(np.isfinite(_array(problem.residual_vector())))
        counts.append(len(calls))
    assert counts[0] > 0
    assert counts[1] == counts[0]


# --- torch -------------------------------------------------------------------


@pytest.mark.parametrize("batched", [True, False], ids=["batched", "unbatched"])
def test_the_value_and_the_gradient_in_torch(batched):
    torch = pytest.importorskip("torch")
    got = {}
    try:
        be.set_backend("torch")
        be.set_device("cpu")
        be.grad_mode.enable()
        be.set_precision("float64")
        for blocks in (True, False):
            lens = _lens(CookeTriplet)
            row = _rows(lens)[1]
            radius = torch.tensor(
                _num(lens.surfaces[1].geometry.radius),
                dtype=torch.float64,
                requires_grad=True,
            )
            lens.updater.set_radius(radius, 1)
            problem = _problem(
                lens, [row], blocks=blocks, batched=batched, merit=False
            )
            value = problem.residual_vector()[0]
            assert isinstance(value, torch.Tensor)
            value.backward()
            got[blocks] = (float(value.detach()), float(radius.grad))
    finally:
        be.set_backend("numpy")
    (value, gradient), (wanted, wanted_gradient) = got[True], got[False]
    assert value == pytest.approx(wanted, rel=1e-9)
    assert math.isfinite(gradient)
    assert gradient != 0
    assert gradient == pytest.approx(wanted_gradient, rel=1e-6)


# --- what is refused, and what is told ---------------------------------------

GOOD = {"Hx": 0.0, "Hy": 1.0, "wavelength": 0.48, "axis": "y", "weight": 2.0}


@pytest.mark.parametrize(
    "bad",
    [
        {"axis": "z"},
        {"wavelength": True},
        {"wavelength": "0.48"},
        {"wavelength": math.nan},
        {"wavelength": math.inf},
        {"wavelength": 0.0},
        {"wavelength": -0.48},
        {"wavelength": 0.55},
    ],
    ids=str,
)
def test_a_bad_color_or_axis_is_refused_in_the_words_of_the_operand(bad):
    lens = CookeTriplet()
    given = {**GOOD, **bad}
    with pytest.raises(ValueError, match=r"^lateral_color: ") as block:
        LateralColorBlock(lens, **given)
    del given["weight"]
    with pytest.raises(ValueError, match=r"^lateral_color: ") as operand:
        operand_registry.get("lateral_color")(lens, **given)
    assert str(block.value) == str(operand.value)


@pytest.mark.parametrize("name", ["Hx", "Hy", "weight"])
@pytest.mark.parametrize("value", [math.nan, math.inf, "1", True, False], ids=repr)
def test_a_number_that_is_not_finite_is_refused(name, value):
    with pytest.raises(ValueError, match=rf"^lateral_color: {name} "):
        LateralColorBlock(CookeTriplet(), **{**GOOD, name: value})


def test_one_row_two_requests_and_what_it_says(capsys):
    lens = CookeTriplet()
    block = LateralColorBlock(lens, **GOOD)
    assert block.size() == 1
    assert block.optic is lens
    assert (block.Hx, block.Hy, block.wavelength, block.axis, block.weight) == (
        0.0,
        1.0,
        0.48,
        "y",
        2.0,
    )
    first, second = block.trace_requests()
    assert block.trace_requests()[0] is first
    assert block.trace_requests()[1] is second
    assert (first.wavelength, second.wavelength) == (0.48, 0.55)
    for request in (first, second):
        assert (request.optic, request.Hx, request.Hy) == (lens, 0.0, 1.0)
        assert (_array(request.Px), _array(request.Py)) == ([0.0], [0.0])
        assert request.attrs == ("x", "y")
    assert block.describe() == {
        "Kind": "lateral_color",
        "Hx": 0.0,
        "Hy": 1.0,
        "Wavelength": 0.48,
        "Axis": "y",
        "Weight": 2.0,
    }
    problem = OptimizationProblem(batching=False)
    problem.add_residual_block(block)
    problem.block_info()
    printed = capsys.readouterr().out
    for word in ("LateralColorBlock", "lateral_color", "Wavelength", "Axis"):
        assert word in printed
