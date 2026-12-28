"""The ``"wavefront"`` default merit counts lateral color.

Each row is a ``LateralColorBlock`` of the problem. The class itself is tested in
``tests/design/test_color_block.py``.

The mutations these catch: a factor of the row's weight left out, Hx taken by the x
maximum, both axes put on every field, vx and vy exchanged, a repeated color taken once,
the primary or the axis field counted; a row for a field, color, primary or vignetting
that gives none, a row without the FNO or with a spot merit; 250 replaced by 125 or 500;
a row not finite or raising kept, or all rows lost with it; the rows added after
``enable_batching`` or after the dry run's gates; the rows counted in the floor weight
or the operand limit, or left out of the quality numbers; the merit's rows sent to the
watch window, or a caller's own lateral_color row left out; the F-number of an earlier
step kept in a ramp; a lens made under torch refused; no rows at all; the texts that say
what the rows do; all rows in one block, which the solver drops all but the last of; a
zoom without rows, the rows of every position on position 0, position 0's F-number or a
share left out; rows for a spot merit of a zoom, or counted in the weight of its floors.
"""

from __future__ import annotations

import inspect
import json
import math
import warnings
from pathlib import Path

import numpy as np
import optiland.backend as be
import pytest

pytest.importorskip("mcp")

from optiland import operand_registry  # noqa: E402
from optiland.optimization import OptimizationProblem, minimize  # noqa: E402
from optiland.optimization.block import DefaultMeritBlock  # noqa: E402
from optiland.paraxial import Paraxial  # noqa: E402
from optiland.samples.objectives import CookeTriplet, DoubleGauss  # noqa: E402
from test_watch_events import _await, _fresh, _only  # noqa: E402
from test_zoom import _base, _positions, _put  # noqa: E402
from test_zoom_floors import _floor_rows  # noqa: E402
from test_zoom_optimize import _stub  # noqa: E402

import optivibe_optiland.design.optimize as opt  # noqa: E402
import optivibe_optiland.session as ses  # noqa: E402
from optivibe_optiland.design.zoom import position_lens  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

WAVEFRONT = {"kind": "wavefront", "rings": 3, "arms": 6, "weight": 1.0}
SIX_RADII = [{"type": "radius", "surface": s} for s in range(1, 7)]
ONE_RADIUS = [{"type": "radius", "surface": 1}]
F2 = {"name": "f2", "target": 50.0, "weight": 1.0}
_SKILL = Path(__file__).parents[2] / "skills" / "optiland-design"


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


def _num(value):
    return float(np.ravel(be.to_numpy(value))[0])


def _lens(fields, colors=((0.48, 1.0), (0.55, 1.0), (0.65, 1.0)), primary=0.55):
    """A CookeTriplet with these fields ``(x, y, vx, vy, weight)`` and colors."""
    lens = CookeTriplet()
    lens.fields.fields.clear()
    for x, y, vx, vy, weight in fields:
        lens.fields.add(x=x, y=y, vx=vx, vy=vy, weight=weight)
    lens.wavelengths.wavelengths.clear()
    for value, weight in colors:
        lens.wavelengths.add(value, is_primary=value == primary, weight=weight)
    return lens


TWO_FIELDS = [(0, 0, 0, 0, 1), (0, 10, 0, 0, 1), (0, 14, 0, 0, 1)]


def _rows(lens, merit=WAVEFRONT):
    """The helper's rows on a new problem: its color blocks, and no operand."""
    problem = OptimizationProblem(batching=False)
    assert ses._color_rows(problem, lens, merit) is None
    assert not problem.operands.operands
    assert _color_blocks(problem) == problem.residual_blocks
    return list(problem.residual_blocks)


def _color_blocks(problem):
    return [
        block
        for block in problem.residual_blocks
        if isinstance(block, opt.LateralColorBlock)
    ]


def _value(block):
    """What the block reads: its row over its weight."""
    problem = OptimizationProblem(batching=False)
    problem.add_residual_block(block)
    return _num(problem.residual_vector()) / block.weight


def _key(row):
    return (round(row[0], 6), round(row[1], 6), row[2], row[3], round(row[4], 6))


# --- the rows by hand --------------------------------------------------------


def test_the_rows_are_these(monkeypatch):
    fields = [
        (0.0, 0.0, 0.0, 0.0, 5.0),
        (0.0, 10.0, 0.0, 0.0, 2.0),
        (-6.0, 0.0, 0.0, 0.0, 3.0),
        (8.0, 9.0, 0.1, 0.3, 0.5),
    ]
    colors = ((0.48, 2.0), (0.55, 4.0), (0.65, 0.5), (0.65, 0.25))
    lens = _lens(fields, colors)
    fno = abs(_num(lens.paraxial.FNO()))
    top = math.hypot(8.0, 9.0)
    expected = []
    for x, y, vx, vy, field_weight in fields:
        for color, color_weight in (colors[0], colors[2], colors[3]):
            for axis, at, v in (("x", x, vx), ("y", y, vy)):
                if at == 0:
                    continue
                weight = 3.0 * math.sqrt(field_weight * color_weight) * (1 - v)
                weight *= 250 / (fno * color)
                expected.append((x / top, y / top, color, axis, weight))
    merit = {**WAVEFRONT, "weight": 3.0}
    got = []
    for block in _rows(lens, merit):
        assert block.optic is lens
        plain = (block.Hx, block.Hy, block.wavelength, block.weight)
        assert all(type(value) is float for value in plain)
        got.append((block.Hx, block.Hy, block.wavelength, block.axis, block.weight))
    assert len(got) == len(expected) == 12
    for one, other in zip(
        sorted(got, key=_key), sorted(expected, key=_key), strict=True
    ):
        assert one[3] == other[3]
        assert (*one[:3], *one[4:]) == pytest.approx(
            (*other[:3], *other[4:]), rel=1e-12
        )


# --- none, or fewer ----------------------------------------------------------


def _bad_field(value):
    def change(lens):
        lens.fields.fields[2]._weight = value

    return change


def _bad_color(index, value):
    def change(lens):
        lens.wavelengths.wavelengths[index]._weight = value

    return change


def _bad_v(value):
    def change(lens):
        lens.fields.fields[2].vy = value

    return change


def _bad_value(value):
    def change(lens):
        lens.wavelengths.wavelengths[0]._value_in_um = value

    return change


_NOT_A_WEIGHT = [0.0, -1.0, math.nan, math.inf]


@pytest.fixture
def any_color():
    """A lateral_color that takes any color, so that the helper alone chooses."""
    real = operand_registry.get("lateral_color")
    operand_registry.register("lateral_color", lambda **kw: 0.0, overwrite=True)
    try:
        yield
    finally:
        operand_registry.register("lateral_color", real, overwrite=True)


@pytest.mark.parametrize(
    ("change", "count"),
    [
        (lambda lens: None, 4),
        *[(_bad_field(value), 2) for value in _NOT_A_WEIGHT],
        *[(_bad_color(0, value), 2) for value in _NOT_A_WEIGHT],
        *[(_bad_color(1, value), 0) for value in _NOT_A_WEIGHT],
        *[(_bad_v(value), 2) for value in (1.0, 1.5, math.nan, -math.inf)],
        *[(_bad_value(value), 2) for value in (0.0, -0.48, math.nan, math.inf)],
    ],
)
def test_a_row_needs_weights_a_color_and_room(any_color, change, count):
    lens = _lens(TWO_FIELDS)
    change(lens)
    assert len(_rows(lens)) == count


@pytest.mark.parametrize(
    "colors",
    [((0.55, 1.0),), ((0.55, 1.0), (0.55 + 5e-10, 1.0))],
    ids=["one_color", "the_primary_again"],
)
def test_no_second_color_no_rows(any_color, colors):
    assert _rows(_lens(TWO_FIELDS, colors)) == []


@pytest.mark.parametrize("merit", [None, {**WAVEFRONT, "kind": "spot"}])
def test_only_the_wavefront_merit_gets_rows(merit):
    assert _rows(_lens(TWO_FIELDS), merit) == []


@pytest.mark.parametrize("fno", [0.0, math.nan, math.inf, "raises"])
def test_no_f_number_no_rows(monkeypatch, fno):
    def read(self):
        if fno == "raises":
            raise ValueError("no F-number")
        return be.array(fno)

    lens = _lens(TWO_FIELDS)
    monkeypatch.setattr(Paraxial, "FNO", read)
    assert _rows(lens) == []


def test_a_negative_f_number_counts_by_its_size(monkeypatch):
    lens = _lens(TWO_FIELDS)
    monkeypatch.setattr(Paraxial, "FNO", lambda self: be.array(-4.0))
    rows = _rows(lens)
    assert len(rows) == 4
    for row in rows:
        color = row.wavelength
        assert row.weight == pytest.approx(250 / (4.0 * color), rel=1e-12)


def test_field_coordinates_as_arrays_of_one_element_are_taken(monkeypatch):
    """Mutations: float() alone in place of _scalar; hx and hy not converted."""
    lens = _lens(TWO_FIELDS)
    plain = [(row.weight, row.Hx, row.Hy) for row in _rows(lens)]
    coords = lens.fields.get_field_coords()
    monkeypatch.setattr(
        lens.fields,
        "get_field_coords",
        lambda: [(np.array([hx]), np.array([hy])) for hx, hy in coords],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        rows = _rows(lens)
    assert all(type(v) is float for row in rows for v in (row.Hx, row.Hy))
    assert [(row.weight, row.Hx, row.Hy) for row in rows] == plain
    assert len(plain) == 4


ONE_FIELD = [(0, 0, 0, 0, 1), (0, 14, 0, 0, 1)]


@pytest.mark.parametrize(
    ("merit_weight", "color_weight"),
    [(1e-200, 1e-320), (1e200, 1e308)],
    ids=["underflow", "overflow"],
)
def test_a_row_whose_weight_leaves_the_floats_is_left_out(merit_weight, color_weight):
    """Mutations: the weight not asked after the product, above 0 or finite."""
    lens = _lens(ONE_FIELD, ((0.48, color_weight), (0.55, 1.0), (0.65, 1.0)))
    (row,) = _rows(lens, {**WAVEFRONT, "weight": merit_weight})
    assert row.wavelength == 0.65
    assert 0 < row.weight < math.inf


# the smallest number above 0: times a color of 0.5 um or less it is 0
TINY = math.ulp(0.0)


def test_an_f_number_next_to_0_gives_no_row(monkeypatch):
    """Mutation: no guard around the weight."""
    lens = _lens(TWO_FIELDS)
    assert TINY * 0.48 == 0.0
    monkeypatch.setattr(Paraxial, "FNO", lambda self: be.array(TINY))
    assert _rows(lens) == []


def test_an_f_number_next_to_0_refuses_no_dry_run(session, cooke, monkeypatch):
    """Mutation: no guard around the weight."""
    monkeypatch.setattr(Paraxial, "FNO", lambda self: be.array(TINY))

    def dry():
        result = session.optimize(
            cooke,
            SIX_RADII,
            default_merit={"kind": "wavefront"},
            floors=None,
            dry_run=True,
        )
        json.dumps(result, allow_nan=False)
        return result["ready"], result["gates"]

    with_rows = dry()
    monkeypatch.setattr(ses, "_color_rows", lambda *args: None)
    assert with_rows == dry()


# --- the size of a row -------------------------------------------------------


def _tilt_rms(shift_mm, fno, color_um):
    """RMS over a round pupil, in waves, of the OPD of a tilt for ``shift_mm``."""
    nodes, weights = np.polynomial.legendre.leggauss(8)
    rho = np.sqrt((nodes + 1) / 2)
    theta = 2 * np.pi * np.arange(16) / 16
    px = np.outer(rho, np.cos(theta))
    quad = np.outer(weights / 2, np.full(16, 1 / 16))
    opd = shift_mm * px / (2 * fno) / (color_um * 1e-3)
    mean = np.sum(quad * opd)
    return math.sqrt(np.sum(quad * (opd - mean) ** 2))


@pytest.mark.parametrize("fno", [2.0, 8.0])
def test_a_row_is_the_rms_of_the_tilt_it_stands_for(monkeypatch, fno):
    lens = _lens([(0, 0, 0, 0, 1), (0, 14, 0, 0, 1)])
    monkeypatch.setattr(Paraxial, "FNO", lambda self: be.array(fno))
    rows = _rows(lens)
    assert sorted(row.wavelength for row in rows) == [0.48, 0.65]
    for row in rows:
        shift = _value(row)
        assert abs(shift) > 1e-6
        color = row.wavelength
        assert abs(shift) * row.weight == pytest.approx(
            _tilt_rms(abs(shift), fno, color), rel=1e-12
        )


# --- one bad row -------------------------------------------------------------


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, "raises"])
def test_one_bad_row_is_left_out_by_itself(monkeypatch, bad):
    lens = _lens(TWO_FIELDS)
    everything = [(row.Hy, row.wavelength) for row in _rows(lens)]
    assert len(everything) == 4
    gone = everything[1]
    real = operand_registry.get("lateral_color")

    def read(optic, Hx, Hy, wavelength, axis="y"):
        if (Hy, wavelength) == gone:
            if bad == "raises":
                raise RuntimeError("no chief ray")
            return be.array(bad)
        return real(optic, Hx, Hy, wavelength, axis)

    operand_registry.register("lateral_color", read, overwrite=True)
    try:
        rows = _rows(lens)
    finally:
        operand_registry.register("lateral_color", real, overwrite=True)
    left = [(row.Hy, row.wavelength) for row in rows]
    assert left == [pair for pair in everything if pair != gone]


# --- the dry run and the batch plan ------------------------------------------


def test_the_rows_are_there_for_the_dry_run_and_the_batch_plan(
    session, cooke, monkeypatch
):
    # the count is of the run's problem; merit_now builds its own
    monkeypatch.setattr(ses, "_merit_now", lambda *args: None)
    batched = []
    real = OptimizationProblem.enable_batching

    def enable(self):
        batched.append(len(_color_blocks(self)))
        return real(self)

    seen = []

    def gates(problem, lens):
        seen.append(_num(problem.sum_squared()))
        return []

    monkeypatch.setattr(OptimizationProblem, "enable_batching", enable)
    monkeypatch.setattr(ses, "_opt_gates", gates)
    monkeypatch.setattr(opt, "minimize", _unchanged)
    keywords = {"default_merit": {"kind": "wavefront"}, "floors": None}
    session.optimize(cooke, SIX_RADII, dry_run=True, **keywords)
    result = session.optimize(cooke, SIX_RADII, **keywords)
    json.dumps(result, allow_nan=False)
    # two colors beside the primary, two fields off the axis
    assert batched == [4, 4]
    assert seen == [pytest.approx(result["merit_before"], rel=1e-12)]
    alone = OptimizationProblem(batching=False)
    alone.add_default_merit(session._get(cooke), **WAVEFRONT)
    assert result["merit_before"] != pytest.approx(_num(alone.sum_squared()), rel=1e-6)


def _unchanged(problem, method, **kwargs):
    return _Result()


class _Result:
    status, nit, message, success = 1, 0, "stubbed run", True


# --- the floors, the limit and the quality numbers ---------------------------

GIVEN = {"min_center_glass": 1.0, "min_center_air": 0.5}
# a free gap, so that floor rows stay in the merit
WITH_GAP = [*SIX_RADII, {"type": "thickness", "surface": 2}]


def test_the_floor_rows_weigh_as_without_the_color_rows(session, cooke, monkeypatch):
    seen = []

    def gates(problem, lens):
        assert _color_blocks(problem)
        seen.extend(
            row.weight
            for row in problem.operands.operands
            if row.operand_type == "center_thickness"
        )
        return []

    monkeypatch.setattr(ses, "_opt_gates", gates)
    result = session.optimize(
        cooke,
        WITH_GAP,
        [F2],
        floors=GIVEN,
        default_merit={"kind": "wavefront"},
        dry_run=True,
    )
    json.dumps(result, allow_nan=False)
    assert seen
    # given floors with a default merit: 100 times the wavefront merit's 10
    assert set(seen) == {1000.0}


def test_the_rows_do_not_count_toward_the_operand_limit(session, cooke, monkeypatch):
    # the count is of the run's problem; merit_now builds its own
    monkeypatch.setattr(ses, "_merit_now", lambda *args: None)
    batched = []
    real = OptimizationProblem.enable_batching

    def enable(self):
        batched.append(len(_color_blocks(self)))
        return real(self)

    monkeypatch.setattr(OptimizationProblem, "enable_batching", enable)
    rows = [{"name": "center_thickness", "surface_number": 1, "target": 3.0}] * 200
    result = session.optimize(
        cooke,
        SIX_RADII,
        rows,
        default_merit={"kind": "wavefront"},
        floors=None,
        dry_run=True,
    )
    json.dumps(result, allow_nan=False)
    assert result["ready"] is True, result["gates"]
    assert batched == [4]


@pytest.mark.parametrize("which", ["quality_before", "quality_after"])
def test_the_quality_numbers_hold_the_color_rows(session, cooke, monkeypatch, which):
    lens = session._get(cooke).__class__.from_dict(session._get(cooke).to_dict())
    references = []
    for colored in (True, False):
        reference = OptimizationProblem(batching=False)
        reference.add_operand(
            operand_type="f2", target=50.0, weight=1.0, input_data={"optic": lens}
        )
        reference.add_default_merit(lens, **WAVEFRONT)
        if colored:
            ses._color_rows(reference, lens, WAVEFRONT)
        references.append(reference)
    before = [_num(reference.sum_squared()) for reference in references]
    radius = _num(lens.surfaces[1].geometry.radius) * 1.001
    lens.updater.set_radius(radius, 1)
    after = [_num(reference.sum_squared()) for reference in references]

    def change(problem, method, **kwargs):
        problem.variables[0].optic.updater.set_radius(radius, 1)
        return _Result()

    monkeypatch.setattr(opt, "minimize", change)
    result = session.optimize(
        cooke, WITH_GAP, [F2], floors=GIVEN, default_merit={"kind": "wavefront"}
    )
    json.dumps(result, allow_nan=False)
    colored, plain = before if which == "quality_before" else after
    assert colored != pytest.approx(plain, rel=1e-6)
    assert result[which] == pytest.approx(colored, rel=1e-9)


# --- what the watch window is sent -------------------------------------------


def test_the_window_is_not_sent_our_rows(tmp_path):
    session, viewer, handle = _fresh(tmp_path)
    try:
        color = float(session._get(handle).wavelengths.wavelengths[0].value)
        own = {
            "name": "lateral_color",
            "Hx": 0.0,
            "Hy": 1.0,
            "wavelength": color,
            "axis": "y",
            "target": 0.0,
        }
        # the very weight of our own row for this field and color
        fno = abs(_num(session._get(handle).paraxial.FNO()))
        own["weight"] = 250 / (fno * color)
        result = session.optimize(
            handle,
            WITH_GAP,
            [F2, own],
            floors=GIVEN,
            default_merit={"kind": "wavefront"},
            maxiter=5,
        )
        events = _await(viewer, "optimize")
    finally:
        session.close()
        viewer.close()
    json.dumps(result, allow_nan=False)
    (setup,) = _only(events, "setup")
    sent = setup["operands"]
    assert [row["type"] for row in sent[:2]] == ["f2", "lateral_color"]
    assert sent[1]["weight"] == own["weight"]
    assert sent[2:]
    assert {row["type"] for row in sent[2:]} == {"center_thickness"}


# --- a ramp ------------------------------------------------------------------


def test_each_step_of_a_ramp_has_its_own_f_number(session, cooke, monkeypatch):
    # the count is of the run's problem; merit_now builds its own
    monkeypatch.setattr(ses, "_merit_now", lambda *args: None)
    seen = []
    real = OptimizationProblem.enable_batching

    def spy(self):
        rows = _color_blocks(self)
        assert rows
        fno = abs(_num(rows[0].optic.paraxial.FNO()))
        made = [250 / (row.weight * row.wavelength) for row in rows]
        seen.append((fno, made))
        return real(self)

    monkeypatch.setattr(OptimizationProblem, "enable_batching", spy)
    epd = _num(session._get(cooke).aperture.value)
    result = session.ramp_aperture(
        cooke,
        1.2 * epd,
        ONE_RADIUS,
        default_merit={"kind": "wavefront"},
        floors=None,
        step=0.1 * epd,
        maxiter=5,
        max_seconds=300,
    )
    json.dumps(result, allow_nan=False)
    assert result["reached_target"] is True, result["steps"]
    for fno, made in seen:
        assert made == pytest.approx([fno] * len(made), rel=1e-12)
    # the dry run at the start and two steps, each faster than the one before
    assert len(seen) == 3
    assert seen[0][0] > seen[1][0] * 1.05 > seen[2][0] * 1.1


# --- a lens made under torch -------------------------------------------------


def test_a_lens_made_under_torch_is_taken():
    torch = pytest.importorskip("torch")
    plain = [(row.weight, row.Hy) for row in _rows(CookeTriplet())]
    try:
        be.set_backend("torch")
        be.set_device("cpu")
        be.grad_mode.enable()
        be.set_precision("float64")
        lens = CookeTriplet()
        assert isinstance(lens.paraxial.FNO(), torch.Tensor)
        rows = _rows(lens)
    finally:
        be.set_backend("numpy")
    for row in rows:
        numbers = (row.weight, row.Hx, row.Hy, row.wavelength)
        assert all(type(number) is float for number in numbers)
    made = [(row.weight, row.Hy) for row in rows]
    assert len(made) == len(plain) == 4
    for one, other in zip(made, plain, strict=True):
        assert one == pytest.approx(other, rel=1e-9)


# --- a real run --------------------------------------------------------------


# A budget of evaluations, not of time, so the run is the same on any machine.
MAXITER = 1000


def _worst_all_color(session):
    """TessarLens after one run on the wavefront merit, over three fields."""
    handle = session.load_lens(sample="TessarLens")["handle"]
    lens = session._get(handle)
    # the factor of two below holds with paraxial aiming; with real aiming the
    # same two runs give 0.051 and 0.077 waves
    lens.ray_tracer.set_aiming("paraxial")
    focal = _num(lens.paraxial.f2())
    inner = range(1, len(lens.surfaces) - 1)
    variables = [
        {"type": "radius", "surface": k}
        for k in inner
        if math.isfinite(_num(lens.surfaces[k].geometry.radius))
    ]
    variables += [
        {"type": "thickness", "surface": k, "min": 0.0004 * focal, "max": focal}
        for k in inner
    ]
    result = session.optimize(
        handle,
        variables,
        [{"name": "f2", "target": focal}],
        default_merit={"kind": "wavefront"},
        maxiter=MAXITER,
        max_seconds=300,
    )
    json.dumps(result, allow_nan=False)
    assert result["verdict"] == "pass", result["why"]
    assert result["stop_reason"] != "time_budget"
    measured = session.evaluate(handle, ["rms_wfe_poly_waves"], [0.0, 0.7, 1.0])
    return max(row["value"] for row in measured["rows"])


def test_a_real_run_keeps_the_colors_together(tmp_path, monkeypatch):
    with_rows = _worst_all_color(DesignSession(tmp_path))
    monkeypatch.setattr(ses, "_color_rows", lambda *a: None)
    without = _worst_all_color(DesignSession(tmp_path))
    print(f"worst all-color RMS wavefront: {with_rows:.4f}, without {without:.4f}")
    assert with_rows < 0.5 * without


# --- what the texts say ------------------------------------------------------

_REFERENCE = _SKILL / "references" / "merit-and-optimization.md"


def _flat(source):
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8")
    else:
        text = inspect.getdoc(source)
    return " ".join(text.split())


@pytest.mark.parametrize(
    ("source", "sentence"),
    [
        (
            DesignSession.optimize,
            '"wavefront" measures each wavelength against its own reference; rows '
            "are added that count the shift of each color from the primary like "
            "the tilt it is, on a single lens and at every position of a zoom.",
        ),
        (
            DesignSession.optimize,
            'Such rows of your own are needed without the "wavefront" merit.',
        ),
        (
            _REFERENCE,
            '`optimize` counts lateral colour in its `"wavefront"` default merit by '
            "itself, on a single lens and at every position of a zoom: the shift "
            "from the primary like the tilt it is. In a wavefront merit of your "
            "own rows lateral colour is not seen: there add a `lateral_color` row "
            "for each outer wavelength at the outer fields, target 0.",
        ),
        (_REFERENCE, "against per-colour rows alone"),
        (_REFERENCE, "The watch window lists rows of your own but cannot evaluate"),
    ],
)
def test_the_texts_say_what_the_rows_do(source, sentence):
    assert sentence in _flat(source)


@pytest.mark.parametrize(
    ("source", "sentence"),
    [
        (DesignSession.optimize, "on a zoom it does not see lateral color"),
        (DesignSession.optimize, '"wavefront" merit or on a zoom'),
        (_REFERENCE, "On a zoom, and in a wavefront merit"),
    ],
)
def test_no_text_says_a_zoom_does_not_see_color(source, sentence):
    assert sentence not in _flat(source)


def test_the_fix_of_the_start_check_names_both_blocks():
    assert "for DefaultMeritBlock and LateralColorBlock rows" in ses._START_CHECK_FIX


# --- one block per row -------------------------------------------------------


def _solve(monkeypatch, *, blocks, merit_fails):
    """One run whose first color row is nan in every trial that raises radius 1.

    Args:
        monkeypatch: The patcher.
        blocks: The color rows as ``_color_rows`` adds them, else as operands.
        merit_fails: The default merit's rows of that field and color are nan in
            those trials too, as when the chief ray itself is lost.

    Returns:
        What the run ended with, the drops asked and done, and the sizes of
        the color blocks.
    """
    lens = DoubleGauss()
    limit = _num(lens.surfaces[1].geometry.radius)
    made = []
    failed = []

    def bad(optic):
        return _num(optic.surfaces[1].geometry.radius) > limit

    def is_first(wavelength, Hy):
        return (wavelength, Hy) == (made[0].wavelength, made[0].Hy)

    class Failing(opt.LateralColorBlock):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

        def residuals(self, context):
            row = super().residuals(context)
            if is_first(self.wavelength, self.Hy) and bad(self.optic):
                failed.append(1)
                return row * be.nan
            return row

    real = operand_registry.get("lateral_color")

    def read(optic, Hx, Hy, wavelength, axis="y"):
        value = real(optic, Hx, Hy, wavelength, axis)
        if is_first(wavelength, Hy) and bad(optic):
            failed.append(1)
            return value * be.nan
        return value

    real_merit = DefaultMeritBlock.residuals

    def merit_rows(self, context):
        rows = real_merit(self, context)
        if not bad(self.optic):
            return rows
        colors = [_num(w) for w in self.optic.wavelengths.get_wavelengths()]
        heights = [_num(c[1]) for c in self.optic.fields.get_field_coords()]
        size = rows.shape[0] // (len(colors) * len(heights))
        mask = np.ones(rows.shape[0])
        at = 0
        for hy in heights:
            for color in colors:
                if is_first(color, hy):
                    mask[at : at + size] = np.nan
                at += size
        return rows * be.array(mask)

    drops = []
    real_drop = OptimizationProblem.drop_block_rows

    def drop(self, rows):
        done = real_drop(self, rows)
        drops.append((len(rows), int(done)))
        return done

    with monkeypatch.context() as patch:
        patch.setattr(ses, "LateralColorBlock", Failing)
        patch.setattr(OptimizationProblem, "drop_block_rows", drop)
        if merit_fails:
            patch.setattr(DefaultMeritBlock, "residuals", merit_rows)
        problem = OptimizationProblem(batching=False)
        problem.add_default_merit(lens, **WAVEFRONT)
        ses._color_rows(problem, lens, WAVEFRONT)
        sizes = [block.size() for block in problem.residual_blocks[1:]]
        if not blocks:
            for block in made:
                problem.add_operand(
                    operand_type="lateral_color",
                    target=0.0,
                    weight=block.weight,
                    input_data={
                        "optic": lens,
                        "Hx": block.Hx,
                        "Hy": block.Hy,
                        "wavelength": block.wavelength,
                        "axis": block.axis,
                    },
                )
            problem.residual_blocks = problem.residual_blocks[:1]
        radii = [
            k
            for k in range(1, len(lens.surfaces) - 1)
            if math.isfinite(_num(lens.surfaces[k].geometry.radius))
        ][:5]
        for k in radii:
            problem.add_variable(lens, "radius", surface_number=k)
        problem.enable_batching()
        operand_registry.register("lateral_color", read, overwrite=True)
        try:
            result = minimize(problem, "dls", maxiter=400, disp=False)
            merit = _num(problem.sum_squared())
        finally:
            operand_registry.register("lateral_color", real, overwrite=True)
    assert failed
    end = (
        [_num(lens.surfaces[k].geometry.radius) for k in radii],
        merit,
        str(result.message),
        int(result.nit),
    )
    return end, drops, sizes


@pytest.mark.parametrize("merit_fails", [False, True], ids=["color", "chief_ray"])
def test_a_color_row_that_fails_ends_the_run_as_the_operand_does(
    monkeypatch, merit_fails
):
    """Mutation: all rows in one block, which ends with a merit that is nan."""
    (radii, merit, message, steps), drops, sizes = _solve(
        monkeypatch, blocks=True, merit_fails=merit_fails
    )
    wanted, wanted_drops, _ = _solve(
        monkeypatch, blocks=False, merit_fails=merit_fails
    )
    assert math.isfinite(merit)
    assert radii == pytest.approx(wanted[0], rel=1e-9)
    assert merit == pytest.approx(wanted[1], rel=1e-9)
    assert (message, steps) == wanted[2:]
    # as many blocks as rows, each of one row
    assert sizes == [1] * 4
    # the solver asked to drop rows; beside operands it drops none
    assert drops
    assert not any(done for _, done in wanted_drops)
    if merit_fails:
        # the merit's rows of the lost chief ray go, the color row is refused
        assert (19, 18) in drops
        assert drops[-1] == (1, 0)
    else:
        assert not any(done for _, done in drops)


# --- every position of a zoom ------------------------------------------------

SHARES = [1.0, 2.0, 0.5]
ZOOM_MERIT = {"kind": "wavefront", "weight": 3.0, "position_weights": SHARES}


def _epd_zoom(session):
    """The three-group zoom at a fixed pupil, so each position has its F-number."""
    lens = _base()
    lens.set_aperture("EPD", 10.0)
    handle = _put(session, lens)
    json.dumps(session.set_zoom(handle, _positions()), allow_nan=False)
    return handle


def _spy_batching(monkeypatch):
    """Each problem as it is batched, with the F-number of each of its color rows."""
    # the count is of the run's problem; merit_now builds its own
    monkeypatch.setattr(ses, "_merit_now", lambda *args: None)
    seen = []
    real = OptimizationProblem.enable_batching

    def spy(self):
        numbers = [
            abs(_num(block.optic.paraxial.FNO())) for block in _color_blocks(self)
        ]
        seen.append((self, numbers))
        return real(self)

    monkeypatch.setattr(OptimizationProblem, "enable_batching", spy)
    return seen


def _position_merits(session, handle):
    """Each position's merit by itself, on a lens of its own.

    Returns:
        Per position the lens, the default merit's problem and the one that also
        holds the color rows.
    """
    base = session._get(handle)
    zoom = session._zooms[handle]
    merits = []
    for i, share in enumerate(SHARES):
        view = position_lens(base, zoom, i)
        merit = {**WAVEFRONT, "weight": 3.0 * share}
        plain = OptimizationProblem(batching=False)
        plain.add_default_merit(view, **merit)
        colored = OptimizationProblem(batching=False)
        colored.add_default_merit(view, **merit)
        ses._color_rows(colored, view, merit)
        merits.append((view, plain, colored))
    return merits


def test_every_position_of_a_zoom_has_its_rows(session, monkeypatch):
    handle = _epd_zoom(session)
    merits = _position_merits(session, handle)
    before = [_num(colored.sum_squared()) for _, _, colored in merits]
    for value, (_, plain, _) in zip(before, merits, strict=True):
        assert value != pytest.approx(_num(plain.sum_squared()), rel=1e-6)
    for view, _, _ in merits:
        view.updater.set_radius(81.0, 1)
    after = [_num(colored.sum_squared()) for _, _, colored in merits]
    assert after != pytest.approx(before, rel=1e-6)

    seen = _spy_batching(monkeypatch)

    def change(problem):
        problem.variables[0].optic.updater.set_radius(81.0, 1)

    _stub(monkeypatch, change)
    result = session.optimize(
        handle, ONE_RADIUS, default_merit=ZOOM_MERIT, floors=None
    )
    json.dumps(result, allow_nan=False)

    ((problem, fnos),) = seen
    blocks = _color_blocks(problem)
    views = list(dict.fromkeys(block.optic for block in blocks))
    assert len(views) == 3
    assert [views.index(block.optic) for block in blocks] == [0, 0, 1, 1, 2, 2]
    per_position = fnos[::2]
    assert max(per_position) > 1.05 * min(per_position)
    for block, fno in zip(blocks, fnos, strict=True):
        share = SHARES[views.index(block.optic)]
        wanted = 3.0 * share * 250 / (fno * block.wavelength)
        assert block.weight == pytest.approx(wanted, rel=1e-12)

    positions = result["positions"]
    assert [row["merit_before"] for row in positions] == pytest.approx(
        before, rel=1e-9
    )
    assert [row["merit_after"] for row in positions] == pytest.approx(after, rel=1e-9)
    assert result["merit_before"] == pytest.approx(sum(before), rel=1e-9)
    assert result["quality_before"] == pytest.approx(
        result["merit_before"], rel=1e-12
    )


# --- a zoom with and without floors ------------------------------------------


@pytest.mark.parametrize("floors", ["default", None])
def test_a_zoom_with_the_rows_is_dry_run_and_kept(session, monkeypatch, floors):
    handle = _epd_zoom(session)
    seen = _spy_batching(monkeypatch)
    keywords = {
        "default_merit": {"kind": "wavefront", "weight": 3.0},
        "floors": floors,
    }
    dry = session.optimize(handle, ONE_RADIUS, dry_run=True, **keywords)
    json.dumps(dry, allow_nan=False)
    assert dry["ready"] is True, dry["gates"]
    result = session.optimize(
        handle, ONE_RADIUS, maxiter=30, max_seconds=300, **keywords
    )
    json.dumps(result, allow_nan=False)
    assert result["verdict"] == "pass", result["why"]
    monkeypatch.setattr(ses, "_color_rows", lambda *args: None)
    session.optimize(
        _epd_zoom(session), ONE_RADIUS, dry_run=True, **keywords
    )

    problems = [problem for problem, _ in seen]
    assert [len(_color_blocks(problem)) for problem in problems] == [6, 6, 0]
    floor_rows = [_floor_rows(problem) for problem in problems]
    assert floor_rows[0] == floor_rows[2]
    assert floor_rows[1] == floor_rows[2]
    if floors is None:
        assert floor_rows[2] == []
    else:
        assert {row[4] for row in floor_rows[2]} == {30.0}


def test_a_zoom_on_the_spot_merit_gets_no_color_rows(session, monkeypatch):
    handle = _epd_zoom(session)
    seen = _spy_batching(monkeypatch)
    result = session.optimize(
        handle,
        ONE_RADIUS,
        default_merit={"kind": "spot"},
        floors=None,
        dry_run=True,
    )
    json.dumps(result, allow_nan=False)
    ((problem, _),) = seen
    assert _color_blocks(problem) == []
    assert len(problem.residual_blocks) == 3
