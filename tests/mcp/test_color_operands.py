"""The operands ``lateral_color`` and ``rms_wavefront_all`` as rows of optimize.

The mutations these catch: the two colors swapped, an absolute value, x read for y and
``Hx`` dropped; a value that is not 0 on axis; an input check left out or the trace run
before it, and a refusal that loses its code; a ray's intensity looked at; a row that
returns a constant; a default ``num_rays`` lost; a row a dry run cannot take; a value
turned into a float, which drops the torch gradient; a registration that fails on
reload, overwrites a foreign function or is missing after ``import design``; and a text
that names neither operand. Every tool result passes ``json.dumps(...,
allow_nan=False)``.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

import optiland.backend as be

pytest.importorskip("mcp")

from optiland import operand_registry  # noqa: E402
from optiland.physical_apertures import RadialAperture  # noqa: E402
from optiland.samples.objectives import ReverseTelephoto  # noqa: E402
from optivibe_optiland.design import rms_wfe_polychromatic  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

_REFERENCE = (
    Path(__file__).parents[2]
    / "skills/optiland-design/references/merit-and-optimization.md"
)
ONE_RADIUS = [{"type": "radius", "surface": 1}]
FIELDS = [(0.0, 1.0), (0.7, 0.7)]


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _load(session, sample="ReverseTelephoto"):
    handle = session.load_lens(sample=sample)["handle"]
    return handle, session._get(handle)


def _dumps(result):
    return json.dumps(result, allow_nan=False)


def _shape(lens):
    return json.dumps(lens.to_dict(), sort_keys=True, default=str)


def _call(name, lens, **inputs):
    return operand_registry.get(name)(optic=lens, **inputs)


def _lateral(lens, Hx, Hy, wavelength, **inputs):
    value = _call(
        "lateral_color", lens, Hx=Hx, Hy=Hy, wavelength=wavelength, **inputs
    )
    return float(be.to_numpy(value))


def _difference(lens, axis, Hx, Hy, wavelength):
    """The same number from two of Optiland's own intercept operands."""
    color, primary = (
        float(
            be.to_numpy(
                _call(
                    f"real_{axis}_intercept",
                    lens,
                    surface_number=-1,
                    Hx=Hx,
                    Hy=Hy,
                    Px=0.0,
                    Py=0.0,
                    wavelength=w,
                )
            )
        )
        for w in (wavelength, lens.primary_wavelength)
    )
    return color - primary


def _outer(lens):
    wavelengths = lens.wavelengths.get_wavelengths()
    return wavelengths[0], wavelengths[-1]


def _row(wavelength, Hx=0.0, Hy=1.0, **extra):
    return {
        "name": "lateral_color",
        "Hx": Hx,
        "Hy": Hy,
        "wavelength": wavelength,
        "target": 0.0,
        **extra,
    }


# --- the value -------------------------------------------------------------------


@pytest.mark.parametrize(("Hx", "Hy"), FIELDS)
def test_it_is_the_difference_of_two_y_intercepts(Hx, Hy):
    lens = ReverseTelephoto()
    values = []
    for wavelength in _outer(lens):
        expected = _difference(lens, "y", Hx, Hy, wavelength)
        assert abs(expected) > 1e-5
        values.append(_lateral(lens, Hx, Hy, wavelength))
        assert values[-1] == pytest.approx(expected, rel=1e-9)
    assert min(values) < 0.0 < max(values)


def test_axis_x_is_the_difference_of_two_x_intercepts():
    lens = ReverseTelephoto()
    values = []
    for wavelength in _outer(lens):
        expected = _difference(lens, "x", 0.7, 0.7, wavelength)
        assert abs(expected) > 1e-5
        values.append(_lateral(lens, 0.7, 0.7, wavelength, axis="x"))
        assert values[-1] == pytest.approx(expected, rel=1e-9)
    assert min(values) < 0.0 < max(values)
    # and with no x field there is no x difference, while there is a y one
    wavelength = _outer(lens)[0]
    assert _lateral(lens, 0.0, 1.0, wavelength, axis="x") == 0.0
    assert _lateral(lens, 0.0, 1.0, wavelength, axis="y") != 0.0


def test_it_is_zero_on_axis():
    lens = ReverseTelephoto()
    for wavelength in _outer(lens):
        for axis in ("x", "y"):
            assert _lateral(lens, 0.0, 0.0, wavelength, axis=axis) == pytest.approx(
                0.0, abs=1e-12
            )


# --- what is refused ---------------------------------------------------------------

PRIMARY = 0.5876
BAD = [
    {"wavelength": PRIMARY},
    {"wavelength": PRIMARY + 5e-10},
    {"wavelength": PRIMARY - 5e-10},
    {"wavelength": "primary"},
    {"wavelength": "all"},
    {"wavelength": math.nan},
    {"wavelength": math.inf},
    {"wavelength": 0},
    {"wavelength": -0.5},
    {"wavelength": True},
    {"wavelength": 0.4861, "axis": "z"},
]
BAD_IDS = [
    "primary",
    "primary+5e-10",
    "primary-5e-10",
    "'primary'",
    "'all'",
    "nan",
    "inf",
    "0",
    "-0.5",
    "True",
    "axis z",
]


@pytest.mark.parametrize("bad", BAD, ids=BAD_IDS)
def test_a_bad_input_is_a_value_error_before_any_trace(bad, monkeypatch):
    lens = ReverseTelephoto()
    assert lens.primary_wavelength == PRIMARY

    def traced(*args, **kwargs):
        raise AssertionError("traced")

    monkeypatch.setattr(lens, "trace_generic", traced)
    with pytest.raises(ValueError, match=r"^lateral_color: "):
        _call("lateral_color", lens, Hx=0.0, Hy=1.0, **bad)


@pytest.mark.parametrize("bad", BAD, ids=BAD_IDS)
def test_a_bad_input_refuses_optimize_and_keeps_the_lens(session, bad):
    handle, lens = _load(session)
    before = _shape(lens)
    row = {"name": "lateral_color", "Hx": 0.0, "Hy": 1.0, "target": 0.0, **bad}
    with pytest.raises(ValueError, match=r"^\[optic_refused\].*lateral_color: "):
        session.optimize(handle, ONE_RADIUS, [row], floors=None)
    assert session._get(handle) is lens
    assert _shape(lens) == before


def test_a_wavelength_just_off_the_primary_is_taken():
    lens = ReverseTelephoto()
    value = _lateral(lens, 0.0, 1.0, PRIMARY + 1e-6)
    assert math.isfinite(value)
    assert value != 0.0


# --- lost and clipped rays -------------------------------------------------------


def test_a_chief_ray_that_misses_is_nan_and_the_start_is_refused(session):
    handle, lens = _load(session, "CookeTriplet")
    session.set_surface(handle, 1, radius=2.0)
    lens = session._get(handle)
    lens.ray_tracer.set_aiming("paraxial")  # real aiming steers the chief ray in
    wavelength = _outer(lens)[0]
    assert math.isnan(_lateral(lens, 0.0, 1.0, wavelength))
    before = _shape(lens)
    intercept = {
        "name": "real_y_intercept",
        "surface_number": -1,
        "Hx": 0.0,
        "Hy": 1.0,
        "Px": 0.0,
        "Py": 0.0,
        "wavelength": wavelength,
        "target": 0.0,
    }
    messages = []
    for row in (_row(wavelength), intercept):
        with pytest.raises(ValueError, match=r"^\[optic_refused\]") as refusal:
            session.optimize(
                handle, [{"type": "radius", "surface": 3}], [row], floors=None
            )
        messages.append(str(refusal.value))
    assert messages[0].replace("lateral_color", "real_y_intercept") == messages[1]
    assert _shape(session._get(handle)) == before


def test_a_clipped_chief_ray_still_has_a_height():
    lens = ReverseTelephoto()
    lens.surfaces[1].aperture = RadialAperture(r_max=0.01)
    wavelength = _outer(lens)[0]
    rays = lens.trace_generic(0.0, 1.0, 0.0, 0.0, wavelength)
    assert float(rays.i[0]) == 0.0
    expected = _difference(lens, "y", 0.0, 1.0, wavelength)
    assert abs(expected) > 1e-5
    assert _lateral(lens, 0.0, 1.0, wavelength) == pytest.approx(expected, rel=1e-9)


# --- rows of optimize ------------------------------------------------------------


def test_optimize_brings_a_lateral_color_row_down(session):
    handle, lens = _load(session)
    wavelength = _outer(lens)[0]
    start = _lateral(lens, 0.0, 1.0, wavelength)
    result = session.optimize(handle, ONE_RADIUS, [_row(wavelength)], floors=None)
    _dumps(result)
    assert result["verdict"] == "pass", result["why"]
    assert result["merit_before"] == pytest.approx(start**2, rel=1e-9)
    assert abs(_lateral(session._get(handle), 0.0, 1.0, wavelength)) < 0.1 * abs(start)


def test_an_all_color_wavefront_row(session):
    handle, lens = _load(session)
    value = rms_wfe_polychromatic(lens, 0.0, 0.7, rings=5)
    row = {
        "name": "rms_wavefront_all",
        "Hx": 0.0,
        "Hy": 0.7,
        "num_rays": 5,
        "weight": 3.0,
        "target": 0.0,
    }
    result = session.optimize(handle, ONE_RADIUS, [row], floors=None)
    _dumps(result)
    assert result["verdict"] == "pass", result["why"]
    assert result["merit_before"] == pytest.approx((3.0 * value) ** 2, rel=1e-9)
    assert result["merit_after"] < result["merit_before"]


def test_an_all_color_wavefront_row_takes_6_rings_by_default(session):
    handle, lens = _load(session, "DoubleGauss")
    # a clipping surface: here the number of rings shows in the second digit;
    # with real aiming it loses the chief ray
    lens.ray_tracer.set_aiming("paraxial")
    lens.surfaces[1].aperture = RadialAperture(r_max=14.0)
    value = rms_wfe_polychromatic(lens, 0.0, 1.0, rings=6)
    assert abs(value - rms_wfe_polychromatic(lens, 0.0, 1.0, rings=12)) > 1e-3
    row = {"name": "rms_wavefront_all", "Hx": 0.0, "Hy": 1.0, "target": 0.0}
    result = session.optimize(handle, ONE_RADIUS, [row], floors=None, maxiter=1)
    _dumps(result)
    assert result["merit_before"] == pytest.approx(value**2, rel=1e-9)


@pytest.mark.parametrize("name", ["lateral_color", "rms_wavefront_all"])
def test_a_dry_run_is_ready(session, name):
    handle, lens = _load(session)
    row = (
        _row(_outer(lens)[0])
        if name == "lateral_color"
        else {"name": name, "Hx": 0.0, "Hy": 1.0, "target": 0.0}
    )
    result = session.optimize(handle, ONE_RADIUS, [row], floors=None, dry_run=True)
    _dumps(result)
    assert result["ready"] is True, result["gates"]
    status = {gate["gate"]: gate["status"] for gate in result["gates"]}
    assert status["merit_finite"] == "pass"
    assert status["variables_move_merit"] == "pass"


# --- torch -----------------------------------------------------------------------


def test_torch_gives_the_same_value_and_a_gradient():
    torch = pytest.importorskip("torch")
    lens = ReverseTelephoto()
    wavelength = _outer(lens)[0]
    on_numpy = _lateral(lens, 0.0, 1.0, wavelength)
    radius = float(lens.surfaces[1].geometry.radius)
    be.set_backend("torch")
    be.set_device("cpu")
    be.grad_mode.enable()
    be.set_precision("float64")
    lens = ReverseTelephoto()
    variable = torch.tensor(radius, dtype=torch.float64, requires_grad=True)
    lens.updater.set_radius(variable, 1)
    value = _call("lateral_color", lens, Hx=0.0, Hy=1.0, wavelength=wavelength)
    assert isinstance(value, torch.Tensor)
    assert float(value.detach()) == pytest.approx(on_numpy, rel=1e-9)
    value.backward()
    assert math.isfinite(float(variable.grad))
    assert float(variable.grad) != 0.0


# --- registration, each in a process of its own -----------------------------------

# A reload rebinds a module's classes, which other tests hold: never do it here.
_NAMES = {"lateral_color": "optimize", "rms_wavefront_all": "tolerance"}


def _run(code):
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_importing_design_alone_registers_both():
    _run(
        "import optivibe_optiland.design\n"
        "from optiland import operand_registry\n"
        f"for name in {sorted(_NAMES)!r}:\n"
        "    assert name in operand_registry, name\n"
    )


def test_a_reload_keeps_both_names_usable():
    _run(
        "import importlib\n"
        "import optivibe_optiland.design\n"
        "from optiland import operand_registry\n"
        f"for name, module in {_NAMES!r}.items():\n"
        "    old = operand_registry.get(name)\n"
        "    importlib.reload(\n"
        "        importlib.import_module('optivibe_optiland.design.' + module))\n"
        "    new = operand_registry.get(name)\n"
        "    assert new is not old, name\n"
        "from optiland.samples.objectives import ReverseTelephoto\n"
        "lens = ReverseTelephoto()\n"
        "operand_registry.get('lateral_color')(lens, 0.0, 1.0, 0.4861)\n"
        "operand_registry.get('rms_wavefront_all')(lens, 0.0, 1.0)\n"
    )


@pytest.mark.parametrize("name", sorted(_NAMES))
def test_a_reload_does_not_take_a_foreign_name(name):
    _run(
        "import importlib\n"
        "import optivibe_optiland.design\n"
        "from optiland import operand_registry\n"
        "def foreign(optic):\n"
        "    return 0.0\n"
        f"operand_registry.register({name!r}, foreign, overwrite=True)\n"
        "module = importlib.import_module("
        f"'optivibe_optiland.design.' + {_NAMES[name]!r})\n"
        "try:\n"
        "    importlib.reload(module)\n"
        "except ValueError as exc:\n"
        f"    assert {name!r} in str(exc), exc\n"
        "else:\n"
        "    raise AssertionError('the reload took a foreign name')\n"
        f"assert operand_registry.get({name!r}) is foreign\n"
    )


# --- the texts -------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(_NAMES))
def test_the_docstring_and_the_reference_name_the_operand(name):
    assert name in DesignSession.optimize.__doc__
    assert f"`{name}`" in _REFERENCE.read_text(encoding="utf-8")


def test_the_reference_drops_the_equal_target_recipe():
    """The old recipe corrected lateral color by real_y_intercept rows at several
    wavelengths with one target. The distortion limit (min and max, one
    wavelength) stays, so a paragraph or a row that names the operand may not
    speak of a target.

    Mutation: the removed text put back.
    """
    blocks = re.split(r"\n\s*\n", _REFERENCE.read_text(encoding="utf-8"))
    assert not [
        block
        for block in blocks
        if "real_y_intercept" in block and re.search(r"\btarget\b", block)
    ]


def test_the_description_gives_the_default_axis():
    text = " ".join(DesignSession.optimize.__doc__.split())
    assert '``axis`` "y" or "x", default "y"' in text
