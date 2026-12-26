"""The tolerance tools sample the pupil evenly.

A spot operand is traced on one fixed pattern of 1024 Sobol points and the
refocus on the Gaussian quadrature; the reference here is an even square grid.
"""

from __future__ import annotations

import asyncio
import inspect
import re
from pathlib import Path

import numpy as np
import pytest

import optiland.backend as be
from optiland.samples.objectives import DoubleGauss
from optiland.samples.simple import Edmund_49_847

from optivibe_optiland.design import metrics, tolerance  # noqa: E402
from optivibe_optiland.server import create_server  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SPOT = {"type": "rms_spot_size", "Hx": 0, "Hy": 0.7}
TOLS = [{"type": "radius", "surface": 1, "limit": 0.05}]


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def gauss(session):
    return session.load_lens(sample="DoubleGauss")["handle"]


def _grid_rays(lens, hy):
    """The primary's rays on an even square grid of pupil points."""
    c = (np.arange(200) + 0.5) / 200 * 2 - 1
    px, py = map(np.ravel, np.meshgrid(c, c))
    inside = px * px + py * py <= 1
    px, py = px[inside], py[inside]
    wl = float(np.ravel(be.to_numpy(lens.primary_wavelength))[0])
    return lens.trace_generic(0 * px, 0 * px + hy, px, py, wl)


def _calls(session, handle):
    """One call of each tolerance tool on the spot."""
    keywords = {"tolerances": TOLS, "compensator": "none"}
    return {
        "sensitivity": lambda ops: session.tolerance_sensitivity(
            handle, operands=ops, **keywords
        ),
        "monte carlo": lambda ops: session.tolerance_monte_carlo(
            handle, operands=ops, trials=3, seed=5, **keywords
        ),
        "inverse": lambda ops: session.tolerance_inverse(
            handle, operands=ops, max_change=[0.002], **keywords
        ),
    }


# --- the spot: an even grid, equal calls, torch, num_rays ---------------------


def test_the_nominal_spot_agrees_with_an_even_grid(session, gauss):
    result = session.tolerance_sensitivity(
        gauss, operands=[SPOT], tolerances=TOLS, compensator="none"
    )
    rays = _grid_rays(session._get(gauss), 0.7)
    x, y = (np.asarray(be.to_numpy(a)) for a in (rays.x, rays.y))
    want = np.sqrt(np.mean((x - x.mean()) ** 2 + (y - y.mean()) ** 2))
    assert result["nominal"] == [pytest.approx(want, rel=0.002)]


@pytest.mark.parametrize("tool", ["sensitivity", "monte carlo", "inverse"])
def test_two_equal_calls_give_equal_numbers(session, gauss, tool):
    call = _calls(session, gauss)[tool]
    first, second = call([SPOT]), call([SPOT])
    first.pop("run_time_s")
    second.pop("run_time_s")
    assert first == second


def _run_direct(compensator):
    """Sensitivity on a DoubleGauss built on the active backend."""

    class Token:
        cancelled = False

    result = tolerance.run_sensitivity(
        DoubleGauss(),
        [{"type": "radius", "surface_number": 1, "limit": 0.05}],
        [{**SPOT, "wavelength": None}],
        compensator,
        cancel_token=Token(),
        deadline=1.0,
        clock=lambda: 0.0,
    )
    return result["nominal"] + [v for row in result["rows"] for v in row["results"]]


@pytest.mark.parametrize("compensator", ["none", "quick_focus"])
def test_a_torch_caller_gets_numpys_spot(compensator):
    pytest.importorskip("torch")
    want = _run_direct(compensator)
    be.set_backend("torch")
    be.set_device("cpu")
    be.set_precision("float64")
    got = _run_direct(compensator)
    assert be.get_backend() == "torch"
    assert got == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize("value", [6, 99, None])
@pytest.mark.parametrize("tool", ["sensitivity", "monte carlo", "inverse"])
def test_num_rays_on_a_spot_row_is_refused(session, gauss, tool, value):
    with pytest.raises(ValueError) as info:
        _calls(session, gauss)[tool]([{**SPOT, "num_rays": value}])
    assert str(info.value) == (
        "[bad_input] operands[0].num_rays is for rms_wavefront; a spot uses "
        "a fixed pattern of rays. Fix: leave num_rays out"
    )


@pytest.mark.parametrize("tool", ["sensitivity", "monte carlo", "inverse"])
def test_num_rays_on_a_wavefront_row_is_accepted(session, gauss, tool):
    row = {"type": "rms_wavefront", "Hx": 0, "Hy": 0, "num_rays": 6}
    assert _calls(session, gauss)[tool]([row])["handle"] == gauss


# --- the refocus --------------------------------------------------------------


def test_the_refocus_reaches_the_best_focus_of_an_even_grid():
    lens = Edmund_49_847()
    image = lens.surfaces[-1].geometry.cs
    z_image = float(np.ravel(be.to_numpy(image.z))[0])
    rays = _grid_rays(lens, 0.0)
    x, y, z, l_cos, m_cos, n_cos = (
        np.asarray(be.to_numpy(a))
        for a in (rays.x, rays.y, rays.z, rays.L, rays.M, rays.N)
    )
    u, v = l_cos / n_cos, m_cos / n_cos
    du, dv = u - u.mean(), v - v.mean()
    x, y = x + u * (z_image - z), y + v * (z_image - z)
    best = z_image - np.sum((x - x.mean()) * du + (y - y.mean()) * dv) / np.sum(
        du * du + dv * dv
    )
    tolerance.RefocusCompensator(lens).apply()
    assert float(np.ravel(be.to_numpy(image.z))[0]) == pytest.approx(best, abs=0.005)


# --- the texts ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("thing", "names"),
    [
        (DesignSession.tolerance_sensitivity, "fixed even pattern of 1024 rays"),
        (DesignSession.tolerance_monte_carlo, "fixed even pattern of 1024 rays"),
        (tolerance.RefocusCompensator, "Gaussian quadrature"),
        (tolerance._build, "1024 Sobol points"),
        (metrics._require_no_failed_rays, "Gaussian quadrature"),
    ],
    ids=["sensitivity", "monte carlo", "refocus", "build", "failed rays"],
)
def test_the_docstrings_name_the_pattern(thing, names):
    text = " ".join(inspect.getdoc(thing).split())
    assert names in text
    assert "hexapolar pattern" not in text


_SKILL = Path(__file__).parents[2] / "skills" / "optiland-design"


_DATE = re.compile(r"\b20\d\d-\d\d-\d\d\b")


def test_no_tool_text_names_a_date(tmp_path):
    server = create_server(tmp_path)
    texts = {t.name: t.description for t in asyncio.run(server.list_tools())}
    assert {
        "evaluate",
        "grade",
        "tolerance_sensitivity",
        "tolerance_monte_carlo",
        "tolerance_inverse",
    } <= set(texts)
    texts["instructions"] = server.instructions
    assert [name for name, text in texts.items() if _DATE.search(text)] == []


def test_no_skill_text_names_a_date():
    files = sorted(_SKILL.rglob("*.md"))
    assert {"SKILL.md", "grading-and-acceptance.md"} <= {f.name for f in files}
    assert [f.name for f in files if _DATE.search(f.read_text(encoding="utf-8"))] == []
