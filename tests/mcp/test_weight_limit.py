"""``optimize`` refuses a heavy operand row, and the texts say so.

The merit adds up (weight x error)^2, so a row takes at most 3, except a row
whose useful error is a small part of its unit.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from optiland import operand_registry  # noqa: E402
from test_setup_viewer_optimizer import _sent, _setup, window  # noqa: E402, F401
from test_two_stage_floors import _recording  # noqa: E402
from test_zoom import _zoom  # noqa: E402

import optivibe_optiland.design.optimize as opt  # noqa: E402
import optivibe_optiland.session as ses  # noqa: E402
from optivibe_optiland.server import create_server  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SKILLS = Path(__file__).resolve().parents[2] / "skills"
RADIUS = [{"type": "radius", "surface": 1}]
# The rows optimize takes with any weight, written out.
FREE = {
    "lateral_color",
    "boresight_x",
    "boresight_y",
    "real_x_intercept",
    "real_y_intercept",
    "real_x_intercept_lcs",
    "real_y_intercept_lcs",
    "real_L",
    "real_M",
    "real_N",
    "mtf",
    "rms_spot_size",
    "rms_spot_all",
    "TSC",
    "TCC",
    "TAC",
    "TPC",
    "TAchC",
    "TchC",
    "TSC_sum",
    "TCC_sum",
    "TAC_sum",
    "TPC_sum",
    "TAchC_sum",
    "TchC_sum",
}


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


def _f2(weight, **more):
    return {"name": "f2", "target": 50.0, "weight": weight, **more}


def _held(session, handle):
    """What a refusal must leave as it was."""
    lens = session._get(handle)
    return (
        lens,
        json.dumps(lens.to_dict(), sort_keys=True, default=str),
        sorted(session._lenses),
        sorted(p.name for p in session.root.rglob("*")),
    )


def _never_minimize(monkeypatch):
    def boom(problem, method, **kwargs):
        raise AssertionError("the optimizer ran")

    monkeypatch.setattr(opt, "minimize", boom)


def _refusal(call) -> str:
    with pytest.raises(ValueError) as info:
        call()
    return str(info.value)


def _optimize(session, handle, rows, **more):
    return session.optimize(handle, RADIUS, rows, floors=None, **more)


# -- the refusal -----------------------------------------------------------------


@pytest.mark.parametrize("weight", [3.0, 3])
def test_a_weight_of_3_is_taken(session, cooke, weight):
    """Mutation: >= for >."""
    result = _optimize(session, cooke, [_f2(weight)], dry_run=True)
    assert result["failing_gate"] is None, result


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry", "run"])
@pytest.mark.parametrize(
    ("weight", "shown"),
    [(3.000001, "3.000001"), (10, "10"), ("10", "10"), (2000, "2000")],
)
def test_a_weight_over_3_is_refused(
    session, cooke, monkeypatch, weight, shown, dry_run
):
    """Mutations: skipped in a dry run; the refusal as [optic_refused]."""
    _never_minimize(monkeypatch)
    sent = _recording(session, monkeypatch)
    before = _held(session, cooke)
    text = _refusal(
        lambda: _optimize(session, cooke, [_f2(weight)], dry_run=dry_run)
    )
    assert text.startswith(
        f"[out_of_range] operands[0], f2, has weight {shown}; it takes at most 3. "
        "The merit adds up (weight x error)^2, so a heavy row leaves the image no "
        "room."
    ), text
    assert text.endswith(
        "Fix: work around 1 and lower what matters less; if the target still misses, "
        "go back to the last good lens and change something else: variables, a glass, "
        "an element, the start"
    ), text
    assert _held(session, cooke) == before
    assert {event["event"] for event in sent} <= {"call"}, sent


@pytest.mark.parametrize(
    ("weight", "code"),
    [(float("nan"), "[out_of_range]"), (True, "[bad_input]")],
)
def test_nan_and_true_are_refused_as_before(session, cooke, weight, code):
    text = _refusal(lambda: _optimize(session, cooke, [_f2(weight)], dry_run=True))
    assert text.startswith(f"{code} operands[0].weight must be "), text


def test_the_refusal_names_the_row_by_its_index(session, cooke):
    rows = [_f2(1.0), {"name": "total_track", "target": 60.0, "weight": 4.0}]
    text = _refusal(lambda: _optimize(session, cooke, rows, dry_run=True))
    assert "operands[1], total_track, has weight 4;" in text, text


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry", "run"])
def test_a_zoom_is_refused_too(session, monkeypatch, dry_run):
    """Mutation: skipped on a zoom."""
    _never_minimize(monkeypatch)
    handle = _zoom(session)
    before = _held(session, handle), str(session._zooms[handle])
    rows = [_f2(10.0, position=0)]
    text = _refusal(lambda: _optimize(session, handle, rows, dry_run=dry_run))
    assert text.startswith("[out_of_range] operands[0], f2, has weight 10;"), text
    assert (_held(session, handle), str(session._zooms[handle])) == before


def test_a_ramp_is_refused_before_any_step(session, cooke, monkeypatch):
    """Mutation: skipped in a dry run, which is the ramp's preflight."""
    _never_minimize(monkeypatch)
    sent = _recording(session, monkeypatch)
    before = _held(session, cooke)
    text = _refusal(
        lambda: session.ramp_aperture(cooke, 10.5, RADIUS, [_f2(10.0)], floors=None)
    )
    assert text.startswith("[out_of_range] operands[0], f2, has weight 10;"), text
    assert _held(session, cooke) == before
    assert {event["event"] for event in sent} <= {"call"}, sent


# -- the rows in very small units ------------------------------------------------


def test_the_free_rows_are_these_and_optiland_knows_them():
    """Mutations: an empty set; one name missing."""
    assert ses._UNIT_ROWS == FREE
    assert [name for name in sorted(FREE) if name not in operand_registry] == []


RAY = {"Hx": 0.0, "Hy": 0.7, "Px": 0.0, "Py": 0.0, "wavelength": 0.55}
HEAVY_FREE = [
    {"name": "lateral_color", "Hx": 0.0, "Hy": 1.0, "wavelength": 0.48},
    {"name": "real_M", "surface_number": -1, **RAY},
    {"name": "rms_spot_all", "Hx": 0.0, "Hy": 0.0},
]
HEAVY_CAPPED = [
    {"name": "f2"},
    {"name": "total_track"},
    {"name": "center_thickness", "surface_number": 1},
    {"name": "AOI", "surface_number": 1, **RAY},
    {
        "name": "rms_wavefront",
        "Hx": 0.0,
        "Hy": 0.0,
        "wavelength": 0.55,
        "num_rays": 3,
    },
    {"name": "rms_wavefront_all", "Hx": 0.0, "Hy": 0.0},
]


@pytest.mark.parametrize("row", HEAVY_FREE, ids=[r["name"] for r in HEAVY_FREE])
def test_a_row_in_small_units_takes_400(session, cooke, row):
    """Mutations: an empty set; one name missing."""
    result = _optimize(
        session, cooke, [{**row, "target": 0.0, "weight": 400.0}], dry_run=True
    )
    assert "ready" in result


@pytest.mark.parametrize("row", HEAVY_CAPPED, ids=[r["name"] for r in HEAVY_CAPPED])
def test_another_row_is_refused_at_3_and_a_half(session, cooke, row):
    rows = [{**row, "target": 1.0, "weight": 3.5}]
    text = _refusal(lambda: _optimize(session, cooke, rows, dry_run=True))
    assert f"operands[0], {row['name']}, has weight 3.5;" in text, text


# -- what stays free -------------------------------------------------------------


def test_the_default_merit_takes_a_weight_of_5(session, cooke):
    """Mutation: the cap on default_merit's weight."""
    result = _optimize(
        session, cooke, None, default_merit={"kind": "spot", "weight": 5.0},
        dry_run=True,
    )
    assert "ready" in result


def test_position_weights_take_5(session):
    """Mutation: the cap on position_weights."""
    handle = _zoom(session)
    merit = {"kind": "spot", "position_weights": [1.0, 5.0, 1.0]}
    result = _optimize(session, handle, None, default_merit=merit, dry_run=True)
    assert "ready" in result


def test_the_persons_own_panel_takes_200(window):  # noqa: F811
    """Mutations: the cap on setup_viewer_optimizer; the check in _opt_operands."""
    session, fake = window()
    result = _setup(session, operands=[{"name": "f2", "target": 77.0, "weight": 200}])
    assert result["sent"] is True
    assert _sent(fake)["setup"]["operands"][0]["weight"] == 200.0


# -- the texts -------------------------------------------------------------------


def _one_line(text: str) -> str:
    return " ".join(text.split())


def test_the_skill_asks_for_no_heavy_weight():
    """Mutation: the old bullets put back."""
    pages = [p for p in SKILLS.rglob("*") if p.suffix in (".md", ".py")]
    assert pages
    for page in pages:
        text = _one_line(page.read_text(encoding="utf-8"))
        for old in (
            "weight=50",
            "2000 for a wavefront",
            "50 for spot",
            "10 to 10000",
            "weights must go up with it",
        ):
            assert old not in text, (page.name, old)


def test_the_guide_says_to_work_around_1():
    """Mutation: the paragraph dropped or its numbers changed."""
    guide = (SKILLS / "optiland-design/references/merit-and-optimization.md").read_text(
        encoding="utf-8"
    )
    (paragraph,) = re.findall(r"\*\*Weights: work around 1\.\*\*.*?\n\n", guide, re.S)
    said = _one_line(paragraph)
    assert "Start with every row at 1" in said
    assert "over 1, up to 3; `optimize` refuses more" in said
    assert '`"weight": 0.3`' in _one_line(guide)


def test_the_tool_list_says_the_limit(tmp_path):
    """Mutation: a description without its sentence."""
    tools = asyncio.run(create_server(tmp_path).list_tools())
    said = {tool.name: _one_line(tool.description) for tool in tools}
    assert (
        "work around 1. At most 3, except for rows in very small units: "
        "lateral_color, boresight, image heights, direction cosines, mtf, spot "
        "sizes, transverse aberrations" in said["optimize"]
    )
    assert "must be lowered first" in said["optimize"]
    assert "their weights are limited as there" in said["ramp_aperture"]
    assert "a weight may be over 3 here" in said["setup_viewer_optimizer"]
    assert "except the weight limit" in said["setup_viewer_optimizer"]
