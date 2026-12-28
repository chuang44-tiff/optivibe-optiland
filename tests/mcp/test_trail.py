"""The kept optimizer runs are saved under ``trail/`` for reuse.

Each test names the mutation it catches.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mcp")

from optiland.fileio import load_optiland_file  # noqa: E402

from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.design import optimize as opt  # noqa: E402
from optivibe_optiland.session import _RAMP_KEY, DesignSession  # noqa: E402

from test_optimize_tool import _FakeResult  # noqa: E402
from test_stop_inside_step import (  # noqa: E402
    ONE_RADIUS,
    RMS,
    TWO_RADII,
    _perturbed,
    _ramp,
    _stopping,
    _wire,
)
from test_zoom import NAMES, _zoom  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SPOT = {"kind": "spot"}
COMMON_KEYS = {
    "schema",
    "tool",
    "time",
    "arguments",
    "stop_reason",
    "run_time_s",
    "warnings",
    "not_in_setup",
}
OPTIMIZE_KEYS = COMMON_KEYS | {
    "merit_before",
    "merit_after",
    "quality_before",
    "quality_after",
    "iterations",
    "floors",
}
RAMP_KEYS = COMMON_KEYS | {
    "aperture_type",
    "start_value",
    "final_value",
    "reached_target",
    "ceiling",
    "steps",
}
NOT_SAVED = "trail_not_saved: the run is kept, but its file could not be written "


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _gauss(session) -> str:
    return session.load_lens(sample="DoubleGauss")["handle"]


def _f2(target=101.0):
    return [{"name": "f2", "target": target}]


RADIUS_1 = [{"type": "radius", "surface": 1}]


def _run(session, handle, variables=RADIUS_1, operands=None, **kwargs):
    kwargs.setdefault("floors", None)
    if operands is None and "default_merit" not in kwargs:
        operands = _f2()
    result = session.optimize(handle, variables, operands, **kwargs)
    json.dumps(result, allow_nan=False)
    return result


def _stub(monkeypatch, nit=3):
    """A run that changes nothing and says it made ``nit`` steps."""
    result = _FakeResult(nit=nit)
    monkeypatch.setattr(opt, "minimize", lambda problem, method, **kw: result)


def _names(root: Path) -> list[str]:
    folder = root / "trail"
    return sorted(os.listdir(folder)) if folder.is_dir() else []


def _read(root: Path, name: str = "trail/001.json") -> dict:
    """The file, its setup and record held to strict JSON."""
    doc = json.loads((root / name).read_text(encoding="utf-8"))
    json.dumps([doc["gui"], doc["optivibe_run"]], allow_nan=False)
    return doc


def _loaded(session, name: str = "trail/001.json") -> str:
    return session.load_lens(path=name)["handle"]


# -- which runs are saved ------------------------------------------------------


def test_a_kept_run_is_one_file_that_is_the_lens_under_the_handle(session, tmp_path):
    """Mutations: nothing saved; the lens before the run saved."""
    handle = _gauss(session)
    before = _wire(session._get(handle))
    result = _run(session, handle)
    assert result["verdict"] == "pass" and result["iterations"] > 0
    assert result["trail"] == "trail/001.json"
    assert _names(tmp_path) == ["001.json"]
    kept = _wire(session._get(handle))
    assert kept != before
    # the sample has an object at infinity and a flat surface
    assert "Infinity" in (tmp_path / result["trail"]).read_text(encoding="utf-8")
    assert _wire(session._get(_loaded(session))) == kept
    other = load_optiland_file(str(tmp_path / result["trail"]))
    assert _wire(other) == kept


def test_the_file_of_a_run_can_be_loaded_and_optimized_again(session):
    """Mutation: the infinities of the lens written as texts."""
    _run(session, _gauss(session))
    loaded = _loaded(session)
    assert not isinstance(session._get(loaded).surfaces[0].thickness, str)
    assert _run(session, loaded, operands=_f2(102.0))["verdict"] == "pass"


def test_a_dry_run_has_no_key_and_no_file(session, tmp_path):
    """Mutation: the dry run saved or given the key."""
    result = _run(session, _gauss(session), dry_run=True)
    assert "trail" not in result
    assert not (tmp_path / "trail").exists()


def test_a_refused_call_saves_nothing(session, tmp_path):
    """Mutation: saved before the arguments are judged."""
    with pytest.raises(ValueError):
        session.optimize(_gauss(session), RADIUS_1, [{"name": "nope", "target": 1}])
    assert not (tmp_path / "trail").exists()


def _assert_not_saved(result, root):
    assert result["trail"] is None
    assert not (root / "trail").exists()


def test_a_run_that_is_not_kept_saves_nothing(session, tmp_path):
    """Mutation: the verdict left out of the guard."""
    rows = [{"type": "radius", "surface": 1, "min": 40.0, "max": 56.0}]
    result = _run(session, _gauss(session), rows, default_merit=SPOT, maxiter=1)
    assert result["verdict"] == "fail"
    _assert_not_saved(result, tmp_path)


def test_a_run_without_a_step_saves_nothing(session, tmp_path):
    """Mutation: the test for a moved variable left out."""
    result = _run(session, _gauss(session), maxiter=1)
    assert result["verdict"] == "pass" and result["iterations"] == 0
    _assert_not_saved(result, tmp_path)


def _outside(session, handle):
    """A variable that stands below its min, and a target inside the bounds."""
    start = float(np.ravel(session._get(handle).surfaces[1].thickness)[0])
    rows = [{"type": "thickness", "surface": 1, "min": start + 0.5}]
    operands = [{"name": "center_thickness", "surface_number": 1, "target": start + 1}]
    return rows, operands


def test_no_step_with_a_variable_moved_to_its_bound_is_saved(session, tmp_path):
    """Mutation: only a run with a step is saved."""
    handle = _gauss(session)
    rows, operands = _outside(session, handle)
    result = _run(session, handle, rows, operands, maxiter=1)
    assert result["verdict"] == "pass" and result["iterations"] == 0
    assert result["trail"] == "trail/001.json"
    assert _wire(session._get(_loaded(session))) == _wire(session._get(handle))


@pytest.mark.parametrize("outside", [False, True], ids=["inside", "outside"])
def test_a_stop_before_the_first_step_saves_nothing(
    session, tmp_path, monkeypatch, outside
):
    """Mutation: ``stopped_at_start`` left out."""
    _stopping(monkeypatch, evaluation=1)
    handle = _perturbed(session)
    rows, operands = _outside(session, handle) if outside else (ONE_RADIUS, [RMS])
    result = session.optimize(handle, rows, operands, floors=None)
    assert result["stop_reason"] == "cancelled" and result["iterations"] == 0
    assert result["verdict"] == "pass"
    _assert_not_saved(result, tmp_path)


def test_a_stop_after_a_step_is_saved(session, tmp_path, monkeypatch):
    """Mutation: a stopped run is never saved; the step count not read."""
    _stopping(monkeypatch, step=1)
    handle = _perturbed(session)
    result = session.optimize(handle, ONE_RADIUS, [RMS], floors=None)
    assert result["stop_reason"] == "cancelled" and result["iterations"] == 1
    assert result["trail"] == "trail/001.json"
    assert _wire(session._get(_loaded(session))) == _wire(session._get(handle))


def test_a_stop_as_a_run_without_a_step_ends_is_saved(session, tmp_path, monkeypatch):
    """Mutation: ``stop_reason`` asked instead of ``stopped_at_start``."""
    seen = _stopping(monkeypatch)
    real = opt.minimize

    def minimize(problem, method, **kwargs):
        result = real(problem, method, **kwargs)
        seen.token.cancel()
        return result

    monkeypatch.setattr(opt, "minimize", minimize)
    handle = _gauss(session)
    rows, operands = _outside(session, handle)
    result = _run(session, handle, rows, operands, maxiter=1)
    assert result["stop_reason"] == "cancelled" and result["iterations"] == 0
    assert result["verdict"] == "pass"
    assert result["trail"] == "trail/001.json"


# -- refused after the verdict -------------------------------------------------


@pytest.mark.parametrize("name", ["_clear_flat_conics", "_state"])
def test_a_lens_refused_after_the_verdict_leaves_no_file(
    session, tmp_path, monkeypatch, name
):
    """Mutation: saved before the lens is under the handle."""
    handle = _gauss(session)

    def fail(*args, **kwargs):
        raise ValueError("[optic_refused] no")

    monkeypatch.setattr(ses, name, fail)
    with pytest.raises(ValueError, match="optic_refused"):
        session.optimize(handle, RADIUS_1, _f2(), floors=None)
    assert not (tmp_path / "trail").exists()


# -- the setup -------------------------------------------------------------------


def test_the_setup_is_the_call_in_the_windows_names(session, tmp_path, monkeypatch):
    """Mutations: one text for both reasons; a refused row ends the list; the
    split not said; input_data not made Python's.
    """
    _stub(monkeypatch)
    handle = _gauss(session)
    lens = session._get(handle)
    colors = [float(w.value) for w in lens.wavelengths.wavelengths]
    assert len(colors) == 3
    variables = [
        {"type": "radius", "surface": 1, "min": 40.0, "max": 70.0},
        {"type": "thickness", "surface": 5},
    ]
    spot = {
        "name": "rms_spot_size",
        "surface_number": -1,
        "Hx": np.float32(0.0),
        "Hy": 0.5,
        "num_rays": np.int64(3),
        "wavelength": "all",
        "distribution": "uniform",
        "weight": 3.0,
        "target": 0.0,
    }
    # Optiland evaluates a 0-d array; the window's row takes a plain number only.
    # ("all" it cannot evaluate here, so no run with that reaches the file.)
    wavefront = {
        "name": "rms_wavefront",
        "Hx": 0.0,
        "Hy": 0.0,
        "wavelength": np.array(colors[1]),
        "num_rays": 3,
        "target": 0.0,
    }
    ours = {"name": "lateral_color", "Hx": 0.0, "Hy": 1.0, "wavelength": colors[0]}
    edge = {"name": "edge_thickness", "surface_number": 1, "min": 1.0, "max": 30.0}
    operands = [
        {"name": "f2", "target": np.float64(100.0), "weight": 2.0},
        spot,
        {**ours, "target": 0.0},
        wavefront,
        edge,
    ]
    result = _run(
        session,
        handle,
        variables,
        operands,
        floors="default",
        default_merit=SPOT,
        maxiter=137,
    )
    assert result["trail"] == "trail/001.json", result["warnings"]
    doc = _read(tmp_path)
    assert doc["gui"]["schema"] == 1
    setup = doc["gui"]["optimization"]
    assert setup["schema"] == 1
    assert setup["optimizer"] == "DampedLeastSquares"
    assert setup["settings"] == {"maxiter": 137}
    assert setup["variables"] == [
        {"type": "radius", "surface_number": 1, "min_val": 40.0, "max_val": 70.0},
        {"type": "thickness", "surface_number": 5},
    ]
    part = {
        "surface_number": -1,
        "Hx": 0.0,
        "Hy": 0.5,
        "num_rays": 3,
        "distribution": "uniform",
    }
    assert setup["operands"] == [
        {"type": "f2", "weight": 2.0, "target": 100.0, "input_data": {}},
        *[
            {
                "type": "rms_spot_size",
                "weight": pytest.approx(3.0 / 3**0.5),
                "target": 0.0,
                "input_data": {**part, "wavelength": color},
            }
            for color in colors
        ],
        {
            "type": "edge_thickness",
            "weight": 1.0,
            "min_val": 1.0,
            "max_val": 30.0,
            "input_data": {"surface_number": 1},
        },
    ]
    assert doc["optivibe_run"]["not_in_setup"] == [
        "default_merit",
        "floors",
        "max_seconds",
        "operands[1] rms_spot_size: one row per wavelength",
        "operands[2] lateral_color: not known to the window",
        "operands[3] rms_wavefront: its wavelength is not known to the window",
        "operands[4] edge_thickness: the window may read it at other beam heights",
    ]
    definitions = pytest.importorskip(
        "optiland_gui.services._optimization_definitions"
    )
    assert definitions.is_valid_setup(
        *(setup[key] for key in ("variables", "operands", "optimizer", "settings"))
    )


def test_one_color_is_not_said_to_be_split(session, tmp_path, monkeypatch):
    """Mutation: the split said for every spot row of all colors."""
    _stub(monkeypatch)
    handle = _gauss(session)
    group = session._get(handle).wavelengths
    group.wavelengths = [group.wavelengths[group.primary_index]]
    color = float(group.primary_wavelength.value)
    spot = {**RMS, "wavelength": "all", "num_rays": 3}
    _run(session, handle, RADIUS_1, [spot])
    doc = _read(tmp_path)
    assert doc["optivibe_run"]["not_in_setup"] == ["max_seconds"]
    (row,) = doc["gui"]["optimization"]["operands"]
    assert row["input_data"]["wavelength"] == color


@pytest.mark.parametrize("limit", ["_MAX_SETUP_ROWS", "_MAX_OPT_OPERANDS"])
def test_too_many_rows_are_said_alone(session, tmp_path, monkeypatch, limit):
    """Mutations: the rows kept; the texts of single rows left beside it."""
    _stub(monkeypatch)
    handle = _gauss(session)
    spot = {**RMS, "wavelength": "all", "num_rays": 3}
    ours = {
        "name": "lateral_color",
        "Hx": 0.0,
        "Hy": 1.0,
        "wavelength": 0.4861,
        "target": 0.0,
    }
    # two given rows are within both limits, the three of the split are not
    operands = [spot, ours]
    monkeypatch.setattr(ses, limit, 2)
    _run(
        session,
        handle,
        RADIUS_1,
        operands,
        floors="default",
        default_merit=SPOT,
    )
    doc = _read(tmp_path)
    assert doc["gui"]["optimization"]["operands"] == []
    assert doc["optivibe_run"]["not_in_setup"] == [
        "default_merit",
        "floors",
        "max_seconds",
        "operands: too many rows",
    ]


# -- the record ------------------------------------------------------------------


def test_the_record_of_optimize_and_its_arguments(session, tmp_path):
    """Mutations: a key left out; a derived value among the arguments."""
    handle = _gauss(session)
    start = session.copy_lens(handle)["handle"]
    operands = _f2()
    result = _run(session, handle, RADIUS_1, operands)
    record = _read(tmp_path)["optivibe_run"]
    assert set(record) == OPTIMIZE_KEYS
    assert record["schema"] == 1 and record["tool"] == "optimize"
    assert datetime.fromisoformat(record["time"]).utcoffset() == UTC.utcoffset(None)
    assert record["arguments"] == {
        "variables": RADIUS_1,
        "operands": operands,
        "floors": None,
        "maxiter": 1000,
        "max_seconds": 60,
        "default_merit": None,
    }
    for key in (
        "stop_reason",
        "run_time_s",
        "warnings",
        "merit_before",
        "merit_after",
        "quality_before",
        "quality_after",
        "iterations",
        "floors",
    ):
        assert record[key] == result[key], key
    again = session.optimize(start, **record["arguments"])
    assert again["merit_after"] == pytest.approx(result["merit_after"])


def test_the_record_of_a_zoom_and_its_positions(session, tmp_path):
    """Mutations: ``index`` left in the positions; no positions; the gaps of
    position 0 left out of the panel's table.
    """
    handle = _zoom(session)
    session._get(handle).ray_tracer.set_aiming("robust")  # as load_lens leaves it
    result = session.optimize(
        handle, RADIUS_1, default_merit=SPOT, floors=None, maxiter=40
    )
    assert result["trail"] == "trail/001.json", result["warnings"]
    doc = _read(tmp_path)
    record = doc["optivibe_run"]
    assert set(record) == OPTIMIZE_KEYS | {"positions"}
    assert record["not_in_setup"] == ["zoom"]
    positions = record["positions"]
    assert [set(row) for row in positions] == [{"name", "gaps"}] * 3
    assert [row["name"] for row in positions] == list(NAMES)
    assert doc["gui"] == {
        "schema": 1,
        "multi_configuration": {
            "schema": 1,
            "names": list(NAMES),
            "surfaces": [2, 4],
            "gaps": [[row["gaps"]["2"], row["gaps"]["4"]] for row in positions],
            "active": 0,
            "fits": True,
        },
    }
    loaded = _loaded(session)
    assert _wire(session._get(loaded)) == _wire(session._get(handle))
    session.set_zoom(loaded, positions)
    assert session._zooms[loaded] == session._zooms[handle]
    again = session.optimize(loaded, **record["arguments"])
    assert again["verdict"] in ("pass", "fail")


def test_the_file_of_a_zoom_holds_the_gaps_after_the_run(session, tmp_path):
    """Mutation: the table from before the run saved."""
    handle = _zoom(session)
    before = session.describe_lens(handle)["zoom"]
    result = session.optimize(
        handle,
        [{"type": "thickness", "surface": 2, "position": 1}],
        [
            {
                "name": "center_thickness",
                "surface_number": 2,
                "position": 1,
                "target": before[1]["gaps"]["2"] + 2.0,
            }
        ],
        floors=None,
    )
    assert result["trail"] == "trail/001.json", result["warnings"]
    after = session.describe_lens(handle)["zoom"]
    assert after[1]["gaps"]["2"] != pytest.approx(before[1]["gaps"]["2"])
    doc = _read(tmp_path)
    assert doc["optivibe_run"]["positions"] == [
        {"name": row["name"], "gaps": row["gaps"]} for row in after
    ]
    assert doc["gui"]["multi_configuration"]["gaps"] == [
        [row["gaps"]["2"], row["gaps"]["4"]] for row in after
    ]


def test_a_ramp_is_one_file_with_its_steps(session, tmp_path):
    """Mutations: a file per attempt; a key left out; no ``ramp`` named."""
    handle = _perturbed(session)
    start = session.copy_lens(handle)["handle"]
    result = _ramp(session, handle, 12.0)
    assert result["trail"] == "trail/001.json", result["warnings"]
    assert _names(tmp_path) == ["001.json"]
    doc = _read(tmp_path)
    record = doc["optivibe_run"]
    assert set(record) == RAMP_KEYS
    assert record["tool"] == "ramp_aperture"
    assert len(record["steps"]) == 2
    for key in (
        "steps",
        "stop_reason",
        "run_time_s",
        "warnings",
        "aperture_type",
        "start_value",
        "final_value",
        "reached_target",
        "ceiling",
    ):
        assert record[key] == result[key], key
    assert record["not_in_setup"] == ["default_merit", "max_seconds", "ramp"]
    assert record["arguments"] == {
        "target": 12.0,
        "variables": TWO_RADII,
        "operands": None,
        "default_merit": SPOT,
        "floors": None,
        "step": 1.0,
        "min_step": None,
        "max_steps": 20,
        "max_seconds": 300,
        "maxiter": 1000,
    }
    setup = doc["gui"]["optimization"]
    assert setup["operands"] == [] and setup["settings"] == {"maxiter": 1000}
    assert len(setup["variables"]) == 2
    assert _wire(session._get(_loaded(session))) == _wire(session._get(handle))
    again = session.ramp_aperture(start, **record["arguments"])
    assert again["final_value"] == result["final_value"]


@pytest.mark.parametrize("tool", ["optimize", "ramp_aperture"])
def test_the_rows_that_ran_are_shown_and_the_arguments_kept(session, tmp_path, tool):
    """Mutations: the ramp's rows without ``_spot_patterns``; the filled rows
    among the arguments.
    """
    handle = _perturbed(session)
    spot = {
        "name": "rms_spot_size",
        "surface_number": -1,
        "Hx": 0.0,
        "Hy": 0.0,
        "num_rays": 6,
        "wavelength": 0.55,
        "target": 0.0,
    }
    given = [dict(spot)]
    if tool == "optimize":
        result = _run(session, handle, ONE_RADIUS, given)
    else:
        result = session.ramp_aperture(
            handle, 11.0, ONE_RADIUS, given, floors=None, step=1.0, max_seconds=300
        )
    assert result["trail"] == "trail/001.json", result["warnings"]
    doc = _read(tmp_path)
    (row,) = doc["gui"]["optimization"]["operands"]
    assert row["input_data"]["distribution"] == "uniform"
    assert row["input_data"]["num_rays"] == 12
    assert doc["optivibe_run"]["arguments"]["operands"] == [spot]


def test_a_ramp_names_its_floors(session, tmp_path):
    """Mutation: a ramp's floors not named."""
    handle = _perturbed(session)
    result = session.ramp_aperture(
        handle, 11.0, TWO_RADII, default_merit=SPOT, step=1.0, max_seconds=300
    )
    assert result["trail"] == "trail/001.json", result["warnings"]
    record = _read(tmp_path)["optivibe_run"]
    assert "floors" in record["not_in_setup"]


def test_a_ramp_that_accepts_nothing_saves_nothing(session, tmp_path, monkeypatch):
    """Mutation: every ramp saved."""
    _stopping(monkeypatch, run=1, evaluation=3)
    result = _ramp(session, _perturbed(session))
    assert [row["outcome"] for row in result["steps"]] == ["rejected"]
    _assert_not_saved(result, tmp_path)


def test_a_ramp_that_left_a_surface_nearly_flat_is_saved(
    session, tmp_path, monkeypatch
):
    """Mutation: the rows checked against the lens at the end of the ramp."""
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    start = float(np.ravel(session._get(handle).aperture.value)[0])
    real = DesignSession.optimize

    def optimize(self, handle, *args, **kwargs):
        result = real(self, handle, *args, **kwargs)
        if handle == _RAMP_KEY and not kwargs.get("dry_run"):
            self._lenses[handle].surfaces[1].geometry.radius = 1e6
        return result

    monkeypatch.setattr(DesignSession, "optimize", optimize)
    result = session.ramp_aperture(
        handle,
        start + 0.1,
        RADIUS_1,
        _f2(50.0),
        floors=None,
        step=0.1,
        maxiter=5,
        max_seconds=300,
    )
    assert result["trail"] == "trail/001.json", result["warnings"]
    doc = _read(tmp_path)
    assert [row["type"] for row in doc["gui"]["optimization"]["operands"]] == ["f2"]


# -- the numbers -----------------------------------------------------------------


def _save(session, handle=None):
    handle = _gauss(session) if handle is None else handle
    return _run(session, handle)


def _put_files(root: Path, *names: str) -> None:
    (root / "trail").mkdir(exist_ok=True)
    for name in names:
        (root / "trail" / name).write_text(name, encoding="utf-8")


@pytest.mark.parametrize(
    ("there", "made"),
    [
        ((), "001.json"),
        (("001.json", "007.json"), "008.json"),
        (("notes.txt", "12.json", "a900.json", "900.json.bak", "002.json"), "003.json"),
        (("999.json",), "1000.json"),
        (("999.json", "1000.json"), "1001.json"),
        # a hole the retry over taken names would not cover
        (("999.json", "1001.json"), "1002.json"),
        (("005.JSON",), "006.json"),
    ],
    ids=["empty", "gaps", "foreign", "999", "1000", "past_1000", "upper"],
)
def test_the_next_number(session, tmp_path, monkeypatch, there, made):
    """Mutations: compared as text; the count of files; case kept."""
    _stub(monkeypatch)
    if there:
        _put_files(tmp_path, *there)
    assert _save(session)["trail"] == f"trail/{made}"
    assert set(_names(tmp_path)) == {*there, made}


def test_a_name_taken_after_the_look_is_not_overwritten(
    session, tmp_path, monkeypatch
):
    """Mutation: the create overwrites."""
    _stub(monkeypatch)
    _put_files(tmp_path, "001.json", "002.json")
    monkeypatch.setattr(ses.os, "listdir", lambda path: [])
    result = _save(session)
    monkeypatch.undo()
    assert result["trail"] == "trail/003.json"
    for name in ("001.json", "002.json"):
        assert (tmp_path / "trail" / name).read_text(encoding="utf-8") == name


def test_a_hundred_taken_names_give_the_warning(session, tmp_path, monkeypatch):
    """Mutation: tries without end, or the last one overwritten."""
    _stub(monkeypatch)
    taken = [f"{n:03d}.json" for n in range(1, 101)]
    _put_files(tmp_path, *taken)
    monkeypatch.setattr(ses.os, "listdir", lambda path: [])
    result = _save(session)
    monkeypatch.undo()
    assert result["trail"] is None
    assert result["warnings"][-1].startswith(NOT_SAVED + "(FileExistsError")
    assert _names(tmp_path) == taken
    for name in taken:
        assert (tmp_path / "trail" / name).read_text(encoding="utf-8") == name


def test_two_sessions_on_a_fresh_root_both_save(tmp_path, monkeypatch):
    """Mutation: a folder another session made meanwhile fails the save."""
    _stub(monkeypatch)
    sessions = [DesignSession(tmp_path), DesignSession(tmp_path)]
    handles = [_gauss(one) for one in sessions]
    both = threading.Barrier(2, timeout=60)
    real = Path.mkdir

    def mkdir(path, *args, **kwargs):
        if path.name == "trail":
            both.wait()  # both have looked and found no folder
        real(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", mkdir)
    record = {"tool": "optimize"}
    saved = [None, None]

    def save(index):
        one = sessions[index]
        saved[index] = one._save_run(
            one._get(handles[index]), record, rows=[], ops=[], maxiter=1, notes=[]
        )

    threads = [threading.Thread(target=save, args=(i,)) for i in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert sorted(saved) == [("trail/001.json", []), ("trail/002.json", [])]


def test_two_sessions_side_by_side_share_the_folder(tmp_path, monkeypatch):
    """Mutation: the number held by the session."""
    _stub(monkeypatch)
    first, second = DesignSession(tmp_path), DesignSession(tmp_path)
    assert [_save(one)["trail"] for one in (first, second, first)] == [
        "trail/001.json",
        "trail/002.json",
        "trail/003.json",
    ]


# -- failures --------------------------------------------------------------------


def _fail(monkeypatch, where, error):
    """Make one step of the writing raise ``error(path)``."""
    real_mkdir, real_open, real_write = Path.mkdir, os.open, Path.write_bytes
    real_replace = os.replace

    def mkdir(path, *args, **kwargs):
        if path.name == "trail":
            raise error(str(path))
        return real_mkdir(path, *args, **kwargs)

    def create(path, flags, *args, **kwargs):
        if Path(path).parent.name == "trail" and flags & os.O_EXCL:
            if Path(path).suffix == ".json":
                raise error(str(path))
        return real_open(path, flags, *args, **kwargs)

    def write(path, data):
        if path.parent.name == "trail":
            real_write(path, data[:10])
            raise error(str(path))
        return real_write(path, data)

    def replace(source, target):
        if Path(target).parent.name == "trail":
            raise error(str(target))
        return real_replace(source, target)

    patch = {
        "mkdir": (Path, "mkdir", mkdir),
        "create": (ses.os, "open", create),
        "write": (Path, "write_bytes", write),
        "replace": (ses.os, "replace", replace),
    }[where]
    monkeypatch.setattr(*patch)


def _denied(path):
    return PermissionError(13, "denied", path)


def _plain_answer(result):
    skip = ("run_time_s", "trail", "warnings", "handle")
    return {key: value for key, value in result.items() if key not in skip}


@pytest.mark.parametrize("where", ["mkdir", "create", "write", "replace"])
def test_a_failure_is_a_warning_and_leaves_no_file(
    session, tmp_path, monkeypatch, where
):
    """Mutations: the error raised; the claimed empty file left; the text of
    the error in the warning, which holds the root's path.
    """
    good = _run(session, _gauss(session))
    shutil.rmtree(tmp_path / "trail")
    handle = _gauss(session)
    with monkeypatch.context() as patch:
        _fail(patch, where, _denied)
        result = _run(session, handle)
    assert result["trail"] is None
    # the folder's own check refuses with its code
    why = "write_failed" if where == "mkdir" else "PermissionError: denied"
    assert result["warnings"] == [*good["warnings"], NOT_SAVED + f"({why})"]
    assert _plain_answer(result) == _plain_answer(good)
    assert _names(tmp_path) == []
    assert not list(tmp_path.rglob("*.tmp"))
    # no path of the root
    text = json.dumps(result)
    for path in (str(tmp_path), tmp_path.as_posix()):
        assert json.dumps(path)[1:-1] not in text


def test_a_value_that_is_not_finite_is_a_warning(session, tmp_path, monkeypatch):
    """Mutation: infinities of the setup written as texts."""
    real = ses._variable_entry
    monkeypatch.setattr(
        ses, "_variable_entry", lambda row: {**real(row), "max_val": float("inf")}
    )
    result = _run(session, _gauss(session))
    assert result["trail"] is None
    assert result["warnings"][-1] == NOT_SAVED + "(ValueError)"
    assert _names(tmp_path) == []


def test_a_refusal_while_writing_is_said_by_its_code(session, tmp_path):
    """Mutation: the exception's type said for a refusal."""
    (tmp_path / "trail").write_text("x", encoding="utf-8")
    result = _run(session, _gauss(session))
    assert result["warnings"][-1] == NOT_SAVED + "(write_failed)"


def test_an_interrupt_leaves_and_takes_the_empty_file_along(
    session, tmp_path, monkeypatch
):
    """Mutation: only an Exception removes the claimed file."""
    handle = _gauss(session)
    with monkeypatch.context() as patch:
        _fail(patch, "write", lambda path: KeyboardInterrupt())
        with pytest.raises(KeyboardInterrupt):
            session.optimize(handle, RADIUS_1, _f2(), floors=None)
    assert _names(tmp_path) == []
    assert not list(tmp_path.rglob("*.tmp"))


def test_the_file_holds_no_path_of_the_root(session, tmp_path):
    """Mutation: the root among the record."""
    result = _run(session, _gauss(session))
    text = (tmp_path / result["trail"]).read_text(encoding="utf-8")
    for path in (str(tmp_path), tmp_path.as_posix()):
        assert json.dumps(path)[1:-1] not in text


def _block(folder: Path, kind: str, root: Path) -> Path | None:
    """Put a file, a link or a junction at ``folder``; return what it leads to."""
    if kind == "file":
        folder.write_text("x", encoding="utf-8")
        return None
    how, where = kind.split("_")
    target = (root if where == "in" else root.parent) / f"{root.name}-{kind}"
    target.mkdir()
    if how == "junction":
        if sys.platform != "win32":
            pytest.skip("junctions are Windows'")
        import _winapi

        _winapi.CreateJunction(str(target), str(folder))
    else:
        try:
            os.symlink(target, folder, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("this OS cannot create symbolic links here")
    return target


KINDS = ["file", "link_in", "link_out", "junction_in", "junction_out"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", ["trail", "candidates"])
def test_what_stands_in_the_folders_place_is_refused(
    tmp_path, monkeypatch, name, kind
):
    """Mutation: ``Path.is_junction`` asked, which Python 3.11 does not have."""
    monkeypatch.delattr(Path, "is_junction", raising=False)
    root = tmp_path / "root"
    root.mkdir()
    session = DesignSession(root)
    handle = _gauss(session)
    target = _block(root / name, kind, root)
    code = "write_failed" if kind == "file" else "symlink"
    if name == "trail":
        result = _run(session, handle)
        assert result["trail"] is None
        assert result["warnings"][-1] == NOT_SAVED + f"({code})"
    else:
        with pytest.raises(ValueError, match=rf"^\[{code}\] "):
            session.save_candidate(handle, "dg")
    if target is not None:
        assert os.listdir(target) == []


# -- the texts -------------------------------------------------------------------


@pytest.mark.parametrize("tool", ["optimize", "ramp_aperture"])
def test_the_tools_say_what_is_saved(tool):
    """Mutation: a description without the folder or without the key."""
    text = " ".join(getattr(DesignSession, tool).__doc__.split())
    assert "``trail/<NNN>.json``" in text
    assert "``trail``" in text
    assert re.search("[Nn]o tool deletes these files", text)


# -- leftovers: the lens's texts, the zoom's guard, what a failure leaves ----------


def test_a_text_that_looks_like_a_number_comes_back_as_text(session):
    """Mutation: the lens's "NaN" and "Infinity" texts turned into numbers."""
    handle = _gauss(session)
    session._get(handle).surfaces[1].comment = "NaN"
    session._get(handle).surfaces[2].comment = "Infinity"
    result = _run(session, handle)
    assert result["trail"] == "trail/001.json", result["warnings"]
    loaded = session._get(_loaded(session))
    assert loaded.surfaces[1].comment == "NaN"
    assert loaded.surfaces[2].comment == "Infinity"


def test_a_zooms_dry_run_has_no_key_and_no_file(session, tmp_path):
    """Mutation: a zoom's dry run saved or given the key."""
    result = session.optimize(
        _zoom(session), RADIUS_1, default_merit=SPOT, floors=None, dry_run=True
    )
    assert "trail" not in result
    assert not (tmp_path / "trail").exists()


@pytest.mark.parametrize("case", ["not kept", "no step"])
def test_a_zoom_run_that_changed_nothing_saves_nothing(session, tmp_path, case):
    """Mutations: a zoom saved whatever the verdict; saved ``if kept``."""
    rows = [{"type": "radius", "surface": 1}]
    if case == "not kept":
        rows[0]["min"] = 81.0
    result = session.optimize(
        _zoom(session), rows, default_merit=SPOT, floors=None, maxiter=1
    )
    assert result["iterations"] == 0
    assert result["verdict"] == ("fail" if case == "not kept" else "pass")
    _assert_not_saved(result, tmp_path)


@pytest.mark.parametrize("where", ["write", "replace", "interrupt"])
def test_a_failure_takes_its_own_file_only(session, tmp_path, monkeypatch, where):
    """Mutation: the cleanup takes another file."""
    handle = _gauss(session)
    assert _run(session, handle)["trail"] == "trail/001.json"
    first = (tmp_path / "trail" / "001.json").read_bytes()
    handle = _gauss(session)
    with monkeypatch.context() as patch:
        if where == "interrupt":
            _fail(patch, "write", lambda path: KeyboardInterrupt())
            with pytest.raises(KeyboardInterrupt):
                session.optimize(handle, RADIUS_1, _f2(), floors=None)
        else:
            _fail(patch, where, _denied)
            assert _run(session, handle)["trail"] is None
    assert _names(tmp_path) == ["001.json"]
    assert (tmp_path / "trail" / "001.json").read_bytes() == first


def test_a_ramp_names_its_own_maxiter(session, tmp_path):
    """Mutation: the ramp's file says 1000 whatever the call asked."""
    result = session.ramp_aperture(
        _perturbed(session),
        11.0,
        TWO_RADII,
        default_merit=SPOT,
        floors=None,
        step=1.0,
        maxiter=5,
        max_seconds=300,
    )
    assert result["trail"] == "trail/001.json", result["warnings"]
    setup = _read(tmp_path)["gui"]["optimization"]
    assert setup["settings"] == {"maxiter": 5}
