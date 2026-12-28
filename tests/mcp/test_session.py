"""Tests for the design tools of the MCP server, called in-process.

The design server is ``optivibe_optiland.server.create_server`` and the plain five-tool
server is the upstream ``optiland.mcp.server.create_server``.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile

import numpy as np
import pytest

pytest.importorskip("mcp")

import optiland.backend as be  # noqa: E402
from optiland import samples  # noqa: E402
from optiland.mcp.server import create_server as create_upstream_server  # noqa: E402
from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland.design import numpy_backend  # noqa: E402
from optivibe_optiland.server import create_server  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from utils import assert_allclose  # noqa: E402

UPSTREAM = ["load_lens", "describe_lens", "check_lens", "first_order", "analyze"]
DESIGN = [
    "status",
    "new_lens",
    "copy_lens",
    "list_samples",
    "set_system",
    "save_lens",
    "insert_surface",
    "remove_surface",
    "set_surface",
    "set_asphere",
    "image_solve",
    "scale_lens",
    "build_lens",
    "verify_lens",
    "evaluate",
    "grade",
    "render_layout",
    "optimize",
    "ramp_aperture",
    "save_candidate",
    "promote_best",
    "find_glasses",
    "tolerance_sensitivity",
    "tolerance_monte_carlo",
    "tolerance_inverse",
    "lens_at_temperature",
    "get_viewer_lens",
    "open_viewer",
    "setup_viewer_optimizer",
    "set_zoom",
    "starting_points",
]
SYSTEM = {
    "aperture_type": "EPD",
    "aperture_value": 5.0,
    "field_type": "angle",
    "fields": [0.0, 10.0],
    "wavelengths": [0.48, 0.55, 0.65],
    "primary_index": 1,
}
# What LensSession.first_order reports, and so what set_system's first_order
# carries whenever the lens is ready to trace: a lens that is not gets null and
# a reason instead.
FIRST_ORDER_KEYS = [
    "EFL",
    "FNO",
    "EPD",
    "EPL",
    "XPD",
    "XPL",
    "F2",
    "magnification",
    "invariant",
]
APERTURE_TYPES = [
    "EPD",
    "imageFNO",
    "objectNA",
    "float_by_stop_size",
    "paraxialImageFNO",
]
FIELD_TYPES = ["angle", "object_height", "paraxial_image_height", "real_image_height"]


def _dumps(result):
    return json.dumps(result, allow_nan=False)


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def handle(set_test_backend, session):
    return session.new_lens()["handle"]


def test_default_server_lists_exactly_the_five_upstream_tools(tmp_path):
    tools = asyncio.run(create_upstream_server(tmp_path).list_tools())
    assert [tool.name for tool in tools] == UPSTREAM
    assert all(tool.annotations.read_only_hint for tool in tools)


def test_design_server_lists_tools_with_annotations(tmp_path):
    tools = asyncio.run(create_server(tmp_path).list_tools())
    assert [tool.name for tool in tools] == UPSTREAM + DESIGN
    by_name = {tool.name: tool.annotations for tool in tools}
    # starting_points alone reaches the network: its first use downloads
    open_world = [name for name, note in by_name.items() if note.open_world_hint]
    assert open_world == ["starting_points"]
    for name in UPSTREAM + ["list_samples"]:
        assert by_name[name].read_only_hint is True
    for name in ("new_lens", "copy_lens", "set_system"):
        note = by_name[name]
        assert (note.read_only_hint, note.destructive_hint, note.idempotent_hint) == (
            False,
            False,
            False,
        )
    note = by_name["save_lens"]
    assert (note.read_only_hint, note.destructive_hint) == (False, True)
    assert tools[4].input_schema["required"] == ["handle", "kind"]


def test_new_lens_and_copy_are_independent(handle, session):
    assert session.describe_lens(handle)["surface_group"]["surfaces"].__len__() == 2
    session.set_system(handle, **SYSTEM)
    copied = session.copy_lens(handle)["handle"]
    assert copied != handle
    before = _dumps(session.describe_lens(handle))
    assert _dumps(session.describe_lens(copied)) == before
    session.set_system(copied, **{**SYSTEM, "fields": [0.0, 5.0, 10.0]})
    assert _dumps(session.describe_lens(handle)) == before
    assert _dumps(session.describe_lens(copied)) != before


def test_list_samples_never_raises_and_is_json_strict(set_test_backend, session):
    result = session.list_samples()
    _dumps(result)
    names = [row["name"] for row in result["samples"]]
    assert names == list(samples.__all__)
    by_name = {row["name"]: row for row in result["samples"]}
    assert_allclose(by_name["CookeTriplet"]["efl_mm"], 50.0, rtol=1e-3)
    for row in result["samples"]:
        for key in ("efl_mm", "fno", "max_field"):
            assert row[key] is None or isinstance(row[key], float)
            if row[key] is None:
                assert any(key in note for note in row["notes"])


def test_list_samples_survives_a_broken_sample(session, monkeypatch):
    def broken():
        raise RuntimeError("boom")

    monkeypatch.setattr(samples, "CookeTriplet", broken)
    row = {r["name"]: r for r in session.list_samples()["samples"]}["CookeTriplet"]
    assert row["efl_mm"] is None
    assert "boom" in row["notes"][0]


def test_set_system_on_a_stopless_lens(handle, session):
    result = session.set_system(handle, **SYSTEM)
    _dumps(result)
    assert result["first_order"] is None
    assert "stop" in result["first_order_reason"]
    assert [w["primary"] for w in result["readback"]["wavelengths"]] == [
        False,
        True,
        False,
    ]
    lens = session._get(handle)
    assert lens.fields.weights == (1.0, 1.0)
    assert lens.wavelengths.primary_index == 1


def test_set_system_field_type_only_change_applies(handle, session):
    """A call that changes only the field type changes the lens, not [no_effect].

    The no-effect test compares what it re-reads from the lens against what it
    re-reads from the lens, so the field type has to be part of that read-back:
    the same field values stand for angles on one lens and for object heights on
    the next, and only the type says which.
    """
    session.set_system(handle, **SYSTEM)
    before = _dumps(session.describe_lens(handle))
    result = session.set_system(handle, **{**SYSTEM, "field_type": "object_height"})
    _dumps(result)
    assert result["readback"]["field_type"] == "ObjectHeightField"
    assert [field["y"] for field in result["readback"]["fields"]] == SYSTEM["fields"]
    assert _dumps(session.describe_lens(handle)) != before
    definition = session._get(handle).fields.field_definition
    assert type(definition).__name__ == "ObjectHeightField"
    # a second call asking for the type the lens already has is the no effect
    # the first one was not, and it leaves the lens alone
    as_heights = _dumps(session.describe_lens(handle))
    with pytest.raises(ValueError, match=r"^\[no_effect\]"):
        session.set_system(handle, **{**SYSTEM, "field_type": "object_height"})
    assert _dumps(session.describe_lens(handle)) == as_heights


def test_set_system_replaces_without_stale_entries(set_test_backend, session):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    result = session.set_system(
        handle,
        "EPD",
        8.0,
        "angle",
        [0.0, 7.0],
        [0.55],
        0,
        field_weights=[1.0, 2.0],
        vignetting=[[0.0, 0.0], [0.0, 0.1]],
    )
    _dumps(result)
    lens = session._get(handle)
    assert len(lens.fields) == 2 and len(lens.wavelengths) == 1
    assert lens.fields.weights == (1.0, 2.0)
    assert lens.fields.get_field(1).vy == 0.1
    assert result["first_order"]["EFL"] > 0
    assert result["first_order_reason"] is None
    assert_allclose(result["first_order"]["EPD"], 8.0)


def test_set_system_with_stop_but_no_optical_surface(handle, session):
    """Three surfaces and a stop is the branch that traces: the dict, no reason.

    The branch is "a stop and at least three surfaces", and this lens meets it
    with a stop between the object and the image surface and nothing else, so
    first_order is the whole dict of paraxial quantities (whatever the values of
    a lens with no power say) and first_order_reason is null.
    """
    lens = session._get(handle)
    with numpy_backend():
        # Session lenses are only ever built on NumPy, as here: the tools make them.
        lens.surfaces.add(index=1, is_stop=True, thickness=1.0)
    assert len(lens.surfaces) == 3
    assert [bool(surface.is_stop) for surface in lens.surfaces] == [False, True, False]
    result = session.set_system(handle, **SYSTEM)
    _dumps(result)
    assert isinstance(result["first_order"], dict)
    assert sorted(result["first_order"]) == sorted(FIRST_ORDER_KEYS)
    assert result["first_order_reason"] is None
    assert_allclose(result["first_order"]["EPD"], SYSTEM["aperture_value"])
    assert result["check"]["diagnostics"] == session.check_lens(handle)["diagnostics"]


def test_set_system_on_two_surface_lens_reports_reason(session):
    """Two surfaces and a stop is the other branch: null, and the reason why.

    The stop is on the image surface here, so it is the surface count, not the
    stop, that keeps this lens off the branch above: were the count not checked,
    first order would be asked of a lens with no optical surface at all.
    """
    handle = session.new_lens()["handle"]
    lens = session._get(handle)
    with numpy_backend():
        # as above: the tools build on NumPy, so a hand-set flag does too
        lens.surfaces[1].is_stop = True
    assert len(lens.surfaces) == 2
    assert any(bool(surface.is_stop) for surface in lens.surfaces)
    result = session.set_system(handle, **SYSTEM)
    _dumps(result)
    assert result["first_order"] is None
    assert "stop" in result["first_order_reason"]
    assert "at least one optical surface" in result["first_order_reason"]
    # the refusal of first order says nothing about the system, which is set
    assert result["readback"]["field_type"] == "AngleField"
    assert result["readback"]["aperture"] == {
        "type": "EPD",
        "value": SYSTEM["aperture_value"],
    }


def test_set_system_warns_stop_on_surface_one(session):
    """set_system reports the design rule when the stop sits on surface 1."""
    handle = session.new_lens()["handle"]
    inserted = session.insert_surface(handle, 1, 25.0, 2.0, "N-BK7", is_stop=True)
    assert inserted["readback"]["stop_index"] == 1
    session.insert_surface(handle, 2, -30.0, 4.0, "air")
    result = session.set_system(handle, **SYSTEM)
    _dumps(result)
    assert result["readback"]["aperture"] == {"type": "EPD", "value": 5.0}
    assert any(
        "design rule" in warning and "surface 1" in warning
        for warning in result["warnings"]
    )


@pytest.mark.parametrize(
    ("change", "code", "match"),
    [
        ({"aperture_value": 0}, "out_of_range", "aperture_value"),
        ({"aperture_value": float("nan")}, "out_of_range", "finite"),
        ({"aperture_type": "bogus"}, "unknown_name", "aperture"),
        ({"field_type": "bogus"}, "unknown_name", "field type"),
        ({"fields": []}, "out_of_range", "fields"),
        ({"fields": list(range(13))}, "out_of_range", "12"),
        ({"fields": [float("inf")]}, "out_of_range", "finite"),
        ({"wavelengths": [0.5] * 8}, "out_of_range", "7"),
        ({"wavelengths": [-0.5]}, "out_of_range", "greater than 0"),
        ({"primary_index": 3}, "optic_refused", "primary"),
        ({"primary_index": True}, "bad_input", "integer"),
        ({"field_weights": [1.0]}, "bad_input", "field_weights"),
        ({"field_weights": [1.0, 0.0]}, "out_of_range", "greater than 0"),
        ({"wavelength_weights": [1.0, 1.0, float("inf")]}, "out_of_range", "finite"),
        ({"vignetting": [[0, 0]]}, "bad_input", "vignetting"),
        ({"vignetting": [[0, 0], [1.0, 0]]}, "out_of_range", "vignetting"),
        ({"fields": ["x"]}, "bad_input", "number"),
        ({"ray_aiming": "paraxal"}, "unknown_name", "Did you mean: paraxial"),
    ],
)
def test_set_system_bounds_leave_the_lens_unchanged(
    handle, session, change, code, match
):
    session.set_system(handle, **SYSTEM)
    before = _dumps(session.describe_lens(handle))
    with pytest.raises(ValueError, match=match) as info:
        session.set_system(handle, **{**SYSTEM, **change})
    assert str(info.value).startswith(f"[{code}]")
    assert _dumps(session.describe_lens(handle)) == before


def test_set_system_unknown_aperture_type_lists_names(handle, session):
    """A misspelled aperture type is a naming mistake, not an optical one.

    It is refused [unknown_name] with every valid name and the close match,
    before Optiland's aperture factory is asked: a lens whose aperture is still
    null is the proof that nothing reached it.
    """
    before = _dumps(session.describe_lens(handle))
    with pytest.raises(
        ValueError, match=r"^\[unknown_name\] Unknown aperture type"
    ) as info:
        session.set_system(handle, **{**SYSTEM, "aperture_type": "epd"})
    message = str(info.value)
    for name in APERTURE_TYPES:
        assert name in message
    assert "Did you mean: EPD" in message
    assert session._get(handle).aperture is None
    assert _dumps(session.describe_lens(handle)) == before


def test_set_system_unknown_field_type_lists_names(handle, session):
    """A misspelled field type is refused with the valid set, Optiland unused."""
    before = _dumps(session.describe_lens(handle))
    with pytest.raises(
        ValueError, match=r"^\[unknown_name\] Unknown field type"
    ) as info:
        session.set_system(handle, **{**SYSTEM, "field_type": "objct_height"})
    message = str(info.value)
    for name in FIELD_TYPES:
        assert name in message
    assert "Did you mean: object_height" in message
    assert session._get(handle).fields.field_definition is None
    assert _dumps(session.describe_lens(handle)) == before


def test_set_system_check_failure_leaves_handle_unchanged(session, monkeypatch):
    """The lens is stored only once its check and its first order have passed.

    Both are asked of the lens under the handle, so the new one sits there only
    while they run: whatever they raise is an [optic_refused] refusal that puts
    the old lens back, the pattern _finish_edit already follows.
    """
    handle = session.new_lens()["handle"]
    session.insert_surface(handle, 1, 25.0, 2.0, "N-BK7", is_stop=True)
    session.insert_surface(handle, 2, -30.0, 4.0, "air")
    session.set_system(handle, **SYSTEM)
    before = _dumps(session.describe_lens(handle))
    real_check = DesignSession.check_lens

    def boom_check(self, handle):
        raise RuntimeError("check exploded")

    monkeypatch.setattr(DesignSession, "check_lens", boom_check)
    with pytest.raises(ValueError, match=r"^\[optic_refused\]") as info:
        session.set_system(handle, **{**SYSTEM, "aperture_value": 6.0})
    assert "check exploded" in str(info.value)
    assert _dumps(session.describe_lens(handle)) == before

    monkeypatch.setattr(DesignSession, "check_lens", real_check)
    real_first_order = DesignSession.first_order

    def boom_order(self, handle):
        raise RuntimeError("first order exploded")

    monkeypatch.setattr(DesignSession, "first_order", boom_order)
    with pytest.raises(ValueError, match=r"^\[optic_refused\]") as info:
        session.set_system(handle, **{**SYSTEM, "aperture_value": 7.0})
    assert "first order exploded" in str(info.value)
    assert _dumps(session.describe_lens(handle)) == before
    assert session._get(handle).aperture.value == SYSTEM["aperture_value"]


def test_unknown_handle(session):
    for call in (
        lambda: session.set_system("lens-9", **SYSTEM),
        lambda: session.copy_lens("lens-9"),
        lambda: session.describe_lens("lens-9"),
    ):
        with pytest.raises(ValueError, match=r"^\[unknown_handle\] Unknown handle"):
            call()


def test_unknown_sample_lists_candidates(session):
    with pytest.raises(ValueError, match=r"^\[unknown_name\]") as info:
        session.load_lens(sample="CookTriplet")
    assert "Did you mean: CookeTriplet" in str(info.value)


def test_set_system_ray_aiming_and_readback(handle, session):
    result = session.set_system(handle, **SYSTEM, ray_aiming="iterative")
    assert result["readback"]["ray_aiming"]["mode"] == "iterative"
    assert result["readback"]["aperture"] == {"type": "EPD", "value": 5.0}
    assert result["readback"]["fields"][1]["y"] == 10.0
    assert session._get(handle).ray_tracer.ray_aiming_config["mode"] == "iterative"
    assert session.new_lens()["readback"] == {"num_surfaces": 2, "has_stop": False}


def test_set_system_that_changes_nothing_is_refused(handle, session):
    session.set_system(handle, **SYSTEM)
    with pytest.raises(ValueError, match=r"^\[no_effect\]"):
        session.set_system(handle, **SYSTEM)
    session.set_system(handle, **SYSTEM, ray_aiming="iterative")


def test_design_server_has_instructions_and_default_does_not(tmp_path):
    design = create_server(tmp_path)
    assert "[code]" in design.instructions
    assert "no_effect" in design.instructions
    assert create_upstream_server(tmp_path).instructions is None


def test_instructions_mention_uncoded_upstream_errors(tmp_path):
    """The [code] promise covers the design tools, and says so.

    The five inherited upstream tools keep Optiland's own error text, so the
    client is told that a refusal in plain text, with no code to branch on, can
    only come from those: a design tool always names its code first.
    """
    text = create_server(tmp_path).instructions
    assert "[code]" in text
    assert "no_effect" in text
    assert "plain text" in text
    assert "inherited" in text
    for name in UPSTREAM:
        assert name in text
    # the promise is made about the design tools only, not about every call
    assert (
        "a refused call raises an error whose message starts with [code]" not in text
    )


def test_numpy_backend_switches_and_restores(tmp_path):
    """numpy_backend moves a torch caller onto NumPy, and back, even on a raise.

    Every tool takes its verdicts from inside the block, so a context that only
    restored the caller's backend without leaving it would go unnoticed by the
    tests that just check the backend afterwards: what is measured here is the
    backend while the block runs, and that the numbers the block stored are
    NumPy's and not torch's.
    """
    if "torch" not in be.list_available_backends():
        pytest.skip("PyTorch is not installed")
    be.set_backend("torch")
    try:
        assert be.get_backend() == "torch"
        with numpy_backend():
            assert be.get_backend() == "numpy"
            assert isinstance(be.array([1.0, 2.0]), np.ndarray)
        assert be.get_backend() == "torch"
        # the way out is the same when the block raises: no NumPy left behind
        with pytest.raises(RuntimeError, match="boom"):
            with numpy_backend():
                raise RuntimeError("boom")
        assert be.get_backend() == "torch"
        # and what a tool builds under a torch caller is NumPy data
        session = DesignSession(tmp_path)
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        assert be.get_backend() == "torch"
        radius = session._get(handle).surfaces[1].geometry.radius
        assert type(radius).__module__.split(".")[0] == "numpy"
        assert be.get_backend() == "torch"
    finally:
        be.set_backend("numpy")


def test_save_lens_round_trip(set_test_backend, session, tmp_path):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    saved = session.save_lens(handle, "out.json")
    _dumps(saved)
    assert saved["path"] == "out.json" and saved["overwritten"] is False
    assert saved["readback"]["bytes"] == (tmp_path / "out.json").stat().st_size
    assert not list(tmp_path.glob("*.tmp"))
    reloaded = session.load_lens(path="out.json")["handle"]
    assert _dumps(session.describe_lens(reloaded)) == _dumps(
        session.describe_lens(handle)
    )
    assert session.save_lens(handle, "out.json", overwrite=True)["overwritten"]


def test_save_lens_unwritable_dir_is_coded(session, tmp_path, monkeypatch):
    """A folder that will not take a file is refused [write_failed], not raised.

    mkstemp is the first thing the write does, so it sits inside the try that
    turns an OSError into a coded refusal: the MCP layer hides the text of an
    error that is not a ValueError, and a bare PermissionError is one.
    """
    handle = session.new_lens()["handle"]

    def boom(*args, **kwargs):
        raise PermissionError(13, "Read-only file system")

    monkeypatch.setattr(tempfile, "mkstemp", boom)
    with pytest.raises(ValueError, match=r"^\[write_failed\]") as info:
        session.save_lens(handle, "out.json")
    assert "Read-only file system" in str(info.value)
    assert not list(tmp_path.glob("*.tmp"))
    assert not (tmp_path / "out.json").exists()


def test_save_lens_nul_byte_refused(session, tmp_path):
    """A NUL byte in the path is bad input, refused before the filesystem is asked.

    Nothing downstream of the check can answer for such a name: what it raises
    there depends on the platform, and none of it is a coded refusal. A path
    that is not a path string at all is refused the same way, by the check that
    the NUL byte test runs through.
    """
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError, match=r"^\[bad_input\]") as info:
        session.save_lens(handle, "a\x00b.json")
    assert "null byte" in str(info.value)
    with pytest.raises(ValueError, match=r"^\[bad_input\]") as info:
        session.save_lens(handle, None)
    assert "must be a string" in str(info.value)
    assert list(tmp_path.iterdir()) == []


def test_save_lens_failure_midway_removes_temp(session, tmp_path, monkeypatch):
    """A write that fails after the temp file exists leaves no *.tmp behind."""
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    (tmp_path / "out.json").write_text("keep")
    made = []

    def boom(lens, temp):
        made.append(temp)
        assert os.path.isfile(temp), "the temp file should exist by now"
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(session_module, "save_optiland_file", boom)
    with pytest.raises(ValueError, match=r"^\[write_failed\]") as info:
        session.save_lens(handle, "out.json", overwrite=True)
    assert "No space left on device" in str(info.value)
    assert made, "the write itself was never reached"
    assert not os.path.exists(made[0]), "the temp file was left behind"
    assert not list(tmp_path.glob("*.tmp"))
    assert (tmp_path / "out.json").read_text() == "keep"


def test_save_lens_overwrite_really_writes(session, tmp_path):
    """overwrite=True replaces the file's lens, not just the file's timestamp."""
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    assert session.save_lens(handle, "out.json")["overwritten"] is False
    original = (tmp_path / "out.json").read_text()
    variant = session.copy_lens(handle)["handle"]
    session.scale_lens(variant, 30.0)
    assert session.save_lens(variant, "out.json", overwrite=True)["overwritten"]
    assert (tmp_path / "out.json").read_text() != original
    assert not list(tmp_path.glob("*.tmp"))
    reloaded = session.load_lens(path="out.json")["handle"]
    assert _dumps(session.describe_lens(reloaded)) == _dumps(
        session.describe_lens(variant)
    )
    assert _dumps(session.describe_lens(reloaded)) != _dumps(
        session.describe_lens(handle)
    )


def test_save_lens_refusals(session, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    session = DesignSession(root)
    handle = session.new_lens()["handle"]
    (root / "sub").mkdir()
    (root / "dir.json").mkdir()
    (root / "exists.json").write_text("keep")
    cases = [
        ("../outside.json", "outside_root"),
        (str(tmp_path / "outside.json"), "outside_root"),
        ("lens.txt", "bad_file_type"),
        ("lens", "bad_file_type"),
        ("missing/lens.json", "not_found"),
        ("dir.json", "is_directory"),
        ("exists.json", "exists"),
    ]
    for path, code in cases:
        with pytest.raises(ValueError, match=rf"^\[{code}\]"):
            session.save_lens(handle, path)
    assert (root / "exists.json").read_text() == "keep"
    assert not (tmp_path / "outside.json").exists()
    assert sorted(p.name for p in root.iterdir()) == ["dir.json", "exists.json", "sub"]


def _symlink(link, target, **kwargs):
    try:
        os.symlink(target, link, **kwargs)
    except (OSError, NotImplementedError):
        pytest.skip("this OS cannot create symbolic links here")


def test_save_lens_refuses_symlinks(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "real.json").write_text("keep")
    session = DesignSession(root)
    handle = session.new_lens()["handle"]

    _symlink(root / "live.json", outside / "real.json")
    _symlink(root / "dangling.json", outside / "nothing.json")
    _symlink(root / "linkdir", outside, target_is_directory=True)
    for path in ("live.json", "dangling.json"):
        for overwrite in (False, True):
            with pytest.raises(ValueError, match=r"^\[symlink\]"):
                session.save_lens(handle, path, overwrite=overwrite)
    with pytest.raises(ValueError, match=r"^\[outside_root\]"):
        session.save_lens(handle, "linkdir/new.json")
    assert (outside / "real.json").read_text() == "keep"
    assert not (outside / "nothing.json").exists()
    assert not (outside / "new.json").exists()


def test_backend_is_unchanged_after_every_tool(set_test_backend, session):
    start = be.get_backend()
    handle = session.new_lens()["handle"]
    session.set_system(handle, **SYSTEM)
    calls = [
        lambda: session.new_lens(),
        lambda: session.copy_lens(handle),
        lambda: session.list_samples(),
        lambda: session.set_system(handle, **{**SYSTEM, "aperture_value": 6.0}),
        lambda: session.save_lens(handle, "b.json", overwrite=True),
        lambda: session.load_lens(sample="CookeTriplet"),
        lambda: session.describe_lens(handle),
        lambda: session.check_lens(handle),
        lambda: session.first_order(session.load_lens(sample="CookeTriplet")["handle"]),
        lambda: session.analyze(
            session.load_lens(sample="CookeTriplet")["handle"], "spot", num_rings=1
        ),
    ]
    for call in calls:
        _dumps(call())
        assert be.get_backend() == start
    with pytest.raises(ValueError):
        session.set_system(handle, **{**SYSTEM, "aperture_value": -1})
    assert be.get_backend() == start


def test_stdio_round_trip(tmp_path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "optivibe_optiland", "--root", str(tmp_path)],
    )

    async def run():
        async with (
            stdio_client(params) as (read, write),
            ClientSession(read, write) as client,
        ):
            await client.initialize()
            names = [tool.name for tool in (await client.list_tools()).tools]
            new = await client.call_tool("new_lens", {})
            handle = new.structured_content["handle"]
            system = await client.call_tool("set_system", {"handle": handle, **SYSTEM})
            saved = await client.call_tool(
                "save_lens", {"handle": handle, "path": "a.json"}
            )
            again = await client.call_tool(
                "save_lens", {"handle": handle, "path": "a.json"}
            )
            return names, system, saved, again

    names, system, saved, again = asyncio.run(run())
    assert names == UPSTREAM + DESIGN
    assert not system.is_error and system.structured_content["first_order"] is None
    assert not saved.is_error and (tmp_path / "a.json").is_file()
    assert again.is_error and "[exists]" in again.content[0].text


def test_save_lens_refuses_a_symlink_target_even_where_none_can_be_made(
    session, tmp_path, monkeypatch
):
    """Cover the symlink refusal on systems that cannot create symlinks."""
    from pathlib import Path

    real = Path.is_symlink
    monkeypatch.setattr(
        Path, "is_symlink", lambda self: self.name == "link.json" or real(self)
    )
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError, match=r"^\[symlink\]"):
        session.save_lens(handle, "link.json", overwrite=True)
    assert not (tmp_path / "link.json").exists()


# --- paths, weights, vignetting, huge numbers and first-order edges -----------


def test_save_lens_refuses_a_parent_that_resolves_outside_the_root(
    session, tmp_path, monkeypatch
):
    """The parent of the target is resolved, and the result must stay inside.

    A symlink out of the root cannot be made on every OS, so ``Path.resolve``
    is patched to say that ``sub`` is somewhere else: a real folder inside the
    root, so that a tool which did not resolve its parent would write there.
    """
    from pathlib import Path

    root = tmp_path / "root"
    (root / "sub").mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    real = Path.resolve

    def resolve(self, *args, **kwargs):
        if self.name == "sub":
            return real(elsewhere, *args, **kwargs)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    session = DesignSession(root)
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError, match=r"^\[outside_root\]"):
        session.save_lens(handle, "sub/lens.json")
    assert list((root / "sub").iterdir()) == []
    assert list(elsewhere.iterdir()) == []


def test_set_system_applies_non_default_wavelength_and_field_weights(handle, session):
    result = session.set_system(
        handle,
        **SYSTEM,
        wavelength_weights=[1.0, 2.0, 0.5],
        field_weights=[3.0, 0.25],
    )
    lens = session._get(handle)
    assert lens.wavelengths.weights == (1.0, 2.0, 0.5)
    assert lens.fields.weights == (3.0, 0.25)
    assert [w["weight"] for w in result["readback"]["wavelengths"]] == [1.0, 2.0, 0.5]
    assert [f["weight"] for f in result["readback"]["fields"]] == [3.0, 0.25]


@pytest.mark.parametrize(
    "vignetting",
    [
        [[-0.1, 0.0], [0.0, 0.0]],
        [[0.0, 0.0], [1.0, 0.0]],
        [[0.0, 0.0], [1.5, 0.0]],
        [[0.0, 0.0], [0.0, -0.1]],
        [[0.0, 0.0], [0.0, 1.0]],
        [[0.0, 0.0], [0.0, 1.5]],
    ],
    ids=["vx<0", "vx=1", "vx>1", "vy<0", "vy=1", "vy>1"],
)
def test_set_system_vignetting_bounds_are_zero_up_to_but_not_one(
    handle, session, vignetting
):
    session.set_system(handle, **SYSTEM)
    before = _dumps(session.describe_lens(handle))
    with pytest.raises(ValueError, match=r"^\[out_of_range\]") as info:
        session.set_system(handle, **{**SYSTEM, "vignetting": vignetting})
    assert "vignetting[1]" in str(info.value) or "vignetting[0]" in str(info.value)
    assert _dumps(session.describe_lens(handle)) == before


def test_set_system_applies_vignetting_inside_the_bounds(handle, session):
    result = session.set_system(
        handle, **SYSTEM, vignetting=[[0.0, 0.0], [0.25, 0.75]]
    )
    assert [(f["vx"], f["vy"]) for f in result["readback"]["fields"]] == [
        (0.0, 0.0),
        (0.25, 0.75),
    ]


def test_set_system_on_a_three_surface_stopless_lens_has_no_first_order(
    handle, session
):
    """Three surfaces and no stop: the count is met, so the stop must say no."""
    session.insert_surface(handle, 1, 25.0, 2.0, "N-BK7")
    lens = session._get(handle)
    assert len(lens.surfaces) == 3
    assert not any(bool(surface.is_stop) for surface in lens.surfaces)
    result = session.set_system(handle, **SYSTEM)
    _dumps(result)
    assert result["first_order"] is None
    assert "stop" in result["first_order_reason"]
    assert "at least one optical surface" in result["first_order_reason"]


def test_set_system_refuses_an_integer_too_large_for_a_float(handle, session):
    session.set_system(handle, **SYSTEM)
    before = _dumps(session.describe_lens(handle))
    for change in (
        {"aperture_value": 10**400},
        {"fields": [0.0, 10**400]},
        {"wavelengths": [10**400]},
    ):
        with pytest.raises(ValueError, match=r"^\[out_of_range\]"):
            session.set_system(handle, **{**SYSTEM, **change})
    assert _dumps(session.describe_lens(handle)) == before


# -- the lens tools and the inherited ones, on a torch caller -----------------


def _close(left, right, path="$", rel=1e-9):
    """Compare two results leaf by leaf, numbers within ``rel``."""
    if isinstance(left, bool) or left is None or isinstance(left, str):
        assert left == right, path
    elif isinstance(left, dict):
        assert set(left) == set(right), path
        for key in left:
            _close(left[key], right[key], f"{path}.{key}", rel)
    elif isinstance(left, list):
        assert len(left) == len(right), path
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            _close(a, b, f"{path}[{index}]", rel)
    elif isinstance(left, int | float):
        assert left == right or abs(left - right) <= rel * max(
            abs(left), abs(right)
        ), path
    else:  # pragma: no cover - a result is made of the types above
        raise AssertionError(f"unexpected {type(left)} at {path}")


def _on_backend(backend, call):
    """Run ``call`` with ``backend`` set up as ``set_test_backend`` sets it up."""
    previous = be.get_backend()
    be.set_backend(backend)
    if backend == "torch":
        be.set_device("cpu")
        be.grad_mode.enable()
        be.set_precision("float64")
    try:
        result = call()
        assert be.get_backend() == backend, f"{backend} was not restored"
        return result
    finally:
        be.set_backend(previous)


def _skip_without_torch():
    if "torch" not in be.list_available_backends():
        pytest.skip("PyTorch is not installed")


def _tool_script(tmp_path):
    """Run load_lens, save_lens, list_samples and the inherited read tools; return what
    they say."""
    session = DesignSession(tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    saved = session.save_lens(handle, "saved.json", overwrite=True)
    return {
        "samples": session.list_samples(),
        "saved": saved,
        "saved_bytes": (tmp_path / "saved.json").read_bytes().decode("utf-8"),
        "describe": session.describe_lens(handle),
        "check": session.check_lens(handle),
        "first_order": session.first_order(handle),
        "spot": session.analyze(handle, "spot", num_rings=2),
    }


def test_tools_give_the_same_result_on_a_torch_caller(tmp_path):
    _skip_without_torch()
    numpy_dir = tmp_path / "numpy"
    torch_dir = tmp_path / "torch"
    numpy_dir.mkdir()
    torch_dir.mkdir()
    on_numpy = _on_backend("numpy", lambda: _tool_script(numpy_dir))
    on_torch = _on_backend("torch", lambda: _tool_script(torch_dir))
    assert on_torch["saved_bytes"] == on_numpy["saved_bytes"]
    assert (torch_dir / "saved.json").read_bytes() == (
        numpy_dir / "saved.json"
    ).read_bytes()
    _close(on_numpy, on_torch)
    for result in on_torch.values():
        if not isinstance(result, str):
            _dumps(result)


def test_each_tool_runs_its_own_body_on_numpy(tmp_path, monkeypatch):
    """Where each tool does its work the backend is NumPy, whatever the caller's."""
    _skip_without_torch()
    from optiland.mcp import tools as upstream
    from optiland.optic import Optic
    from optiland.paraxial import Paraxial

    seen: dict[str, list[str]] = {}

    def spy(label, module, name):
        real = getattr(module, name)

        def wrapper(*args, **kwargs):
            seen.setdefault(label, []).append(be.get_backend())
            return real(*args, **kwargs)

        monkeypatch.setattr(module, name, wrapper)

    spy("list_samples", session_module, "_sample_row")
    spy("save_lens", session_module, "save_optiland_file")
    spy("describe_lens", Optic, "to_dict")
    spy("check_lens", upstream, "check_system")
    spy("first_order", Paraxial, "f2")
    spy("analyze", upstream, "SpotDiagram")

    session = DesignSession(tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    seen.clear()

    def run():
        session.list_samples()
        session.save_lens(handle, "x.json")
        session.describe_lens(handle)
        session.check_lens(handle)
        session.first_order(handle)
        session.analyze(handle, "spot", num_rings=1)

    _on_backend("torch", run)
    assert set(seen) == {
        "list_samples",
        "save_lens",
        "describe_lens",
        "check_lens",
        "first_order",
        "analyze",
    }
    for label, backends in seen.items():
        assert set(backends) == {"numpy"}, label
