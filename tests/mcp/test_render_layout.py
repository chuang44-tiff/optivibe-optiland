"""The ``render_layout`` tool, its no-write guarantee and its refusals.

Tool level: the summary keys and the returned picture, backend parity of the picture, a
draw forced to raise, the session lens left untouched, every refusal family once with
its exact full message, and the MCP adapter (TextContent + ImageContent, no output
schema, annotations, and a description that is the session docstring). The tool writes
no file: of the file rules, ``save_lens``'s are tested here, and the absence of a write
is pinned by ``test_render_layout_writes_nothing``. The pure picture function and the
label guarantees are ``tests/design/test_layout.py``.
"""

from __future__ import annotations

import asyncio
import base64
import builtins
import hashlib
import inspect
import json
import math
import os
import stat
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("mcp")

import optiland.backend as be  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError  # noqa: E402
from optiland import samples  # noqa: E402
from optiland.optic import Optic  # noqa: E402
from optivibe_optiland import assess  # noqa: E402
from optivibe_optiland.design import layout, numpy_backend  # noqa: E402
from optivibe_optiland.design.layout import (  # noqa: E402
    LayoutOptions,
    _compute_fill,
    _object_side_cut,
    lens_digest,
    render_layout_png,
)
from optivibe_optiland.refusals import FIX, Refusal  # noqa: E402
from optivibe_optiland.server import create_server  # noqa: E402
from optivibe_optiland.design.zoom import Zoom  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

SYSTEM = {
    "aperture_type": "EPD",
    "aperture_value": 5.0,
    "field_type": "angle",
    "fields": [0.0, 10.0],
    "wavelengths": [0.48, 0.55, 0.65],
    "primary_index": 1,
}
SUMMARY_KEYS = {
    "png_sha256",
    "width_px",
    "height_px",
    "lens_digest",
    "labels",
    "stop_surface",
    "image_surface",
    "disclosures",
    "rays_blocked",
    "fill",
    "max_size",
}


def _tree(root):
    """A snapshot of everything under ``root``: name, kind and size.

    ``render_layout`` leaves the server's root exactly as it found it, so a
    test takes this before and after every call. The root-relative name,
    whether it is a folder and its byte size tell a PNG, a temp file or the
    old ``_layout`` folder appearing.
    """
    rows = []
    for path in root.rglob("*"):
        info = path.lstat()
        name = path.relative_to(root).as_posix()
        rows.append((name, stat.S_ISDIR(info.st_mode), info.st_size))
    return sorted(rows)


def _no_disk_writes(monkeypatch):
    """Make every call that could put a file under the root raise, and log it.

    The mutation is the write put back: the ``mkdir`` of the ``_layout``
    folder, ``tempfile.mkstemp`` beside it, ``Path.write_bytes`` of the
    picture and the ``os.replace`` onto the target. An ``open`` that can write,
    ``os.mkdir`` and ``os.makedirs`` are caught too; ``open`` for reading
    still works. A render has to have run
    once before the guards go in, so a library cache of its own cannot trip
    one. The list of guard names that were asked to run comes back; it must
    stay empty.
    """
    asked = []

    def guard(what):
        def fail(*args, **kwargs):
            asked.append(what)
            raise AssertionError(f"render_layout touched the disk: {what}")

        return fail

    monkeypatch.setattr(tempfile, "mkstemp", guard("tempfile.mkstemp"))
    monkeypatch.setattr(os, "replace", guard("os.replace"))
    monkeypatch.setattr(Path, "mkdir", guard("Path.mkdir"))
    monkeypatch.setattr(Path, "write_bytes", guard("Path.write_bytes"))
    monkeypatch.setattr(os, "mkdir", guard("os.mkdir"))
    monkeypatch.setattr(os, "makedirs", guard("os.makedirs"))
    real_open = builtins.open
    refuse_open = guard("open")

    def read_only_open(file, mode="r", *args, **kwargs):
        if set(mode) & set("wax+"):
            refuse_open()
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", read_only_open)
    return asked


def _no_constant(name):
    """Fail a parse of a JSON non-finite literal; the summary must not hold one.

    ``json.loads`` has no ``allow_nan`` (that belongs to ``dumps``); its
    matching guard is ``parse_constant``, which this raises through for
    ``NaN``, ``Infinity`` and ``-Infinity``.
    """
    raise AssertionError(f"the summary JSON carries the literal {name}")


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


def _with_stop(session):
    """A new lens with one surface that is the stop: the system is what refuses."""
    handle = session.new_lens()["handle"]
    session.insert_surface(handle, 1, 25.0, 2.0, "N-BK7", is_stop=True)
    return handle


# --- summary keys, the PNG, determinism --------------------------------------


def test_summary_matches_the_png_and_the_file(session, cooke):
    summary, png = session.render_layout(cooke)
    assert set(summary) == SUMMARY_KEYS
    # There is no file, so the bytes the call hands back are the picture
    # the summary describes: there is nothing else to read them from.
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    digest = hashlib.sha256(png).hexdigest()
    assert summary["png_sha256"] == digest  # mutation: hash the lens instead
    assert summary["width_px"] == 1100 and summary["height_px"] == 440
    assert summary["max_size"] == 1100
    assert summary["lens_digest"] == lens_digest(session._get(cooke))
    assert summary["stop_surface"] == 4 and summary["image_surface"] == 7
    assert [row["text"] for row in summary["labels"]] == [
        "S1",
        "S2",
        "S3",
        "S4 STOP",
        "S5",
        "S6",
        "IMG",
    ]
    assert all(
        set(row) == {"surface", "text", "z_mm", "y_top_mm"}
        for row in summary["labels"]
    )
    assert summary["rays_blocked"] == 0
    assert [d["code"] for d in summary["disclosures"]] == ["object_not_drawn"]
    json.dumps(summary, allow_nan=False)
    again, again_png = session.render_layout(cooke)  # same lens twice
    assert again["png_sha256"] == summary["png_sha256"] == hashlib.sha256(
        again_png
    ).hexdigest()


def test_num_rays_changes_the_picture_not_the_lens_digest(session, cooke):
    three, _ = session.render_layout(cooke, num_rays=3)
    seven, _ = session.render_layout(cooke, num_rays=7)
    assert three["png_sha256"] != seven["png_sha256"]
    assert three["lens_digest"] == seven["lens_digest"]


def test_selected_options_reach_the_picture(session, cooke):
    default, _ = session.render_layout(cooke)
    fewer_fields, _ = session.render_layout(cooke, fields=[0, 2])
    fewer_waves, _ = session.render_layout(cooke, wavelengths=[0, 2])
    summary, _ = session.render_layout(
        cooke, fields=[0, 2], wavelengths=[0, 2], num_rays=1, max_size=600
    )
    assert summary["max_size"] == 600
    assert summary["width_px"] == 600
    assert summary["height_px"] == 240
    # the selections must change the picture, not just the summary
    # (mutation: pass fields=None, wavelengths=None to LayoutOptions and the
    # two digests below equal the default one).
    assert fewer_fields["png_sha256"] != default["png_sha256"]
    assert fewer_waves["png_sha256"] != default["png_sha256"]


# --- the summary carries fill -------------------------------------------------


def test_the_summary_carries_the_picture_fill(session, cooke):
    # The session copies picture.fill into the summary; the pair stays
    # JSON-safe (mutation: the summary recomputes its own value, or a
    # non-finite number slips into the summary).
    picture = render_layout_png(session._get(cooke), LayoutOptions())
    summary, _ = session.render_layout(cooke)
    assert summary["fill"] == picture.fill
    json.dumps(summary, allow_nan=False)


def test_the_summary_reports_fill_as_null_for_a_three_surface_lens(session):
    # The null branch: N < 4 -> JSON null, never a refusal.
    with numpy_backend():
        lens = Optic()
        lens.surfaces.add(index=0, radius=be.inf, thickness=50.0)
        lens.surfaces.add(
            index=1, radius=50.0, thickness=20.0, material="N-BK7", is_stop=True
        )
        lens.surfaces.add(index=2)
        lens.set_aperture("EPD", 4.0)
        lens.fields.set_type("angle")
        lens.fields.add(y=0.0)
        lens.wavelengths.add(value=0.55, is_primary=True)
    session._lenses["tiny"] = lens
    summary, _ = session.render_layout("tiny")
    assert summary["fill"] is None
    assert "lens_small" not in [d["code"] for d in summary["disclosures"]]
    json.dumps(summary, allow_nan=False)


# --- backend parity ----------------------------------------------------------


@pytest.fixture(scope="module")
def numpy_sha(tmp_path_factory):
    root = tmp_path_factory.mktemp("numpy-baseline")
    with numpy_backend():
        baseline = DesignSession(root)
        handle = baseline.load_lens(sample="CookeTriplet")["handle"]
        return baseline.render_layout(handle)[0]["png_sha256"]


def test_the_picture_is_the_same_on_every_backend(
    set_test_backend, numpy_sha, tmp_path
):
    started = be.get_backend()
    session = DesignSession(tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    summary, _ = session.render_layout(handle)
    assert summary["png_sha256"] == numpy_sha  # mutation: skip the rebuild
    assert be.get_backend() == started


def test_a_torch_session_gives_the_numpy_picture_and_stays_on_torch(
    numpy_sha, tmp_path
):
    if "torch" not in be.list_available_backends():
        pytest.skip("PyTorch is not installed")
    root = tmp_path / "torch-root"
    root.mkdir()
    be.set_backend("torch")
    be.set_device("cpu")
    be.grad_mode.enable()
    be.set_precision("float64")
    try:
        session = DesignSession(root)
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        summary, _ = session.render_layout(handle)
        assert summary["png_sha256"] == numpy_sha
        assert be.get_backend() == "torch"
    finally:
        be.set_backend("numpy")


def test_a_held_torch_lens_gives_the_numpy_picture(numpy_sha, tmp_path):
    """The lens in the session really is torch-built here.

    ``load_lens`` runs under the session lock on NumPy, so the session's own
    torch test holds a NumPy-built lens; this stores a torch-built
    ``CookeTriplet`` in ``session._lenses`` directly, which is what the
    NumPy rebuild of ``render_layout_png`` must survive:
    mutation (draw the session lens without rebuilding) breaks it.
    """
    if "torch" not in be.list_available_backends():
        pytest.skip("PyTorch is not installed")
    root = tmp_path / "torch-held"
    root.mkdir()
    be.set_backend("torch")
    be.set_device("cpu")
    be.grad_mode.enable()
    be.set_precision("float64")
    try:
        session = DesignSession(root)
        handle = session.new_lens()["handle"]
        session._lenses[handle] = samples.CookeTriplet()  # built on torch
        # as load_lens gives the lens behind numpy_sha
        session._lenses[handle].ray_tracer.set_aiming("robust")
        summary, _ = session.render_layout(handle)
        assert summary["png_sha256"] == numpy_sha
        assert be.get_backend() == "torch"
    finally:
        be.set_backend("numpy")


# --- a draw that raises, nothing left on disk --------------------------------


def test_a_failing_draw_is_render_failed_with_no_files(
    session, tmp_path, cooke, monkeypatch
):
    def boom(self, *args, **kwargs):
        kwargs["ax"].plot([0, 1], [0, 0])  # the ax exists, then the draw dies
        raise RuntimeError("forced draw failure")

    monkeypatch.setattr(Optic, "draw", boom)
    with pytest.raises(ValueError) as info:
        session.render_layout(cooke)
    # The fix is pinned literally: it must be true at both
    # render_failed sites, the draw and the lens digest.
    assert str(info.value) == (
        "[render_failed] the layout could not be drawn: RuntimeError: forced "
        "draw failure. Fix: fix the lens problem the reason names, then call "
        "again"
    )
    # The tool writes nothing, so the failed draw leaves no PNG, no temp file
    # and no '_layout' folder behind.
    assert not list(tmp_path.rglob("*.png"))
    assert not list(tmp_path.rglob("*.tmp"))
    assert not (tmp_path / "_layout").exists()


# --- the tool writes nothing --------------------------------------------------


def test_render_layout_writes_nothing(session, tmp_path, cooke, monkeypatch):
    """No render, refusal or failed draw puts one path under the root.

    Mutation: put the write back — the ``_layout`` folder, the temp
    file beside it and the ``os.replace`` onto the target — and the tree
    differs from itself after the first render and ``_layout`` exists at the
    end; the guards of :func:`_no_disk_writes` also catch the temp-file path
    alone.
    """

    def check(action):
        before = _tree(tmp_path)
        action()
        assert _tree(tmp_path) == before

    check(lambda: session.render_layout(cooke))
    check(
        lambda: session.render_layout(
            cooke, fields=[0, 2], wavelengths=[1], num_rays=3, max_size=800
        )
    )

    def refused():
        with pytest.raises(ValueError) as info:
            session.render_layout(cooke, num_rays=0)
        assert str(info.value) == (
            "[out_of_range] num_rays must be from 1 to 11, got 0. "
            f"Fix: {FIX[Refusal.OUT_OF_RANGE]}"
        )

    check(refused)

    def failing_draw():
        with pytest.raises(ValueError, match=r"^\[render_failed\]"):
            session.render_layout(cooke)

    # The two renders above are the warm-up: whatever a drawing library
    # caches for itself is written before the guards stand.
    asked = _no_disk_writes(monkeypatch)
    check(lambda: session.render_layout(cooke))

    def boom(self, *args, **kwargs):
        raise RuntimeError("forced draw failure")

    monkeypatch.setattr(Optic, "draw", boom)
    check(failing_draw)
    assert asked == []
    assert not (tmp_path / "_layout").exists()


def test_render_layout_works_on_a_read_only_root(session, tmp_path, cooke):
    """A root the server cannot write to still answers with the picture.

    Mutation: keep the folder preparation and its ``mkdir``; under a
    read-only root that raises ``PermissionError``, which would be a
    ``[write_failed]`` refusal, and this call would never get its
    picture. The probe below is what makes the test honest: where ``chmod``
    cannot stop a write to a folder (Windows keeps only a read-only
    attribute there, which the OS ignores when a file is created) nothing
    about a read-only root is being claimed, so the test skips.
    """
    os.chmod(tmp_path, stat.S_IREAD | stat.S_IXUSR)  # r-x: listable, unwritable
    try:
        probe = tmp_path / "probe.txt"
        try:
            probe.write_bytes(b"can this root be written at all?")
        except PermissionError:
            pass  # the root is read-only here: the render below is the real test
        else:
            probe.unlink()
            pytest.skip("chmod cannot make a folder read-only on this OS")
        summary, png = session.render_layout(cooke)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        assert summary["png_sha256"] == hashlib.sha256(png).hexdigest()
        assert set(summary) == SUMMARY_KEYS
        assert not (tmp_path / "_layout").exists()
    finally:
        os.chmod(tmp_path, stat.S_IREAD | stat.S_IWRITE | stat.S_IXUSR)


# --- the session lens is never drawn or traced -------------------------------


def test_the_session_lens_is_never_drawn_or_traced(session, cooke, monkeypatch):
    lens = session._get(cooke)
    before = lens_digest(lens)

    def forbidden(*args, **kwargs):
        raise AssertionError("the session lens must not be drawn or traced")

    monkeypatch.setattr(lens, "draw", forbidden)
    monkeypatch.setattr(lens, "trace", forbidden)
    summary, png = session.render_layout(cooke)
    assert summary["lens_digest"] == before
    assert lens_digest(lens) == before
    assert hashlib.sha256(png).hexdigest() == summary["png_sha256"]


# --- the file rules ----------------------------------------------------------


def test_save_lens_still_refuses_a_png_and_a_missing_folder(session):
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError) as info:
        session.save_lens(handle, "x.png")
    # The fix is pinned literally: _resolve_write derives it from its suffix
    # parameter; it is not the FIX table's default.
    assert str(info.value) == (
        "[bad_file_type] only '.json', '.zmx', '.seq' or '.len' files are "
        "written here; 'x.png' does not name one. Fix: use a '.json', '.zmx', "
        "'.seq' or '.len' file name under the root"
    )
    with pytest.raises(ValueError) as info:
        session.save_lens(handle, "nowhere/lens.json")
    assert str(info.value) == (
        "[not_found] The folder of 'nowhere/lens.json' does not exist. "
        "Fix: save into an existing folder under the root"
    )


# --- systems assess refuses but a layout must draw ----------------------------


def _drawable(
    *,
    object_distance=be.inf,
    field_type="angle",
    fields=((0.0, 0.0), (10.0, 0.0)),
):
    """A small singlet, with a knob for each system the layout must survive.

    Among the systems ``render_layout`` must draw are a finite object, an
    off-axis (``x``) field, an on-axis-only lens and a non-angle field type.
    ``assess._system_from_lens`` refuses the off-axis and the on-axis-only
    one, which is why :func:`_require_drawable_system` exists.
    """
    with numpy_backend():
        lens = Optic()
        lens.surfaces.add(index=0, radius=be.inf, thickness=object_distance)
        lens.surfaces.add(index=1, radius=60.0, thickness=4.0, material="N-BK7")
        lens.surfaces.add(index=2, radius=-60.0, thickness=10.0, is_stop=True)
        lens.surfaces.add(index=3)
        lens.set_aperture("EPD", 10.0)
        lens.fields.set_type(field_type)
        for y, x in fields:
            lens.fields.add(y=y, x=x)
        lens.wavelengths.add(value=0.55, is_primary=True)
    return lens


def _assert_drawable_despite_assess(session, handle):
    """Assess refuses this system; ``render_layout`` must draw it anyway.

    The first half proves the lens actually carries a system shape assess
    refuses (so the test exercises the omitted checks); the second half is
    what the mutation of :func:`_require_drawable_system` into
    ``assess._system_from_lens`` would break: ``render_layout`` would refuse
    with ``[unsupported_system]`` instead of answering.
    """
    lens = session._get(handle)
    with pytest.raises(ValueError, match=r"^\[unsupported_system\]"):
        assess._system_from_lens(lens)
    return _assert_drawable(session, handle)


def _assert_drawable(session, handle):
    """``render_layout`` answers with a picture and files nothing."""
    summary, png = session.render_layout(handle, num_rays=1)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert set(summary) == SUMMARY_KEYS
    assert summary["png_sha256"] == hashlib.sha256(png).hexdigest()
    # the picture is returned, not filed away under the root.
    assert not (Path(session.root) / "_layout").exists()
    return summary


def test_a_finite_object_lens_still_renders(session):
    session._lenses["finite-object"] = _drawable(object_distance=50.0)
    system = assess._system_from_lens(session._get("finite-object"))
    assert system.object_distance_mm == pytest.approx(50.0)
    _assert_drawable(session, "finite-object")


def test_an_off_axis_field_lens_still_renders(session):
    session._lenses["x-field"] = _drawable(fields=((0.0, 0.0), (10.0, 3.0)))
    summary = _assert_drawable_despite_assess(session, "x-field")
    assert "off_axis_geometry" in [d["code"] for d in summary["disclosures"]]


def test_an_on_axis_only_lens_still_renders(session):
    session._lenses["on-axis"] = _drawable(fields=((0.0, 0.0),))
    _assert_drawable_despite_assess(session, "on-axis")


def test_an_object_height_lens_still_renders(session):
    session._lenses["object-height"] = _drawable(
        object_distance=200.0,
        field_type="object_height",
        fields=((0.0, 0.0), (5.0, 0.0)),
    )
    system = assess._system_from_lens(session._get("object-height"))
    assert system.field_type == "object_height"
    summary = _assert_drawable(session, "object-height")
    assert "object_not_drawn" not in [d["code"] for d in summary["disclosures"]]


# --- the refusals, each family once with its full message --------------------


def test_unknown_handle_names_the_known_handles(session):
    session.new_lens()
    with pytest.raises(ValueError) as info:
        session.render_layout("zzz")
    assert str(info.value) == (
        "[unknown_handle] Unknown handle 'zzz'. Known handles: lens-1. "
        "Fix: pass one of the known handles the message lists, or call "
        "load_lens or new_lens to make one"
    )


def test_a_lens_with_no_stop_is_refused(session):
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError) as info:
        session.render_layout(handle)
    assert str(info.value) == (
        "[no_stop] the lens has no aperture stop, so nothing can be traced "
        "through it. Fix: set one with insert_surface or set_surface "
        "(is_stop=True)"
    )


def test_every_system_fault_is_named_at_once(session):
    handle = _with_stop(session)
    with pytest.raises(ValueError) as info:
        session.render_layout(handle)
    assert str(info.value) == (
        "[unsupported_system] this lens cannot be read as a system: the "
        "aperture is unset; the lens has no fields; the lens has no "
        f"wavelengths. Fix: {FIX[Refusal.UNSUPPORTED_SYSTEM]}"
    )


def test_no_aperture_is_unsupported_system(session):
    handle = _with_stop(session)
    lens = session._get(handle)
    with numpy_backend():
        lens.fields.set_type("angle")
        lens.fields.add(y=0.0)
        lens.wavelengths.add(value=0.55, is_primary=True)
    with pytest.raises(ValueError) as info:
        session.render_layout(handle)
    assert str(info.value) == (
        "[unsupported_system] this lens cannot be read as a system: the "
        f"aperture is unset. Fix: {FIX[Refusal.UNSUPPORTED_SYSTEM]}"
    )


def test_no_fields_is_unsupported_system(session):
    handle = _with_stop(session)
    lens = session._get(handle)
    with numpy_backend():
        lens.set_aperture("EPD", 5.0)
        lens.wavelengths.add(value=0.55, is_primary=True)
    with pytest.raises(ValueError) as info:
        session.render_layout(handle)
    assert str(info.value) == (
        "[unsupported_system] this lens cannot be read as a system: the lens "
        f"has no fields. Fix: {FIX[Refusal.UNSUPPORTED_SYSTEM]}"
    )


def test_no_wavelengths_is_unsupported_system(session):
    handle = _with_stop(session)
    lens = session._get(handle)
    with numpy_backend():
        lens.set_aperture("EPD", 5.0)
        lens.fields.set_type("angle")
        lens.fields.add(y=0.0)
    with pytest.raises(ValueError) as info:
        session.render_layout(handle)
    assert str(info.value) == (
        "[unsupported_system] this lens cannot be read as a system: the lens "
        f"has no wavelengths. Fix: {FIX[Refusal.UNSUPPORTED_SYSTEM]}"
    )


def test_no_primary_wavelength_is_unsupported_system(session, cooke):
    lens = session._get(cooke)
    for wave in lens.wavelengths.wavelengths:
        wave.is_primary = False
    with pytest.raises(ValueError) as info:
        session.render_layout(cooke)
    assert str(info.value) == (
        "[unsupported_system] no wavelength of the lens is marked primary. "
        f"Fix: {FIX[Refusal.UNSUPPORTED_SYSTEM]}"
    )


_ARG_REFUSALS = [
    (
        {"fields": "some"},
        "bad_input",
        "fields must be 'all' or a list of integers, got 'some'.",
    ),
    (
        {"wavelengths": "all"},
        "bad_input",
        "wavelengths must be 'primary' or a list of integers, got 'all'.",
    ),
    ({"fields": ["x"]}, "bad_input", "fields[0] must be an integer, got 'x'."),
    ({"fields": [True]}, "bad_input", "fields[0] must be an integer, got True."),
    (
        {"wavelengths": [0, 1.5]},
        "bad_input",
        "wavelengths[1] must be an integer, got 1.5.",
    ),
    (
        {"fields": [1, 1]},
        "bad_input",
        "fields must not repeat an index, got [1, 1].",
    ),
    (
        {"fields": (0,)},
        "bad_input",
        "fields must be 'all' or a list of integers, got (0,).",
    ),
    ({"num_rays": "5"}, "bad_input", "num_rays must be an integer, got '5'."),
    (
        {"num_rays": True},
        "bad_input",
        "num_rays must be an integer, got True.",
    ),
    ({"max_size": 5.0}, "bad_input", "max_size must be an integer, got 5.0."),
    ({"max_size": None}, "bad_input", "max_size must be an integer, got None."),
    (
        {"fields": []},
        "out_of_range",
        "fields must not be empty; use 'all' for the tool's own default.",
    ),
    (
        {"wavelengths": []},
        "out_of_range",
        "wavelengths must not be empty; use 'primary' for the tool's own "
        "default.",
    ),
    (
        {"fields": [0, 1, 2, 3, 4, 5]},
        "out_of_range",
        "fields must list at most 5 indices, got 6.",
    ),
    (
        {"wavelengths": [0, 1, 2, 3]},
        "out_of_range",
        "wavelengths must list at most 3 indices, got 4.",
    ),
    (
        {"fields": [3]},
        "out_of_range",
        "fields index 3 is not one of the lens's 3 fields.",
    ),
    (
        {"fields": [-1]},
        "out_of_range",
        "fields index -1 is not one of the lens's 3 fields.",
    ),
    (
        {"wavelengths": [3]},
        "out_of_range",
        "wavelengths index 3 is not one of the lens's 3 wavelengths.",
    ),
    ({"num_rays": 0}, "out_of_range", "num_rays must be from 1 to 11, got 0."),
    ({"num_rays": 12}, "out_of_range", "num_rays must be from 1 to 11, got 12."),
    (
        {"max_size": 599},
        "out_of_range",
        "max_size must be from 600 to 1600, got 599.",
    ),
    (
        {"max_size": 1601},
        "out_of_range",
        "max_size must be from 600 to 1600, got 1601.",
    ),
]


@pytest.mark.parametrize(("kwargs", "code", "message"), _ARG_REFUSALS)
def test_argument_refusals_carry_their_exact_message(
    session, cooke, kwargs, code, message
):
    fix = FIX[Refusal(code)]
    with pytest.raises(ValueError) as info:
        session.render_layout(cooke, **kwargs)
    assert str(info.value) == f"[{code}] {message} Fix: {fix}"


def test_more_than_sixty_two_surfaces_is_out_of_range(session):
    handle = session.new_lens()["handle"]
    lens = session._get(handle)
    with numpy_backend():
        for k in range(1, 62):
            lens.surfaces.add(index=k, radius=50.0, thickness=0.5)
    assert len(lens.surfaces) == 63
    with pytest.raises(ValueError) as info:
        session.render_layout(handle)
    # The fix is pinned literally: no argument value changes the
    # lens's surface count, so this site says what to reduce, not what to
    # re-give; the default out_of_range fix still fits the argument checks.
    assert str(info.value) == (
        "[out_of_range] the lens has 63 surfaces; a layout draws at most 62 "
        "(60 build rows plus the object and image surfaces). Fix: reduce "
        "the lens to at most 62 surfaces, or render a smaller lens"
    )


def test_exactly_sixty_two_surfaces_still_renders(session):
    handle = session.new_lens()["handle"]
    rows = [{"radius": "Infinity", "thickness": 0.5, "material": "air"}] * 60
    rows[30] = {**rows[30], "is_stop": True}
    session.build_lens(handle, rows, system=SYSTEM)
    summary, png = session.render_layout(handle, num_rays=1)
    assert summary["stop_surface"] == 31
    assert summary["image_surface"] == 61
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


# --- the MCP adapter: content, schema, annotations, description --------------


def test_the_mcp_tool_returns_text_and_image_without_output_schema(tmp_path):
    server = create_server(tmp_path)

    async def run():
        loaded = await server.call_tool("load_lens", {"sample": "CookeTriplet"})
        handle = loaded.structured_content["handle"]
        before = _tree(tmp_path)
        result = await server.call_tool("render_layout", {"handle": handle})
        # a refusal must reach the client as a ToolError carrying
        # its [code] message (the protocol path turns that class into an
        # is_error CallToolResult; see tests/mcp/test_session.py). Registered
        # without _as_tool, the ValueError escapes _layout_tool and the SDK
        # raises UnexpectedToolError, whose text is only
        # "Error executing tool render_layout" — no [code], no message.
        with pytest.raises(ToolError) as refused:
            await server.call_tool("render_layout", {"handle": "nope"})
        tools = await server.list_tools()
        return result, refused.value, tools, before

    result, refusal, tools, before = asyncio.run(run())
    assert result.is_error is False, result.content
    assert not isinstance(refusal, UnexpectedToolError)  # a refusal, not a crash
    assert "[unknown_handle]" in str(refusal)
    assert "Unknown handle 'nope'." in str(refusal)
    assert [c.type for c in result.content] == ["text", "image"]
    summary = json.loads(result.content[0].text, parse_constant=_no_constant)
    assert set(summary) == SUMMARY_KEYS
    image = result.content[1]
    assert image.mime_type == "image/png"
    # the image content is the whole picture — it decodes to a PNG whose
    # sha256 is the one the summary reports, and no file stands behind it.
    picture = base64.b64decode(image.data)
    assert picture[:8] == b"\x89PNG\r\n\x1a\n"
    assert summary["png_sha256"] == hashlib.sha256(picture).hexdigest()
    assert _tree(tmp_path) == before
    assert not (tmp_path / "_layout").exists()
    (tool,) = [t for t in tools if t.name == "render_layout"]
    assert tool.output_schema is None
    note = tool.annotations
    assert (
        note.read_only_hint,
        note.destructive_hint,
        note.idempotent_hint,
        note.open_world_hint,
    ) == (True, False, True, False)
    assert tool.description == inspect.getdoc(DesignSession.render_layout)
    assert "Next:" not in tool.description


def test_the_instructions_carry_the_picture_paragraph(tmp_path):
    text = create_server(tmp_path).instructions
    paragraph = (
        "Pictures: render_layout draws the lens with labelled surfaces and "
        "returns a JSON summary and the picture; read numbers from "
        "describe_lens, not from the picture. A picture stays in the "
        "conversation and costs context: use a smaller max_size for a quick "
        "look."
    )
    assert " ".join(paragraph.split()) in " ".join(text.split())
    assert text.index("Assessment:") < text.index("Pictures: render_layout")
    assert text.index("Pictures: render_layout") < text.index("Files:")
    assert "render_failed" in text


def test_the_write_guard_catches_open_and_the_folder_calls(tmp_path, monkeypatch):
    """The control of :func:`_no_disk_writes`: writing raises, reading works."""
    kept = tmp_path / "kept.txt"
    kept.write_text("x")
    asked = _no_disk_writes(monkeypatch)
    for mode in ("w", "wb", "a", "x", "r+"):
        with pytest.raises(AssertionError), open(kept, mode):
            pass
    with pytest.raises(AssertionError), open(tmp_path / "new.txt", mode="w"):
        pass
    with pytest.raises(AssertionError):
        os.mkdir(tmp_path / "one")
    with pytest.raises(AssertionError):
        os.makedirs(tmp_path / "two" / "three")
    with open(kept) as handle:
        assert handle.read() == "x"
    with open(kept, mode="rb") as handle:
        assert handle.read() == b"x"
    assert asked == ["open"] * 6 + ["os.mkdir", "os.makedirs"]
    assert [p.name for p in tmp_path.iterdir()] == ["kept.txt"]


# --- a far finite object is left outside the picture --------------------------


def _near_gauss(session, distance, fields=(0.0, 0.12, 0.2)):
    """DoubleGauss with its object ``distance`` mm in front, refocused.

    ``fields`` are object heights as shares of ``distance``. Returns the handle.
    """
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    lens = session._get(handle)
    with numpy_backend():
        waves = [float(w.value) for w in lens.wavelengths]
        lens.updater.set_thickness(distance, 0)
        pupil = float(lens.paraxial.EPD())
    session.set_system(
        handle,
        aperture_type="EPD",
        aperture_value=min(pupil, 20.0),
        field_type="object_height",
        fields=[share * distance for share in fields],
        wavelengths=waves,
        primary_index=len(waves) // 2,
    )
    with numpy_backend():
        last = lens.surfaces.num_surfaces - 1
        y, u = lens.paraxial.marginal_ray()
        back = -float(be.to_numpy(y[last - 1])[0] / be.to_numpy(u[last - 1])[0])
        lens.updater.set_thickness(back, last - 1)
    return handle


def _near_singlet(
    distance=500.0,
    gaps=(4.0, 10.0),
    epd=5.0,
    radius=60.0,
    fields=((0.0, 0.0), (3.0, 0.0)),
    object_surface=None,
):
    """A singlet with an object ``distance`` mm in front; fields are (y, x)."""
    with numpy_backend():
        lens = Optic()
        kwargs = {"radius": be.inf, **(object_surface or {})}
        lens.surfaces.add(index=0, thickness=distance, **kwargs)
        lens.surfaces.add(
            index=1, radius=radius, thickness=gaps[0], material=("SK16", "hikari")
        )
        lens.surfaces.add(index=2, radius=-radius, thickness=gaps[1], is_stop=True)
        lens.surfaces.add(index=3)
        lens.set_aperture("EPD", epd)
        lens.fields.set_type("object_height")
        for y, x in fields:
            lens.fields.add(y=y, x=x)
        lens.wavelengths.add(value=0.55, is_primary=True)
    return lens


def _watch(monkeypatch):
    """Record the draw's keywords and ray lines, and the axes as saved."""
    seen = {"draw": [], "lines": [], "xlim": [], "ylim": [], "texts": []}
    real_draw, real_save = Optic.draw, Figure.savefig

    def draw(self, *args, **kwargs):
        seen["draw"].append(kwargs)
        out = real_draw(self, *args, **kwargs)
        seen["lines"].append([line.get_xydata().copy() for line in kwargs["ax"].lines])
        return out

    def save(fig, *args, **kwargs):
        seen["xlim"].append(fig.axes[0].get_xlim())
        seen["ylim"].append(fig.axes[0].get_ylim())
        seen["texts"].append(" ".join(t.get_text() for t in fig.texts))
        return real_save(fig, *args, **kwargs)

    monkeypatch.setattr(Optic, "draw", draw)
    monkeypatch.setattr(Figure, "savefig", save)
    return seen


def _shown(lens, **options):
    return render_layout_png(lens, LayoutOptions(**options))


def _codes_of(disclosures):
    return [row["code"] for row in disclosures]


def _extent(labels):
    """Smallest and largest vertex z, their distance, and the largest top."""
    z = [row["z_mm"] for row in labels]
    top = max(row["y_top_mm"] for row in labels)
    return min(z), max(z), max(z) - min(z), top


def _cut_fill(labels):
    """The fill of the cut picture, by hand from the labels (IMG is last)."""
    lo, hi, span, top = _extent(labels)
    s = min(1080.0 / (hi - (lo - 0.3 * span)), 720.0 / (2.0 * top))
    z = [row["z_mm"] for row in labels[:-1]]
    y = max(row["y_top_mm"] for row in labels[:-1])
    return max(s * (max(z) - min(z)) / 1080.0, s * 2.0 * y / 720.0)


def test_a_far_object_is_left_outside_the_picture(session, monkeypatch):
    handle = _near_gauss(
        session, 500.0, fields=(0.0, 0.03, 0.06, 0.09, 0.12, 0.16, 0.2)
    )
    seen = _watch(monkeypatch)
    summary, _ = session.render_layout(handle)
    lo, hi, span, top = _extent(summary["labels"])
    assert seen["draw"][0]["xlim"] == (lo - 0.3 * span, hi + 0.15 * span)
    assert seen["draw"][0]["ylim"] == (-1.15 * top, 1.15 * top)
    assert summary["disclosures"][0] == {
        "code": "object_side_cut",
        "text": (
            "The object, 500 mm in front of surface 1, is outside the picture; "
            "its rays are cut at the edge."
        ),
    }
    assert _codes_of(summary["disclosures"])[1] == "fields_subset"
    assert summary["fill"] == pytest.approx(_cut_fill(summary["labels"]), abs=1e-12)
    assert seen["xlim"][0][0] > -500.0


@pytest.mark.parametrize(("ratio", "cut"), [(1.499999, False), (1.5, True), (1.500001, True)])
def test_the_cut_needs_one_and_a_half_times_the_size(monkeypatch, ratio, cut):
    lens = _near_singlet()
    real = layout._compute_fill

    def scripted(rebuilt, tops, z_object, h_object):
        if h_object != 0.0:
            return real(rebuilt, tops, z_object, h_object)
        return 0.25 if z_object == -500.0 else 0.25 * ratio

    monkeypatch.setattr(layout, "_compute_fill", scripted)
    picture = _shown(lens)
    assert ("object_side_cut" in _codes_of(picture.disclosures)) is cut


def _tilted(surface, name, value):
    lens = _near_singlet()
    setattr(lens.surfaces[surface].geometry.cs, name, be.array(value))
    return lens


_NOT_CUT = {
    "infinite": lambda s: _near_singlet(distance=be.inf, fields=((0.0, 0.0),)),
    "near": lambda s: s._get(_near_gauss(s, 100.0)),
    "far-virtual": lambda s: _near_singlet(distance=-500.0),
    "curved-object": lambda s: _near_singlet(object_surface={"radius": -2000.0}),
    "aspheric-object": lambda s: _near_singlet(
        object_surface={"surface_type": "even_asphere", "coefficients": [1e-6]}
    ),
    "tilted-object": lambda s: _tilted(0, "rx", 0.01),
    "tilted-surface": lambda s: _tilted(2, "rx", 0.05),
    "decentred-surface": lambda s: _tilted(2, "y", 0.5),
    "field-in-x": lambda s: _near_singlet(fields=((0.0, 0.0), (3.0, 1.0))),
    "limited-by-height": lambda s: _near_singlet(
        distance=20.0, gaps=(0.5, 0.5), epd=30.0, radius=200.0
    ),
}


@pytest.mark.parametrize("case", _NOT_CUT)
def test_no_cut_outside_the_plain_case(session, monkeypatch, case):
    lens = _NOT_CUT[case](session)
    if case == "infinite":
        with numpy_backend():
            lens.fields.set_type("angle")
    seen = _watch(monkeypatch)
    picture = _shown(lens)
    assert not {"xlim", "ylim"} & set(seen["draw"][0])
    assert "object_side_cut" not in _codes_of(picture.disclosures)


def test_no_cut_when_every_ray_is_on_the_axis(monkeypatch):
    lens = _near_singlet(fields=())
    with numpy_backend():
        lens.fields.add(y=0.0, vy=1.0)
    seen = _watch(monkeypatch)
    picture = _shown(lens, num_rays=1)
    assert all(row["y_top_mm"] == 0.0 for row in picture.labels)
    assert not {"xlim", "ylim"} & set(seen["draw"][0])
    assert "object_side_cut" not in _codes_of(picture.disclosures)


@pytest.mark.parametrize(
    "fault",
    [
        "nan-vertex",
        "nan-top",
        "nan-object-z",
        "nan-object-height",
        "nan-tilt",
        "nan-field-x",
        "no-optics-size",
        "no-length",
        "three-surfaces",
    ],
)
def test_no_cut_on_inputs_that_cannot_be_judged(fault):
    lens = _near_singlet(gaps=(0.0, 10.0) if fault == "no-optics-size" else (4.0, 10.0))
    tops = {1: 2.0, 2: 2.0, 3: 1.0}
    h0 = 3.0

    def decide():
        fill = _compute_fill(lens, tops, -500.0, h0)
        return _object_side_cut(lens, tops, fill)

    with numpy_backend():
        if fault != "no-optics-size":
            assert decide() is not None  # the control: this lens is cut
        if fault == "nan-vertex":
            lens.surfaces[2].geometry.cs.z = be.array(math.nan)
        elif fault == "nan-top":
            tops[2] = math.nan
        elif fault == "nan-object-z":
            lens.surfaces[0].geometry.cs.z = be.array(math.nan)
        elif fault == "nan-object-height":
            h0 = math.nan
        elif fault == "nan-tilt":
            lens.surfaces[2].geometry.cs.rx = be.array(math.nan)
        elif fault == "nan-field-x":
            lens.fields.fields[1].x = math.nan
        elif fault == "no-optics-size":
            tops.update({1: 0.0, 2: 0.0})
        elif fault == "no-length":
            for k in (2, 3):
                lens.surfaces[k].geometry.cs.z = be.array(0.0)
        else:
            lens = Optic()
            lens.surfaces.add(index=0, radius=be.inf, thickness=500.0)
            lens.surfaces.add(index=1, radius=50.0, thickness=20.0, is_stop=True)
            lens.surfaces.add(index=2)
        assert decide() is None


def test_a_tall_object_alone_makes_no_cut(monkeypatch):
    lens = _near_singlet(distance=20.0, fields=((0.0, 0.0), (150.0, 0.0)))
    seen = _watch(monkeypatch)
    picture = _shown(lens)
    lo, hi, span, top = _extent(picture.labels)
    y = max(row["y_top_mm"] for row in picture.labels[:-1])

    def fill_of(z_span, y_span):
        s = min(1080.0 / z_span, 720.0 / y_span)
        return max(s * 4.0 / 1080.0, s * 2.0 * y / 720.0)

    today = fill_of(hi + 20.0, 300.0)  # the object, 150 mm high
    whole = fill_of(hi + 20.0, 2.0 * top)
    cut = fill_of(1.3 * span, 2.0 * top)
    assert 1.5 * today <= cut < 1.5 * whole
    assert not {"xlim", "ylim"} & set(seen["draw"][0])
    assert "object_side_cut" not in _codes_of(picture.disclosures)
    assert picture.fill == pytest.approx(today, abs=1e-12)


def _reverse_telephoto():
    """A 13-surface sample with its object 500 mm in front."""
    with numpy_backend():
        lens = samples.ReverseTelephoto()
        lens.updater.set_thickness(500.0, 0)
        lens.set_aperture("EPD", min(float(lens.paraxial.EPD()), 20.0))
        heights = [4.0 * float(f.y) for f in lens.fields]
        lens.fields.set_type("object_height")
        for field, height in zip(lens.fields.fields, heights, strict=True):
            field.y = height
    return lens


def test_the_cut_brings_the_labels_back_into_the_picture(monkeypatch):
    lens = _reverse_telephoto()
    assert lens.surfaces.num_surfaces >= 10
    assert "labels_in_footer" not in _codes_of(_shown(lens).disclosures)
    monkeypatch.setattr(layout, "_object_side_cut", lambda *a: None)
    assert "labels_in_footer" in _codes_of(_shown(lens).disclosures)


def test_a_cut_lens_with_a_long_image_side_is_still_small():
    picture = _shown(_near_singlet(distance=3000.0, gaps=(4.0, 2000.0)))
    fill = _cut_fill(picture.labels)
    assert picture.fill == pytest.approx(fill, abs=1e-12)
    codes = _codes_of(picture.disclosures)
    assert codes[:2] == ["object_side_cut", "lens_small"]
    assert picture.disclosures[1]["text"] == (
        f"The lens fills {100 * picture.fill:.1f}% of the drawing, "
        "so it is drawn small next to its object or image."
    )


def test_the_cut_takes_the_outermost_vertices_of_folded_mirrors(monkeypatch):
    with numpy_backend():
        lens = Optic()
        lens.surfaces.add(index=0, radius=be.inf, thickness=1000.0)
        lens.surfaces.add(index=1, radius=be.inf, thickness=100.0, is_stop=True)
        lens.surfaces.add(index=2, radius=-400.0, thickness=-130.0, material="mirror")
        lens.surfaces.add(index=3, radius=be.inf, thickness=80.0, material="mirror")
        lens.surfaces.add(index=4)
        lens.set_aperture("EPD", 10.0)
        lens.fields.set_type("object_height")
        lens.fields.add(y=0.0)
        lens.wavelengths.add(value=0.55, is_primary=True)
    seen = _watch(monkeypatch)
    picture = _shown(lens)
    z = [row["z_mm"] for row in picture.labels]
    assert z == pytest.approx([0.0, 100.0, -30.0, 50.0])
    assert seen["draw"][0]["xlim"] == pytest.approx((-30.0 - 39.0, 100.0 + 19.5))
    assert picture.disclosures[0]["text"].startswith(
        "The object, 1000 mm in front of surface 1,"
    )


def test_the_rays_of_a_cut_picture_keep_their_angles(monkeypatch):
    lens = _near_singlet()
    seen = _watch(monkeypatch)
    assert _codes_of(_shown(lens).disclosures) == ["object_side_cut"]
    monkeypatch.setattr(layout, "_object_side_cut", lambda *a: None)
    assert "object_side_cut" not in _codes_of(_shown(lens).disclosures)
    cut, whole = seen["lines"]
    assert len(cut) == len(whole)
    for one, other in zip(cut, whole, strict=True):
        assert one.tolist() == other.tolist()
    assert any(line[0][0] == -500.0 for line in cut)


def test_each_position_of_a_zoom_says_its_own_object_distance(session):
    session._lenses["zoom"] = _near_singlet(distance=300.0)
    # set_zoom takes no gap of surface 0, so the table is put in place directly.
    session._zooms["zoom"] = Zoom(("wide", "tele"), (0,), ({0: 12000.0},))
    for index, distance in enumerate((300, 12000)):
        summary, _ = session.render_layout("zoom", position=index)
        assert summary["disclosures"][0]["text"].startswith(
            f"The object, {distance} mm in front of surface 1,"
        )


def test_the_labels_widen_a_cut_picture_only_so_far(monkeypatch):
    with numpy_backend():
        lens = Optic()
        lens.surfaces.add(index=0, radius=be.inf, thickness=10000.0)
        for k in range(1, 11):
            lens.surfaces.add(
                index=k,
                radius=be.inf,
                thickness=0.1,
                material=("SK16", "hikari") if k % 2 else "air",
                is_stop=k == 5,
            )
        lens.surfaces.add(index=11)
        lens.set_aperture("EPD", 40.0)
        lens.fields.set_type("object_height")
        lens.fields.add(y=0.0)
        lens.wavelengths.add(value=0.55, is_primary=True)
    seen = _watch(monkeypatch)
    picture = _shown(lens, max_size=600)
    lo, _, span, _ = _extent(picture.labels)
    assert _codes_of(picture.disclosures)[0] == "object_side_cut"
    assert seen["xlim"][0][0] == pytest.approx(lo - 0.65 * span, abs=1e-9)
    assert "labels listed: S1," in " ".join(seen["texts"][0].split())
