"""The layout picture at the function level.

The picture function is tested without a session or a file: the bytes, the
digests, the label placement guarantees, the disclosures, the public ray
count and the figure hygiene rules (no interactive figure manager, the
figure is cleared even when the draw raises). A later section tests the fill
fraction, its guards, and the ``lens_small`` disclosure.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import struct

import matplotlib
import pytest
from cycler import cycler
from matplotlib.figure import Figure
from optiland.geometries import StandardGeometry
from optiland.optic import Optic
from optiland.physical_apertures import (
    RadialAperture,
    RectangularAperture,
)
from optiland.samples.objectives import CookeTriplet, DoubleGauss
from optiland.samples.telescopes import HubbleTelescope

import optiland.backend as be
from optivibe_optiland._compat import json_safe
from optivibe_optiland.design import layout
from optivibe_optiland.design.layout import (
    FILL_TRIGGER,
    LayoutOptions,
    LayoutPicture,
    _compute_fill,
    lens_digest,
    render_layout_png,
)
from optivibe_optiland.design.result import numpy_backend

pytestmark = pytest.mark.usefixtures("numpy_entry")


def _render(lens, **options):
    return render_layout_png(lens, LayoutOptions(**options))


def _codes(pic):
    return [d["code"] for d in pic.disclosures]


class _GratingOnStandard(StandardGeometry):
    """A grating geometry subclassing an allowed class.

    Optiland's own grating classes extend ``BaseGeometry`` directly, so they
    are also disclosed by an ``isinstance`` allow-list check; only a grating
    that IS-A ``StandardGeometry`` kills the isinstance mutation of the
    exact-type allow-list. Geometry subclasses auto-register by name, so
    this class survives the ``to_dict``/``from_dict`` rebuild.
    """


def _singlet(
    dy=0.0,
    dx=0.0,
    rx=0.0,
    ry=0.0,
    rz=0.0,
    fields=(0.0, 14.0),
    field_x=0.0,
    epd=10.0,
    stop_aperture=None,
    object_distance=be.inf,
):
    """A two-surface singlet with an internal stop; knobs for the disclosures.

    ``object_distance`` must be set at ``add`` time: the object surface's
    ``is_infinite`` reads its coordinate-system z, fixed to ``-thickness``
    when the surface is created (coordinate_system_factory.py).
    """
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=object_distance)
    lens.surfaces.add(
        index=1,
        radius=60.0,
        thickness=4.0,
        material=("SK16", "hikari"),
        dy=dy,
        dx=dx,
        rx=rx,
        ry=ry,
        rz=rz,
    )
    kwargs = {"index": 2, "radius": -60.0, "thickness": 10.0, "is_stop": True}
    if stop_aperture is not None:
        kwargs["aperture"] = stop_aperture
    lens.surfaces.add(**kwargs)
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=epd)
    lens.fields.set_type(field_type="angle")
    for y in fields:
        lens.fields.add(y=y, x=field_x)
    lens.wavelengths.add(value=0.55, is_primary=True)
    return lens


def _toroidal_lens():
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        surface_type="toroidal",
        radius_x=100.0,
        radius_y=60.0,
        thickness=4.0,
        material=("SK16", "hikari"),
    )
    lens.surfaces.add(index=2, radius=-60.0, thickness=10.0, is_stop=True)
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=8)
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)
    lens.fields.add(y=10)
    lens.wavelengths.add(value=0.55, is_primary=True)
    return lens


def _thin_plates():
    """A 40-surface lens of 19 plane-parallel plates 1 um thick."""
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    for k in range(1, 39):
        kwargs = {"index": k, "radius": be.inf, "thickness": 0.001}
        if k % 2 == 1:
            kwargs["material"] = ("SK16", "hikari")
        if k == 20:
            kwargs["is_stop"] = True
        lens.surfaces.add(**kwargs)
    lens.surfaces.add(index=39, thickness=5.0)
    lens.set_aperture(aperture_type="EPD", value=10)
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0)
    lens.wavelengths.add(value=0.55, is_primary=True)
    return lens


def _snapshot_at_savefig(monkeypatch):
    """Capture the figure's texts and extents at the moment of saving."""
    captured = {}
    real = Figure.savefig

    def spy(self, *args, **kwargs):
        renderer = self.canvas.get_renderer()
        snaps = []
        for ax in self.axes:
            inv = ax.transData.inverted()
            for artist in ax.texts:
                bbox = artist.get_window_extent(renderer=renderer)
                (dx0, dy0), (dx1, dy1) = inv.transform(
                    [[bbox.x0, bbox.y0], [bbox.x1, bbox.y1]]
                )
                snaps.append(
                    {
                        "text": artist.get_text(),
                        "px": bbox,
                        "data": (dx0, dy0, dx1, dy1),
                        # Anchor pixel measured NOW, before fig.clear().
                        "anchor_px": tuple(
                            float(v) for v in ax.transData.transform(artist.get_position())
                        ),
                    }
                )
            captured["ax"] = ax
            captured["axbox"] = ax.get_window_extent(renderer=renderer)
            trans = ax.transData
            snaps_px = []
            for artist in ax.lines:
                xs = [float(v) for v in artist.get_xdata()]
                ys = [float(v) for v in artist.get_ydata()]
                entry = {"x": xs, "y": ys, "color": artist.get_color()}
                if xs:
                    # Pixels measured NOW: fig.clear() invalidates the axes
                    # transforms once the render returns.
                    entry["p0"] = tuple(
                        float(v) for v in trans.transform((xs[0], ys[0]))
                    )
                    entry["p1"] = tuple(
                        float(v) for v in trans.transform((xs[-1], ys[-1]))
                    )
                snaps_px.append(entry)
            captured["lines"] = snaps_px
            axis_texts = [ax.xaxis.get_label(), *ax.get_xticklabels()]
            captured["x_axis_boxes"] = [
                (t.get_text(), t.get_window_extent(renderer=renderer))
                for t in axis_texts
                if t.get_visible() and t.get_text()
            ]
        captured["fig"] = self
        captured["texts"] = snaps
        captured["fig_texts"] = [t.get_text() for t in self.texts]
        captured["fig_boxes"] = [
            t.get_window_extent(renderer=renderer) for t in self.texts
        ]
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", spy)
    return captured


def _assert_footer_below_x_axis_label(captured):
    """The single footer line is inside the figure, below all x-axis text."""
    boxes = captured["fig_boxes"]
    assert boxes, "expected a footer line"
    assert len(boxes) == 1
    fb = boxes[0]
    bbox = captured["fig"].bbox
    assert fb.x0 >= bbox.x0 and fb.x1 <= bbox.x1
    assert fb.y0 >= bbox.y0 and fb.y1 <= bbox.y1
    axis_boxes = captured["x_axis_boxes"]
    assert any(name == "Z [mm]" for name, _ in axis_boxes)
    for _name, bb in axis_boxes:
        assert fb.y1 < bb.y0, _name


def _leader_lines(captured):
    """The leader artists: two-point, vertical, drawn in the leader colour."""
    return [
        ln for ln in captured["lines"] if ln["color"] == "#666666" and len(ln["x"]) == 2
    ]


# --- bytes, digests, determinism ------------------------------------------


def test_png_sha256_is_the_hash_of_the_png_and_repeatable():
    lens = CookeTriplet()
    pic = _render(lens)
    assert isinstance(pic, LayoutPicture)
    assert pic.png[:8] == b"\x89PNG\r\n\x1a\n"
    assert pic.png_sha256 == hashlib.sha256(pic.png).hexdigest()
    again = _render(lens)
    assert again.png_sha256 == pic.png_sha256  # mutation: hash the JSON instead
    assert pic.width_px == 1100 and pic.height_px == 440
    assert isinstance(pic.width_px, int) and isinstance(pic.height_px, int)
    assert isinstance(pic.rays_blocked, int)
    assert isinstance(pic.stop_surface, int) and isinstance(pic.image_surface, int)


def test_num_rays_changes_the_png_not_the_lens_digest():
    lens = CookeTriplet()
    before = lens_digest(lens)
    three = _render(lens, num_rays=3)
    seven = _render(lens, num_rays=7)
    assert three.png_sha256 != seven.png_sha256  # mutation: hash the lens bytes
    assert lens_digest(lens) == before


def test_lens_digest_is_sha256_of_the_canonical_json():
    lens = CookeTriplet()
    payload = json.dumps(
        json_safe(lens.to_dict()),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    assert lens_digest(lens) == hashlib.sha256(payload.encode("utf-8")).hexdigest()
    other = CookeTriplet()
    other.surfaces[3].thickness = 2.0
    assert lens_digest(other) != lens_digest(lens)


def test_layout_option_defaults_and_freeze():
    options = LayoutOptions()
    assert options.fields is None
    assert options.wavelengths is None
    assert options.num_rays == 5
    assert options.max_size == 1100
    with pytest.raises(dataclasses.FrozenInstanceError):
        options.num_rays = 4
    pic = _render(_singlet())
    with pytest.raises(dataclasses.FrozenInstanceError):
        pic.rays_blocked = 0


def test_non_default_max_size_sets_the_canvas():
    # Mutations: dpi hardcoded at 110, or width/height hardcoded.
    pic = _render(CookeTriplet(), max_size=800)
    assert pic.width_px == 800
    assert pic.height_px == 320
    # the PNG itself, not just the reported size (the
    # IHDR chunk carries the real pixel dimensions).
    assert struct.unpack(">II", pic.png[16:24]) == (800, 320)
    assert _render(CookeTriplet(), max_size=600).width_px == 600


# --- label guarantees on Cooke and a cemented dense lens -------------------


@pytest.mark.parametrize("factory", [CookeTriplet, DoubleGauss], ids=["cooke", "gauss"])
def test_labels_are_above_the_glass_and_never_overlap(monkeypatch, factory):
    captured = _snapshot_at_savefig(monkeypatch)
    lens = factory()
    pic = _render(lens)
    # The Optiland viewer keeps its own invisible artists on the axes (a
    # tooltip annotation, interaction.py, and two empty strings); compare
    # only the artists whose text is one of the label names.
    names = {r["text"] for r in pic.labels}
    texts = [t for t in captured["texts"] if t["text"] in names]
    assert len(texts) == len(pic.labels)  # one text per label, IMG included
    assert {t["text"] for t in texts} == names

    by_text = {r["text"]: r for r in pic.labels}
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = texts[i]["px"], texts[j]["px"]
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            assert not (ox > 0.75 and oy > 0.75), (texts[i]["text"], texts[j]["text"])

    bbox = captured["fig"].bbox
    for t in texts:
        bb = t["px"]
        assert bb.x0 >= bbox.x0 - 0.75 and bb.x1 <= bbox.x1 + 0.75
        assert bb.y0 >= bbox.y0 - 0.75 and bb.y1 <= bbox.y1 + 0.75
        # mutation: one row at y=0 / vertex placement -> bottom inside glass
        assert t["data"][1] > by_text[t["text"]]["y_top_mm"]

    # labels sit INSIDE the axes (not floating above the
    # frame), above the highest anchor, centred on z_mm, and each has a
    # leader line from its bottom down to its surface's top point.
    axbox = captured["axbox"]
    max_top = max(r["y_top_mm"] for r in pic.labels)
    for t in texts:
        bb = t["px"]
        assert bb.x0 >= axbox.x0 - 0.75 and bb.x1 <= axbox.x1 + 0.75
        assert bb.y0 >= axbox.y0 - 0.75 and bb.y1 <= axbox.y1 + 0.75
        # mutation: rows below the highest anchor -> inside the ray bundle
        assert t["data"][1] > max_top
        rec = by_text[t["text"]]
        # mutation: labels at arbitrary x unrelated to z_mm
        z_px = t["anchor_px"][0]
        assert bb.x0 < z_px < bb.x1
        # mutation: deleting every leader line
        leaders = [
            ln
            for ln in _leader_lines(captured)
            if ln["x"][0] == ln["x"][1] == rec["z_mm"]
            and ln["y"][0] == rec["y_top_mm"]
        ]
        assert leaders, t["text"]
        # the leader ends at the label's bottom (renderer extents)
        assert abs(leaders[0]["p1"][1] - bb.y0) <= 1.5
        assert abs(z_px - 0.5 * (bb.x0 + bb.x1)) <= 1.5
        # the label hangs over its own surface's z_mm,
        # not merely over its own position (mutation: draw every text at
        # z_mm + 2.0 while every leader stays at z_mm).
        assert abs(z_px - leaders[0]["p1"][0]) <= 0.5
    # mutation: more than 6 rows on the axes
    row_tops = {round(ln["y"][1], 12) for ln in _leader_lines(captured)}
    assert 0 < len(row_tops) <= 6
    # the footer is inside the figure and below the
    # x-axis tick labels and "Z [mm]".
    _assert_footer_below_x_axis_label(captured)

    # label texts: S1..S(N-2) with the stop marked, IMG last
    names = [r["text"] for r in pic.labels]
    assert names[-1] == "IMG"
    assert pic.labels[-1]["surface"] == pic.image_surface
    stop_text = next(t for t in names if t.endswith("STOP"))
    assert stop_text == f"S{pic.stop_surface} STOP"
    plain = [t for t in names if not t.endswith("STOP") and t != "IMG"]
    assert plain == [f"S{k}" for k in range(1, pic.image_surface) if k != pic.stop_surface]


# --- a torch-built lens renders like NumPy --------------------------------


@pytest.fixture(scope="module")
def numpy_cooke_sha():
    with numpy_backend():
        return _render(CookeTriplet()).png_sha256


def test_lens_built_on_any_backend_matches_numpy_and_backend_is_restored(
    set_test_backend, numpy_cooke_sha
):
    started = be.get_backend()
    lens = CookeTriplet()  # built on the caller's backend
    pic = _render(lens)
    assert pic.png_sha256 == numpy_cooke_sha  # mutation: skip the rebuild
    assert be.get_backend() == started


def test_torch_built_lens_really_runs_and_torch_stays_set(numpy_cooke_sha):
    # The module-wide numpy_entry fixture puts every test on NumPy first, so
    # the parametrized test above could mask a torch run; this test forces
    # the torch case and asserts the caller is STILL on torch after the
    # render (mutation: the rebuild forgets to restore the caller backend).
    if "torch" not in be.list_available_backends():
        pytest.skip("torch is not installed in this environment")
    be.set_backend("torch")
    be.set_device("cpu")
    be.grad_mode.enable()
    be.set_precision("float64")
    try:
        lens = CookeTriplet()  # built on torch
        pic = _render(lens)
        assert be.get_backend() == "torch"
        assert pic.png_sha256 == numpy_cooke_sha
    finally:
        be.set_backend("numpy")


# --- a draw error propagates after Figure.clear ----------------------------


def test_draw_error_propagates_after_the_figure_is_cleared(monkeypatch):
    seen = {}
    clears = []
    real_clear = Figure.clear

    def clear_spy(self):
        clears.append(self)
        real_clear(self)

    def boom(self, *args, **kwargs):
        seen["ax"] = kwargs["ax"]
        seen["clears_before"] = len(clears)  # Figure.__init__ clears once itself
        kwargs["ax"].plot([0, 1], [0, 0])
        raise RuntimeError("forced draw failure")

    monkeypatch.setattr(Figure, "clear", clear_spy)
    monkeypatch.setattr(Optic, "draw", boom)
    with pytest.raises(RuntimeError, match="forced draw failure"):
        _render(CookeTriplet())  # mutation: no finally -> clear never called
    figure = seen["ax"].figure
    cleared_after_draw = [f for f in clears[seen["clears_before"] :] if f is figure]
    assert len(cleared_after_draw) == 1  # exactly the finally's clear
    assert figure.axes == []


def test_rcparams_and_backend_survive_render_and_draw_error(
    set_test_backend, monkeypatch
):
    # rcParams must be restored after a render and
    # after a draw error, and the caller's backend too (mutation: restore
    # only on the non-exception path; clobber rcParams without restoring).
    started = be.get_backend()
    snapshot = dict(matplotlib.rcParams)
    _render(CookeTriplet())
    assert dict(matplotlib.rcParams) == snapshot
    assert be.get_backend() == started

    def boom(self, *args, **kwargs):
        raise RuntimeError("forced draw failure")

    monkeypatch.setattr(Optic, "draw", boom)
    with pytest.raises(RuntimeError, match="forced draw failure"):
        _render(CookeTriplet())
    assert dict(matplotlib.rcParams) == snapshot
    assert be.get_backend() == started


# --- no interactive figure manager; dark caller rc unaffected --------------


def test_render_never_touches_the_figure_manager_and_dark_rc_gives_same_digest(
    monkeypatch,
):
    import matplotlib.pyplot as plt

    def forbidden(*args, **kwargs):
        raise AssertionError("the figure manager must not be used")

    for name in ("figure", "subplots", "gcf", "gca"):
        monkeypatch.setattr(plt, name, forbidden)

    lens = CookeTriplet()
    plain = _render(lens)
    dark = {
        "figure.facecolor": "#101014",
        "axes.facecolor": "#18181f",
        "axes.edgecolor": "#f0f0f0",
        "axes.labelcolor": "#f0f0f0",
        "text.color": "#f5f5f5",
        "xtick.color": "#d0d0d0",
        "ytick.color": "#d0d0d0",
        "grid.color": "#3a3a3a",
        "lines.linewidth": 3.0,
        "font.family": "serif",
        "font.size": 13,
        "axes.prop_cycle": cycler(color=["#ff0044", "#00ff88"]),
    }
    with matplotlib.rc_context(dark):
        dark_pic = _render(lens)
    assert dark_pic.png_sha256 == plain.png_sha256  # mutation: inherit rcParams


def test_render_never_switches_the_backend_by_name(monkeypatch):
    # the picture function must not select a backend.
    def forbidden(*args, **kwargs):
        raise AssertionError("the Matplotlib backend must not be switched")

    monkeypatch.setattr(matplotlib, "use", forbidden)
    _render(CookeTriplet())


# --- disclosures -------------------------------------------------------------


def test_cooke_discloses_exactly_object_not_drawn():
    pic = _render(CookeTriplet())
    assert _codes(pic) == ["object_not_drawn"]
    assert pic.rays_blocked == 0
    assert pic.stop_surface == 4
    assert pic.image_surface == 7


def test_decentered_surface_and_field_x_disclose_off_axis_geometry():
    decentered = _render(_singlet(dy=0.5))
    assert "off_axis_geometry" in _codes(decentered)
    tilted = _render(_singlet(fields=(14.0,), field_x=0.3))
    assert "off_axis_geometry" in _codes(tilted)
    clean = _render(_singlet())
    assert "off_axis_geometry" not in _codes(clean)


def test_dx_and_tilted_surfaces_disclose_off_axis_geometry():
    # every checked coordinate needs its own case
    # (mutations: keep only cs.y in the check; drop cs.rx / cs.ry / cs.x /
    # cs.rz).
    assert "off_axis_geometry" in _codes(_render(_singlet(dx=0.5)))
    assert "off_axis_geometry" in _codes(_render(_singlet(rx=0.05)))
    assert "off_axis_geometry" in _codes(_render(_singlet(ry=0.05)))
    assert "off_axis_geometry" in _codes(_render(_singlet(rz=0.05)))


def test_finite_object_lens_has_no_object_not_drawn():
    # negative control — every other lens here has an
    # infinite object, so this kills a hardcoded object_not_drawn. The object
    # distance is set at add time (is_infinite reads the fixed cs.z).
    pic = _render(_singlet(object_distance=25.0))
    assert "object_not_drawn" not in _codes(pic)
    assert "object_not_drawn" in _codes(_render(_singlet()))


def test_disclosure_codes_appear_in_the_rendered_footer_text(monkeypatch):
    # the footer must actually print the codes.
    captured = _snapshot_at_savefig(monkeypatch)
    pic = _render(_thin_plates())
    flat = " ".join(" ".join(captured["fig_texts"]).split())
    assert pic.disclosures
    for disclosure in pic.disclosures:
        assert disclosure["code"] in flat, disclosure["code"]


@pytest.mark.parametrize(
    "factory", [CookeTriplet, HubbleTelescope, _thin_plates], ids=["cooke", "hubble", "plates"]
)
def test_footer_is_inside_the_figure_and_below_the_axis_label(monkeypatch, factory):
    # the footer never overlaps the x tick labels or Z [mm].
    captured = _snapshot_at_savefig(monkeypatch)
    _render(factory())
    _assert_footer_below_x_axis_label(captured)


def test_hubble_central_obscuration_discloses_blocked_rays():
    pic = _render(HubbleTelescope())
    assert pic.rays_blocked > 0
    assert "rays_blocked" in _codes(pic)
    assert "off_axis_geometry" not in _codes(pic)
    assert "fields_subset" not in _codes(pic)


# --- more disclosures, subsets and the untouched lens -----------------------


def test_toroidal_surface_is_disclosed():
    pic = _render(_toroidal_lens())
    assert "non_rotational_surface" in _codes(pic)
    assert "non_rotational_surface" not in _codes(_render(_singlet()))


def test_grating_subclassing_an_allowed_class_is_disclosed():
    # Mutation: allow-listing by
    # isinstance instead of the exact type. A grating geometry that IS-A
    # StandardGeometry must still be disclosed.
    lens = _singlet()
    surf = lens.surfaces[1]
    surf.geometry = _GratingOnStandard(surf.geometry.cs, surf.geometry.radius)
    pic = _render(lens)
    assert "non_rotational_surface" in _codes(pic)


def test_crowded_labels_fall_to_the_footer(monkeypatch):
    captured = _snapshot_at_savefig(monkeypatch)
    pic = _render(_thin_plates())
    assert "labels_in_footer" in _codes(pic)
    assert len(pic.labels) == 39  # surfaces 1..38 plus IMG
    assert any("labels listed:" in t for t in captured["fig_texts"])
    # the crowded picture keeps its guarantees — some
    # labels stay on the axes, at most 6 rows, no overlaps, inside the axes,
    # and the placed labels plus the footer list partition all 39.
    names = {r["text"] for r in pic.labels}
    texts = [t for t in captured["texts"] if t["text"] in names]
    assert texts  # mutation: dump every label into the footer
    axbox = captured["axbox"]
    for t in texts:
        bb = t["px"]
        assert bb.x0 >= axbox.x0 - 0.75 and bb.x1 <= axbox.x1 + 0.75
        assert bb.y0 >= axbox.y0 - 0.75 and bb.y1 <= axbox.y1 + 0.75
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = texts[i]["px"], texts[j]["px"]
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            assert not (ox > 0.75 and oy > 0.75), (texts[i]["text"], texts[j]["text"])
    row_tops = {round(ln["y"][1], 12) for ln in _leader_lines(captured)}
    assert 0 < len(row_tops) <= 6
    # one leader per placed text, and the texts alone
    # stand on at most 6 rows (mutations: leaders drawn only for a subset of
    # the texts, or every leader at one y while the texts sit on more rows).
    assert len(_leader_lines(captured)) == len(texts)
    text_rows = {round(t["anchor_px"][1], 1) for t in texts}
    assert 0 < len(text_rows) <= 6
    flat = " ".join(" ".join(captured["fig_texts"]).split())
    listed = {s.strip() for s in flat.split("labels listed:", 1)[1].split(",")}
    placed = {t["text"] for t in texts}
    assert placed.isdisjoint(listed)  # mutation: same label on axes and footer
    assert placed | listed == names  # mutation: a label lost from both
    _assert_footer_below_x_axis_label(captured)


def test_five_field_subset_is_round_linspace(monkeypatch):
    lens = _singlet(fields=(0, 1, 2, 3, 4, 5, 6, 7))
    calls = []
    real_trace = Optic.trace

    def spy(self, hx, hy, *args, **kwargs):
        calls.append((float(hx), float(hy)))
        return real_trace(self, hx, hy, *args, **kwargs)

    monkeypatch.setattr(Optic, "trace", spy)
    pic = _render(lens)
    assert "fields_subset" in _codes(pic)
    # The 5 fields drawn for fields="all" are those at
    # round(linspace(0, 7, 5)) = [0, 2, 4, 5, 7].
    coords = lens.fields.get_field_coords()
    expected = {(float(coords[i][0]), float(coords[i][1])) for i in (0, 2, 4, 5, 7)}
    assert set(calls) == expected
    five = _render(_singlet(fields=(0, 1, 2, 3, 4)))
    assert "fields_subset" not in _codes(five)


def test_selected_fields_and_wavelengths_change_the_picture():
    lens = CookeTriplet()
    everything = _render(lens)
    two_fields = _render(lens, fields=(0, 2))
    assert two_fields.png_sha256 != everything.png_sha256
    two_waves = _render(lens, wavelengths=(0, 2))
    assert two_waves.png_sha256 != everything.png_sha256


def test_session_lens_is_never_drawn_or_traced(set_test_backend, monkeypatch):
    lens = CookeTriplet()

    def forbidden(*args, **kwargs):
        raise AssertionError("the caller's lens must not be drawn or traced")

    monkeypatch.setattr(lens, "draw", forbidden)
    monkeypatch.setattr(lens, "trace", forbidden)
    before = lens_digest(lens)
    _render(lens)
    assert lens_digest(lens) == before


def test_declared_clear_semi_aperture_lifts_the_anchor():
    pic = _render(_singlet(epd=1.0, stop_aperture=8.0))
    stop_label = next(r for r in pic.labels if r["surface"] == 2)
    assert stop_label["y_top_mm"] == pytest.approx(4.0)  # aperture 8 -> r_max 4


def test_rectangular_aperture_lifts_the_anchor():
    # the anchor comes from the aperture's public extent,
    # not only from RadialAperture (mutation: ignore non-radial apertures).
    lens = _singlet(epd=1.0)
    lens.surfaces[1].aperture = RectangularAperture(-1.0, 1.0, -5.0, 5.0)
    pic = _render(lens)
    s1 = next(r for r in pic.labels if r["surface"] == 1)
    assert s1["y_top_mm"] == pytest.approx(5.0)


# --- fill and the lens_small disclosure -------------------------------------


def _far_object_lens():
    """A hand-built lens: a tall finite object, small pupil.

    Object 300 mm in front of a five-surface group (z 0..28) whose stop
    sits in the middle, image at z 87: z_span = 87 − (−300) = 387 and,
    with every traced optic height a few millimetres while the surface-0
    hits stand at the 150 mm object height, y_span = 2·150 = 300 — so
    z_span / y_span = 1.29 < 1.5, the whole extent is y-limited by ``h0``
    (without it the extent would be z-limited: 720 / (2·max tops) exceeds
    1080 / z_span), the optics are z-dominated (oz = 28 > 1.5·oy), and
    fill = (2/3)·oz / y_span ≈ 0.062 < 0.08. The test asserts every one
    of those conditions on the rendered data.
    """
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=300.0)
    lens.surfaces.add(
        index=1, radius=60.0, thickness=8.0, material=("SK16", "hikari")
    )
    lens.surfaces.add(index=2, radius=-60.0, thickness=8.0)
    lens.surfaces.add(index=3, radius=be.inf, thickness=6.0, is_stop=True)
    lens.surfaces.add(
        index=4, radius=60.0, thickness=6.0, material=("SK16", "hikari")
    )
    lens.surfaces.add(index=5, radius=-25.0, thickness=59.0)
    lens.surfaces.add(index=6)
    lens.set_aperture(aperture_type="EPD", value=0.6)
    lens.fields.set_type(field_type="object_height")
    lens.fields.add(y=0.0)
    lens.fields.add(y=150.0)
    lens.wavelengths.add(value=0.55, is_primary=True)
    return lens


def _keep_the_object_in_the_picture(monkeypatch):
    """Switch the object-side cut off: these tests are about the whole picture.

    Their lenses have a far finite object, which a picture now leaves out.
    """
    monkeypatch.setattr(layout, "_object_side_cut", lambda *args: None)


def test_fill_small_lens_discloses_lens_small_with_exact_text(monkeypatch):
    # The hand computation of the fill, the geometry
    # conditions on the rendered data, and the exact disclosure text.
    # Mutations: the 1100 x 440 figure box, dropping the disclosure,
    # rounding fill to 4 places, or omitting h0 all fail here.
    _keep_the_object_in_the_picture(monkeypatch)
    lens = _far_object_lens()
    pic = _render(lens)
    assert FILL_TRIGGER == 0.08
    assert [r["surface"] for r in pic.labels] == [1, 2, 3, 4, 5, 6]

    z = {r["surface"]: r["z_mm"] for r in pic.labels}
    y_top = {r["surface"]: r["y_top_mm"] for r in pic.labels}
    h0 = 150.0  # object_height: every ray records y = Hy * max_field on surface 0
    for k, want in enumerate([0.0, 8.0, 16.0, 22.0, 28.0, 87.0], start=1):
        assert z[k] == pytest.approx(want), (k, z[k])  # the design's layout
    assert float(lens.surfaces[0].geometry.cs.z) == pytest.approx(-300.0)

    z_used = [z[k] for k in range(1, 7)] + [-300.0]
    y_used = [y_top[k] for k in range(1, 7)] + [h0]
    z_span = max(z_used) - min(z_used)
    y_span = 2.0 * max(y_used)
    # y_span is CAUSED by h0: every optic top is below it, and without
    # h0 the scale min() would flip to the z-side, i.e. the hand
    # computation (and the implementation's fill) would be h0-sensitive.
    y_span_wo_h0 = 2.0 * max(y_top.values())
    # (cross-multiplied forms: no division, so all-zero tops cannot crash)
    assert 720.0 * z_span <= 1080.0 * y_span, f"z_span={z_span} y_span={y_span}"
    assert 720.0 * z_span > 1080.0 * y_span_wo_h0, f"tops={y_top}"
    z_optics = [z[k] for k in range(1, 6)]
    y_optics = [y_top[k] for k in range(1, 6)]
    oz = max(z_optics) - min(z_optics)
    oy = 2.0 * max(y_optics)
    s = min(1080.0 / z_span, 720.0 / y_span)
    hand = max(s * oz / 1080.0, s * oy / 720.0)

    # the geometry conditions of this lens
    assert z_span / y_span < 1.5, f"z_span={z_span} y_span={y_span}"
    assert h0 > max(y_top.values()), f"h0={h0} tops={y_top}"
    assert oz > 1.5 * oy, f"oz={oz} oy={oy}"
    assert pic.fill is not None and pic.fill < 0.08, f"fill={pic.fill!r}"
    assert pic.fill != round(pic.fill, 4), f"fill={pic.fill!r}"  # > 4 decimals
    # a mismatch here can also mean surface 0 recorded no finite hits, so
    # the implementation's h0 is 0.0 while the hand computation assumes 150
    assert pic.fill == pytest.approx(hand, abs=1e-12), f"{pic.fill!r} vs {hand!r}"

    codes = _codes(pic)
    assert "lens_small" in codes
    if "rays_blocked" in codes:
        assert codes.index("rays_blocked") < codes.index("lens_small")
    if "labels_in_footer" in codes:
        assert codes.index("lens_small") < codes.index("labels_in_footer")
    row = next(d for d in pic.disclosures if d["code"] == "lens_small")
    assert row["text"] == (
        f"The lens fills {100 * pic.fill:.1f}% of the drawing, "
        "so it is drawn small next to its object or image."
    )


def test_cooke_fill_stays_above_the_trigger():
    # The pin is the measured value of the Cooke fill,
    # 0.42672223014951316.
    pic = _render(CookeTriplet())
    assert pic.fill == pytest.approx(0.42672223014951316, abs=1e-6), (
        f"fill={pic.fill!r}"
    )
    assert pic.fill > 0.08
    assert "lens_small" not in _codes(pic)


def test_fill_just_above_the_trigger_does_not_disclose(monkeypatch):
    # Mutation: a trigger of 0.1. A z-limited thick singlet:
    # the fill equals oz / z_span = 45 / 555 exactly — the heights stay
    # a few millimetres, so the y-share of the max never wins and the
    # trace cannot move the value out of the (0.0801, 0.09) band.
    _keep_the_object_in_the_picture(monkeypatch)
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=500.0)
    lens.surfaces.add(
        index=1, radius=50.0, thickness=45.0, material=("SK16", "hikari")
    )
    lens.surfaces.add(index=2, radius=-25.0, thickness=10.0, is_stop=True)
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=5.0)
    lens.fields.set_type(field_type="object_height")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(value=0.55, is_primary=True)
    pic = _render(lens)
    assert pic.fill == pytest.approx(45.0 / 555.0, abs=1e-9), f"fill={pic.fill!r}"
    assert 0.0801 < pic.fill < 0.09, f"fill={pic.fill!r}"
    assert "lens_small" not in _codes(pic)


def test_three_surface_finite_object_lens_has_no_fill():
    # N < 4 -> fill None, no lens_small, no error.
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=50.0)
    lens.surfaces.add(
        index=1,
        radius=50.0,
        thickness=20.0,
        material=("SK16", "hikari"),
        is_stop=True,
    )
    lens.surfaces.add(index=2)
    lens.set_aperture(aperture_type="EPD", value=4.0)
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(value=0.55, is_primary=True)
    pic = _render(lens)
    assert pic.fill is None
    assert "lens_small" not in _codes(pic)
    assert pic.image_surface == 2


def test_on_axis_single_ray_picture_has_a_finite_fill():
    # y_span == 0 (one on-axis ray, no surface apertures)
    # gives a finite fill and no error (mutation: drop the y_span == 0
    # branch -> ZeroDivisionError). num_rays=1 alone sits the line_y fan
    # on the pupil edge; vy=1.0 compresses it onto the pupil centre, so
    # the single ray runs exactly on the axis.
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    lens.surfaces.add(
        index=1, radius=60.0, thickness=4.0, material=("SK16", "hikari")
    )
    lens.surfaces.add(index=2, radius=-60.0, thickness=10.0, is_stop=True)
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=10.0)
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0.0, vy=1.0)
    lens.wavelengths.add(value=0.55, is_primary=True)
    pic = _render(lens, num_rays=1)
    assert all(r["y_top_mm"] == 0.0 for r in pic.labels)
    assert pic.fill is not None
    assert math.isfinite(pic.fill)
    assert pic.fill == pytest.approx(4.0 / 14.0, abs=1e-12), f"fill={pic.fill!r}"
    assert "lens_small" not in _codes(pic)


def test_hubble_fill_is_pinned_and_z_dominated():
    # The pin is a measured value. Mutation: oz = z_{N-2} - z_1 gives
    # 0.571633, failing this pin.
    pic = _render(HubbleTelescope())
    assert pic.fill == pytest.approx(0.771382, abs=1e-6), f"fill={pic.fill!r}"
    z = [r["z_mm"] for r in pic.labels]
    y = [r["y_top_mm"] for r in pic.labels]
    z_span = max(z) - min(z)
    y_span = 2.0 * max(y)
    s = min(1080.0 / z_span, 720.0 / y_span)
    oz = max(z[:-1]) - min(z[:-1])
    oy = 2.0 * max(y[:-1])
    assert s * oz / 1080.0 > s * oy / 720.0, f"oz={oz} oy={oy}"  # z-dominated
    assert pic.fill == pytest.approx(max(s * oz / 1080.0, s * oy / 720.0), abs=1e-12)
    assert "lens_small" not in _codes(pic)


# --- the guards of the fill fraction, and the order of the disclosures -------


@pytest.mark.parametrize("where", ["tops", "h0", "z"])
def test_a_nan_input_gives_no_fill(where):
    # Mutation: the check of finite inputs removed. Python's max and min skip
    # a NaN that is not first, so a number comes out.
    lens = _far_object_lens()
    tops = dict.fromkeys(range(1, 7), 1.0)
    h0 = 150.0
    assert _compute_fill(lens, tops, -300.0, h0) is not None
    if where == "tops":
        tops[3] = math.nan
    elif where == "h0":
        h0 = math.nan
    else:
        lens.surfaces[3].geometry.cs.z = be.array(math.nan)
    assert _compute_fill(lens, tops, -300.0, h0) is None


def test_a_lens_of_no_length_has_no_fill():
    # Mutation: the z_span <= 0 guard removed, so the scale divides by zero.
    lens = _far_object_lens()
    for k in range(1, lens.surfaces.num_surfaces):
        lens.surfaces[k].geometry.cs.z = be.array(0.0)
    tops = dict.fromkeys(range(1, 7), 1.0)
    assert _compute_fill(lens, tops, None, 0.0) is None


def test_rays_blocked_is_disclosed_before_lens_small(monkeypatch):
    # Mutation: lens_small appended before rays_blocked.
    _keep_the_object_in_the_picture(monkeypatch)
    lens = _far_object_lens()
    lens.surfaces[3].aperture = RadialAperture(r_max=0.1)  # clips the stop
    pic = _render(lens)
    assert pic.rays_blocked > 0
    codes = _codes(pic)
    assert codes.index("rays_blocked") < codes.index("lens_small")


def test_the_rays_of_a_lens_with_an_ideal_lens_in_front_of_the_stop():
    """An ideal lens of 60 mm, 10 mm to the stop: the rays aim at its image of the
    stop, so the marginal ray crosses the stop at 4 * (1 - 10 / 60) and the top of
    surface 1 is 4 + 12 tan 3 (the chief ray, through the stop's middle). Mutation:
    ``Optic.from_dict`` in render_layout_png.
    """
    lens = Optic()
    add = lens.surfaces.add
    add(index=0, thickness=be.inf)
    add(index=1, surface_type="paraxial", f=60, thickness=10)
    add(index=2, thickness=15, is_stop=True)
    add(index=3, radius=40, thickness=4, material=("SK16", "hikari"))
    add(index=4, thickness=80)
    add(index=5)
    lens.set_aperture(aperture_type="EPD", value=8.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.fields.add(y=3.0)
    lens.wavelengths.add(0.55, is_primary=True)
    lens.surfaces[1].surface_type = None  # as a loaded file of 0.7.1 leaves it
    tops = {label["surface"]: label["y_top_mm"] for label in _render(lens).labels}
    wanted = [4 + 12 * math.tan(math.radians(3.0)), 4 * (1 - 10 / 60)]
    assert [tops[1], tops[2]] == pytest.approx(wanted, rel=1e-3)
