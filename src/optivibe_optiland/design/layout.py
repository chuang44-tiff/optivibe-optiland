"""The pure layout picture: a labelled 2D cross-section PNG of a lens.

``render_layout_png`` is one function with no session, no files and no MCP:
it rebuilds the lens from ``to_dict`` on the NumPy backend, draws only that
rebuild on a figure it owns (created directly, saved via an Agg canvas and
cleared in a ``finally``, so a draw error propagates unchanged; the
interactive figure manager and the Matplotlib backend are never touched),
adds surface labels in rows inside the axes above the highest anchor with
thin leader lines to each surface's top point, prints the closed-set
disclosures in a wrapped footer line kept clear of the x-axis label, counts
blocked drawn rays, reports how much of a fixed reference frame the optics
fill (``fill``, disclosed as ``lens_small`` below ``FILL_TRIGGER``), leaves a
far finite object outside the picture (``object_side_cut``) and
returns a :class:`LayoutPicture`. ``lens_digest`` binds a lens to a hex
digest of its canonical JSON.

Input validation of the options (index ranges, sizes) belongs to the session
tool; this function may assume options in range.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import textwrap
from dataclasses import dataclass
from typing import TYPE_CHECKING

import optiland.backend as be
from matplotlib import rc_context, style
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from optiland.geometries import (
    EvenAsphere,
    ForbesQbfsGeometry,
    ForbesQNormalSlopeGeometry,
    OddAsphere,
    Plane,
    StandardGeometry,
)

from optivibe_optiland._compat import json_safe
from optivibe_optiland.design.links import lens_from_data
from optivibe_optiland.design.result import on_numpy

if TYPE_CHECKING:
    from typing import Any

    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.text import Text
    from optiland.optic import Optic

__all__ = [
    "FILL_TRIGGER",
    "LayoutOptions",
    "LayoutPicture",
    "lens_digest",
    "render_layout_png",
]

# Exact rotationally symmetric geometry classes; a surface whose exact type is
# outside this set is disclosed as ``non_rotational_surface``.
_ROTATIONAL_GEOMETRIES = frozenset(
    {
        StandardGeometry,
        Plane,
        EvenAsphere,
        OddAsphere,
        ForbesQbfsGeometry,
        ForbesQNormalSlopeGeometry,
    }
)

# A lens filling less than this share of the reference frame is drawn as a speck
# next to its object or image. The idea and the measured value come from OptiVibe,
# a related project for another lens design program; the code is new.
FILL_TRIGGER = 0.08
# The frame: a canvas of 1200 x 800 at a 0.9 fit margin. It is fixed, not the
# figure, because the trigger was measured against it.
_FILL_REF_Z = 1080.0
_FILL_REF_Y = 720.0

# A finite flat object in front of an on-axis lens is left outside the picture
# when that draws the lens at least this many times as large.
_CUT_GAIN = 1.5
# The cut picture, in lengths of the lens (surfaces 1 to the image): what is
# shown in front of it and behind it, and how far in front of it the labels may
# widen the picture.
_CUT_FRONT = 0.3
_CUT_BACK = 0.15
_CUT_LABELS = 0.65
# The half height of the cut picture, in the largest ray or aperture height.
_CUT_HEIGHT = 1.15

# Disclosure texts for the closed set; codes appear in this fixed order.
# ``object_side_cut`` comes first, where ``object_not_drawn`` would stand (the
# two never hold together); its text interpolates the object distance.
# ``lens_small`` comes after ``rays_blocked`` and before
# ``labels_in_footer``; its text interpolates ``fill``, so it is built in
# :func:`_disclosures` rather than stored here.
_DISCLOSURE_TEXTS: dict[str, str] = {
    "object_not_drawn": "The object is at infinity; no object segment is drawn.",
    "off_axis_geometry": (
        "A surface is decentered or tilted, or a field has an x component; the "
        "2D layout is drawn in the YZ plane."
    ),
    "non_rotational_surface": (
        "A surface uses a non-rotationally-symmetric geometry; its outline is "
        "drawn from the surface aperture, not its true sag."
    ),
    "fields_subset": (
        'The lens has more than 5 fields; fields="all" drew a 5-field subset.'
    ),
    "rays_blocked": "Some drawn rays are blocked or lost before the image.",
    "labels_in_footer": "Some surface labels did not fit in the 6 rows; they are "
    "listed in the footer.",
}
# Appended once the label placement has run, so it comes last.
_FOOTER_DISCLOSURE = (
    {"code": "labels_in_footer", "text": _DISCLOSURE_TEXTS["labels_in_footer"]},
)

# Light theme pinned against the caller's rcParams; the accompanying
# ``style.context("default")`` resets every other style key, so the picture
# does not depend on the caller's theme.
_LIGHT_RC = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": "figure",
    "savefig.bbox": "standard",
    "savefig.pad_inches": 0.1,
    "savefig.transparent": False,
    "text.color": "black",
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "grid.color": "gray",
    "font.family": "DejaVu Sans",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9,
}

_LABEL_FONT_SIZE = 8
_FOOTER_FONT_SIZE = 6.5
_MAX_LABEL_ROWS = 6  # rows above the highest anchor
_PLACEMENT_PASSES = 8  # layout re-measures after every limit change
_OVERLAP_TOL_PX = 0.5  # px slack before two label boxes count as overlapping
_HPAD_PX = 4.0  # min horizontal gap between labels of a row
_VGAP_PX = 5.0  # gap between the anchor line and row 0 / between rows
_TOP_PAD_PX = 4.0  # headroom above the highest row
_EDGE_TOL_PX = 0.25  # px slack before a label counts as outside the axes
_FOOTER_LINE_CHARS = 120  # textwrap width so the footer cannot run out
_FOOTER_Y = 0.01  # footer baseline in figure fraction
_FOOTER_PAD_PX = 3.0  # gap between the footer top and the x-axis label
_LEADER_COLOR = "#666666"
_GEOM_EPS = 1e-12  # off-axis threshold


@dataclass(frozen=True)
class LayoutOptions:
    """What to draw in a layout picture.

    Attributes:
        fields: Field indices to draw, or ``None`` for all (a lens with more
            than 5 fields draws the ``round(linspace(0, n-1, 5))`` subset and
            discloses ``fields_subset``).
        wavelengths: Wavelength indices to draw, or ``None`` for the primary
            wavelength only.
        num_rays: Rays per drawn field and wavelength (the ``line_y`` fan).
        max_size: Width of the PNG in pixels; the figure dpi is
            ``max_size / 10``. The caller validates the 600..1600 range.
    """

    fields: tuple[int, ...] | None = None
    wavelengths: tuple[int, ...] | None = None
    num_rays: int = 5
    max_size: int = 1100


@dataclass(frozen=True)
class LayoutPicture:
    """The rendered layout and everything the summary reports about it.

    Attributes:
        png: The PNG bytes.
        png_sha256: sha256 hex digest of ``png``; identifies the picture.
        width_px: Canvas width in integer pixels.
        height_px: Canvas height in integer pixels.
        labels: One dict per label, IMG included:
            ``{surface, text, z_mm, y_top_mm}``, ordered by surface.
        stop_surface: Index of the aperture stop surface.
        image_surface: Index of the image surface.
        disclosures: Closed-set disclosures as ``{code, text}`` dicts, in their
            fixed order.
        rays_blocked: Drawn rays that reach the image with zero intensity or
            non-finite coordinates, summed over the drawn
            (field, wavelength) pairs.
        fill: How much of the fixed 1080 x 720 reference frame the optics
            take, as a fraction (never rounded), or ``None`` when it cannot
            be judged; ``lens_small`` is disclosed below
            ``FILL_TRIGGER``. When the object side is cut, it is that of the
            cut picture.
    """

    png: bytes
    png_sha256: str
    width_px: int
    height_px: int
    labels: tuple[dict[str, Any], ...]
    stop_surface: int
    image_surface: int
    disclosures: tuple[dict[str, str], ...]
    rays_blocked: int
    fill: float | None


def lens_digest(optic: Optic) -> str:
    """Hex sha256 of the canonical JSON of the lens.

    Pure function: the digest changes when any surface parameter changes
    (catalog, tilts, aspheric terms included) and never depends on trace
    state, because it is taken from ``optic.to_dict()`` before any drawing
    or tracing. ``json_safe`` makes infinities (an infinite object distance
    or radius) JSON-representable; it is used for the digest only, never to
    rebuild a lens.

    Args:
        optic: The lens to identify.

    Returns:
        The lowercase hex sha256 of ``json.dumps`` of ``json_safe`` of
        ``optic.to_dict()`` with ``sort_keys=True``, ``separators=(",", ":")``
        and ``allow_nan=False``.
    """
    payload = json.dumps(
        json_safe(optic.to_dict()),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class _ObjectSideCut:
    """A picture that leaves the object outside.

    Attributes:
        xlim: The z limits handed to the draw.
        ylim: The y limits handed to the draw.
        label_floor: The labels do not widen the picture to the left of this z.
        distance: From the object to surface 1, in mm.
        fill: How much of the reference frame the optics take in this picture.
    """

    xlim: tuple[float, float]
    ylim: tuple[float, float]
    label_floor: float
    distance: float
    fill: float


@on_numpy
def render_layout_png(optic: Optic, options: LayoutOptions) -> LayoutPicture:
    """Render the 2D layout of ``optic`` as a labelled PNG.

    Pure: no session, no files, no MCP. The caller's lens is never drawn or
    traced: only the NumPy rebuild (:func:`on_numpy`) of
    ``lens_from_data(optic.to_dict())`` is drawn, so a torch-built lens
    works and the caller's backend is restored. The figure is never
    registered with the interactive figure manager; it is cleared in a
    ``finally``, so a draw error propagates unchanged.

    Args:
        optic: The lens to draw. Must have an aperture stop; the option
            checks that refuse a call belong to the session tool, so
            the caller is expected to pass options in range.
        options: Fields, wavelengths, ray fan size and picture width.

    Returns:
        A :class:`LayoutPicture` with the PNG bytes, its sha256, the canvas
        size, the label records, the stop and image surfaces, the closed-set
        disclosures, the public blocked-ray count and the fill fraction.

    Raises:
        Exception: Whatever the draw (or the trace it performs) raises
            propagates unchanged, after the figure has been cleared.
    """
    rebuilt = lens_from_data(optic.to_dict())
    image_surface = rebuilt.surfaces.num_surfaces - 1
    stop_surface = int(rebuilt.surfaces.stop_index)

    field_indices = _drawn_field_indices(rebuilt, options)
    field_coords = [_field_coord(rebuilt, i) for i in field_indices]
    if options.wavelengths is None:
        wavelengths = [_scalar(rebuilt.primary_wavelength)]
        draw_wavelengths: list[float] | str = "primary"
    else:
        wavelengths = [
            _scalar(rebuilt.wavelengths[i].value) for i in options.wavelengths
        ]
        draw_wavelengths = wavelengths

    tops, rays_blocked, h0 = _count_trace(
        rebuilt, field_coords, wavelengths, options.num_rays
    )
    labels = _label_records(rebuilt, tops, stop_surface, image_surface)
    object_surface = rebuilt.object_surface
    z_object = None
    if object_surface is not None and not object_surface.is_infinite:
        z_object = _scalar(object_surface.geometry.cs.z)
    fill = _compute_fill(rebuilt, tops, z_object, h0)
    cut = _object_side_cut(rebuilt, tops, fill)
    limits, label_floor, distance = {}, -math.inf, None
    if cut is not None:
        limits = {"xlim": cut.xlim, "ylim": cut.ylim}
        label_floor, distance, fill = cut.label_floor, cut.distance, cut.fill
    disclosures = _disclosures(rebuilt, options, rays_blocked, fill, distance)

    with style.context("default"), rc_context(_LIGHT_RC):
        fig = Figure(figsize=(10, 4), dpi=options.max_size / 10)
        FigureCanvasAgg(fig)
        try:
            ax = fig.add_subplot(111)
            rebuilt.draw(
                fields=field_coords,
                wavelengths=draw_wavelengths,
                num_rays=options.num_rays,
                projection="YZ",
                ax=ax,
                show=False,
                **limits,
            )
            shown = _place_all(fig, ax, labels, disclosures, label_floor)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", metadata={"Software": None})
            png = buf.getvalue()
            width_px, height_px = fig.canvas.get_width_height()
        finally:
            fig.clear()

    return LayoutPicture(
        png=png,
        png_sha256=hashlib.sha256(png).hexdigest(),
        width_px=int(width_px),
        height_px=int(height_px),
        labels=labels,
        stop_surface=stop_surface,
        image_surface=image_surface,
        disclosures=shown,
        rays_blocked=int(rays_blocked),
        fill=fill,
    )


def _scalar(value: Any) -> float:
    """Convert a backend scalar (float, 0-d or size-1 array) to a Python float."""
    return float(be.to_numpy(be.array(value)).reshape(-1)[0])


def _drawn_field_indices(rebuilt: Optic, options: LayoutOptions) -> list[int]:
    """Field indices to draw; ``None`` means all, subset-capped at 5."""
    if options.fields is not None:
        return list(options.fields)
    n_fields = rebuilt.fields.num_fields
    if n_fields <= 5:
        return list(range(n_fields))
    # ``fields_subset``: 5 fields at indices round(linspace(0, n-1, 5)).
    return [int(v) for v in be.round(be.linspace(0, n_fields - 1, 5))]


def _field_coord(rebuilt: Optic, index: int) -> tuple[float, float]:
    """Normalized (Hx, Hy) of field ``index`` (the same values the viewer traces)."""
    if _scalar(rebuilt.fields.max_field) == 0.0:
        return (0.0, 0.0)
    hx, hy = rebuilt.fields.get_field_coords()[index]
    return (float(hx), float(hy))


def _count_trace(
    rebuilt: Optic,
    field_coords: list[tuple[float, float]],
    wavelengths: list[float],
    num_rays: int,
) -> tuple[dict[int, float], int, float]:
    """Public blocked-ray count, per-surface ray tops and object height.

    For each drawn (field, wavelength) the picture traces a ``line_y`` fan
    with ``optic.trace(hx, hy, wl, num_rays, "line_y")``; a ray counts as
    blocked when its image-surface intensity is 0 or its coordinates are
    non-finite. ``y_top`` of surface k is the max of |y| over the finite hits
    on k across the fans and the surface's clear semi-aperture when the lens
    defines one: a physical aperture with a finite public ``extent``, read
    the way Optiland's own ``Surface2D`` sizes a surface; 0.0 when neither.
    ``h0`` is the max of |y| over the finite hits on surface 0 (0.0 when
    none): the drawn object height, which the caller uses for a finite
    object only.
    """
    tops = {k: 0.0 for k in range(1, rebuilt.surfaces.num_surfaces)}
    h0 = 0.0
    rays_blocked = 0
    for hx, hy in field_coords:
        for wl in wavelengths:
            rays = rebuilt.trace(hx, hy, wl, num_rays, "line_y")
            finite = be.isfinite(rays.x) & be.isfinite(rays.y) & be.isfinite(rays.z)
            rays_blocked += int(be.sum((rays.i == 0) | ~finite))
            for k, surf in enumerate(rebuilt.surfaces):
                if be.size(surf.y) == 0:
                    continue
                hit = be.isfinite(surf.x) & be.isfinite(surf.y) & be.isfinite(surf.z)
                if be.any(hit):
                    height = float(be.max(be.abs(be.where(hit, surf.y, 0.0))))
                    if k == 0:
                        h0 = max(h0, height)
                    else:
                        tops[k] = max(tops[k], height)
    for k, surf in enumerate(rebuilt.surfaces):
        if k == 0:
            continue
        aperture = getattr(surf, "aperture", None)
        if aperture is None:
            continue
        bounds = be.to_numpy(be.array(aperture.extent))
        if bounds.size == 4 and be.all(be.isfinite(bounds)):
            tops[k] = max(tops[k], float(be.max(be.abs(bounds))))
    return tops, rays_blocked, h0


def _label_records(
    rebuilt: Optic,
    tops: dict[int, float],
    stop_surface: int,
    image_surface: int,
) -> tuple[dict[str, Any], ...]:
    """Label dicts for surfaces 1..N-2 plus IMG, ordered by surface index."""
    labels = []
    for k in range(1, image_surface + 1):
        if k == image_surface:
            text = "IMG"
        else:
            text = f"S{k} STOP" if k == stop_surface else f"S{k}"
        z_mm = _scalar(rebuilt.surfaces[k].geometry.cs.z)
        labels.append(
            {"surface": k, "text": text, "z_mm": z_mm, "y_top_mm": tops.get(k, 0.0)}
        )
    return tuple(labels)


def _compute_fill(
    rebuilt: Optic,
    tops: dict[int, float],
    z_object: float | None,
    h_object: float,
) -> float | None:
    """How much of the reference frame the optics take.

    ``None`` when the lens is too small to judge (fewer than four
    surfaces), when any input actually used is non-finite (checked on the
    inputs, not only on the spans: Python's ``min``/``max`` skip a NaN), or
    when the whole extent collapses along z. Otherwise the optics' box
    (``oz`` x ``oy`` over surfaces ``1..N-2``) is scaled like the whole
    extent box (``z_span`` x ``y_span``, which includes the object side, at
    ``z_object`` with height ``h_object``, unless ``z_object`` is ``None``, as
    for an object at infinity) onto the fixed 1080 x 720 reference frame, and
    the larger share wins. The value is never rounded.
    """
    n = rebuilt.surfaces.num_surfaces
    if n < 4:
        return None
    z_all = [_scalar(rebuilt.surfaces[k].geometry.cs.z) for k in range(1, n)]
    y_all = [tops.get(k, 0.0) for k in range(1, n)]
    if z_object is not None:
        z_all.append(z_object)
        y_all.append(h_object)
    if not all(math.isfinite(v) for v in z_all + y_all):
        return None
    z_span = max(z_all) - min(z_all)
    if z_span <= 0.0:
        return None
    y_span = 2.0 * max(y_all)
    if y_span == 0.0:
        s = _FILL_REF_Z / z_span
    else:
        s = min(_FILL_REF_Z / z_span, _FILL_REF_Y / y_span)
    z_optics = [_scalar(rebuilt.surfaces[k].geometry.cs.z) for k in range(1, n - 1)]
    y_optics = [tops.get(k, 0.0) for k in range(1, n - 1)]
    oz = max(z_optics) - min(z_optics)
    oy = 2.0 * max(y_optics)
    return max(s * oz / _FILL_REF_Z, s * oy / _FILL_REF_Y)


def _off_axis_values(rebuilt: Optic) -> list[float]:
    """Every decenter and tilt of the surfaces and every field's x component."""
    values = []
    for surf in rebuilt.surfaces:
        geometry = getattr(surf, "geometry", None)
        if geometry is None:
            continue
        cs = geometry.cs
        values += [_scalar(v) for v in (cs.x, cs.y, cs.rx, cs.ry, cs.rz)]
    values += [_scalar(field.x) for field in rebuilt.fields]
    return values


def _object_side_cut(
    rebuilt: Optic,
    tops: dict[int, float],
    fill: float | None,
) -> _ObjectSideCut | None:
    """Whether to leave the object outside the picture, and how.

    Only in the plain case: a finite flat object in front of every surface of
    a lens with nothing decentred or tilted and no field in x, where the lens
    is drawn ``_CUT_GAIN`` times as large or more without the object. The
    object's height is left out of that comparison, so a tall object alone
    makes no cut.

    Args:
        rebuilt: The lens to draw.
        tops: The height of each surface, as :func:`_count_trace` gives it.
        fill: The fill with the object in the picture.

    Returns:
        The cut picture, or ``None`` to draw the object as usual.
    """
    object_surface = rebuilt.object_surface
    if (
        object_surface is None
        or object_surface.is_infinite
        or type(object_surface.geometry) is not Plane
    ):
        return None
    z = [
        _scalar(rebuilt.surfaces[k].geometry.cs.z)
        for k in range(1, rebuilt.surfaces.num_surfaces)
    ]
    z_object = _scalar(object_surface.geometry.cs.z)
    lo, hi = min(z), max(z)
    # A NaN fails the comparison, so it makes no cut.
    on_axis = all(abs(v) <= _GEOM_EPS for v in _off_axis_values(rebuilt))
    if not (z_object < lo and on_axis):
        return None
    span = hi - lo
    top = max(tops.values(), default=0.0)
    edge = lo - _CUT_FRONT * span
    whole = _compute_fill(rebuilt, tops, z_object, 0.0)
    cut = _compute_fill(rebuilt, tops, edge, 0.0)
    if None in (fill, whole, cut):
        return None
    if not (top > 0.0 and whole > 0.0 and cut >= _CUT_GAIN * whole):
        return None
    return _ObjectSideCut(
        xlim=(edge, hi + _CUT_BACK * span),
        ylim=(-_CUT_HEIGHT * top, _CUT_HEIGHT * top),
        label_floor=lo - _CUT_LABELS * span,
        distance=z[0] - z_object,
        fill=cut,
    )


def _disclosures(
    rebuilt: Optic,
    options: LayoutOptions,
    rays_blocked: int,
    fill: float | None,
    cut_distance: float | None,
) -> tuple[dict[str, str], ...]:
    """The closed-set disclosures that hold, in their fixed order.

    ``object_side_cut`` comes first and its text interpolates ``cut_distance``,
    the object distance of a cut picture (``None`` without a cut).
    ``lens_small`` follows ``rays_blocked`` and its text interpolates
    ``fill``; ``labels_in_footer`` is appended by :func:`render_layout_png`
    once the label placement has run, so it comes last.
    """
    codes: list[str] = []
    object_surface = rebuilt.object_surface
    if object_surface is not None and object_surface.is_infinite:
        codes.append("object_not_drawn")
    non_rotational = False
    for surf in rebuilt.surfaces:
        geometry = getattr(surf, "geometry", None)
        if geometry is not None and type(geometry) not in _ROTATIONAL_GEOMETRIES:
            non_rotational = True
    if any(abs(v) > _GEOM_EPS for v in _off_axis_values(rebuilt)):
        codes.append("off_axis_geometry")
    if non_rotational:
        codes.append("non_rotational_surface")
    if options.fields is None and rebuilt.fields.num_fields > 5:
        codes.append("fields_subset")
    if rays_blocked > 0:
        codes.append("rays_blocked")
    rows = [{"code": code, "text": _DISCLOSURE_TEXTS[code]} for code in codes]
    if cut_distance is not None:
        rows.insert(
            0,
            {
                "code": "object_side_cut",
                "text": (
                    f"The object, {cut_distance:.6g} mm in front of surface 1, "
                    "is outside the picture; its rays are cut at the edge."
                ),
            },
        )
    if fill is not None and fill < FILL_TRIGGER:
        rows.append(
            {
                "code": "lens_small",
                "text": (
                    f"The lens fills {100 * fill:.1f}% of the drawing, "
                    "so it is drawn small next to its object or image."
                ),
            }
        )
    return tuple(rows)


def _clear_artists(artists: list[Artist]) -> None:
    """Remove every tracked artist from its axes or figure, and forget them."""
    for artist in artists:
        artist.remove()
    artists.clear()


def _place_all(
    fig: Figure,
    ax: Axes,
    labels: tuple[dict[str, Any], ...],
    disclosures: tuple[dict[str, str], ...],
    label_floor: float,
) -> tuple[dict[str, str], ...]:
    """Place the labels and the footer until the pair is consistent.

    The footer lists the overflowed labels and its reserved bottom margin
    shrinks the axes the labels live in, which can overflow more; each round
    pins what overflowed before, so the set grows monotonically and the loop
    stops once the footer text is stable — the last placement then ran under
    the geometry the current footer reserves.

    Returns:
        The disclosures to print beside the picture: the given ones, plus
        ``labels_in_footer`` when some label had to go to the footer.
    """
    label_artists: list[Artist] = []
    footer_artists: list[Text] = []
    pinned: set[int] = set()
    previous: str | None = None
    for _ in range(len(labels) + 2):
        overflowed = _layout_labels(ax, labels, label_artists, pinned, label_floor)
        pinned.update(rec["surface"] for rec in overflowed)
        shown = disclosures + _FOOTER_DISCLOSURE if overflowed else disclosures
        footer = _footer_text(shown, overflowed)
        if footer == previous:
            break
        _set_footer(fig, ax, footer, footer_artists)
        previous = footer
    return shown


def _layout_labels(
    ax: Axes,
    labels: tuple[dict[str, Any], ...],
    artists: list[Artist],
    pinned: set[int],
    label_floor: float,
) -> tuple[dict[str, Any], ...]:
    """Place label rows inside the axes above the highest anchor.

    Rows sit above ``max(y_top_mm)`` in z order, their pixel offsets taken
    relative to the axes origin; a thin leader joins each label's bottom to
    its surface's top point. A label overlapping the previous one of its row
    (renderer text extents) goes up a row, at most ``_MAX_LABEL_ROWS`` rows;
    labels that do not fit, escape the axes box or are ``pinned`` by an
    earlier footer round go to the footer. The x-limits widen first (from
    the original limits, by the outer edge of the first, last and every
    placed label plus ``_TOP_PAD_PX`` headroom, so a label that needs
    widening is widened before any is demoted), but not to the left of
    ``label_floor``: a label that still sticks out there goes to the footer.
    ``label_floor`` is ``-inf`` unless the object side is cut. Then the
    y-limits extend
    in closed form to fit the rows; the equal-aspect axes couple both ranges
    to the pixel scale, so rows, limits and placement are recomputed at the
    realized scale every pass.
    """
    _clear_artists(artists)
    if not labels:
        return ()
    ordered = sorted(labels, key=lambda r: (r["z_mm"], r["surface"]))
    max_top = max(r["y_top_mm"] for r in ordered)
    fig = ax.get_figure()
    renderer = fig.canvas.get_renderer()
    widths_px = {r["surface"]: _text_px(ax, renderer, r["text"])[0] for r in ordered}
    half_px = {
        r["surface"]: widths_px[r["surface"]] / 2.0 + _TOP_PAD_PX for r in ordered
    }
    text_h = _text_px(ax, renderer, "Sy")[1]
    step_px = text_h + _VGAP_PX
    xl0, xr0 = ax.get_xlim()
    demoted = set(pinned)

    def measure():
        """Draw once and read the axes height, y limits, scale, anchor and rows."""
        fig.canvas.draw()
        box = ax.get_window_extent(renderer=renderer)
        yl, yu = ax.get_ylim()
        scale = box.height / (yu - yl)
        anchor = max(yl, max_top)
        rows = _assign_rows(ordered, widths_px, scale, demoted)
        placed = [r for r in ordered if rows[r["surface"]] < _MAX_LABEL_ROWS]
        return box.height, yl, yu, scale, anchor, rows, placed

    def place(
        placed: list[dict[str, Any]], scale: float, anchor: float
    ) -> dict[int, Text]:
        """(Re-)draw every placed label and its leader; return the texts."""
        _clear_artists(artists)
        texts: dict[int, Text] = {}
        for rec in placed:
            y_data = anchor + (_VGAP_PX + rows[rec["surface"]] * step_px) / scale
            text = ax.text(
                rec["z_mm"],
                y_data,
                rec["text"],
                ha="center",
                va="bottom",
                fontsize=_LABEL_FONT_SIZE,
                zorder=5,
            )
            leader = ax.plot(
                [rec["z_mm"], rec["z_mm"]],
                [rec["y_top_mm"], y_data],
                color=_LEADER_COLOR,
                linewidth=0.6,
                zorder=4,
            )[0]
            artists.extend([text, leader])
            texts[rec["surface"]] = text
        return texts

    for _ in range(_PLACEMENT_PASSES):
        height, yl, yu, scale, anchor, rows, placed = measure()
        if placed:
            xl, xr = ax.get_xlim()
            extremes = [ordered[0], ordered[-1], *placed]
            want_xl = min(r["z_mm"] - half_px[r["surface"]] / scale for r in extremes)
            want_xr = max(r["z_mm"] + half_px[r["surface"]] / scale for r in extremes)
            want_xl = max(want_xl, label_floor)
            if want_xl < xl or want_xr > xr:  # the wants carry their padding
                ax.set_xlim(min(xl0, want_xl), max(xr0, want_xr))
                continue
            rows_used = max(rows[r["surface"]] for r in placed) + 1
            needed = _VGAP_PX + (rows_used - 1) * step_px + text_h + _TOP_PAD_PX
            if (anchor - yl) * scale + needed > height:
                pars = fig.subplotpars
                avail_h = (pars.top - pars.bottom) * fig.bbox.height
                if height < avail_h - 1.0:
                    yu_new = anchor + needed / scale  # scale pinned by the x range
                elif needed < avail_h - 1.0:
                    # Scale pinned by the height: closed form for the top
                    # that leaves ``needed`` px above the anchor line.
                    yu_new = yl + (anchor - yl) * avail_h / (avail_h - needed)
                else:
                    top = rows_used - 1
                    demoted.update(
                        r["surface"] for r in placed if rows[r["surface"]] == top
                    )
                    continue
                if yu_new > yu:
                    ax.set_ylim(yl, yu_new)
                    continue
        texts = place(placed, scale, anchor)
        fig.canvas.draw()
        box = ax.get_window_extent(renderer=renderer)
        offenders: set[int] = set()
        max_right: dict[int, float] = {}
        for rec in placed:
            surface = rec["surface"]
            bb = texts[surface].get_window_extent(renderer=renderer)
            if (
                bb.x0 < box.x0 - _EDGE_TOL_PX
                or bb.x1 > box.x1 + _EDGE_TOL_PX
                or bb.y0 < box.y0 - _EDGE_TOL_PX
                or bb.y1 > box.y1 + _EDGE_TOL_PX
            ):
                offenders.add(surface)
            row = rows[surface]
            right = max_right.get(row)
            if right is not None and bb.x0 < right - _OVERLAP_TOL_PX:
                offenders.add(surface)
            max_right[row] = bb.x1 if right is None else max(right, bb.x1)
        if not offenders:
            break
        demoted |= offenders
    else:  # passes ran out: place once more at the loop's final limits
        _, _, _, scale, anchor, rows, placed = measure()
        place(placed, scale, anchor)
    return tuple(r for r in ordered if rows[r["surface"]] >= _MAX_LABEL_ROWS)


def _text_px(ax: Axes, renderer: object, content: str) -> tuple[float, float]:
    """Pixel width and height of ``content`` in the label font (temp artist)."""
    artist = ax.text(
        0,
        0,
        content,
        ha="center",
        va="bottom",
        fontsize=_LABEL_FONT_SIZE,
    )
    try:
        bbox = artist.get_window_extent(renderer=renderer)
        return float(bbox.width), float(bbox.height)
    finally:
        artist.remove()


def _assign_rows(
    ordered: list[dict[str, Any]],
    widths_px: dict[int, float],
    scale: float,
    demoted: set[int],
) -> dict[int, int]:
    """Greedy row assignment in data units at the realized pixel ``scale``.

    Widths are fixed in pixels, so their data width depends on the scale
    they are measured at; the caller re-assigns after every limit change.
    Labels in ``demoted`` and labels with no row left go to the footer
    (``_MAX_LABEL_ROWS``).
    """
    rows: dict[int, int] = {}
    last_right: dict[int, float] = {}
    pad = _HPAD_PX / scale
    for rec in ordered:
        surface = rec["surface"]
        if surface in demoted:
            rows[surface] = _MAX_LABEL_ROWS
            continue
        half = widths_px[surface] / 2.0 / scale
        left = rec["z_mm"] - half - pad
        right = rec["z_mm"] + half
        for row in range(_MAX_LABEL_ROWS):
            if row not in last_right or left > last_right[row]:
                rows[surface] = row
                # A wide label (e.g. S4 STOP) must set the row's barrier too.
                last_right[row] = max(last_right.get(row, right), right)
                break
        else:
            rows[surface] = _MAX_LABEL_ROWS
    return rows


def _footer_text(
    disclosures: tuple[dict[str, str], ...],
    overflowed: tuple[dict[str, Any], ...],
) -> str | None:
    """The wrapped footer line: disclosures and the overflowed labels.

    ``textwrap.fill`` (never breaking long words) keeps the full
    ``labels listed:`` of a crowded lens inside the figure.
    """
    parts = [f"{d['code']}: {d['text']}" for d in disclosures]
    if overflowed:
        names = ", ".join(rec["text"] for rec in overflowed)
        parts.append(f"labels listed: {names}")
    if not parts:
        return None
    return textwrap.fill(
        " | ".join(parts), width=_FOOTER_LINE_CHARS, break_long_words=False
    )


def _set_footer(fig: Figure, ax: Axes, text: str | None, artists: list[Text]) -> None:
    """Replace the footer line and reserve room for it below the axes.

    ``fig.subplots_adjust(bottom=...)`` is raised until the rendered footer
    box sits ``_FOOTER_PAD_PX`` below the lowest x tick label and "Z [mm]"
    text; the axes bottom moves half as fast as the margin while the
    equal-aspect box is vertically centered, so each pass re-measures.
    """
    _clear_artists(artists)
    if text is None:
        return
    footer = fig.text(
        0.5, _FOOTER_Y, text, ha="center", va="bottom", fontsize=_FOOTER_FONT_SIZE
    )
    artists.append(footer)
    for _ in range(_PLACEMENT_PASSES):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        lowest = min(
            t.get_window_extent(renderer=renderer).y0
            for t in (ax.xaxis.get_label(), *ax.get_xticklabels())
            if t.get_visible() and t.get_text()
        )
        footer_bb = footer.get_window_extent(renderer=renderer)
        if footer_bb.y1 + _FOOTER_PAD_PX <= lowest:
            return
        deficit = footer_bb.y1 + _FOOTER_PAD_PX - lowest
        pars = fig.subplotpars
        avail_h = (pars.top - pars.bottom) * fig.bbox.height
        axbox = ax.get_window_extent(renderer=renderer)
        slope = fig.bbox.height / (1 if axbox.height >= avail_h - 1.0 else 2)
        fig.subplots_adjust(bottom=min(pars.bottom + deficit / slope, pars.top - 0.1))
