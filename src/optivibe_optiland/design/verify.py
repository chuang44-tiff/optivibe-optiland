"""System-level verification of a lens before any metric is measured.

``verify_system`` answers one question: is this lens a well-formed, traceable system
that matches the task's aperture, field, object distance and wavelengths? It never
changes the lens.
Optiland's own ``check_system`` is used for what it already checks; this module adds
what it does not (ray finiteness, blocked fields, element edge thickness, the
air-space clearance between elements, the match against a ``SystemSpec``).

Supported: the object at infinity or at a finite distance, fields by angle, paraxial
image height, object height or real image height, ``EPD``, ``imageFNO`` or
``objectNA`` aperture. A lens set as telecentric in object space needs an
``objectNA`` aperture and fields that are not by angle.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import optiland.backend as be
from optiland.diagnostics import Severity, check_system
from optiland.distribution import create_distribution
from optiland.materials import IdealMaterial, Material
from optiland.rays.ray_aiming import create_ray_aimer

from optivibe_optiland.design.result import (
    AirSpace,
    Check,
    GlassEdge,
    SystemReport,
    Verdict,
    on_numpy,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from optiland.optic import Optic
    from optiland.surfaces import Surface

    from optivibe_optiland.design.criteria import SystemSpec

__all__ = [
    "Beams",
    "Rim",
    "RimShape",
    "element_edge",
    "in_air",
    "largest_semi_diameters",
    "lost_rays",
    "object_distance",
    "rim_shape",
    "scope_refusal",
    "shape_edge",
    "telecentric_problems",
    "trace_beams",
    "traced_semi_diameters",
    "verify_system",
]


_FIELD_FRACTIONS: tuple[float, ...] = (0.0, 0.7, 1.0)
_RING_RAYS = 36
_HEXAPOLAR_RINGS = 8
# the angle in degrees from which a telecentric setting does not hold
_TELECENTRIC_ANGLE = 0.1
# of the axial beam the aperture asks for, what a lens lets in at the least
_AXIAL_LEAST = 0.99
# said before the reason when that setting does not hold and an edge fails; it
# names no beam: a size can be of the paraxial aiming or given from outside
_TELECENTRIC_EDGES = (
    "the lens is set as telecentric in object space, but its stop does not make it "
    "so; settle that first (see the telecentric warning): "
)
_SCOPE = (
    "the supported scope (angle, paraxial image height, object height or real image "
    "height fields, and an EPD, imageFNO or objectNA aperture)"
)
_NO_RIM_ON_MIRRORS = "a rim is for lenses without mirrors; take the rim off"
# by the class name of the lens's field definition: the SystemSpec field type
_FIELD_TYPES = {
    "AngleField": "angle",
    "ParaxialImageHeightField": "paraxial_image_height",
    "ObjectHeightField": "object_height",
    "RealImageHeightField": "real_image_height",
}
# Warnings of ``check_system`` that fail the system check here.
_PROMOTED_CODES = frozenset({"OPT008", "OPT011", "OPT012"})


def _f(value: object) -> float:
    """Convert a backend scalar or 1-element array to a Python float."""
    return float(np.ravel(be.to_numpy(value))[0])


def _arr(value: object) -> np.ndarray:
    return np.asarray(be.to_numpy(value), dtype=float).ravel()


def _is_air(material: object, wavelength: float) -> bool:
    return (
        isinstance(material, IdealMaterial)
        and abs(_f(material.n(wavelength)) - 1.0) < 1e-12
        and abs(_f(material.k(wavelength))) < 1e-12
    )


def in_air(lens: Optic, material: object) -> bool:
    """True if the index of ``material`` at the primary wavelength is that of air.

    Args:
        lens: The lens, for its primary wavelength.
        material: A material of one of its surfaces.

    Returns:
        True for an index within 1e-3 of 1. False otherwise, also for an index
        that is not finite or cannot be read.
    """
    try:
        n = _f(material.n(lens.primary_wavelength))
    except Exception:  # noqa: BLE001 - an index nobody can read is not that of air
        return False
    return math.isfinite(n) and abs(n - 1.0) <= 1e-3


def field_within_tolerance(max_field: float, system: SystemSpec) -> bool:
    """True if the lens's full field is within ``field_rel_tol`` of the task's."""
    return (
        abs(max_field - system.field_max) / abs(system.field_max)
        <= system.field_rel_tol
    )


def _check_system_checks(lens: Optic) -> tuple[list[Check], list[str]]:
    """Run Optiland's ``check_system``; sort its findings into failures and warnings."""
    fails: list[Check] = []
    notes: list[str] = []
    try:
        report = check_system(lens)
    except Exception as exc:  # noqa: BLE001 - a broken lens must become a verdict
        return [
            Check(
                "check_system",
                "fail",
                f"check_system raised {type(exc).__name__}: {exc}",
            )
        ], []
    for d in report.diagnostics:
        name = f"check_system_{d.code}"
        text = f"{d.code}: {d.message}"
        if d.severity is Severity.ERROR or d.code in _PROMOTED_CODES:
            fails.append(Check(name, "fail", text))
        elif d.code == "OPT010":
            surface = lens.surfaces.surfaces[d.where]
            wl = (
                float(lens.wavelengths.get_wavelengths()[0])
                if lens.wavelengths
                else 0.55
            )
            if _f(surface.thickness) == 0.0 and _is_air(surface.material_post, wl):
                continue  # a zero-thickness air gap is legitimate (dummy surfaces)
            fails.append(Check(name, "fail", text))
        else:
            notes.append(text)
    return fails, notes


def _field_type(lens: Optic) -> str:
    """Return the class name of the lens's field definition, or "none"."""
    definition = lens.fields.field_definition
    return type(definition).__name__ if definition is not None else "none"


def object_distance(lens: Optic) -> float:
    """Return the distance along z from the object to the first surface, in mm.

    Args:
        lens: A lens with an object surface and a surface after it.

    Returns:
        The distance, ``inf`` for an object at infinity and ``-inf`` for one
        at infinity behind the first surface.
    """
    if lens.object_surface.is_infinite:
        behind = _f(lens.object_surface.geometry.cs.z) == math.inf
        return -math.inf if behind else math.inf
    return _f(lens.surfaces.surfaces[1].geometry.cs.z) - _f(
        lens.object_surface.geometry.cs.z
    )


def _na_in_range(lens: Optic) -> bool:
    try:
        return 0.0 < _f(lens.aperture.value) < 1.0
    except Exception:  # noqa: BLE001 - a value that is no number is out of range
        return False


def _scope_problems(lens: Optic, system: SystemSpec | None = None) -> list[str]:
    problems = []
    field_type = _field_type(lens)
    if field_type not in _FIELD_TYPES:
        problems.append(
            f"field type {field_type} is not an angle, paraxial image height, object "
            "height or real image height field"
        )
    ap_type = lens.aperture.ap_type
    if ap_type not in ("EPD", "imageFNO", "objectNA"):
        problems.append(f"aperture type {ap_type} is not EPD, imageFNO or objectNA")
    elif ap_type == "objectNA" and not _na_in_range(lens):
        problems.append("the objectNA value must be above 0 and below 1")
    problems.extend(telecentric_problems(lens))
    if lens.object_surface is None:
        problems.append("the lens has no object surface")
        return problems
    if len(lens.surfaces.surfaces) < 2:
        problems.append("the lens has fewer than two surfaces")
        return problems
    distance = object_distance(lens)
    if not distance > 0.0:
        problems.append(f"the object distance is {distance:g} mm; it must be above 0")
    elif math.isinf(distance) and field_type == "ObjectHeightField":
        problems.append("object_height needs an object at a finite distance")
    if ap_type == "objectNA" and math.isinf(distance):
        problems.append("objectNA needs an object at a finite distance")
    of_na = ap_type == "objectNA" or getattr(system, "aperture_type", "") == "objectNA"
    # the NA is read as the sine of the half cone, which it is in air alone
    if of_na and not in_air(lens, lens.object_surface.material_post):
        problems.append("objectNA needs air in object space")
    return problems


def telecentric_problems(lens: Optic) -> list[str]:
    """Say what Optiland cannot trace on a lens set as telecentric in object space.

    Args:
        lens: The lens. It is not modified.

    Returns:
        One text per thing Optiland does not allow with the setting; empty for a
        lens without it, and an aperture or a field definition that is None is not
        asked.
    """
    if not lens.obj_space_telecentric:
        return []
    problems = []
    if lens.aperture is not None and lens.aperture.ap_type != "objectNA":
        problems.append(
            "a lens set as telecentric in object space needs an objectNA aperture"
        )
    if type(lens.fields.field_definition).__name__ == "AngleField":
        problems.append(
            "a lens set as telecentric in object space cannot have its fields by angle"
        )
    return problems


def _telecentric_note(lens: Optic) -> str | None:
    """Say when a lens set as telecentric in object space is not made so by its stop.

    With real ray aiming the stop decides where the chief ray leaves the object,
    not the setting.

    Args:
        lens: The lens. It is not modified.

    Returns:
        The ``telecentric`` warning, or None. A lens without the setting is not
        traced, and a chief ray that raises, is not finite or does not reach the
        image with intensity says nothing.
    """
    if not lens.obj_space_telecentric:
        return None
    try:
        aimed = copy.deepcopy(lens)
        aimed.ray_tracer.set_aiming("robust")
        primary = float(aimed.primary_wavelength)
    except Exception:  # noqa: BLE001 - a warning, never the check's failure
        return None
    largest = 0.0
    for frac in _FIELD_FRACTIONS[1:]:
        try:
            rays = aimed.trace_generic(
                Hx=0.0, Hy=frac, Px=0.0, Py=0.0, wavelength=primary
            )
            if not _bundle_state(rays)[0].all():
                continue
            start = aimed.surfaces
            sine = math.hypot(_arr(start.L[0])[0], _arr(start.M[0])[0])
        except Exception:  # noqa: BLE001 - told by the traces of the check
            continue
        if math.isfinite(sine):
            largest = max(largest, math.degrees(math.asin(min(1.0, sine))))
    if not largest > _TELECENTRIC_ANGLE:
        return None
    return (
        "telecentric: the lens is set as telecentric in object space, but its stop "
        "does not make it so: a chief ray leaves the object at "
        f"{largest:.2f} degrees from the axis. With real ray aiming the stop "
        "decides, not the setting. Move the stop to where rays that leave the object "
        "parallel to the axis cross it, or tell the user that the setting does not "
        "hold."
    )


def scope_refusal(
    lens: Optic, system: SystemSpec | None = None, *, rim: Rim | None = None
) -> str | None:
    """Say why ``verify_system`` cannot check a lens at all.

    Nothing is traced. A field type that is not the task's is not asked here:
    ``verify_system`` judges it itself.

    Args:
        lens: A lens with an aperture, fields, wavelengths and a primary one. It
            is not modified.
        system: What the lens must match, of which the aperture type and the rim
            are read.
        rim: The mounting rim; None takes that of ``system``.

    Returns:
        The reason ``verify_system`` answers "refused" with, or None for a lens
        inside the supported scope.
    """
    problems = _scope_problems(lens, system)
    if problems:
        return f"outside {_SCOPE}: " + "; ".join(problems)
    rim = rim or getattr(system, "rim", None)
    return _NO_RIM_ON_MIRRORS if rim is not None and _reflective(lens) else None


class _Traces:
    """Per-field, per-wavelength trace results gathered for the checks that follow."""

    def __init__(self) -> None:
        self.failures: list[Check] = []
        self.vignetted: dict[float, float] = {}
        self.radii: dict[int, float] = {}
        self.complete = True  # no traced ray was lost

    def merge_radii(self, radii: Mapping[int, float]) -> None:
        for k, size in radii.items():
            self.radii[k] = max(self.radii.get(k, 0.0), size)

    def add_radii(self, lens: Optic, alive: np.ndarray) -> None:
        group = lens.surfaces
        xs, ys = (
            np.asarray(be.to_numpy(group.x), float),
            np.asarray(be.to_numpy(group.y), float),
        )
        for k in range(xs.shape[0]):
            r = np.hypot(xs[k], ys[k])[alive]
            r = r[np.isfinite(r)]
            if r.size:
                self.radii[k] = max(self.radii.get(k, 0.0), float(r.max()))


def _bundle_state(rays: object) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return (alive, clipped, nonfinite_unclipped) for traced image-plane rays."""
    i = _arr(rays.i)
    clipped = i == 0
    coords = np.stack(
        [_arr(rays.x), _arr(rays.y), _arr(rays.L), _arr(rays.M), _arr(rays.N)]
    )
    finite = np.all(np.isfinite(coords), axis=0)
    bad = ~finite & ~clipped
    alive = finite & np.isfinite(i) & (i > 0)
    return alive, clipped, bool(bad.any())


def _fills_its_aperture(surface: Surface) -> bool:
    """Whether a surface has a height everywhere inside its own aperture.

    Args:
        surface: The surface, which is not modified.

    Returns:
        True when the height is finite at every point of a grid over the
        aperture that the aperture contains. False when it is not, and when this
        cannot be shown: no finite extent, no point inside, or an error.
    """
    try:
        aperture, extent = surface.aperture, [float(v) for v in surface.aperture.extent]
        if not np.isfinite(extent).all():
            return False
        grid = np.meshgrid(np.linspace(*extent[:2], 65), np.linspace(*extent[2:], 65))
        x, y = (values.ravel() for values in grid)
        inside = np.asarray(be.to_numpy(aperture.contains(be.array(x), be.array(y))))
        inside = inside.astype(bool)
        if not inside.any():
            return False
        with np.errstate(all="ignore"):
            z = _arr(surface.geometry.sag(be.array(x[inside]), be.array(y[inside])))
        return bool(np.isfinite(z).all())
    except Exception:  # lost is the safe answer
        return False


def lost_rays(lens: Optic) -> np.ndarray:
    """Say which rays of the trace just run on a lens are lost.

    The record of each surface is read, from the object to the image. A ray whose
    intensity is 0 on a surface is cut by an aperture, from there on and for good,
    whatever becomes of it behind. A ray that is not cut and has a position, a
    direction, a path length or an intensity that is not finite is lost.

    A ray that becomes 0 on a surface where it has no position has missed that
    surface. It is cut only when the surface has a height everywhere inside its
    own aperture, so that the glass fills the opening, and lost when it has not
    or this cannot be read. So a ray for which Optiland's step-by-step search for
    the crossing fails, on a surface with such a height, counts as cut.

    The record is that of the last trace on the lens, so this is asked directly
    behind the trace it is about.

    Args:
        lens: The lens that was just traced with real rays. It is not modified.

    Returns:
        One boolean per ray, True for a lost one. Empty when no surface has a
        record. When the records are not all of one length, or some surfaces have
        one and others none, they are not of one trace, and every ray counts as
        lost.
    """
    names = ("x", "y", "z", "L", "M", "N", "opd", "intensity")
    surfaces = list(lens.surfaces)
    recorded = [surface for surface in surfaces if _arr(surface.x).size]
    sizes = {_arr(surface.x).size for surface in recorded}
    if not recorded:
        return np.zeros(0, bool)
    if len(recorded) < len(surfaces) or len(sizes) > 1:
        return np.ones(max(sizes), bool)
    lost = np.zeros(max(sizes), bool)
    cut = lost.copy()
    for surface in recorded:
        values = np.array([_arr(getattr(surface, name)) for name in names])
        stopped = values[-1] == 0
        missed = stopped & ~cut & ~lost & ~np.isfinite(values[:3]).all(axis=0)
        if missed.any() and not _fills_its_aperture(surface):
            lost |= missed
        cut |= stopped & ~lost
        lost |= ~cut & ~np.isfinite(values).all(axis=0)
    return lost


def _bundles(lens: Optic, frac: float, wl: float) -> tuple[Callable[[], object], ...]:
    """Thunks that trace the chief ray, the marginal ring and the hexapolar bundle."""
    t = np.linspace(0.0, 2.0 * np.pi, _RING_RAYS, endpoint=False)

    def chief() -> object:
        return lens.trace_generic(Hx=0.0, Hy=frac, Px=0.0, Py=0.0, wavelength=wl)

    def ring() -> object:
        return lens.trace_generic(
            Hx=np.zeros_like(t),
            Hy=np.full_like(t, frac),
            Px=np.cos(t),
            Py=np.sin(t),
            wavelength=wl,
        )

    def hexapolar() -> object:
        return lens.trace(
            Hx=0.0,
            Hy=frac,
            wavelength=wl,
            num_rays=_HEXAPOLAR_RINGS,
            distribution="hexapolar",
        )

    return chief, ring, hexapolar


def _groups(lens: Optic) -> tuple[tuple[int, ...], ...] | None:
    """Which of chief ray (0), ring (1) and bundle (2) of a field share a trace.

    Rays share a trace only when Optiland treats them alike, alone or together.
    With paraxial aiming no ray is solved for, so all three do. The iterative
    solve has one step scale for all its rays, the largest target on the stop:
    ring and bundle have the same, the chief ray alone can have another step
    scale. Everything else takes three traces: robust aiming decides by the whole
    bundle, and ``trace`` recomputes the intensity of polarized rays, which
    ``trace_generic`` does not. Both apply the vignetting factors of the field.

    Args:
        lens: The lens. It is not modified.

    Returns:
        The rays of each trace, or None for the three traces.
    """
    if lens.polarization != "ignore":
        return None
    mode = lens.ray_tracer.ray_aiming_config["mode"]
    return {"paraxial": ((0, 1, 2),), "iterative": ((0,), (1, 2))}.get(mode)


def _pupil_points() -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Pupil coordinates of chief ray, marginal ring and hexapolar bundle."""
    t = np.linspace(0.0, 2.0 * np.pi, _RING_RAYS, endpoint=False)
    bundle = create_distribution("hexapolar")
    bundle.generate_points(_HEXAPOLAR_RINGS)
    return (
        (np.zeros(1), np.zeros(1)),
        (np.cos(t), np.sin(t)),
        (_arr(bundle.x), _arr(bundle.y)),
    )


def _trace_grouped(
    lens: Optic, frac: float, wl: float, sizes: _Traces
) -> list[tuple[np.ndarray, np.ndarray, bool]] | None:
    """Trace one field and wavelength with fewer traces than three.

    Args:
        lens: The lens. It is not modified.
        frac: The field fraction.
        wl: The wavelength in um.
        sizes: An empty record, filled with the semi-diameters of these rays.

    Returns:
        The states of chief ray, ring and bundle, as :func:`_bundle_state` gives
        them for a trace of each. None when the three traces have to judge: the
        lens is not grouped, a ray is bad, or no ray of a grouped trace
        comes through. ``sizes`` then counts for nothing.

    Raises:
        Exception: Whatever a trace raises; the three traces then judge, too.
    """
    groups = _groups(lens)
    if groups is None:
        return None
    points = _pupil_points()
    states = []
    for group in groups:
        px = np.concatenate([points[part][0] for part in group])
        py = np.concatenate([points[part][1] for part in group])
        rays = lens.trace_generic(
            Hx=np.zeros_like(px),
            Hy=np.full_like(px, frac),
            Px=px,
            Py=py,
            wavelength=wl,
        )
        alive, clipped, bad = _bundle_state(rays)
        if bad or lost_rays(lens).any() or (len(group) > 1 and not alive.any()):
            return None
        sizes.add_radii(lens, alive)
        ends = np.cumsum([points[part][0].size for part in group])[:-1]
        states.extend(
            (a, c, False)
            for a, c in zip(np.split(alive, ends), np.split(clipped, ends), strict=True)
        )
    return states


def _trace_all(lens: Optic, wavelengths: Sequence[float], primary: float) -> _Traces:
    out = _Traces()
    for frac in _FIELD_FRACTIONS:
        for wl in wavelengths:
            where = f"field {frac:.1f} at wavelength {wl:g} um"
            sizes = _Traces()
            try:
                states = _trace_grouped(lens, frac, wl, sizes)
            except Exception:  # noqa: BLE001 - the three traces below judge it
                states = None
            if states is not None:
                out.merge_radii(sizes.radii)
            else:
                states = []
                try:
                    for run in _bundles(lens, frac, wl):
                        state = _bundle_state(run())
                        # the surface record belongs to the trace just run
                        out.add_radii(lens, state[0])
                        alive, clipped, bad = state
                        states.append((alive, clipped, bad or lost_rays(lens).any()))
                except Exception as exc:  # noqa: BLE001 - any error is a failed trace
                    text = (
                        f"tracing raised {type(exc).__name__} at {where}: "
                        f"{str(exc)[:120]}"
                    )
                    out.failures.append(Check("trace_error", "fail", text))
                    out.complete = False
                    continue
            if not all(s[0].all() for s in states):
                out.complete = False
            if any(s[2] for s in states):
                text = (
                    "non-finite image-plane position or direction on an unclipped ray "
                    f"at {where}"
                    " (TIR or a missed surface)"
                )
                out.failures.append(Check("trace_nonfinite", "fail", text))
            elif not any(s[0].any() for s in states):
                out.failures.append(
                    Check("field_blocked", "fail", f"every ray is blocked at {where}")
                )
            elif abs(wl - primary) < 1e-12:
                out.vignetted[frac] = float(states[2][1].mean())
    return out


def _aimed_radii(
    lens: Optic, wavelengths: Sequence[float], primary: float
) -> tuple[dict[int, float], bool, str | None]:
    """Trace a copy of the lens with robust ray aiming, which fills the real stop.

    Paraxial aiming can miss the stop off axis, so that its beam can be narrower
    or wider than the one that fills the stop.

    Args:
        lens: The lens, aimed with the paraxial method. It is not modified.
        wavelengths: Its wavelengths in um.
        primary: Its primary wavelength in um.

    Returns:
        The semi-diameters per surface, whether no ray was lost, and None; or,
        when the lens could not be copied, aimed or traced, no sizes, False and the
        ``real_aiming`` warning.
    """
    cause = ""
    try:
        aimed = copy.deepcopy(lens)
        aimed.ray_tracer.set_aiming("robust")
        traces = _trace_all(aimed, wavelengths, primary)
    except Exception as exc:  # noqa: BLE001 - never the check's own failure
        why = f"{type(exc).__name__}: {str(exc)[:120]}"
    else:
        if not traces.failures:
            return traces.radii, traces.complete, None
        why = traces.failures[0].why
        cause = (
            "Either the beam is blocked, misses a surface or is totally reflected "
            "in the real lens, or the aiming did not converge. "
        )
    return (
        {},
        False,
        (
            "real_aiming: the beam that fills the stop could not be traced "
            f"({why}). {cause}The sizes here are those of the paraxial aiming, whose "
            "beam can be narrower. Tell the user."
        ),
    )


def _point(x: float, y: float, skew: bool) -> str:
    """A height in mm as the ``image_height`` warning writes it; -0.0 as 0."""
    if skew:
        return f"({x + 0.0:.4g}, {y + 0.0:.4g})"
    return f"{y + 0.0:.4g}"


def _height_note(lens: Optic) -> str | None:
    """Say when a field by real image height lands at another height.

    With real ray aiming, Optiland 0.7.1 finds the object field of such a height
    with the chief ray through the paraxial pupil, so the traced chief ray can
    land elsewhere.

    Args:
        lens: The lens. It is not modified.

    Returns:
        The ``image_height`` warning, or None. A lens with fields of another type,
        with paraxial aiming or with no height above 1e-9 mm is not traced.
    """
    if _field_type(lens) != "RealImageHeightField":
        return None
    if lens.ray_tracer.ray_aiming_config["mode"] == "paraxial":
        return None
    wanted = [(_f(field.x), _f(field.y)) for field in lens.fields]
    largest = max((math.hypot(x, y) for x, y in wanted), default=0.0)
    # so small that the squares and the bound would underflow
    if largest <= 1e-9:
        return None
    try:
        coords = np.array(lens.fields.get_field_coords(), dtype=float)
        pupil = np.zeros(len(coords))
        rays = lens.trace_generic(
            Hx=coords[:, 0],
            Hy=coords[:, 1],
            Px=pupil,
            Py=pupil,
            wavelength=lens.primary_wavelength,
        )
        landed = list(zip(wanted, _arr(rays.x), _arr(rays.y), strict=True))
    except Exception as exc:  # noqa: BLE001 - a warning, never the check's failure
        return (
            "image_height: the heights the fields reach could not be checked "
            f"({type(exc).__name__}: {str(exc)[:120]}). Tell the user."
        )
    worst, over, lost = None, 1.0, 0
    for (x, y), at_x, at_y in landed:
        miss = math.hypot(at_x - x, at_y - y)
        if not math.isfinite(miss):
            lost += 1
            continue
        # the second part keeps a field near the axis quiet
        ratio = miss / (0.005 * math.hypot(x, y) + 0.0005 * largest)
        if ratio > over:
            worst, over = (x, y, at_x, at_y, miss), ratio
    if worst is None:
        if not lost:
            return None
        heights, their = ("height", "its") if lost == 1 else ("heights", "their")
        return (
            f"image_height: the {heights} of {lost} of {len(wanted)} fields could not "
            f"be checked: {their} chief ray does not come through. Tell the user."
        )
    x, y, at_x, at_y, miss = worst
    skew = max(abs(x), abs(at_x)) > 1e-6 * largest
    size = math.hypot(x, y)
    if size:
        share = 100.0 * miss / size
        off = f"{share:.2g} %" if share < 10 else f"{share:.0f} %"
    else:
        off = f"{miss:.4g} mm"
    return (
        "image_height: with real ray aiming, fields by real image height land at "
        f"other heights than asked here. The worst: asked {_point(x, y, skew)} mm, "
        f"reached {_point(at_x, at_y, skew)} mm ({off} off). What the rays say about "
        "this lens is for the heights reached. Fields by angle, or by object height "
        "for a near object, do not have this; a criteria file must then name the "
        "same field type. Tell the user."
    )


def _axial_judged(lens: Optic) -> bool:
    """Whether the three axial rays of a lens say how wide its beam is.

    Not when a surface up to and with the stop is decentered, tilted or placed in a
    coordinate system of its own. With a field by real image height the axial ray
    is the one that meets the image at 0, so there every surface counts.
    """
    end = lens.surfaces.stop_index + 1
    if _field_type(lens) == "RealImageHeightField":
        end = None
    return all(
        cs.reference_cs is None
        and all(_f(v) == 0.0 for v in (cs.x, cs.y, cs.rx, cs.ry, cs.rz))
        for cs in (s.geometry.cs for s in lens.surfaces.surfaces[:end])
    )


def _axial_share(lens: Optic) -> float | None:
    """Return how much of the axial beam the aperture asks for fills the stop.

    Real ray aiming takes the radius of the stop from the real marginal ray. Where
    the edge of the pupil folds back, that ray lands near the centre of the stop,
    and the narrow beam that fills such a stop traces without a lost ray. So the
    rays of the field (0, 0) at Py = 0, 1 and -1 are aimed with robust aiming,
    whatever aiming the lens has, and taken to the plane of the entrance pupil.

    Two limits: a lens with a pupil at or behind its object, or at infinity, is
    not judged; and vignetting factors are not known to the aimer.

    Args:
        lens: The lens. Its rays stay on the surfaces up to the stop, and the
            ``EPD`` and ``EPL`` of its paraxial object are set to their methods.

    Returns:
        The larger distance of the two outer rays from the middle one over half
        the entrance pupil diameter; 1 for a sound lens. None when the lens is
        not judged, or when anything raises or is not finite.
    """
    try:
        if not _axial_judged(lens):
            return None
        rays = create_ray_aimer("robust", lens).aim_rays(
            (0.0, 0.0),
            _f(lens.primary_wavelength),
            (be.zeros(3), be.array([0.0, 1.0, -1.0])),
        )
        x, y, z, across, up, along = (_arr(v) for v in rays)
        reach = np.zeros(3)
        if math.isfinite(object_distance(lens)):
            reach = _f(lens.paraxial.entrance_pupil_axial_position()) - z
            if not (reach > 0.0).all():
                return None
        if not (along > 0.0).all():
            return None
        x, y = x + across / along * reach, y + up / along * reach
        wide = np.hypot(x[1:] - x[0], y[1:] - y[0])
        asked = abs(_f(lens.paraxial.EPD()))
        if not math.isfinite(asked):  # a share of 0 would call such a lens narrow
            return None
        share = 2.0 * float(wide.max()) / asked
    except Exception:  # noqa: BLE001 - what a broken lens does, the traces say
        return None
    return share if math.isfinite(share) else None


@dataclass(frozen=True)
class Beams:
    """What the rays of one lens say, so that it can be judged more than once.

    Attributes:
        failures: One failing check per field and wavelength that did not trace.
        vignetted: The share of pupil rays lost per traced field, at the primary
            wavelength, of the lens's own aiming.
        radii: The semi-diameter in mm per surface of the beam that fills the
            real stop, as ``verify_system`` judges with it; None when a trace
            failed.
        aiming_note: The ``real_aiming`` warning, when the beam that fills the
            stop of a lens with paraxial aiming could not be traced; else None.
        height_note: The ``image_height`` warning, when a field by real image
            height lands at another height or cannot be checked; else None, also
            when a trace failed.
        telecentric_note: The ``telecentric`` warning, when the stop of a lens
            set as telecentric in object space does not make it so; else None.
        axial_share: How much of the axial beam the aperture asks for fills the
            stop, with robust aiming; None when a trace failed or the lens is not
            judged.
    """

    failures: tuple[Check, ...]
    vignetted: Mapping[float, float]
    radii: Mapping[int, float] | None
    aiming_note: str | None
    height_note: str | None = None
    telecentric_note: str | None = None
    axial_share: float | None = None


def _beams(lens: Optic) -> Beams:
    """Trace a lens that passed the early checks of ``verify_system``.

    The sizes of a second trace that lost no ray stand in place of the lens's own;
    of one that lost a ray, each surface has the larger of the two.
    """
    wavelengths = [float(w) for w in lens.wavelengths.get_wavelengths()]
    # first: it leaves rays on the surfaces up to the stop, which the traces replace
    share = _axial_share(lens)
    traces = _trace_all(lens, wavelengths, float(lens.primary_wavelength))
    radii = None if traces.failures else traces.radii
    aiming_note = None
    if radii is not None and lens.ray_tracer.ray_aiming_config["mode"] == "paraxial":
        real, complete, aiming_note = _aimed_radii(
            lens, wavelengths, float(lens.primary_wavelength)
        )
        radii = dict(radii)
        for k, size in real.items():
            # a beam with lost rays does not say how wide the full one is
            radii[k] = size if complete else max(radii.get(k, 0.0), size)
    return Beams(
        tuple(traces.failures),
        MappingProxyType(dict(traces.vignetted)),
        None if radii is None else MappingProxyType(dict(radii)),
        aiming_note,
        None if traces.failures else _height_note(lens),
        _telecentric_note(lens),
        None if traces.failures else share,
    )


@on_numpy
def trace_beams(lens: Optic) -> Beams | None:
    """Trace a lens once, for one or more calls of ``verify_system``.

    Args:
        lens: The lens to trace. It is not modified.

    Returns:
        What its rays say, or None when ``verify_system`` would answer before it
        traces: ``check_system`` fails, or the lens is outside the supported scope.
    """
    if _check_system_checks(lens)[0] or _scope_problems(lens):
        return None
    return _beams(lens)


@on_numpy
def traced_semi_diameters(lens: Optic) -> tuple[dict[int, float], bool]:
    """Measure how far out on each surface the rays of a lens come through.

    It traces the fields, wavelengths and rays of :func:`trace_beams`, on any
    lens: the scope of ``verify_system`` is not asked, and a field that does not
    trace costs its own rays only. With paraxial aiming a copy is traced with
    robust aiming too: its sizes stand alone when it lost no ray and failed
    nowhere, else each surface has the larger of the two.

    Args:
        lens: The lens. It is not modified.

    Returns:
        The largest height in mm per surface of the rays that came through, and
        whether every field and wavelength could be traced, by both traces.
    """
    lens = copy.deepcopy(lens)
    wavelengths = [float(w) for w in lens.wavelengths.get_wavelengths()]
    primary = float(lens.primary_wavelength)
    own = _trace_all(lens, wavelengths, primary)
    radii = dict(own.radii)
    whole = not own.failures
    if lens.ray_tracer.ray_aiming_config["mode"] == "paraxial":
        try:
            aimed = copy.deepcopy(lens)
            aimed.ray_tracer.set_aiming("robust")
            real = _trace_all(aimed, wavelengths, primary)
        except Exception:  # noqa: BLE001 - the own sizes, said to be short
            return radii, False
        whole = whole and not real.failures
        alone = real.complete and not real.failures
        for k, size in real.radii.items():
            radii[k] = size if alone else max(radii.get(k, 0.0), size)
    return radii, whole


def _glass_slabs(lens: Optic) -> list[int]:
    """Indices of surfaces followed by a non-air medium (each slab's front surface)."""
    wl = lens.primary_wavelength
    surfaces = lens.surfaces.surfaces
    return [
        k
        for k in range(1, len(surfaces) - 1)
        if not _is_air(surfaces[k].material_post, wl)
    ]


def _count_elements(lens: Optic, slabs: list[int]) -> int:
    """Air-spaced glass groups: a cemented doublet counts once."""
    return sum(1 for n, k in enumerate(slabs) if n == 0 or slabs[n - 1] != k - 1)


def _rim_edge(
    surfaces: Sequence, k: int, short: int, t: float, sags: tuple[float, float]
) -> float | None:
    """Edge thickness of an element with a flat rim on a face that ends early.

    Args:
        surfaces: The lens's surfaces.
        k: The front surface of the element.
        short: The one of ``k`` and ``k + 1`` that has no sag at the common height.
        t: Centre thickness.
        sags: The own size of ``short`` and the other face's sag at the common
            height.

    Returns:
        The smaller of the thickness at the own size and at the common height; NaN
        when one of them is not finite; None when ``short`` has no sag at its own
        size or does not make the glass thicker outwards there.
    """
    own, far = sags
    back_is_short = short == k + 1
    flat = _f(surfaces[short].geometry.sag(0.0, own))
    hollow = flat > 0.0 if back_is_short else flat < 0.0
    if not (math.isfinite(flat) and hollow):
        return None
    near = _f(surfaces[k if back_is_short else k + 1].geometry.sag(0.0, own))
    if back_is_short:
        at_own, at_height = t + flat - near, t + flat - far
    else:
        at_own, at_height = t + near - flat, t + far - flat
    if not (math.isfinite(at_own) and math.isfinite(at_height)):
        return math.nan
    return min(at_own, at_height)


def _common_edge(
    surfaces: Sequence, k: int, t: float, height: float
) -> tuple[float, int | None, float]:
    """Edge thickness of an element with both faces read at one height.

    Args:
        surfaces: The lens's surfaces.
        k: The front surface of the element.
        t: Centre thickness.
        height: The height both faces are read at.

    Returns:
        The edge thickness, not finite when a face has no finite sag there; the
        one of ``k`` and ``k + 1`` without one when exactly one has none, else
        None; and the other face's sag, NaN when there is no such face.
    """
    front = _f(surfaces[k].geometry.sag(0.0, height))
    back = _f(surfaces[k + 1].geometry.sag(0.0, height))
    edge = t + back - front
    if math.isfinite(edge) or math.isfinite(front) == math.isfinite(back):
        return edge, None, math.nan
    if math.isfinite(front):
        return edge, k + 1, front
    return edge, k, back


@on_numpy
def element_edge(
    lens: Optic, k: int, sizes: Mapping[int, float]
) -> tuple[float | None, int | None]:
    """Edge thickness of one element at these beam sizes, as ``verify_system``.

    Both faces are read at the larger of their two sizes. A face without a sag
    there takes a flat rim at its own size.

    Args:
        lens: The lens. It is not modified.
        k: The front surface of the element.
        sizes: Surface index to the semi-diameter in mm of its beam.

    Returns:
        The edge thickness in mm, None when the one face without a sag can take
        no rim; and that face, None when neither or both faces are without a sag.
        With both the thickness is not finite.
    """
    surfaces = lens.surfaces.surfaces
    t = _f(surfaces[k].thickness)
    height = max(sizes.get(k, 0.0), sizes.get(k + 1, 0.0))
    edge, short, far = _common_edge(surfaces, k, t, height)
    if short is not None:
        edge = _rim_edge(surfaces, k, short, t, (sizes.get(short, 0.0), far))
    return edge, short


def _rim_warning(
    surfaces: Sequence, k: int, short: int, height: float, own: float, edge: float
) -> str:
    radius = getattr(surfaces[short].geometry, "radius", None)
    bracket = ""
    if radius is not None and math.isfinite(_f(radius)):
        bracket = f" (radius {abs(_f(radius)):.2f} mm)"
    other = k if short == k + 1 else k + 1
    return (
        f"edge_rim: the element at surface {k} is judged with a flat rim: surface "
        f"{short}{bracket} ends before the {height:.2f} mm of surface {other}; its "
        f"own beam needs {own:.2f} mm. Edge with the rim {edge:.2f} mm. Tell the "
        "user."
    )


@dataclass(frozen=True)
class Rim:
    """The mounting rim of the elements: how far a glass goes beyond its beam.

    Attributes:
        margin_mm: What the rim adds to the semi-diameter of the beam, in mm.
        ratio: The clear part of the diameter, above 0 and at most 1.
    """

    margin_mm: float = 0.0
    ratio: float = 1.0

    def to_dict(self) -> dict[str, float]:
        """The two numbers, as answers and files of ours hold them."""
        return {"margin_mm": self.margin_mm, "ratio": self.ratio}

    def size(self, beam: float) -> float:
        """The semi-diameter of a glass whose beam has the semi-diameter ``beam``.

        Args:
            beam: The semi-diameter of the beam in mm.

        Returns:
            The larger of ``beam + margin_mm`` and ``beam / ratio``.
        """
        return max(beam + self.margin_mm, beam / self.ratio)


@dataclass(frozen=True)
class RimShape:
    """The sizes of the glasses of a lens and how far out its faces are curved.

    Attributes:
        sizes: The semi-diameter in mm of each glass, by its front surface.
        cuts: Per face of a glass, the height in mm it is curved out to; it is
            flat beyond.
        rings: The hollow faces that are cut at their beam because they have no
            sag further out, with that height.
        unmade: The faces that cannot be made with these sizes, with why.
    """

    sizes: Mapping[int, float]
    cuts: Mapping[int, float]
    rings: Mapping[int, float]
    unmade: Mapping[int, str]


@on_numpy
def rim_shape(lens: Optic, radii: Mapping[int, float], rim: Rim) -> RimShape:
    """The shape of the elements of a lens at a mounting rim.

    A glass is as large as the rim makes the larger beam of its two faces. A face
    shared by two glasses is curved out to the smaller of their sizes. A hollow
    face, one that makes its glass thicker outwards, is curved out to the rim of
    its own beam at the most. Any other face is curved out to its glass's size.

    Args:
        lens: The lens. It is not modified.
        radii: Surface index to the semi-diameter in mm of its beam.
        rim: The rim; ``Rim()`` adds nothing to the beams.

    Returns:
        The sizes and cuts. A dummy, a stop with air on both sides and the other
        surfaces that bound no glass are in neither.
    """
    surfaces = lens.surfaces.surfaces
    slabs = _glass_slabs(lens)
    sizes = {k: rim.size(max(radii.get(k, 0.0), radii.get(k + 1, 0.0))) for k in slabs}
    cuts: dict[int, float] = {}
    rings: dict[int, float] = {}
    unmade: dict[int, str] = {}

    def sag(face: int, height: float) -> float:
        return _f(surfaces[face].geometry.sag(0.0, height))

    for k in sorted({face for slab in slabs for face in (slab, slab + 1)}):
        own = [slab for slab in (k - 1, k) if slab in sizes]
        beam = radii.get(k, 0.0)
        cut = min(sizes[slab] for slab in own)
        height = cut
        try:
            hollow = False
            if len(own) == 1:
                # a face without a beam and a rim without a margin: a little way out
                height = rim.size(beam) or 1e-3 * cut
                bend = sag(k, height)
                if not math.isfinite(bend):
                    height = beam
                    bend = sag(k, height)
                hollow = bend < 0.0 if own[0] == k else bend > 0.0
                if hollow:
                    cut = min(cut, rim.size(beam))
            height = cut
            if not math.isfinite(sag(k, cut)):
                if hollow and math.isfinite(sag(k, beam)):
                    cut = rings[k] = beam
                else:
                    unmade[k] = (
                        f"surface {k} ends before the rim of {cut:.2f} mm: weaken it "
                        "or give a smaller rim"
                    )
        except Exception as exc:  # noqa: BLE001 - a broken face must become a verdict
            unmade[k] = (
                f"surface {k}: sag at height {height:.3f} mm raised "
                f"{type(exc).__name__}: {str(exc)[:80]}"
            )
        cuts[k] = cut
    return RimShape(sizes, cuts, rings, unmade)


def shape_edge(
    surfaces: Sequence,
    first: int,
    last: int,
    *,
    heights: Iterable[float],
    cuts: Mapping[int, float],
) -> tuple[object, float]:
    """The smallest distance between two faces at some heights, glass or air.

    A face is curved out to its cut and flat beyond; a surface without a cut, a
    free stop, is flat. The value is a scalar of the current backend and keeps
    its slope.

    Args:
        surfaces: The lens's surfaces.
        first: The front face.
        last: The face behind it; the thicknesses between the two are summed.
        heights: The heights to read, in mm.
        cuts: The height in mm each face is curved out to, by surface.

    Returns:
        The distance in mm and the height it was found at, the smallest height
        of equal ones. A distance that is not finite comes before every other.
    """
    between = sum(surfaces[i].thickness for i in range(first, last))

    def sag(face: int, height: float) -> object:
        if face not in cuts:
            return 0.0
        return surfaces[face].geometry.sag(0.0, min(height, cuts[face]))

    found = [
        (between + sag(last, height) - sag(first, height), height)
        for height in sorted(set(heights))
    ]

    def order(item: tuple[object, float]) -> float:
        value = _f(item[0])
        return value if math.isfinite(value) else -math.inf

    return min(found, key=order)


def _shape_space(
    surfaces: Sequence,
    first: int,
    last: int,
    shape: RimShape,
    heights: Iterable[float],
) -> AirSpace:
    """The air between two faces of a shape, read at ``heights``."""
    heights = sorted(set(heights))
    t = sum(_f(surfaces[i].thickness) for i in range(first, last))
    error = "; ".join(shape.unmade[k] for k in (first, last) if k in shape.unmade)
    if not error:
        try:
            value, height = shape_edge(
                surfaces, first, last, heights=heights, cuts=shape.cuts
            )
            edge = _f(value)
        except Exception as exc:  # noqa: BLE001 - a broken face must become a verdict
            error = (
                f"air space s{first}-s{last}: sag at height {heights[-1]:.3f} mm "
                f"raised {type(exc).__name__}: {str(exc)[:80]}"
            )
        else:
            edge = edge if math.isfinite(edge) else None
            return AirSpace(first, last, t, edge, height)
    return AirSpace(first, last, t, None, heights[-1], error)


def _stop_gaps(lens: Optic) -> list[tuple[int, int]]:
    """A free stop and the nearest glass face on each side of it.

    A stop is free when the media on both its sides are air. Dummies between it
    and a glass are passed over.

    Args:
        lens: The lens. It is not modified.

    Returns:
        ``(first, last)`` per side that has a glass, one of the two the stop.
    """
    surfaces = lens.surfaces.surfaces
    wl = lens.primary_wavelength
    air = [_is_air(s.material_post, wl) for s in surfaces]
    stop = lens.surfaces.stop_index
    if not (0 < stop < len(surfaces) - 1 and air[stop - 1] and air[stop]):
        return []
    before = next((k for k in range(stop - 1, 1, -1) if not air[k - 1]), None)
    behind = next((k for k in range(stop + 1, len(surfaces) - 1) if not air[k]), None)
    found = [] if before is None else [(before, stop)]
    return found if behind is None else [*found, (stop, behind)]


def _stop_spaces(lens: Optic, shape: RimShape) -> list[AirSpace]:
    """The distance of a free stop to the glass on each side, at its face's cut."""
    surfaces = lens.surfaces.surfaces
    stop = lens.surfaces.stop_index
    return [
        _shape_space(
            surfaces,
            first,
            last,
            shape,
            [shape.cuts[first if last == stop else last]],
        )
        for first, last in _stop_gaps(lens)
    ]


def _stop_glass(space: AirSpace, stop: int) -> int:
    """The front surface of the glass a free stop's space belongs to."""
    return space.last if space.first == stop else space.first - 1


def _stop_warnings(lens: Optic, spaces: Sequence[AirSpace], rim: bool) -> list[str]:
    """One ``stop_in_glass`` warning per side on which the free stop is in the glass."""
    stop = lens.surfaces.stop_index
    where = ", at the rim" if rim else ""
    return [
        f"stop_in_glass: the free stop at surface {stop} stands in the glass of "
        f"surface {_stop_glass(s, stop)}: distance "
        f"{s.edge_mm:.4f} mm at {s.height_mm:.3f} mm{where}. Move the stop, or widen "
        "the gap on that side."
        for s in spaces
        if s.edge_mm is not None and s.edge_mm <= 0.0
    ]


def _shape_glass(
    surfaces: Sequence, k: int, shape: RimShape
) -> tuple[Check, GlassEdge]:
    """Judge the edge of one glass of a shape at a mounting rim."""
    t = _f(surfaces[k].thickness)
    size = shape.sizes[k]
    name = f"edge_thickness_s{k}"
    why = "; ".join(shape.unmade[f] for f in (k, k + 1) if f in shape.unmade)
    if not why:
        try:
            value, height = shape_edge(
                surfaces,
                k,
                k + 1,
                heights=[shape.cuts[k], shape.cuts[k + 1], size],
                cuts=shape.cuts,
            )
            edge = _f(value)
        except Exception as exc:  # noqa: BLE001 - a broken face must become a verdict
            why = (
                f"sag at height {size:.3f} mm raised {type(exc).__name__}: "
                f"{str(exc)[:80]}"
            )
        else:
            why = f"edge thickness of the element at surface {k} is not finite"
            if math.isfinite(edge):
                where = f"at {height:.3f} mm, rim {size:.3f} mm"
                found = GlassEdge(k, edge, where)
                if edge <= 0.0:
                    why = (
                        f"edge thickness {edge:.4f} mm <= 0 {where} (centre "
                        f"{t:.4f} mm, surfaces {k}-{k + 1})"
                    )
                    return Check(name, "fail", why), found
                why = f"edge thickness {edge:.4f} mm {where}"
                return Check(name, "pass", why), found
    return Check(name, "fail", why), GlassEdge(k, None, "")


def _thickness_checks(
    lens: Optic,
    slabs: list[int],
    radii: Mapping[int, float] | None,
    edges: list[GlassEdge] | None = None,
    *,
    shape: RimShape | None = None,
) -> tuple[list[Check], list[str]]:
    """Check each element's centre and edge; also the flat rims that were used.

    ``edges``, when given, gets one entry per glass, and none when ``radii`` is
    None. With the ``shape`` of a mounting rim the edges are read there.
    """
    checks: list[Check] = []
    rims: list[str] = []
    found: list[GlassEdge] = []
    surfaces = lens.surfaces.surfaces
    for k in slabs:
        t = _f(surfaces[k].thickness)
        if not t > 0.0:
            checks.append(
                Check(
                    f"center_thickness_s{k}",
                    "fail",
                    f"surface {k} glass thickness is {t:g} mm",
                )
            )
            found.append(GlassEdge(k, None, ""))
            continue
        if radii is None:
            continue
        if shape is not None:
            check, entry = _shape_glass(surfaces, k, shape)
            checks.append(check)
            found.append(entry)
            continue
        h = max(radii.get(k, 0.0), radii.get(k + 1, 0.0))
        short = None
        try:
            edge, short, far = _common_edge(surfaces, k, t, h)
            if short is not None:
                own = radii.get(short, 0.0)
                edge = _rim_edge(surfaces, k, short, t, (own, far))
        except Exception as exc:  # noqa: BLE001
            checks.append(
                Check(
                    f"edge_thickness_s{k}",
                    "fail",
                    f"sag at height {h if short is None else own:.3f} mm raised "
                    f"{type(exc).__name__}: {str(exc)[:80]}",
                )
            )
            found.append(GlassEdge(k, None, ""))
            continue
        if edge is None or not math.isfinite(edge):
            found.append(GlassEdge(k, None, ""))
            why = (
                f": the beam is larger than the radius of surface {short} allows"
                if edge is None
                else " (sag NaN)"
            )
            checks.append(
                Check(
                    f"edge_thickness_s{k}",
                    "fail",
                    f"edge thickness of the element at surface {k} is not finite{why}",
                )
            )
        else:
            where = f"at semi-diameter {h:.3f} mm"
            if short is not None:
                where = f"with a flat rim on surface {short}"
            found.append(GlassEdge(k, edge, where))
            if edge <= 0.0:
                if short is None:
                    where += f" (centre {t:.4f} mm, surfaces {k}-{k + 1})"
                checks.append(
                    Check(
                        f"edge_thickness_s{k}",
                        "fail",
                        f"edge thickness {edge:.4f} mm <= 0 {where}",
                    )
                )
                continue
            if short is not None:
                rims.append(
                    _rim_warning(surfaces, k, short, h, radii.get(short, 0.0), edge)
                )
            checks.append(
                Check(
                    f"edge_thickness_s{k}",
                    "pass",
                    f"edge thickness {edge:.4f} mm {where}",
                )
            )
    if shape is not None:
        rims = [
            f"edge_rim: surface {k} ends before its rim, so it is read with a flat "
            f"ring from {height:.2f} mm on"
            for k, height in sorted(shape.rings.items())
        ]
    if edges is not None and radii is not None:
        edges.extend(found)
    return checks, rims


def _reflective(lens: Optic) -> bool:
    """True if any surface ``1..N-2`` is reflective."""
    return any(
        getattr(getattr(s, "interaction_model", None), "is_reflective", False)
        for s in lens.surfaces.surfaces[1:-1]
    )


def _air_gaps(lens: Optic) -> list[tuple[int, int]]:
    """The first and last surface of every air space between two elements.

    A space is a maximal run of consecutive air gaps among the gaps
    ``1..N-3``, so both bounding surfaces are optical surfaces ``1..N-2``; a
    run counts only when it lies between two elements: ``k >= 2`` and neither
    bounding surface faces air (the material after ``surfaces[k - 1]`` and after
    ``surfaces[j + 1]`` are both non-air). A space bounded by the object side,
    a stop or a dummy does not count.
    """
    surfaces = lens.surfaces.surfaces
    n = len(surfaces)
    wl = lens.primary_wavelength
    found: list[tuple[int, int]] = []
    gap = 1
    while gap <= n - 3:
        if not _is_air(surfaces[gap].material_post, wl):
            gap += 1
            continue
        k = gap
        j = gap
        while j + 1 <= n - 3 and _is_air(surfaces[j + 1].material_post, wl):
            j += 1
        gap = j + 1
        last = j + 1
        if k < 2:
            continue
        if _is_air(surfaces[k - 1].material_post, wl):
            continue
        if _is_air(surfaces[last].material_post, wl):
            continue
        found.append((k, last))
    return found


def _air_spaces(
    lens: Optic,
    radii: Mapping[int, float] | None,
    *,
    shape: RimShape | None = None,
) -> list[AirSpace]:
    """Read every air space between two elements on axis and at its edge.

    ``edge = t + sag_last(0, h) - sag_first(0, h)``, ``t`` is the summed
    thickness of the space's gaps and ``h = min(radii[first], radii[last])``
    (two separate elements overlap only out to the smaller radius). Scope: sag
    is taken as monotonic over ``0..h``, so the clearance is at least
    ``min(axis, edge)``; an interior minimum of a meniscus air space is out of
    scope. With the ``shape`` of a mounting rim ``h`` is the smaller of the two
    elements' sizes, and the smallest is taken there and at the two cuts, as far
    as they lie inside ``h``.

    Args:
        lens: The lens. It is not modified.
        radii: The traced semi-diameters per surface, or ``None`` when a
            trace failed.
        shape: The shape at a mounting rim, else None.

    Returns:
        One record per space of :func:`_air_gaps`; none when a trace failed
        (``radii is None``) or when any surface ``1..N-2`` is reflective.
    """
    if radii is None or _reflective(lens):
        return []
    surfaces = lens.surfaces.surfaces
    found: list[AirSpace] = []
    for k, last in _air_gaps(lens):
        if shape is not None:
            h = min(shape.sizes[k - 1], shape.sizes[last])
            heights = [min(shape.cuts[k], h), min(shape.cuts[last], h), h]
            found.append(_shape_space(surfaces, k, last, shape, heights))
            continue
        t = sum(_f(surfaces[i].thickness) for i in range(k, last))
        h = min(radii.get(k, 0.0), radii.get(last, 0.0))
        try:
            first_sag = _f(surfaces[k].geometry.sag(0.0, h))
            last_sag = _f(surfaces[last].geometry.sag(0.0, h))
        except Exception as exc:  # noqa: BLE001
            error = (
                f"air space s{k}-s{last}: sag at height {h:.3f} mm raised "
                f"{type(exc).__name__}: {str(exc)[:80]}"
            )
            found.append(AirSpace(k, last, t, None, h, error))
            continue
        edge = t + last_sag - first_sag
        found.append(AirSpace(k, last, t, edge if math.isfinite(edge) else None, h))
    return found


def _air_space_checks(
    lens: Optic,
    radii: Mapping[int, float] | None,
    *,
    shape: RimShape | None = None,
) -> list[Check]:
    """Check the air spaces between two elements for touch or crossing.

    For a judged space the air must be more than 0 on axis and at the edge.

    Args:
        lens: The lens to check. It is not modified.
        radii: The traced semi-diameters per surface, or ``None`` when a
            trace failed.
        shape: The shape at a mounting rim, else None.

    Returns:
        One failing check per judged space whose on-axis or edge thickness is
        0 or less or cannot be read, each named ``edge_thickness_air_s{k}`` for
        the space's first surface ``k``.
    """
    checks: list[Check] = []
    for space in _air_spaces(lens, radii, shape=shape):
        k, last, t, edge = space.first, space.last, space.centre_mm, space.edge_mm
        if space.error:
            why = space.error
        elif edge is None:
            why = f"air space s{k}-s{last} edge is not finite (sag NaN)"
        elif t <= 0.0:
            why = (
                f"air space s{k}-s{last} is {t:.4f} mm on axis: the "
                "elements touch or cross at the vertex"
            )
        elif edge <= 0.0:
            at = f"semi-diameter {space.height_mm:.3f} mm"
            if shape is not None:
                size = min(shape.sizes[k - 1], shape.sizes[last])
                at = f"{space.height_mm:.3f} mm, rim {size:.3f} mm"
            why = (
                f"air space s{k}-s{last} edge {edge:.4f} mm <= 0 at {at} (air "
                f"{t:.4f} mm on axis): the elements touch or cross"
            )
        else:
            continue
        checks.append(Check(f"edge_thickness_air_s{k}", "fail", why))
    return checks


def _distance_text(distance: float) -> str:
    return "at infinity" if distance == math.inf else f"at {distance:g} mm"


def _distance_check(lens: Optic, system: SystemSpec) -> Check:
    got = object_distance(lens)
    want = system.object_distance_mm
    have = f"the object is {_distance_text(got)}"
    if want is None:
        ok = got == math.inf
        need = "as the task needs" if ok else "the task needs it at infinity"
    else:
        tol = system.object_distance_rel_tol
        ok = abs(got - want) / want <= tol  # never for a lens at infinity
        need = f"the task needs it at {want:g} mm +/- {100.0 * tol:g} %"
    return Check("match_object_distance", "pass" if ok else "fail", f"{have}, {need}")


class _NoAperture(Exception):
    """A lens without the aperture a task asks for; the message is the reason."""


def _require_pupil(value: float, what: str) -> None:
    """Raise ``_NoAperture`` for a pupil number that is not finite."""
    if math.isinf(value):
        raise _NoAperture("the entrance pupil is at infinity")
    if math.isnan(value):
        raise _NoAperture(f"the entrance pupil {what} is not finite")


def _aperture(lens: Optic, aperture_type: str) -> tuple[float, str]:
    """The lens's value of the task's kind of aperture, and what it is called."""
    of_na = lens.aperture.ap_type == "objectNA"
    if aperture_type == "objectNA":
        what = "object-side NA"
        if of_na:
            return _f(lens.aperture.value), what
        if math.isinf(object_distance(lens)):
            raise _NoAperture(
                "the lens has its object at infinity, so it has no object-side NA"
            )
        z = abs(
            _f(lens.paraxial.entrance_pupil_axial_position())
            - _f(lens.object_surface.geometry.cs.z)
        )
        # before atan2, which gives a number for infinities
        _require_pupil(z, "position")
        epd = _f(lens.paraxial.EPD())
        _require_pupil(epd, "diameter")
        if z == 0.0:
            raise _NoAperture("the entrance pupil is at the object")
        return math.sin(math.atan2(abs(epd) / 2.0, z)), what
    if of_na:
        # an F/# of 0 would say nothing of a pupil without a size
        epd = _f(lens.paraxial.EPD())
        _require_pupil(epd, "diameter")
        if epd == 0.0:
            raise _NoAperture("the entrance pupil is at the object")
    if aperture_type == "FNO":
        return _f(lens.paraxial.FNO()), "paraxial F/#"
    return _f(lens.paraxial.EPD()), "entrance pupil diameter (mm)"


def _match_checks(lens: Optic, system: SystemSpec, slabs: list[int]) -> list[Check]:
    checks: list[Check] = []

    def rel(name: str, got: float, want: float, tol: float, what: str) -> None:
        err = abs(got - want) / abs(want)
        verdict: Verdict = "pass" if err <= tol else "fail"
        checks.append(
            Check(
                name,
                verdict,
                f"{what} is {got:.5g}, the task needs {want:g} +/- {tol:.2%}",
            )
        )

    try:
        got, what = _aperture(lens, system.aperture_type)
    except _NoAperture as exc:
        checks.append(Check("match_aperture", "fail", str(exc)))
    except Exception as exc:  # noqa: BLE001 - a reading that raises fails the row
        why = f"the aperture cannot be read: {type(exc).__name__}: {str(exc)[:160]}"
        checks.append(Check("match_aperture", "fail", why))
    else:
        rel(
            "match_aperture",
            got,
            system.aperture_value,
            system.aperture_rel_tol,
            what,
        )
    rel(
        "match_field",
        _f(lens.fields.max_field),
        system.field_max,
        system.field_rel_tol,
        f"full field ({system.field_unit})",
    )
    checks.append(_distance_check(lens, system))

    tol = system.wavelength_tol_um
    have = sorted(float(w) for w in lens.wavelengths.get_wavelengths())
    want = sorted(system.wavelengths_um)
    unmatched = [w for w in want if not any(abs(w - h) <= tol for h in have)]
    extra = [h for h in have if not any(abs(w - h) <= tol for w in want)]
    # 1-to-1: a duplicated wavelength would pass a set test and double its weight
    count_ok = len(have) == len(want) and all(
        abs(h - w) <= tol for h, w in zip(have, want, strict=True)
    )
    primary_ok = (
        abs(float(lens.primary_wavelength) - system.primary_wavelength_um) <= tol
    )
    if unmatched or extra or not count_ok or not primary_ok:
        parts = []
        if not count_ok and not unmatched and not extra:
            parts.append(
                f"lens has {len(have)} wavelengths {have}, task has {len(want)} "
                "(duplicate?)"
            )
        if unmatched:
            parts.append(f"missing {unmatched}")
        if extra:
            parts.append(f"extra {extra}")
        if not primary_ok:
            parts.append(
                f"primary is {float(lens.primary_wavelength):g}, "
                f"needs {system.primary_wavelength_um:g}"
            )
        checks.append(
            Check("match_wavelengths", "fail", "wavelengths: " + "; ".join(parts))
        )
    else:
        checks.append(
            Check("match_wavelengths", "pass", f"wavelengths {have} um match")
        )

    if system.require_real_glass:
        surfaces = lens.surfaces.surfaces
        wl = lens.primary_wavelength
        bad = [
            f"surface {k} ({type(surfaces[k].material_post).__name__})"
            for k in range(1, len(surfaces) - 1)
            if not _is_air(surfaces[k].material_post, wl)
            and not isinstance(surfaces[k].material_post, Material)
        ]
        if bad:
            checks.append(
                Check(
                    "real_glass",
                    "fail",
                    "model glass where a catalog glass is required: " + ", ".join(bad),
                )
            )
        else:
            checks.append(
                Check("real_glass", "pass", "every glass is a catalog material")
            )
    return checks


def _verdict(checks: Sequence[Check]) -> tuple[Verdict, str]:
    bad = [c for c in checks if c.verdict != "pass"]
    if not bad:
        return "pass", "system is traceable and matches the task"
    kind: Verdict = "fail" if any(c.verdict == "fail" for c in bad) else "refused"
    return kind, "; ".join(c.why for c in bad[:3]) + (" ..." if len(bad) > 3 else "")


@on_numpy
def verify_system(
    lens: Optic,
    system: SystemSpec | None = None,
    at_least: Mapping[int, float] | None = None,
    beams: Beams | None = None,
    *,
    rim: Rim | None = None,
) -> SystemReport:
    """Check that a lens is traceable and, optionally, matches a task's system spec.

    A system whose field type is not the lens's is refused before any trace.

    The lens is read, never modified. Aperture-clipped rays (intensity 0) are vignetted,
    not failed; a ray that is non-finite while still carrying intensity is a failure,
    also when an aperture behind that place sets its intensity to 0 (see
    :func:`lost_rays`).

    Glass edges and air spaces are judged with the beam that fills the real stop: a
    lens with paraxial ray aiming is traced a second time on a copy with robust
    aiming, and when no ray of it is lost, the sizes are those of that trace, also
    where the paraxial beam is wider; when an aperture or a surface stops some of
    its rays, each surface has the larger of its two sizes. When that trace fails,
    the sizes are those of the paraxial aiming and the warning ``real_aiming`` says
    so. Every other check and the vignetted share come from the lens's own aiming.

    A lens that lets in less than 99 % of the axial beam its aperture asks for
    fails ``axial_beam``: its pupil folds back, and the beam that is traced and
    sized is the narrower one (see ``Beams.axial_share``).

    With a mounting rim the edges of the glasses and the air spaces are read on the
    shape of :func:`rim_shape`, built from those sizes. With or without one, a
    ``stop_in_glass`` warning says when a free stop stands in the glass next to it.

    Args:
        lens: The lens to verify.
        system: The aperture, field, object distance and wavelengths the lens must
            match. ``None`` skips
            the match.
        at_least: Semi-diameters in mm the surfaces have at the least, keyed by
            surface number. The edge and air-space checks use the larger of this
            and the traced value; one that is not finite or not above 0 counts as
            none. ``semi_diameters`` of the report stays what this lens's own rays,
            aimed as above, need. Not used when a trace failed.
        beams: What ``trace_beams`` gave for this lens or an equal copy of it;
            the lens is then not traced again. ``None`` traces it here. The
            answers that need no trace come first, with or without beams.
        rim: The mounting rim; None takes ``system.rim``. A lens with a mirror
            is refused with one.

    Returns:
        A report whose verdict is ``"pass"``, ``"fail"`` (the lens is broken or does not
        match) or ``"refused"`` (outside the supported scope, so nothing was judged).
    """
    rim = rim or getattr(system, "rim", None)
    fails, notes = _check_system_checks(lens)
    if fails:
        verdict, why = _verdict(fails)
        return SystemReport(
            verdict,
            why,
            tuple(fails),
            tuple(notes),
            MappingProxyType({}),
            MappingProxyType({}),
            rim=rim,
        )

    why = scope_refusal(lens, system, rim=rim)
    if why is not None:
        return SystemReport(
            "refused",
            why,
            (Check("scope", "refused", why),),
            tuple(notes),
            MappingProxyType({}),
            MappingProxyType({}),
            rim=rim,
        )

    field_type = _FIELD_TYPES[_field_type(lens)]
    if system is not None and system.field_type != field_type:
        why = (
            f"the lens has its fields by {field_type.replace('_', ' ')}, the task by "
            f"{system.field_type.replace('_', ' ')}"
        )
        why += (
            "; use a criteria file with the lens's field type, or change the lens's "
            "field type"
        )
        return SystemReport(
            "refused",
            why,
            (Check("scope", "refused", why),),
            tuple(notes),
            MappingProxyType({}),
            MappingProxyType({}),
            rim=rim,
        )

    checks: list[Check] = [
        Check(
            "scope",
            "pass",
            f"{field_type.replace('_', ' ')} field, EPD, imageFNO or objectNA "
            f"aperture, object "
            f"{_distance_text(object_distance(lens))}",
        )
    ]
    if beams is None:
        beams = _beams(lens)
    slabs = _glass_slabs(lens)

    if beams.failures:
        checks.extend(beams.failures)
    else:
        checks.append(
            Check(
                "trace",
                "pass",
                "all traced rays are finite and every traced field (0, 0.7, 1.0) is "
                "open",
            )
        )
    share = beams.axial_share
    if share is not None and share < _AXIAL_LEAST:
        checks.append(
            Check(
                "axial_beam",
                "fail",
                f"on the axis the beam that fills the stop is only {share:.1%} of the "
                "one the aperture asks for: take a smaller aperture, or put the stop "
                "further forward, or less power in front of it",
            )
        )
    radii = beams.radii
    sizes = radii
    if radii is not None and at_least:
        sizes = dict(radii)
        for k, size in at_least.items():
            if math.isfinite(size) and size > sizes.get(k, 0.0):
                sizes[k] = size
    # without a rim the shape is that of the beams, for the free stop alone
    shape = None
    stops: list[AirSpace] = []
    asked = sizes is not None and not _reflective(lens)
    if asked and (rim is not None or _stop_gaps(lens)):
        blade = rim_shape(lens, sizes, rim or Rim())
        stops = _stop_spaces(lens, blade)
        shape = None if rim is None else blade
    at_rim = {} if shape is None else {"shape": shape}
    glass_edges: list[GlassEdge] = []
    glass_checks, rims = _thickness_checks(lens, slabs, sizes, glass_edges, **at_rim)
    checks.extend(glass_checks)
    checks.extend(_air_space_checks(lens, sizes, **at_rim))
    if system is not None:
        checks.extend(_match_checks(lens, system, slabs))

    warns = list(notes)
    for frac, share in sorted(beams.vignetted.items()):
        if share > 0.0:
            warns.append(
                f"vignetting: field {frac:.1f} loses {share:.1%} of the pupil rays "
                "(zero intensity at the image) at the primary wavelength"
            )
    if lens.surfaces.stop_index == 1 and _count_elements(lens, slabs) > 1:
        warns.append(
            "stop_on_first_surface: the aperture stop is on the first optical surface "
            "of a "
            "multi-element system; move it inside the lens or justify it"
        )
    warns.extend(rims)
    warns.extend(_stop_warnings(lens, stops, rim is not None))
    if beams.aiming_note is not None:
        warns.append(beams.aiming_note)
    if beams.height_note is not None:
        warns.append(beams.height_note)
    if beams.telecentric_note is not None:
        warns.append(beams.telecentric_note)

    verdict, why = _verdict(checks)
    if beams.telecentric_note is not None and any(
        c.name.startswith("edge_thickness") and c.verdict == "fail" for c in checks
    ):
        why = _TELECENTRIC_EDGES + why
    semi = MappingProxyType(dict(sorted((radii or {}).items())))
    return SystemReport(
        verdict,
        why,
        tuple(checks),
        tuple(warns),
        MappingProxyType(dict(beams.vignetted)),
        semi,
        tuple(glass_edges),
        tuple(_air_spaces(lens, sizes, shape=shape)),
        rim,
        () if rim is None else tuple(stops),
    )


def largest_semi_diameters(
    radii: Iterable[Mapping[int, float] | None],
) -> dict[int, float]:
    """Merge the semi-diameters of several beams: an element has only one size.

    Args:
        radii: The semi-diameters per surface, one mapping per position of a
            zoom: the ``radii`` of its :class:`Beams`, or the ``semi_diameters``
            of its report.

    Returns:
        The largest semi-diameter in mm per surface over all of them. A position
        that is None or empty (not traced, or a failed trace) adds nothing.
    """
    sizes: dict[int, float] = {}
    for own in radii:
        for surface, size in (own or {}).items():
            sizes[surface] = max(sizes.get(surface, 0.0), size)
    return sizes
