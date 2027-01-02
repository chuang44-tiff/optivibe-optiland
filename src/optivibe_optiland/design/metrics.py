"""Metric definitions measured on a lens through Optiland's public API.

``measure`` returns a value with the basis it was measured on, or ``value=None`` and
a reason when it cannot stand behind a number: a refused metric is never a zero and
never a guess.
"""

from __future__ import annotations

import itertools
import math
import numbers
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import optiland.backend as be
from optiland.distribution import GaussianQuadrature
from optiland.optimization.operand.ray import RayOperand
from optiland.psf import MMDFTPSF
from optiland.utils import get_working_FNO
from optiland.wavefront import Wavefront

from optivibe_optiland.design.criteria import SCALAR_METRICS, Criterion, SystemSpec
from optivibe_optiland.design.fold import FOLD_FIX, fold_note
from optivibe_optiland.design.result import on_numpy
from optivibe_optiland.design.verify import (
    Rim,
    _air_gaps,
    _glass_slabs,
    _reflective,
    _stop_gaps,
    _stop_glass,
    field_within_tolerance,
    in_air,
    lost_rays,
    object_distance,
    verify_system,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from optiland.optic import Optic
    from optiland.rays import RealRays

    from optivibe_optiland.design.result import AirSpace, SystemReport

__all__ = [
    "Measurement",
    "MetricRefused",
    "chief_ray_color_spread",
    "measure",
    "polychromatic_mtf",
    "rms_spot_polychromatic",
    "rms_wfe_by_wavelength",
    "rms_wfe_polychromatic",
    "working_fno",
]


# Polychromatic MTF: pupil samples across, and the second try for a wide blur
# or few lit samples.
_PSF_RAYS = 128
_PSF_MAX_RAYS = 256
_BLUR_RINGS = 12
_MAX_BLUR_RATIO = 0.8  # blur over PSF window, before MTF is doubted
_MIN_LIT = 32  # lit pupil samples across, under which there is no MTF
_PUPIL_RINGS = 12  # of the Gaussian quadrature of the RMS metrics
_INDEX_TOL = 1e-9  # image-space index, a wavelength against the primary
_RING_RAYS = 360
_NEAR_AXIS = 1e-10  # Optiland's RotationalDistortionModel._NEAR_AXIS
# the near-axis field of a near object: a difference of two heights needs a wider one
_NEAR_STEP = 1e-5
_MAX_COLOR_PERIODS = 0.5  # lateral color, in line periods, before MTF is doubted
_UNRELIABLE_MTF = "this tangential MTF is unreliable and can read far too high"
_LATERAL_COLOR = "lateral color"  # the kinds of an unreliable MTF, in this order
_BLUR = "blur"
# what a grid row says of the other fields, by kind
_OTHER_FIELDS = {
    _LATERAL_COLOR: f"lateral color over {_MAX_COLOR_PERIODS:g} line period",
    _BLUR: f"blur over {_MAX_BLUR_RATIO:g} of the PSF window",
}
_FNO_CAP = 10000.0  # get_working_FNO gives no F/# above it
_MAX_CONE_SPREAD = 0.01  # of the sines of the rim rays, over which there is no F/#
_SKIP_ZERO = frozenset({"distortion_pct", "lateral_color_um", "relative_illumination"})


@dataclass(frozen=True)
class Measurement:
    """A measured metric value and how it was obtained.

    Attributes:
        value: The measured number, or ``None`` when the metric was refused.
        basis: What was measured: field, wavelength, sampling and any clamp applied.
        why: The reason for a refusal; empty when ``value`` is set.
        unreliable: Why an ``mtf_poly`` value cannot be trusted (lateral color,
            or a blur too wide for the PSF window), else empty. ``value`` stays
            the measured number.
        fix: The remedy, set only when the lens is folded, else empty.
        unreliable_kinds: ``"lateral color"`` and ``"blur"``, those found on any
            field measured, in this order.
    """

    value: float | None
    basis: str
    why: str = ""
    unreliable: str = ""
    fix: str = ""
    unreliable_kinds: tuple[str, ...] = ()


def pupil_quadrature() -> GaussianQuadrature:
    """Return the pupil points and area weights of the RMS values.

    Returns:
        A new 12-ring Gaussian quadrature, made on the active backend.
    """
    quadrature = GaussianQuadrature()
    quadrature.generate_points(_PUPIL_RINGS)
    return quadrature


class MetricRefused(Exception):
    """A metric that cannot be measured soundly; the message is the reason."""


@dataclass(frozen=True)
class _Doubt:
    """Why one field's value cannot be trusted; empty when it can.

    Attributes:
        reason: The reasons, joined, or "".
        kinds: The kinds of the reasons.
        excess: How far over its limit the worst of them is (1 is the limit).
    """

    reason: str = ""
    kinds: tuple[str, ...] = ()
    excess: float = 0.0


@dataclass(frozen=True)
class _PolyMTF:
    """One field's polychromatic MTF and what it was computed with.

    Attributes:
        t: Tangential MTF.
        s: Sagittal MTF.
        window: The smallest PSF window of the wavelengths, in um.
        rays: Pupil samples across.
        blur: Blur in um of the wavelength with the largest ``ratio``.
        blur_window: PSF window in um of that wavelength.
        ratio: ``blur`` over ``blur_window``.
        beyond: Whether every wavelength is at or above its limit frequency, so
            that the MTF is exactly 0.
    """

    t: float
    s: float
    window: float
    rays: int
    blur: float
    blur_window: float
    ratio: float
    beyond: bool


def _f(value: object) -> float:
    return float(np.ravel(be.to_numpy(value))[0])


def _arr(value: object) -> np.ndarray:
    return np.asarray(be.to_numpy(value), dtype=float).ravel()


def _num(x: float) -> str:
    return f"{x:.4g}"


def _hy_for(lens: Optic, system: SystemSpec, fraction: float) -> tuple[float, str]:
    """Map a fraction of the brief's full field to the lens's normalized Hy."""
    max_field = _f(lens.fields.max_field)
    if not max_field > 0.0:
        raise MetricRefused(
            "the lens has no off-axis field, so a fraction of the field has no meaning"
        )
    hy = fraction * system.field_max / max_field
    unit = system.field_unit
    note = ""
    if hy > 1.0:
        if not field_within_tolerance(max_field, system):
            raise MetricRefused(
                f"fraction {_num(fraction)} of {system.field_max:g} {unit} needs Hy = "
                f"{hy:.6g}, "
                f"past the lens's own field ({max_field:g} {unit}) and outside the "
                f"{system.field_rel_tol:g} field tolerance"
            )
        note = f" (clamped from Hy = {hy:.6g}; the lens is within the field tolerance)"
        hy = 1.0
    return (
        hy,
        f"Hy = {_num(hy)} (fraction {_num(fraction)} of {system.field_max:g} "
        f"{unit}){note}",
    )


def _weights(lens: Optic, system: SystemSpec) -> list[tuple[float, float]]:
    """(wavelength, normalized system weight) per lens wavelength, 1-to-1."""
    lens_wls = [float(w) for w in lens.wavelengths.get_wavelengths()]
    if len(lens_wls) != len(system.wavelengths_um):
        raise MetricRefused(
            f"the lens has {len(lens_wls)} wavelengths and the system "
            f"{len(system.wavelengths_um)}"
        )
    pairs = []
    used: set[int] = set()
    for wl in lens_wls:
        idx = [
            j
            for j, w0 in enumerate(system.wavelengths_um)
            if abs(w0 - wl) <= system.wavelength_tol_um
        ]
        if not idx:
            raise MetricRefused(
                f"lens wavelength {wl:g} um is not in the system's wavelength set"
            )
        if idx[0] in used:
            raise MetricRefused(f"lens wavelength {wl:g} um is duplicated")
        used.add(idx[0])
        pairs.append((wl, system.wavelength_weights[idx[0]]))
    total = sum(w for _, w in pairs)
    if not total > 0.0:
        raise MetricRefused("the wavelength weights sum to zero")
    return [(wl, w / total) for wl, w in pairs]


def _chief(lens: Optic, hy: float, wavelength: float) -> tuple[float, float]:
    ray = lens.trace_generic(Hx=0.0, Hy=hy, Px=0.0, Py=0.0, wavelength=wavelength)
    x, y, i = _f(ray.x), _f(ray.y), _f(ray.i)
    if not (math.isfinite(x) and math.isfinite(y) and i > 0.0):
        raise MetricRefused(
            f"the chief ray is lost at Hy = {_num(hy)}, wavelength {wavelength:g} um"
        )
    return x, y


@on_numpy
def chief_ray_color_spread(lens: Optic) -> float | None:
    """Largest distance between two colors' chief rays at the image, over the fields.

    Only the wavelengths with a weight above 0 are traced; every field is, whatever
    its weight.

    Args:
        lens: The lens to trace.

    Returns:
        The distance in um, or None with fewer than two such wavelengths, without a
        field, or when one of the chief rays is lost.
    """
    group = lens.wavelengths
    colors = [
        float(wavelength)
        for wavelength, weight in zip(
            group.get_wavelengths(), group.weights, strict=True
        )
        if weight > 0.0
    ]
    if len(colors) < 2 or not lens.fields.num_fields:
        return None
    spread = 0.0
    for hx, hy in lens.fields.get_field_coords():
        points = []
        for wavelength in colors:
            ray = lens.trace_generic(hx, hy, 0.0, 0.0, wavelength)
            x, y, i = _f(ray.x), _f(ray.y), _f(ray.i)
            if not (all(map(math.isfinite, (x, y, i))) and i > 0.0):
                return None
            points.append((x, y))
        pairs = itertools.combinations(points, 2)
        spread = max(spread, *(math.dist(a, b) for a, b in pairs))
    return spread * 1000.0


def _blur(
    lens: Optic, hy: float, wavelength: float, chief: tuple[float, float]
) -> float:
    """Return the width of the square about the chief ray that holds the spot, in um.

    Args:
        lens: The lens to trace.
        hy: Normalized field coordinate of the lens (0 to 1).
        wavelength: Wavelength in um.
        chief: This wavelength's chief ray (x, y) at the image, in mm.

    Returns:
        Twice the largest distance in x or in y of a ray from the chief ray.

    Raises:
        MetricRefused: If a ray fails, or fewer than four reach the image.
    """
    rays = lens.trace(
        Hx=0.0,
        Hy=hy,
        wavelength=wavelength,
        num_rays=_BLUR_RINGS,
        distribution="hexapolar",
    )
    x, y, i = _arr(rays.x), _arr(rays.y), _arr(rays.i)
    _refuse_failed(x, y, i, lost_rays(lens), hy, wavelength)
    keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(i) & (i > 0)
    if keep.sum() < 4:
        raise MetricRefused(
            f"only {keep.sum()} rays reach the image at {wavelength:g} um"
        )
    reach = max(np.abs(x[keep] - chief[0]).max(), np.abs(y[keep] - chief[1]).max())
    return float(2000.0 * reach)


def _image_y(lens: Optic, hy: float, wavelength: float) -> float:
    """Return the chief ray's height along the image surface's own y axis, in mm.

    Optiland lays a PSF out on that axis, which is turned over on an image that
    faces a beam coming back along -z.

    Raises:
        MetricRefused: If the chief ray is lost.
    """
    _chief(lens, hy, wavelength)  # refuses a lost one
    ray = lens.trace_generic(Hx=0.0, Hy=hy, Px=0.0, Py=0.0, wavelength=wavelength)
    lens.image_surface.geometry.cs.localize(ray)
    return _f(ray.y)


def _psf(
    lens: Optic, hy: float, wavelength: float, rays: int
) -> tuple[np.ndarray, float, int]:
    """Return one wavelength's PSF over one of its periods.

    Args:
        lens: The lens to measure.
        hy: Normalized field coordinate of the lens (0 to 1).
        wavelength: Wavelength in um.
        rays: Pupil samples across.

    Returns:
        The PSF normalized to a sum of 1 (rows y, columns x), its pixel pitch in um,
        and the smaller of the numbers of pupil columns and rows that are lit.

    Raises:
        MetricRefused: If the PSF is empty or not finite.
    """
    psf = MMDFTPSF(
        lens,
        field=(0.0, hy),
        wavelength=wavelength,
        num_rays=rays,
        image_size=round(2.5 * rays),
    )
    img = np.asarray(be.to_numpy(psf.psf), dtype=float)
    total = img.sum()
    if not (np.isfinite(img).all() and total > 0.0):
        raise MetricRefused(
            f"the PSF at wavelength {wavelength:g} um is empty or non-finite"
        )
    lit = np.abs(be.to_numpy(psf.pupil)) > 0
    across = min(int(lit.any(axis=0).sum()), int(lit.any(axis=1).sum()))
    return img / total, float(psf.pixel_pitch), across


def _poly_mtf(
    lens: Optic, system: SystemSpec, hy: float, frequency_lpmm: float
) -> _PolyMTF:
    """Compute :func:`polychromatic_mtf` and what says whether to trust it."""
    colors = [(wl, weight) for wl, weight in _weights(lens, system) if weight > 0.0]
    y0 = _image_y(lens, hy, float(lens.primary_wavelength))
    offsets, blurs = [], []
    for wl, _ in colors:
        _require_no_failed_rays(lens, hy, wl)
        chief = _chief(lens, hy, wl)
        offsets.append(_image_y(lens, hy, wl) - y0)
        blurs.append(_blur(lens, hy, wl, chief))
    for rays in (_PSF_RAYS, _PSF_MAX_RAYS):
        psfs = [_psf(lens, hy, wl, rays) for wl, _ in colors]
        windows = [len(img) * pitch for img, pitch, _ in psfs]
        ratio, blur, blur_window = max(
            (blur / window, blur, window)
            for blur, window in zip(blurs, windows, strict=True)
        )
        short = [
            (wl, across)
            for (wl, _), (_, _, across) in zip(colors, psfs, strict=True)
            if across < _MIN_LIT
        ]
        if not short and ratio <= _MAX_BLUR_RATIO:
            break
    if short:
        wl, across = short[0]
        raise MetricRefused(
            f"the light fills only {across} of {rays} pupil samples across at {wl:g} um"
        )
    t = s = 0j
    beyond = True
    for (_, weight), (img, pitch, _), dy in zip(colors, psfs, offsets, strict=True):
        # above the diffraction cut-off in both directions: nothing to add
        if frequency_lpmm >= 1000.0 / (2.0 * pitch):
            continue
        beyond = False
        c = (np.arange(len(img)) - len(img) // 2) * pitch * 1e-3  # mm
        wave = np.exp(-2j * np.pi * frequency_lpmm * c)
        shift = np.exp(-2j * np.pi * frequency_lpmm * dy)
        t += weight * np.dot(img.sum(axis=1), wave) * shift
        s += weight * np.dot(img.sum(axis=0), wave)
    return _PolyMTF(
        float(abs(t)),
        float(abs(s)),
        min(windows),
        rays,
        blur,
        blur_window,
        ratio,
        beyond,
    )


@on_numpy
def polychromatic_mtf(
    lens: Optic, system: SystemSpec, hy: float, frequency_lpmm: float
) -> tuple[float, float]:
    """Polychromatic tangential and sagittal MTF at one spatial frequency.

    Each wavelength's PSF covers one of its own periods, sampled by Optiland, and is
    summed directly at the frequency. The colors are added as complex numbers with
    the system weights, the chief-ray offset from the primary chief ray as a phase;
    the MTF is the modulus of the sum. At or above half a wavelength's sampling
    frequency that wavelength adds 0. A spot wider than 0.8 of the window at 128
    pupil samples across, or fewer than 32 of them lit, is computed with 256.

    Args:
        lens: The lens to measure.
        system: Supplies the wavelength weights; a weight of 0 is not computed,
            except for the primary's chief ray.
        hy: Normalized field coordinate of the lens (0 to 1).
        frequency_lpmm: Spatial frequency in line pairs per mm.

    Returns:
        ``(tangential, sagittal)`` MTF. The value can be wrong when the spot is
        wider than 0.8 of the PSF window; :func:`measure` says so.

    Raises:
        MetricRefused: If a chief ray is lost, a ray fails, fewer than four rays
            reach the image, the PSF is empty or not finite, or fewer than 32 pupil
            samples across are lit at 256.
    """
    result = _poly_mtf(lens, system, hy, frequency_lpmm)
    return result.t, result.s


def _color_over_limit(
    lens: Optic, system: SystemSpec, hy: float, frequency_lpmm: float
) -> tuple[float, int, float] | None:
    """Measure lateral color that is too large for a polychromatic MTF.

    Args:
        lens: The lens that was measured.
        system: Supplies the wavelength weights; a weight of 0 does not count.
        hy: Normalized field coordinate of the lens (0 to 1).
        frequency_lpmm: Spatial frequency in line pairs per mm.

    Returns:
        ``(lateral color in um, wavelengths used, line periods)`` when over the
        limit, else ``None``.
    """
    wavelengths = [wl for wl, weight in _weights(lens, system) if weight > 0.0]
    if len(wavelengths) < 2:
        return None
    try:
        heights = [_chief(lens, hy, wl)[1] for wl in wavelengths]
    except MetricRefused:
        return None
    spread_mm = max(heights) - min(heights)
    periods = spread_mm * frequency_lpmm
    if periods <= _MAX_COLOR_PERIODS:
        return None
    return spread_mm * 1000.0, len(wavelengths), periods


def _mtf_poly(
    lens: Optic, system: SystemSpec, hy: float, crit: Criterion
) -> tuple[float, str, _Doubt]:
    nu = float(crit.sample["frequency_lpmm"])  # type: ignore[arg-type]
    result = _poly_mtf(lens, system, hy, nu)
    t, s = result.t, result.s
    basis = (
        f"polychromatic MTF at {nu:g} lp/mm, PSF window {result.window:.3g} um, "
        f"{result.rays} rays, T = {t:.4f}, S = {s:.4f}, graded min(T, S)"
    )
    if result.beyond:  # the 0 is exact: neither cause can make it wrong
        return 0.0, basis, _Doubt()
    reasons, kinds, excess = [], [], []
    color = _color_over_limit(lens, system, hy, nu)
    if color is not None:
        um, count, periods = color
        basis += (
            f"; lateral color {um:.3g} um = {periods:.2f} line periods "
            f"over {count} wavelengths: {_UNRELIABLE_MTF}"
        )
        reasons.append(
            f"lateral color {um:.3g} um is {periods:.2f} line periods at {nu:g} lp/mm "
            f"(limit {_MAX_COLOR_PERIODS:g})"
        )
        kinds.append(_LATERAL_COLOR)
        excess.append(periods / _MAX_COLOR_PERIODS)
    if result.ratio > _MAX_BLUR_RATIO:
        reason = (
            f"blur {result.blur:.3g} um is {result.ratio:.2f} of the "
            f"{result.blur_window:.3g} um PSF window (limit {_MAX_BLUR_RATIO:g})"
        )
        basis += f"; {reason}: this MTF is unreliable"
        reasons.append(reason)
        kinds.append(_BLUR)
        excess.append(result.ratio / _MAX_BLUR_RATIO)
    doubt = _Doubt("; ".join(reasons), tuple(kinds), max(excess, default=0.0))
    return min(t, s), basis, doubt


def _rms_without_piston_tilt(
    x: np.ndarray, y: np.ndarray, opd: np.ndarray, intensity: np.ndarray
) -> float:
    """Weighted RMS of ``opd`` without piston and x/y tilt (least squares).

    Args:
        x: Pupil x coordinates.
        y: Pupil y coordinates.
        opd: Wavefront error (any unit; the result has the same unit).
        intensity: Ray weights: the intensities, or intensity times quadrature
            weight; rays with zero or non-finite values are ignored.

    Returns:
        The weighted RMS residual.

    Raises:
        ValueError: If fewer than four usable rays remain.
    """
    x, y, opd, w = (np.asarray(a, dtype=float).ravel() for a in (x, y, opd, intensity))
    keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(opd) & np.isfinite(w) & (w > 0)
    if keep.sum() < 4:
        raise ValueError("fewer than four usable pupil rays")
    x, y, opd, w = x[keep], y[keep], opd[keep], w[keep]
    design = np.column_stack([np.ones_like(x), x, y])
    root = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(design * root[:, None], opd * root, rcond=None)
    resid = opd - design @ coef
    return float(np.sqrt(np.sum(w * resid**2) / np.sum(w)))


def _require_no_failed_rays(
    lens: Optic, hy: float, wavelength: float, what: str = "wavefront"
) -> None:
    """Refuse if rays fail (non-finite while carrying intensity), not if clipped.

    ``Wavefront`` gives every lost ray the intensity 0; a probe trace tells a failed
    ray from a clipped one. It takes 6 hexapolar rings, the last on the pupil edge,
    which the Gaussian quadrature of the RMS values (last ring at 0.995) does not
    reach.

    Args:
        lens: The lens to trace.
        hy: Normalized field coordinate of the lens (0 to 1).
        wavelength: Wavelength in um.
        what: What the refusal says would be measured: "wavefront" or "spot".

    Raises:
        MetricRefused: If a ray fails.
    """
    rays = lens.trace(
        Hx=0.0, Hy=hy, wavelength=wavelength, num_rays=6, distribution="hexapolar"
    )
    x, y, i = _arr(rays.x), _arr(rays.y), _arr(rays.i)
    _refuse_failed(x, y, i, lost_rays(lens), hy, wavelength, what)


def _refuse_failed(
    x: np.ndarray,
    y: np.ndarray,
    i: np.ndarray,
    lost: np.ndarray,
    hy: float,
    wavelength: float,
    what: str = "wavefront",
    hx: float = 0.0,
) -> None:
    """Refuse a traced bundle in which a ray failed.

    A ray failed when it is not finite at the image while it has intensity, or
    when ``lost`` (:func:`~optivibe_optiland.design.verify.lost_rays`) says so.

    The message names Hx only when it is not 0.
    """
    if (~(np.isfinite(x) & np.isfinite(y)) & (i != 0)).any() or lost.any():
        at = "" if hx == 0.0 else f"Hx = {_num(hx)}, "
        raise MetricRefused(
            f"rays at wavelength {wavelength:g} um fail (non-finite) at {at}Hy = "
            f"{_num(hy)}; the "
            f"{what} would be measured on a subset"
        )


def _quadrature_ray_failed(rays: RealRays, intensity: np.ndarray) -> bool:
    """Whether a traced ray failed, going by the intensity Wavefront gave it."""
    values = [
        _arr(value)
        for value in (rays.x, rays.y, rays.z, rays.L, rays.M, rays.N, rays.opd)
    ]
    i = _arr(rays.i)
    finite = np.isfinite(values).all(axis=0)
    return bool((((i != 0) & ~finite) | ((i > 0) & (intensity == 0))).any())


def _wfe_one(lens: Optic, hy: float, wavelength: float) -> float:
    _require_no_failed_rays(lens, hy, wavelength)
    quadrature = pupil_quadrature()
    try:
        wavefront = Wavefront(lens, [(0.0, hy)], [wavelength], _PUPIL_RINGS, quadrature)
    except ValueError as exc:
        raise MetricRefused(f"wavelength {wavelength:g} um: {exc}") from exc
    data = wavefront.get_data((0.0, hy), wavelength)
    px, py, z, intensity = (
        _arr(data.pupil_x),
        _arr(data.pupil_y),
        _arr(data.opd),
        _arr(data.intensity),
    )
    # the same trace as Wavefront's, to read the rays themselves
    rays = lens.trace(0.0, hy, wavelength, None, quadrature)
    if _quadrature_ray_failed(rays, intensity) or lost_rays(lens).any():
        raise MetricRefused(
            f"rays at wavelength {wavelength:g} um fail (non-finite) at Hy = "
            f"{_num(hy)}; the wavefront would be measured on a subset"
        )
    try:
        return _rms_without_piston_tilt(px, py, z, intensity * _arr(quadrature.weights))
    except ValueError as exc:
        raise MetricRefused(f"wavelength {wavelength:g} um: {exc}") from exc


@on_numpy
def rms_wfe_by_wavelength(lens: Optic, hy: float) -> dict[float, float]:
    """RMS wavefront error in waves per wavelength, piston and tilt removed.

    Args:
        lens: The lens to measure.
        hy: Normalized field coordinate of the lens (0 to 1).

    Returns:
        Wavelength in um (in the lens's order) mapped to RMS wavefront error in waves.

    Raises:
        MetricRefused: If too few pupil rays survive at some wavelength.
    """
    return {
        float(wl): _wfe_one(lens, hy, float(wl))
        for wl in lens.wavelengths.get_wavelengths()
    }


def _color_weights(
    lens: Optic, weights: Sequence[float] | None
) -> list[tuple[float, float]]:
    """(wavelength, weight) of the lens wavelengths whose weight is above 0."""
    wavelengths = [float(w) for w in lens.wavelengths.get_wavelengths()]
    given = lens.wavelengths.weights if weights is None else weights
    values = [float(value) for value in given]
    if len(values) != len(wavelengths):
        raise MetricRefused(
            f"weights: the lens has {len(wavelengths)} wavelengths, got "
            f"{len(values)} weights"
        )
    if not all(math.isfinite(v) and v >= 0.0 for v in values) or not any(values):
        raise MetricRefused(
            f"weights must be finite, none negative and not all 0, got {values}"
        )
    # only proportions count; v > 0 is asked first, since a share can round to 0
    largest = max(values)
    return [
        (w, v / largest) for w, v in zip(wavelengths, values, strict=True) if v > 0.0
    ]


def _chief_point(lens: Optic, hx: float, hy: float, wavelength: float) -> np.ndarray:
    """Landing point (x, y, z) of the chief ray, refused when it is lost."""
    ray = lens.trace_generic(hx, hy, 0.0, 0.0, wavelength)
    x, y, z, i = (_f(value) for value in (ray.x, ray.y, ray.z, ray.i))
    if not (all(map(math.isfinite, (x, y, z, i))) and i > 0.0):
        raise MetricRefused(
            f"the chief ray is lost at Hx = {_num(hx)}, Hy = {_num(hy)}, wavelength "
            f"{wavelength:g} um"
        )
    return np.array([x, y, z])


def _referred_wavefront(
    lens: Optic,
    hx: float,
    hy: float,
    wavelength: float,
    rings: int,
    offset: np.ndarray,
    n_image: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One wavelength's wavefront, referred to another image point.

    ``offset`` is where this wavelength's chief ray lands minus that point, in mm.

    Returns:
        OPD in waves of this wavelength, exit-pupil x and y, and weights that sum
        to 1, of the rays used.
    """
    quadrature = GaussianQuadrature()
    quadrature.generate_points(rings)
    try:
        wavefront = Wavefront(lens, [(hx, hy)], [wavelength], rings, quadrature)
    except ValueError as exc:
        raise MetricRefused(f"wavelength {wavelength:g} um: {exc}") from exc
    data = wavefront.get_data((hx, hy), wavelength)
    # the same trace as Wavefront's, to read the rays themselves
    rays = lens.trace(hx, hy, wavelength, None, quadrature)
    l_cos, m_cos, n_cos = (_arr(value) for value in (rays.L, rays.M, rays.N))
    intensity = _arr(data.intensity)
    if _quadrature_ray_failed(rays, intensity) or lost_rays(lens).any():
        raise MetricRefused(
            f"rays at wavelength {wavelength:g} um fail at Hx = {_num(hx)}, Hy = "
            f"{_num(hy)}; the wavefront would be measured on a subset"
        )
    px, py, opd = _arr(data.pupil_x), _arr(data.pupil_y), _arr(data.opd)
    weight = intensity * _arr(quadrature.weights)
    keep = weight > 0
    for values in (opd, px, py, l_cos, m_cos, n_cos):
        keep &= np.isfinite(values)
    if keep.sum() < 4:
        raise MetricRefused(
            f"fewer than four usable pupil rays at wavelength {wavelength:g} um"
        )
    along = offset @ np.array([l_cos, m_cos, n_cos])[:, keep]
    # mm along the ray, to waves of this wavelength (um)
    shifted = opd[keep] + along * n_image * 1000.0 / wavelength
    weight = weight[keep]
    if not (np.isfinite(shifted).all() and np.isfinite(weight).all()):
        raise MetricRefused(
            f"a ray at wavelength {wavelength:g} um has a weight or an OPD that is "
            "not finite"
        )
    return shifted, px[keep], py[keep], weight / weight.sum()


@on_numpy
def rms_wfe_polychromatic(
    lens: Optic,
    hx: float,
    hy: float,
    *,
    weights: Sequence[float] | None = None,
    rings: int = 6,
) -> float:
    """RMS wavefront error of all wavelengths together, in waves.

    Each wavelength's wavefront (Optiland's, sampled by Gaussian quadrature) is
    referred to one image point, where the chief ray of the lens's primary
    wavelength lands; the primary stays the reference when its own weight is 0. One
    weighted least-squares fit over all wavelengths then removes a piston per
    wavelength and one x and one y tilt, linear in the exit-pupil coordinates, for
    all of them. So lateral color counts, and longitudinal color counts as defocus
    between the wavelengths. The value is the weighted RMS of what is left; each
    wavelength's OPD is in its own waves.

    This is what OpticStudio gives for RWCE with all wavelengths. The values agree on
    a flat image, with unequal weights and on a curved image. Not compared: a tilted
    image, vignetting that differs by color.

    Args:
        lens: The lens to measure. It is not modified.
        hx: Normalized x field coordinate (-1 to 1).
        hy: Normalized y field coordinate (-1 to 1).
        weights: One weight per lens wavelength, in the lens's order; ``None``
            takes the lens's own. Only their proportions count, and a wavelength
            of weight 0 is not traced (except the primary's chief ray).
        rings: Rings of the Gaussian quadrature, an integer from 1.

    Returns:
        The RMS wavefront error in waves.

    Raises:
        MetricRefused: If the weights are of the wrong length, negative, not
            finite or all 0; ``rings`` is not an integer from 1; a chief ray is
            lost; a ray fails; fewer than four rays can be used at a wavelength;
            Optiland's ``Wavefront`` raises a ValueError; the image-space index of
            a wavelength differs from the primary's or is not finite; a used ray's
            weight or shifted OPD is not finite; the fit fails; or the result is
            not finite.
    """
    colors = _color_weights(lens, weights)
    if isinstance(rings, bool) or not isinstance(rings, numbers.Integral) or rings < 1:
        raise MetricRefused(f"rings must be an integer from 1, got {rings!r}")
    primary = float(lens.primary_wavelength)
    origin = _chief_point(lens, hx, hy, primary)
    # Wavefront uses the primary wavelength's image-space index for every color,
    # so all must share it.
    n_image = _arr(lens.surfaces.n(primary))[-1]
    blocks = []
    for wavelength, weight in colors:
        # "not <=" also refuses an index that is not finite, the primary's too
        if not abs(_arr(lens.surfaces.n(wavelength))[-1] - n_image) <= _INDEX_TOL:
            raise MetricRefused(
                f"the image-space index at {wavelength:g} um differs from the "
                f"primary's ({primary:g} um) or is not finite"
            )
        offset = _chief_point(lens, hx, hy, wavelength) - origin
        opd, px, py, share = _referred_wavefront(
            lens, hx, hy, wavelength, int(rings), offset, n_image
        )
        blocks.append((opd, px, py, weight * share))
    opd, px, py, w = (np.concatenate(column) for column in zip(*blocks, strict=True))
    color = np.repeat(np.arange(len(blocks)), [len(block[0]) for block in blocks])
    design = np.column_stack([np.eye(len(blocks))[color], px, py])
    root = np.sqrt(w)
    try:
        coef, *_ = np.linalg.lstsq(design * root[:, None], opd * root, rcond=None)
    except np.linalg.LinAlgError as exc:
        raise MetricRefused(f"the polychromatic wavefront fit failed: {exc}") from exc
    resid = opd - design @ coef
    value = float(np.sqrt(np.sum(w * resid**2) / np.sum(w)))
    if not math.isfinite(value):
        raise MetricRefused("the polychromatic wavefront error is not finite")
    return value


def _rms_wfe_poly(
    lens: Optic, system: SystemSpec, hy: float, crit: Criterion
) -> tuple[float, str]:
    weights = [weight for _, weight in _weights(lens, system)]
    value = rms_wfe_polychromatic(lens, 0.0, hy, weights=weights, rings=_PUPIL_RINGS)
    count = sum(weight > 0.0 for weight in weights)
    return value, (
        f"polychromatic RMS wavefront error over {count} "
        f"wavelength{'' if count == 1 else 's'}, about the primary chief-ray image "
        "point, piston removed per wavelength, one tilt for all, "
        f"{_PUPIL_RINGS}-ring Gaussian quadrature"
    )


def _rms_wfe(
    lens: Optic, system: SystemSpec, hy: float, crit: Criterion
) -> tuple[float, str]:
    mode = crit.sample.get("wavelength", "primary")
    if mode == "worst":
        values = rms_wfe_by_wavelength(lens, hy)
        wl_worst = max(values, key=values.__getitem__)
        detail = ", ".join(f"{wl:g}: {v:.4f}" for wl, v in values.items())
        return values[wl_worst], (
            f"RMS wavefront error, worst wavelength {wl_worst:g} um ({detail}), "
            f"{_PUPIL_RINGS}-ring Gaussian quadrature"
        )
    primary = float(lens.primary_wavelength)
    return _wfe_one(lens, hy, primary), (
        f"RMS wavefront error at {primary:g} um, piston and tilt removed, "
        f"{_PUPIL_RINGS}-ring Gaussian quadrature"
    )


@on_numpy
def rms_spot_polychromatic(
    lens: Optic,
    hx: float,
    hy: float,
    *,
    weights: Sequence[float] | None = None,
) -> float:
    """RMS spot radius of all wavelengths together, in um.

    Each wavelength is traced once on the 12-ring Gaussian quadrature of the pupil.
    The radius is taken about the one centroid of all of them, each ray weighted by
    its wavelength's weight, its pupil area and its intensity, so lateral color
    counts. A clipped ray carries no weight. The pupil edge is not traced: a ray
    that fails only between 0.995 and 1 of the pupil radius is not seen.

    Args:
        lens: The lens to measure. It is not modified.
        hx: Normalized x field coordinate (-1 to 1).
        hy: Normalized y field coordinate (-1 to 1).
        weights: One weight per lens wavelength, in the lens's order; ``None``
            takes the lens's own. Only their proportions count, and a wavelength
            of weight 0 is not traced.

    Returns:
        The RMS spot radius in um.

    Raises:
        MetricRefused: If the weights are of the wrong length, negative, not
            finite or all 0; a ray of the quadrature fails; no light reaches the
            image; or the result is not finite.
    """
    colors = _color_weights(lens, weights)
    quadrature = pupil_quadrature()
    area = _arr(quadrature.weights)
    xs, ys, ws = [], [], []
    for wavelength, weight in colors:
        rays = lens.trace(hx, hy, wavelength, None, quadrature)
        x, y, i = _arr(rays.x), _arr(rays.y), _arr(rays.i)
        _refuse_failed(x, y, i, lost_rays(lens), hy, wavelength, "spot", hx=hx)
        keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(i) & (i > 0)
        xs.append(x[keep])
        ys.append(y[keep])
        ws.append(weight * i[keep] * area[keep])
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
    if x.size == 0 or not w.sum() > 0.0:
        raise MetricRefused("no ray reaches the image")
    cx, cy = np.average(x, weights=w), np.average(y, weights=w)
    rms = float(np.sqrt(np.average((x - cx) ** 2 + (y - cy) ** 2, weights=w))) * 1000.0
    if not math.isfinite(rms):
        raise MetricRefused("the polychromatic RMS spot radius is not finite")
    return rms


def _rms_spot(
    lens: Optic, system: SystemSpec, hy: float, crit: Criterion
) -> tuple[float, str]:
    colors = _weights(lens, system)
    for wl, weight in colors:
        if weight > 0.0:
            _require_no_failed_rays(lens, hy, wl, "spot")
    rms = rms_spot_polychromatic(lens, 0.0, hy, weights=[w for _, w in colors])
    return (
        rms,
        "polychromatic RMS spot radius about the centroid, "
        f"{_PUPIL_RINGS}-ring Gaussian quadrature",
    )


def _ratio(top: float, bottom: float) -> float:
    """``top / bottom``, refused when the bottom is 0 or not finite."""
    if not (math.isfinite(bottom) and bottom != 0.0):
        raise MetricRefused("distortion: a denominator is 0 or not finite")
    return top / bottom


def _object_tan(lens: Optic) -> float:
    """tan of the object-space angle of the ray just traced, M0 / N0."""
    return _ratio(_f(lens.surfaces.M[0]), _f(lens.surfaces.N[0]))


def _near_distortion(lens: Optic, hy: float, wl: float) -> tuple[float, str]:
    """Distortion of a near object, by the chief ray's heights on object and image."""
    points = []
    for field in (0.0, _NEAR_STEP, hy):
        _, y_image = _chief(lens, field, wl)
        points.append((_f(lens.surfaces.y[0]), y_image))
    (o_c, i_c), (o_near, i_near), (o_field, i_field) = points
    magnification = _ratio(i_near - i_c, o_near - o_c)
    ideal = magnification * (o_field - o_c)
    return (
        abs(_ratio(i_field - i_c - ideal, ideal)) * 100.0,
        f"distortion against the magnification of a near-axis ray at {wl:g} um, "
        "|percent|",
    )


def _distortion(
    lens: Optic, system: SystemSpec, hy: float, crit: Criterion
) -> tuple[float, str]:
    if hy == 0.0:
        return 0.0, "distortion is defined as 0 on axis"
    wl = float(lens.primary_wavelength)
    if math.isfinite(object_distance(lens)):
        return _near_distortion(lens, hy, wl)
    # at infinity every height field is read by the angles of its rays
    by_height = type(lens.fields.field_definition).__name__ != "AngleField"
    theta_max = math.radians(_f(lens.fields.max_field))
    _, y_c = _chief(lens, 0.0, wl)
    _, y_near = _chief(lens, _NEAR_AXIS, wl)
    if by_height:
        # the lens's field is a height in mm: the angles are those of the rays
        scale = _ratio(y_near - y_c, _object_tan(lens))
    else:
        scale = (y_near - y_c) / math.tan(_NEAR_AXIS * theta_max)
    _, y_real = _chief(lens, hy, wl)
    if by_height:
        ideal = scale * _object_tan(lens)
        value = abs(_ratio(y_real - y_c - ideal, ideal)) * 100.0
    else:
        ideal = scale * math.tan(hy * theta_max)
        value = abs((y_real - y_c - ideal) / ideal) * 100.0
    return (
        value,
        f"f-tan distortion at {wl:g} um, |percent|, plate scale from a near-axis ray",
    )


def _lateral_color(
    lens: Optic, system: SystemSpec, hy: float, crit: Criterion
) -> tuple[float, str]:
    ys = [_chief(lens, hy, float(wl))[1] for wl in lens.wavelengths.get_wavelengths()]
    return (
        max(ys) - min(ys)
    ) * 1000.0, "chief-ray image height, max minus min over wavelengths"


def _chief_ray_angle(
    lens: Optic, system: SystemSpec, hy: float, crit: Criterion
) -> tuple[float, str]:
    wl = float(lens.primary_wavelength)
    _chief(lens, hy, wl)  # AOI alone gives an angle for a clipped one
    value = _f(RayOperand.AOI(lens, -1, 0.0, hy, 0.0, 0.0, wl))
    basis = (
        f"angle between the chief ray and the normal of the image surface at {wl:g} um"
    )
    medium = lens.surfaces[-2].material_post
    if not in_air(lens, medium):
        basis += f", inside the last medium of index {_num(_f(medium.n(wl)))}"
    return value, basis


def _solid_angle(lens: Optic, hy: float, wavelength: float) -> float:
    t = np.linspace(0.0, 2.0 * np.pi, _RING_RAYS, endpoint=False)
    rays = lens.trace_generic(
        Hx=np.zeros_like(t),
        Hy=np.full_like(t, hy),
        Px=np.cos(t),
        Py=np.sin(t),
        wavelength=wavelength,
    )
    ell, m, i = _arr(rays.L), _arr(rays.M), _arr(rays.i)
    if not (np.isfinite(ell).all() and np.isfinite(m).all() and np.isfinite(i).all()):
        raise MetricRefused(
            "relative illumination: the marginal ring is non-finite at Hy = "
            f"{_num(hy)} "
            "(the whole ring must be unvignetted)"
        )
    if not (i > 0.0).all():
        raise MetricRefused(
            f"relative illumination: the marginal ring is vignetted at Hy = {_num(hy)} "
            "(the whole ring must be unvignetted)"
        )
    return 0.5 * abs(float(np.dot(ell, np.roll(m, -1)) - np.dot(m, np.roll(ell, -1))))


def _relative_illumination(
    lens: Optic, system: SystemSpec, hy: float, crit: Criterion
) -> tuple[float, str]:
    wl = float(lens.primary_wavelength)
    on_axis = _solid_angle(lens, 0.0, wl)
    if not on_axis > 0.0:
        raise MetricRefused("relative illumination: the on-axis exit cone has no area")
    value = _solid_angle(lens, hy, wl) / on_axis
    return value, f"image-side projected solid angle relative to on axis at {wl:g} um"


# each returns (value, basis), and mtf_poly its _Doubt after them
_FIELD_METRICS: dict[str, Callable[[Optic, SystemSpec, float, Criterion], tuple]] = {
    "mtf_poly": _mtf_poly,
    "rms_wfe_waves": _rms_wfe,
    "rms_wfe_poly_waves": _rms_wfe_poly,
    "rms_spot_um": _rms_spot,
    "distortion_pct": _distortion,
    "lateral_color_um": _lateral_color,
    "relative_illumination": _relative_illumination,
    "chief_ray_angle_deg": _chief_ray_angle,
}


@on_numpy
def working_fno(lens: Optic) -> float:
    """The working F/# of the traced cone on axis at the primary wavelength.

    It is Optiland's ``get_working_FNO``, given only for a lens with one cone to
    speak of: the four rim rays are traced first, with the lens's own ray aiming.
    A chief ray that is blocked but traced is taken. A diverging beam has the F/#
    of its cone.

    Args:
        lens: The lens to measure.

    Returns:
        The working F/#, above 0.

    Raises:
        MetricRefused: A ray of the five is not finite or a rim ray is clipped,
            the image space is not air, the beam is collimated, the rim rays
            leave at different angles, or a reading or the trace raises.
    """
    try:
        wavelength = _f(lens.primary_wavelength)
        rays = lens.trace_generic(
            Hx=0.0,
            Hy=0.0,
            Px=be.array([0.0, 0.0, 0.0, 1.0, -1.0]),
            Py=be.array([0.0, 1.0, -1.0, 0.0, 0.0]),
            wavelength=wavelength,
        )
        coords = np.stack(
            [_arr(v) for v in (rays.x, rays.y, rays.z, rays.L, rays.M, rays.N)]
        )
        if not np.isfinite(coords).all():
            raise MetricRefused("a ray of the on-axis cone is not finite")
        if not (_arr(rays.i)[1:] > 0.0).all():
            raise MetricRefused("a marginal ray of the rim is clipped")
        spaces = (lens.surfaces[-2], lens.image_surface)
        if not all(in_air(lens, s.material_post) for s in spaces):
            raise MetricRefused("the image space is not air")
        directions = coords[3:].T
        sines = np.linalg.norm(np.cross(directions[0], directions[1:]), axis=1)
        value = math.inf
        if sines.max() > 0.0:
            value = _f(get_working_FNO(lens, (0, 0), wavelength))
        # before the spread, which the roundoff of a collimated beam would fill
        if not value < _FNO_CAP:
            raise MetricRefused("the beam is collimated")
        if (sines.max() - sines.min()) / sines.max() > _MAX_CONE_SPREAD:
            raise MetricRefused(
                "no single F/#: the rays of the rim leave at different angles"
            )
    except MetricRefused:
        raise
    except Exception as exc:
        raise MetricRefused(f"{type(exc).__name__}: {str(exc)[:160]}") from exc
    return value


def _scalar(lens: Optic, metric: str) -> tuple[float, str]:
    if metric == "efl_mm":
        return _f(lens.paraxial.f2()), "paraxial image-space focal length f2"
    if metric == "fno":
        return (
            _f(lens.paraxial.FNO()),
            "paraxial image-space F/# (focal length over entrance pupil)",
        )
    if metric == "working_fno":
        return working_fno(lens), (
            "working F/# of the traced cone on axis at "
            f"{_f(lens.primary_wavelength):g} um"
        )
    if metric == "total_track_mm":
        return _f(lens.total_track), "total track from the first surface to the image"
    if metric == "bfd_mm":
        surfaces = lens.surfaces.surfaces
        return _f(
            surfaces[-2].thickness
        ), f"thickness of surface {len(surfaces) - 2}, before the image"
    raise MetricRefused(f"unknown metric {metric!r}")


def _refuse_reflective(lens: Optic) -> None:
    if _reflective(lens):
        raise MetricRefused(
            "a surface is reflective: behind a mirror thicknesses are negative"
        )


def _spaces(lens: Optic, rim: Rim | None = None) -> list[tuple[int, int]]:
    """The air spaces of ``verify_system``; refused when there is none.

    With a mounting rim a free stop beside a glass makes one, too.
    """
    _refuse_reflective(lens)
    gaps = _air_gaps(lens)
    if rim is not None:
        gaps = gaps + _stop_gaps(lens)
    if not gaps:
        more = "" if rim is None else " and no free stop beside a glass"
        raise MetricRefused(f"the lens has no air space between two elements{more}")
    return gaps


def _thickness(lens: Optic, k: int) -> float:
    """The thickness after surface ``k``; refused when it is not finite."""
    value = _f(lens.surfaces.surfaces[k].thickness)
    if not math.isfinite(value):
        raise MetricRefused(f"the thickness of surface {k} is not finite")
    return value


def _over_stop(lens: Optic, first: int, last: int) -> str:
    inside = lens.surfaces.surfaces[first + 1 : last]
    return " over the stop" if any(s.is_stop for s in inside) else ""


def _min_center_glass(lens: Optic) -> tuple[float, str]:
    """Return the smallest centre thickness of all glasses, and where it is."""
    _refuse_reflective(lens)
    slabs = _glass_slabs(lens)
    if not slabs:
        raise MetricRefused("the lens has no glass")
    value, k = min((_thickness(lens, k), k) for k in slabs)
    return value, f"centre of the glass between surfaces {k} and {k + 1}"


def _min_center_air(lens: Optic) -> tuple[float, str]:
    """Return the smallest air on axis between two elements, and where it is."""
    value, first, last = min(
        (sum(_thickness(lens, k) for k in range(first, last)), first, last)
        for first, last in _spaces(lens)
    )
    return value, (
        f"air on axis between surfaces {first} and {last}"
        f"{_over_stop(lens, first, last)}"
    )


def _rim_basis(rim: Rim) -> str:
    """The words of a basis for a mounting rim."""
    margin = f"beam + {rim.margin_mm:g} mm"
    ratio = f"beam / {rim.ratio:g}"
    if rim.ratio == 1.0:
        return f"at a rim of {margin}"
    if rim.margin_mm == 0.0:
        return f"at a rim of {ratio}"
    return f"at a rim of the larger of {margin} and {ratio}"


def _air_name(lens: Optic, space: AirSpace, stops: Sequence[AirSpace]) -> str:
    """Which two surfaces the air of ``space`` lies between.

    ``stops`` are the spaces of the report that lie at a free stop.
    """
    stop = lens.surfaces.stop_index
    if space in stops:
        glass = _stop_glass(space, stop)
        return f"the free stop at surface {stop} and the glass of surface {glass}"
    over = _over_stop(lens, space.first, space.last)
    return f"surfaces {space.first} and {space.last}{over}"


def _min_edge_air(
    lens: Optic, report: SystemReport | None, rim: Rim | None
) -> tuple[float, str]:
    """Return the smallest air at the edge, as verify reads it.

    It is the air between two elements, and with a mounting rim also the distance
    of a free stop to the glass next to it.
    """
    _spaces(lens, rim)  # refused before any trace
    report = _traced(lens, report, rim)
    spaces = (*report.air_spaces, *report.stop_spaces)
    for space in spaces:
        if space.edge_mm is None:
            name = f"air space s{space.first}-s{space.last}"
            if rim is not None:
                name = f"air between {_air_name(lens, space, report.stop_spaces)}"
            raise MetricRefused(
                f"{name} has no edge and could be the smallest; see verify_lens"
            )
    space = min(spaces, key=lambda s: s.edge_mm)
    name = _air_name(lens, space, report.stop_spaces)
    if rim is not None:
        return space.edge_mm, (
            f"air between {name} at {space.height_mm:.3f} mm, {_rim_basis(rim)}"
        )
    return space.edge_mm, (
        f"air between {name} at semi-diameter {space.height_mm:.3f} mm, the smaller "
        "beam of the two surfaces; the elements can be larger"
    )


def _traced(lens: Optic, report: SystemReport | None, rim: Rim | None) -> SystemReport:
    """Return the system report with a trace; refused when the trace failed."""
    if report is None:
        report = verify_system(lens, rim=rim)
    if not any(c.name == "trace" and c.verdict == "pass" for c in report.checks):
        raise MetricRefused(report.why)
    return report


def _min_edge_glass(
    lens: Optic, report: SystemReport | None, rim: Rim | None
) -> tuple[float, str]:
    """Return the smallest of the glass edges of verify, and where it was read."""
    report = _traced(lens, report, rim)
    if not report.glass_edges:
        raise MetricRefused("the lens has no glass")
    for edge in report.glass_edges:
        if edge.edge_mm is None:
            raise MetricRefused(
                f"the element at surface {edge.surface} has no edge thickness and "
                "could be the thinnest; see verify_lens"
            )
    thinnest = min(report.glass_edges, key=lambda e: e.edge_mm)
    words = (
        "of the beam, a mounting rim is not included"
        if rim is None
        else _rim_basis(rim)
    )
    return thinnest.edge_mm, (
        f"edge of the element at surface {thinnest.surface}, {thinnest.where}; {words}"
    )


def _worst(
    values: list[tuple[float, float, str]], crit: Criterion
) -> tuple[float, float, str]:
    """Pick the governing (fraction, value, basis): furthest on the failing side."""
    if crit.comparator == "ge":
        return min(values, key=lambda v: v[1])
    if crit.comparator == "le":
        return max(values, key=lambda v: v[1])
    lo, hi = crit.threshold  # type: ignore[misc]
    centre = 0.5 * (lo + hi)
    return max(values, key=lambda v: abs(v[1] - centre))


@on_numpy
def measure(
    lens: Optic,
    criterion: Criterion,
    system: SystemSpec,
    *,
    report: SystemReport | None = None,
) -> Measurement:
    """Measure one criterion's metric on a lens.

    The lens is not modified. Any Optiland exception, a lost ray where the metric needs
    one, or a non-finite result refuses the measurement with the reason; it never
    raises.

    Args:
        lens: The lens to measure.
        criterion: The row to measure; its ``field_fraction`` (a fraction of the brief's
            full field), ``sample`` and ``comparator`` select what is measured.
        system: The task's system definition (full field, wavelength weights,
            and, for the two edge metrics without a report, the mounting rim).
        report: What ``verify_system`` gave for this very lens, unchanged since.
            Only ``min_edge_glass_mm`` and ``min_edge_air_mm`` read it, and
            ``None`` makes them call ``verify_system`` themselves.

    Returns:
        The measurement, with ``value=None`` and a reason in ``why`` when refused.
    """
    metric = criterion.metric
    try:
        # efl and F/# are first order along the beam; the rest need the z axis
        if metric not in ("efl_mm", "fno") and (
            metric in SCALAR_METRICS or metric in _FIELD_METRICS
        ):
            note = fold_note(lens)
            if note is not None:
                return Measurement(None, "", note, fix=FOLD_FIX)
        if metric in ("min_edge_glass_mm", "min_edge_air_mm"):
            rim = system.rim if report is None else report.rim
            fn = _min_edge_glass if metric == "min_edge_glass_mm" else _min_edge_air
            return _finish(*fn(lens, report, rim))
        if metric == "min_center_glass_mm":
            return _finish(*_min_center_glass(lens))
        if metric == "min_center_air_mm":
            return _finish(*_min_center_air(lens))
        if metric in SCALAR_METRICS:
            value, basis = _scalar(lens, metric)
            return _finish(value, basis)
        if metric not in _FIELD_METRICS:
            return Measurement(None, "", f"unknown metric {metric!r}")
        fn = _FIELD_METRICS[metric]
        if criterion.field_fraction is not None:
            hy, hy_basis = _hy_for(lens, system, criterion.field_fraction)
            value, basis, *doubt = fn(lens, system, hy, criterion)
            return _finish(value, f"{hy_basis}; {basis}", *doubt)
        fractions = [
            f for f in system.field_grid if not (f == 0.0 and metric in _SKIP_ZERO)
        ]
        results = []
        doubts = []  # (fraction, _Doubt) of the unreliable fields
        for f in fractions:
            hy, hy_basis = _hy_for(lens, system, f)
            value, basis, *doubt = fn(lens, system, hy, criterion)
            if not math.isfinite(value):
                raise MetricRefused(f"non-finite value at fraction {_num(f)}")
            results.append((f, value, f"{hy_basis}; {basis}"))
            if doubt and doubt[0].reason:
                doubts.append((f, doubt[0]))
        f, value, basis = _worst(results, criterion)
        basis = f"worst over the field grid at fraction {_num(f)}: {basis}"
        for kind, what in _OTHER_FIELDS.items():
            others = [g for g, d in doubts if g != f and kind in d.kinds]
            if others:
                basis += (
                    f"; unreliable MTF at field {', '.join(map(_num, others))}: {what}"
                )
        if not doubts:
            return _finish(value, basis)
        # The furthest over its limit, the first in grid order on a tie.
        at, worst = max(doubts, key=lambda d: d[1].excess)
        kinds = tuple(k for k in _OTHER_FIELDS if any(k in d.kinds for _, d in doubts))
        return _finish(
            value,
            basis,
            _Doubt(f"{worst.reason} at fraction {_num(at)}", kinds, worst.excess),
        )
    except MetricRefused as exc:
        return Measurement(None, "", str(exc))
    except Exception as exc:  # noqa: BLE001 - an Optiland failure refuses the row, never crashes
        return Measurement(None, "", f"{type(exc).__name__}: {str(exc)[:160]}")


def _finish(value: float, basis: str, doubt: _Doubt | None = None) -> Measurement:
    if not math.isfinite(value):
        return Measurement(None, basis, "the measured value is not finite")
    doubt = doubt or _Doubt()
    return Measurement(
        float(value), basis, unreliable=doubt.reason, unreliable_kinds=doubt.kinds
    )
