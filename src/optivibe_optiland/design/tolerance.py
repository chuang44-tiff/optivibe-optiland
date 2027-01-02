"""Run Optiland's tolerancing on a lens copy and summarise it as plain JSON data.

Three thin wrappers over ``optiland.tolerancing``: a sensitivity analysis (each
tolerance at its two limits), a Monte Carlo run (every tolerance drawn at once)
and an inverse sensitivity (the largest limits each tolerance may have). Their
focus compensator is :class:`RefocusCompensator`, a least-squares RMS spot
refocus. This module takes arguments that are already validated, builds the
``Tolerancing``, runs it so that a stop (a cancel token or a time budget) keeps
what is done so far, and returns numbers that all pass
``json.dumps(..., allow_nan=False)``: a value that is not finite is None.

Every trial has all errors drawn for it: the index and the Abbe error of one
glass stand together (see :class:`_KeepsOtherOffset`), and element moves are
applied behind the surface errors they would be lost under (see
:class:`_EveryError`).

A zoom is toleranced as one built lens: with the lenses of its positions the
runners build Optiland's ``MultiConfigTolerancing``, which applies every
tolerance with the same deviation to all of them. Each operand then stands on
one position, and each position is refocused by itself.

Optiland 0.7.1 takes a lens with a near object for folded when a tolerance moves
and tilts surface 1, so a flat surface without power stands between the two while
a trial is traced (see :class:`_NearObject`). The way can go once Optiland takes
such a lens.

It computes on whatever backend is active; the caller holds NumPy. It imports
no ``mcp`` and nothing from the tool layer. Importing it registers the operands
``rms_wavefront_all`` and ``rms_spot_all`` in Optiland's ``operand_registry``.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import fields
from typing import TYPE_CHECKING, Any

import numpy as np
import optiland.backend as be
from optiland import operand_registry
from optiland.distribution import SobolDistribution
from optiland.materials.offset import OffsetMaterial
from optiland.multiconfig import MultiConfiguration
from optiland.optimization.operand import Operand
from optiland.paraxial_path import (
    UnsupportedParaxialGeometryError,
    require_global_z_geometry,
)
from optiland.tolerancing import Tolerancing as OptilandTolerancing
from optiland.tolerancing import TruncatedNormal
from optiland.tolerancing.inverse_sensitivity import InverseSensitivity
from optiland.tolerancing.monte_carlo import MonteCarlo
from optiland.tolerancing.multiconfig import (
    MultiConfigTolerancing as OptilandMultiConfigTolerancing,
)
from optiland.tolerancing.registry import tolerance_registry
from optiland.tolerancing.sensitivity_analysis import SensitivityAnalysis
from optiland.tolerancing.types.element import ElementTolerance
from optiland.tolerancing.types.material import AbbeTolerance, IndexTolerance
from optiland.tolerancing.types.surface import (
    SurfaceDecenterTolerance,
    SurfaceTiltTolerance,
)

from optivibe_optiland.design.metrics import (
    MetricRefused,
    pupil_quadrature,
    rms_spot_polychromatic,
    rms_wfe_polychromatic,
)
from optivibe_optiland.design.result import numpy_backend
from optivibe_optiland.design.verify import lost_rays

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from optiland.optic import Optic
    from optiland.tolerancing.base import BasePerturbation
    from optiland.tolerancing.tolerance import Tolerance

_PERCENTILES = (50, 90, 98)
# The tolerance types whose error is sized over a surface's semi-aperture.
FORM_TYPES = ("fringes", "irregularity")
# The tolerance types that make one side of the picture worse and the other better.
SIDE_TYPES = ("surface_tilt", "surface_decenter", "element_tilt", "element_decenter")
# The types of which a second error on one surface (and axis) takes the first away.
_ONCE_TYPES = (
    "radius",
    "fringes",
    "conic",
    "thickness",
    "index",
    "abbe",
    "surface_decenter",
    "surface_tilt",
)
# Rays of the pattern every rms_spot_size operand of one color is traced on.
_SPOT_RAYS = 1024
# A summed ray-slope variance at or under this is a collimated or empty bundle.
_SLOPE_VARIANCE_FLOOR = 1e-24
# SensitivityAnalysis takes at most 6 perturbations at once, so a longer list is run
# in blocks of this many.
_SENSITIVITY_BLOCK = 6
# The refinement of an inverse limit, relative to the starting limit.
_INVERSE_RTOL = 1e-6
_INVERSE_MAX_ITER = 50
# A limit found under this share of its starting limit is not reported: the
# start was too loose for the search to resolve it.
_FAR_BELOW_START = 1e-4
_REASON_LENGTH = 200
# Said in front of Optiland's words; it has to fit into a reason of an inverse row.
_OBJECT_BEHIND = (
    "the object lies on or behind the first surface, where Optiland takes a lens "
    "for folded as soon as a tolerance moves a surface at the front; its words: "
)
_INVERSE_COLUMNS = (
    "inverse_minus",
    "inverse_plus",
    "limiting_minus",
    "limiting_plus",
    "capped_minus",
    "capped_plus",
)


def _rms_wavefront_all(optic: Optic, Hx: float, Hy: float, num_rays: int = 6) -> float:
    """The operand ``rms_wavefront_all``: all wavelengths together, or NaN.

    Args:
        optic: The lens; its own wavelength weights count.
        Hx: Normalized x field coordinate.
        Hy: Normalized y field coordinate.
        num_rays: Rings of the Gaussian quadrature.

    Returns:
        :func:`~optivibe_optiland.design.metrics.rms_wfe_polychromatic`, or NaN
        where it refuses the lens.
    """
    try:
        return rms_wfe_polychromatic(optic, Hx, Hy, rings=num_rays)
    except MetricRefused:
        return math.nan


def _rms_spot_all(optic: Optic, Hx: float, Hy: float) -> float:
    """The operand ``rms_spot_all``: the spot of all wavelengths, in mm, or NaN.

    A ray that fails only between 0.995 and 1 of the pupil radius is not seen.

    Args:
        optic: The lens; its own wavelength weights count.
        Hx: Normalized x field coordinate.
        Hy: Normalized y field coordinate.

    Returns:
        :func:`~optivibe_optiland.design.metrics.rms_spot_polychromatic` in mm,
        or NaN where it refuses the lens.
    """
    try:
        return rms_spot_polychromatic(optic, Hx, Hy) / 1000.0
    except MetricRefused:
        return math.nan


# overwrite only our own function (a reload), so that Optiland's ValueError speaks
# if it has the name itself one day
for _name, _operand in (
    ("rms_wavefront_all", _rms_wavefront_all),
    ("rms_spot_all", _rms_spot_all),
):
    operand_registry.register(
        _name,
        _operand,
        overwrite=getattr(operand_registry.get(_name), "__module__", None) == __name__,
    )


def _checked(metric: Callable[..., Any], data: dict) -> Any:
    """Return what ``metric`` gives, or NaN when a ray of its trace is lost.

    Optiland's wavefront of one color leaves out rays without a value. The record
    of the surfaces is emptied first, so that it says nothing of an earlier trace.

    Args:
        metric: An operand that traces the chief ray first and its pattern last.
        data: Its keywords; ``optic`` is the lens it reads.

    Returns:
        The value of ``metric``, the same bits, or NaN when a ray is lost (see
        :func:`~optivibe_optiland.design.verify.lost_rays`).

    Raises:
        ValueError: The metric's own, when no ray of its trace is lost.
    """
    optic = data["optic"]
    optic.surfaces.reset()
    try:
        value = metric(**data)
    except ValueError:
        if not lost_rays(optic).any():
            raise
        return math.nan
    return math.nan if lost_rays(optic).any() else value


class _CheckedOperand(Operand):
    """Optiland's ``Operand``, with the value NaN when a ray of its trace is lost."""

    @property
    def value(self) -> Any:
        """The value of the operand, NaN when a ray is lost."""
        return _checked(operand_registry.get(self.operand_type), self.input_data)


class _StopRun(Exception):
    """Raised inside a trial callback to end a run early; never leaves this module."""


def _finite(value: Any) -> float | None:
    """Return ``value`` as a float, or None when it is not finite."""
    number = float(np.ravel(be.to_numpy(value))[0])
    return number if math.isfinite(number) else None


def _array(rows: list[dict[str, Any]], column: str) -> np.ndarray:
    """Return one result column of the collected rows, NaN where not finite."""
    return np.array(
        [np.nan if (v := _finite(row[column])) is None else v for row in rows],
        dtype=float,
    )


def _finite_values(rows: list[dict[str, Any]], column: str) -> np.ndarray:
    """Return the finite values of one result column; NaN and +-inf are left out."""
    values = _array(rows, column)
    return values[np.isfinite(values)]


def _vertex_z(lens: Optic, index: int) -> float:
    """Return the z of the vertex of one surface."""
    return float(np.ravel(be.to_numpy(lens.surfaces[index].geometry.cs.z))[0])


def _object_gap(lens: Optic) -> float:
    """Return the z of the vertex of surface 1 minus that of the object."""
    return _vertex_z(lens, 1) - _vertex_z(lens, 0)


@contextlib.contextmanager
def _absolute_positions(lens: Optic) -> Iterator[None]:
    """Add or remove a surface without Optiland placing the others anew.

    In the absolute mode it moves no other surface and asks nothing about the
    axis.

    Args:
        lens: The lens; its factory has its own mode back afterwards.

    Yields:
        Nothing.
    """
    factory = lens.surfaces.surface_factory
    own = factory.use_absolute_cs
    factory.use_absolute_cs = True
    try:
        yield
    finally:
        factory.use_absolute_cs = own


class _NearObject:
    """Keep a near-object lens on its axis while a trial is traced.

    Optiland reads the axis of such a lens off the line from the object's vertex to
    that of surface 1. A flat surface in the object's medium, half way between the
    two, keeps that line on the axis whatever the tolerances do to surface 1. It
    goes in after the tolerances of a trial are applied and comes out before they
    are taken back, so each of them is made, named, applied and taken back with the
    user's surface numbers.

    Args:
        *args: What the Tolerancing below takes.
        **kwargs: The same.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Start with no surface put in."""
        super().__init__(*args, **kwargs)
        self._shielded: list[Optic] = []

    def _lenses(self) -> list[Optic]:
        """Return the lens, or on a zoom that of every position."""
        return getattr(self, "configurations", [self.optic])

    @contextlib.contextmanager
    def _naming_the_object(self) -> Iterator[None]:
        """Say what an object on or behind surface 1 means for a folded refusal.

        Yields:
            Nothing.

        Raises:
            ValueError: In place of Optiland's refusal, with its words last, while
                a lens of the run has such an object at a finite distance.
        """
        try:
            yield
        except UnsupportedParaxialGeometryError as exc:
            gaps = map(_object_gap, self._lenses())
            if any(math.isfinite(gap) and gap <= 0 for gap in gaps):
                raise ValueError(f"{_OBJECT_BEHIND}{exc}") from exc
            raise

    def apply_compensators(self) -> dict[str, float]:
        """Put the flat surface in, then apply the compensators.

        It goes into each lens whose object stands in front of surface 1 and is
        not at infinity.

        Returns:
            What Optiland's ``apply_compensators`` returns.
        """
        if not self._shielded:
            for lens in self._lenses():
                if 0 < _object_gap(lens) < math.inf:
                    middle = (_vertex_z(lens, 0) + _vertex_z(lens, 1)) / 2
                    with _absolute_positions(lens):
                        lens.surfaces.add(
                            index=1,
                            surface_type="standard",
                            radius=be.inf,
                            z=middle,
                            material=lens.surfaces[0].material_post,
                        )
                    self._shielded.append(lens)
        with self._naming_the_object():
            return super().apply_compensators()

    def evaluate(self) -> list[float]:
        """Evaluate the operands.

        Returns:
            What Optiland's ``evaluate`` returns.
        """
        with self._naming_the_object():
            return super().evaluate()

    def reset(self) -> None:
        """Take the flat surfaces out, then take the tolerances back."""
        while self._shielded:
            lens = self._shielded.pop()
            with _absolute_positions(lens):
                lens.surfaces.remove(1)
        super().reset()


class _KeepsOtherOffset:
    """An error of a glass that keeps the other error of the same glass.

    Optiland's index and Abbe types each set the glass from the nominal one and
    their own offset. These set it from the nominal glass and both offsets, so
    the two stand together and neither is counted twice. They can go once the
    two types of Optiland do that.
    """

    def apply(self, delta: float) -> None:
        """Offset the nominal glass by ``delta`` and by the other error on it.

        Args:
            delta: The deviation of this tolerance's quantity.
        """
        now = self.surface.material_post
        offsets = {"delta_nd": 0.0, "delta_vd": 0.0}
        if isinstance(now, OffsetMaterial) and now.material is self.nominal:
            offsets = {"delta_nd": now.delta_nd, "delta_vd": now.delta_vd}
        offsets[self.offset] = delta
        glass = self.nominal
        if any(offsets.values()):
            glass = OffsetMaterial(self.nominal, **offsets)
        self.optic.updater.set_material(glass, self.surface_number)

    def reset(self) -> None:
        """Take this error off the glass; the other one stays."""
        self.apply(0.0)


class _IndexTolerance(_KeepsOtherOffset, IndexTolerance):
    """Optiland's ``IndexTolerance``, with :class:`_KeepsOtherOffset`."""


class _AbbeTolerance(_KeepsOtherOffset, AbbeTolerance):
    """Optiland's ``AbbeTolerance``, with :class:`_KeepsOtherOffset`."""


_GLASS_TYPES = {"index": _IndexTolerance, "abbe": _AbbeTolerance}
# The errors that set a position or an angle of one surface to nominal plus theirs.
_SURFACE_MOVES = (SurfaceDecenterTolerance, SurfaceTiltTolerance)


def _member(perturbation: BasePerturbation) -> Any:
    """Return the tolerance type, on a zoom that of the first position."""
    kind = getattr(perturbation, "type", None)
    return getattr(kind, "members", (kind,))[0]


class _EveryError:
    """Have every error of a trial in the build, whatever the order of the list.

    A surface decenter or tilt sets its value to nominal plus its own, and an
    element move adds to what is there. So the moves of elements are applied
    last where one of them would otherwise be lost under a surface error.
    """

    def add_tolerance(
        self, tolerance_type: str, *args: Any, **kwargs: Any
    ) -> Tolerance:
        """Add a tolerance; an index or Abbe error keeps the other one.

        Args:
            tolerance_type: The registered tolerance type.
            *args: What Optiland's ``add_tolerance`` takes.
            **kwargs: The same.

        Returns:
            The new tolerance.
        """
        tolerance = super().add_tolerance(tolerance_type, *args, **kwargs)
        own = _GLASS_TYPES.get(tolerance_type)
        if own is None:
            return tolerance
        members = getattr(tolerance.type, "members", None)
        if members is None:
            tolerance.type = own(tolerance.type.optic, tolerance.type.surface_number)
        else:
            members[:] = [own(one.optic, one.surface_number) for one in members]
        return tolerance

    def ordered_perturbations(self) -> list[BasePerturbation]:
        """Return the perturbations in the order they are applied.

        Returns:
            Optiland's list by phase. When a surface decenter or tilt stands in
            it behind a move of an element that holds its surface, all element
            moves are at its end, in their order.
        """
        ordered = super().ordered_perturbations()
        moved: set[int] = set()
        for perturbation in ordered:
            kind = _member(perturbation)
            if isinstance(kind, ElementTolerance):
                moved.update(range(kind.element.first, kind.element.last + 1))
            elif isinstance(kind, _SURFACE_MOVES) and kind.surface_number in moved:
                return sorted(
                    ordered, key=lambda p: isinstance(_member(p), ElementTolerance)
                )
        return ordered


class Tolerancing(_NearObject, _EveryError, OptilandTolerancing):
    """Optiland's ``Tolerancing``, with :class:`_NearObject`, :class:`_EveryError`."""


class MultiConfigTolerancing(_NearObject, _EveryError, OptilandMultiConfigTolerancing):
    """Optiland's ``MultiConfigTolerancing``, with the two of :class:`Tolerancing`."""


class RefocusCompensator:
    """Move the image along z to the smallest RMS spot, once per trial.

    It takes the place of Optiland's ``QuickFocusCompensator``
    (``optiland/tolerancing/compensator.py``) on ``Tolerancing.quick_focus``,
    with the same ``apply`` / ``reset`` contract and result column. One field,
    (0, 0), is traced at the primary wavelength on the 12-ring Gaussian quadrature
    of the pupil, also for an operand of all wavelengths. The finite rays with a
    positive intensity, weighted by intensity times quadrature weight, give the
    z shift that minimises their RMS spot about its centroid.

    The rays are followed in the medium in front of the image, which may be glass;
    that medium is taken as uniform. The result is exact for a flat image surface
    normal to z. A tilted or curved image surface gets its vertex at the best flat
    plane.

    Args:
        optic: The optic whose image surface is moved.

    Raises:
        ValueError: If the optic has 2 or fewer surfaces.
    """

    label = "quick_focus: image distance"

    def __init__(self, optic: Optic) -> None:
        """Keep the optic; nothing is traced or moved yet."""
        if optic.surfaces.num_surfaces <= 2:
            raise ValueError("Can not refocus an empty optical system")
        self.optic = optic
        self._first_z: Any = None

    def apply(self) -> dict[str, float]:
        """Move the image surface to the best focus.

        Returns:
            The distance from the surface before the image to the image after
            refocusing, keyed by ``label``. NaN, with the image left in place,
            when the rays do not fix a focus.

        Raises:
            UnsupportedParaxialGeometryError: If the system is folded, before
                any ray is traced.
        """
        require_global_z_geometry(self.optic.surfaces, "RefocusCompensator.apply")
        image = self.optic.surfaces[-1].geometry.cs
        z_focus = self._focus(float(np.ravel(be.to_numpy(image.z))[0]))
        if z_focus is None:
            return {self.label: math.nan}
        if self._first_z is None:
            self._first_z = image.z
        image.z = be.array(z_focus)
        return {self.label: float(image.z - self.optic.surfaces[-2].geometry.cs.z)}

    def reset(self) -> None:
        """Move the image back to where it was before the first ``apply``."""
        if self._first_z is not None:
            self.optic.surfaces[-1].geometry.cs.z = self._first_z
            self._first_z = None

    def _focus(self, z_image: float) -> float | None:
        """Return the z of the smallest RMS spot, or None when there is none."""
        quadrature = pupil_quadrature()
        rays = self.optic.trace(
            Hx=0.0,
            Hy=0.0,
            wavelength=float(self.optic.primary_wavelength),
            distribution=quadrature,
        )
        indices = self.optic.surfaces.n(float(self.optic.primary_wavelength))
        front, behind = (float(n) for n in np.ravel(be.to_numpy(indices))[-2:])
        landing = ahead = rays
        if front != behind:
            # The records, since the returned rays of a ray that is totally
            # reflected at the image have neither a direction nor a landing point.
            landing, ahead = self.optic.surfaces[-1], self.optic.surfaces[-2]
        x, y, z, l_cos, m_cos, n_cos, intensity, area = (
            np.asarray(be.to_numpy(value), dtype=float)
            for value in (
                landing.x,
                landing.y,
                landing.z,
                ahead.L,
                ahead.M,
                ahead.N,
                rays.i,
                quadrature.weights,
            )
        )
        weight = intensity * area
        with np.errstate(divide="ignore", invalid="ignore"):
            u = l_cos / n_cos
            v = m_cos / n_cos
        use = (weight > 0) & (n_cos != 0)
        for values in (x, y, z, l_cos, m_cos, n_cos, weight, u, v):
            use &= np.isfinite(values)
        if use.sum() < 2:
            return None
        x, y, z, u, v, weight = (a[use] for a in (x, y, z, u, v, weight))
        weight = weight / weight.sum()

        def centered(values: np.ndarray) -> np.ndarray:
            return values - weight @ values

        du, dv = centered(u), centered(v)
        variance = weight @ (du * du + dv * dv)
        if variance <= _SLOPE_VARIANCE_FLOOR:
            return None
        # positions carried along each ray to the plane of the image vertex
        dx = centered(x + u * (z_image - z))
        dy = centered(y + v * (z_image - z))
        z_focus = z_image - float(weight @ (dx * du + dy * dv) / variance)
        return z_focus if math.isfinite(z_focus) else None


def _add_tolerances(
    tolerancing: Tolerancing,
    tolerances: list[dict],
    table: dict[str, dict] | None,
    table_surfaces: list[int] | None,
    sigma: int | None,
) -> list[str]:
    """Add the rows, then what Optiland places from the table.

    A table part with the label of a row is left out: the row replaces it.

    Args:
        tolerancing: A Tolerancing with no tolerance yet.
        tolerances: Validated tolerance rows (see :func:`_build`).
        table: Tolerance type to its limits, or None for no table.
        table_surfaces: The surfaces the table is restricted to, None for all.
        sigma: As for :func:`_build`.

    Returns:
        The table types for which Optiland placed nothing.
    """
    extra = {} if sigma is None else {"distribution": TruncatedNormal(num_sigma=sigma)}
    for row in tolerances:
        keywords = {key: value for key, value in row.items() if key != "type"}
        tolerancing.add_tolerance(row["type"], **keywords, **extra)
    taken = {p.label for p in tolerancing.perturbations}
    empty = []
    for kind, limits in (table or {}).items():
        start = len(tolerancing.perturbations)
        added = tolerancing.add_default_tolerances(
            {kind: {**limits, **extra}}, table_surfaces
        )
        if not added:
            empty.append(kind)
        tolerancing.perturbations[start:] = [p for p in added if p.label not in taken]
    return empty


def place_tolerances(
    optic: Optic,
    tolerances: list[dict],
    table: dict[str, dict],
    table_surfaces: list[int] | None,
) -> tuple[int, list[str], list[int]]:
    """Place the rows and the table on ``optic`` without running anything.

    Args:
        optic: A lens copy.
        tolerances: Validated tolerance rows (see :func:`_build`).
        table: Tolerance type to its limits.
        table_surfaces: The surfaces the table is restricted to, None for all.

    Returns:
        The number of tolerances in the list, counted after replacing, the table
        types for which Optiland placed nothing, and the surfaces on which a
        tolerance of :data:`FORM_TYPES` stands, ascending.
    """
    tolerancing = Tolerancing(optic)
    empty = _add_tolerances(tolerancing, tolerances, table, table_surfaces, None)
    kinds = tuple(tolerance_registry.get(name) for name in FORM_TYPES)
    form = sorted(
        {
            p.type.surface_number
            for p in tolerancing.perturbations
            if isinstance(p.type, kinds)
        }
    )
    return len(tolerancing.perturbations), empty, form


def overwritten_errors(
    optic: Optic,
    tolerances: list[dict],
    table: dict[str, dict] | None,
    table_surfaces: list[int] | None,
) -> list[tuple[int, list[tuple[str, str]]]]:
    """Find the errors of which only one would be in a build.

    Radius and fringes both set the radius of a surface, and each type of
    :data:`_ONCE_TYPES` sets its value from the nominal one, so of two on one
    surface (and axis) the later takes the earlier one away. The list is the one
    after placing and replacing.

    Args:
        optic: A lens copy.
        tolerances: Validated tolerance rows (see :func:`_build`).
        table: Tolerance type to its limits, or None for no table.
        table_surfaces: The surfaces the table is restricted to, None for all.

    Returns:
        One entry per surface (and axis) with more than one such error, in the
        order of the list: the surface, and per error where it was given
        (``tolerances[i]`` or ``table.<type>``) and its type.
    """
    parts = [
        (f"tolerances[{i}]", row["type"], row.get("surface_number"), row.get("axis"))
        for i, row in enumerate(tolerances)
    ]
    # a part of a table stands once for a type, so only these two can meet another
    curved = ("radius", "fringes")
    if table and set(curved) & set(table):
        tolerancing = Tolerancing(optic)
        _add_tolerances(tolerancing, tolerances, table, table_surfaces, None)
        parts += [
            (f"table.{kind}", kind, p.type.surface_number, None)
            for p in tolerancing.perturbations[len(tolerances) :]
            for kind in curved
            if isinstance(p.type, tolerance_registry.get(kind))
        ]
    found: dict[tuple, list[tuple[str, str]]] = {}
    for where, kind, surface, axis in parts:
        if kind in _ONCE_TYPES:
            quantity = "radius" if kind == "fringes" else kind
            found.setdefault((surface, quantity, axis), []).append((where, kind))
    return [(key[0], errors) for key, errors in found.items() if len(errors) > 1]


def _read_back(tolerancing: Tolerancing) -> dict[str, Any]:
    """Return the ``tolerances`` and ``tolerances_total`` keys of a result."""
    listed = [
        {"tolerance": p.label, "minus": _finite(p.minus), "plus": _finite(p.plus)}
        for p in tolerancing.perturbations
    ]
    return {"tolerances": listed, "tolerances_total": len(listed)}


def _spot_pattern() -> SobolDistribution:
    """Return the even pupil pattern of the spot operands, on the active backend.

    The points are made on NumPy, since a seed gives other points on PyTorch.
    """
    pattern = SobolDistribution(seed=0)
    with numpy_backend():
        pattern.generate_points(_SPOT_RAYS)
    pattern.x, pattern.y = be.array(pattern.x), be.array(pattern.y)
    return pattern


def _operand_input(
    optic: Optic, row: dict, spot: SobolDistribution | None
) -> tuple[str, dict]:
    """Return the operand type and input data Optiland is given for one row.

    Args:
        optic: The lens the operand reads.
        row: A validated operand row (see :func:`_build`).
        spot: The pupil pattern of the spot operands; only an ``rms_spot_size``
            row of one color uses it.

    Returns:
        The name in ``operand_registry`` and the keywords of the operand.
    """
    wavelength = row.get("wavelength")
    if wavelength == "all" and row["type"] == "rms_spot_size":
        data = {key: row[key] for key in ("Hx", "Hy")}
        return "rms_spot_all", {"optic": optic, **data}
    if wavelength == "all":
        data = {key: row[key] for key in ("Hx", "Hy", "num_rays")}
        return "rms_wavefront_all", {"optic": optic, **data}
    data = {
        "optic": optic,
        "Hx": row["Hx"],
        "Hy": row["Hy"],
        "wavelength": optic.primary_wavelength if wavelength is None else wavelength,
    }
    if row["type"] == "rms_spot_size":
        # the pattern sets the rays; num_rays completes the operand's signature
        data["num_rays"] = _SPOT_RAYS
        data["distribution"] = spot
        data["surface_number"] = -1
    else:
        data["num_rays"] = row["num_rays"]
        data["distribution"] = "gaussian_quad"
        data["remove_tilt"] = True
    return row["type"], data


def _needs_pattern(row: dict) -> bool:
    """Whether an operand row is a spot of one color, traced on the pattern."""
    return row["type"] == "rms_spot_size" and row.get("wavelength") != "all"


def nominal_values(
    optic: Optic, operands: list[dict], compensator: str
) -> list[float | None]:
    """Measure each operand once on the lens as it is, without tolerancing it.

    The values are the ``nominal`` of a run of the same rows and compensator.

    Args:
        optic: A lens copy; "quick_focus" moves its image.
        operands: Validated operand rows (see :func:`_build`).
        compensator: ``"none"`` or ``"quick_focus"``.

    Returns:
        One value per row, None for a row that raises or is not finite. With
        "quick_focus", all None when the refocus raises or finds no focus.
    """
    if compensator == "quick_focus":
        try:
            moved = RefocusCompensator(optic).apply()
            focused = all(_finite(value) is not None for value in moved.values())
        except Exception:  # noqa: BLE001 - without a focus no value counts
            focused = False
        if not focused:
            return [None] * len(operands)
    spot = None
    values: list[float | None] = []
    for row in operands:
        try:
            if spot is None and _needs_pattern(row):
                spot = _spot_pattern()
            kind, data = _operand_input(optic, row, spot)
            metric = operand_registry.get(kind)
            one_color = kind == "rms_wavefront"
            value = _checked(metric, data) if one_color else metric(**data)
            values.append(_finite(value))
        except Exception:  # noqa: BLE001 - this row has no value
            values.append(None)
    return values


def _focus_label(name: str) -> str:
    """Return the column of the refocus at the position called ``name``."""
    return f"{RefocusCompensator.label} at {name}"


@contextlib.contextmanager
def _largest_sizes(optic: Optic, sizes: Mapping[int, float]) -> Iterator[None]:
    """Give a lens these semi-apertures for as long as the block runs.

    Optiland sizes a form error over the semi-aperture of the lens, on a zoom
    of the first configuration, and reads it only while the tolerance is made. A
    surface without an entry, or with one that is not finite or not above 0, is
    left.

    Args:
        optic: The lens the form errors are made on, on a zoom that of the first
            position; it has its own values back afterwards.
        sizes: Surface index to semi-aperture in lens units.

    Yields:
        Nothing.
    """
    own = [surface.semi_aperture for surface in optic.surfaces]
    try:
        for k, surface in enumerate(optic.surfaces):
            size = sizes.get(k)
            if size is not None and math.isfinite(size) and size > 0:
                surface.semi_aperture = size
        yield
    finally:
        for surface, value in zip(optic.surfaces, own, strict=True):
            surface.semi_aperture = value


def _build(
    optic: Optic,
    tolerances: list[dict],
    operands: list[dict],
    compensator: str,
    sigma: int | None,
    table: dict[str, dict] | None,
    table_surfaces: list[int] | None,
    make: Callable[[Any], Tolerancing] | None = None,
    positions: Sequence[Optic] | None = None,
    names: Sequence[str] | None = None,
    sizes: Mapping[int, float] | None = None,
) -> Tolerancing:
    """Build the Tolerancing of one run from validated rows.

    Every ``rms_spot_size`` operand of one color in a run is traced on one
    pattern of 1024 Sobol points (seed 0), which covers the pupil evenly by area.

    Args:
        optic: The lens copy the run may change.
        tolerances: Rows of ``type`` plus the keywords ``add_tolerance`` takes.
        operands: Rows of ``type``, ``Hx``, ``Hy``, an optional ``wavelength``
            (None takes the primary; ``"all"`` all of them together, as the
            operand ``rms_wavefront_all`` or ``rms_spot_all``) and, on
            ``rms_wavefront``, ``num_rays``; it is not looked at on another
            type. A numeric wavelength sees one color and does not see lateral
            color. With ``positions`` each row also has ``position``, the lens
            it stands on, and ``source``, the index of the row it was made from.
        compensator: ``"none"`` or ``"quick_focus"``.
        sigma: Standard deviations between the middle and each limit for a
            Monte Carlo draw; None leaves Optiland's default distribution.
        table: Tolerance type to its limits, or None for no table.
        table_surfaces: The surfaces the table is restricted to, None for all.
        make: Builds the empty Tolerancing from the lens, or with ``positions``
            from their ``MultiConfiguration``; None for :class:`Tolerancing` or
            :class:`MultiConfigTolerancing`.
        positions: The lenses of the positions of a zoom, ``optic`` first, for a
            run that tolerances them as one lens; None for a plain lens.
        names: The names of the positions, as many as ``positions``.
        sizes: Surface index to the semi-aperture a form error is sized over, put
            on the lens the tolerances are made on (``tolerancing.optic``) while
            they are made; None leaves the lens's.

    Returns:
        The Tolerancing, ready to run.
    """
    if positions is None:
        tolerancing = (make or Tolerancing)(optic)
    else:
        zoom = MultiConfiguration(positions[0])
        zoom.configurations.extend(positions[1:])
        tolerancing = (make or MultiConfigTolerancing)(zoom)
    spot = None
    for row in operands:
        if spot is None and _needs_pattern(row):
            spot = _spot_pattern()
        if positions is None:
            tolerancing.add_operand(*_operand_input(optic, row, spot))
        else:
            at = row["position"]
            tolerancing.add_operand(
                *_operand_input(positions[at], row, spot), configuration=at
            )
        added = tolerancing.operands[-1]
        if added.operand_type == "rms_wavefront":
            tolerancing.operands[-1] = _CheckedOperand(
                **{f.name: getattr(added, f.name) for f in fields(added)}
            )
    sized = (
        contextlib.nullcontext()
        if sizes is None
        else _largest_sizes(tolerancing.optic, sizes)
    )
    with sized:
        _add_tolerances(tolerancing, tolerances, table, table_surfaces, sigma)
    if compensator == "quick_focus":
        if positions is None:
            tolerancing.quick_focus = RefocusCompensator(optic)
        else:
            for i, (lens, name) in enumerate(zip(positions, names, strict=True)):
                refocus = RefocusCompensator(lens)
                refocus.label = _focus_label(name)
                tolerancing.quick_focus_compensators[i] = refocus
    return tolerancing


def _operand_keys(
    labels: list[str], operands: list[dict], names: Sequence[str] | None
) -> tuple[dict[str, str], dict[str, Any]]:
    """Return the labels of the answer, and the keys that list the operands.

    Args:
        labels: Optiland's labels, ``"<index>: <type>"``, one per operand.
        operands: The operand rows of the run.
        names: The names of the positions of a zoom, None for a plain lens.

    Returns:
        The map from Optiland's label to ours, and ``operands``, on a zoom
        followed by ``positions``, the position of each operand. On a zoom our
        label is ``"<index of the row sent>: <type> at <position name>"``.
    """
    if names is None:
        return dict(zip(labels, labels, strict=True)), {"operands": list(labels)}
    ours = {
        label: f"{row['source']}: {label.split(': ', 1)[1]} at {names[row['position']]}"
        for label, row in zip(labels, operands, strict=True)
    }
    return ours, {
        "operands": [ours[label] for label in labels],
        "positions": [row["position"] for row in operands],
    }


def _collect(
    run: Callable[[Callable[[int, int, dict], None]], Any],
    cancel_token: Any,
    deadline: float,
    clock: Callable[[], float],
) -> tuple[list[dict[str, Any]], str]:
    """Run an analysis with a collecting callback and say how it ended.

    The callback keeps each row, then stops the run when the token is set or
    the deadline passed. A token already set runs nothing.

    Args:
        run: Called with the trial callback; it runs the analysis.
        cancel_token: Object with a ``cancelled`` flag.
        deadline: The ``clock`` reading at which the run stops.
        clock: A monotonic clock in seconds.

    Returns:
        The rows kept, and ``"done"``, ``"cancelled"`` or ``"max_seconds"``
        (a cancel wins over the time budget).
    """
    rows: list[dict[str, Any]] = []
    if cancel_token.cancelled:
        return rows, "cancelled"

    def callback(index: int, total: int, row: dict) -> None:
        rows.append(row)
        if cancel_token.cancelled or clock() >= deadline:
            raise _StopRun

    try:
        run(callback)
    except _StopRun:
        return rows, "cancelled" if cancel_token.cancelled else "max_seconds"
    return rows, "done"


def _largest_rows(
    rows: list[dict[str, Any]], nominal: list[float | None], top: int
) -> list[dict[str, Any]]:
    """Return the rows of the ``top`` tolerances with the largest share.

    A tolerance is the two rows at its place in the list. Its change of an
    operand is the larger absolute change from nominal of the two, finite only
    when both and the nominal are. Its share is the largest, over the operands,
    of that change over the root of the summed squares of all finite changes of
    the operand; an operand whose root is 0 counts 0. A tolerance with a value
    that is not finite comes before all others. Ties, and those, keep the order
    of the list.

    Args:
        rows: The rows of a complete run, two per tolerance.
        nominal: One value or None per operand.
        top: How many tolerances to keep.

    Returns:
        The kept rows, the largest share first.
    """
    values = np.array([row["results"] for row in rows], dtype=float)
    pairs = values.reshape(len(rows) // 2, 2, -1)
    change = np.abs(pairs - np.array(nominal, dtype=float)).max(axis=1)
    change[~np.isfinite(change)] = 0.0
    root = np.sqrt((change**2).sum(axis=0))
    share = np.divide(change, root, out=np.zeros_like(change), where=root > 0)
    failed = ~np.isfinite(pairs).all(axis=(1, 2))
    order = np.argsort(np.where(failed, -np.inf, -share.max(axis=1)), kind="stable")
    return [row for i in order[:top] for row in rows[2 * i : 2 * i + 2]]


def run_sensitivity(
    optic: Optic,
    tolerances: list[dict],
    operands: list[dict],
    compensator: str,
    *,
    table: dict[str, dict] | None = None,
    table_surfaces: list[int] | None = None,
    top: int | None = None,
    positions: Sequence[Optic] | None = None,
    names: Sequence[str] | None = None,
    sizes: Mapping[int, float] | None = None,
    cancel_token: Any,
    deadline: float,
    clock: Callable[[], float],
) -> dict[str, Any]:
    """Run a sensitivity analysis: every tolerance at each of its two limits.

    The tolerances run through Optiland's ``SensitivityAnalysis`` in blocks of
    at most 6, on one Tolerancing. The nominal is the first block's, and
    ``rss_change`` is the root of the summed squares of the blocks' values. No
    block starts after the token is set or the deadline passed.

    Args:
        optic: The lens copy to tolerance; its parts are restored afterwards.
        tolerances: Validated tolerance rows (see :func:`_build`); with the
            table, 1 to 200 tolerances.
        operands: Validated operand rows, 1 to 6.
        compensator: ``"none"`` or ``"quick_focus"``.
        table: Tolerance type to its limits, or None for no table.
        table_surfaces: The surfaces the table is restricted to, None for all.
        top: Keep only the rows of this many tolerances with the largest share
            (see :func:`_largest_rows`); None keeps all. A run that stopped
            early keeps all its rows.
        positions: As for :func:`_build`.
        names: As for :func:`_build`.
        sizes: As for :func:`_build`.
        cancel_token: Object with a ``cancelled`` flag; set, the run stops.
        deadline: The ``clock`` reading at which the run stops.
        clock: A monotonic clock in seconds.

    Returns:
        ``operands`` (Optiland's labels, or see :func:`_operand_keys`), on a
        zoom ``positions``, ``nominal`` and ``rss`` (None when
        the run stopped early), ``rows`` (one per perturbation), ``tolerances``,
        ``tolerances_total``, ``tolerances_covered`` (how many had both limits
        evaluated), the ``compensator`` name, ``stop_reason`` and
        ``run_time_s``.
    """
    started = clock()
    tolerancing = _build(
        optic,
        tolerances,
        operands,
        compensator,
        None,
        table,
        table_surfaces,
        positions=positions,
        names=names,
        sizes=sizes,
    )
    listed = _read_back(tolerancing)
    whole = list(tolerancing.perturbations)
    rows: list[dict[str, Any]] = []
    estimates = []
    for first in range(0, len(whole), _SENSITIVITY_BLOCK):
        # a set token is _collect's to see; the deadline is checked here
        if first and not cancel_token.cancelled and clock() >= deadline:
            stop = "max_seconds"
            break
        tolerancing.perturbations = whole[first : first + _SENSITIVITY_BLOCK]
        analysis = SensitivityAnalysis(tolerancing)
        labels = list(analysis.operand_names)
        block, stop = _collect(
            lambda callback, run=analysis.run: run(callback=callback),
            cancel_token,
            deadline,
            clock,
        )
        rows += block
        if stop != "done":
            break
        estimates.append(analysis.rss_estimate())
    ours, head = _operand_keys(labels, operands, names)
    nominal = rss = None
    if stop == "done":
        nominal = [_finite(v) for v in estimates[0]["nominal"]]
        changes = np.sqrt(
            sum(np.asarray(e["rss_change"], dtype=float) ** 2 for e in estimates)
        )
        rss = [
            {
                "operand": ours[label],
                "nominal": value,
                "rss_change": _finite(change),
                "estimate": _finite(estimates[0]["nominal"].iloc[i] + change),
            }
            for i, (label, value, change) in enumerate(
                zip(labels, nominal, changes, strict=True)
            )
        ]
    out_rows = [
        {
            "perturbation": row["perturbation_type"],
            "value": _finite(row["perturbation_value"]),
            "results": [_finite(row[label]) for label in labels],
        }
        for row in rows
    ]
    covered = len(rows) // 2
    if top is not None and stop == "done":
        out_rows = _largest_rows(out_rows, nominal, top)
    return {
        **head,
        "nominal": nominal,
        "rows": out_rows,
        "rss": rss,
        **listed,
        "tolerances_covered": covered,
        "compensator": compensator,
        "stop_reason": stop,
        "run_time_s": _finite(clock() - started),
    }


def _stats(rows: list[dict[str, Any]], labels: list[str]) -> list[dict[str, Any]]:
    """Return mean, std, min and max of each operand column, NaN left out."""
    out = []
    for label in labels:
        values = _finite_values(rows, label)
        if values.size:
            entry = {
                "mean": _finite(np.mean(values)),
                "std": _finite(np.std(values)),
                "min": _finite(np.min(values)),
                "max": _finite(np.max(values)),
            }
        else:
            entry = dict.fromkeys(("mean", "std", "min", "max"))
        out.append({"operand": label, **entry})
    return out


def _percentiles_numpy(
    rows: list[dict[str, Any]], labels: list[str]
) -> list[dict[str, Any]]:
    """Return the p50, p90 and p98 of each operand column from the rows."""
    out = []
    for label in labels:
        values = _finite_values(rows, label)
        entry: dict[str, Any] = {"operand": label}
        for q in _PERCENTILES:
            entry[f"p{q}"] = _finite(np.percentile(values, q)) if values.size else None
        out.append(entry)
    return out


def _percentiles_optiland(
    monte_carlo: MonteCarlo, labels: list[str]
) -> list[dict[str, Any]]:
    """Return the p50, p90 and p98 of each operand column from Optiland."""
    table = monte_carlo.percentiles(_PERCENTILES)
    return [
        {
            "operand": label,
            **{
                f"p{q}": _finite(table[label].iloc[i])
                for i, q in enumerate(_PERCENTILES)
            },
        }
        for label in labels
    ]


def _yield_numpy(
    rows: list[dict[str, Any]], labels: list[str], thresholds: list[float | None]
) -> float:
    """Return the fraction of rows at or under every given threshold (NaN fails)."""
    passed = np.ones(len(rows), dtype=bool)
    for label, limit in zip(labels, thresholds, strict=True):
        if limit is not None:
            passed &= _array(rows, label) <= limit
    return float(passed.mean())


def _yield_entry(
    thresholds: list[float | None] | None, fraction: float | None, n: int
) -> dict[str, Any] | None:
    """Return the ``yield`` block, or None when no threshold was given."""
    if thresholds is None or fraction is None:
        return None
    return {
        "thresholds": list(thresholds),
        "count": round(fraction * n),
        "n": n,
        "fraction": _finite(fraction),
    }


def _compensator_block(
    rows: list[dict[str, Any]], column: str | None = None
) -> dict[str, Any] | None:
    """Return a quick-focus column's min, max and mean, or None without one.

    Args:
        rows: The rows of the trials.
        column: The column to summarize, or None for the first of quick focus.

    Returns:
        ``column``, ``min``, ``max`` and ``mean``, the last three None without a
        finite value.
    """
    if not rows:
        return None
    if column is None:
        column = next((key for key in rows[0] if key.startswith("quick_focus")), None)
    if column is None:
        return None
    values = _finite_values(rows, column)
    if not values.size:
        return {"column": column, "min": None, "max": None, "mean": None}
    return {
        "column": column,
        "min": _finite(np.min(values)),
        "max": _finite(np.max(values)),
        "mean": _finite(np.mean(values)),
    }


def _compensators(
    rows: list[dict[str, Any]], names: Sequence[str] | None
) -> dict[str, Any] | list[dict[str, Any]] | None:
    """Return the ``compensator`` of a Monte Carlo answer with quick focus.

    Args:
        rows: The rows of the trials.
        names: The names of the positions of a zoom, None for a plain lens.

    Returns:
        On a plain lens the block of its one column; on a zoom a list, one block
        per position in their order. None when no trial ran.
    """
    if names is None:
        return _compensator_block(rows)
    if not rows:
        return None
    return [_compensator_block(rows, _focus_label(name)) for name in names]


def run_monte_carlo(
    optic: Optic,
    tolerances: list[dict],
    operands: list[dict],
    trials: int,
    seed: int,
    sigma: int,
    thresholds: list[float | None] | None,
    compensator: str,
    include_trials: bool,
    *,
    table: dict[str, dict] | None = None,
    table_surfaces: list[int] | None = None,
    positions: Sequence[Optic] | None = None,
    names: Sequence[str] | None = None,
    sizes: Mapping[int, float] | None = None,
    cancel_token: Any,
    deadline: float,
    clock: Callable[[], float],
) -> dict[str, Any]:
    """Run a Monte Carlo analysis: every tolerance drawn at once, trial by trial.

    The rows are kept as they arrive, so a stop leaves the trials done. A
    complete run with every value finite takes its percentiles and yield from
    Optiland itself; a stopped run, or one with a NaN or infinite value,
    computes the same numbers with NumPy from the rows.

    Args:
        optic: The lens copy to tolerance; its parts are restored afterwards.
        tolerances: Validated tolerance rows; with the table, 1 to 200
            tolerances.
        operands: Validated operand rows, 1 to 20.
        trials: Number of trials to run.
        seed: Seed of the draws; the same seed gives the same rows.
        sigma: Standard deviations from the middle to each limit (2 or 3).
        thresholds: One upper limit per operand, None to skip one; None for
            no yield. A trial passes when it meets every given limit.
        compensator: ``"none"`` or ``"quick_focus"``.
        include_trials: Whether to return the row of every trial.
        table: Tolerance type to its limits, or None for no table.
        table_surfaces: The surfaces the table is restricted to, None for all.
        positions: As for :func:`_build`.
        names: As for :func:`_build`.
        sizes: As for :func:`_build`.
        cancel_token: Object with a ``cancelled`` flag; set, the run stops.
        deadline: The ``clock`` reading at which the run stops.
        clock: A monotonic clock in seconds.

    Returns:
        The summary: counts, ``tolerances``, ``tolerances_total``, ``stats``,
        ``percentiles``, ``yield``, ``compensator``, ``nan_trials``,
        ``stop_reason``, ``run_time_s`` and, on request, ``trials``.
    """
    started = clock()
    tolerancing = _build(
        optic,
        tolerances,
        operands,
        compensator,
        sigma,
        table,
        table_surfaces,
        positions=positions,
        names=names,
        sizes=sizes,
    )
    monte_carlo = MonteCarlo(tolerancing)
    labels = list(monte_carlo.operand_names)
    rows, stop = _collect(
        lambda callback: monte_carlo.run(trials, seed=seed, callback=callback),
        cancel_token,
        deadline,
        clock,
    )
    count = len(rows)
    # One rule for a value that is not finite (NaN, +inf or -inf): the trial
    # fails the yield, counts in nan_trials, and is left out of every summary.
    nan_trials = sum(
        1 for row in rows if any(_finite(row[label]) is None for label in labels)
    )
    given = (
        None
        if thresholds is None
        else {
            label: ("<=", limit)
            for label, limit in zip(labels, thresholds, strict=True)
            if limit is not None
        }
    )
    fraction: float | None = None
    if count == 0:
        percentiles: list[dict[str, Any]] = []
    elif stop == "done" and not nan_trials:
        percentiles = _percentiles_optiland(monte_carlo, labels)
        if given:
            fraction = monte_carlo.yield_fraction(given)
    else:
        percentiles = _percentiles_numpy(rows, labels)
        if given:
            fraction = _yield_numpy(rows, labels, thresholds)
    ours, head = _operand_keys(labels, operands, names)
    result: dict[str, Any] = {
        **head,
        "trials_requested": trials,
        "trials_run": count,
        "seed": seed,
        "sigma": sigma,
        **_read_back(tolerancing),
        "stats": [
            {**entry, "operand": ours[entry["operand"]]}
            for entry in (_stats(rows, labels) if count else [])
        ],
        "percentiles": [
            {**entry, "operand": ours[entry["operand"]]} for entry in percentiles
        ],
        "yield": _yield_entry(thresholds, fraction, count) if count else None,
        "compensator": _compensators(rows, names) if compensator != "none" else None,
        "nan_trials": nan_trials,
        "stop_reason": stop,
        "run_time_s": _finite(clock() - started),
    }
    if include_trials:
        result["trials"] = [
            {
                ours.get(k, k): v if isinstance(v, str) else _finite(v)
                for k, v in r.items()
            }
            for r in rows
        ]
    return result


class _Search:
    """What the two Tolerancing classes of a search share, for a lens and for a zoom.

    Such a Tolerancing can be stopped, and it raises when a compensator or a limited
    operand is not finite. ``reset`` is left alone: Optiland calls it while cleaning
    up.

    Args:
        system: What the Tolerancing below takes: the lens, or the
            ``MultiConfiguration`` of the positions of a zoom.
        limited: The indices of the operands that must be finite.
        cancel_token: Object with a ``cancelled`` flag.
        deadline: The ``clock`` reading at which the search stops.
        clock: A monotonic clock in seconds.
    """

    def __init__(
        self,
        system: Any,
        limited: tuple[int, ...],
        cancel_token: Any,
        deadline: float,
        clock: Callable[[], float],
    ) -> None:
        """Keep the stop conditions beside Optiland's own state."""
        super().__init__(system)
        self._limited = limited
        self._cancel_token = cancel_token
        self._deadline = deadline
        self._clock = clock

    def _check_stop(self) -> None:
        """Raise ``_StopRun`` once the token is set or the deadline passed."""
        if self._cancel_token.cancelled or self._clock() >= self._deadline:
            raise _StopRun

    def apply_compensators(self) -> dict[str, float]:
        """Apply the compensators, unless the search is to stop.

        Returns:
            What Optiland's ``apply_compensators`` returns.

        Raises:
            ValueError: If a compensator value is not finite.
        """
        self._check_stop()
        result = super().apply_compensators()
        if any(_finite(value) is None for value in result.values()):
            raise ValueError("the compensator found no focus")
        return result

    def evaluate(self) -> list[float]:
        """Evaluate the operands, unless the search is to stop.

        Returns:
            What Optiland's ``evaluate`` returns.

        Raises:
            ValueError: If a limited operand is NaN or infinite.
        """
        self._check_stop()
        values = super().evaluate()
        for index in self._limited:
            if _finite(values[index]) is None:
                raise ValueError(f"operand {index} is not finite")
        return values


class _SearchTolerancing(_Search, Tolerancing):
    """A Tolerancing of one lens for a search (see :class:`_Search`)."""


class _SearchZoomTolerancing(_Search, MultiConfigTolerancing):
    """A Tolerancing of a zoom's positions for a search (see :class:`_Search`)."""


def _inverse_row(
    tolerancing: Tolerancing, max_change: dict[int, float], max_factor: float
) -> dict[str, Any]:
    """Search the two limits of the one tolerance ``tolerancing`` holds.

    Args:
        tolerancing: A :class:`_SearchTolerancing`, or on a zoom a
            :class:`_SearchZoomTolerancing`, with one perturbation.
        max_change: Operand index to its allowed change.
        max_factor: The search ends at this many times the starting limit.

    Returns:
        ``tolerance``, ``minus``, ``plus``, the six columns of the result and
        ``reason``. A failure of either side leaves the six None and says why;
        a stop is raised on.
    """
    (given,) = tolerancing.perturbations
    row = {
        "tolerance": given.label,
        "minus": _finite(given.minus),
        "plus": _finite(given.plus),
    }
    try:
        analysis = InverseSensitivity(
            tolerancing,
            max_change,
            max_factor=max_factor,
            rtol=_INVERSE_RTOL,
            max_iter=_INVERSE_MAX_ITER,
        )
        analysis.run()
        found = analysis.get_results().iloc[0]
        scale = max(abs(given.minus), abs(given.plus))
        for side in ("minus", "plus"):
            start = abs(getattr(given, side)) or scale
            if abs(found[f"inverse_{side}"]) < _FAR_BELOW_START * start:
                raise ValueError(
                    "the limit found is far below the starting limit; start from "
                    "a smaller one"
                )
    except _StopRun:
        raise
    except Exception as exc:
        reason = (str(exc) or type(exc).__name__)[:_REASON_LENGTH]
        return {**row, **dict.fromkeys(_INVERSE_COLUMNS), "reason": reason}
    for side in ("minus", "plus"):
        capped = bool(found[f"capped_{side}"])
        row[f"inverse_{side}"] = _finite(found[f"inverse_{side}"])
        row[f"limiting_{side}"] = (
            None if capped else analysis.operand_names.index(found[f"limiting_{side}"])
        )
        row[f"capped_{side}"] = capped
    return {**row, "reason": None}


def run_inverse(
    optic: Optic,
    tolerances: list[dict],
    operands: list[dict],
    max_change: list[float | None],
    compensator: str,
    max_factor: float,
    *,
    table: dict[str, dict] | None = None,
    table_surfaces: list[int] | None = None,
    positions: Sequence[Optic] | None = None,
    names: Sequence[str] | None = None,
    sizes: Mapping[int, float] | None = None,
    cancel_token: Any,
    deadline: float,
    clock: Callable[[], float],
) -> dict[str, Any]:
    """Find for each tolerance alone the largest limits that hold the operands.

    Each tolerance runs through its own Optiland ``InverseSensitivity`` on one
    Tolerancing, so one that fails or is stopped leaves the rows before it.

    Args:
        optic: The lens copy to tolerance; its parts are restored afterwards.
        tolerances: Validated tolerance rows (see :func:`_build`), 0 within the
            limits of each; with the table, 1 to 200 tolerances.
        operands: Validated operand rows, 1 to 20.
        max_change: One allowed absolute change or None per operand, at least
            one of them a number.
        compensator: ``"none"`` or ``"quick_focus"``.
        max_factor: The search ends at this many times the starting limit.
        table: Tolerance type to its limits, or None for no table.
        table_surfaces: The surfaces the table is restricted to, None for all.
        positions: As for :func:`_build`.
        names: As for :func:`_build`.
        sizes: As for :func:`_build`.
        cancel_token: Object with a ``cancelled`` flag; set, the run stops.
        deadline: The ``clock`` reading at which the run stops.
        clock: A monotonic clock in seconds.

    Returns:
        ``operands`` (Optiland's labels, or see :func:`_operand_keys`), on a
        zoom ``positions``, ``nominal`` (None when the run stopped
        before it was finished), ``max_change``, ``max_factor``,
        ``tolerances``, ``tolerances_total``, ``tolerances_covered`` (rows
        returned, failed ones included), ``rows``, the ``compensator`` name,
        ``stop_reason``, ``run_time_s`` and ``sided_limits``: whether a
        tolerance of :data:`SIDE_TYPES` has limits.

    Raises:
        ValueError: If the nominal lens has no focus or a limited operand of it
            is not finite.
    """
    started = clock()
    limited = {i: value for i, value in enumerate(max_change) if value is not None}

    search = _SearchTolerancing if positions is None else _SearchZoomTolerancing

    def make(system: Any) -> Tolerancing:
        return search(system, tuple(limited), cancel_token, deadline, clock)

    tolerancing = _build(
        optic,
        tolerances,
        operands,
        compensator,
        None,
        table,
        table_surfaces,
        make,
        positions,
        names,
        sizes,
    )
    listed = _read_back(tolerancing)
    labels = [f"{i}: {operand}" for i, operand in enumerate(tolerancing.operands)]
    whole = list(tolerancing.perturbations)
    sided = tuple(tolerance_registry.get(name) for name in SIDE_TYPES)
    nominal = None
    rows: list[dict[str, Any]] = []
    stop = "done"
    try:
        try:
            tolerancing.reset()
            tolerancing.apply_compensators()
            nominal = [_finite(value) for value in tolerancing.evaluate()]
        finally:
            tolerancing.reset()
        for one in whole:
            tolerancing.perturbations = [one]
            rows.append(_inverse_row(tolerancing, limited, max_factor))
    except _StopRun:
        stop = "cancelled" if cancel_token.cancelled else "max_seconds"
    return {
        **_operand_keys(labels, operands, names)[1],
        "nominal": nominal,
        "max_change": list(max_change),
        "max_factor": max_factor,
        **listed,
        "tolerances_covered": len(rows),
        "rows": rows,
        "compensator": compensator,
        "stop_reason": stop,
        "run_time_s": _finite(clock() - started),
        "sided_limits": any(
            # a zoom wraps the type: its members are those of the positions
            isinstance(_member(one), sided) and row["reason"] is None
            for one, row in zip(whole, rows, strict=False)
        ),
    }
