"""A lens at another temperature: a thin call into Optiland's thermal model.

``lens_at_temperature`` builds the new lens with
``optiland.environment.optic_at_temperature``, reads the effective focal
length at the reference temperature and at the new one, optionally runs
Optiland's own ``ThermalFocusShift``, and names the solid media whose glass
data has no thermal index coefficients (they keep their room-temperature
index; only their expansion is modelled). Nothing is gauged here that
Optiland does not already compute.

The arguments are checked by the caller. This module has no mcp import and
does not import the tool layer.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import optiland.backend as be
from optiland.analysis.thermal_focus_shift import ThermalFocusShift
from optiland.environment import optic_at_temperature
from optiland.materials import MaterialAtConditions

from optivibe_optiland.refusals import Refusal, refuse

if TYPE_CHECKING:
    from collections.abc import Sequence

    from optiland.optic import Optic

# Step used to probe whether a glass's index depends on temperature at all.
_PROBE_STEP_C = 10.0
_NO_INDEX_WARNING = (
    "these materials keep their room-temperature index; only expansion is modelled"
)


def _scalar(value: Any) -> float:
    """Return a backend scalar or one-element array as a Python float."""
    return float(np.ravel(be.to_numpy(value))[0])


def _is_solid(material: Any, wavelength: float) -> bool:
    """Whether a medium is a solid: it exists and its index is not exactly 1."""
    return material is not None and _scalar(material.n(wavelength)) != 1.0


def solid_surfaces(optic: Optic) -> list[int]:
    """List the surfaces whose following medium is a solid.

    Args:
        optic: The lens to read.

    Returns:
        The indices ``i`` in ``0..N-2`` whose post-surface material has an
        index other than exactly 1 at the primary wavelength.
    """
    wavelength = float(optic.primary_wavelength)
    surfaces = list(optic.surfaces)
    return [
        i
        for i in range(len(surfaces) - 1)
        if _is_solid(surfaces[i].material_post, wavelength)
    ]


def _name(material: Any) -> str:
    """Return the public display name of a material."""
    return str(getattr(material, "display_name", type(material).__name__))


def no_thermal_index_data(
    optic: Optic, reference_temperature: float, pressure: float
) -> list[dict[str, Any]]:
    """List the solid media whose index does not change with temperature.

    A medium is listed when its index at ``reference_temperature + 10`` equals
    its index at ``reference_temperature`` exactly, both read through
    ``MaterialAtConditions``.

    Args:
        optic: The room-temperature lens.
        reference_temperature: The reference temperature in degrees Celsius.
        pressure: The pressure in atmospheres.

    Returns:
        One ``{"surface": int, "material": str}`` row per such medium.
    """
    wavelength = float(optic.primary_wavelength)
    rows: list[dict[str, Any]] = []
    for i in solid_surfaces(optic):
        material = optic.surfaces[i].material_post
        warm = MaterialAtConditions(
            material, reference_temperature + _PROBE_STEP_C, pressure
        )
        ref = MaterialAtConditions(material, reference_temperature, pressure)
        if _scalar(warm.n(wavelength)) == _scalar(ref.n(wavelength)):
            rows.append({"surface": i, "material": _name(material)})
    return rows


def _finite_list(values: Any) -> list[float] | None:
    """Return an array as a list of floats, or None when any is not finite."""
    numbers = [float(v) for v in np.ravel(be.to_numpy(values))]
    return numbers if all(math.isfinite(v) for v in numbers) else None


def lens_at_temperature(
    optic: Optic,
    temperature: float,
    reference_temperature: float,
    mount_cte: float,
    medium_cte: dict[int, float] | None,
    pressure: float,
    focus_shift_temperatures: Sequence[float] | None,
) -> tuple[Optic, dict[str, Any]]:
    """Build the lens at ``temperature`` and read its thermal numbers.

    Args:
        optic: The room-temperature lens; it is never modified.
        temperature: The new temperature in degrees Celsius.
        reference_temperature: The temperature the lens is designed at.
        mount_cte: The mount's expansion coefficient in 1/K.
        medium_cte: Expansion overrides keyed by surface index, or None.
        pressure: The pressure in atmospheres.
        focus_shift_temperatures: Temperatures for Optiland's focus-shift
            table, or None for no table.

    Returns:
        The new lens and the result fields: ``temperature``,
        ``reference_temperature``, ``mount_cte``, ``efl``, ``focus_shift``,
        ``no_thermal_index_data`` and ``warnings``.

    Raises:
        ValueError: A refusal for a lens that is already at a temperature, an
            afocal lens, or a focus shift that is not finite; Optiland's own
            ValueError and UnsupportedParaxialGeometryError pass through.
    """
    if any(
        isinstance(surface.material_post, MaterialAtConditions)
        for surface in optic.surfaces
    ):
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            "this lens is already at a temperature (a glass is wrapped in "
            "MaterialAtConditions)",
            fix="call lens_at_temperature on the room-temperature lens",
        )
    obj = optic.object_surface
    if (
        obj is not None
        and not obj.is_infinite
        and not _is_solid(obj.material_post, float(optic.primary_wavelength))
    ):
        # Optiland takes the air in front of the lens for a gap of the mount and
        # would expand the distance to the object, which is no part of the lens.
        medium_cte = {0: 0.0, **(medium_cte or {})}
    kwargs: dict[str, Any] = {
        "pressure": pressure,
        "reference_temperature": reference_temperature,
        "mount_cte": mount_cte,
        "medium_cte": medium_cte,
    }
    reference = optic_at_temperature(optic, reference_temperature, **kwargs)
    new = optic_at_temperature(optic, temperature, **kwargs)
    efl_reference = _scalar(reference.paraxial.f2())
    efl_new = _scalar(new.paraxial.f2())
    if not (math.isfinite(efl_reference) and math.isfinite(efl_new)):
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            "lens_at_temperature needs a focal lens",
            fix="use a lens with a finite effective focal length",
        )

    focus_shift = None
    if focus_shift_temperatures is not None:
        data = ThermalFocusShift(
            optic, temperatures=list(focus_shift_temperatures), **kwargs
        ).data
        defocus = _finite_list(data["defocus"])
        change = _finite_list(data["focal_length_change"])
        if defocus is None or change is None:
            raise refuse(
                Refusal.UNSUPPORTED_SYSTEM,
                "thermal focus shift is not finite for this lens",
                fix="use a focal lens with a finite paraxial focus",
            )
        focus_shift = {
            "temperatures": [float(t) for t in focus_shift_temperatures],
            "defocus_mm": defocus,
            "focal_length_change_mm": change,
        }

    missing = no_thermal_index_data(optic, reference_temperature, pressure)
    return new, {
        "temperature": temperature,
        "reference_temperature": reference_temperature,
        "mount_cte": mount_cte,
        "efl": {"reference": efl_reference, "at_temperature": efl_new},
        "focus_shift": focus_shift,
        "no_thermal_index_data": missing,
        "warnings": [_NO_INDEX_WARNING] if missing else [],
    }
