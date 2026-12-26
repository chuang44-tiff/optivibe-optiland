"""Say which glasses of a lens are asked for a wavelength outside their data.

A material can be asked for a wavelength outside its data set. What it then
gives is an extrapolation, nothing, or the last value of a table.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import optiland.backend as be
from optiland.materials import Material, MaterialAtConditions

from optivibe_optiland.design.result import on_numpy

if TYPE_CHECKING:
    from collections.abc import Sequence

    from optiland.materials import BaseMaterial
    from optiland.optic import Optic

__all__ = ["RANGE_TOL", "glass_range_warnings", "holds"]


# A wavelength this far beyond an end of a range, relative to it, is still inside.
RANGE_TOL = 1e-6


def holds(low: float, high: float, wavelength: float) -> bool:
    """True if the range from ``low`` to ``high`` um holds the wavelength.

    Args:
        low: The shortest wavelength of the range in um.
        high: The longest wavelength of the range in um.
        wavelength: The wavelength in um.
    """
    return low * (1.0 - RANGE_TOL) <= wavelength <= high * (1.0 + RANGE_TOL)


def _listed(values: Sequence[float]) -> str:
    """Return numbers as "8", "8 and 10" or "8, 10 and 12"."""
    texts = [f"{value:g}" for value in values]
    head = ", ".join(texts[:-1])
    return f"{head} and {texts[-1]}" if head else texts[-1]


def _name(material: BaseMaterial) -> str:
    """Return a material's name, followed by its reference when it has one."""
    if isinstance(material, MaterialAtConditions):
        material = material.material
    if isinstance(material, Material):
        if material.reference:
            return f"{material.name}, {material.reference}"
        return material.name
    return material.display_name


def _has_index(material: BaseMaterial, wavelength: float) -> bool:
    """True if the material gives a finite index at the wavelength."""
    try:
        with np.errstate(invalid="ignore", divide="ignore"):
            index = material.n(wavelength)
        return math.isfinite(float(np.ravel(be.to_numpy(index))[0]))
    except Exception:  # noqa: BLE001 - an index that cannot be read is none
        return False


@on_numpy
def glass_range_warnings(lens: Optic) -> list[str]:
    """Name the glasses used at a wavelength outside their data.

    Every medium of the lens counts, from the object's to the one before the
    image surface, except air and a material without a known range.

    Args:
        lens: The lens to look at. It is not changed.

    Returns:
        One ``glass_range`` warning per data set, with its surfaces, in the
        order of their first surface. A material that cannot be checked gives
        none, and so does a lens without wavelengths.
    """
    wavelengths = [float(w) for w in lens.wavelengths.get_wavelengths()]
    found: dict[tuple[str, float, float], tuple[list[int], list[float], list]] = {}
    for index in range(len(lens.surfaces) - 1):
        try:
            material = lens.surfaces[index].material_post
            name = _name(material)
            if name.lower() == "air":
                continue
            limits = material.spectral_range("n")
            if limits is None or not all(math.isfinite(v) for v in limits):
                continue
            low, high = limits
            outside = [w for w in wavelengths if not holds(low, high, w)]
            if not outside:
                continue
            key = (name, low, high)
            if key not in found:
                none = [w for w in outside if not _has_index(material, w)]
                found[key] = ([], outside, none)
            found[key][0].append(index)
        except Exception:  # noqa: BLE001 - a warning never fails the call
            continue
    warns = []
    for (name, low, high), (surfaces, outside, none) in found.items():
        text = (
            f"glass_range: surface {_listed(surfaces)}, {name}: {_listed(outside)} um "
            f"{'lies' if len(outside) == 1 else 'lie'} outside its data ({low:g} to "
            f"{high:g} um), so its index there is not reliable"
        )
        if none:
            text += f"; at {_listed(none)} um it has none"
        warns.append(f"{text}. Tell the user.")
    return warns
