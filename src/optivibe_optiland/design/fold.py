"""Say when a lens is folded, so that numbers in global axes are not given.

The image metrics, the spot and wavefront operands and tolerances, total track
and the last gap are computed in global x, y and z. The image numbers and the
last gap are defined for a last beam and an image normal along +z or -z, so the
tools that give them ask here first. Total track stays a difference of global
z, also on a beam along +z or -z.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import optiland.backend as be

from optivibe_optiland.design.result import on_numpy

if TYPE_CHECKING:
    from optiland.optic import Optic

__all__ = ["FOLD_FIX", "FOLD_LIMIT_DEG", "beam_off_axis", "fold_note"]

# The image numbers are under about 1 % wrong at this angle.
FOLD_LIMIT_DEG = 8.0
FOLD_FIX = (
    "unfold the lens for the numbers: leave out the plane fold mirrors and keep "
    "the path lengths"
)


def _from_z_line(vector: tuple[object, object, object]) -> float | None:
    """Degrees from 0 to 90 between a vector and the z line; None if not finite."""
    x, y, z = (float(np.ravel(be.to_numpy(value))[0]) for value in vector)
    if not all(map(math.isfinite, (x, y, z))):
        return None
    return math.degrees(math.atan2(math.hypot(x, y), abs(z)))


@on_numpy
def beam_off_axis(lens: Optic) -> float | None:
    """How far the image plane or the last beam is turned from the z line.

    The larger of two angles, each to +z or -z alike: that of the image surface's
    normal at its vertex, with all its tilts, and that of the on-axis chief ray
    after the last surface, at the primary wavelength. A chief ray that is lost
    (as behind a central obscuration) is left out.

    Args:
        lens: The lens to read. It is not modified.

    Returns:
        The angle in degrees, from 0 to 90, or None when the image normal cannot
        be read. It never raises.
    """
    try:
        normal = _from_z_line(lens.surfaces[-1].geometry.cs.frame_in_gcs[1])
    except Exception:  # noqa: BLE001 - this question never fails a tool
        return None
    if normal is None:
        return None
    try:
        ray = lens.trace_generic(0.0, 0.0, 0.0, 0.0, float(lens.primary_wavelength))
        if float(np.ravel(be.to_numpy(ray.i))[0]) > 0.0:
            beam = _from_z_line((ray.L, ray.M, ray.N))
            if beam is not None:
                return max(normal, beam)
    except Exception:  # noqa: BLE001 - a lens that does not trace has no beam
        pass
    return normal


def fold_note(lens: Optic) -> str | None:
    """Say why numbers in global axes would be wrong on this lens.

    Args:
        lens: The lens to read. It is not modified.

    Returns:
        The reason, or None at or below ``FOLD_LIMIT_DEG`` and when the angle
        cannot be read.
    """
    angle = beam_off_axis(lens)
    if angle is None or angle <= FOLD_LIMIT_DEG:
        return None
    return (
        f"the beam or the image plane is turned {angle:.1f} degrees from the z "
        "axis, and this tool computes in global x, y and z: its numbers would be "
        "wrong"
    )
