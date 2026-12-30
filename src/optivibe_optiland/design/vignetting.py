"""Say which fields of a lens carry vignetting factors.

A factor narrows the traced pupil, or widens it when negative, and every size,
image quality and verdict is then that of this pupil.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from optiland.optic import Optic

__all__ = ["vignetting_warnings"]


# The most fields a warning names.
_MAX_NAMED = 8


def vignetting_warnings(lens: Optic) -> list[str]:
    """Name the fields that have vignetting factors.

    Args:
        lens: The lens to look at. It is not changed.

    Returns:
        One ``vignetting_factors`` warning with the fields whose vx or vy is not
        0, in the order of the fields, at most 8 of them; or none. A field that
        cannot be read is passed over.
    """
    named = []
    for field in lens.fields.fields:
        try:
            # adding 0.0 writes a minus zero as 0
            x, y, vx, vy = (
                float(value) + 0.0 for value in (field.x, field.y, field.vx, field.vy)
            )
        except Exception:  # noqa: BLE001 - a warning never fails the call
            continue
        if vx != 0 or vy != 0:
            at = f"x = {x:g}, y = {y:g}" if x != 0 else f"y = {y:g}"
            named.append(f"{at} (vx {vx:g}, vy {vy:g})")
    if not named:
        return []
    listed = ", ".join(named[:_MAX_NAMED])
    if len(named) > _MAX_NAMED:
        listed += f", and {len(named) - _MAX_NAMED} more"
    return [
        f"vignetting_factors: this lens has vignetting factors at {listed}. Sizes, "
        "edges, working F/#, image quality and verdicts are those of the pupil they "
        "leave, not of the full aperture. Tell the user. If the brief does not allow "
        "vignetting, clear them and judge again: set_system with all six system "
        "arguments and the weights, without vignetting (it takes y fields only)."
    ]
