"""Take the pickups and solves off a lens that comes in, and keep its values.

The server works on fixed values: its edits do not follow pickups and solves,
so a lens with links is rebuilt from its dictionary without them. No
``update()`` is run: every value stays as stored.
"""

from __future__ import annotations

import copy
import math
import numbers
from typing import Any

import numpy as np
from optiland.optic import Optic

_PICKUP_NOUNS = ("radius", "conic")
_HEIGHT_SOLVES = {
    "MarginalRayHeightThicknessSolve": "marginal",
    "ChiefRayHeightThicknessSolve": "chief",
}
_ANGLE_SOLVES = {
    "MarginalRayAngleCurvatureSolve": "marginal",
    "ChiefRayAngleCurvatureSolve": "chief",
}


def has_links(data: Any) -> bool:
    """Say whether the dictionary of a lens holds a pickup or a solve.

    Args:
        data: A lens as ``Optic.to_dict`` writes it; anything else holds none.

    Returns:
        True when ``pickups`` or ``solves["solves"]`` is a list that is not
        empty.
    """
    if not isinstance(data, dict):
        return False
    pickups, solves = data.get("pickups"), data.get("solves")
    solves = solves.get("solves") if isinstance(solves, dict) else None
    return any(isinstance(found, list) and found != [] for found in (pickups, solves))


def lens_without_links(data: dict[str, Any]) -> tuple[Optic, list[str]]:
    """Build a lens from its dictionary, leaving its pickups and solves out.

    Thicknesses and coordinates become plain floats. On a lens without a
    ``reference_cs`` or a tilt about x or y, every stored gap is then set to the
    difference of the positions, and surface 1 is put at z = 0.

    Args:
        data: A lens with links, as ``Optic.to_dict`` writes it. It is not
            changed.

    Returns:
        The lens, and one text per link, pickups first.

    Raises:
        TypeError: When a thickness or a coordinate is not one real number.
    """
    data = copy.deepcopy(data)
    surfaces = data["surface_group"]["surfaces"]
    pickups, solves = data.get("pickups"), data.get("solves")
    solves = solves.get("solves") if isinstance(solves, dict) else None
    # What is no list counts as none, as in has_links.
    pickups = pickups if isinstance(pickups, list) else []
    solves = solves if isinstance(solves, list) else []
    image = len(surfaces) - 1
    texts = [_pickup_text(entry) for entry in pickups]
    texts += [_solve_text(entry, image) for entry in solves]
    data["pickups"] = []
    data["solves"] = {"solves": []}

    systems = [surface["geometry"]["cs"] for surface in surfaces]
    for surface, cs in zip(surfaces, systems, strict=True):
        surface["thickness"] = _number(surface["thickness"])
        for key in ("x", "y", "z", "rx", "ry", "rz"):
            cs[key] = _number(cs[key])
    if all(
        cs["reference_cs"] is None and cs["rx"] == 0 and cs["ry"] == 0 for cs in systems
    ):
        z = [cs["z"] for cs in systems]
        for k in range(image):
            if math.isfinite(z[k]):
                surfaces[k]["thickness"] = z[k + 1] - z[k]
        for cs, value in zip(systems, z, strict=True):
            cs["z"] = value - z[1]

    return Optic.from_dict(data), texts


def _number(value: Any) -> float:
    """Return one real number, also out of an array or list that holds only it."""
    if (isinstance(value, list) and len(value) == 1) or (
        isinstance(value, np.ndarray) and value.shape == (1,)
    ):
        value = value[0]
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{value!r} is not one real number")
    try:
        return float(value)
    except OverflowError as exc:
        raise TypeError("not one real number that a float can hold") from exc


def _shown(value: Any) -> str:
    """Return a number of a link as its text shows it, without ``-0``."""
    return f"{_number(value) + 0.0:g}"


def _pickup_text(entry: Any) -> str:
    """Say what one pickup did, or "a pickup" when its entry cannot say."""
    try:
        kind = entry["attr_type"]
        if not isinstance(kind, str) or not kind:
            return "a pickup"
        path = kind.partition("[i].")[2]
        if kind in _PICKUP_NOUNS or kind == "thickness" or path:
            target = _shown(entry["target_surface_idx"])
            source = _shown(entry["source_surface_idx"])
            if kind == "thickness":
                text = (
                    f"the gap after surface {target} copies the gap after surface "
                    f"{source}"
                )
            else:
                what = f"the {kind}" if kind in _PICKUP_NOUNS else path
                text = f"surface {target} copies {what} of surface {source}"
        else:
            text = f"a pickup on {kind}"
        scale, offset = entry.get("scale", 1), entry.get("offset", 0)
        if _number(scale) != 1:
            text += f" times {_shown(scale)}"
        if _number(offset) != 0:
            text += f" plus {_shown(offset)}"
    except (AttributeError, KeyError, TypeError, ValueError):
        return "a pickup"
    return text


def _solve_text(entry: Any, image: int) -> str:
    """Say what one solve held, or "a solve" when its entry cannot say."""
    try:
        kind = entry["type"]
        if not isinstance(kind, str) or not kind:
            return "a solve"
        if kind == "QuickFocusSolve":
            return "the last gap holds the best focus"
        if kind in _HEIGHT_SOLVES:
            surface = _number(entry["surface_idx"])
            height = _number(entry["height"])
            ray = _HEIGHT_SOLVES[kind]
            if ray == "marginal" and height == 0 and surface == image:
                return "the last gap holds the paraxial focus"
            if surface >= 1:
                return (
                    f"the gap before surface {_shown(surface)} holds the {ray} ray "
                    f"height {_shown(height)} mm there"
                )
        if kind in _ANGLE_SOLVES:
            return (
                f"the radius of surface {_shown(entry['surface_idx'])} holds the "
                f"{_ANGLE_SOLVES[kind]} ray angle {_shown(entry['angle'])}"
            )
    except (KeyError, TypeError, ValueError):
        return "a solve"
    return f"a solve of type {kind}"
