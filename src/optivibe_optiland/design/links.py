"""Take the pickups and solves off a lens that comes in, and keep its values.

The server works on fixed values: its edits do not follow pickups and solves,
so a lens with links is rebuilt from its dictionary without them. No
``update()`` is run: every value stays as stored. ``gaps_from_positions``
stands here too, as the other repair of a lens that comes in.
"""

from __future__ import annotations

import copy
import math
import numbers
from typing import Any

import numpy as np
import optiland.backend as be
from optiland.interactions import ThinLensInteractionModel
from optiland.optic import Optic
from optiland.paraxial_path import (
    UnsupportedParaxialGeometryError,
    require_global_z_geometry,
)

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

    Thicknesses and coordinates become plain floats; a surface without a
    thickness counts as 0, as Optiland loads it. On a lens without a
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
        surface["thickness"] = _number(surface.get("thickness", 0.0))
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

    return lens_from_data(data), texts


def lens_from_data(data: dict[str, Any]) -> Optic:
    """Build a lens from its dictionary; an ideal lens keeps its focal length.

    Every lens is rebuilt here: ``Optic.from_dict`` of 0.7.1 loses surface kinds.

    Args:
        data: A lens as ``Optic.to_dict`` writes it.

    Returns:
        The lens, its ideal lenses named.
    """
    lens = Optic.from_dict(data)
    name_ideal_lenses(lens)
    return lens


def name_ideal_lenses(lens: Optic) -> None:
    """Give each ideal lens of a lens that comes in its surface kind, in place.

    Optiland 0.7.1 does not save the kind of a surface, and its paraxial trace
    asks for it: a loaded ideal lens had no power.

    Args:
        lens: A lens that comes in.
    """
    for surface in lens.surfaces.surfaces:
        model = getattr(surface, "interaction_model", None)
        if surface.surface_type is None and isinstance(model, ThinLensInteractionModel):
            surface.surface_type = "paraxial"


def gaps_from_positions(lens: Optic) -> None:
    """Set each stored thickness of a lens to the gap its positions hold.

    The lens is changed in place. It is left as it is when it has fewer than 2
    surfaces, a position that is no finite number (the object at minus infinity
    aside), a ``reference_cs``, or a beam that leaves the z axis. When a value
    was changed, or the object is at a finite distance, surface 1 is also put at
    z = 0: Optiland does so at the first changed gap and leaves the object where
    it is.

    Args:
        lens: A lens that comes in.
    """
    # Older Optiland JSON files hold no thickness, and Optiland loads 0; a lens
    # built with z= stores 0 too. Such a lens traces right, but Optiland rebuilds
    # every position from the stored values at the first edit.
    surfaces = lens.surfaces.surfaces
    if len(surfaces) < 2:
        return
    try:
        z = [_number(be.to_numpy(s.geometry.cs.z)) for s in surfaces]
    except TypeError:
        return
    if not (all(map(math.isfinite, z[1:])) and z[0] < math.inf):
        return
    if any(s.geometry.cs.reference_cs is not None for s in surfaces):
        return
    try:
        require_global_z_geometry(lens.surfaces, "the check of the gaps")
    except UnsupportedParaxialGeometryError:
        return
    changed = False
    for k, surface in enumerate(surfaces[:-1]):
        gap = z[k + 1] - z[k]
        try:
            stored = _number(be.to_numpy(surface.thickness))
        except TypeError:
            stored = math.nan
        # 32-bit positions hold about 7 digits. A missing thickness loads as 0,
        # so a stored 0 agrees only with a gap of exactly 0.
        near = 3e-7 * max(1.0, abs(z[k]), abs(z[k + 1])) if stored else 0.0
        if not math.isclose(stored, gap, rel_tol=0.0, abs_tol=near):
            surface.thickness = gap
            changed = True
    if (changed or math.isfinite(z[0])) and z[1] != 0:
        for surface, value in zip(surfaces, z, strict=True):
            surface.geometry.cs.z = be.array(value - z[1])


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
