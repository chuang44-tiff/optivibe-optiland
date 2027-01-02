"""A zoom as one lens plus a table of gaps, and the lens of each position.

Position 0 is the lens itself; the table holds the gaps of the other positions
only. A position's lens is built from the two when it is asked for, so an edit
of the one lens is an edit of every position.

A zoom file is what Optiland's MultiConfiguration writes for the position
lenses, without links, plus the key ``optivibe_zoom``. It is read as position 0
and the gaps, and taken only when every position built from those equals its
configuration.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import optiland.backend as be
from optiland.fileio.optiland_handler import OptilandEncoder

from optivibe_optiland.design.links import lens_from_data

if TYPE_CHECKING:
    from optiland.optic import Optic

__all__ = [
    "Zoom",
    "ZoomFileError",
    "ZoomGapError",
    "apply_gaps",
    "check_zoom",
    "position_lens",
    "position_numbers",
    "read_zoom",
    "refresh_paraxial",
    "zoom_table",
]

# How far a gap may be from the table after the lens has been updated, in mm.
_GAP_TOL = 1e-9


class ZoomGapError(ValueError):
    """A moving gap of a position does not hold the value of the table."""


class ZoomFileError(ValueError):
    """A zoom file cannot be taken; the message says why and where."""


@dataclass(frozen=True)
class Zoom:
    """The positions of one zoom lens.

    Args:
        names: One name per position.
        surfaces: The surfaces whose gap moves, ascending.
        gaps: For positions 1 and up, the gap in mm after each of ``surfaces``,
            keyed by surface number. The gaps of position 0 stand in the lens.
    """

    names: tuple[str, ...]
    surfaces: tuple[int, ...]
    gaps: tuple[dict[int, float], ...]


def _float(value: Any) -> float:
    return float(np.ravel(be.to_numpy(value))[0])


def _finite(value: Any) -> float | None:
    number = _float(value)
    return number if math.isfinite(number) else None


def refresh_paraxial(lens: Optic, warns: list[str]) -> None:
    """Update the semi-apertures once the lens is ready to trace, or note why not.

    Args:
        lens: The edited lens, always a copy at this point.
        warns: The list a failure is reported in.
    """
    if (
        not any(surface.is_stop for surface in lens.surfaces)
        or lens.aperture is None
        or not len(lens.fields)
        or not len(lens.wavelengths)
    ):
        return
    try:
        lens.updater.update_paraxial()
    except Exception as exc:
        warns.append(f"update_paraxial failed: {type(exc).__name__}: {exc}")


def apply_gaps(lens: Optic, gaps: dict[int, float], warns: list[str]) -> None:
    """Give a lens the gaps of one position, in place.

    The gaps are set, the pickups and solves are applied, the semi-apertures are
    refreshed, and the gaps are read back.

    Args:
        lens: The lens to change, always a copy.
        gaps: The gap in mm after each surface, keyed by surface number.
        warns: The list a failed refresh of the semi-apertures is reported in.

    Raises:
        ZoomGapError: When a gap does not hold its value afterwards, as with a
            pickup or a solve on it.
        UnsupportedParaxialGeometryError: When Optiland cannot move the
            surfaces of this lens along z.
    """
    for surface, value in gaps.items():
        lens.updater.set_thickness(value, surface)
    lens.updater.update()
    refresh_paraxial(lens, warns)
    for surface, value in gaps.items():
        held = _float(lens.surfaces[surface].thickness)
        if not abs(held - value) <= _GAP_TOL:
            raise ZoomGapError(
                f"the gap after surface {surface} is {held!r} mm after the update, "
                f"not the {value!r} mm of the table"
            )


def position_lens(lens: Optic, zoom: Zoom, index: int) -> Optic:
    """Build the lens of one position.

    Args:
        lens: The lens of position 0. It is not changed.
        zoom: The table of the other positions.
        index: The position, from 0.

    Returns:
        A copy of the lens with that position's gaps; for position 0 the plain
        copy.

    Raises:
        ZoomGapError: When a gap of the table does not hold.
        UnsupportedParaxialGeometryError: When Optiland cannot move the
            surfaces of this lens along z.
    """
    view = copy.deepcopy(lens)
    if index:
        apply_gaps(view, zoom.gaps[index - 1], [])
    return view


def position_numbers(lens: Optic) -> dict[str, float | None]:
    """Read the paraxial numbers that tell the positions of a zoom apart.

    Args:
        lens: The lens of one position. It is not modified.

    Returns:
        ``efl_mm``, ``fno``, ``epd_mm`` and ``total_track_mm``, each None when it
        is not finite.
    """
    paraxial = lens.paraxial
    return {
        "efl_mm": _finite(paraxial.f2()),
        "fno": _finite(paraxial.FNO()),
        "epd_mm": _finite(paraxial.EPD()),
        "total_track_mm": _finite(lens.total_track),
    }


def zoom_table(lens: Optic, zoom: Zoom) -> list[dict[str, Any]]:
    """Return the table of a zoom, position 0 as the lens holds it now.

    Args:
        lens: The lens of position 0. It is not modified.
        zoom: The table of the other positions.

    Returns:
        One ``{index, name, gaps}`` per position, ``gaps`` keyed by the surface
        number as text.
    """
    first = {s: _finite(lens.surfaces[s].thickness) for s in zoom.surfaces}
    return [
        {
            "index": index,
            "name": name,
            "gaps": {str(s): gaps[s] for s in zoom.surfaces},
        }
        for index, (name, gaps) in enumerate(
            zip(zoom.names, (first, *zoom.gaps), strict=True)
        )
    ]


def read_zoom(data: Any) -> tuple[Optic, list[dict[str, Any]]]:
    """Read the lens and the positions of a zoom file.

    Args:
        data: The file, parsed from JSON.

    Returns:
        The lens of configuration 0, and the positions in the form set_zoom
        takes: the gaps are those the configurations hold at the moving
        surfaces.

    Raises:
        ZoomFileError: When the file does not have the form save_lens writes.
    """
    try:
        return _read_zoom(data)
    except ZoomFileError:
        raise
    except Exception as exc:
        raise ZoomFileError(
            f"the zoom file could not be read: {type(exc).__name__}: {exc}"
        ) from exc


def _read_zoom(data: Any) -> tuple[Optic, list[dict[str, Any]]]:
    keys = {"version", "configurations", "links", "optivibe_zoom"}
    # the mounting rim of the lens, there only with one
    if not isinstance(data, dict) or set(data) - {"optivibe_rim"} != keys:
        raise ZoomFileError(
            f"the keys of a zoom file are {', '.join(sorted(keys))}, no more and "
            "no fewer, except optivibe_rim for a lens with a mounting rim"
        )
    if type(data["version"]) is not int or data["version"] != 1:
        raise ZoomFileError("version is not 1")
    ours = data["optivibe_zoom"]
    if not isinstance(ours, dict) or set(ours) != {"names", "surfaces"}:
        raise ZoomFileError("optivibe_zoom must have exactly names and surfaces")
    if data["links"] != []:
        raise ZoomFileError("links is not an empty list")
    configs = data["configurations"]
    if (
        not isinstance(configs, list)
        or not configs
        or not all(isinstance(config, dict) for config in configs)
    ):
        raise ZoomFileError("configurations is not a list of one lens or more")
    counts = []
    for index, config in enumerate(configs):
        try:
            counts.append(len(config["surface_group"]["surfaces"]))
        except Exception as exc:
            raise ZoomFileError(f"configuration {index} has no surfaces") from exc
        if counts[index] != counts[0]:
            raise ZoomFileError(
                f"configuration {index} has {counts[index]} surfaces, not {counts[0]}"
            )
    names, surfaces = ours["names"], ours["surfaces"]
    if (
        not isinstance(names, list)
        or len(names) != len(configs)
        or not all(isinstance(n, str) and n == n.strip() for n in names)
    ):
        raise ZoomFileError(
            "names must be one text per configuration, without blanks at its ends"
        )
    if (
        not isinstance(surfaces, list)
        or not surfaces
        or not all(type(s) is int and 1 <= s <= counts[0] - 2 for s in surfaces)
        or any(a >= b for a, b in zip(surfaces, surfaces[1:], strict=False))
    ):
        raise ZoomFileError(
            f"surfaces must be whole numbers from 1 to {counts[0] - 2}, ascending"
        )
    for index, config in enumerate(configs):
        if config.get("pickups") != [] or config.get("solves") != {"solves": []}:
            raise ZoomFileError(
                f"configuration {index}: pickups and solves must be there and empty"
            )
    try:
        lens = lens_from_data(configs[0])
    except Exception as exc:
        raise ZoomFileError(
            f"configuration 0 could not be read: {type(exc).__name__}: {exc}"
        ) from exc
    positions = [
        {
            "name": name,
            "gaps": {
                str(s): config["surface_group"]["surfaces"][s]["thickness"]
                for s in surfaces
            },
        }
        for name, config in zip(names, configs, strict=True)
    ]
    return lens, positions


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _same_value(built: Any, held: Any, path: str) -> bool:
    if type(built) is type(held) and built == held:
        return True
    if not (_is_number(built) and _is_number(held)):
        return False
    # a stored 0 was not set; the object's place is compared by its z
    if path == "/surface_group/surfaces/0/thickness" and held == 0:
        return True
    # a gap or a vertex position of 0 has no relative tolerance
    absolute = _GAP_TOL if path.endswith(("/thickness", "/cs/z")) else 0.0
    return math.isclose(built, held, rel_tol=1e-9, abs_tol=absolute)


def _difference(built: Any, held: Any, path: str = "") -> str | None:
    """Return the path of the first difference, keys in sorted order, or None.

    A key that ``held`` lacks and whose value in ``built`` is None is no
    difference: the file does not mention it and the lens has none. Nor is the
    ``surface_type`` "paraxial" of an ideal lens, which Optiland 0.7.1 does not
    write.
    """
    if isinstance(built, dict) and isinstance(held, dict):
        for key in sorted(built.keys() | held.keys()):
            at = f"{path}/{key}"
            if key not in held and (
                built[key] is None
                or (key == "surface_type" and built[key] == "paraxial")
            ):
                continue
            if key not in built or key not in held:
                return at
            found = _difference(built[key], held[key], at)
            if found is not None:
                return found
        return None
    if isinstance(built, list) and isinstance(held, list):
        if len(built) != len(held):
            return path
        for index, (one, other) in enumerate(zip(built, held, strict=True)):
            found = _difference(one, other, f"{path}/{index}")
            if found is not None:
                return found
        return None
    try:
        same = _same_value(built, held, path)
    except Exception:  # noqa: BLE001 - what cannot be compared differs
        same = False
    return None if same else path


def check_zoom(
    data: Any,
    lens: Optic,
    zoom: Zoom,
    reason: str = "is not position 0 with other air gaps",
) -> None:
    """Refuse a zoom file whose configurations are not one lens with other gaps.

    Args:
        data: The file read_zoom took.
        lens: The lens of position 0, built from the file or the session's. It
            is not changed.
        zoom: The table that goes with ``lens``.
        reason: What the refusal says of the position that differs.

    Raises:
        ZoomFileError: Naming the first position and the first value that differ.
    """
    for index, held in enumerate(data["configurations"]):
        view = position_lens(lens, zoom, index)
        built = json.loads(json.dumps(view.to_dict(), cls=OptilandEncoder))
        path = _difference(built, held)
        if path is not None:
            raise ZoomFileError(f"position {index} {reason}: {path}")
