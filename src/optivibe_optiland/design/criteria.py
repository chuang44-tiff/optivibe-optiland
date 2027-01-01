"""Portable acceptance criteria for a lens-design task.

A criteria file is JSON that pairs a system definition (aperture, field, object
distance, wavelengths) with a list of graded and ungraded rows, each traced to a
quote in the task brief. The loader is strict: anything it cannot make sense of is a
``ValueError``, never a silent default that could change a verdict. Only an unknown
*metric name* on a graded row loads, so that the grader can refuse it visibly at
grade time.

Supported: systems with the object at infinity or at a finite distance, and fields by
angle, paraxial image height, object height or real image height.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from optivibe_optiland.design.verify import Rim

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = [
    "FIELD_GRID",
    "METRICS",
    "SCALAR_METRICS",
    "Criteria",
    "Criterion",
    "RimRangeError",
    "Source",
    "SystemSpec",
    "load_criteria",
    "parse_criteria",
    "parse_rim",
]

FIELD_GRID: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
SCALAR_METRICS: frozenset[str] = frozenset(
    {
        "efl_mm",
        "fno",
        "working_fno",
        "bfd_mm",
        "total_track_mm",
        "min_edge_glass_mm",
        "min_center_glass_mm",
        "min_center_air_mm",
        "min_edge_air_mm",
    }
)
METRICS: frozenset[str] = frozenset(
    {
        "efl_mm",
        "fno",
        "working_fno",
        "mtf_poly",
        "rms_wfe_waves",
        "rms_wfe_poly_waves",
        "rms_spot_um",
        "distortion_pct",
        "lateral_color_um",
        "relative_illumination",
        "chief_ray_angle_deg",
        "bfd_mm",
        "total_track_mm",
        "min_edge_glass_mm",
        "min_center_glass_mm",
        "min_center_air_mm",
        "min_edge_air_mm",
    }
)

_APERTURE_TYPES = ("FNO", "EPD", "objectNA")
# by field type: the key of its full field in a criteria file
_FIELD_KEYS = {
    "angle": "field_max_deg",
    "paraxial_image_height": "field_max_mm",
    "object_height": "field_max_mm",
    "real_image_height": "field_max_mm",
}
_DISTANCE_KEYS = ("object_distance_mm", "object_distance_rel_tol")
_COMPARATORS = ("ge", "le", "within")
_CLASSES = ("required", "target", "not_graded")
_WAVELENGTH_SAMPLES = ("primary", "worst")


@dataclass(frozen=True)
class SystemSpec:
    """System definition the lens must match before any metric is measured.

    Attributes:
        aperture_type: ``"FNO"`` is the paraxial image-space F/#, focal length over
            entrance pupil; ``"EPD"`` is the entrance pupil diameter in mm;
            ``"objectNA"`` is the numerical aperture on the object side in air,
            above 0 and below 1, for an object at a finite distance.
        aperture_value: Target value of the aperture.
        aperture_rel_tol: Relative tolerance (0.02 = +/-2 %).
        field_type: ``"angle"``, ``"paraxial_image_height"``, ``"object_height"``
            or ``"real_image_height"``.
        field_max_deg: Full field in degrees. For the three heights it is the
            angle of the full field's chief ray in object space, None for a criteria
            file or when that ray does not trace.
        field_rel_tol: Relative tolerance on the full field.
        wavelengths_um: Wavelengths in micrometres.
        primary_wavelength_um: Reference wavelength, one of ``wavelengths_um``.
        wavelength_weights: Non-negative weights, one per wavelength.
        wavelength_tol_um: Absolute wavelength matching tolerance in micrometres.
        field_grid: Field fractions used when a criterion has ``field_fraction=None``.
        require_real_glass: Every glass must be a named catalog glass.
        field_max_mm: Full field in mm of the height ``field_type`` names; None for
            angles.
        object_distance_mm: Distance along the axis from the object to the first
            surface, in mm; None for an object at infinity.
        object_distance_rel_tol: Relative tolerance on that distance.
        rim: The mounting rim the edges are judged with; None for none.

    Raises:
        ValueError: When the full field in the unit of ``field_type`` is not
            above 0, the object distance is neither None nor finite and above 0,
            its tolerance is not finite or is below 0, an object height comes
            without an object distance, or an ``objectNA`` comes without one or
            is not above 0 and below 1.
    """

    aperture_type: Literal["FNO", "EPD", "objectNA"]
    aperture_value: float
    aperture_rel_tol: float
    field_type: Literal[
        "angle", "paraxial_image_height", "object_height", "real_image_height"
    ]
    field_max_deg: float | None
    field_rel_tol: float
    wavelengths_um: tuple[float, ...]
    primary_wavelength_um: float
    wavelength_weights: tuple[float, ...]
    wavelength_tol_um: float = 5e-4
    field_grid: tuple[float, ...] = FIELD_GRID
    require_real_glass: bool = True
    field_max_mm: float | None = None
    object_distance_mm: float | None = None
    object_distance_rel_tol: float = 0.0
    rim: Rim | None = None

    def __post_init__(self) -> None:
        """Refuse a spec without its full field, or with an unusable distance."""
        for kind, name in _FIELD_KEYS.items():
            value = getattr(self, name)
            if self.field_type == kind and not (value is not None and value > 0):
                article = "an" if kind[0] in "ao" else "a"
                raise ValueError(
                    f"{article} {kind} field needs {name} above 0, got {value}"
                )
        distance = self.object_distance_mm
        if distance is not None and (
            isinstance(distance, bool) or not (math.isfinite(distance) and distance > 0)
        ):
            raise ValueError(
                f"object_distance_mm must be finite and above 0, got {distance}"
            )
        tol = self.object_distance_rel_tol
        if isinstance(tol, bool) or not (math.isfinite(tol) and tol >= 0):
            raise ValueError(
                f"object_distance_rel_tol must be finite and at least 0, got {tol}"
            )
        if self.aperture_type == "objectNA":
            if not 0 < self.aperture_value < 1:
                raise ValueError(
                    "an objectNA aperture_value must be above 0 and below 1, got "
                    f"{self.aperture_value}"
                )
            if distance is None:
                raise ValueError(
                    "an objectNA aperture needs object_distance_mm: an object at "
                    "infinity has no object-side NA"
                )
        if self.field_type == "object_height" and distance is None:
            raise ValueError(
                "an object_height field needs object_distance_mm: it is not traced "
                "with the object at infinity"
            )

    @property
    def field_max(self) -> float:
        """Full field in degrees for angles, else in mm."""
        if self.field_type == "angle":
            return self.field_max_deg
        return self.field_max_mm

    @property
    def field_unit(self) -> str:
        """Unit of :attr:`field_max`: ``"mm"`` or ``"deg"``."""
        return "deg" if self.field_type == "angle" else "mm"


@dataclass(frozen=True)
class Source:
    """A clause of the task brief that justifies a criterion.

    Attributes:
        section: Name of the section of the brief the quote is from.
        quote: Text copied from that section.
    """

    section: str
    quote: str


@dataclass(frozen=True)
class Criterion:
    """One row of the acceptance table.

    Attributes:
        id: Unique row identifier.
        metric: Metric name. Graded rows with a name outside ``METRICS`` are refused at
            grade time.
        field_fraction: Fraction of the largest field, ``field_max_deg`` or
            ``field_max_mm``, in [0, 1]; ``None`` means system-level for
            ``SCALAR_METRICS`` and "worst over ``system.field_grid``" otherwise.
        sample: Read-only sampling parameters (``frequency_lpmm``, ``wavelength``).
        comparator: ``"ge"``, ``"le"`` or ``"within"``; ``None`` for ``not_graded``.
        threshold: A number, or an ordered ``(lo, hi)`` pair for ``"within"``; ``None``
            for ``not_graded``.
        klass: ``"required"``, ``"target"`` or ``"not_graded"`` (JSON key ``class``).
        sources: Brief clauses the row comes from; never empty.
        note: Free text.
    """

    id: str
    metric: str
    field_fraction: float | None
    sample: Mapping[str, object]
    comparator: Literal["ge", "le", "within"] | None
    threshold: float | tuple[float, float] | None
    klass: Literal["required", "target", "not_graded"]
    sources: tuple[Source, ...]
    note: str


@dataclass(frozen=True)
class Criteria:
    """A task's system definition and criteria.

    Attributes:
        task_id: Name of the task.
        system: The system the lens must match.
        criteria: Rows in file order.
        approved_by: Name of the approver, or ``None`` while unapproved.
    """

    task_id: str
    system: SystemSpec
    criteria: tuple[Criterion, ...]
    approved_by: str | None


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite number {name} is not allowed")


def _parse_finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite number {text} is not allowed")
    return value


def _check_keys(obj: Mapping[str, object], allowed: set[str], where: str) -> None:
    extra = sorted(set(obj) - allowed)
    if extra:
        keys = ", ".join(sorted(allowed))
        takes = f"the keys are {keys}" if allowed else "it takes no keys"
        raise ValueError(f"{where}: unknown key(s) {extra}; {takes}")


def _obj(value: object, where: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{where}: expected an object")
    return value


def _req(obj: Mapping[str, object], key: str, where: str) -> object:
    if key not in obj:
        raise ValueError(f"{where}: missing key {key!r}")
    return obj[key]


def _num(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{where}: expected a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{where}: number must be finite")
    return value


def _text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: expected a non-empty string")
    return value


def _num_list(value: object, where: str) -> tuple[float, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{where}: expected a list")
    return tuple(_num(v, f"{where}[{i}]") for i, v in enumerate(value))


def _enum(value: object, allowed: tuple[str, ...], where: str) -> Any:
    if value not in allowed:
        raise ValueError(f"{where}: {value!r} is not one of {list(allowed)}")
    return value


class RimRangeError(ValueError):
    """The numbers of a mounting rim are outside their bounds."""


def parse_rim(raw: object, where: str = "system.rim") -> Rim | None:
    """Read a mounting rim as a criteria file, a tool and a lens file give it.

    Args:
        raw: ``{"margin_mm": ..., "ratio": ...}``, one or both, or None; a null
            value counts as left out.
        where: What the refusals call it.

    Returns:
        The rim, or None for None.

    Raises:
        RimRangeError: For a number outside its bound, not finite or too large
            to be one, and for a margin of 0 with a ratio of 1.
        ValueError: For another form, an unknown key or no number at all.
    """
    if raw is None:
        return None
    given = _obj(raw, where)
    _check_keys(given, {"margin_mm", "ratio"}, where)
    values = {}
    for key, value in given.items():
        if value is None:  # a null counts as left out
            continue
        try:
            values[key] = _num(value, f"{where}.{key}")
        except OverflowError:
            raise RimRangeError(f"{where}.{key} is too large to be a number") from None
        except ValueError:
            if isinstance(value, float) and not math.isfinite(value):
                raise RimRangeError(
                    f"{where}.{key} must be finite, got {value!r}"
                ) from None
            raise
    if not values:
        raise ValueError(f"{where}: give margin_mm, ratio or both")
    rim = Rim(**values)
    if rim.margin_mm < 0:
        raise RimRangeError(f"{where}.margin_mm must be at least 0")
    if rim.ratio <= 0:
        raise RimRangeError(f"{where}.ratio must be above 0 and at most 1")
    if rim.ratio > 1:
        raise RimRangeError(
            f"{where}.ratio must be at most 1: ratio is the clear part of the "
            "diameter, 0.9 for a rim of a tenth"
        )
    if rim == Rim():
        raise RimRangeError(f"{where}: a margin of 0 with a ratio of 1 is no rim")
    return rim


def _parse_system(raw: object) -> SystemSpec:
    s = _obj(raw, "system")
    _check_keys(
        s,
        {
            "aperture_type",
            "aperture_value",
            "aperture_rel_tol",
            "field_type",
            "field_max_deg",
            "field_max_mm",
            "field_rel_tol",
            "wavelengths_um",
            "primary_wavelength_um",
            "wavelength_weights",
            "wavelength_tol_um",
            "field_grid",
            "require_real_glass",
            "rim",
            *_DISTANCE_KEYS,
        },
        "system",
    )
    aperture_type = _enum(
        _req(s, "aperture_type", "system"), _APERTURE_TYPES, "aperture_type"
    )
    field_type = _req(s, "field_type", "system")
    if field_type not in tuple(_FIELD_KEYS):  # a tuple: the value may not hash
        *first, last = (repr(name) for name in _FIELD_KEYS)
        raise ValueError(
            f"system.field_type {field_type!r} is outside the supported scope "
            f"(field_type {', '.join(first)} or {last})"
        )
    key = _FIELD_KEYS[field_type]
    (other,) = set(_FIELD_KEYS.values()) - {key}
    if other in s:
        article = "an" if field_type[0] in "ao" else "a"
        raise ValueError(
            f"system: {article} {field_type} field takes {key}, not {other}"
        )
    aperture_value = _num(_req(s, "aperture_value", "system"), "aperture_value")
    field_max = _num(_req(s, key, "system"), key)
    if aperture_value <= 0 or field_max <= 0:
        raise ValueError(f"system: aperture_value and {key} must be > 0")
    tols = {
        k: _num(_req(s, k, "system") if k != "wavelength_tol_um" else s.get(k, 5e-4), k)
        for k in ("aperture_rel_tol", "field_rel_tol", "wavelength_tol_um")
    }
    if any(t < 0 for t in tols.values()):
        raise ValueError("system: tolerances must be >= 0")

    wavelengths = _num_list(_req(s, "wavelengths_um", "system"), "wavelengths_um")
    if not wavelengths:
        raise ValueError("system.wavelengths_um must not be empty")
    if any(w <= 0 for w in wavelengths):
        raise ValueError("system.wavelengths_um must all be > 0")
    primary = _num(_req(s, "primary_wavelength_um", "system"), "primary_wavelength_um")
    if not any(abs(primary - w) <= tols["wavelength_tol_um"] for w in wavelengths):
        raise ValueError(
            f"system: primary wavelength {primary} is not one of wavelengths_um "
            f"{wavelengths}"
        )
    if "wavelength_weights" in s:
        weights = _num_list(s["wavelength_weights"], "wavelength_weights")
        if len(weights) != len(wavelengths):
            raise ValueError(
                "system.wavelength_weights must match wavelengths_um in length"
            )
        if any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError("system.wavelength_weights must be >= 0 and sum to > 0")
    else:
        weights = (1.0,) * len(wavelengths)

    grid = _num_list(s["field_grid"], "field_grid") if "field_grid" in s else FIELD_GRID
    if (
        not grid
        or any(not 0.0 <= g <= 1.0 for g in grid)
        or any(b <= a for a, b in zip(grid, grid[1:], strict=False))
        or grid[-1] != 1.0
    ):
        raise ValueError(
            "system.field_grid must be sorted, unique, within [0, 1] and include 1.0"
        )

    glass = s.get("require_real_glass", True)
    if not isinstance(glass, bool):
        raise ValueError("system.require_real_glass must be a boolean")

    distance = {}
    if any(k in s for k in _DISTANCE_KEYS):  # by presence: null is not infinity
        distance = {k: _num(_req(s, k, "system"), k) for k in _DISTANCE_KEYS}

    return SystemSpec(
        aperture_type=aperture_type,
        aperture_value=aperture_value,
        aperture_rel_tol=tols["aperture_rel_tol"],
        field_type=field_type,
        field_max_deg=field_max if field_type == "angle" else None,
        field_max_mm=None if field_type == "angle" else field_max,
        field_rel_tol=tols["field_rel_tol"],
        wavelengths_um=wavelengths,
        primary_wavelength_um=primary,
        wavelength_weights=weights,
        wavelength_tol_um=tols["wavelength_tol_um"],
        field_grid=grid,
        require_real_glass=glass,
        rim=parse_rim(s.get("rim")),
        **distance,
    )


def _parse_threshold(
    comparator: str, threshold: object, where: str
) -> float | tuple[float, float]:
    if comparator == "within":
        pair = (
            _num_list(threshold, f"{where}.threshold")
            if isinstance(threshold, list)
            else ()
        )
        if len(pair) != 2 or not pair[0] < pair[1]:
            raise ValueError(
                f"{where}: 'within' needs an ordered pair [lo, hi] with lo < hi"
            )
        return (pair[0], pair[1])
    if isinstance(threshold, list):
        raise ValueError(f"{where}: {comparator!r} needs a single number, not a pair")
    return _num(threshold, f"{where}.threshold")


def _parse_sample(
    raw: object, metric: str, graded: bool, where: str
) -> Mapping[str, object]:
    sample = dict(_obj(raw if raw is not None else {}, f"{where}.sample"))
    if metric == "rms_wfe_poly_waves":
        _check_keys(sample, set(), f"{where}.sample")
    if not graded:
        return MappingProxyType(sample)
    if metric == "mtf_poly":
        if "frequency_lpmm" not in sample:
            raise ValueError(f"{where}: mtf_poly needs sample.frequency_lpmm")
        freq = _num(sample["frequency_lpmm"], f"{where}.sample.frequency_lpmm")
        if freq <= 0:
            raise ValueError(f"{where}: sample.frequency_lpmm must be > 0")
        sample["frequency_lpmm"] = freq
    elif metric == "rms_wfe_waves":
        sample["wavelength"] = _enum(
            sample.get("wavelength", "primary"),
            _WAVELENGTH_SAMPLES,
            f"{where}.sample.wavelength",
        )
    return MappingProxyType(sample)


def _parse_criterion(raw: object, index: int) -> Criterion:
    where = f"criteria[{index}]"
    c = _obj(raw, where)
    _check_keys(
        c,
        {
            "id",
            "metric",
            "field_fraction",
            "sample",
            "comparator",
            "threshold",
            "class",
            "sources",
            "note",
        },
        where,
    )
    cid = _text(_req(c, "id", where), f"{where}.id")
    where = f"criteria[{cid}]"
    metric = _text(_req(c, "metric", where), f"{where}.metric")
    klass = _enum(_req(c, "class", where), _CLASSES, f"{where}.class")
    graded = klass != "not_graded"

    fraction = c.get("field_fraction")
    if fraction is not None:
        fraction = _num(fraction, f"{where}.field_fraction")
        if not 0.0 <= fraction <= 1.0:
            raise ValueError(f"{where}: field_fraction must be within [0, 1]")
    if graded and metric in SCALAR_METRICS and fraction is not None:
        raise ValueError(
            f"{where}: scalar metric {metric} must have field_fraction null"
        )

    comparator = c.get("comparator")
    threshold = c.get("threshold")
    if graded:
        if comparator is None or threshold is None:
            raise ValueError(
                f"{where}: a {klass} row needs a comparator and a threshold"
            )
        _enum(comparator, _COMPARATORS, f"{where}.comparator")
        threshold = _parse_threshold(comparator, threshold, where)
    elif comparator is not None or threshold is not None:
        raise ValueError(
            f"{where}: a not_graded row must have null comparator and threshold"
        )

    raw_sources = c.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError(f"{where}: sources must be a non-empty list")
    sources = []
    for j, src in enumerate(raw_sources):
        sw = f"{where}.sources[{j}]"
        src = _obj(src, sw)
        _check_keys(src, {"section", "quote"}, sw)
        sources.append(
            Source(
                _text(src.get("section"), f"{sw}.section"),
                _text(src.get("quote"), f"{sw}.quote"),
            )
        )

    note = c.get("note", "")
    if not isinstance(note, str):
        raise ValueError(f"{where}.note: expected a string")

    return Criterion(
        id=cid,
        metric=metric,
        field_fraction=fraction,
        sample=_parse_sample(c.get("sample"), metric, graded, where),
        comparator=comparator,
        threshold=threshold,
        klass=klass,
        sources=tuple(sources),
        note=note,
    )


def load_criteria(path: str | Path) -> Criteria:
    """Load and validate a criteria JSON file.

    Args:
        path: Path to the ``*.criteria.json`` file.

    Returns:
        The validated, immutable criteria.

    Raises:
        ValueError: If the file is not valid JSON, contains a non-finite number, or
            violates any rule of the schema.
        OSError: If the file cannot be read.
    """
    return parse_criteria(Path(path).read_bytes().decode("utf-8"), str(path))


def parse_criteria(text: str, source: str = "<text>") -> Criteria:
    """Validate criteria given as JSON text (so a caller can hash the same bytes).

    Args:
        text: The JSON text.
        source: Name used in error messages.

    Returns:
        The validated, immutable criteria.

    Raises:
        ValueError: If the text is not valid JSON or violates any rule of the schema.
    """
    try:
        data = json.loads(
            text, parse_constant=_reject_constant, parse_float=_parse_finite_float
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source}: invalid JSON: {exc}") from exc
    top = _obj(data, "criteria file")
    _check_keys(top, {"task_id", "system", "criteria", "approved_by"}, "criteria file")

    raw_rows = _req(top, "criteria", "criteria file")
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError("criteria must be a non-empty list")
    rows = tuple(_parse_criterion(r, i) for i, r in enumerate(raw_rows))
    ids = [r.id for r in rows]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"duplicate criterion id(s): {duplicates}")

    approved_by = top.get("approved_by")
    if approved_by is not None:
        approved_by = _text(approved_by, "approved_by")

    return Criteria(
        task_id=_text(_req(top, "task_id", "criteria file"), "task_id"),
        system=_parse_system(_req(top, "system", "criteria file")),
        criteria=rows,
        approved_by=approved_by,
    )
