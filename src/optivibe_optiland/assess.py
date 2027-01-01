"""The read-only assessment tools: verify a lens, measure it, grade it.

``DesignSession``'s three assessment tools look up the handle and, for
``grade``, read the criteria file inside the root; the logic behind them lives
here. :func:`_system_from_lens` reads back the ``SystemSpec`` the helpers
measure against, ``_METRIC_UNITS`` gives every metric its unit, and
:func:`verify_result`, :func:`evaluate_result` and :func:`grade_result` return
the plain dicts the tools answer with. Nothing here changes a lens, and nothing
here imports ``mcp``.

The lens is its own system spec: its aperture, its fields, its object distance, its
wavelengths, its primary. That is what lets ``evaluate`` measure a lens the caller
has just built, with no criteria file; matching the lens against a *task's* spec is
what ``grade`` does, through the file it is given. Measurements and verdicts come
from the helpers in :mod:`optivibe_optiland.design`, which compute on the NumPy
backend; the tools run their whole body inside ``numpy_backend()``, so a torch
caller gets NumPy's verdicts and its own backend back.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import optiland.backend as be

from optivibe_optiland._compat import did_you_mean, json_safe
from optivibe_optiland.design import criteria as design_criteria
from optivibe_optiland.design import metrics as design_metrics
from optivibe_optiland.design import verify as design_verify
from optivibe_optiland.design.criteria import (
    METRICS,
    SCALAR_METRICS,
    Criterion,
    SystemSpec,
)
from optivibe_optiland.design.fold import FOLD_FIX, fold_note
from optivibe_optiland.design.grade import grade as design_grade
from optivibe_optiland.design.result import numpy_backend
from optivibe_optiland.refusals import Refusal, refuse

if TYPE_CHECKING:
    from collections.abc import Mapping

    from optiland.optic import Optic

    from optivibe_optiland.design.grade import GradeRow
    from optivibe_optiland.design.result import SystemReport
    from optivibe_optiland.design.verify import Rim

_MAX_METRICS = 17
_MAX_FIELDS = 12
_MAX_FREQUENCIES = 8
_MTF_METRIC = "mtf_poly"
_EDGE_GLASS_METRIC = "min_edge_glass_mm"
_EDGE_AIR_METRIC = "min_edge_air_mm"
_SPOT_METRIC = "rms_spot_um"
_WFE_METRIC = "rms_wfe_waves"
# The metrics measured once more with real aiming; a change over the limit is
# said, unless both values are diffraction limited (angles: under half a degree).
_FNO_METRIC = "working_fno"
_ANGLE_METRIC = "chief_ray_angle_deg"
_AIMED_METRICS = (
    _SPOT_METRIC,
    _WFE_METRIC,
    "rms_wfe_poly_waves",
    _FNO_METRIC,
    _ANGLE_METRIC,
)
_PARAXIAL_FNO = (
    "paraxial_fno: this F/# is focal length over entrance pupil, not the working "
    "F/#, which differs at a finite object distance; working_fno gives the working "
    "one. Tell the user."
)
_MAX_AIMING_CHANGE = 0.05
_DIFFRACTION_WFE_WAVES = 0.07
_NORMAL_INCIDENCE_DEG = 0.5  # two chief-ray angles under it are not compared
_MAX_NOT_COMPARED = 5
# The code a row carries when the helpers refused to stand behind a number, and
# said why in ``why``: it has no value, except a graded MTF row that is
# unreliable, which keeps its value.
_REFUSED_CODE = Refusal.METRIC_REFUSED.value
# A check the helper could not judge is ``not_evaluated`` for the client,
# which is not the same thing as a failure.
_CHECK_STATUS = {"pass": "pass", "fail": "fail", "refused": "not_evaluated"}
# The remedy each assessment tool puts on a row whose ``code`` is set; a row
# with ``code`` null needs no fixing and carries ``fix`` null.
_VERIFY_ROW_FIX = "fix the lens so this check can be measured (see why)"
_EVALUATE_ROW_FIX = "drop this metric or fix the lens property it names"
_GRADE_ROW_FIX = "fix the lens property named in why, or the criterion"
# by the kind of an unreliable MTF row
_UNRELIABLE_ROW_FIXES = {
    "lateral color": (
        "reduce lateral color until it is under half a line period at this frequency"
    ),
    "blur": "refocus the lens or reduce its blur: the image is too wide for this MTF",
}
# The aperture settings the design helpers understand, by the name the lens
# gives them, mapped to the name ``SystemSpec`` gives them.
_APERTURE_TYPES = {"imageFNO": "FNO", "EPD": "EPD", "objectNA": "objectNA"}
# by the name the lens gives its field definition: the name ``SystemSpec`` gives it
_FIELD_TYPES = {
    "AngleField": "angle",
    "ParaxialImageHeightField": "paraxial_image_height",
    "ObjectHeightField": "object_height",
    "RealImageHeightField": "real_image_height",
}
# The unit of every metric, keyed by exactly the names ``criteria.METRICS``
# holds (a test pins the two sets equal, so a metric added to the helpers has
# to be given a unit here before it can be measured).
_METRIC_UNITS: dict[str, str] = {
    "efl_mm": "mm",
    "bfd_mm": "mm",
    "total_track_mm": "mm",
    "min_edge_glass_mm": "mm",
    "min_center_glass_mm": "mm",
    "min_center_air_mm": "mm",
    "min_edge_air_mm": "mm",
    "fno": "1",
    "working_fno": "1",
    "mtf_poly": "1",
    "relative_illumination": "1",
    "rms_spot_um": "um",
    "lateral_color_um": "um",
    "rms_wfe_waves": "waves",
    "rms_wfe_poly_waves": "waves",
    "distortion_pct": "%",
    "chief_ray_angle_deg": "deg",
}


def require_stop(lens: Optic) -> None:
    """Refuse a lens with no aperture stop, which nothing can be traced through.

    Args:
        lens: The lens a tool is about to read.

    Raises:
        ValueError: ``[no_stop]`` when no surface of the lens is the stop.
    """
    if not any(surface.is_stop for surface in lens.surfaces):
        raise refuse(
            Refusal.NO_STOP,
            "the lens has no aperture stop, so nothing can be traced through it.",
            fix="set one with insert_surface or set_surface (is_stop=True)",
        )


def _number(what: str, value: Any) -> float:
    """Read one number off the lens, refusing one that is not a finite number.

    A lens loaded from a file can hold anything where a session-built lens holds
    a float, so every number the system spec is built from is converted here
    rather than trusted: a backend scalar becomes a plain float, and anything
    else is the lens's problem, not the caller's.
    """
    try:
        number = float(be.to_numpy(value))
    except OverflowError:
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            f"{what} holds an integer too large to be a number.",
        ) from None
    except (TypeError, ValueError):
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            f"{what} is not a number: {value!r}.",
        ) from None
    if not math.isfinite(number):
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            f"{what} must be finite, got {number!r}.",
        )
    return number


def _full_field_angle(lens: Optic, wavelength: float) -> float | None:
    """Return the object-space angle in degrees of the full field's chief ray.

    None when the trace raises or a direction cosine of it is not finite.
    """
    with numpy_backend():
        try:
            lens.trace_generic(Hx=0.0, Hy=1.0, Px=0.0, Py=0.0, wavelength=wavelength)
            m, n = (
                float(np.ravel(be.to_numpy(cosine[0]))[0])
                for cosine in (lens.surfaces.M, lens.surfaces.N)
            )
        except Exception:  # noqa: BLE001 - the angle is only reported
            return None
    if not (math.isfinite(m) and math.isfinite(n)):
        return None
    return abs(math.degrees(math.atan2(m, n)))


def _system_from_lens(lens: Optic) -> SystemSpec:
    """Read the system spec the helpers measure against from the lens itself.

    The lens is its own spec, so ``evaluate`` needs no criteria file: the
    aperture is the one the lens has (``imageFNO``, ``EPD`` or ``objectNA``), the
    full field
    is ``lens.fields.max_field`` — the same quantity the helpers' ``measure``
    and ``verify_system`` use — and the object distance, the wavelengths, their
    weights and the primary are read off the lens. Every tolerance is 0.0,
    because nothing is being matched against anything else, and
    ``require_real_glass`` is False:
    real-glass checking belongs to ``grade``, which has a criteria file to say
    what is required.

    Args:
        lens: The lens to read. It is not modified.

    Returns:
        The system spec of the lens.

    Raises:
        ValueError: ``[no_stop]`` when the lens has no stop, and
            ``[unsupported_system]`` naming the value when the lens is outside
            the scope the design helpers cover: no aperture, no fields, no
            wavelengths, an aperture that is not ``imageFNO``, ``EPD`` or
            ``objectNA``, an ``objectNA`` not below 1, with the object at infinity
            or in another medium than air, a lens set as telecentric in object
            space with another aperture than ``objectNA`` or fields by angle, a
            field that is not by angle, paraxial image height, object height or real
            image height, no object surface, fewer than two surfaces, an object
            distance not above 0, an object height with the object at infinity, a
            field off the y axis or not finite, no off-axis field, a wavelength or
            weight that is not usable, or no primary.
    """
    require_stop(lens)
    unreadable = []
    if lens.aperture is None:
        unreadable.append("the aperture is unset")
    if not len(lens.fields):
        unreadable.append("the lens has no fields")
    if not len(lens.wavelengths):
        unreadable.append("the lens has no wavelengths")
    if unreadable:
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            f"this lens cannot be read as a system: {'; '.join(unreadable)}.",
        )

    ap_type = lens.aperture.ap_type
    if ap_type not in _APERTURE_TYPES:
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            f"the aperture type {ap_type!r} is not one of "
            f"{', '.join(sorted(_APERTURE_TYPES))}, which is as far as the "
            "helpers reach.",
        )
    aperture_value = _number("the aperture value", lens.aperture.value)
    if aperture_value <= 0.0:
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            f"the aperture value {aperture_value:g} must be greater than 0.",
        )

    definition = lens.fields.field_definition
    field_type = type(definition).__name__ if definition is not None else "none"
    if field_type not in _FIELD_TYPES:
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            f"the field type {field_type} is not one of {', '.join(_FIELD_TYPES)}, "
            "which is as far as the helpers reach.",
        )

    object_surface = lens.object_surface
    if object_surface is None:
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            "the lens has no object surface.",
            fix="add one at index 0",
        )
    if len(lens.surfaces) < 2:
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            "the lens has fewer than two surfaces.",
        )
    distance = design_verify.object_distance(lens)
    if not distance > 0.0:
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            f"the object distance is {distance:g} mm; it must be above 0.",
            fix="set the thickness of surface 0",
        )
    if math.isinf(distance) and field_type == "ObjectHeightField":
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            "object_height needs an object at a finite distance.",
            fix="set the thickness of surface 0, or use another field type",
        )

    for index, field in enumerate(lens.fields):
        x = _number(f"the x component of field {index}", field.x)
        if x != 0.0:
            raise refuse(
                Refusal.UNSUPPORTED_SYSTEM,
                f"field {index} has a non-zero x component ({x:g}); the helpers "
                "are written for y fields only.",
            )
        _number(f"the y of field {index}", field.y)

    max_field = _number("the maximum field", lens.fields.max_field)
    if not max_field > 0.0:
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            f"the lens has no off-axis field (the maximum field is "
            f"{max_field:g}), so a fraction of the field has no meaning.",
        )

    wavelengths = tuple(
        _number(f"wavelength {index}", value)
        for index, value in enumerate(lens.wavelengths.get_wavelengths())
    )
    if any(value <= 0.0 for value in wavelengths):
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            f"every wavelength must be greater than 0 um, got {list(wavelengths)}.",
        )
    weights = tuple(
        _number(f"the weight of wavelength {index}", value)
        for index, value in enumerate(lens.wavelengths.weights)
    )
    if any(weight < 0.0 for weight in weights) or not sum(weights) > 0.0:
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            "the wavelength weights must be finite, at least 0, and sum to more "
            f"than 0, got {list(weights)}.",
        )
    try:
        raw_primary = lens.primary_wavelength
    except ValueError as exc:
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            "no wavelength of the lens is marked primary.",
        ) from exc
    primary = _number("the primary wavelength", raw_primary)
    if primary not in wavelengths:
        raise refuse(
            Refusal.UNSUPPORTED_SYSTEM,
            f"the primary wavelength {primary:g} um is not one of the lens's "
            f"wavelengths {list(wavelengths)}.",
        )

    telecentric = design_verify.telecentric_problems(lens)
    if telecentric:
        raise refuse(Refusal.UNSUPPORTED_SYSTEM, f"{telecentric[0]}.")
    if ap_type == "objectNA":
        why = None
        if math.isinf(distance):
            why = "objectNA needs an object at a finite distance"
        elif not design_verify.in_air(lens, object_surface.material_post):
            why = "objectNA needs air in object space"
        elif not aperture_value < 1.0:
            why = f"the objectNA value {aperture_value:g} must be below 1"
        if why is not None:
            raise refuse(Refusal.UNSUPPORTED_SYSTEM, f"{why}.")

    kind = _FIELD_TYPES[field_type]
    field_max_deg, field_max_mm = max_field, None
    if kind != "angle":
        field_max_deg, field_max_mm = _full_field_angle(lens, primary), max_field

    return SystemSpec(
        aperture_type=_APERTURE_TYPES[ap_type],
        aperture_value=aperture_value,
        aperture_rel_tol=0.0,
        field_type=kind,
        field_max_deg=field_max_deg,
        field_max_mm=field_max_mm,
        field_rel_tol=0.0,
        wavelengths_um=wavelengths,
        primary_wavelength_um=primary,
        wavelength_weights=weights,
        wavelength_tol_um=0.0,
        field_grid=design_criteria.FIELD_GRID,
        require_real_glass=False,
        object_distance_mm=None if math.isinf(distance) else distance,
    )


def _system_spec_dict(system: SystemSpec) -> dict[str, Any]:
    """Serialize a ``SystemSpec`` field by field, in the spec's field order.

    ``field_max_mm`` comes after ``field_max_deg``, and only when it is given;
    ``object_distance_mm`` is null for an object at infinity.

    Written out rather than turned into a dict by ``dataclasses.asdict``: the
    keys a client branches on are a contract, and they should change when a
    name is renamed, not silently with it.
    """
    height = {}
    if system.field_max_mm is not None:
        height["field_max_mm"] = system.field_max_mm
    return {
        "aperture_type": system.aperture_type,
        "aperture_value": system.aperture_value,
        "aperture_rel_tol": system.aperture_rel_tol,
        "field_type": system.field_type,
        "field_max_deg": system.field_max_deg,
        **height,
        "field_rel_tol": system.field_rel_tol,
        "wavelengths_um": list(system.wavelengths_um),
        "primary_wavelength_um": system.primary_wavelength_um,
        "wavelength_weights": list(system.wavelength_weights),
        "wavelength_tol_um": system.wavelength_tol_um,
        "field_grid": list(system.field_grid),
        "require_real_glass": system.require_real_glass,
        "object_distance_mm": system.object_distance_mm,
        "object_distance_rel_tol": system.object_distance_rel_tol,
    }


def _system_report_dict(report: SystemReport) -> dict[str, Any]:
    """Serialize a helper's ``SystemReport`` into the rows a client reads.

    The report's two mappings are ``MappingProxyType``, which is not a ``dict``:
    they are copied out here with string keys, since a result has to survive
    ``json.dumps(..., allow_nan=False)``.
    """
    checks = [
        {
            "name": check.name,
            "status": _CHECK_STATUS[check.verdict],
            "why": check.why,
            "code": None if check.verdict != "refused" else _REFUSED_CODE,
            "fix": None if check.verdict != "refused" else _VERIFY_ROW_FIX,
        }
        for check in report.checks
    ]
    return json_safe(
        {
            "verdict": report.verdict,
            "why": report.why,
            "checks": checks,
            "warnings": list(report.warnings),
            "vignetted_fraction": {
                str(field): value for field, value in report.vignetted_fraction.items()
            },
            "semi_diameters": {
                str(surface): value for surface, value in report.semi_diameters.items()
            },
        }
    )


def verify_result(
    lens: Optic,
    at_least: Mapping[int, float] | None = None,
    beams: design_verify.Beams | None = None,
    *,
    rim: Rim | None = None,
) -> dict[str, Any]:
    """Verify a lens as a system and return the result ``verify_lens`` answers.

    The lens is read against nothing: the system match of ``verify_system`` is
    left to ``grade``, which has a task to match against.

    Args:
        lens: The lens to verify. It is not modified.
        at_least: Semi-diameters the surfaces have at the least, as
            ``verify_system`` takes them.
        beams: The traced rays of this lens, as ``verify_system`` takes them.
        rim: The lens's mounting rim, else None.

    Returns:
        The verdict and its summary, the checks (each ``pass``, ``fail`` or
        ``not_evaluated``, the last with the ``metric_refused`` code and its
        remedy in ``fix``), the warnings, the fraction of pupil rays lost per
        traced field, and the traced semi-diameter per surface.

    Raises:
        ValueError: ``[no_stop]`` when the lens has no stop.
    """
    require_stop(lens)
    result = _system_report_dict(
        design_verify.verify_system(
            lens, system=None, at_least=at_least, beams=beams, rim=rim
        )
    )
    note = fold_note(lens)
    if note is not None:
        # here and not in verify_system, which every optimize run calls
        result["warnings"].append(
            f"fold: {note}. The semi-diameters and the thickness checks here are in "
            f"global coordinates too. To judge the lens, {FOLD_FIX}. Tell the user."
        )
    return result


def _check_metrics(metrics: Any) -> list[str]:
    """Return the metric names, refusing any the helpers do not know.

    Args:
        metrics: What the caller gave for ``metrics``.

    Returns:
        The names, in the order given.

    Raises:
        ValueError: ``[bad_input]`` when it is not a list of 1 to 17 strings (a
            bare string is one of those), and ``[unknown_name]`` with the whole
            valid set for a name outside ``criteria.METRICS``.
    """
    if isinstance(metrics, str) or not isinstance(metrics, list | tuple):
        raise refuse(
            Refusal.BAD_INPUT,
            f"metrics must be a list of metric names, got {metrics!r}.",
        )
    if not 1 <= len(metrics) <= _MAX_METRICS:
        raise refuse(
            Refusal.BAD_INPUT,
            f"metrics must be a list of 1 to {_MAX_METRICS} names, got {len(metrics)}.",
        )
    valid = sorted(METRICS)
    names = []
    for index, name in enumerate(metrics):
        if not isinstance(name, str):
            raise refuse(
                Refusal.BAD_INPUT,
                f"metrics[{index}] must be a string, got {name!r}.",
            )
        if name not in METRICS:
            raise refuse(
                Refusal.UNKNOWN_NAME,
                f"Unknown metric {name!r}. Available: {', '.join(valid)}."
                f"{did_you_mean(name, valid)}",
            )
        names.append(name)
    return names


def _number_list(what: str, values: Any, maximum: int) -> list[float]:
    """Return a caller's list of numbers, refusing its shape before its values.

    A non-list, or an entry that is not a number, is a mistake in the call
    (``[bad_input]``); a list of the wrong size, or a number outside the range
    the caller is asked to check afterwards, is ``[out_of_range]``.
    """
    if isinstance(values, str) or not isinstance(values, list | tuple):
        raise refuse(
            Refusal.BAD_INPUT,
            f"{what} must be a list of numbers, got {values!r}.",
        )
    entries = list(values)
    for index, entry in enumerate(entries):
        if isinstance(entry, bool) or not isinstance(entry, int | float):
            raise refuse(
                Refusal.BAD_INPUT,
                f"{what}[{index}] must be a number, got {entry!r}.",
            )
    if not 1 <= len(entries) <= maximum:
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"{what} must be a list of 1 to {maximum} numbers, got {len(entries)}.",
        )
    numbers = []
    for index, entry in enumerate(entries):
        try:
            numbers.append(float(entry))
        except OverflowError:
            # an int too large for a float is a value outside any range asked for
            raise refuse(
                Refusal.OUT_OF_RANGE,
                f"{what}[{index}] holds an integer too large to be a number.",
            ) from None
    return numbers


def _check_fields(fields: Any) -> list[float]:
    """Return the field fractions a caller gave, or refuse them.

    Raises:
        ValueError: ``[bad_input]`` when it is not a list of numbers, and
            ``[out_of_range]`` when it is empty, longer than 12, or holds a
            fraction outside [0, 1] or an integer too large for a float.
    """
    fractions = _number_list("fields", fields, _MAX_FIELDS)
    if any(not 0.0 <= fraction <= 1.0 for fraction in fractions):
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"fields must be fractions of the full field within [0, 1], got "
            f"{fields!r}.",
        )
    return fractions


def _check_frequencies(frequencies: Any) -> list[float]:
    """Return the spatial frequencies a caller gave, or refuse them.

    Raises:
        ValueError: ``[bad_input]`` when it is not a list of numbers, and
            ``[out_of_range]`` when it is empty, longer than 8, or holds a value
            that is not finite and greater than 0.
    """
    values = _number_list("frequencies", frequencies, _MAX_FREQUENCIES)
    if any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise refuse(
            Refusal.OUT_OF_RANGE,
            f"frequencies must be finite and greater than 0 lp/mm, got "
            f"{frequencies!r}.",
        )
    return values


def _field_fractions(lens: Optic, system: SystemSpec) -> list[float]:
    """Return the lens's own field fractions, sorted and de-duplicated.

    ``evaluate`` measures what the lens has unless the caller asks for other
    fractions. A field below the axis counts once at its size, so a lens with
    y = -10 deg and y = 10 deg gives one fraction, 1.0, not -1.0.
    """
    return sorted(
        {
            abs(_number(f"the y of field {index}", field.y)) / system.field_max
            for index, field in enumerate(lens.fields)
        }
    )


def _by_wavelength(
    lens: Optic, system: SystemSpec, fraction: float
) -> tuple[dict[str, float] | None, str | None]:
    """Return the RMS wavefront error per wavelength at one field fraction.

    The normalized field is the one ``metrics._hy_for`` maps this fraction to —
    the helper, not a copy of it — so the breakdown is measured at the same
    height as the row's own value. A failure here is reported and never raised:
    the row keeps its value and says in ``by_wavelength_why`` why it has no
    breakdown.

    Returns:
        The mapping keyed by wavelength in um, or ``None`` with the reason the
        breakdown could not be had.
    """
    try:
        hy, _ = design_metrics._hy_for(lens, system, fraction)
        values = design_metrics.rms_wfe_by_wavelength(lens, hy)
        rows = {str(float(wl)): float(value) for wl, value in values.items()}
    except Exception as exc:  # noqa: BLE001 - a lost breakdown never fails the row
        return None, f"{type(exc).__name__}: {str(exc)[:160]}"
    if not rows or not all(math.isfinite(value) for value in rows.values()):
        return None, "the per-wavelength wavefront is empty or not finite"
    return rows, None


def _measure_row(
    lens: Optic,
    system: SystemSpec,
    metric: str,
    fraction: float | None,
    frequency: float | None,
    index: int,
    report: SystemReport | None = None,
) -> tuple[dict[str, Any], str, Criterion]:
    """Measure one metric at one field fraction and one frequency.

    The criterion is synthetic and only ever a carrier for what is measured: its
    comparator and threshold decide nothing here, because a field metric always
    gets an explicit fraction and so never takes the helper's worst-of-grid
    branch, and a scalar metric ignores the field altogether.

    Returns:
        The row, why its value is unreliable ("" when it is not), and the
        criterion it was measured by.
    """
    criterion = Criterion(
        id=f"eval_{metric}_{index}",
        metric=metric,
        field_fraction=fraction,
        sample={} if frequency is None else {"frequency_lpmm": frequency},
        comparator="le",
        threshold=0.0,
        klass="target",
        sources=(),
        note="",
    )
    measured = design_metrics.measure(lens, criterion, system, report=report)
    breakdown, why_breakdown = None, None
    if metric == _WFE_METRIC and fraction is not None:
        # a folded lens has no breakdown either: it is the same wavefront
        breakdown, why_breakdown = (
            (None, measured.why)
            if measured.fix
            else _by_wavelength(lens, system, fraction)
        )
    row: dict[str, Any] = {"metric": metric, "field": fraction}
    if frequency is not None:
        row["frequency"] = frequency
    refused = measured.value is None
    row.update(
        {
            "value": None if refused else float(measured.value),
            "unit": _METRIC_UNITS[metric],
            "basis": measured.basis,
            "why": measured.why,
            "code": _REFUSED_CODE if refused else None,
            "fix": (measured.fix or _EVALUATE_ROW_FIX) if refused else None,
            "by_wavelength": breakdown,
            "by_wavelength_why": why_breakdown,
        }
    )
    return row, measured.unreliable, criterion


@dataclass(frozen=True)
class _Comparison:
    """One measurement to make again on an aimed copy.

    Attributes:
        name: What the warning calls it.
        criterion: What is measured.
        value: The row's value; ``None`` for the spot behind an MTF row, whose
            paraxial value is measured on the copy.
    """

    name: str
    criterion: Criterion
    value: float | None


def _question(criterion: Criterion) -> tuple[Any, ...]:
    """What two criteria must share for one measurement to answer both."""
    key: tuple[Any, ...] = (
        criterion.metric,
        criterion.field_fraction,
        json.dumps(dict(criterion.sample), sort_keys=True),
    )
    if criterion.field_fraction is None:
        # the worst of the grid is picked by the comparator, and by the
        # threshold only for "within"
        within = criterion.comparator == "within"
        key += (criterion.comparator, criterion.threshold if within else None)
    return key


def _aiming_comparisons(
    system: SystemSpec, rows: list[tuple[Criterion, float | None, str | None]]
) -> list[_Comparison]:
    """List what to compare, each question once, in row order.

    A spot, wavefront, ``working_fno`` or chief-ray angle row with a value is
    compared itself. An MTF row with a
    value is compared by the RMS spot at its field (without a field, at every
    field of the grid), unless a spot row of the call answers for that field.

    Args:
        system: Supplies the field grid.
        rows: ``(criterion, value, criterion id)`` per row; the id is ``None``
            in evaluate.

    Returns:
        The comparisons; the first row that asks a question names it.
    """
    valued = [row for row in rows if row[1] is not None]
    spotted = {c.field_fraction for c, _, _ in valued if c.metric == _SPOT_METRIC}
    found: dict[tuple[Any, ...], _Comparison] = {}
    for criterion, value, cid in valued:
        metric, fraction = criterion.metric, criterion.field_fraction
        if metric in _AIMED_METRICS:
            at = "" if fraction is None else f" at field {fraction:.4g}"
            name = f"{metric}{at}" if cid is None else f"criterion {cid} ({metric})"
            found.setdefault(_question(criterion), _Comparison(name, criterion, value))
        elif metric == _MTF_METRIC:
            for field in system.field_grid if fraction is None else (fraction,):
                if field in spotted:
                    continue
                spot = Criterion(
                    id="aiming_spot",
                    metric=_SPOT_METRIC,
                    field_fraction=field,
                    sample={},
                    comparator="le",
                    threshold=0.0,
                    klass="target",
                    sources=(),
                    note="",
                )
                name = (
                    f"the spot behind mtf_poly at field {field:.4g}"
                    if cid is None
                    else f"the spot at field {field:.4g} behind criterion {cid} "
                    "(mtf_poly)"
                )
                found.setdefault(_question(spot), _Comparison(name, spot, None))
    return list(found.values())


def _airy_radius_um(lens: Optic) -> float:
    """The Airy radius in um, or 0.0 (which silences nothing) without an F-number.

    The F-number is the working one for an object at a finite distance, and the
    paraxial one at infinity.
    """
    try:
        if math.isfinite(design_verify.object_distance(lens)):
            fno = design_metrics.working_fno(lens)
        else:
            fno = float(np.ravel(be.to_numpy(lens.paraxial.FNO()))[0])
        wavelength = float(np.ravel(be.to_numpy(lens.primary_wavelength))[0])
        radius = 1.22 * wavelength * abs(fno)
    except Exception:  # noqa: BLE001 - no F-number, no silence
        return 0.0
    return radius if math.isfinite(radius) else 0.0


def _compare_aimed(
    lens: Optic, system: SystemSpec, comparisons: list[_Comparison]
) -> tuple[tuple[float, _Comparison, float, float] | None, list[str]]:
    """Measure the comparisons on a copy of the lens with iterative aiming.

    Args:
        lens: The lens, whose aiming is paraxial. It is neither changed nor traced.
        system: The system the rows were measured against.
        comparisons: What to compare.

    Returns:
        ``(relative change, comparison, value, aimed value)`` of the largest
        change that counts, the first on a tie, or ``None``; and the names of
        the comparisons for which iterative aiming gave no value.
    """
    try:
        aimed = copy.deepcopy(lens)
        airy = _airy_radius_um(aimed)
        # the paraxial spots behind MTF rows are read before the copy is aimed
        befores = [
            design_metrics.measure(aimed, c.criterion, system).value
            if c.value is None
            else c.value
            for c in comparisons
        ]
        aimed.ray_tracer.set_aiming("iterative")
    except Exception:  # noqa: BLE001 - said in the warning
        return None, list(dict.fromkeys(c.name for c in comparisons))
    largest: tuple[float, _Comparison, float, float] | None = None
    missing: list[str] = []
    for comparison, before in zip(comparisons, befores, strict=True):
        if before is None:
            continue
        after = design_metrics.measure(aimed, comparison.criterion, system).value
        if after is None:
            missing.append(comparison.name)
            continue
        if before == 0 or abs(after - before) <= _MAX_AIMING_CHANGE * abs(before):
            continue
        limits = {
            _SPOT_METRIC: airy,
            _FNO_METRIC: 0.0,  # no diffraction limit silences an F-number
            _ANGLE_METRIC: _NORMAL_INCIDENCE_DEG,
        }
        limit = limits.get(comparison.criterion.metric, _DIFFRACTION_WFE_WAVES)
        if before < limit and after < limit:
            continue
        change = (after - before) / before
        if largest is None or abs(change) > abs(largest[0]):
            largest = (change, comparison, before, after)
    return largest, list(dict.fromkeys(missing))


def _aiming_text(
    largest: tuple[float, _Comparison, float, float] | None,
    missing: list[str],
    real_aiming: bool | None = None,
) -> str | None:
    """Put the ``ray_aiming`` warning together, or ``None`` with nothing to say.

    ``real_aiming`` is as ``_aiming_warning`` takes it.
    """
    if largest is None and not missing:
        return None
    parts = []
    if largest is not None:
        change, comparison, before, after = largest
        unit = _METRIC_UNITS[comparison.criterion.metric]
        unit = "" if unit == "1" else f" {unit}"
        parts.append(
            f"{comparison.name} is {before:.3g}{unit}, but {after:.3g}{unit} "
            f"({100.0 * change:+.0f} %) with rays aimed at the real stop instead of "
            "the paraxial pupil."
        )
        parts.append(
            "The MTF is of the same beam and can move either way."
            if comparison.value is None
            else "Every other ray-traced "
            f"{'value' if real_aiming is None else 'metric'} of this lens uses the "
            "same rays."
        )
    if missing:
        listed = "; ".join(missing[:_MAX_NOT_COMPARED])
        if len(missing) > _MAX_NOT_COMPARED:
            listed += f"; and {len(missing) - _MAX_NOT_COMPARED} more"
        parts.append(f"Not compared, iterative aiming gave no value: {listed}.")
    if missing and real_aiming:
        parts.append(
            "Aiming at the real stop fails on this lens at some field; see real_aiming."
        )
    else:
        parts.append(
            "To measure with the real stop, call set_system with only handle and "
            'ray_aiming "robust".'
        )
    parts.append("Tell the user.")
    return "ray_aiming: " + " ".join(parts)


def _aiming_warning(
    lens: Optic,
    system: SystemSpec,
    rows: list[tuple[Criterion, float | None, str | None]],
    real_aiming: bool | None = None,
) -> str | None:
    """Say when aiming the rays at the real stop changes what was measured.

    With paraxial aiming the rays of a field need not fill the stop. Spot,
    wavefront, ``working_fno`` and chief-ray angle rows are measured once more on
    a copy with iterative aiming, an MTF row by the RMS spot at its field; a
    change over 5 % is said, unless both values are diffraction limited (spots
    under the Airy radius, wavefronts under 0.07 waves; never an F-number) or
    both angles are under 0.5 degrees. Nothing is copied for a lens that aims
    already.

    Known limits: a diffraction-limited spot is silent, also when its MTF moves,
    and distortion, lateral color and illumination alone are not compared.

    Args:
        lens: The lens the rows were measured on. It is neither changed nor traced.
        system: The system the rows were measured against.
        rows: ``(criterion, value, criterion id)`` per row; the id is ``None``
            in evaluate.
        real_aiming: In grade whether the system check carries ``real_aiming``;
            in evaluate True when the check that an edge metric made
            carries it, else ``None``. With it, and comparisons without a value,
            no aiming is advised.

    Returns:
        The warning, or ``None``. It never raises: values and verdicts stand
        without it.
    """
    try:
        with numpy_backend():
            if lens.ray_tracer.ray_aiming_config["mode"] != "paraxial":
                return None
            comparisons = _aiming_comparisons(system, rows)
            if not comparisons:
                return None
            found = _compare_aimed(lens, system, comparisons)
            return _aiming_text(*found, real_aiming)
    except Exception:  # noqa: BLE001 - a lost warning never fails the call
        return None


def needs_trace(lens: Optic, names: list[str], rim: Rim | None = None) -> bool:
    """True if these metrics make ``evaluate`` check the system.

    A folded lens is refused by the metrics themselves, without a trace, and so
    is ``min_edge_air_mm`` on a lens with a reflective surface or without an air
    space between two elements; with a mounting rim a free stop beside a glass
    is such a space, too.

    Args:
        lens: The lens to measure.
        names: The metric names asked.
        rim: The lens's mounting rim, else None.

    Returns:
        Whether an edge metric has to trace the lens.
    """
    edges = _EDGE_GLASS_METRIC in names or (
        _EDGE_AIR_METRIC in names
        and not design_verify._reflective(lens)
        and bool(
            design_verify._air_gaps(lens)
            or (rim is not None and design_verify._stop_gaps(lens))
        )
    )
    return edges and fold_note(lens) is None


def check_evaluate(
    lens: Optic,
    metrics: Any,
    fields: Any = None,
    frequencies: Any = None,
) -> tuple[list[str], list[float] | None, list[float] | None, SystemSpec]:
    """Check the arguments of ``evaluate`` and read the lens's system.

    Nothing is traced for a metric here, so a zoom can be traced only when the
    call is good.

    Args:
        lens: The lens to read. It is not modified.
        metrics: As :func:`evaluate_result` takes them.
        fields: As :func:`evaluate_result` takes them.
        frequencies: As :func:`evaluate_result` takes them.

    Returns:
        The metric names, the field fractions and frequencies given (None
        without them) and the lens's system.

    Raises:
        ValueError: What :func:`evaluate_result` raises.
    """
    names = _check_metrics(metrics)
    if _MTF_METRIC in names and (
        frequencies is None
        or (isinstance(frequencies, list | tuple) and not len(frequencies))
    ):
        raise refuse(
            Refusal.BAD_INPUT,
            "mtf_poly needs at least one frequency.",
            fix="give frequencies, e.g. [30.0], in line pairs per mm",
        )
    given = None if fields is None else _check_fields(fields)
    steps = None if frequencies is None else _check_frequencies(frequencies)
    return names, given, steps, _system_from_lens(lens)


def evaluate_result(
    lens: Optic,
    metrics: Any,
    fields: Any = None,
    frequencies: Any = None,
    at_least: Mapping[int, float] | None = None,
    beams: design_verify.Beams | None = None,
    *,
    rim: Rim | None = None,
) -> dict[str, Any]:
    """Measure the named metrics on a lens and return the ``evaluate`` result.

    A scalar metric is measured once, with ``field`` null. A field metric is
    measured once per field fraction, and ``mtf_poly`` once per fraction and per
    frequency. Nothing the caller asks for is refused by a measurement: a metric
    the lens cannot give has ``value`` null, the ``metric_refused`` code and its
    reason in ``why``, and the call still succeeds.

    Args:
        lens: The lens to measure. It is not modified.
        metrics: 1 to 17 names from ``criteria.METRICS``.
        fields: Field fractions in [0, 1], 1 to 12 of them; ``None`` measures
            the lens's own field fractions.
        frequencies: Spatial frequencies in lp/mm, 1 to 8 of them, greater than
            0. Required when ``metrics`` names ``mtf_poly``; ignored by the
            other metrics of the same call.
        at_least: Semi-diameters the surfaces have at the least, as
            ``verify_system`` takes them; only ``min_edge_glass_mm`` and
            ``min_edge_air_mm`` use them.
        beams: The traced rays of this lens, as ``verify_system`` takes them.
        rim: The lens's mounting rim; the two edge metrics are read there.

    Returns:
        The ``system`` the metrics were measured against, the ``rows`` and
        ``warnings``: when ``min_edge_glass_mm`` or ``min_edge_air_mm`` is asked
        of a lens that is not folded (for the air edge alone also with no
        reflective surface and with an air space between two elements, or with a
        rim a free stop beside a glass), the ``real_aiming`` one of its system
        check, and with the glass edge, or with a rim either edge, its
        ``edge_rim`` ones, then one per ``mtf_poly``
        row whose value lateral color or a blur too wide for its PSF window makes
        unreliable, in row order, then at most one ``ray_aiming`` warning, when
        rays aimed at the real stop change a spot, a wavefront, ``working_fno``,
        a chief-ray angle or the spot behind an MTF, or when one of them is "Not
        compared" because iterative aiming gave no value, then one
        ``paraxial_fno`` warning when ``fno`` is asked of a lens with a finite
        object; else empty. On a zoom, ``session.evaluate`` adds
        ``largest_semi_diameters`` and a ``zoom_sizes`` warning.

    Raises:
        ValueError: ``[bad_input]`` for a metric list that is not a list of 1 to
            17 strings, for ``mtf_poly`` without frequencies, and for a
            ``fields`` or ``frequencies`` argument that is not a list of
            numbers; ``[unknown_name]`` for a metric outside
            ``criteria.METRICS``; ``[out_of_range]`` for a list of the wrong
            size or a value outside its range; ``[no_stop]`` or
            ``[unsupported_system]`` from reading the lens itself.
    """
    names, given, steps, system = check_evaluate(lens, metrics, fields, frequencies)
    fractions = given if given is not None else _field_fractions(lens, system)
    system = replace(system, rim=rim)  # what a metric without a report reads

    rows = []
    warnings = []
    report = None
    real_aiming = None
    if needs_trace(lens, names, rim):
        report = design_verify.verify_system(lens, None, at_least, beams, rim=rim)
        # without a rim the flat rims bear on the glass edges alone
        bearing = ("real_aiming:",)
        if _EDGE_GLASS_METRIC in names or rim is not None:
            bearing += ("edge_rim:",)
        warnings = [n for n in report.warnings if n.startswith(bearing)]
        if any(n.startswith("real_aiming:") for n in warnings):
            real_aiming = True
    asked = []  # (criterion, value, None) per row, for the aiming comparison
    index = 0
    for metric in names:
        if metric in SCALAR_METRICS:
            row, _, criterion = _measure_row(
                lens, system, metric, None, None, index, report
            )
            rows.append(row)
            if metric in _AIMED_METRICS:
                asked.append((criterion, row["value"], None))
            index += 1
            continue
        # frequencies belong to mtf_poly alone: every other metric is measured
        # once per field whatever else the call asks for.
        step_list = steps if metric == _MTF_METRIC else [None]
        for fraction in fractions:
            for frequency in step_list:
                row, unreliable, criterion = _measure_row(
                    lens, system, metric, fraction, frequency, index
                )
                rows.append(row)
                asked.append((criterion, row["value"], None))
                if unreliable:
                    warnings.append(
                        f"unreliable_mtf: mtf_poly at field {fraction:.4g}, "
                        f"{frequency:g} lp/mm: {unreliable}; do not rely on the "
                        "value. Tell the user."
                    )
                index += 1
    aiming = _aiming_warning(lens, system, asked, real_aiming)
    if aiming is not None:
        warnings.append(aiming)
    if "fno" in names and system.object_distance_mm is not None:
        warnings.append(_PARAXIAL_FNO)
    return json_safe(
        {"system": _system_spec_dict(system), "rows": rows, "warnings": warnings}
    )


def _grade_row_dict(row: GradeRow) -> dict[str, Any]:
    """Serialize one graded row, following ``GradeRow``'s own field names.

    A refused row also carries the ``code`` and its remedy in ``fix``; a row
    the verdict needs no code for carries both as ``None``. An unreliable MTF
    row is refused with its value kept and the remedy of each of its causes.
    """
    refused = row.verdict == "refused"
    causes = "; ".join(_UNRELIABLE_ROW_FIXES[k] for k in row.unreliable_kinds)
    remedy = causes or _GRADE_ROW_FIX
    return {
        "criterion_id": row.criterion_id,
        "metric": row.metric,
        "klass": row.klass,
        "verdict": row.verdict,
        "value": None if row.value is None else float(row.value),
        "threshold": row.threshold,
        "comparator": row.comparator,
        "basis": row.basis,
        "why": row.why,
        "code": _REFUSED_CODE if refused else None,
        "fix": (row.fix or remedy) if refused else None,
    }


def grade_result(
    lens: Optic,
    raw: bytes,
    source: str,
    at_least: Mapping[int, float] | None = None,
    beams: design_verify.Beams | None = None,
    *,
    rim: Rim | None = None,
    handle: str = "",
) -> dict[str, Any]:
    """Grade a lens against the bytes of a criteria file.

    The bytes are hashed and parsed here, once, so the ``criteria_sha256`` the
    result reports is the hash of exactly what was graded. The caller has
    already refused a lens with no stop: that comes before the file is read, so
    a stopless handle is reported as the problem it is rather than as a path.

    Args:
        lens: The lens to grade. It is not modified.
        raw: The exact bytes of the criteria file.
        source: The file's name, used in the parse error messages.
        at_least: Semi-diameters the surfaces have at the least, as
            ``verify_system`` takes them.
        beams: The traced rays of this lens, as ``verify_system`` takes them.
        rim: The lens's mounting rim, used when the file names none.
        handle: The lens's handle, for the call a ``rim_differs`` warning gives.

    Returns:
        The verdict and its summary, whether the criteria were approved, the
        sha256 of the bytes, the system report the rows were graded under,
        ``rim`` (``margin_mm`` and ``ratio`` of the file's rim, else the lens's,
        there only when one of them has it), one row per criterion and
        ``warnings``: one per row not graded because its MTF is unreliable, in
        row order, then at most one ``ray_aiming``
        warning, when rays aimed at the real stop change a spot, a wavefront,
        ``working_fno``, a chief-ray angle or the spot behind an MTF, or when one of
        them is "Not compared" because iterative aiming gave no value, then one
        ``paraxial_fno`` warning when
        the lens has a finite object, the system check passed, and a graded row
        measures ``fno`` or the file's ``aperture_type`` is FNO, then one
        ``rim_differs`` warning when the file names a rim and the lens has another
        one or none; else empty.

    Raises:
        ValueError: ``[bad_input]`` when the bytes are not UTF-8 or the text is
            not valid criteria (an integer too large for a float included), with
            the helper's own message.
    """
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        message = f"'{source}' is not UTF-8 text: {exc}"
        raise refuse(
            Refusal.BAD_INPUT,
            message,
            fix="save the criteria file as UTF-8 JSON, or pass another criteria file",
        ) from exc
    try:
        criteria = design_criteria.parse_criteria(text, source=source)
    except ValueError as exc:
        raise refuse(
            Refusal.BAD_INPUT,
            str(exc),
            fix="correct that in the criteria file, or pass a valid .json "
            "criteria file",
        ) from exc
    except OverflowError as exc:
        message = f"'{source}' holds an integer too large to be a number: {exc}"
        raise refuse(
            Refusal.BAD_INPUT,
            message,
            fix="correct that in the criteria file, or pass a valid .json "
            "criteria file",
        ) from exc
    asked = criteria.system.rim
    if asked is None and rim is not None:
        criteria = replace(criteria, system=replace(criteria.system, rim=rim))
    result = design_grade(lens, criteria, at_least, beams=beams)
    warnings = [
        f"unreliable_mtf: {row.criterion_id}: {row.unreliable}; the row "
        "is not graded. Tell the user."
        for row in result.rows
        if row.unreliable
    ]
    aiming = _aiming_warning(
        lens,
        criteria.system,
        [
            (criterion, row.value, row.criterion_id)
            for criterion, row in zip(criteria.criteria, result.rows, strict=True)
        ],
        any(note.startswith("real_aiming:") for note in result.system.warnings),
    )
    if aiming is not None:
        warnings.append(aiming)
    uses_fno = criteria.system.aperture_type == "FNO" or any(
        c.metric == "fno" and c.klass != "not_graded" for c in criteria.criteria
    )
    # a system check that passed has an object surface to ask
    if (
        uses_fno
        and result.system.verdict == "pass"
        and math.isfinite(design_verify.object_distance(lens))
    ):
        warnings.append(_PARAXIAL_FNO)
    if asked is not None and asked != rim:
        has = "none" if rim is None else json.dumps(rim.to_dict())
        warnings.append(
            f"rim_differs: the criteria file asks for a rim of "
            f"{json.dumps(asked.to_dict())}, the lens has {has}, and the edges here "
            "are judged with the file's. To put it on the lens: "
            f'set_system(handle="{handle}", rim={json.dumps(asked.to_dict())}). '
            "Tell the user."
        )
    rim = result.system.rim
    return json_safe(
        {
            "verdict": result.verdict,
            **({} if rim is None else {"rim": rim.to_dict()}),
            "why": result.why,
            "approved": criteria.approved_by is not None,
            "criteria_sha256": hashlib.sha256(raw).hexdigest(),
            "system": _system_report_dict(result.system),
            "rows": [_grade_row_dict(row) for row in result.rows],
            "warnings": warnings,
        }
    )
